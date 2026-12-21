//! LLM engine: wraps `klearu_llm::generate::Pipeline` plus a chat template.
//!
//! Generation is cooperative-cancellable: callers pass an `AtomicBool`
//! that's checked between tokens. This avoids needing a custom kill switch
//! in `Pipeline` itself.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use klearu_llm::bilinear::BilinearCheckpoint;
use klearu_llm::cats_teal::RuntimeSparsityConfig;
use klearu_llm::generate::chat_template::{ChatMessage, ChatTemplate, Role};
use klearu_llm::generate::pipeline::{detect_eos_tokens, GenerateConfig, Pipeline};
#[cfg(any(feature = "cuda", feature = "hip"))]
use klearu_llm::generate::sampler::sample;
use klearu_llm::generate::sampler::SamplerConfig;
#[cfg(any(feature = "cuda", feature = "hip"))]
use klearu_llm::gpu::{GpuLlmBackend, GpuLlmKvCache, GpuLlmModel};
use klearu_llm::model::attention::KvSparsityConfig;
#[cfg(any(feature = "cuda", feature = "hip"))]
use klearu_llm::tokenizer::Tokenizer;
use klearu_llm::{E8Bits, LeechBits};
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::error::{DesktopError, Result};
use crate::memory::MemoryStore;

fn default_quant_mode() -> String {
    "none".to_string()
}

fn default_gpu_backend() -> String {
    "auto".to_string()
}

fn normalize_gpu_backend(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase();
    if s == "cpu" {
        return "cpu".to_string();
    }
    if s == "cuda" {
        return "cuda".to_string();
    }
    if let Some(ord) = s.strip_prefix("cuda:") {
        if let Ok(n) = ord.parse::<i32>() {
            return format!("cuda:{n}");
        }
    }
    if s == "hip" || s == "rocm" {
        return "hip".to_string();
    }
    if let Some(ord) = s.strip_prefix("hip:").or_else(|| s.strip_prefix("rocm:")) {
        if let Ok(n) = ord.parse::<i32>() {
            return format!("hip:{n}");
        }
    }
    "auto".to_string()
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn normalize_quant_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "e8_3" | "e8-3" | "e8_3bit" | "e83" | "3" => "e8_3",
        "e8_2" | "e8-2" | "e8_2bit" | "e82" | "2" => "e8_2",
        "leech_2_5" | "leech-2.5" | "leech2.5" | "leech25" | "2.5" | "2.67" | "25" => "leech_2_5",
        "leech_1_5" | "leech-1.5" | "leech1.5" | "leech15" | "1.5" | "1.67" | "15" => "leech_1_5",
        _ => "none",
    }
}

/// Optional weight quantization, Compact WY pre-conditioning, Bilinear MLP,
/// and Tropical KV routing settings applied when loading an LLM checkpoint.
///
/// Hydrated from SQLite `llm.*` settings via [`LlmAccelConfig::from_memory`],
/// with legacy `KLEARU_LLM_*` environment variables respected whenever a
/// SQLite key is not explicitly set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmAccelConfig {
    /// Weight quantization mode:
    /// `"none"` (default) | `"e8_3"` | `"e8_2"` | `"leech_2_5"` | `"leech_1_5"`.
    #[serde(default = "default_quant_mode")]
    pub quant_mode: String,
    /// `false` (default, MLP-only) | `true` (all linear projections).
    #[serde(default)]
    pub quant_all: bool,
    /// Compact WY Householder outlier pre-conditioning rank (`0` = off; e.g. `8`, `16`, `32`).
    #[serde(default)]
    pub wy_rank: usize,
    /// Optional path to a `.kbl1` distilled Bilinear MLP checkpoint.
    #[serde(default)]
    pub bilinear_path: Option<String>,
    /// Enable multiplier-free Tropical (max, +) KV candidate routing.
    #[serde(default)]
    pub tropical_kv: bool,
    /// Explicit middle-window token count (`0` = default block budget, `> 0` = explicit count).
    #[serde(default)]
    pub tropical_topk: usize,
    /// Compute device preference (`llm.gpu_backend`):
    /// `"auto"` (default) | `"cpu"` | `"cuda"` | `"hip"`.
    #[serde(default = "default_gpu_backend")]
    pub gpu_backend: String,
}

impl Default for LlmAccelConfig {
    fn default() -> Self {
        Self {
            quant_mode: default_quant_mode(),
            quant_all: false,
            wy_rank: 0,
            bilinear_path: None,
            tropical_kv: false,
            tropical_topk: 0,
            gpu_backend: default_gpu_backend(),
        }
    }
}

impl LlmAccelConfig {
    /// Read acceleration defaults from legacy `KLEARU_LLM_*` environment variables.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("KLEARU_LLM_LEECH_BITS") {
            let mode = match raw.trim().to_ascii_lowercase().as_str() {
                "1.5" | "1.67" | "15" => Some("leech_1_5"),
                "2.5" | "2.67" | "25" => Some("leech_2_5"),
                _ => None,
            };
            if let Some(m) = mode {
                cfg.quant_mode = m.to_string();
                cfg.quant_all = std::env::var("KLEARU_LLM_LEECH_ALL")
                    .ok()
                    .is_some_and(|s| parse_bool(&s));
            }
        }
        if cfg.quant_mode == "none" {
            if let Some(bits) = std::env::var("KLEARU_LLM_E8_BITS")
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .and_then(E8Bits::from_u8)
            {
                cfg.quant_mode = match bits {
                    E8Bits::Bit3 => "e8_3".to_string(),
                    E8Bits::Bit2 => "e8_2".to_string(),
                };
                cfg.quant_all = std::env::var("KLEARU_LLM_E8_ALL")
                    .ok()
                    .is_some_and(|s| parse_bool(&s));
            }
        }
        if let Ok(raw) = std::env::var("KLEARU_LLM_WY_RANK") {
            if let Ok(rank) = raw.trim().parse::<usize>() {
                cfg.wy_rank = rank;
            }
        }
        if let Ok(path_str) = std::env::var("KLEARU_LLM_BILINEAR") {
            let trimmed = path_str.trim();
            if !trimmed.is_empty() {
                cfg.bilinear_path = Some(trimmed.to_string());
            }
        }
        let kv = KvSparsityConfig::from_env();
        cfg.tropical_kv = kv.tropical_candidates;
        cfg.tropical_topk = kv.tropical_top_k;
        if let Ok(raw) = std::env::var("KLEARU_LLM_DEVICE") {
            cfg.gpu_backend = normalize_gpu_backend(&raw);
        }
        cfg
    }

    /// Hydrate from SQLite `llm.*` settings, preserving `KLEARU_LLM_*` env vars
    /// when a SQLite setting is not explicitly set.
    pub fn from_memory(memory: &MemoryStore) -> Self {
        let mut cfg = Self::from_env();
        let raw_get = |k: &str| memory.settings_get(k).ok().flatten();

        if let Some(raw) = raw_get("llm.quant_mode") {
            cfg.quant_mode = normalize_quant_mode(&raw).to_string();
        }
        if let Some(raw) = raw_get("llm.quant_all") {
            cfg.quant_all = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.wy_rank") {
            cfg.wy_rank = raw.trim().parse::<usize>().unwrap_or(0);
        }
        if let Some(raw) = raw_get("llm.bilinear_path") {
            let trimmed = raw.trim();
            cfg.bilinear_path = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(raw) = raw_get("llm.tropical_kv") {
            cfg.tropical_kv = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.tropical_topk") {
            cfg.tropical_topk = raw.trim().parse::<usize>().unwrap_or(0);
        }
        if let Some(raw) = raw_get("llm.gpu_backend") {
            cfg.gpu_backend = normalize_gpu_backend(&raw);
        }
        cfg
    }

    /// Concise display label summarizing active weight quantization and WY rank.
    pub fn quant_label(&self) -> Option<String> {
        let scope = if self.quant_all { "All" } else { "MLP" };
        let wy_suffix = if self.wy_rank > 0 {
            format!(" + WY-{}", self.wy_rank)
        } else {
            String::new()
        };
        match normalize_quant_mode(&self.quant_mode) {
            "leech_2_5" => Some(format!("Leech 2.5b ({scope}){wy_suffix}")),
            "leech_1_5" => Some(format!("Leech 1.5b ({scope}){wy_suffix}")),
            "e8_3" => Some(format!("E8 3b ({scope}){wy_suffix}")),
            "e8_2" => Some(format!("E8 2b ({scope}){wy_suffix}")),
            _ if self.wy_rank > 0 => Some(format!("BF16 + WY-{} ({scope})", self.wy_rank)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmLoadStatus {
    pub loaded: bool,
    pub model_dir: Option<String>,
    pub hidden_size: Option<usize>,
    pub num_layers: Option<usize>,
    #[serde(default)]
    pub quant_label: Option<String>,
    #[serde(default)]
    pub wy_rank: usize,
    #[serde(default)]
    pub tropical_kv: bool,
    #[serde(default)]
    pub bilinear_layers: usize,
    #[serde(default)]
    pub device_label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmSamplerInput {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub seed: Option<u64>,
}

impl LlmSamplerInput {
    pub fn to_config(&self, eos: Vec<u32>) -> GenerateConfig {
        GenerateConfig {
            max_new_tokens: self.max_new_tokens.unwrap_or(512),
            sampler: SamplerConfig {
                temperature: self.temperature.unwrap_or(0.7),
                top_k: self.top_k.unwrap_or(40),
                top_p: self.top_p.unwrap_or(0.95),
                repetition_penalty: self.repetition_penalty.unwrap_or(1.05),
            },
            eos_token_ids: eos,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireMessage {
    pub role: WireRole,
    pub content: String,
}

impl WireMessage {
    fn to_chat(self) -> ChatMessage {
        let role = match self.role {
            WireRole::System => Role::System,
            WireRole::User => Role::User,
            WireRole::Assistant => Role::Assistant,
        };
        ChatMessage { role, content: self.content }
    }
}

enum LoadedPipeline {
    Cpu(Pipeline),
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Gpu {
        model: GpuLlmModel,
        kv: GpuLlmKvCache,
        tokenizer: Tokenizer,
    },
}

struct Loaded {
    pipeline: LoadedPipeline,
    template: ChatTemplate,
    eos: Vec<u32>,
    model_dir: PathBuf,
    hidden_size: usize,
    num_layers: usize,
    quant_label: Option<String>,
    wy_rank: usize,
    tropical_kv: bool,
    bilinear_layers: usize,
    device_label: String,
}

#[derive(Default)]
pub struct LlmEngine {
    loaded: Option<Loaded>,
    /// Set by `abort()` to interrupt in-flight generation. Cleared at the
    /// start of every `stream_reply` call.
    abort: Arc<AtomicBool>,
}

impl LlmEngine {
    pub fn new() -> Self { Self::default() }

    pub fn status(&self) -> LlmLoadStatus {
        match &self.loaded {
            Some(l) => LlmLoadStatus {
                loaded: true,
                model_dir: Some(l.model_dir.to_string_lossy().into_owned()),
                hidden_size: Some(l.hidden_size),
                num_layers: Some(l.num_layers),
                quant_label: l.quant_label.clone(),
                wy_rank: l.wy_rank,
                tropical_kv: l.tropical_kv,
                bilinear_layers: l.bilinear_layers,
                device_label: Some(l.device_label.clone()),
            },
            None => LlmLoadStatus {
                loaded: false,
                model_dir: None,
                hidden_size: None,
                num_layers: None,
                quant_label: None,
                wy_rank: 0,
                tropical_kv: false,
                bilinear_layers: 0,
                device_label: None,
            },
        }
    }

    /// Load a model checkpoint using env-default acceleration settings.
    pub fn load(&mut self, model_dir: &Path) -> Result<LlmLoadStatus> {
        let cfg = LlmAccelConfig::from_env();
        self.load_with_config(model_dir, &cfg)
    }

    /// Load a model checkpoint and apply Bilinear MLP patching, Leech/E8 lattice
    /// quantization + Compact WY outlier pre-conditioning, CATS/TEAL sparsity,
    /// and Tropical (max, +) KV sparsity per `cfg`.
    pub fn load_with_config(
        &mut self,
        model_dir: &Path,
        cfg: &LlmAccelConfig,
    ) -> Result<LlmLoadStatus> {
        tracing::info!(path = %model_dir.display(), ?cfg, "loading LLM");
        let mut pipeline = Pipeline::from_dir(model_dir)
            .map_err(|e| DesktopError::engine(format!("load pipeline: {e}")))?;

        // 1. Optional distilled Bilinear MLP checkpoint (`.kbl1`).
        let mut bilinear_layers = 0usize;
        if let Some(ref path_str) = cfg.bilinear_path {
            let trimmed = path_str.trim();
            if !trimmed.is_empty() {
                match BilinearCheckpoint::load(Path::new(trimmed)) {
                    Ok(ckpt) => {
                        let count = ckpt.layers.len();
                        if let Err(e) = pipeline.model.apply_bilinear_checkpoint(&ckpt, true) {
                            tracing::warn!(error = %e, path = trimmed, "failed to apply Bilinear MLP checkpoint");
                        } else {
                            bilinear_layers = count;
                            tracing::info!(layers = count, path = trimmed, "applied distilled Bilinear MLP checkpoint");
                        }
                    }
                    Err(e) => tracing::warn!(path = trimmed, error = %e, "failed to load Bilinear MLP checkpoint"),
                }
            }
        }

        // 2. Leech Λ24 or E8 lattice quantization (with optional Compact WY), or
        //    standalone Compact WY pre-conditioning when `wy_rank > 0`.
        let mode = normalize_quant_mode(&cfg.quant_mode);
        let wy_rank = cfg.wy_rank;
        let quant_all = cfg.quant_all;
        match mode {
            "leech_2_5" | "leech_1_5" => {
                let bits = if mode == "leech_2_5" {
                    LeechBits::Bit2_5
                } else {
                    LeechBits::Bit1_5
                };
                let (before, after) = if quant_all {
                    pipeline.model.quantize_all_to_leech_with_wy(bits, wy_rank)
                } else {
                    pipeline.model.quantize_mlp_to_leech_with_wy(bits, wy_rank)
                };
                tracing::info!(
                    bpw = bits.effective_bpw(),
                    all = quant_all,
                    wy_rank,
                    before_mb = before / (1024 * 1024),
                    after_mb = after / (1024 * 1024),
                    "quantized LLM weights to Hadamard + Leech Lambda_24 lattice"
                );
            }
            "e8_3" | "e8_2" => {
                let bits = if mode == "e8_3" {
                    E8Bits::Bit3
                } else {
                    E8Bits::Bit2
                };
                let (before, after) = if quant_all {
                    pipeline.model.quantize_all_to_e8_with_wy(bits, wy_rank)
                } else {
                    pipeline.model.quantize_mlp_to_e8_with_wy(bits, wy_rank)
                };
                tracing::info!(
                    bpw = bits.effective_bpw(),
                    all = quant_all,
                    wy_rank,
                    before_mb = before / (1024 * 1024),
                    after_mb = after / (1024 * 1024),
                    "quantized LLM weights to Hadamard + E8 lattice"
                );
            }
            _ if wy_rank > 0 => {
                let (before, after) = pipeline.model.apply_wy_preconditioning(wy_rank, quant_all);
                tracing::info!(
                    wy_rank,
                    all = quant_all,
                    before_mb = before / (1024 * 1024),
                    after_mb = after / (1024 * 1024),
                    "applied Compact WY outlier pre-conditioning to LLM weights"
                );
            }
            _ => {}
        }

        // 3. Optional env-configured predictor-free CATS/TEAL & long-context
        //    Tropical (max, +) KV sparsity (off by default = 100% lossless).
        let mut sparsity = RuntimeSparsityConfig::from_env();
        sparsity.wy_rank = wy_rank;
        if sparsity.is_active() {
            if let Some(ref cal) = sparsity.calibration {
                if let Err(e) = cal.validate(&pipeline.model.config) {
                    tracing::warn!(
                        error = %e,
                        "CATS/TEAL calibration dimensions do not match loaded model; ignoring calibration file"
                    );
                    sparsity.calibration = None;
                }
            }
            if sparsity.is_active() {
                tracing::info!(
                    cats_keep = sparsity.cats_keep_ratio,
                    teal_keep = sparsity.teal_keep_ratio,
                    protect_first = sparsity.protect_first_layers,
                    protect_last = sparsity.protect_last_layers,
                    calibrated = sparsity.calibration.is_some(),
                    "enabling optional CATS/TEAL runtime sparsity"
                );
                pipeline.model.set_runtime_sparsity(sparsity);
                pipeline.model.prepare_for_sparsity();
            }
        }

        let mut kv_sparsity = KvSparsityConfig::from_env();
        if cfg.tropical_kv {
            kv_sparsity.enabled = true;
            kv_sparsity.tropical_candidates = true;
            kv_sparsity.tropical_top_k = cfg.tropical_topk;
        } else {
            kv_sparsity.tropical_candidates = false;
            kv_sparsity.tropical_top_k = 0;
            let explicit_sparse = std::env::var("KLEARU_LLM_KV_SPARSE")
                .ok()
                .is_some_and(|v| parse_bool(&v));
            if !explicit_sparse {
                kv_sparsity.enabled = false;
            }
        }
        let tropical_kv_active = kv_sparsity.enabled && kv_sparsity.tropical_candidates;
        if kv_sparsity.enabled {
            tracing::info!(?kv_sparsity, "enabling optional long-context KV sparsity");
            pipeline.model.set_kv_sparsity(kv_sparsity);
        }

        let template = ChatTemplate::detect(model_dir)
            .map_err(|e| DesktopError::engine(format!("detect chat template: {e}")))?;
        let eos = detect_eos_tokens(model_dir);
        let hidden_size = pipeline.model.config.hidden_size;
        let num_layers = pipeline.model.config.num_layers;
        let quant_label = cfg.quant_label();

        let gpu_pref = normalize_gpu_backend(&cfg.gpu_backend);
        let (loaded_pipeline, device_label) = {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            {
                if gpu_pref != "cpu" {
                    if let Some(backend) = GpuLlmBackend::parse(&gpu_pref) {
                        match backend.open() {
                            Ok(dev) => {
                                match GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model) {
                                    Ok(gpu_model) => {
                                        let kv_max_seq = std::env::var("KLEARU_LLM_GPU_MAX_SEQ")
                                            .ok()
                                            .and_then(|s| s.trim().parse::<usize>().ok())
                                            .filter(|&n| n > 0)
                                            .unwrap_or_else(|| gpu_model.rope_max_seq().min(4096));
                                        match gpu_model.new_kv_cache(kv_max_seq) {
                                            Ok(kv) => {
                                                let kind_label = match format!("{:?}", dev.backend_kind()).as_str() {
                                                    "Cuda" => "CUDA",
                                                    "Hip" => "HIP",
                                                    "Metal" => "Metal",
                                                    _ => "GPU",
                                                };
                                                tracing::info!(
                                                    backend = kind_label,
                                                    device = dev.device_name(),
                                                    ordinal = dev.device_ordinal(),
                                                    vram_mb = gpu_model.vram_weight_bytes() / (1024 * 1024),
                                                    kv_max_seq = kv.max_seq(),
                                                    "loaded LLM onto GPU"
                                                );
                                                let Pipeline { model: _drop_cpu, tokenizer } = pipeline;
                                                drop(_drop_cpu);
                                                (
                                                    LoadedPipeline::Gpu {
                                                        model: gpu_model,
                                                        kv,
                                                        tokenizer,
                                                    },
                                                    kind_label.to_string(),
                                                )
                                            }
                                            Err(e) => {
                                                tracing::warn!(error = %e, "GPU KV cache allocation failed; falling back to CPU");
                                                (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        tracing::warn!(error = %e, "GPU LLM weight upload failed; falling back to CPU");
                                        (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                                    }
                                }
                            }
                            Err(e) => {
                                if gpu_pref == "auto" {
                                    tracing::debug!(error = %e, "no CUDA/HIP GPU detected for LLM; using CPU");
                                } else {
                                    tracing::warn!(backend = %gpu_pref, error = %e, "requested LLM GPU backend unavailable; falling back to CPU");
                                }
                                (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                            }
                        }
                    } else {
                        (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                    }
                } else {
                    (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                }
            }
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            {
                if !matches!(gpu_pref.as_str(), "auto" | "cpu") {
                    tracing::warn!(
                        backend = %gpu_pref,
                        "LLM GPU backend requested, but klearu-desktop was built without `cuda`/`hip` features; using CPU"
                    );
                }
                (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
            }
        };

        let loaded = Loaded {
            pipeline: loaded_pipeline,
            template,
            eos,
            model_dir: model_dir.to_path_buf(),
            hidden_size,
            num_layers,
            quant_label,
            wy_rank,
            tropical_kv: tropical_kv_active,
            bilinear_layers,
            device_label,
        };
        self.loaded = Some(loaded);
        Ok(self.status())
    }

    pub fn unload(&mut self) {
        self.loaded = None;
    }

    pub fn abort_handle(&self) -> Arc<AtomicBool> { Arc::clone(&self.abort) }

    pub fn hidden_size(&self) -> Option<usize> {
        self.loaded.as_ref().map(|l| l.hidden_size)
    }

    /// Stream-generate a reply for `messages`. Always routes through
    /// `generate_streaming_steered` so we can capture the post-final-norm
    /// hidden of the response's last token; pass `&[]` and `alpha=0` when
    /// no steering vector is available (no-op vs the unsteered path).
    ///
    /// `on_response_hidden` is invoked once when generation ends with the
    /// last-token hidden — used by the feedback loop to do Welford updates.
    pub fn stream_reply<F, H>(
        &mut self,
        messages: Vec<WireMessage>,
        sampler: LlmSamplerInput,
        steering_vec: &[f32],
        alpha: f32,
        mut on_token: F,
        mut on_response_hidden: H,
    ) -> Result<String>
    where
        F: FnMut(&str),
        H: FnMut(&[f32]),
    {
        let Some(loaded) = self.loaded.as_mut() else {
            return Err(DesktopError::NotLoaded("llm"));
        };
        self.abort.store(false, Ordering::SeqCst);
        let abort = Arc::clone(&self.abort);

        let chat: Vec<ChatMessage> = messages.into_iter().map(WireMessage::to_chat).collect();
        let prompt = loaded.template.apply(&chat);
        let config = sampler.to_config(loaded.eos.clone());
        let seed = sampler.seed.unwrap_or_else(|| rand::random());
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

        // generate_streaming_steered asserts the vec length equals
        // hidden_size, so synthesize a zero vec when none was supplied.
        let zero;
        let vec_ref: &[f32] = if steering_vec.len() == loaded.hidden_size {
            steering_vec
        } else {
            zero = vec![0.0f32; loaded.hidden_size];
            &zero[..]
        };
        let effective_alpha = if steering_vec.len() == loaded.hidden_size { alpha } else { 0.0 };

        match &mut loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => pipeline
                .generate_streaming_steered(
                    &prompt,
                    &config,
                    &mut rng,
                    vec_ref,
                    effective_alpha,
                    |tok| {
                        on_token(tok);
                        !abort.load(Ordering::SeqCst)
                    },
                    |hidden| on_response_hidden(hidden),
                )
                .map_err(|e| DesktopError::engine(format!("generate: {e}"))),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            LoadedPipeline::Gpu {
                model,
                kv,
                tokenizer,
            } => {
                let input_ids = tokenizer
                    .encode(&prompt)
                    .map_err(|e| DesktopError::engine(format!("tokenize: {e}")))?;
                kv.reset();

                let mut all_ids: Vec<u32> = input_ids.to_vec();
                let mut generated = Vec::new();

                let mut hidden = if input_ids.is_empty() {
                    model
                        .decode_token_hidden(0, kv)
                        .map_err(|e| DesktopError::engine(format!("gpu decode: {e}")))?
                } else {
                    model
                        .forward_tokens_hidden(&input_ids, kv)
                        .map_err(|e| DesktopError::engine(format!("gpu prefill: {e}")))?
                };
                let mut last_hidden = hidden.clone();
                if effective_alpha != 0.0 {
                    for (h, &v) in hidden.iter_mut().zip(vec_ref.iter()) {
                        *h += effective_alpha * v;
                    }
                }
                let mut logits = model
                    .apply_lm_head(&hidden)
                    .map_err(|e| DesktopError::engine(format!("gpu lm_head: {e}")))?;

                for step in 0..config.max_new_tokens {
                    let next_token = sample(&mut logits, &config.sampler, &all_ids, &mut rng);
                    if config.eos_token_ids.contains(&next_token) {
                        break;
                    }
                    all_ids.push(next_token);
                    generated.push(next_token);

                    let tok_text = tokenizer
                        .decode(&[next_token])
                        .map_err(|e| DesktopError::engine(format!("detokenize: {e}")))?;
                    on_token(&tok_text);
                    if abort.load(Ordering::SeqCst) {
                        break;
                    }

                    if step + 1 < config.max_new_tokens {
                        hidden = model
                            .decode_token_hidden(next_token, kv)
                            .map_err(|e| DesktopError::engine(format!("gpu decode: {e}")))?;
                        last_hidden = hidden.clone();
                        if effective_alpha != 0.0 {
                            for (h, &v) in hidden.iter_mut().zip(vec_ref.iter()) {
                                *h += effective_alpha * v;
                            }
                        }
                        logits = model
                            .apply_lm_head(&hidden)
                            .map_err(|e| DesktopError::engine(format!("gpu lm_head: {e}")))?;
                    }
                }

                on_response_hidden(&last_hidden);
                tokenizer
                    .decode(&generated)
                    .map_err(|e| DesktopError::engine(format!("detokenize: {e}")))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> (MemoryStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "klearu-desktop-llm-test-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = MemoryStore::open(&dir.join("test.sqlite")).unwrap();
        (store, dir)
    }

    #[test]
    fn llm_accel_config_from_memory_and_env_fallback() {
        let env_keys = [
            "KLEARU_LLM_LEECH_BITS",
            "KLEARU_LLM_LEECH_ALL",
            "KLEARU_LLM_E8_BITS",
            "KLEARU_LLM_E8_ALL",
            "KLEARU_LLM_WY_RANK",
            "KLEARU_LLM_BILINEAR",
            "KLEARU_LLM_KV_SPARSE",
            "KLEARU_LLM_KV_TROPICAL",
            "KLEARU_LLM_TROPICAL_TOPK",
            "KLEARU_LLM_DEVICE",
        ];
        let saved: Vec<(&str, Option<String>)> = env_keys
            .iter()
            .map(|&k| (k, std::env::var(k).ok()))
            .collect();
        for &k in &env_keys {
            std::env::remove_var(k);
        }

        let (store, dir) = temp_store("accel");

        // 1. Env fallback when SQLite keys are unset.
        std::env::set_var("KLEARU_LLM_E8_BITS", "3");
        std::env::set_var("KLEARU_LLM_E8_ALL", "1");
        std::env::set_var("KLEARU_LLM_WY_RANK", "8");
        std::env::set_var("KLEARU_LLM_TROPICAL_TOPK", "96");
        std::env::set_var("KLEARU_LLM_DEVICE", "cuda");
        let cfg_env = LlmAccelConfig::from_memory(&store);
        assert_eq!(cfg_env.quant_mode, "e8_3");
        assert!(cfg_env.quant_all);
        assert_eq!(cfg_env.wy_rank, 8);
        assert!(cfg_env.tropical_kv);
        assert_eq!(cfg_env.tropical_topk, 96);
        assert_eq!(cfg_env.gpu_backend, "cuda");
        assert_eq!(cfg_env.quant_label().as_deref(), Some("E8 3b (All) + WY-8"));

        // 2. SQLite settings override env defaults.
        store.settings_set("llm.quant_mode", "leech_2_5").unwrap();
        store.settings_set("llm.quant_all", "false").unwrap();
        store.settings_set("llm.wy_rank", "16").unwrap();
        store.settings_set("llm.bilinear_path", "/tmp/model.kbl1").unwrap();
        store.settings_set("llm.tropical_kv", "true").unwrap();
        store.settings_set("llm.tropical_topk", "128").unwrap();
        store.settings_set("llm.gpu_backend", "hip").unwrap();

        let cfg_db = LlmAccelConfig::from_memory(&store);
        assert_eq!(cfg_db.quant_mode, "leech_2_5");
        assert!(!cfg_db.quant_all);
        assert_eq!(cfg_db.wy_rank, 16);
        assert_eq!(cfg_db.bilinear_path.as_deref(), Some("/tmp/model.kbl1"));
        assert!(cfg_db.tropical_kv);
        assert_eq!(cfg_db.tropical_topk, 128);
        assert_eq!(cfg_db.gpu_backend, "hip");
        assert_eq!(cfg_db.quant_label().as_deref(), Some("Leech 2.5b (MLP) + WY-16"));

        // 3. Explicit "none" + standalone WY-32 label + clearing bilinear path.
        store.settings_set("llm.quant_mode", "none").unwrap();
        store.settings_set("llm.wy_rank", "32").unwrap();
        store.settings_set("llm.bilinear_path", "").unwrap();
        store.settings_set("llm.tropical_kv", "false").unwrap();
        store.settings_set("llm.gpu_backend", "auto").unwrap();

        let cfg_wy = LlmAccelConfig::from_memory(&store);
        assert_eq!(cfg_wy.quant_mode, "none");
        assert_eq!(cfg_wy.wy_rank, 32);
        assert_eq!(cfg_wy.bilinear_path, None);
        assert!(!cfg_wy.tropical_kv);
        assert_eq!(cfg_wy.gpu_backend, "auto");
        assert_eq!(cfg_wy.quant_label().as_deref(), Some("BF16 + WY-32 (MLP)"));

        // 4. Backward-compatible LlmLoadStatus serde defaults.
        let legacy: LlmLoadStatus = serde_json::from_str(
            r#"{"loaded":true,"model_dir":"/m","hidden_size":2048,"num_layers":24}"#,
        )
        .unwrap();
        assert_eq!(legacy.quant_label, None);
        assert_eq!(legacy.wy_rank, 0);
        assert!(!legacy.tropical_kv);
        assert_eq!(legacy.bilinear_layers, 0);
        assert_eq!(legacy.device_label, None);

        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
