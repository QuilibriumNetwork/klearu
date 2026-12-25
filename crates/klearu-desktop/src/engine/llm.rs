//! LLM engine: wraps `klearu_llm::generate::Pipeline` plus a chat template.
//!
//! Generation is cooperative-cancellable: callers pass an `AtomicBool`
//! that's checked between tokens. This avoids needing a custom kill switch
//! in `Pipeline` itself.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use klearu_llm::bilinear::BilinearCheckpoint;
use klearu_llm::cats_teal::RuntimeSparsityConfig;
use klearu_llm::config::ExpertCacheMode;
#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
use klearu_llm::ds41_sidecar::HotExpertManifest;
use klearu_llm::generate::chat_template::{ChatMessage, ChatTemplate, Role};
use klearu_llm::generate::pipeline::{detect_eos_tokens, GenerateConfig, Pipeline};
#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
use klearu_llm::generate::sampler::sample;
use klearu_llm::generate::sampler::SamplerConfig;
#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
use klearu_llm::gpu::{GpuLlmBackend, GpuLlmKvCache, GpuLlmModel};
#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
use klearu_llm::gpu_deepseek_v41::Ds41PrewarmHandle;
use klearu_llm::model::attention::KvSparsityConfig;
#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
use klearu_llm::tokenizer::Tokenizer;
use klearu_llm::{E8Bits, LeechBits};
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::error::{DesktopError, Result};
use crate::memory::MemoryStore;

/// Return `(live_rss_mb, peak_rss_mb)` for the current desktop process (macOS `mach_task_basic_info`
/// / Linux `/proc/self/statm`), or `(0, 0)` on unsupported platforms.
fn current_process_rss_mb() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct TimeValue {
            seconds: i32,
            microseconds: i32,
        }
        #[repr(C)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: TimeValue,
            system_time: TimeValue,
            policy: i32,
            suspend_count: i32,
        }
        const MACH_TASK_BASIC_INFO: u32 = 20;
        extern "C" {
            static mach_task_self_: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut MachTaskBasicInfo,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        let mut info = MachTaskBasicInfo {
            virtual_size: 0,
            resident_size: 0,
            resident_size_max: 0,
            user_time: TimeValue { seconds: 0, microseconds: 0 },
            system_time: TimeValue { seconds: 0, microseconds: 0 },
            policy: 0,
            suspend_count: 0,
        };
        let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
        let kr = unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, &mut info, &mut count) };
        if kr == 0 {
            const MB: u64 = 1024 * 1024;
            return (info.resident_size / MB, info.resident_size_max / MB);
        }
        (0, 0)
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/statm") {
            let rss_pages = s
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let rss_mb = (rss_pages * 4096) / (1024 * 1024);
            return (rss_mb, rss_mb);
        }
        (0, 0)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        (0, 0)
    }
}

/// Immediately flushed line-by-line load audit logger so even if a massive checkpoint hits
/// memory pressure inside a bundled desktop `.app`, `<data_dir>/last_llm_load.log` records
/// the exact phase, tensor dtypes, and process RSS where memory grew.
struct LoadAuditLog {
    file: Option<std::fs::File>,
}

impl LoadAuditLog {
    fn open(data_dir: &Path) -> Self {
        let _ = std::fs::create_dir_all(data_dir);
        let path = data_dir.join("last_llm_load.log");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .ok();
        Self { file }
    }

    fn line(&mut self, msg: &str) {
        let (rss_mb, peak_mb) = current_process_rss_mb();
        let formatted = format!("[klearu-llm-mem rss={rss_mb}MB peak={peak_mb}MB] {msg}");
        tracing::info!("{formatted}");
        eprintln!("{formatted}");
        if let Some(ref mut f) = self.file {
            let _ = writeln!(f, "{formatted}");
            let _ = f.flush();
        }
    }
}

fn default_quant_mode() -> String {
    "none".to_string()
}

fn default_gpu_backend() -> String {
    "auto".to_string()
}

fn default_expert_cache_mode() -> String {
    "auto".to_string()
}

fn default_cold_skip_thresh() -> String {
    "0".to_string()
}

fn default_true() -> bool {
    true
}

fn normalize_expert_cache_mode(raw: &str) -> String {
    ExpertCacheMode::parse(raw)
        .unwrap_or(ExpertCacheMode::Auto)
        .as_str()
        .to_string()
}

fn parse_cold_skip_thresh(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") || trimmed == "0" || trimmed == "0.0" {
        return Some(0.0);
    }
    trimmed
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 0.45))
}

fn normalize_gpu_backend(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase();
    if s == "cpu" {
        return "cpu".to_string();
    }
    if s == "metal" || s == "mps" {
        return "metal".to_string();
    }
    if let Some(ord) = s.strip_prefix("metal:") {
        if let Ok(n) = ord.parse::<i32>() {
            return format!("metal:{n}");
        }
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

fn parse_max_context_setting(raw: &str) -> Option<usize> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "default" {
        return None;
    }
    if matches!(s.as_str(), "max" | "model" | "full" | "unlimited") {
        return Some(usize::MAX);
    }
    s.parse::<usize>().ok().filter(|&n| n >= 256)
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
    /// Optional runtime KV-cache / RoPE max-context override (`llm.max_context` /
    /// `KLEARU_LLM_MAX_CONTEXT`): `None` = default 8192, `Some(usize::MAX)` = model max,
    /// `Some(n)` (`n >= 256`) = explicit token cap.
    #[serde(default)]
    pub max_context: Option<usize>,
    /// Cap Apple Metal wired residency & MoE expert cache (`24 GiB` wired / `12 GiB` experts)
    /// when running a massive MoE LLM alongside diffusion or audio models on 64 GiB Macs
    /// (`llm.co_residency` / `KLEARU_LLM_CO_RESIDENCY`).
    #[serde(default)]
    pub co_residency: bool,
    /// DeepSeek-V4.1 wired expert cache format (`llm.expert_cache_mode`):
    /// `"auto"` | `"mxfp4"` | `"q2"` | `"t158"` | `"mixed"`.
    #[serde(default = "default_expert_cache_mode")]
    pub expert_cache_mode: String,
    /// DeepSeek-V4.1 cold-miss weight-thresholded skip (`llm.cold_skip_thresh`): `"0"` (off) | `"0.08"` | `"0.12"` | `"0.15"`.
    #[serde(default = "default_cold_skip_thresh")]
    pub cold_skip_thresh: String,
    /// DeepSeek-V4.1 S3-FIFO probation admission pool (`llm.s3fifo`, default `true`).
    #[serde(default = "default_true")]
    pub s3fifo: bool,
    /// DeepSeek-V4.1 adaptive speculative draft length `K` (`llm.adaptive_k`, default `true`).
    #[serde(default = "default_true")]
    pub adaptive_k: bool,
    /// DeepSeek-V4.1 Layer-(L+1) router-ahead async NVMe slab prefetch (`llm.router_prefetch`,
    /// auto-ON when a `.kdsx` sidecar is attached, opt-in `false` by default on raw safetensors).
    #[serde(default)]
    pub router_prefetch: bool,
    /// Background hot-expert pre-warming across sessions (`llm.prewarm_hot_experts`, default `true`).
    #[serde(default = "default_true")]
    pub prewarm_hot_experts: bool,
    /// Optional path to a pre-packed `KDSX0001` `.kdsq2`/`.kdst158` expert sidecar (`llm.expert_sidecar`).
    #[serde(default)]
    pub expert_sidecar_path: Option<String>,
    /// Optional path to a domain-specialized `ExpertPruneMask` JSON file (`llm.expert_mask`).
    #[serde(default)]
    pub expert_mask_path: Option<String>,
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
            max_context: None,
            co_residency: false,
            expert_cache_mode: default_expert_cache_mode(),
            cold_skip_thresh: default_cold_skip_thresh(),
            s3fifo: true,
            adaptive_k: true,
            router_prefetch: false,
            prewarm_hot_experts: true,
            expert_sidecar_path: None,
            expert_mask_path: None,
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
        if let Ok(raw) = std::env::var("KLEARU_LLM_MAX_CONTEXT") {
            cfg.max_context = parse_max_context_setting(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_LLM_CO_RESIDENCY") {
            cfg.co_residency = parse_bool(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_EXPERT_CACHE_MODE") {
            cfg.expert_cache_mode = normalize_expert_cache_mode(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_MOE_COLD_SKIP_THRESH") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                cfg.cold_skip_thresh = trimmed.to_string();
            }
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_S3FIFO") {
            cfg.s3fifo = parse_bool(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_ADAPTIVE_K") {
            cfg.adaptive_k = parse_bool(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_ROUTER_PREFETCH") {
            cfg.router_prefetch = parse_bool(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_PREWARM") {
            cfg.prewarm_hot_experts = parse_bool(&raw);
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_EXPERT_SIDECAR") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                cfg.expert_sidecar_path = Some(trimmed.to_string());
            }
        }
        if let Ok(raw) = std::env::var("KLEARU_DS41_EXPERT_MASK") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                cfg.expert_mask_path = Some(trimmed.to_string());
            }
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
        if let Some(raw) = raw_get("llm.max_context") {
            cfg.max_context = parse_max_context_setting(&raw);
        }
        if let Some(raw) = raw_get("llm.co_residency") {
            cfg.co_residency = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.expert_cache_mode") {
            cfg.expert_cache_mode = normalize_expert_cache_mode(&raw);
        }
        if let Some(raw) = raw_get("llm.cold_skip_thresh") {
            let trimmed = raw.trim();
            cfg.cold_skip_thresh = if trimmed.is_empty() {
                "0".to_string()
            } else {
                trimmed.to_string()
            };
        }
        if let Some(raw) = raw_get("llm.s3fifo") {
            cfg.s3fifo = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.adaptive_k") {
            cfg.adaptive_k = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.router_prefetch") {
            cfg.router_prefetch = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.prewarm_hot_experts") {
            cfg.prewarm_hot_experts = parse_bool(&raw);
        }
        if let Some(raw) = raw_get("llm.expert_sidecar") {
            let trimmed = raw.trim();
            cfg.expert_sidecar_path = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(raw) = raw_get("llm.expert_mask") {
            let trimmed = raw.trim();
            cfg.expert_mask_path = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_len: Option<usize>,
    /// True when the loaded checkpoint appears to be a pretrained Base (non-chat/non-instruct)
    /// completion model (lacks `chat_template` / `chat_template.jinja`, or folder name ends with
    /// `-base`/`_base`). Base models continue prompts rather than following assistant turns.
    #[serde(default)]
    pub is_base_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmSamplerInput {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub seed: Option<u64>,
    /// Optional explicit reasoning-mode toggle for thinking-capable ChatML models
    /// (Qwen3 / Qwen3.5):
    /// - `Some(false)` prefills `<think>\n\n</think>\n\n` after `<|im_start|>assistant\n`
    ///   (official non-thinking template) instead of asking the model not to think in prose.
    /// - `Some(true)` enables reasoning (`<think>\n` prefill on Qwen3.5).
    /// - `None` leaves the chat template untouched.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

impl LlmSamplerInput {
    pub fn to_config(&self, eos: Vec<u32>) -> GenerateConfig {
        self.to_config_with_default_max(eos, klearu_llm::runtime_max_context_cap())
    }

    pub fn to_config_with_default_max(
        &self,
        eos: Vec<u32>,
        default_max_new_tokens: usize,
    ) -> GenerateConfig {
        GenerateConfig {
            max_new_tokens: self.max_new_tokens.unwrap_or(default_max_new_tokens),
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
    #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
    Gpu {
        model: GpuLlmModel,
        kv: GpuLlmKvCache,
        tokenizer: Tokenizer,
        /// Exact sequence of token IDs currently populated in `kv` (`cached_tokens.len() == kv.len()`).
        /// Enables O(1) incremental KV prefix reuse across turns via `kv.truncate(lcp, ...)`.
        cached_tokens: Vec<u32>,
    },
}

struct Loaded {
    pipeline: LoadedPipeline,
    template: ChatTemplate,
    eos: Vec<u32>,
    supports_think_tags: bool,
    is_qwen35: bool,
    is_deepseek_v41: bool,
    is_base_model: bool,
    model_dir: PathBuf,
    data_dir: PathBuf,
    hidden_size: usize,
    num_layers: usize,
    quant_label: Option<String>,
    wy_rank: usize,
    tropical_kv: bool,
    bilinear_layers: usize,
    device_label: String,
    #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
    prewarm_handle: Option<Ds41PrewarmHandle>,
}

impl Drop for Loaded {
    fn drop(&mut self) {
        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        if let Some(ref h) = self.prewarm_handle {
            h.cancel();
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
fn hot_experts_manifest_path(data_dir: &Path, model_dir: &Path) -> PathBuf {
    let model_hash = fnv1a_u64(model_dir.to_string_lossy().as_bytes());
    data_dir
        .join("ds41_hot_experts")
        .join(format!("{model_hash:016x}.json"))
}

#[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
fn persist_hot_experts_manifest(
    model: &GpuLlmModel,
    data_dir: &Path,
    model_dir: &Path,
    incognito: bool,
) {
    if incognito {
        return;
    }
    let Some(exported) = model.export_hot_expert_manifest(128) else {
        return;
    };
    if exported.entries.is_empty() {
        return;
    }
    let path = hot_experts_manifest_path(data_dir, model_dir);
    let mut merged = HotExpertManifest::load(&path).unwrap_or_default();
    merged.merge_counts(&exported, 0.85, 128);
    if let Err(e) = merged.save(&path) {
        tracing::debug!(error = %e, path = %path.display(), "failed to persist hot-expert manifest");
    }
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn kv_prefix_cache_path(data_dir: &Path, model_dir: &Path, prefix_tokens: &[u32]) -> PathBuf {
    let model_hash = fnv1a_u64(model_dir.to_string_lossy().as_bytes());
    let mut tok_bytes = Vec::with_capacity(prefix_tokens.len() * 4);
    for &t in prefix_tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let tok_hash = fnv1a_u64(&tok_bytes);
    data_dir
        .join("kv_prefixes")
        .join(format!("{model_hash:016x}_{tok_hash:016x}.kdskv"))
}

fn default_klearu_data_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".klearu")
}

/// Format chat messages using the detected chat template, applying the official
/// Qwen3 / Qwen3.5 `<think>` or DeepSeek-V4.1 `Reasoning Effort` assistant prefill
/// when `enable_thinking` is specified.
pub(crate) fn format_chat_prompt(
    template: &ChatTemplate,
    supports_think_tags: bool,
    is_qwen35: bool,
    chat: &[ChatMessage],
    enable_thinking: Option<bool>,
) -> String {
    if *template == ChatTemplate::DeepSeekV41 {
        return match enable_thinking {
            Some(false) => ChatTemplate::format_deepseek_v41_with_thinking(chat, false, 0),
            Some(true) | None => ChatTemplate::format_deepseek_v41_with_thinking(chat, true, 75),
        };
    }
    let mut prompt = template.apply(chat);
    if *template == ChatTemplate::ChatML && supports_think_tags {
        match enable_thinking {
            Some(false) => {
                // Official Qwen3 / Qwen3.5 non-thinking assistant prefill:
                // closes an empty <think> block immediately so the model
                // emits its direct reply without recursive meta-thinking loops.
                prompt.push_str("<think>\n\n</think>\n\n");
            }
            Some(true) if is_qwen35 => {
                // Qwen3.5's official chat_template.jinja opens `<think>\n` in thinking mode.
                prompt.push_str("<think>\n");
            }
            None if is_qwen35 => {
                // Qwen3.5's official chat_template.jinja emits `<think>\n\n</think>\n\n`
                // whenever `enable_thinking` is undefined or false; bare `<|im_start|>assistant\n`
                // never appears during Qwen3.5 instruction post-training.
                prompt.push_str("<think>\n\n</think>\n\n");
            }
            _ => {}
        }
    }
    prompt
}

/// Returns `true` when [`format_chat_prompt`] prefilled an open `<think>` tag at the end of
/// the prompt (DeepSeek-V4.1 thinking mode `<｜Assistant｜><think>` or Qwen3.5 thinking mode
/// `<think>\n`), meaning the model's generated stream begins inside the reasoning trace without
/// emitting an opening `<think>` tag itself.
#[inline]
pub(crate) fn prompt_prefills_open_think(prompt: &str) -> bool {
    prompt.ends_with("<think>") || prompt.ends_with("<think>\n")
}

/// Prefix `text` with `<think>\n` when `prefilled_open_think` is true and the generated output
/// does not already begin with an opening `<think>` tag.
#[inline]
fn finalize_prefilled_think_text(prefilled_open_think: bool, text: String) -> String {
    if !prefilled_open_think || text.is_empty() {
        return text;
    }
    let trimmed = text.trim_start();
    if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("<think>") {
        return text;
    }
    format!("<think>\n{text}")
}

#[derive(Default)]
pub struct LlmEngine {
    loaded: Option<Loaded>,
    /// Set by `abort()` to interrupt in-flight generation. Cleared at the
    /// start of every `stream_reply` call.
    abort: Arc<AtomicBool>,
    /// Shared lock-free incognito flag: when `true`, no `.kdskv` KV prefix
    /// snapshots are written to or removed from disk.
    incognito: Arc<AtomicBool>,
}

impl LlmEngine {
    pub fn new() -> Self { Self::default() }

    pub fn incognito_handle(&self) -> Arc<AtomicBool> {
        self.incognito.clone()
    }

    pub fn is_incognito(&self) -> bool {
        self.incognito.load(Ordering::SeqCst)
    }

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
                max_context_len: self.max_context_len(),
                is_base_model: l.is_base_model,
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
                max_context_len: None,
                is_base_model: false,
            },
        }
    }

    /// Load a model checkpoint using env-default acceleration settings.
    pub fn load(&mut self, model_dir: &Path) -> Result<LlmLoadStatus> {
        let cfg = LlmAccelConfig::from_env();
        self.load_with_config(model_dir, &cfg)
    }

    /// Load a model checkpoint and apply optional Bilinear MLP patching, Leech/E8 lattice
    /// quantization + Compact WY outlier pre-conditioning, CATS/TEAL sparsity, and Tropical
    /// (max, +) KV sparsity per `cfg`.
    pub fn load_with_config(
        &mut self,
        model_dir: &Path,
        cfg: &LlmAccelConfig,
    ) -> Result<LlmLoadStatus> {
        self.load_with_config_and_data_dir(model_dir, cfg, None)
    }

    pub fn load_with_config_and_data_dir(
        &mut self,
        model_dir: &Path,
        cfg: &LlmAccelConfig,
        data_dir_override: Option<&Path>,
    ) -> Result<LlmLoadStatus> {
        let data_dir = data_dir_override
            .map(Path::to_path_buf)
            .unwrap_or_else(default_klearu_data_dir);
        let mut audit = LoadAuditLog::open(&data_dir);
        // Always release any previously loaded LLM BEFORE opening a new checkpoint so two
        // multi-GB models never coexist in host or unified GPU memory!
        if self.loaded.is_some() {
            self.loaded = None;
            audit.line("phase=0 unloaded previous LLM before loading new checkpoint");
        }
        audit.line(&format!(
            "phase=1 start path={} gpu_backend={} max_context={:?} co_residency={}",
            model_dir.display(),
            cfg.gpu_backend,
            cfg.max_context,
            cfg.co_residency
        ));
        tracing::info!(path = %model_dir.display(), ?cfg, "loading LLM");
        klearu_llm::set_runtime_max_context_override(cfg.max_context);
        // Apply or clear Co-Residency wired/expert caps (`24 GiB` wired / `12 GiB` expert
        // cache) so a 763B MoE leaves breathing room for HiDream / Wan / JEPA / Bark on 64 GiB Macs!
        if cfg.co_residency {
            klearu_accel::gpu::set_metal_max_wired_mb_override(Some(24_576));
            klearu_llm::set_vram_expert_cache_mb_override(Some(12_288));
        } else {
            klearu_accel::gpu::set_metal_max_wired_mb_override(None);
            klearu_llm::set_vram_expert_cache_mb_override(None);
        }
        let parsed_cache_mode = ExpertCacheMode::parse(&cfg.expert_cache_mode)
            .filter(|&m| m != ExpertCacheMode::Auto);
        klearu_llm::set_ds41_expert_cache_mode_override(parsed_cache_mode);
        klearu_llm::set_ds41_cold_skip_thresh_override(parse_cold_skip_thresh(&cfg.cold_skip_thresh));
        klearu_llm::set_ds41_s3fifo_override(Some(cfg.s3fifo));
        klearu_llm::set_ds41_adaptive_k_override(Some(cfg.adaptive_k));
        // Pass `Some(true)` only when user explicitly enabled router_prefetch; `None` lets
        // the engine auto-enable it when a pre-packed `.kdsx` sidecar is attached!
        klearu_llm::set_ds41_router_prefetch_override(if cfg.router_prefetch { Some(true) } else { None });
        klearu_llm::set_ds41_expert_sidecar_override(
            cfg.expert_sidecar_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        );
        klearu_llm::set_ds41_expert_mask_override(
            cfg.expert_mask_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        );
        let mut pipeline = Pipeline::from_dir(model_dir)
            .map_err(|e| DesktopError::engine(format!("load pipeline: {e}")))?;
        {
            let mcfg = &pipeline.model.config;
            let mut mode_str = String::new();
            if mcfg.is_deepseek_v41() {
                let (mut sw, mut full, mut reidx, mut reuse) = (0usize, 0usize, 0usize, 0usize);
                for i in 0..mcfg.num_layers {
                    match mcfg.csa2_layer_mode(i) {
                        klearu_llm::config::Csa2LayerMode::SlidingWindow => sw += 1,
                        klearu_llm::config::Csa2LayerMode::Full => full += 1,
                        klearu_llm::config::Csa2LayerMode::Reindex => reidx += 1,
                        klearu_llm::config::Csa2LayerMode::Reuse => reuse += 1,
                    }
                }
                mode_str = format!(" csa2(sw={sw},full={full},reidx={reidx},reuse={reuse})");
            }
            audit.line(&format!(
                "phase=2 cpu_pipeline_loaded model_type={:?} is_ds41={} layers={} hidden={} vocab={} head_dim={} max_seq={} runtime_max_seq={}{mode_str}",
                mcfg.model_type,
                mcfg.is_deepseek_v41(),
                mcfg.num_layers,
                mcfg.hidden_size,
                mcfg.vocab_size,
                mcfg.head_dim,
                mcfg.max_seq_len,
                pipeline.model.max_context_len(),
            ));
            if let Some(ref ds) = pipeline.model.deepseek_v41 {
                if let Some(ref s) = ds.load_summary {
                    let hist: Vec<String> = s
                        .dtype_histogram
                        .iter()
                        .map(|(k, v)| format!("{k}:{v}"))
                        .collect();
                    audit.line(&format!(
                        "phase=2b ds41_audit shards={} tensors={} archive={:.2}GB mmap_mode={} mmap_lin={} ram_lin(fp8={},fp4={},bf16={},f32={}) embed(mmap={}MB,ram={}MB) backbone_ram={}MB routed(mmap={:.2}GB,ram={:.2}GB) engram(tables={},mmap={:.2}GB) skipped={} dtypes=[{}] sample_skipped={:?}",
                        s.shards,
                        s.total_tensors,
                        s.total_archive_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        s.mmap_mode,
                        s.mmap_linears,
                        s.fp8_ram_linears,
                        s.mxfp4_ram_linears,
                        s.bf16_ram_linears,
                        s.f32_ram_linears,
                        s.embed_mmap_bytes / (1024 * 1024),
                        s.embed_ram_bytes / (1024 * 1024),
                        s.backbone_ram_bytes / (1024 * 1024),
                        s.routed_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        s.routed_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        s.engram_mmap_tables,
                        s.engram_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        s.skipped_count,
                        hist.join(","),
                        s.sample_skipped_names,
                    ));
                }
            }
        }

        let mut template = ChatTemplate::detect(model_dir)
            .map_err(|e| DesktopError::engine(format!("detect chat template: {e}")))?;
        let has_explicit_chat_template = ChatTemplate::has_explicit_template(model_dir);
        let dir_name_lc = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let dir_looks_base = dir_name_lc.ends_with("-base")
            || dir_name_lc.ends_with("_base")
            || dir_name_lc.contains("-base-")
            || dir_name_lc.contains("_base_");
        let is_base_model = dir_looks_base || !has_explicit_chat_template;
        let is_deepseek_v41 = pipeline.model.config.is_deepseek_v41();
        if is_deepseek_v41 && template == ChatTemplate::Raw {
            template = ChatTemplate::DeepSeekV41;
        } else if template == ChatTemplate::Raw && pipeline.model.config.is_qwen_family() {
            template = ChatTemplate::ChatML;
        }
        if is_base_model {
            tracing::warn!(
                path = %model_dir.display(),
                has_explicit_chat_template,
                dir_looks_base,
                ?template,
                "Loaded LLM checkpoint appears to be a pretrained Base completion model (no explicit chat_template or Base folder name); Base models continue text rather than following chat turns. Use the Instruct/post-trained checkpoint (e.g. Qwen/Qwen3.5-0.8B, not Qwen/Qwen3.5-0.8B-Base) for chat."
            );
        }
        let is_qwen35 = pipeline.model.config.is_qwen35();
        let supports_think_tags = template == ChatTemplate::DeepSeekV41
            || (template == ChatTemplate::ChatML
                && (pipeline.model.config.is_qwen3()
                    || is_qwen35
                    || pipeline
                        .tokenizer
                        .encode("<think>")
                        .ok()
                        .is_some_and(|ids| ids.len() == 1)));

        // 1. Optional distilled Bilinear MLP checkpoint (`.kbl1`) — skipped for DeepSeek-V4.1 MoE.
        let mut bilinear_layers = 0usize;
        if !is_deepseek_v41 {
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
        }

        // 2. Leech Λ24 or E8 lattice quantization (with optional Compact WY), or
        //    standalone Compact WY pre-conditioning when `wy_rank > 0`.
        //    For DeepSeek-V4.1 MoE checkpoints, Leech 2.5/1.5-bit quantizes ONLY the dense
        //    backbone (attention + shared expert + dense MLP + lm_head, ~30s) so ~8-9 GB of
        //    unified RAM is freed for hot routed experts while skipping the 450 GB routed bank.
        let requested_mode = normalize_quant_mode(&cfg.quant_mode);
        let mut ds41_backbone_leech_label: Option<&'static str> = None;
        if is_deepseek_v41 && matches!(requested_mode, "leech_2_5" | "leech_1_5") {
            let bits = if requested_mode == "leech_2_5" {
                LeechBits::Bit2_5
            } else {
                LeechBits::Bit1_5
            };
            if let Some(summary) = pipeline.model.quantize_deepseek_backbone_to_leech(bits) {
                let total_quantized =
                    summary.attn_tensors_quantized + summary.expert_tensors_quantized;
                if total_quantized > 0 {
                    ds41_backbone_leech_label = Some(if requested_mode == "leech_2_5" {
                        "Leech 2.5b Backbone"
                    } else {
                        "Leech 1.5b Backbone"
                    });
                    audit.line(&format!(
                        "phase=3b ds41_backbone_leech bits={} matrices={} (attn={}, shared={}) before={}MB after={}MB",
                        bits.effective_bpw(),
                        total_quantized,
                        summary.attn_tensors_quantized,
                        summary.expert_tensors_quantized,
                        summary.bytes_before / (1024 * 1024),
                        summary.bytes_after / (1024 * 1024),
                    ));
                }
            }
        }
        let mode = if is_deepseek_v41 {
            "none"
        } else {
            requested_mode
        };
        let wy_rank = if is_deepseek_v41 { 0 } else { cfg.wy_rank };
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

        let mut eos = detect_eos_tokens(model_dir);
        let push_single_tok_eos = |tok_str: &str, eos_vec: &mut Vec<u32>| {
            if let Ok(ids) = pipeline.tokenizer.encode(tok_str) {
                if ids.len() == 1 && !eos_vec.contains(&ids[0]) {
                    eos_vec.push(ids[0]);
                }
            }
        };
        match template {
            ChatTemplate::ChatML => {
                // Guarantee ChatML turn-end (`<|im_end|>`), `<|endoftext|>`, and `<|im_start|>`
                // stop generation cleanly even when `generation_config.json` is absent or only
                // lists one, preventing hallucinated synthetic user turns.
                push_single_tok_eos("<|im_end|>", &mut eos);
                push_single_tok_eos("<|endoftext|>", &mut eos);
                push_single_tok_eos("<|im_start|>", &mut eos);
            }
            ChatTemplate::Llama3 => {
                push_single_tok_eos("<|eot_id|>", &mut eos);
            }
            ChatTemplate::DeepSeekV41 => {
                push_single_tok_eos("<｜end▁of▁sentence｜>", &mut eos);
                push_single_tok_eos("<｜User｜>", &mut eos);
            }
            _ => {}
        }
        tracing::info!(
            ?template,
            ?eos,
            supports_think_tags,
            is_qwen35,
            is_deepseek_v41,
            is_base_model,
            "configured LLM chat template and EOS stop tokens"
        );
        let hidden_size = pipeline.model.config.hidden_size;
        let num_layers = pipeline.model.config.num_layers;
        let mut quant_label = if is_deepseek_v41 {
            let engram_gb = pipeline.model.engram_mmap_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let routed_mmap_gb = pipeline
                .model
                .deepseek_v41
                .as_ref()
                .map_or(0.0, |ds| {
                    ds.routed_expert_mmap_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                });
            let kds41_lbl = pipeline.model.deepseek_compressed_mode_label();
            let backbone_tag = ds41_backbone_leech_label
                .map(|b| format!(" + {b}"))
                .unwrap_or_default();
            if let Some(comp) = kds41_lbl {
                Some(format!("{comp}{backbone_tag}"))
            } else {
                match (routed_mmap_gb >= 0.1, engram_gb >= 0.1) {
                    (true, true) => Some(format!(
                        "FP8/MXFP4{backbone_tag} · Experts {routed_mmap_gb:.1}GB mmap + VRAM LRU · Engram {engram_gb:.1}GB"
                    )),
                    (true, false) => Some(format!(
                        "FP8/MXFP4{backbone_tag} · Experts {routed_mmap_gb:.1}GB mmap + VRAM LRU"
                    )),
                    (false, true) => Some(format!(
                        "FP8/MXFP4{backbone_tag} · Engram {engram_gb:.1}GB mmap"
                    )),
                    (false, false) => Some(format!("FP8 / MXFP4 (DeepSeek-V4.1){backbone_tag}")),
                }
            }
        } else {
            cfg.quant_label()
        };

        let gpu_pref = normalize_gpu_backend(&cfg.gpu_backend);
        let (loaded_pipeline, device_label) = {
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            {
                if gpu_pref != "cpu" {
                    if let Some(backend) = GpuLlmBackend::parse(&gpu_pref) {
                        match backend.open() {
                            Ok(dev) => {
                                audit.line(&format!(
                                    "phase=4 gpu_upload_start device={} backend={:?}",
                                    dev.device_name(),
                                    dev.backend_kind()
                                ));
                                match GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model) {
                                    Ok(gpu_model) => {
                                        let (emb_mb, rope_mb, layers_mb, lm_head_mb) =
                                            gpu_model.vram_breakdown_mb();
                                        let (wired_mb, max_wired_mb) = gpu_model.wired_memory_mb();
                                        let use_q2 = gpu_model.uses_q2_expert_cache();
                                        let has_mtp = gpu_model.has_dspark_mtp();
                                        let kv_budget_mb: usize = std::env::var("KLEARU_LLM_GPU_KV_BUDGET_MB")
                                            .ok()
                                            .and_then(|s| s.trim().parse::<usize>().ok())
                                            .unwrap_or(2048);
                                        let requested_seq = gpu_model
                                            .rope_max_seq()
                                            .min(klearu_llm::runtime_max_context_cap());
                                        let kv_max_seq = std::env::var("KLEARU_LLM_GPU_MAX_SEQ")
                                            .ok()
                                            .and_then(|s| s.trim().parse::<usize>().ok())
                                            .filter(|&n| n > 0)
                                            .unwrap_or_else(|| {
                                                gpu_model.recommended_kv_max_seq(
                                                    requested_seq,
                                                    kv_budget_mb.saturating_mul(1024 * 1024),
                                                )
                                            });
                                        audit.line(&format!(
                                            "phase=5 gpu_weights_uploaded total_vram={}MB (emb={}MB, rope={}MB, layers={}MB, lm_head={}MB) wired={}MB/{}MB q2_cache={use_q2} dspark_mtp={has_mtp} kv_per_tok={}B requested_seq={} capped_kv_seq={} kv_budget={}MB",
                                            gpu_model.vram_weight_bytes() / (1024 * 1024),
                                            emb_mb,
                                            rope_mb,
                                            layers_mb,
                                            lm_head_mb,
                                            wired_mb,
                                            max_wired_mb,
                                            gpu_model.kv_bytes_per_token(),
                                            requested_seq,
                                            kv_max_seq,
                                            kv_budget_mb
                                        ));
                                        match gpu_model.new_kv_cache(kv_max_seq) {
                                            Ok(kv) => {
                                                let base_kind = match format!("{:?}", dev.backend_kind()).as_str() {
                                                    "Cuda" => "CUDA",
                                                    "Hip" => "HIP",
                                                    "Metal" => "Metal",
                                                    _ => "GPU",
                                                };
                                                let kind_label = if gpu_model.is_wired_residency() {
                                                    if cfg.co_residency {
                                                        format!("{base_kind} · Wired 24GB")
                                                    } else {
                                                        format!("{base_kind} · Wired")
                                                    }
                                                } else {
                                                    base_kind.to_string()
                                                };
                                                if is_deepseek_v41 {
                                                    let mut extra = Vec::new();
                                                    match gpu_model.expert_cache_mode() {
                                                        ExpertCacheMode::Q2 => extra.push("Wired Q2"),
                                                        ExpertCacheMode::T158 => extra.push("Wired T158"),
                                                        ExpertCacheMode::Mixed => extra.push("Wired Mixed"),
                                                        _ if use_q2 => extra.push("Wired Q2"),
                                                        _ => {}
                                                    }
                                                    if has_mtp {
                                                        extra.push("DSpark MTP");
                                                    }
                                                    if !extra.is_empty() {
                                                        let suffix = extra.join(" · ");
                                                        quant_label = Some(match quant_label.take() {
                                                            Some(base) => format!("{base} · {suffix}"),
                                                            None => suffix,
                                                        });
                                                    }
                                                }
                                                let kv_mb = kv.memory_bytes() / (1024 * 1024);
                                                tracing::info!(
                                                    backend = %kind_label,
                                                    device = dev.device_name(),
                                                    ordinal = dev.device_ordinal(),
                                                    vram_mb = gpu_model.vram_weight_bytes() / (1024 * 1024),
                                                    wired_mb,
                                                    max_wired_mb,
                                                    use_q2,
                                                    has_mtp,
                                                    kv_mb,
                                                    engram_mmap_mb = gpu_model.engram_mmap_bytes() / (1024 * 1024),
                                                    kv_max_seq = kv.max_seq(),
                                                    "loaded LLM onto GPU"
                                                );
                                                let Pipeline { model: _drop_cpu, tokenizer } = pipeline;
                                                drop(_drop_cpu);
                                                audit.line(&format!(
                                                    "phase=6 complete backend={kind_label} kv_vram={kv_mb}MB kv_max_seq={} cpu_model_dropped=true",
                                                    kv.max_seq()
                                                ));
                                                (
                                                    LoadedPipeline::Gpu {
                                                        model: gpu_model,
                                                        kv,
                                                        tokenizer,
                                                        cached_tokens: Vec::new(),
                                                    },
                                                    kind_label,
                                                )
                                            }
                                            Err(e) => {
                                                audit.line(&format!("phase=5b gpu_kv_failed err={e}; falling back to CPU"));
                                                tracing::warn!(error = %e, "GPU KV cache allocation failed; falling back to CPU");
                                                (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        audit.line(&format!("phase=4b gpu_upload_failed err={e}; falling back to CPU"));
                                        tracing::warn!(error = %e, "GPU LLM weight upload failed; falling back to CPU");
                                        (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
                                    }
                                }
                            }
                            Err(e) => {
                                if gpu_pref == "auto" {
                                    tracing::debug!(error = %e, "no Metal/CUDA/HIP GPU detected for LLM; using CPU");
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
            #[cfg(not(any(feature = "cuda", feature = "hip", target_os = "macos")))]
            {
                if !matches!(gpu_pref.as_str(), "auto" | "cpu") {
                    tracing::warn!(
                        backend = %gpu_pref,
                        "LLM GPU backend requested, but klearu-desktop was built without `metal`/`cuda`/`hip` features; using CPU"
                    );
                }
                (LoadedPipeline::Cpu(pipeline), "CPU".to_string())
            }
        };

        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        let prewarm_handle = if is_deepseek_v41 && cfg.prewarm_hot_experts {
            if let LoadedPipeline::Gpu { ref model, .. } = loaded_pipeline {
                if let Some(handle) = model.create_prewarm_handle() {
                    let manifest_path = hot_experts_manifest_path(&data_dir, model_dir);
                    let manifest_opt = HotExpertManifest::load(&manifest_path)
                        .ok()
                        .filter(|m| !m.entries.is_empty())
                        .or_else(|| model.default_bias_hot_expert_manifest(96));
                    if let Some(manifest) = manifest_opt {
                        let bg_handle = handle.clone();
                        let _ = std::thread::Builder::new()
                            .name("klearu-ds41-prewarm".into())
                            .spawn(move || {
                                let t0 = std::time::Instant::now();
                                match bg_handle.prewarm_from_manifest(&manifest, None) {
                                    Ok(n) if n > 0 => tracing::info!(
                                        experts = n,
                                        secs = format!("{:.2}", t0.elapsed().as_secs_f64()),
                                        "background pre-warmed DeepSeek-V4.1 wired expert pool"
                                    ),
                                    Ok(_) => {}
                                    Err(e) => tracing::debug!(error = %e, "background pre-warm stopped"),
                                }
                            });
                        Some(handle)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let loaded = Loaded {
            pipeline: loaded_pipeline,
            template,
            eos,
            supports_think_tags,
            is_qwen35,
            is_deepseek_v41,
            is_base_model,
            model_dir: model_dir.to_path_buf(),
            data_dir,
            hidden_size,
            num_layers,
            quant_label,
            wy_rank,
            tropical_kv: tropical_kv_active,
            bilinear_layers,
            device_label,
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            prewarm_handle,
        };
        self.loaded = Some(loaded);
        Ok(self.status())
    }

    pub fn unload(&mut self) {
        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        if let Some(ref loaded) = self.loaded {
            if let Some(ref h) = loaded.prewarm_handle {
                h.cancel();
            }
            if loaded.is_deepseek_v41 {
                if let LoadedPipeline::Gpu { ref model, .. } = loaded.pipeline {
                    persist_hot_experts_manifest(
                        model,
                        &loaded.data_dir,
                        &loaded.model_dir,
                        self.incognito.load(Ordering::SeqCst),
                    );
                }
            }
        }
        self.loaded = None;
    }

    pub fn abort_handle(&self) -> Arc<AtomicBool> { Arc::clone(&self.abort) }

    pub fn hidden_size(&self) -> Option<usize> {
        self.loaded.as_ref().map(|l| l.hidden_size)
    }

    pub fn num_layers(&self) -> Option<usize> {
        self.loaded.as_ref().map(|l| l.num_layers)
    }

    /// Whether the currently loaded checkpoint is a DeepSeek-V4.1-Flash MoE model.
    pub fn is_deepseek_v41(&self) -> bool {
        self.loaded.as_ref().is_some_and(|l| l.is_deepseek_v41)
    }

    /// Exact allocated KV-cache / RoPE sequence capacity of the currently loaded model.
    pub fn max_context_len(&self) -> Option<usize> {
        let loaded = self.loaded.as_ref()?;
        Some(match &loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => pipeline.model.max_context_len(),
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu { kv, .. } => kv.max_seq(),
        })
    }

    /// Compute empirical RMS of token embeddings of the loaded model
    /// so `WorldToLlmPrefixProjector` auto-matches the exact embedding scale of
    /// DeepSeek-V4.1 / Qwen / Llama / Mistral on both CPU and GPU (Metal / CUDA / HIP).
    pub fn embedding_rms(&self) -> Option<f32> {
        let loaded = self.loaded.as_ref()?;
        match &loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => {
                let rms = pipeline.model.embedding_rms(64);
                if rms.is_finite() && rms > 0.0 {
                    Some(rms)
                } else {
                    None
                }
            }
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu { model, .. } => {
                let rms = model.embedding_rms();
                if rms.is_finite() && rms > 0.0 {
                    Some(rms)
                } else {
                    None
                }
            }
        }
    }

    /// Return the mean **Layer-0 token embedding** (`[hidden_size]`) for `text` directly from
    /// the loaded model's `embed_tokens` table (without running transformer layers or disturbing
    /// KV caches), used to train `WorldToLlmPrefixProjector` in the true Layer-0 embedding space
    /// rather than Layer-L post-final-norm unembedding space.
    pub fn embed_text_layer0_mean(&self, text: &str) -> Option<Vec<f32>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let loaded = self.loaded.as_ref()?;
        match &loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => {
                let ids = pipeline.tokenizer.encode(trimmed).ok()?;
                if ids.is_empty() {
                    return None;
                }
                let emb = pipeline.model.embed_token_ids_mean(&ids);
                (!emb.is_empty() && emb.iter().all(|v| v.is_finite())).then_some(emb)
            }
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu { .. } => None,
        }
    }

    /// Encode `text` into a mean-pooled semantic embedding using the loaded local LLM
    /// (`DeepSeek-V4.1-Flash` / `Qwen2` / `Qwen2.5` / `Qwen3` / `Qwen3.5` / `Llama-3`)
    /// on CPU or GPU (Metal / CUDA / HIP) without disturbing active chat KV cache.
    ///
    /// Extracts a mid-to-late semantic layer `(3 * num_layers) / 4` (when `num_layers >= 4`)
    /// matching HiDream-style LLM text conditioning, returning `(embedding, arch_label)`.
    pub fn encode_text_embedding(&mut self, text: &str) -> Option<(Vec<f32>, &'static str)> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let loaded = self.loaded.as_mut()?;
        let arch_label_for = |cfg: &klearu_llm::LlmConfig| -> &'static str {
            if cfg.is_deepseek_v41() {
                "DeepSeek-V4.1-Flash"
            } else if cfg.is_qwen35() {
                "Qwen3.5-LLM"
            } else if cfg.is_qwen3() {
                "Qwen3-LLM"
            } else if cfg.is_qwen2() {
                "Qwen2-LLM"
            } else {
                "Local-LLM"
            }
        };
        match &mut loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => {
                let ids = pipeline.tokenizer.encode(trimmed).ok()?;
                if ids.is_empty() {
                    return None;
                }
                let n_layers = pipeline.model.config.num_layers;
                let extract_layer = if n_layers >= 4 {
                    Some((n_layers * 3) / 4)
                } else {
                    None
                };
                let emb = pipeline.model.encode_text_embedding(&ids, extract_layer);
                let arch_label = arch_label_for(&pipeline.model.config);
                Some((emb, arch_label))
            }
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu {
                model, tokenizer, ..
            } => {
                let ids = tokenizer.encode(trimmed).ok()?;
                if ids.is_empty() {
                    return None;
                }
                let n_layers = model.config().num_layers;
                let extract_layer = if n_layers >= 4 {
                    Some((n_layers * 3) / 4)
                } else {
                    None
                };
                let emb = model.encode_text_embedding(&ids, extract_layer).ok()?;
                let arch_label = arch_label_for(model.config());
                Some((emb, arch_label))
            }
        }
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
        on_token: F,
        on_response_hidden: H,
    ) -> Result<String>
    where
        F: FnMut(&str),
        H: FnMut(&[f32]),
    {
        self.stream_reply_with_progress(
            messages,
            sampler,
            steering_vec,
            alpha,
            None,
            on_token,
            on_response_hidden,
            |_, _, _, _| {},
        )
    }

    /// Full-featured streaming reply with:
    /// - **Incremental KV prefix caching** (`kv.truncate(lcp, ...)` across multi-turn conversations)
    ///   plus persistent disk KV prefix snapshots (`<data_dir>/kv_prefixes/*.kdskv`) for instant
    ///   cold-start system-prompt restoration.
    /// - **Live prefill layer progress** (`stage = "prefill"`) and decode speed/speculation
    ///   telemetry (`stage = "decode"` / `"summary"`).
    /// - **Lossless Shared-Expert Self-Speculative Decoding** on DeepSeek-V4.1 GPU models
    ///   (`spec_draft_k_override` or `KLEARU_DS41_SPEC_DRAFT_K`, default `4`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_reply_with_progress<F, H, P>(
        &mut self,
        messages: Vec<WireMessage>,
        sampler: LlmSamplerInput,
        steering_vec: &[f32],
        alpha: f32,
        spec_draft_k_override: Option<usize>,
        mut on_token: F,
        mut on_response_hidden: H,
        mut on_progress: P,
    ) -> Result<String>
    where
        F: FnMut(&str),
        H: FnMut(&[f32]),
        P: FnMut(&str, usize, usize, Option<String>),
    {
        let Some(loaded) = self.loaded.as_mut() else {
            return Err(DesktopError::NotLoaded("llm"));
        };
        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        struct PrewarmPauseGuard(Option<Ds41PrewarmHandle>);
        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        impl Drop for PrewarmPauseGuard {
            fn drop(&mut self) {
                if let Some(ref h) = self.0 {
                    h.set_paused(false);
                }
            }
        }
        #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
        let _prewarm_pause = {
            if let Some(ref h) = loaded.prewarm_handle {
                h.set_paused(true);
            }
            PrewarmPauseGuard(loaded.prewarm_handle.clone())
        };
        let is_ds41 = loaded.is_deepseek_v41;
        let is_incognito = self.incognito.load(Ordering::SeqCst);
        self.abort.store(false, Ordering::SeqCst);
        let abort = Arc::clone(&self.abort);

        let chat: Vec<ChatMessage> = messages.into_iter().map(WireMessage::to_chat).collect();
        let prompt = format_chat_prompt(
            &loaded.template,
            loaded.supports_think_tags,
            loaded.is_qwen35,
            &chat,
            sampler.enable_thinking,
        );
        let prefilled_open_think = prompt_prefills_open_think(&prompt);
        let mut emitted_open_think = false;
        let mut emit_tok = |tok: &str| {
            if prefilled_open_think && !emitted_open_think && !tok.is_empty() {
                emitted_open_think = true;
                let trimmed = tok.trim_start();
                if !(trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("<think>")) {
                    on_token("<think>\n");
                }
            }
            on_token(tok);
        };
        // Optional system-only prompt prefix for cross-session `.kdskv` disk snapshot reuse.
        let system_only_prompt = chat
            .first()
            .filter(|m| m.role == Role::System && !m.content.trim().is_empty())
            .map(|sys| {
                format_chat_prompt(
                    &loaded.template,
                    loaded.supports_think_tags,
                    loaded.is_qwen35,
                    std::slice::from_ref(sys),
                    sampler.enable_thinking,
                )
            });
        let default_max_tokens = match &loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => pipeline.model.max_context_len(),
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu { kv, .. } => kv.max_seq(),
        };
        let config = sampler.to_config_with_default_max(loaded.eos.clone(), default_max_tokens);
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
        let model_dir_ref = loaded.model_dir.clone();
        let data_dir_ref = loaded.data_dir.clone();
        let num_layers = loaded.num_layers;

        match &mut loaded.pipeline {
            LoadedPipeline::Cpu(pipeline) => pipeline
                .generate_streaming_steered(
                    &prompt,
                    &config,
                    &mut rng,
                    vec_ref,
                    effective_alpha,
                    |tok| {
                        emit_tok(tok);
                        !abort.load(Ordering::SeqCst)
                    },
                    |hidden| on_response_hidden(hidden),
                )
                .map(|raw| finalize_prefilled_think_text(prefilled_open_think, raw))
                .map_err(|e| DesktopError::engine(format!("generate: {e}"))),
            #[cfg(any(feature = "cuda", feature = "hip", target_os = "macos"))]
            LoadedPipeline::Gpu {
                model,
                kv,
                tokenizer,
                cached_tokens,
            } => {
                let input_ids = tokenizer
                    .encode(&prompt)
                    .map_err(|e| DesktopError::engine(format!("tokenize: {e}")))?;

                // Keep cached_tokens strictly synchronized with live kv length.
                if cached_tokens.len() != kv.len() {
                    cached_tokens.clear();
                }

                // 1. Compute live in-VRAM longest common prefix (LCP).
                let mut lcp = cached_tokens
                    .iter()
                    .zip(input_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();

                // Compute stable system-prompt token prefix (for cross-session `.kdskv` snapshots).
                let sys_prefix_len = system_only_prompt
                    .as_deref()
                    .and_then(|sp| tokenizer.encode(sp).ok())
                    .map(|sys_ids| {
                        sys_ids
                            .iter()
                            .zip(input_ids.iter())
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap_or(0);

                // 2. On cold start (lcp == 0), attempt instant disk restore of the system-prompt KV.
                let sys_cache_path = if sys_prefix_len >= 16 && sys_prefix_len < input_ids.len() {
                    Some(kv_prefix_cache_path(
                        &data_dir_ref,
                        &model_dir_ref,
                        &input_ids[..sys_prefix_len],
                    ))
                } else {
                    None
                };
                let mut loaded_from_disk_kv = false;
                if lcp == 0 {
                    if let Some(ref path) = sys_cache_path {
                        if path.exists() {
                            if let Ok(loaded_toks) = model.kv_load_prefix(kv, path) {
                                if loaded_toks.len() <= input_ids.len()
                                    && input_ids.starts_with(&loaded_toks)
                                {
                                    *cached_tokens = loaded_toks;
                                    lcp = cached_tokens.len();
                                    loaded_from_disk_kv = true;
                                    tracing::info!(
                                        reused_tokens = lcp,
                                        dspark_ready = model.can_dspark_draft(kv),
                                        path = %path.display(),
                                        "restored persistent disk KV prefix snapshot"
                                    );
                                } else {
                                    kv.reset();
                                    cached_tokens.clear();
                                }
                            }
                        }
                    }
                }

                // Always leave at least the final prompt token un-cached so we obtain its logits.
                let reuse_len = lcp
                    .min(kv.len())
                    .min(input_ids.len().saturating_sub(1));
                if reuse_len > 0 {
                    kv.truncate(reuse_len, &input_ids[..reuse_len]);
                    cached_tokens.truncate(reuse_len);
                } else {
                    kv.reset();
                    cached_tokens.clear();
                }

                let mut all_ids: Vec<u32> = input_ids.to_vec();
                let mut generated = Vec::new();

                let mut hidden = if input_ids.is_empty() {
                    let h = model
                        .decode_token_hidden(0, kv)
                        .map_err(|e| DesktopError::engine(format!("gpu decode: {e}")))?;
                    cached_tokens.push(0);
                    h
                } else {
                    let suffix_len = input_ids.len() - reuse_len;
                    let reuse_note = if reuse_len > 0 {
                        format!(" (reused {reuse_len} KV tok)")
                    } else {
                        String::new()
                    };
                    on_progress(
                        "prefill",
                        0,
                        num_layers,
                        Some(format!("Prefilling {suffix_len} tok{reuse_note}…")),
                    );

                    // Cold first turn (or after upgrading a stale legacy `KDSKV002` snapshot
                    // whose load was rejected) with a cacheable system prefix: prefill system
                    // prefix, persist `KDSKV003` (including DSpark MTP KV!) to disk (skipped in
                    // incognito!), then prefill the remaining user suffix seamlessly!
                    let should_save_sys = !self.incognito.load(Ordering::SeqCst)
                        && reuse_len == 0
                        && !loaded_from_disk_kv
                        && sys_cache_path.is_some()
                        && sys_prefix_len >= 16
                        && sys_prefix_len < input_ids.len();

                    if should_save_sys {
                        let sys_slice = &input_ids[..sys_prefix_len];
                        let user_slice = &input_ids[sys_prefix_len..];
                        let mut cb_sys = |layer: usize, total: usize| {
                            on_progress(
                                "prefill",
                                layer,
                                total,
                                Some(format!(
                                    "Prefilling system prefix ({} tok) · layer {layer}/{total}…",
                                    sys_slice.len()
                                )),
                            );
                        };
                        let _ = model
                            .forward_tokens_hidden_with_progress(sys_slice, kv, Some(&mut cb_sys))
                            .map_err(|e| DesktopError::engine(format!("gpu sys prefill: {e}")))?;
                        cached_tokens.extend_from_slice(sys_slice);
                        if let Some(ref path) = sys_cache_path {
                            if let Some(parent) = path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            if let Err(e) = model.kv_save_prefix(kv, path, sys_slice) {
                                tracing::debug!(error = %e, "failed to save disk KV prefix snapshot");
                            }
                        }
                        let mut cb_usr = |layer: usize, total: usize| {
                            on_progress(
                                "prefill",
                                layer,
                                total,
                                Some(format!(
                                    "Prefilling {} tok · layer {layer}/{total}…",
                                    user_slice.len()
                                )),
                            );
                        };
                        let h = model
                            .forward_tokens_hidden_with_progress(user_slice, kv, Some(&mut cb_usr))
                            .map_err(|e| DesktopError::engine(format!("gpu prefill: {e}")))?;
                        cached_tokens.extend_from_slice(user_slice);
                        h
                    } else {
                        let suffix = &input_ids[reuse_len..];
                        let mut cb = |layer: usize, total: usize| {
                            on_progress(
                                "prefill",
                                layer,
                                total,
                                Some(format!(
                                    "Prefilling {} tok{reuse_note} · layer {layer}/{total}…",
                                    suffix.len()
                                )),
                            );
                        };
                        let h = model
                            .forward_tokens_hidden_with_progress(suffix, kv, Some(&mut cb))
                            .map_err(|e| DesktopError::engine(format!("gpu prefill: {e}")))?;
                        cached_tokens.extend_from_slice(suffix);
                        h
                    }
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

                let max_new = config
                    .max_new_tokens
                    .min(kv.max_seq().saturating_sub(all_ids.len()));

                // Resolve speculative lookahead K (native DSpark MTP on DeepSeek-V4.1, fallback 4).
                // Works even when user feedback steering (`effective_alpha != 0`) is active!
                let spec_draft_k: usize = if model.supports_self_speculation() {
                    if let Some(k) = spec_draft_k_override {
                        k.min(8)
                    } else {
                        std::env::var("KLEARU_DS41_SPEC_DRAFT_K")
                            .ok()
                            .and_then(|s| s.trim().parse::<usize>().ok())
                            .map(|k| k.min(8))
                            .unwrap_or_else(|| model.recommended_speculative_draft_k())
                    }
                } else {
                    0
                };
                let steering_opt = (effective_alpha != 0.0).then_some((vec_ref, effective_alpha));

                let decode_t0 = std::time::Instant::now();
                let mut total_draft_proposed = 0usize;
                let mut total_draft_accepted = 0usize;
                let mut spec_steps = 0usize;
                let mut dspark_steps = 0usize;

                if max_new > 0 && !abort.load(Ordering::SeqCst) {
                    let first_tok = sample(&mut logits, &config.sampler, &all_ids, &mut rng);
                    if !config.eos_token_ids.contains(&first_tok) {
                        all_ids.push(first_tok);
                        generated.push(first_tok);
                        let tok_text = tokenizer
                            .decode(&[first_tok])
                            .map_err(|e| DesktopError::engine(format!("detokenize: {e}")))?;
                        emit_tok(&tok_text);

                        let mut pending_token = first_tok;
                        while generated.len() < max_new && !abort.load(Ordering::SeqCst) {
                            let remain = max_new - generated.len();
                            let kv_room = kv.max_seq().saturating_sub(kv.len() + 2);
                            let eff_spec_k = if spec_draft_k_override.is_none() {
                                model.adaptive_speculative_draft_k(spec_draft_k)
                            } else {
                                spec_draft_k
                            };
                            let k = eff_spec_k.min(remain.saturating_sub(1)).min(kv_room);

                            if k >= 1 {
                                // `pending_token` has NOT yet been fed into `kv`.
                                let outcome = model
                                    .speculative_decode_step_with_steering(
                                        pending_token,
                                        kv,
                                        k,
                                        &config.sampler,
                                        &all_ids,
                                        &config.eos_token_ids,
                                        &mut rng,
                                        steering_opt,
                                    )
                                    .map_err(|e| {
                                        DesktopError::engine(format!("gpu spec decode: {e}"))
                                    })?;
                                let n_acc = outcome.accepted_tokens.len();
                                // Exact contract: kv now contains [..., pending_token, accepted[0..n_acc-1]].
                                cached_tokens.push(pending_token);
                                if n_acc > 1 {
                                    cached_tokens
                                        .extend_from_slice(&outcome.accepted_tokens[..n_acc - 1]);
                                }
                                if cached_tokens.len() != kv.len() {
                                    cached_tokens.clear();
                                }
                                last_hidden = outcome.last_hidden;
                                total_draft_proposed += outcome.draft_proposed;
                                total_draft_accepted += outcome.draft_accepted;
                                spec_steps += 1;
                                if outcome.used_dspark_mtp {
                                    dspark_steps += 1;
                                }

                                let mut stop = false;
                                for &tok in &outcome.accepted_tokens {
                                    if config.eos_token_ids.contains(&tok) {
                                        stop = true;
                                        break;
                                    }
                                    all_ids.push(tok);
                                    generated.push(tok);
                                    let tok_text = tokenizer.decode(&[tok]).map_err(|e| {
                                        DesktopError::engine(format!("detokenize: {e}"))
                                    })?;
                                    emit_tok(&tok_text);
                                    if generated.len() >= max_new || abort.load(Ordering::SeqCst) {
                                        stop = true;
                                        break;
                                    }
                                }

                                let elapsed = decode_t0.elapsed().as_secs_f32().max(1e-3);
                                let tok_s = generated.len() as f32 / elapsed;
                                let avg_per_step =
                                    (generated.len().saturating_sub(1)) as f32 / spec_steps.max(1) as f32;
                                let spec_tag = if outcome.used_dspark_mtp {
                                    "dspark-mtp"
                                } else {
                                    "self-spec"
                                };
                                let detail = format!(
                                    "{tok_s:.1} tok/s · {spec_tag} {avg_per_step:.1}x ({total_draft_accepted}/{total_draft_proposed} draft)"
                                );
                                on_progress("decode", generated.len(), max_new, Some(detail));

                                if stop || n_acc == 0 {
                                    break;
                                }
                                pending_token = outcome.accepted_tokens[n_acc - 1];
                            } else {
                                // Standard 1-token autoregressive decode step.
                                hidden = model
                                    .decode_token_hidden(pending_token, kv)
                                    .map_err(|e| DesktopError::engine(format!("gpu decode: {e}")))?;
                                cached_tokens.push(pending_token);
                                last_hidden = hidden.clone();
                                if effective_alpha != 0.0 {
                                    for (h, &v) in hidden.iter_mut().zip(vec_ref.iter()) {
                                        *h += effective_alpha * v;
                                    }
                                }
                                logits = model
                                    .apply_lm_head(&hidden)
                                    .map_err(|e| DesktopError::engine(format!("gpu lm_head: {e}")))?;

                                let next_token =
                                    sample(&mut logits, &config.sampler, &all_ids, &mut rng);
                                if config.eos_token_ids.contains(&next_token) {
                                    break;
                                }
                                all_ids.push(next_token);
                                generated.push(next_token);
                                let tok_text = tokenizer.decode(&[next_token]).map_err(|e| {
                                    DesktopError::engine(format!("detokenize: {e}"))
                                })?;
                                emit_tok(&tok_text);
                                pending_token = next_token;

                                if generated.len() % 4 == 0 || generated.len() == max_new {
                                    let elapsed = decode_t0.elapsed().as_secs_f32().max(1e-3);
                                    let tok_s = generated.len() as f32 / elapsed;
                                    on_progress(
                                        "decode",
                                        generated.len(),
                                        max_new,
                                        Some(format!("{tok_s:.1} tok/s · {} tok", generated.len())),
                                    );
                                }
                            }
                        }
                    }
                }

                // Emit final summary telemetry line so UI retains exact speed, speculator, wired & cache stats.
                if !generated.is_empty() {
                    let elapsed = decode_t0.elapsed().as_secs_f32().max(1e-3);
                    let tok_s = generated.len() as f32 / elapsed;
                    let cache_note = model.vram_expert_cache_stats().map_or(String::new(), |st| {
                        let tot = st.hits + st.misses;
                        if tot > 0 {
                            let mode_lbl = match model.expert_cache_mode() {
                                ExpertCacheMode::Q2 => "Q2 LRU",
                                ExpertCacheMode::T158 => "T158 LRU",
                                ExpertCacheMode::Mixed => "Mixed LRU",
                                _ => "LRU",
                            };
                            let (pf_hits, _) = model.slab_prefetch_stats();
                            let pf_str = if pf_hits > 0 {
                                format!(" +{pf_hits}pf")
                            } else {
                                String::new()
                            };
                            let skips = model.cold_skip_count();
                            let skip_str = if skips > 0 {
                                format!(" -{skips}skip")
                            } else {
                                String::new()
                            };
                            format!(
                                " · {mode_lbl} {:.0}% hit{pf_str}{skip_str}",
                                100.0 * st.hits as f64 / tot as f64
                            )
                        } else {
                            String::new()
                        }
                    });
                    let spec_note = if spec_steps > 0 {
                        let avg = (generated.len().saturating_sub(1)) as f32 / spec_steps as f32;
                        let tag = if dspark_steps > 0 { "dspark-mtp" } else { "self-spec" };
                        format!(" · {tag} {avg:.1}x")
                    } else {
                        String::new()
                    };
                    let wired_note = if model.is_wired_residency() {
                        let (w_mb, w_max) = model.wired_memory_mb();
                        if w_max > 0 {
                            format!(" · wired {:.1}/{:.1}GB", w_mb as f64 / 1024.0, w_max as f64 / 1024.0)
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    on_progress(
                        "summary",
                        generated.len(),
                        generated.len(),
                        Some(format!(
                            "{tok_s:.1} tok/s ({} tok){spec_note}{cache_note}{wired_note}",
                            generated.len()
                        )),
                    );
                }

                if is_ds41 {
                    persist_hot_experts_manifest(model, &data_dir_ref, &model_dir_ref, is_incognito);
                }

                on_response_hidden(&last_hidden);
                let decoded = tokenizer
                    .decode(&generated)
                    .map_err(|e| DesktopError::engine(format!("detokenize: {e}")))?;
                Ok(finalize_prefilled_think_text(prefilled_open_think, decoded))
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

    #[test]
    fn unloaded_llm_state_behaves_cleanly() {
        let mut engine = LlmEngine::new();
        assert_eq!(engine.hidden_size(), None);
        assert_eq!(engine.num_layers(), None);
        assert_eq!(engine.embedding_rms(), None);
        let sampler = LlmSamplerInput {
            temperature: Some(0.6),
            top_k: Some(40),
            top_p: Some(0.95),
            repetition_penalty: Some(1.05),
            max_new_tokens: Some(8),
            seed: Some(1),
            enable_thinking: None,
        };
        let err = engine.stream_reply(
            vec![WireMessage {
                role: WireRole::User,
                content: "hello".into(),
            }],
            sampler,
            &[],
            0.0,
            |_| {},
            |_| {},
        );
        assert!(matches!(err, Err(DesktopError::NotLoaded("llm"))));
    }

    #[test]
    fn llm_accel_config_parses_max_context_setting_and_env() {
        let saved = std::env::var("KLEARU_LLM_MAX_CONTEXT").ok();
        std::env::remove_var("KLEARU_LLM_MAX_CONTEXT");

        let (store, dir) = temp_store("max-ctx");

        // 1. Default when neither env nor SQLite is set.
        assert_eq!(LlmAccelConfig::from_env().max_context, None);
        assert_eq!(LlmAccelConfig::from_memory(&store).max_context, None);

        // 2. Environment variable parsing: numeric >= 256, "max"/"model"/"full", and too-small ignored.
        std::env::set_var("KLEARU_LLM_MAX_CONTEXT", "16384");
        assert_eq!(LlmAccelConfig::from_env().max_context, Some(16384));
        assert_eq!(LlmAccelConfig::from_memory(&store).max_context, Some(16384));

        std::env::set_var("KLEARU_LLM_MAX_CONTEXT", "full");
        assert_eq!(LlmAccelConfig::from_env().max_context, Some(usize::MAX));

        std::env::set_var("KLEARU_LLM_MAX_CONTEXT", "128");
        assert_eq!(LlmAccelConfig::from_env().max_context, None);

        // 3. SQLite setting overrides env variable cleanly.
        std::env::set_var("KLEARU_LLM_MAX_CONTEXT", "4096");
        store.settings_set("llm.max_context", "32768").unwrap();
        assert_eq!(LlmAccelConfig::from_memory(&store).max_context, Some(32768));

        store.settings_set("llm.max_context", "max").unwrap();
        assert_eq!(
            LlmAccelConfig::from_memory(&store).max_context,
            Some(usize::MAX)
        );

        store.settings_set("llm.max_context", "model").unwrap();
        assert_eq!(
            LlmAccelConfig::from_memory(&store).max_context,
            Some(usize::MAX)
        );

        store.settings_set("llm.max_context", "default").unwrap();
        assert_eq!(LlmAccelConfig::from_memory(&store).max_context, None);

        store.settings_set("llm.max_context", "").unwrap();
        assert_eq!(LlmAccelConfig::from_memory(&store).max_context, None);

        // 4. LlmLoadStatus serde backward-compatibility + max_context_len roundtrip.
        let legacy: LlmLoadStatus = serde_json::from_str(
            r#"{"loaded":true,"model_dir":"/m","hidden_size":2048,"num_layers":24}"#,
        )
        .unwrap();
        assert_eq!(legacy.max_context_len, None);
        let serialized = serde_json::to_string(&legacy).unwrap();
        assert!(!serialized.contains("max_context_len"));

        let engine = LlmEngine::new();
        assert_eq!(engine.max_context_len(), None);

        match saved {
            Some(v) => std::env::set_var("KLEARU_LLM_MAX_CONTEXT", v),
            None => std::env::remove_var("KLEARU_LLM_MAX_CONTEXT"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_chat_prompt_applies_qwen_thinking_prefill_cleanly() {
        let msgs = vec![
            ChatMessage::system("You are Klearu."),
            ChatMessage::user("Hello, Klearu"),
        ];

        // Qwen3 / Qwen3.5 with Thinking OFF: closes empty <think> block immediately.
        let qwen3_no_think = format_chat_prompt(&ChatTemplate::ChatML, true, false, &msgs, Some(false));
        assert!(qwen3_no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let qwen35_no_think = format_chat_prompt(&ChatTemplate::ChatML, true, true, &msgs, Some(false));
        assert!(qwen35_no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Qwen3 with Thinking ON leaves assistant header open so Qwen3 emits `<think>`.
        let qwen3_think = format_chat_prompt(&ChatTemplate::ChatML, true, false, &msgs, Some(true));
        assert!(qwen3_think.ends_with("<|im_start|>assistant\n"));
        assert!(!qwen3_think.ends_with("<think>\n"));

        // Qwen3.5 with Thinking ON opens `<think>\n` per official Qwen3.5 chat_template.jinja.
        let qwen35_think = format_chat_prompt(&ChatTemplate::ChatML, true, true, &msgs, Some(true));
        assert!(qwen35_think.ends_with("<|im_start|>assistant\n<think>\n"));

        // Qwen3.5 with Thinking unspecified (`None`, e.g. Local Chat default) also closes `<think>`
        // matching Qwen3.5's official chat_template.jinja rather than leaving bare assistant header.
        let qwen35_default = format_chat_prompt(&ChatTemplate::ChatML, true, true, &msgs, None);
        assert!(qwen35_default.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Non-thinking ChatML (e.g. Qwen2.5) and Llama3 are untouched even when Some(false).
        let qwen25 = format_chat_prompt(&ChatTemplate::ChatML, false, false, &msgs, Some(false));
        assert!(qwen25.ends_with("<|im_start|>assistant\n"));
        assert!(!qwen25.contains("<think>"));

        let llama3 = format_chat_prompt(&ChatTemplate::Llama3, true, false, &msgs, Some(false));
        assert!(!llama3.contains("<think>"));

        // DeepSeek-V4.1 thinking ON vs OFF + Metal backend normalization
        let ds_think = format_chat_prompt(&ChatTemplate::DeepSeekV41, true, false, &msgs, Some(true));
        assert!(ds_think.contains("<｜System｜>Reasoning Effort: 75 (range 1-100,"));
        assert!(ds_think.ends_with("<｜Assistant｜><think>"));
        assert!(prompt_prefills_open_think(&ds_think));
        assert_eq!(
            finalize_prefilled_think_text(true, "reasoning...</think>Hello!".into()),
            "<think>\nreasoning...</think>Hello!"
        );
        assert_eq!(
            finalize_prefilled_think_text(true, "<think>already balanced</think>Hi".into()),
            "<think>already balanced</think>Hi"
        );
        let ds_no_think =
            format_chat_prompt(&ChatTemplate::DeepSeekV41, true, false, &msgs, Some(false));
        assert!(!ds_no_think.contains("Reasoning Effort:"));
        assert!(ds_no_think.contains("<｜System｜>"));
        assert!(ds_no_think.ends_with("<｜Assistant｜></think>"));
        assert!(!prompt_prefills_open_think(&ds_no_think));
        assert_eq!(normalize_gpu_backend("metal"), "metal");
        assert_eq!(normalize_gpu_backend("metal:1"), "metal:1");
        assert_eq!(normalize_gpu_backend("MPS"), "metal");

        // Lock-free abort handle flips independently of the engine mutex.
        let engine = LlmEngine::new();
        let abort = engine.abort_handle();
        let locked = parking_lot::Mutex::new(engine);
        let _guard = locked.lock();
        assert!(!abort.load(Ordering::SeqCst));
        abort.store(true, Ordering::SeqCst);
        assert!(abort.load(Ordering::SeqCst));
    }

    #[test]
    fn format_chat_prompt_supports_native_assistant_continuation_without_user_turn() {
        let sys_only = vec![ChatMessage::system("You are a helpful assistant.")];
        let sys_history = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("What catches your attention?"),
            ChatMessage::assistant("The cedar shadows are shifting gently in the light."),
        ];

        for msgs in [&sys_only, &sys_history] {
            let chatml = format_chat_prompt(&ChatTemplate::ChatML, true, true, msgs, Some(false));
            assert!(chatml.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

            let ds_direct =
                format_chat_prompt(&ChatTemplate::DeepSeekV41, true, false, msgs, Some(false));
            assert!(ds_direct.ends_with("<｜Assistant｜></think>"));

            let llama2 = format_chat_prompt(&ChatTemplate::Llama2, false, false, msgs, None);
            assert!(llama2.contains("<<SYS>>") && llama2.ends_with("[/INST] "));

            let llama3 = format_chat_prompt(&ChatTemplate::Llama3, false, false, msgs, None);
            assert!(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

            let zephyr = format_chat_prompt(&ChatTemplate::Zephyr, false, false, msgs, None);
            assert!(zephyr.ends_with("<|assistant|>\n"));

            let mistral =
                format_chat_prompt(&ChatTemplate::MistralInstruct, false, false, msgs, None);
            assert!(mistral.ends_with("[/INST]"));
        }
    }
}
