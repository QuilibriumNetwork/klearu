//! Diffusion engine.
//!
//! Two backends, picked per-request:
//!
//!   * **In-process** ([`generate_in_process`]) — calls
//!     `klearu_diffusion::pipeline::generate` directly against
//!     resident-in-memory `SdResidents`. The checkpoint is loaded once
//!     and reused across calls. No disk writes for the conditioning
//!     bias (passed as `Vec<f32>`) and the output bytes can be returned
//!     to the caller without ever touching the filesystem — this is the
//!     path that lets incognito mode generate images. Currently covers
//!     **txt2img only** (`req.input_path` / `mask_path` unset).
//!
//!   * **Subprocess** ([`generate`]) — spawns `sd_generate` for the
//!     paths the in-process pipeline doesn't yet cover (img2img, naive +
//!     native inpaint, full ControlNet workflows). Same stderr-parsing
//!     progress events as before.
//!
//! Callers pick the backend explicitly; the routing decision lives in
//! `commands::image`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use klearu_diffusion::pipeline::{
    self as kpipe, GenerateProgress as PipelineProgress, GenerateRequest as PipelineReq,
    LoadOptions, SdResidents,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;

use crate::error::{DesktopError, Result};

// ---- public API ------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiffusionConfig {
    /// Path to the `sd_generate` binary. If `None`, we'll try to auto-locate
    /// (env `KLEARU_SD_GENERATE`, sibling of current exe, target/{release,debug},
    /// then `which`).
    pub sd_generate_path: Option<PathBuf>,
    /// `--single-file FILE.safetensors` — the diffusion checkpoint.
    pub checkpoint: Option<PathBuf>,
    /// `--tokenizer FILE.json` (CLIP-L).
    pub tokenizer_l: Option<PathBuf>,
    /// `--tokenizer-2 FILE.json` (CLIP-G; SDXL only).
    pub tokenizer_g: Option<PathBuf>,
    /// T5-XXL tokenizer (`tokenizer.json`) — required for Flux checkpoints
    /// (Flux uses CLIP-L [= `tokenizer_l`] + T5).
    pub flux_t5_tokenizer: Option<PathBuf>,
    /// Separate Flux component files, used when the checkpoint is a
    /// transformer-only `.safetensors` (the standard BFL distribution) rather
    /// than an all-in-one bundle. Each is `None` if the bundle already has it.
    pub flux_vae: Option<PathBuf>,
    pub flux_clip_l: Option<PathBuf>,
    pub flux_t5: Option<PathBuf>,
    /// Companion components for a Krea 2 checkpoint (directory or single
    /// `.safetensors`/`.gguf` file). Unset paths check embedded tensors in a
    /// bundled checkpoint first, then beside the checkpoint, then the HF cache.
    pub krea2_text_encoder: Option<PathBuf>,
    pub krea2_tokenizer: Option<PathBuf>,
    pub krea2_vae: Option<PathBuf>,
    /// Comma/newline-separated list of Krea 2 LoRA `.safetensors` files
    /// (`PATH` or `PATH:STRENGTH`), merged before GPU upload.
    #[serde(default)]
    pub krea2_loras: Option<String>,
    /// `None`/"auto", "turbo", or "raw". Useful for renamed checkpoints.
    pub krea2_variant: Option<String>,
    /// Load Qwen3-VL on demand and drop it before denoising (~7 GB less peak RAM).
    #[serde(default)]
    pub krea2_offload_text_encoder: bool,
    /// Snap HiDream-O1 requests up to its 2048²-native resolution (~4× slower,
    /// sharper detail). When false, honors the requested width/height directly.
    #[serde(default)]
    pub hidream_snap_2048: bool,
    /// Output directory. Defaults to `~/.klearu/images/`.
    pub output_dir: Option<PathBuf>,
    /// Path to an AnimateDiff motion adapter `.safetensors` for video
    /// generation. E.g. `mm_sdxl_v10_beta.safetensors`.
    pub motion_adapter: Option<PathBuf>,
    /// Wan 2.2 checkpoint root — the directory holding `transformer/`, `vae/`,
    /// `text_encoder/`, `tokenizer/` and `scheduler/`. Its own video path,
    /// separate from the AnimateDiff one above: different model family,
    /// different loader, and it supports start/end frame conditioning.
    pub wan_root: Option<PathBuf>,

    // ---- exotic linear algebra & acceleration ------------------------------
    /// Weight quantization (`image.weight_quant`):
    /// `"bf16"` | `"q8"` | `"q4"` | `"svdq4"` | `"e8"` | `"svde8"` |
    /// `"leech2.5"` | `"leech1.5"` | `"svdleech2.5"` | `"svdleech1.5"`.
    #[serde(default)]
    pub weight_quant: Option<String>,
    /// Compact WY Householder outlier-alignment rank (`image.wy_rank`: `0` = off).
    #[serde(default)]
    pub wy_rank: usize,
    /// Text encoder quantization (`image.text_encoder_quant`):
    /// `"none"` | `"leech2.5"` | `"leech1.5"` | `"e8-3"` | `"e8-2"`.
    #[serde(default)]
    pub text_encoder_quant: Option<String>,
    /// Sub-quadratic attention acceleration (`image.exotic_attn`):
    /// `"none"` | `"maxvol"` | `"fmm"` | `"hss"`.
    #[serde(default)]
    pub exotic_attn: Option<String>,
    /// Rank for MaxVol/ACA, leaf size for FMM, or tile size for HSS (`image.exotic_attn_param`).
    #[serde(default)]
    pub exotic_attn_param: Option<usize>,
    /// AMG V-Cycle multi-frequency denoiser (`image.amg_denoise`):
    /// `"none"` or `"<levels>[:<blend>]"`, e.g. `"3:0.15"`.
    #[serde(default)]
    pub amg_denoise: Option<String>,
    /// System S Chebyshev band-selective wavelet latent shrinkage
    /// (`image.wavelet_smooth`): `"none"` / `"off"` or
    /// `"<scales>:<order>:<cutoff>:<gain>[:<tau>[:<end_frac>]]"`,
    /// e.g. `"3:16:0:1.0:0.005"`.
    #[serde(default)]
    pub wavelet_smooth: Option<String>,
    /// SD/SDXL DeepCache skip-branch reuse interval (`image.deepcache`: `0` = off, `2` / `3`).
    #[serde(default)]
    pub deepcache_interval: usize,
    /// Token Merging (ToMeSD) ratio (`image.tome_ratio`: e.g. `0.25`, `0.5`).
    #[serde(default)]
    pub tome_ratio: Option<f32>,
    /// GPU compute backend (`image.gpu_backend`):
    /// `None` / `"auto"` | `"metal"` | `"cuda"` | `"hip"` | `"cpu"`.
    #[serde(default)]
    pub gpu_backend: Option<String>,
    /// Temporal step-cache threshold for HiDream, Flux, and Krea 2
    /// (`image.temporal_cache_threshold`: e.g. `0.15`, `0.25`, `0.35`).
    #[serde(default)]
    pub temporal_cache_threshold: Option<f32>,
    /// Temporal cache extrapolator mode (`image.temporal_cache_mode`:
    /// `"aaa"` | `"loewner"` | `"taylor"`).
    #[serde(default)]
    pub temporal_cache_mode: Option<String>,
}

/// Process-wide tracker for `KLEARU_*` environment variables mutated by
/// [`DiffusionConfig::apply_runtime_env`], so clearing a Desktop UI setting
/// removes only variables previously set by Desktop (or explicitly set to off)
/// without races.
static DESKTOP_DIFFUSION_ENV_OWNED: std::sync::OnceLock<
    Mutex<std::collections::HashSet<&'static str>>,
> = std::sync::OnceLock::new();

impl DiffusionConfig {
    /// Load every `image.*` setting from SQLite, normalizing blank strings to
    /// `None` so clearing a field in the UI actually clears it.
    pub fn from_memory(memory: &crate::memory::MemoryStore) -> Self {
        let get = |k: &str| {
            memory
                .settings_get(k)
                .ok()
                .flatten()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let get_bool = |k: &str| {
            get(k).is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        };
        Self {
            sd_generate_path: get("image.sd_generate_path").map(PathBuf::from),
            checkpoint: get("image.checkpoint").map(PathBuf::from),
            tokenizer_l: get("image.tokenizer_l").map(PathBuf::from),
            tokenizer_g: get("image.tokenizer_g").map(PathBuf::from),
            flux_t5_tokenizer: get("image.flux_t5_tokenizer").map(PathBuf::from),
            flux_vae: get("image.flux_vae").map(PathBuf::from),
            flux_clip_l: get("image.flux_clip_l").map(PathBuf::from),
            flux_t5: get("image.flux_t5").map(PathBuf::from),
            krea2_text_encoder: get("image.krea2_text_encoder").map(PathBuf::from),
            krea2_tokenizer: get("image.krea2_tokenizer").map(PathBuf::from),
            krea2_vae: get("image.krea2_vae").map(PathBuf::from),
            krea2_loras: get("image.krea2_loras"),
            krea2_variant: get("image.krea2_variant"),
            krea2_offload_text_encoder: get_bool("image.krea2_offload_text_encoder"),
            hidream_snap_2048: get_bool("image.hidream_snap_2048"),
            output_dir: get("image.output_dir").map(PathBuf::from),
            motion_adapter: get("image.motion_adapter").map(PathBuf::from),
            wan_root: get("image.wan_root").map(PathBuf::from),
            weight_quant: get("image.weight_quant"),
            wy_rank: get("image.wy_rank")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            text_encoder_quant: get("image.text_encoder_quant"),
            exotic_attn: get("image.exotic_attn"),
            exotic_attn_param: get("image.exotic_attn_param")
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0),
            amg_denoise: get("image.amg_denoise"),
            wavelet_smooth: get("image.wavelet_smooth"),
            deepcache_interval: get("image.deepcache")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            tome_ratio: get("image.tome_ratio")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&r| r.is_finite() && r > 0.0),
            gpu_backend: get("image.gpu_backend"),
            temporal_cache_threshold: get("image.temporal_cache_threshold")
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&t| t.is_finite() && t > 0.0),
            temporal_cache_mode: get("image.temporal_cache_mode"),
        }
    }

    /// Canonical resident-cache signature fragment for load-time quantization
    /// settings (`weight_quant`, `wy_rank`, `text_encoder_quant`).
    ///
    /// Runtime-only knobs (`exotic_attn`, `amg_denoise`, `wavelet_smooth`,
    /// `deepcache_interval`, `tome_ratio`, `temporal_cache_threshold`,
    /// `temporal_cache_mode`) are deliberately excluded so changing them takes
    /// effect immediately without triggering a multi-GB resident reload.
    pub fn quant_signature(&self) -> String {
        let wq = self
            .weight_quant
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && !matches!(s.as_str(), "bf16" | "none" | "off"))
            .unwrap_or_else(|| "bf16".to_string());
        let teq = self
            .text_encoder_quant
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && !matches!(s.as_str(), "none" | "off"))
            .unwrap_or_else(|| "none".to_string());
        let gpu = self
            .gpu_backend
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && !matches!(s.as_str(), "auto" | "default"))
            .map(|s| if s == "rocm" { "hip".to_string() } else { s })
            .unwrap_or_else(|| "auto".to_string());
        format!("wq={wq}|wy={}|teq={teq}|gpu={gpu}", self.wy_rank)
    }

    /// Apply this config's exotic linear-algebra & acceleration knobs to the
    /// `KLEARU_*` process environment variables read by `klearu-diffusion`
    /// loaders and runtime kernels.
    ///
    /// Explicitly configured off-values (`"bf16"`, `"none"`, `"off"`, `"0"`)
    /// remove the corresponding env var; unset (`None` / `0`) fields only clear
    /// variables previously set by Desktop so CLI launch env vars still work.
    pub fn apply_runtime_env(&self) {
        let owned_lock = DESKTOP_DIFFUSION_ENV_OWNED
            .get_or_init(|| Mutex::new(std::collections::HashSet::new()));
        let mut owned = owned_lock.lock();

        let set_env = |owned: &mut std::collections::HashSet<&'static str>,
                       key: &'static str,
                       val: &str| {
            std::env::set_var(key, val);
            owned.insert(key);
        };
        let clear_env = |owned: &mut std::collections::HashSet<&'static str>,
                         key: &'static str,
                         force: bool| {
            if owned.remove(key) || force {
                std::env::remove_var(key);
            }
        };

        // 1. Transformer / UNet weight quantization (`KLEARU_WEIGHT_QUANT`)
        match self.weight_quant.as_deref() {
            Some(raw) => {
                let t = raw.trim().to_ascii_lowercase();
                if t.is_empty() || matches!(t.as_str(), "bf16" | "none" | "off") {
                    clear_env(&mut owned, "KLEARU_WEIGHT_QUANT", true);
                } else {
                    set_env(&mut owned, "KLEARU_WEIGHT_QUANT", &t);
                }
            }
            None => clear_env(&mut owned, "KLEARU_WEIGHT_QUANT", false),
        }

        // 2. Compact WY outlier-alignment rank (`KLEARU_WEIGHT_QUANT_WY`, `KLEARU_TEXT_ENCODER_WY`)
        if self.wy_rank > 0 {
            let s = self.wy_rank.to_string();
            set_env(&mut owned, "KLEARU_WEIGHT_QUANT_WY", &s);
            set_env(&mut owned, "KLEARU_TEXT_ENCODER_WY", &s);
        } else {
            clear_env(&mut owned, "KLEARU_WEIGHT_QUANT_WY", false);
            clear_env(&mut owned, "KLEARU_TEXT_ENCODER_WY", false);
        }

        // 3. Text encoder lattice quantization (`KLEARU_TEXT_ENCODER_LEECH`, `KLEARU_TEXT_ENCODER_E8`)
        match self.text_encoder_quant.as_deref() {
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "leech2.5" | "leech_2_5" | "leech-2.5" | "leech25" | "2.5" => {
                    set_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", "2.5");
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", true);
                }
                "leech1.5" | "leech_1_5" | "leech-1.5" | "leech15" | "1.5" => {
                    set_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", "1.5");
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", true);
                }
                "e8-3" | "e8_3" | "e83" | "3" => {
                    set_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", "3");
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", true);
                }
                "e8-2" | "e8_2" | "e82" | "2" => {
                    set_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", "2");
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", true);
                }
                "" | "none" | "off" => {
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", true);
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", true);
                }
                _ => {
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", false);
                    clear_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", false);
                }
            },
            None => {
                clear_env(&mut owned, "KLEARU_TEXT_ENCODER_LEECH", false);
                clear_env(&mut owned, "KLEARU_TEXT_ENCODER_E8", false);
            }
        }

        // 4. Exotic sub-quadratic / hierarchical attention (`KLEARU_EXOTIC_ATTN`, `KLEARU_HSS_ATTN`)
        match self.exotic_attn.as_deref() {
            Some(raw) => {
                let lower = raw.trim().to_ascii_lowercase();
                if lower.is_empty() || matches!(lower.as_str(), "none" | "off" | "0" | "false") {
                    clear_env(&mut owned, "KLEARU_EXOTIC_ATTN", true);
                    clear_env(&mut owned, "KLEARU_HSS_ATTN", true);
                } else if lower == "hss" {
                    let hss_val = match self.exotic_attn_param {
                        Some(tile) if tile > 0 => format!("{tile}:1"),
                        _ => "1".to_string(),
                    };
                    set_env(&mut owned, "KLEARU_HSS_ATTN", &hss_val);
                    clear_env(&mut owned, "KLEARU_EXOTIC_ATTN", true);
                } else if let Some(rest) = lower.strip_prefix("hss:") {
                    set_env(&mut owned, "KLEARU_HSS_ATTN", rest);
                    clear_env(&mut owned, "KLEARU_EXOTIC_ATTN", true);
                } else if matches!(lower.as_str(), "maxvol" | "maxvol_aca" | "aca") {
                    let mv_val = match self.exotic_attn_param {
                        Some(rank) if rank > 0 => format!("maxvol:{rank}"),
                        _ => "maxvol".to_string(),
                    };
                    set_env(&mut owned, "KLEARU_EXOTIC_ATTN", &mv_val);
                    clear_env(&mut owned, "KLEARU_HSS_ATTN", true);
                } else if lower == "fmm" {
                    let fmm_val = match self.exotic_attn_param {
                        Some(leaf) if leaf > 0 => format!("fmm:{leaf}"),
                        _ => "fmm".to_string(),
                    };
                    set_env(&mut owned, "KLEARU_EXOTIC_ATTN", &fmm_val);
                    clear_env(&mut owned, "KLEARU_HSS_ATTN", true);
                } else {
                    set_env(&mut owned, "KLEARU_EXOTIC_ATTN", &lower);
                    clear_env(&mut owned, "KLEARU_HSS_ATTN", true);
                }
            }
            None => {
                clear_env(&mut owned, "KLEARU_EXOTIC_ATTN", false);
                clear_env(&mut owned, "KLEARU_HSS_ATTN", false);
            }
        }

        // 5. AMG V-Cycle multi-frequency latent denoiser (`KLEARU_AMG_DENOISE`)
        match self.amg_denoise.as_deref() {
            Some(raw) => {
                let t = raw.trim().to_ascii_lowercase();
                if t.is_empty() || matches!(t.as_str(), "none" | "off" | "0" | "false") {
                    clear_env(&mut owned, "KLEARU_AMG_DENOISE", true);
                } else {
                    set_env(&mut owned, "KLEARU_AMG_DENOISE", &t);
                }
            }
            None => clear_env(&mut owned, "KLEARU_AMG_DENOISE", false),
        }

        // 5b. System S Chebyshev band-selective wavelet shrinkage (`KLEARU_WAVELET_SMOOTH`)
        match self.wavelet_smooth.as_deref() {
            Some(raw) => {
                let t = raw.trim().to_ascii_lowercase();
                if t.is_empty() || matches!(t.as_str(), "none" | "off" | "0" | "false") {
                    clear_env(&mut owned, "KLEARU_WAVELET_SMOOTH", true);
                } else {
                    set_env(&mut owned, "KLEARU_WAVELET_SMOOTH", &t);
                }
            }
            None => clear_env(&mut owned, "KLEARU_WAVELET_SMOOTH", false),
        }

        // 6. SD/SDXL DeepCache skip-branch reuse interval (`KLEARU_SD_DEEPCACHE`)
        if self.deepcache_interval >= 2 {
            let s = self.deepcache_interval.to_string();
            set_env(&mut owned, "KLEARU_SD_DEEPCACHE", &s);
        } else {
            clear_env(&mut owned, "KLEARU_SD_DEEPCACHE", false);
        }

        // 7. Token Merging ratio (`KLEARU_TOME_RATIO`)
        if let Some(r) = self.tome_ratio.filter(|&r| r.is_finite() && r > 0.0) {
            let s = format!("{r}");
            set_env(&mut owned, "KLEARU_TOME_RATIO", &s);
        } else {
            clear_env(&mut owned, "KLEARU_TOME_RATIO", false);
        }

        // 8. GPU compute backend (`KLEARU_GPU_BACKEND`)
        match self.gpu_backend.as_deref() {
            Some(raw) => {
                let t = raw.trim().to_ascii_lowercase();
                if t.is_empty() || matches!(t.as_str(), "auto" | "default") {
                    clear_env(&mut owned, "KLEARU_GPU_BACKEND", true);
                } else {
                    let norm = match t.as_str() {
                        "rocm" => "hip",
                        other => other,
                    };
                    set_env(&mut owned, "KLEARU_GPU_BACKEND", norm);
                }
            }
            None => clear_env(&mut owned, "KLEARU_GPU_BACKEND", false),
        }

        // 9. Temporal step cache for HiDream, Flux & Krea 2
        //    (`KLEARU_HIDREAM_TAYLOR`, `KLEARU_FLUX_TAYLOR`, `KLEARU_KREA2_TAYLOR`, `KLEARU_TAYLOR_MODE`)
        if let Some(thresh) = self
            .temporal_cache_threshold
            .filter(|&t| t.is_finite() && t > 0.0)
        {
            let s = format!("{thresh}");
            set_env(&mut owned, "KLEARU_HIDREAM_TAYLOR", &s);
            set_env(&mut owned, "KLEARU_FLUX_TAYLOR", &s);
            set_env(&mut owned, "KLEARU_KREA2_TAYLOR", &s);
            let mode = self
                .temporal_cache_mode
                .as_deref()
                .map(|m| m.trim().to_ascii_lowercase())
                .filter(|m| matches!(m.as_str(), "taylor" | "aaa" | "loewner"))
                .unwrap_or_else(|| "aaa".to_string());
            set_env(&mut owned, "KLEARU_TAYLOR_MODE", &mode);
        } else {
            clear_env(&mut owned, "KLEARU_HIDREAM_TAYLOR", false);
            clear_env(&mut owned, "KLEARU_FLUX_TAYLOR", false);
            clear_env(&mut owned, "KLEARU_KREA2_TAYLOR", false);
            clear_env(&mut owned, "KLEARU_TAYLOR_MODE", false);
        }
    }
}

/// Build the resident cache signature for SD/SDXL checkpoints, including
/// load-time quantization settings so changing quantization triggers reload.
pub fn sd_resident_signature(
    checkpoint: &Path,
    tokenizer_l: &Path,
    tokenizer_g: Option<&Path>,
    cfg: &DiffusionConfig,
) -> String {
    format!(
        "{}|{}|{}|{}",
        checkpoint.display(),
        tokenizer_l.display(),
        tokenizer_g.map(|p| p.display().to_string()).unwrap_or_default(),
        cfg.quant_signature(),
    )
}

/// Parse a comma-, semicolon-, or newline-separated Krea 2 LoRA setting into
/// typed specs (`PATH` or `PATH:STRENGTH`).
pub fn parse_krea2_lora_specs(
    raw: Option<&str>,
) -> Result<Vec<klearu_diffusion::krea2::lora::Krea2LoraSpec>> {
    let mut loras = Vec::new();
    if let Some(raw_list) = raw {
        for entry in raw_list.split([',', ';', '\n']) {
            let trimmed = entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            let spec = klearu_diffusion::krea2::lora::parse_lora_spec(trimmed)
                .map_err(|e| DesktopError::bad_input(format!("image.krea2_loras: {e}")))?;
            loras.push(spec);
        }
    }
    Ok(loras)
}

/// Readiness status for one companion file slot needed (or optionally used) by
/// the currently active checkpoint.
#[derive(Debug, Clone, Serialize)]
pub struct SlotStatus {
    /// Settings key (e.g. `"image.krea2_vae"`).
    pub key: String,
    /// Short user-facing title (e.g. `"VAE (image decoder)"`).
    pub label: String,
    /// Plain-English explanation of what this file is for.
    pub why: String,
    /// `"ok"` | `"auto"` | `"missing"` | `"invalid"` | `"optional"`
    pub state: String,
    /// Human-readable status pill text.
    pub status_text: String,
    /// Placeholder hint when empty.
    pub placeholder: String,
    pub accepts_file: bool,
    pub accepts_dir: bool,
    pub append: bool,
}

/// Lightweight, header-only summary of the currently configured image
/// checkpoint, surfaced in the desktop UI before any GPU allocation happens.
#[derive(Debug, Clone, Serialize)]
pub struct CheckpointInfo {
    /// `"krea2"` | `"flux"` | `"hidream"` | `"sd15"` | `"sdxl"` | `"unknown"` | `"none"`
    pub family: String,
    /// `"dir"` | `"safetensors"` | `"gguf"` | `"missing"` | `"none"`
    pub format: String,
    /// `"turbo"` | `"raw"` when `family == "krea2"`.
    pub krea2_variant: Option<String>,
    /// True when a single-file Krea 2 checkpoint embeds Qwen-Image VAE weights.
    pub has_embedded_vae: bool,
    /// True when a single-file Krea 2 checkpoint embeds Qwen3-VL text encoder weights.
    pub has_embedded_text_encoder: bool,
    /// True when companion FP8 scale tensors (`*.scale_weight`, `*.weight_scale*`) are present.
    pub has_scaled_fp8: bool,
    /// Number of configured Krea 2 LoRAs that parsed cleanly.
    pub lora_count: usize,
    /// First LoRA syntax or missing-file error, if any.
    pub lora_error: Option<String>,
    /// True when the checkpoint + every required companion slot is ready to generate.
    pub ready: bool,
    /// Only the companion slots that apply to this checkpoint family.
    pub slots: Vec<SlotStatus>,
}

fn slot_from_file_opt(
    key: &str,
    label: &str,
    why: &str,
    placeholder: &str,
    val: Option<&PathBuf>,
    bundled: bool,
    required: bool,
) -> SlotStatus {
    let (state, status_text) = if let Some(p) = val {
        if p.is_file() {
            ("ok".into(), "Configured".into())
        } else {
            ("invalid".into(), "File not found".into())
        }
    } else if bundled {
        ("auto".into(), "Included in checkpoint".into())
    } else if required {
        ("missing".into(), "Needed to generate".into())
    } else {
        ("optional".into(), "Optional".into())
    };
    SlotStatus {
        key: key.into(),
        label: label.into(),
        why: why.into(),
        state,
        status_text,
        placeholder: placeholder.into(),
        accepts_file: true,
        accepts_dir: false,
        append: false,
    }
}

/// Inspect the configured checkpoint headers without loading tensor payloads.
pub fn probe_checkpoint(cfg: &DiffusionConfig) -> CheckpointInfo {
    let (lora_count, lora_error) = match parse_krea2_lora_specs(cfg.krea2_loras.as_deref()) {
        Ok(specs) => {
            let missing = specs.iter().find(|s| !s.path.is_file());
            match missing {
                Some(m) => (specs.len(), Some(format!("LoRA file not found: {}", m.path.display()))),
                None => (specs.len(), None),
            }
        }
        Err(e) => (0, Some(e.to_string())),
    };

    let Some(ck) = cfg.checkpoint.as_ref() else {
        return CheckpointInfo {
            family: "none".into(),
            format: "none".into(),
            krea2_variant: None,
            has_embedded_vae: false,
            has_embedded_text_encoder: false,
            has_scaled_fp8: false,
            lora_count,
            lora_error,
            ready: false,
            slots: Vec::new(),
        };
    };
    if !ck.exists() {
        return CheckpointInfo {
            family: "unknown".into(),
            format: "missing".into(),
            krea2_variant: None,
            has_embedded_vae: false,
            has_embedded_text_encoder: false,
            has_scaled_fp8: false,
            lora_count,
            lora_error,
            ready: false,
            slots: Vec::new(),
        };
    }

    let format = if ck.is_dir() {
        "dir".to_string()
    } else if ck.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        "gguf".to_string()
    } else if ck.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("safetensors")) {
        "safetensors".to_string()
    } else {
        "file".to_string()
    };

    #[cfg(target_os = "macos")]
    {
        if klearu_diffusion::krea2::runner::is_krea2_checkpoint(ck) {
            use klearu_diffusion::krea2::runner::{
                probe_krea2_companions, CompanionResolution, Krea2LoadSpec, Krea2Variant,
            };
            let variant = match cfg.krea2_variant.as_deref() {
                Some("turbo") => "turbo",
                Some("raw") => "raw",
                _ => match klearu_diffusion::krea2::runner::detect_variant(ck) {
                    Krea2Variant::Turbo => "turbo",
                    Krea2Variant::Raw => "raw",
                },
            };
            let (has_embedded_vae, has_embedded_text_encoder, has_scaled_fp8) = if ck.is_file() {
                klearu_diffusion::weight::loader::ComponentTensors::open_file(ck)
                    .map(|c| {
                        let vae = klearu_diffusion::vae3d::weight::has_qwen_vae(&c);
                        let te = klearu_diffusion::krea2::text::has_qwen3_text(&c);
                        let fp8 = has_fp8_scales(&c);
                        (vae, te, fp8)
                    })
                    .unwrap_or((false, false, false))
            } else {
                let fp8 = klearu_diffusion::weight::loader::ComponentTensors::open_dir(&ck.join("transformer"))
                    .map(|c| has_fp8_scales(&c))
                    .unwrap_or(false);
                (false, false, fp8)
            };
            let spec = Krea2LoadSpec {
                checkpoint: ck.clone(),
                text_encoder: cfg.krea2_text_encoder.clone(),
                tokenizer: cfg.krea2_tokenizer.clone(),
                vae: cfg.krea2_vae.clone(),
                ..Default::default()
            };
            let comps = probe_krea2_companions(&spec);
            let map_res = |r: &CompanionResolution| -> (String, String) {
                match r {
                    CompanionResolution::Explicit(_) => ("ok".into(), "Configured".into()),
                    CompanionResolution::Embedded => ("auto".into(), "Embedded in checkpoint".into()),
                    CompanionResolution::Beside(_) => ("auto".into(), "Auto-found beside checkpoint".into()),
                    CompanionResolution::HfCache(_) => ("auto".into(), "Auto-found in HF cache".into()),
                    CompanionResolution::Invalid(msg) => ("invalid".into(), msg.clone()),
                    CompanionResolution::Missing => ("missing".into(), "Needed — pick file/dir or scan a folder".into()),
                }
            };
            let (te_state, te_text) = map_res(&comps.text_encoder);
            let (tok_state, tok_text) = map_res(&comps.tokenizer);
            let (vae_state, vae_text) = map_res(&comps.vae);
            let (lora_state, lora_text) = if let Some(err) = &lora_error {
                ("invalid".into(), err.clone())
            } else if lora_count > 0 {
                ("ok".into(), format!("{lora_count} active"))
            } else {
                ("optional".into(), "Optional".into())
            };
            let slots = vec![
                SlotStatus {
                    key: "image.krea2_text_encoder".into(),
                    label: "Text encoder (Qwen3-VL-4B)".into(),
                    why: "Turns your prompt into conditioning vectors for Krea 2.".into(),
                    state: te_state,
                    status_text: te_text,
                    placeholder: "auto — .safetensors, .gguf, or text_encoder/ dir".into(),
                    accepts_file: true,
                    accepts_dir: true,
                    append: false,
                },
                SlotStatus {
                    key: "image.krea2_tokenizer".into(),
                    label: "Tokenizer (Qwen tokenizer.json)".into(),
                    why: "Splits prompt text into token IDs for Qwen3-VL.".into(),
                    state: tok_state,
                    status_text: tok_text,
                    placeholder: "auto — tokenizer.json".into(),
                    accepts_file: true,
                    accepts_dir: false,
                    append: false,
                },
                SlotStatus {
                    key: "image.krea2_vae".into(),
                    label: "VAE (Qwen-Image image decoder)".into(),
                    why: "Decodes Krea 2 latents into final RGB pixels (Diffusers or ComfyUI naming).".into(),
                    state: vae_state,
                    status_text: vae_text,
                    placeholder: "auto — .safetensors, .gguf, or vae/ dir".into(),
                    accepts_file: true,
                    accepts_dir: true,
                    append: false,
                },
                SlotStatus {
                    key: "image.krea2_loras".into(),
                    label: "LoRAs / DoRAs".into(),
                    why: "Optional style/concept adapters merged at load time (path or path:strength).".into(),
                    state: lora_state,
                    status_text: lora_text,
                    placeholder: "optional — path[:strength], comma-separated (.safetensors)".into(),
                    accepts_file: false,
                    accepts_dir: false,
                    append: true,
                },
            ];
            let ready = slots.iter().all(|s| matches!(s.state.as_str(), "ok" | "auto" | "optional"));
            return CheckpointInfo {
                family: "krea2".into(),
                format,
                krea2_variant: Some(variant.into()),
                has_embedded_vae,
                has_embedded_text_encoder,
                has_scaled_fp8,
                lora_count,
                lora_error,
                ready,
                slots,
            };
        }
        if klearu_diffusion::hidream::runner::is_hidream_dir(ck) {
            return CheckpointInfo {
                family: "hidream".into(),
                format,
                krea2_variant: None,
                has_embedded_vae: false,
                has_embedded_text_encoder: false,
                has_scaled_fp8: false,
                lora_count,
                lora_error,
                ready: true,
                slots: Vec::new(),
            };
        }
        if klearu_diffusion::flux_runner::is_flux_checkpoint(ck) {
            let (vae_bundled, clip_bundled, t5_bundled) = if ck.is_dir() {
                (true, true, true)
            } else {
                klearu_diffusion::weight::loader::ComponentTensors::open_file(ck)
                    .map(|c| {
                        let v = c.has("ae.encoder.conv_in.weight") || c.has("vae.encoder.conv_in.weight");
                        let cl = c.tensors.keys().any(|k| k.starts_with("text_encoders.clip_l."));
                        let t5 = c.tensors.keys().any(|k| k.starts_with("text_encoders.t5xxl."));
                        (v, cl, t5)
                    })
                    .unwrap_or((false, false, false))
            };
            let slots = vec![
                slot_from_file_opt(
                    "image.tokenizer_l",
                    "CLIP-L tokenizer.json",
                    "Tokenizes prompts for Flux's CLIP-L encoder.",
                    "CLIP-L tokenizer.json",
                    cfg.tokenizer_l.as_ref(),
                    false,
                    true,
                ),
                slot_from_file_opt(
                    "image.flux_t5_tokenizer",
                    "T5 tokenizer.json",
                    "Tokenizes prompts for Flux's T5-XXL encoder.",
                    "T5 tokenizer.json",
                    cfg.flux_t5_tokenizer.as_ref(),
                    false,
                    true,
                ),
                slot_from_file_opt(
                    "image.flux_vae",
                    "Flux VAE (ae.safetensors)",
                    "16-channel AutoEncoder (only needed if checkpoint is transformer-only).",
                    "ae.safetensors",
                    cfg.flux_vae.as_ref(),
                    vae_bundled,
                    !vae_bundled,
                ),
                slot_from_file_opt(
                    "image.flux_clip_l",
                    "Flux CLIP-L weights",
                    "CLIP-L encoder weights (only needed if checkpoint is transformer-only).",
                    "clip_l.safetensors",
                    cfg.flux_clip_l.as_ref(),
                    clip_bundled,
                    !clip_bundled,
                ),
                slot_from_file_opt(
                    "image.flux_t5",
                    "Flux T5-XXL weights",
                    "T5-XXL encoder weights (only needed if checkpoint is transformer-only).",
                    "t5xxl_fp16.safetensors",
                    cfg.flux_t5.as_ref(),
                    t5_bundled,
                    !t5_bundled,
                ),
            ];
            let ready = slots.iter().all(|s| matches!(s.state.as_str(), "ok" | "auto" | "optional"));
            return CheckpointInfo {
                family: "flux".into(),
                format,
                krea2_variant: None,
                has_embedded_vae: vae_bundled,
                has_embedded_text_encoder: clip_bundled && t5_bundled,
                has_scaled_fp8: false,
                lora_count,
                lora_error,
                ready,
                slots,
            };
        }
    }

    let family = if format == "safetensors" {
        klearu_diffusion::weight::SingleFileLoader::open(ck)
            .ok()
            .map(|l| match l.variant {
                klearu_diffusion::weight::SDFormat::Sd15 => "sd15",
                klearu_diffusion::weight::SDFormat::Sdxl => "sdxl",
                _ => "unknown",
            })
            .unwrap_or("unknown")
            .to_string()
    } else {
        "unknown".to_string()
    };

    let slots = match family.as_str() {
        "sd15" => vec![slot_from_file_opt(
            "image.tokenizer_l",
            "CLIP-L tokenizer.json",
            "Splits prompts into token IDs for SD 1.5.",
            "CLIP-L tokenizer.json",
            cfg.tokenizer_l.as_ref(),
            false,
            true,
        )],
        "sdxl" => vec![
            slot_from_file_opt(
                "image.tokenizer_l",
                "CLIP-L tokenizer.json",
                "First CLIP tokenizer required by SDXL.",
                "CLIP-L tokenizer.json",
                cfg.tokenizer_l.as_ref(),
                false,
                true,
            ),
            slot_from_file_opt(
                "image.tokenizer_g",
                "CLIP-G tokenizer.json",
                "Second CLIP tokenizer required by SDXL.",
                "CLIP-G tokenizer.json",
                cfg.tokenizer_g.as_ref(),
                false,
                true,
            ),
        ],
        _ => Vec::new(),
    };
    let ready = family != "unknown"
        && slots.iter().all(|s| matches!(s.state.as_str(), "ok" | "auto" | "optional"));

    CheckpointInfo {
        family,
        format,
        krea2_variant: None,
        has_embedded_vae: false,
        has_embedded_text_encoder: false,
        has_scaled_fp8: false,
        lora_count,
        lora_error,
        ready,
        slots,
    }
}

#[cfg(target_os = "macos")]
fn has_fp8_scales(comp: &klearu_diffusion::weight::loader::ComponentTensors) -> bool {
    comp.tensors.keys().any(|k| {
        k.ends_with(".scale_weight")
            || k.ends_with(".weight_scale")
            || k.ends_with(".weight_scale_inv")
            || k.ends_with("_scale")
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional conversation tying — image's row gets this fk for provenance.
    #[serde(default)]
    pub conversation_id: Option<i64>,

    // ---- img2img / inpaint -------------------------------------------------
    // When `input_path` is set sd_generate runs in img2img / inpaint mode.
    // Adding `mask_path` switches to mask-aware inpaint. The combination of
    // (input only) / (input + mask) / (input + mask + 9-ch UNet) is decided
    // by sd_generate based on the checkpoint and the flags it sees.

    /// `--input FILE.png` — source image for img2img / inpaint.
    #[serde(default)]
    pub input_path: Option<PathBuf>,
    /// `--mask FILE.png` — grayscale mask (white = regenerate, black = keep).
    /// Requires `input_path` to be set.
    #[serde(default)]
    pub mask_path: Option<PathBuf>,
    /// `--strength F` — denoise strength in [0,1] (only honored when
    /// `input_path` is set). 0.0 = no change, 1.0 = full regen.
    #[serde(default)]
    pub strength: Option<f32>,

    /// SD/SDXL sampler: "ddim" (default) / "euler" / "euler_a" / "dpmpp_2m" /
    /// "unipc" / "lcm". Ignored by HiDream/Flux (their own schedulers).
    #[serde(default)]
    pub sampler: Option<String>,
    /// Use a Karras sigma schedule (Euler/DPM++/UniPC).
    #[serde(default)]
    pub karras: Option<bool>,

    /// Output size in pixels for models that take one (Krea 2, Flux,
    /// HiDream). `None` keeps each model's default (1024²). SD/SDXL use
    /// their checkpoint's native size regardless.
    #[serde(default)]
    pub width: Option<usize>,
    #[serde(default)]
    pub height: Option<usize>,

    // ---- reference editing (HiDream-O1) ------------------------------------
    /// Reference images as raw PNG/JPEG bytes (one per image), supplied
    /// directly by the frontend. When non-empty, HiDream routes through the
    /// native reference-editing path (vision encoder + DeepStack). Bytes
    /// rather than paths so it works incognito (no filesystem round-trip).
    #[serde(default)]
    pub ref_image_bytes: Option<Vec<Vec<u8>>>,
    /// Reference images as file paths (REPL / file-based callers). Read into
    /// bytes by the command; ignored when `ref_image_bytes` is set.
    #[serde(default)]
    pub ref_image_paths: Option<Vec<PathBuf>>,

    /// `--cond-bias FILE.bin` — sidecar of `cross_attention_dim` little-
    /// endian f32s added uniformly to every position of the cond CLIP
    /// embedding before cross-attention. Comes from the per-format
    /// `image_clip_*` user vector × α.
    #[serde(default)]
    pub cond_bias_path: Option<PathBuf>,

    /// Optional per-request System S wavelet band-selective shrinkage spec
    /// (`"<scales>:<order>:<cutoff>:<gain>[:<tau>[:<end_frac>]]"`, or `"off"`).
    /// Overrides the persisted `image.wavelet_smooth` setting when present.
    #[serde(default)]
    pub wavelet_smooth: Option<String>,
}

/// Streaming event emitted while a job is running. Forwarded to the
/// frontend over a Tauri Channel by `commands::image::image_generate`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenEvent {
    /// Job accepted; the subprocess has started.
    Started { job_id: u64, out_path: String, pid: Option<u32> },
    /// One denoising step finished. `step` is 1-indexed; `total` is the
    /// announced step count. Both come straight from the subprocess.
    Step { job_id: u64, step: u32, total: u32, elapsed_s: f32 },
    /// Arbitrary subprocess log line (anything we didn't parse).
    Log { job_id: u64, line: String },
    /// Subprocess wrote a PNG. `path` is absolute.
    Done { job_id: u64, path: String },
    /// User asked us to stop the job; we killed the subprocess.
    Aborted { job_id: u64 },
    /// Subprocess exited with a non-zero status or stderr emitted a hard
    /// error. `message` is the most informative line we captured.
    Error { job_id: u64, code: &'static str, message: String },
}

/// In-flight job handle. Kept in `DiffusionEngine::running` so `abort()`
/// can kill it from another thread.
struct RunningJob {
    job_id: u64,
    child: Child,
    /// Cancellation signal. The reader task listens for this and a kill
    /// follows immediately. We don't try to be polite — sd_generate's own
    /// Esc handler doesn't apply when stdin is a pipe.
    cancel: mpsc::Sender<()>,
}

/// Long-lived engine state. Holds the config (read by `generate`), the
/// currently-running job (if any), and — when the in-process path is in
/// use — a resident `SdResidents` loaded from the current checkpoint.
/// Cloning is cheap because everything is behind `Arc`s.
#[derive(Default, Clone)]
pub struct DiffusionEngine {
    config: Arc<Mutex<DiffusionConfig>>,
    running: Arc<Mutex<Option<RunningJob>>>,
    next_id: Arc<Mutex<u64>>,
    /// Resident pipeline state for the in-process path. Lazy-loaded on
    /// first `generate_in_process` call; reloaded when the checkpoint /
    /// tokenizer config changes. `Option<Box<>>` keeps the type tractable
    /// — `SdResidents` is large (gigabytes of weights) and not Clone.
    residents: Arc<Mutex<Option<LoadedResidents>>>,
    /// Cooperative cancel flag for the in-process denoise loop.
    in_proc_abort: Arc<AtomicBool>,
    /// Resident HiDream-O1 runner (macOS/Metal only). Cached separately from
    /// `residents` because it's a distinct model family (Qwen3-VL, no VAE).
    #[cfg(target_os = "macos")]
    hidream: Arc<Mutex<Option<LoadedHiDream>>>,
    /// Resident Flux runner (macOS/Metal only): GPU MMDiT + T5 + CLIP-L + VAE.
    #[cfg(target_os = "macos")]
    flux: Arc<Mutex<Option<LoadedFlux>>>,
    /// Resident Wan 2.2 video runner (macOS/Metal only).
    #[cfg(target_os = "macos")]
    wan: Arc<Mutex<Option<LoadedWan>>>,
    /// Resident Krea 2 runner (macOS/Metal only): ~33 GB of GPU weights
    /// (12.9B transformer + Qwen3-VL-4B), so every other family frees it
    /// before loading and it frees them.
    #[cfg(target_os = "macos")]
    krea2: Arc<Mutex<Option<LoadedKrea2>>>,
}

/// A loaded Krea 2 runner paired with its checkpoint signature.
#[cfg(target_os = "macos")]
struct LoadedKrea2 {
    runner: klearu_diffusion::krea2::runner::Krea2Runner,
    signature: String,
}

/// A loaded Wan runner paired with its checkpoint signature.
#[cfg(target_os = "macos")]
struct LoadedWan {
    runner: klearu_diffusion::wan_runner::WanRunner,
    signature: String,
}

/// A loaded HiDream-O1 runner paired with its checkpoint signature.
#[cfg(target_os = "macos")]
struct LoadedHiDream {
    runner: klearu_diffusion::hidream::runner::HiDreamRunner,
    signature: String,
}

/// A loaded Flux runner paired with its checkpoint+tokenizer signature.
#[cfg(target_os = "macos")]
struct LoadedFlux {
    runner: klearu_diffusion::flux_runner::FluxRunner,
    signature: String,
}

/// Separate Flux component files (used when the checkpoint is transformer-only).
#[cfg(target_os = "macos")]
struct FluxComponentPaths {
    vae: Option<PathBuf>,
    clip_l: Option<PathBuf>,
    t5: Option<PathBuf>,
}

/// `SdResidents` paired with the config signature it was loaded with —
/// when the signature stops matching the engine config, we drop and reload.
struct LoadedResidents {
    inner: SdResidents,
    signature: String,
}

impl DiffusionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_config(&self, c: DiffusionConfig) {
        *self.config.lock() = c;
    }

    pub fn config(&self) -> DiffusionConfig {
        self.config.lock().clone()
    }

    /// Returns whether a generation is currently running.
    pub fn busy(&self) -> bool {
        self.running.lock().is_some()
    }

    /// Spawn a generation. `events` receives `GenEvent`s as the job
    /// progresses. The future resolves when the subprocess exits (success
    /// or failure) — caller should `tokio::spawn` it.
    pub async fn generate(
        self: &Self,
        req: GenerateRequest,
        events: mpsc::UnboundedSender<GenEvent>,
        data_dir: PathBuf,
    ) -> Result<()> {
        if self.busy() {
            return Err(DesktopError::engine(
                "another generation is already running — call image_abort first",
            ));
        }

        let mut cfg = self.config.lock().clone();
        if let Some(ref ws) = req.wavelet_smooth {
            cfg.wavelet_smooth = Some(ws.clone());
        }
        validate_wavelet_smooth_opt(cfg.wavelet_smooth.as_deref())?;
        cfg.apply_runtime_env();
        let binary = resolve_binary(cfg.sd_generate_path.as_deref())?;
        let checkpoint = cfg
            .checkpoint
            .as_deref()
            .ok_or_else(|| DesktopError::bad_input("image.checkpoint not configured"))?;
        let tokenizer_l = cfg
            .tokenizer_l
            .as_deref()
            .ok_or_else(|| DesktopError::bad_input("image.tokenizer_l not configured"))?;
        let out_dir = cfg
            .output_dir
            .clone()
            .unwrap_or_else(|| data_dir.join("images"));
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| DesktopError::Io(format!("create {}: {e}", out_dir.display())))?;

        let job_id = {
            let mut n = self.next_id.lock();
            *n += 1;
            *n
        };
        let ts = now_secs();
        let seed_for_name = req.seed.unwrap_or(ts as u64);
        let out_path = out_dir.join(format!("{ts}-{seed_for_name}.png"));

        let mut cmd = Command::new(&binary);
        cmd.arg("--single-file").arg(checkpoint);
        cmd.arg("--tokenizer").arg(tokenizer_l);
        if let Some(t2) = &cfg.tokenizer_g {
            cmd.arg("--tokenizer-2").arg(t2);
        }
        cmd.arg("--prompt").arg(&req.prompt);
        if let Some(neg) = req.negative_prompt.as_deref().filter(|s| !s.is_empty()) {
            cmd.arg("--negative-prompt").arg(neg);
        }
        if let Some(s) = req.steps {
            cmd.arg("--steps").arg(s.to_string());
        }
        if let Some(c) = req.cfg_scale {
            cmd.arg("--cfg-scale").arg(c.to_string());
        }
        if let Some(s) = req.seed {
            cmd.arg("--seed").arg(s.to_string());
        }
        if let Some(input) = req.input_path.as_deref() {
            cmd.arg("--input").arg(input);
            if let Some(mask) = req.mask_path.as_deref() {
                cmd.arg("--mask").arg(mask);
            }
            if let Some(s) = req.strength {
                cmd.arg("--strength").arg(s.to_string());
            }
        }
        if let Some(bias) = req.cond_bias_path.as_deref() {
            cmd.arg("--cond-bias").arg(bias);
        }
        cmd.arg("--out").arg(&out_path);
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::piped());
        cmd.kill_on_drop(true);

        tracing::info!(?cmd, "spawning sd_generate");
        let mut child = cmd
            .spawn()
            .map_err(|e| DesktopError::engine(format!("spawn sd_generate: {e}")))?;
        let pid = child.id();
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DesktopError::engine("subprocess had no stderr pipe"))?;

        let (cancel_tx, mut cancel_rx) = mpsc::channel::<()>(1);

        *self.running.lock() = Some(RunningJob {
            job_id,
            child,
            cancel: cancel_tx,
        });

        let _ = events.send(GenEvent::Started {
            job_id,
            out_path: out_path.to_string_lossy().into_owned(),
            pid,
        });

        // Reader loop: parse stderr lines until EOF or cancellation.
        let reader = BufReader::new(stderr);
        let mut lines = reader.lines();
        let mut last_error: Option<String> = None;

        loop {
            tokio::select! {
                line = lines.next_line() => {
                    match line {
                        Ok(Some(line)) => {
                            if let Some(ev) = parse_progress(job_id, &line) {
                                let _ = events.send(ev);
                            } else if line.to_lowercase().contains("error") {
                                last_error = Some(line.clone());
                                let _ = events.send(GenEvent::Log { job_id, line });
                            } else {
                                let _ = events.send(GenEvent::Log { job_id, line });
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            last_error = Some(format!("stderr read: {e}"));
                            break;
                        }
                    }
                }
                _ = cancel_rx.recv() => {
                    // Kill the child; the next stderr read will EOF.
                    if let Some(mut job) = self.running.lock().take() {
                        let _ = job.child.start_kill();
                    }
                    let _ = events.send(GenEvent::Aborted { job_id });
                    return Ok(());
                }
            }
        }

        // Stderr closed; wait for exit status. If we already aborted above
        // we'd have returned; getting here means the subprocess exited on
        // its own.
        //
        // Important: take the job out from under the parking_lot guard
        // BEFORE awaiting. MutexGuard isn't Send, so holding it across .await
        // would make the whole future !Send and Tauri requires Send futures.
        let job_opt = self.running.lock().take();
        let mut job = match job_opt {
            Some(j) => j,
            None => return Ok(()),
        };
        let status = job
            .child
            .wait()
            .await
            .map_err(|e| DesktopError::engine(format!("wait sd_generate: {e}")))?;

        if status.success() && out_path.exists() {
            let _ = events.send(GenEvent::Done {
                job_id,
                path: out_path.to_string_lossy().into_owned(),
            });
            Ok(())
        } else {
            let message = last_error.unwrap_or_else(|| {
                format!(
                    "sd_generate exited with {}",
                    status
                        .code()
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "signal".to_string())
                )
            });
            let _ = events.send(GenEvent::Error {
                job_id,
                code: "subprocess",
                message: message.clone(),
            });
            Err(DesktopError::engine(message))
        }
    }

    /// Request cancellation of the in-flight job, if any. Covers both
    /// backends:
    ///   * Subprocess: send through the cancel channel; the reader task
    ///     kills the child + drains stderr.
    ///   * In-process: flip the shared `AtomicBool` that
    ///     `pipeline::generate` polls between denoise steps. The current
    ///     UNet forward finishes (we don't kill mid-forward — that would
    ///     leak GPU state), then the loop returns `DiffusionError::Aborted`.
    /// Idempotent: safe to call when nothing is running.
    pub fn abort(&self) {
        if let Some(job) = self.running.lock().as_ref() {
            let _ = job.cancel.try_send(());
            tracing::info!(job_id = job.job_id, "abort requested (subprocess)");
        }
        // In-process flag — set even when subprocess wasn't running, since
        // the in-process path doesn't touch `self.running`. Spurious sets
        // are harmless: `generate_in_process` clears the flag at the
        // start of every new call.
        self.in_proc_abort
            .store(true, std::sync::atomic::Ordering::SeqCst);
        tracing::info!("abort requested (in-process flag set)");
    }

    pub fn current_job_id(&self) -> Option<u64> {
        self.running.lock().as_ref().map(|j| j.job_id)
    }

    /// In-process txt2img generation. Loads the checkpoint into resident
    /// memory on first call (multi-GB; ~10-15s), reuses it on subsequent
    /// calls. Returns the RGB-CHW f32 buffer the VAE produced, plus the
    /// final image dimensions.
    ///
    /// **Does not touch disk.** All inputs (cond_bias, prompts, sampler
    /// settings) come in as values; the output is returned by value. The
    /// caller decides whether to encode to PNG on disk or to a data URI
    /// for in-memory delivery. This is the path that makes image
    /// generation possible inside an incognito session.
    pub async fn generate_in_process(
        &self,
        req: InProcessRequest,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<InProcessResult> {
        if self.busy() {
            return Err(DesktopError::engine(
                "another generation is already running — call image_abort first",
            ));
        }

        let mut cfg = self.config.lock().clone();
        if let Some(ref ws) = req.wavelet_smooth {
            cfg.wavelet_smooth = Some(ws.clone());
        }
        validate_wavelet_smooth_opt(cfg.wavelet_smooth.as_deref())?;
        cfg.apply_runtime_env();
        let checkpoint = cfg
            .checkpoint
            .clone()
            .ok_or_else(|| DesktopError::bad_input("image.checkpoint not configured"))?;

        let job_id = {
            let mut n = self.next_id.lock();
            *n += 1;
            *n
        };
        self.in_proc_abort
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let _ = events.send(GenEvent::Started {
            job_id,
            out_path: String::new(), // no path for in-process; caller assigns
            pid: None,
        });

        #[cfg(target_os = "macos")]
        let quant_sig = cfg.quant_signature();

        // HiDream-O1 is a directory model (Qwen3-VL, no VAE, self-contained
        // tokenizer) — detect and dispatch to its own runner before the
        // SD/SDXL CLIP-tokenizer requirement.
        #[cfg(target_os = "macos")]
        if klearu_diffusion::hidream::runner::is_hidream_dir(&checkpoint) {
            let signature = format!("{}|{quant_sig}", checkpoint.display());
            return self
                .generate_hidream_in_process(
                    checkpoint,
                    signature,
                    cfg.hidream_snap_2048,
                    req,
                    job_id,
                    events,
                )
                .await;
        }

        // Krea 2: directory, single-file transformer (.safetensors / .gguf), or
        // all-in-one bundled checkpoint plus optional companion components & LoRAs.
        #[cfg(target_os = "macos")]
        if klearu_diffusion::krea2::runner::is_krea2_checkpoint(&checkpoint) {
            use klearu_diffusion::krea2::runner::{Krea2LoadSpec, Krea2Variant};
            let variant = match cfg.krea2_variant.as_deref() {
                None | Some("" | "auto") => None,
                Some("turbo") => Some(Krea2Variant::Turbo),
                Some("raw") => Some(Krea2Variant::Raw),
                Some(_) => return Err(DesktopError::bad_input("image.krea2_variant must be auto, turbo, or raw")),
            };
            let loras = parse_krea2_lora_specs(cfg.krea2_loras.as_deref())?;
            let spec = Krea2LoadSpec {
                checkpoint,
                text_encoder: cfg.krea2_text_encoder,
                tokenizer: cfg.krea2_tokenizer,
                vae: cfg.krea2_vae,
                loras,
                variant,
                offload_text_encoder: cfg.krea2_offload_text_encoder,
            };
            // Component, LoRA, offload, variant, and quantization changes invalidate the resident runner.
            let signature = format!("krea2|{spec:?}|{quant_sig}");
            return self
                .generate_krea2_in_process(spec, signature, req, job_id, events)
                .await;
        }

        // Flux (single-file bundle or directory): GPU MMDiT + T5 + CLIP-L + VAE.
        #[cfg(target_os = "macos")]
        if klearu_diffusion::flux_runner::is_flux_checkpoint(&checkpoint) {
            let clip_tok = cfg.tokenizer_l.clone().ok_or_else(|| {
                DesktopError::bad_input("Flux needs image.tokenizer_l (CLIP-L tokenizer)")
            })?;
            let t5_tok = cfg.flux_t5_tokenizer.clone().ok_or_else(|| {
                DesktopError::bad_input("Flux needs image.flux_t5_tokenizer (T5 tokenizer.json)")
            })?;
            let comps = FluxComponentPaths {
                vae: cfg.flux_vae.clone(),
                clip_l: cfg.flux_clip_l.clone(),
                t5: cfg.flux_t5.clone(),
            };
            let pd = |p: &Option<PathBuf>| p.as_ref().map(|x| x.display().to_string()).unwrap_or_default();
            let signature = format!(
                "flux|{}|{}|{}|{}|{}|{}|{quant_sig}",
                checkpoint.display(), clip_tok.display(), t5_tok.display(),
                pd(&comps.vae), pd(&comps.clip_l), pd(&comps.t5),
            );
            return self
                .generate_flux_in_process(checkpoint, clip_tok, t5_tok, comps, signature, req, job_id, events)
                .await;
        }

        let tokenizer_l = cfg
            .tokenizer_l
            .clone()
            .ok_or_else(|| DesktopError::bad_input("image.tokenizer_l not configured"))?;
        let tokenizer_g = cfg.tokenizer_g.clone();
        let load_opts = LoadOptions {
            checkpoint: checkpoint.clone(),
            tokenizer_l: Some(tokenizer_l.clone()),
            tokenizer_g: tokenizer_g.clone(),
            controlnet: None, // ControlNet via the in-process path: future work
            force_variant: None,
            gpu_residence: true,
        };
        let signature = sd_resident_signature(
            &checkpoint,
            &tokenizer_l,
            tokenizer_g.as_deref(),
            &cfg,
        );

        let residents_handle = self.residents.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();

        #[cfg(target_os = "macos")]
        let krea2_handle = self.krea2.clone();

        // spawn_blocking: pipeline::generate runs the denoise loop and is
        // CPU/GPU-heavy. Off the tauri event-loop thread it goes.
        let total_steps = req.steps;
        let result = tokio::task::spawn_blocking(move || -> Result<InProcessResult> {
            // Acquire (or replace) residents under lock — mutated during
            // generation (KV caches, scheduler timesteps) so we hold it
            // for the duration of one generation. Concurrent in-process
            // calls naturally serialize here, which matches the
            // single-pipeline reality of an open checkpoint.
            let mut guard = residents_handle.lock();
            let needs_load = match guard.as_ref() {
                Some(loaded) => loaded.signature != signature,
                None => true,
            };
            if needs_load {
                *guard = None; // drop old residents first (free big buffers)
                #[cfg(target_os = "macos")]
                {
                    *krea2_handle.lock() = None;
                }
                let inner = SdResidents::load(&load_opts)
                    .map_err(|e| DesktopError::engine(format!("load residents: {e}")))?;
                *guard = Some(LoadedResidents { inner, signature });
            }
            let residents = &mut guard.as_mut().unwrap().inner;

            let pipe_req = PipelineReq {
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                steps: total_steps,
                cfg_scale: req.cfg_scale,
                seed: req.seed,
                input_image_bytes: req.input_image_bytes,
                mask_bytes: req.mask_bytes,
                strength: req.strength,
                control_image_bytes: req.control_image_bytes,
                controlnet_weight: if req.controlnet_weight == 0.0 { 1.0 } else { req.controlnet_weight },
                controlnet_start: req.controlnet_start,
                controlnet_end: if req.controlnet_end == 0.0 { 1.0 } else { req.controlnet_end },
                cond_bias: req.cond_bias,
                sampler: req
                    .sampler
                    .as_deref()
                    .and_then(klearu_diffusion::scheduler::SamplerKind::parse)
                    .unwrap_or_default(),
                karras: req.karras,
            };
            let events_for_cb = events_tx.clone();
            let img = kpipe::generate(
                residents,
                &pipe_req,
                |p: PipelineProgress| {
                    let _ = events_for_cb.send(GenEvent::Step {
                        job_id,
                        step: p.step as u32,
                        total: p.total as u32,
                        elapsed_s: p.elapsed_s,
                    });
                },
                &abort,
            )
            .map_err(|e| DesktopError::engine(format!("pipeline::generate: {e}")))?;
            Ok(InProcessResult {
                rgb_chw: img.rgb_chw,
                height: img.height,
                width: img.width,
                job_id,
            })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))??;

        let _ = events.send(GenEvent::Done {
            job_id,
            path: String::new(), // populated by the caller after PNG encode
        });
        Ok(result)
    }

    /// In-process generation for a HiDream-O1 checkpoint directory. Loads (and
    /// caches) a `HiDreamRunner`, runs the denoise loop with progress + abort,
    /// and returns the image as planar `[C,H,W]` in `[-1,1]` (same convention as
    /// the SD path, so the caller's PNG encoder works unchanged).
    #[cfg(target_os = "macos")]
    async fn generate_hidream_in_process(
        &self,
        checkpoint: PathBuf,
        signature: String,
        snap_resolution: bool,
        req: InProcessRequest,
        job_id: u64,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<InProcessResult> {
        use klearu_diffusion::hidream::runner::{HiDreamGenOpts, HiDreamRunner};

        let handle = self.hidream.clone();
        let krea2_handle = self.krea2.clone();
        let residents_handle = self.residents.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<InProcessResult> {
            let mut guard = handle.lock();
            let needs_load = match guard.as_ref() {
                Some(l) => l.signature != signature,
                None => true,
            };
            if needs_load {
                *guard = None; // free old HiDream weights first
                *residents_handle.lock() = None; // free any SD residents to make room
                *krea2_handle.lock() = None;
                let runner = HiDreamRunner::load(&checkpoint)
                    .map_err(|e| DesktopError::engine(format!("load hidream: {e}")))?;
                *guard = Some(LoadedHiDream { runner, signature });
            }
            let runner = &guard.as_ref().unwrap().runner;

            let opts = HiDreamGenOpts {
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                // 1024² unless the request says otherwise (2048² is ~4× slower).
                // cfg_scale>1 → full/UniPC.
                height: req.height.unwrap_or(1024),
                width: req.width.unwrap_or(1024),
                steps: req.steps,
                guidance: req.cfg_scale,
                seed: req.seed,
                // img2img (input image) / inpaint (input + mask) flow through.
                input_image_bytes: req.input_image_bytes,
                mask_bytes: req.mask_bytes,
                strength: req.strength,
                ref_image_bytes: req.ref_image_bytes,
                // Optional snap to the model's 2048²-native resolution (~4× slower).
                snap_resolution,
            };
            let t0 = std::time::Instant::now();
            let img = runner
                .generate(
                    &opts,
                    |step, total| {
                        let _ = events_tx.send(GenEvent::Step {
                            job_id,
                            step: step as u32,
                            total: total as u32,
                            elapsed_s: t0.elapsed().as_secs_f32(),
                        });
                    },
                    &abort,
                )
                .map_err(|e| DesktopError::engine(format!("hidream generate: {e}")))?;
            Ok(InProcessResult { rgb_chw: img.chw, height: img.height, width: img.width, job_id })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))??;

        let _ = events.send(GenEvent::Done { job_id, path: String::new() });
        Ok(result)
    }

    /// In-process generation for Krea 2. Loads (and caches) a `Krea2Runner`,
    /// runs the denoise loop with progress + abort, returns planar `[3,H,W]`
    /// in `[-1,1]`.
    ///
    /// Settings mapping: **Turbo** is distilled for 8 steps without CFG and
    /// uses exactly that, ignoring the step and CFG fields (as HiDream's
    /// distilled path does). **Raw** takes both; `cfg_scale` is read as
    /// standard CFG like every other model here and converted to Krea's
    /// `cond + g·(cond − uncond)` convention (`g = cfg − 1`), so the
    /// reference's recommended 3.5–4.5 is cfg 4.5–5.5 in the UI.
    #[cfg(target_os = "macos")]
    async fn generate_krea2_in_process(
        &self,
        spec: klearu_diffusion::krea2::runner::Krea2LoadSpec,
        signature: String,
        req: InProcessRequest,
        job_id: u64,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<InProcessResult> {
        use klearu_diffusion::krea2::runner::{Krea2GenOpts, Krea2Runner, Krea2Variant};

        let handle = self.krea2.clone();
        let residents_handle = self.residents.clone();
        let hidream_handle = self.hidream.clone();
        let flux_handle = self.flux.clone();
        let wan_handle = self.wan.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<InProcessResult> {
            let log = |line: String| {
                let _ = events_tx.send(GenEvent::Log { job_id, line });
            };
            let mut guard = handle.lock();
            let needs_load = match guard.as_ref() {
                Some(l) => l.signature != signature,
                None => true,
            };
            if needs_load {
                // ~33 GB resident on a machine class with no swap: free every
                // other model family first.
                *guard = None;
                *residents_handle.lock() = None;
                *hidream_handle.lock() = None;
                *flux_handle.lock() = None;
                *wan_handle.lock() = None;
                let runner = Krea2Runner::load_with_progress(&spec, |m| log(m.to_string()))
                    .map_err(|e| DesktopError::engine(format!("load krea2: {e}")))?;
                *guard = Some(LoadedKrea2 { runner, signature });
            }
            let runner = &guard.as_ref().unwrap().runner;

            let (steps, guidance) = match runner.variant {
                Krea2Variant::Turbo => {
                    log("Krea 2 Turbo: distilled 8-step schedule, no CFG (steps/cfg settings ignored)".into());
                    (0, Some(0.0))
                }
                Krea2Variant::Raw => (req.steps, Some((req.cfg_scale - 1.0).max(0.0))),
            };
            let opts = Krea2GenOpts {
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                width: req.width.unwrap_or(1024),
                height: req.height.unwrap_or(1024),
                steps,
                guidance,
                seed: req.seed,
                input_image_bytes: req.input_image_bytes,
                mask_bytes: req.mask_bytes,
                strength: req.strength,
            };
            let t0 = std::time::Instant::now();
            let img = runner
                .generate(
                    &opts,
                    |step, total| {
                        let _ = events_tx.send(GenEvent::Step {
                            job_id,
                            step: step as u32,
                            total: total as u32,
                            elapsed_s: t0.elapsed().as_secs_f32(),
                        });
                    },
                    &abort,
                )
                .map_err(|e| DesktopError::engine(format!("krea2 generate: {e}")))?;
            Ok(InProcessResult { rgb_chw: img.chw, height: img.height, width: img.width, job_id })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))??;

        let _ = events.send(GenEvent::Done { job_id, path: String::new() });
        Ok(result)
    }

    /// In-process generation for a Flux checkpoint (single-file bundle or
    /// directory). Loads (and caches) a GPU `FluxRunner`, runs the denoise loop
    /// with progress + abort, returns planar `[3,H,W]` in `[-1,1]`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    async fn generate_flux_in_process(
        &self,
        checkpoint: PathBuf,
        clip_tok: PathBuf,
        t5_tok: PathBuf,
        comps: FluxComponentPaths,
        signature: String,
        req: InProcessRequest,
        job_id: u64,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<InProcessResult> {
        use klearu_diffusion::flux_runner::{FluxGenOpts, FluxLoadSpec, FluxRunner};

        let handle = self.flux.clone();
        let residents_handle = self.residents.clone();
        let hidream_handle = self.hidream.clone();
        let krea2_handle = self.krea2.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<InProcessResult> {
            let mut guard = handle.lock();
            let needs_load = match guard.as_ref() {
                Some(l) => l.signature != signature,
                None => true,
            };
            if needs_load {
                *guard = None; // free old Flux weights first
                *residents_handle.lock() = None; // free SD residents to make room
                *hidream_handle.lock() = None; // free HiDream too (these are big)
                *krea2_handle.lock() = None;
                let spec = FluxLoadSpec {
                    checkpoint,
                    clip_tokenizer: clip_tok,
                    t5_tokenizer: t5_tok,
                    vae: comps.vae,
                    clip_l: comps.clip_l,
                    t5: comps.t5,
                    variant: None,
                };
                let runner = FluxRunner::load(&spec)
                    .map_err(|e| DesktopError::engine(format!("load flux: {e}")))?;
                *guard = Some(LoadedFlux { runner, signature });
            }
            let runner = &guard.as_ref().unwrap().runner;

            let opts = FluxGenOpts {
                prompt: req.prompt,
                width: req.width.unwrap_or(1024),
                height: req.height.unwrap_or(1024),
                steps: req.steps,
                guidance: req.cfg_scale,
                seed: req.seed,
                input_image_bytes: req.input_image_bytes,
                mask_bytes: req.mask_bytes,
                strength: req.strength,
            };
            let t0 = std::time::Instant::now();
            let img = runner
                .generate(
                    &opts,
                    |step, total| {
                        let _ = events_tx.send(GenEvent::Step {
                            job_id,
                            step: step as u32,
                            total: total as u32,
                            elapsed_s: t0.elapsed().as_secs_f32(),
                        });
                    },
                    &abort,
                )
                .map_err(|e| DesktopError::engine(format!("flux generate: {e}")))?;
            Ok(InProcessResult { rgb_chw: img.chw, height: img.height, width: img.width, job_id })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))??;

        let _ = events.send(GenEvent::Done { job_id, path: String::new() });
        Ok(result)
    }

    /// Generate a video clip using AnimateDiff temporal attention.
    /// Requires a motion adapter `.safetensors` to be configured in
    /// settings (`image.motion_adapter`). Returns MP4 bytes.
    pub async fn generate_video_in_process(
        &self,
        req: VideoRequest,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<VideoResult> {
        if self.busy() {
            return Err(DesktopError::engine("another generation is already running"));
        }
        let cfg = self.config.lock().clone();
        cfg.apply_runtime_env();
        let checkpoint = cfg.checkpoint.clone()
            .ok_or_else(|| DesktopError::bad_input("image.checkpoint not configured"))?;
        let tokenizer_l = cfg.tokenizer_l.clone()
            .ok_or_else(|| DesktopError::bad_input("image.tokenizer_l not configured"))?;
        let tokenizer_g = cfg.tokenizer_g.clone();
        let load_opts = LoadOptions {
            checkpoint: checkpoint.clone(),
            tokenizer_l: Some(tokenizer_l.clone()),
            tokenizer_g: tokenizer_g.clone(),
            controlnet: None,
            force_variant: None,
            gpu_residence: true, // per-frame GPU spatial via proven image-gen path
        };
        let signature = sd_resident_signature(
            &checkpoint,
            &tokenizer_l,
            tokenizer_g.as_deref(),
            &cfg,
        );

        let job_id = { let mut n = self.next_id.lock(); *n += 1; *n };
        self.in_proc_abort.store(false, std::sync::atomic::Ordering::SeqCst);
        let _ = events.send(GenEvent::Started {
            job_id, out_path: String::new(), pid: None,
        });

        let residents_handle = self.residents.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();
        let motion_path_opt: Option<std::path::PathBuf> = self.config.lock()
            .motion_adapter.clone();
        #[cfg(target_os = "macos")]
        let krea2_handle = self.krea2.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<VideoResult> {
            let mut guard = residents_handle.lock();
            let needs_load = match guard.as_ref() {
                Some(l) => l.signature != signature,
                None => true,
            };
            if needs_load {
                *guard = None;
                #[cfg(target_os = "macos")]
                {
                    *krea2_handle.lock() = None;
                }
                let inner = SdResidents::load(&load_opts)
                    .map_err(|e| DesktopError::engine(format!("load: {e}")))?;
                *guard = Some(LoadedResidents { inner, signature });
            }
            let residents = &mut guard.as_mut().unwrap().inner;

            // Load motion adapter.
            let motion_path = motion_path_opt
                .ok_or_else(|| DesktopError::bad_input(
                    "image.motion_adapter not configured — set the path to mm_sdxl_v10_beta.safetensors"
                ))?;
            let max_frames = req.num_frames.max(32);
            let mut motion = klearu_diffusion::animatediff::MotionModules::sdxl_default(max_frames);
            klearu_diffusion::animatediff::weight::load_motion_adapter(
                &mut motion, &motion_path,
            ).map_err(|e| DesktopError::engine(format!("load motion adapter: {e}")))?;

            let video_req = klearu_diffusion::pipeline::VideoRequest {
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                steps: req.steps,
                cfg_scale: req.cfg_scale,
                seed: req.seed,
                num_frames: req.num_frames,
                fps: req.fps,
                cond_bias: req.cond_bias,
            };
            let ev = events_tx.clone();
            let video = klearu_diffusion::pipeline::generate_video(
                residents,
                &motion,
                &video_req,
                |p: klearu_diffusion::pipeline::GenerateProgress| {
                    let _ = ev.send(GenEvent::Step {
                        job_id,
                        step: p.step as u32,
                        total: p.total as u32,
                        elapsed_s: p.elapsed_s,
                    });
                },
                &abort,
            ).map_err(|e| DesktopError::engine(format!("generate_video: {e}")))?;

            // Encode frames → MP4 via ffmpeg (in-memory).
            let mp4 = klearu_diffusion::video_io::encode_mp4(&video.frames, video.fps, None)
                .map_err(|e| DesktopError::engine(format!("encode mp4: {e}")))?;

            Ok(VideoResult {
                mp4_bytes: mp4,
                num_frames: video.frames.len(),
                fps: video.fps,
                width: video.frames.first().map(|f| f.width).unwrap_or(0),
                height: video.frames.first().map(|f| f.height).unwrap_or(0),
                job_id,
            })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))?
        ?;

        let _ = events.send(GenEvent::Done {
            job_id, path: String::new(),
        });
        Ok(result)
    }

    /// Generate a video with Wan 2.2, optionally conditioned on a start and/or
    /// end frame. Returns MP4 bytes; nothing is written to disk, so the caller
    /// decides between a file and a `data:` URI (incognito).
    ///
    /// Separate from `generate_video_in_process`, which is AnimateDiff: a
    /// different model family with a different loader and no frame
    /// conditioning. Sharing one entry point would mean a config that is half
    /// invalid whichever backend you pick.
    #[cfg(target_os = "macos")]
    pub async fn generate_wan_video_in_process(
        &self,
        req: WanVideoRequest,
        events: mpsc::UnboundedSender<GenEvent>,
    ) -> Result<VideoResult> {
        use klearu_diffusion::wan_runner::{WanGenOpts, WanLoadSpec, WanRunner};

        if self.busy() {
            return Err(DesktopError::engine("another generation is already running"));
        }
        let cfg = self.config.lock().clone();
        cfg.apply_runtime_env();
        let root = cfg
            .wan_root
            .clone()
            .ok_or_else(|| DesktopError::bad_input("image.wan_root not configured"))?;
        if !klearu_diffusion::wan_runner::is_wan_checkpoint(&root) {
            return Err(DesktopError::bad_input(format!(
                "{} is not a Wan checkpoint (expected transformer/, vae/ and text_encoder/)",
                root.display()
            )));
        }
        let signature = format!("{}|{}", root.display(), cfg.quant_signature());

        let job_id = { let mut n = self.next_id.lock(); *n += 1; *n };
        self.in_proc_abort.store(false, std::sync::atomic::Ordering::SeqCst);
        let _ = events.send(GenEvent::Started {
            job_id, out_path: String::new(), pid: None,
        });

        let handle = self.wan.clone();
        let residents_handle = self.residents.clone();
        let hidream_handle = self.hidream.clone();
        let flux_handle = self.flux.clone();
        let krea2_handle = self.krea2.clone();
        let abort = self.in_proc_abort.clone();
        let events_tx = events.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<VideoResult> {
            let mut guard = handle.lock();
            let needs_load = match guard.as_ref() {
                Some(l) => l.signature != signature,
                None => true,
            };
            if needs_load {
                // Wan is ~10 GB resident and this machine class has no swap;
                // free every other model family before loading it, exactly as
                // the Flux path does.
                *guard = None;
                *residents_handle.lock() = None;
                *hidream_handle.lock() = None;
                *flux_handle.lock() = None;
                *krea2_handle.lock() = None;
                let runner = WanRunner::load(&WanLoadSpec { root })
                    .map_err(|e| DesktopError::engine(format!("load wan: {e}")))?;
                *guard = Some(LoadedWan { runner, signature });
            }
            let runner = &guard.as_ref().unwrap().runner;

            let opts = WanGenOpts {
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                steps: req.steps,
                guidance_scale: req.guidance_scale,
                seed: req.seed,
                num_frames: req.num_frames,
                width: req.width,
                height: req.height,
                fps: req.fps,
                cfg_interval: req.cfg_interval,
                teacache_thresh: None,
                start_image: req.start_image_bytes,
                end_image: req.end_image_bytes,
            };
            let video = runner
                .generate(
                    &opts,
                    |p| {
                        let _ = events_tx.send(GenEvent::Step {
                            job_id,
                            step: p.step as u32,
                            total: p.total as u32,
                            elapsed_s: p.elapsed_s,
                        });
                    },
                    &abort,
                )
                .map_err(|e| DesktopError::engine(format!("wan generate: {e}")))?;

            let mp4 = klearu_diffusion::video_io::encode_mp4(&video.frames, video.fps, None)
                .map_err(|e| DesktopError::engine(format!("encode mp4: {e}")))?;

            Ok(VideoResult {
                mp4_bytes: mp4,
                num_frames: video.frames.len(),
                fps: video.fps,
                width: video.width,
                height: video.height,
                job_id,
            })
        })
        .await
        .map_err(|e| DesktopError::engine(format!("join: {e}")))??;

        let _ = events.send(GenEvent::Done { job_id, path: String::new() });
        Ok(result)
    }

    /// Whether the in-process residents are currently loaded.
    pub fn residents_loaded(&self) -> bool {
        self.residents.lock().is_some()
    }

    /// Drop the in-process residents — frees the GBs of weights. Useful
    /// when the user changes checkpoints or wants to reclaim memory.
    pub fn unload_residents(&self) {
        *self.residents.lock() = None;
    }
}

/// Parameters for video generation via AnimateDiff.
#[derive(Debug, Clone, Default)]
pub struct VideoRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: usize,
    pub cfg_scale: f32,
    pub seed: u64,
    pub num_frames: usize,
    pub fps: usize,
    pub cond_bias: Option<Vec<f32>>,
}

/// Parameters for video generation via Wan 2.2.
///
/// Images are bytes, not paths: a conditioning frame may come from the
/// clipboard or an incognito session that must not touch disk.
#[derive(Debug, Clone)]
pub struct WanVideoRequest {
    pub prompt: String,
    /// `None` uses Wan's own negative prompt, which is what it was tuned with.
    pub negative_prompt: Option<String>,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub num_frames: usize,
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    /// Fraction of the schedule over which classifier-free guidance runs.
    /// `(0.0, 1.0)` is every step, which is the reference behaviour; narrowing
    /// it drops the second forward on the outer steps.
    pub cfg_interval: (f32, f32),
    pub start_image_bytes: Option<Vec<u8>>,
    pub end_image_bytes: Option<Vec<u8>>,
}

/// Result of a video generation.
#[derive(Debug, Clone)]
pub struct VideoResult {
    /// MP4 bytes (in-memory encoded via ffmpeg).
    pub mp4_bytes: Vec<u8>,
    pub num_frames: usize,
    pub fps: usize,
    pub width: usize,
    pub height: usize,
    pub job_id: u64,
}

/// Parameters for [`DiffusionEngine::generate_in_process`].
///
/// Mirrors `klearu_diffusion::pipeline::GenerateRequest` 1:1 (txt2img,
/// img2img, inpaint, native-inpaint, ControlNet all live here) — the
/// indirection just keeps the desktop crate's public API decoupled from
/// the library crate's, in case either grows fields independently.
#[derive(Debug, Clone, Default)]
pub struct InProcessRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: usize,
    pub cfg_scale: f32,
    pub seed: u64,
    /// PNG/JPEG bytes of the source image (img2img / inpaint). `None`
    /// means txt2img.
    pub input_image_bytes: Option<Vec<u8>>,
    /// PNG bytes of the grayscale mask. Requires `input_image_bytes` set.
    pub mask_bytes: Option<Vec<u8>>,
    /// Denoise strength for img2img mode, 0..=1.
    pub strength: f32,
    /// Reference images (PNG/JPEG bytes) for HiDream native reference editing.
    /// Empty = no reference editing.
    pub ref_image_bytes: Vec<Vec<u8>>,
    /// SD/SDXL sampler name (default "ddim") + Karras sigma toggle.
    pub sampler: Option<String>,
    pub karras: bool,
    /// Bytes of the ControlNet conditioning image.
    pub control_image_bytes: Option<Vec<u8>>,
    pub controlnet_weight: f32,
    pub controlnet_start: f32,
    pub controlnet_end: f32,
    pub cond_bias: Option<Vec<f32>>,
    /// Requested output size; see [`GenerateRequest::width`].
    pub width: Option<usize>,
    pub height: Option<usize>,
    /// Optional per-request System S wavelet shrinkage override; see
    /// [`GenerateRequest::wavelet_smooth`].
    pub wavelet_smooth: Option<String>,
}

/// Returned by [`DiffusionEngine::generate_in_process`]. Bytes-in-memory —
/// the caller writes a PNG to disk or to a data URI as appropriate for
/// the active session (incognito vs normal).
#[derive(Debug, Clone)]
pub struct InProcessResult {
    pub rgb_chw: Vec<f32>,
    pub height: usize,
    pub width: usize,
    pub job_id: u64,
}

// ---- helpers ---------------------------------------------------------------

/// Validate an optional System S wavelet shrinkage specification using
/// [`klearu_diffusion::pipeline::WaveletSmoothConfig::parse_str`]. Empty or
/// explicit off values (`"none"`, `"off"`, `"0"`, `"false"`) are accepted.
pub fn validate_wavelet_smooth_opt(raw: Option<&str>) -> Result<()> {
    let Some(s) = raw.map(str::trim) else {
        return Ok(());
    };
    let lower = s.to_ascii_lowercase();
    if lower.is_empty() || matches!(lower.as_str(), "none" | "off" | "0" | "false") {
        return Ok(());
    }
    if klearu_diffusion::pipeline::WaveletSmoothConfig::parse_str(s).is_none() {
        return Err(DesktopError::bad_input(format!(
            "invalid wavelet_smooth spec {s:?}; expected <scales:order:cutoff:gain[:tau[:end_frac]]> (e.g. 3:16:0:1.0:0.005)"
        )));
    }
    Ok(())
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Find the `sd_generate` binary. Search order:
///   1. `override` arg (typically from the app's settings)
///   2. env var `KLEARU_SD_GENERATE`
///   3. sibling of the current executable (release builds bundle alongside)
///   4. `target/{release,debug}/sd_generate` walking up from current_exe
///   5. `which sd_generate`
fn resolve_binary(override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        if p.exists() { return Ok(p.to_path_buf()); }
        return Err(DesktopError::bad_input(format!(
            "image.sd_generate_path is set but not found: {}",
            p.display()
        )));
    }
    if let Ok(env) = std::env::var("KLEARU_SD_GENERATE") {
        let p = PathBuf::from(env);
        if p.exists() { return Ok(p); }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("sd_generate");
            if sibling.exists() { return Ok(sibling); }
            // When running via `cargo tauri dev` the exe lives at
            // .../target/debug/klearu — sibling sd_generate is at .../target/debug/sd_generate.
            // Walk up looking for `target/{debug,release}/sd_generate`.
            for ancestor in parent.ancestors().take(4) {
                for profile in ["release", "debug"] {
                    let candidate = ancestor.join("target").join(profile).join("sd_generate");
                    if candidate.exists() { return Ok(candidate); }
                }
            }
        }
    }
    // PATH lookup as a last resort.
    if let Ok(out) = std::process::Command::new("which")
        .arg("sd_generate")
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                let p = PathBuf::from(s);
                if p.exists() { return Ok(p); }
            }
        }
    }
    Err(DesktopError::bad_input(
        "sd_generate not found. Configure image.sd_generate_path or set KLEARU_SD_GENERATE.",
    ))
}

/// Parse a single stderr line into a structured event, or return None if
/// the line is informational (caller turns it into a Log event).
///
/// Recognized patterns (per `sd_generate`'s `eraw_println!` output):
///   - `  step N/M (t=...) [Ts]`
///   - `step N/M (t=...):`
///   - `wrote /path/to/file.png`
fn parse_progress(job_id: u64, line: &str) -> Option<GenEvent> {
    let trimmed = line.trim_start();
    if let Some(rest) = trimmed.strip_prefix("step ") {
        // "N/M (t=...)..." — parse N/M.
        let slash = rest.find('/')?;
        let after_slash = &rest[slash + 1..];
        let space = after_slash.find(|c: char| !c.is_ascii_digit())?;
        let step_n: u32 = rest[..slash].parse().ok()?;
        let total: u32 = after_slash[..space].parse().ok()?;
        // Extract `[T.Ts]` if present, for "elapsed".
        let elapsed_s = parse_bracketed_secs(line).unwrap_or(0.0);
        return Some(GenEvent::Step {
            job_id,
            step: step_n,
            total,
            elapsed_s,
        });
    }
    if let Some(rest) = trimmed.strip_prefix("wrote ") {
        return Some(GenEvent::Done {
            job_id,
            path: rest.to_string(),
        });
    }
    None
}

fn parse_bracketed_secs(line: &str) -> Option<f32> {
    let lb = line.rfind('[')?;
    let rb = line[lb + 1..].find(']')? + lb + 1;
    let s = &line[lb + 1..rb];
    s.strip_suffix('s')?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_step_line() {
        let ev = parse_progress(7, "  step 12/30 (t=412) [2.3s]").unwrap();
        match ev {
            GenEvent::Step { job_id, step, total, elapsed_s } => {
                assert_eq!(job_id, 7);
                assert_eq!(step, 12);
                assert_eq!(total, 30);
                assert!((elapsed_s - 2.3).abs() < 1e-3);
            }
            _ => panic!("expected Step"),
        }
    }

    #[test]
    fn parses_wrote_line() {
        let ev = parse_progress(1, "wrote /tmp/out.png").unwrap();
        match ev {
            GenEvent::Done { path, .. } => assert_eq!(path, "/tmp/out.png"),
            _ => panic!("expected Done"),
        }
    }

    #[test]
    fn ignores_unrelated_lines() {
        assert!(parse_progress(0, "steps: 30, seed: 42").is_none());
        assert!(parse_progress(0, "[generate] loading UNet").is_none());
    }

    #[test]
    fn parses_krea2_lora_lists_and_probes_civitai_checkpoints() {
        let specs = parse_krea2_lora_specs(Some("/a/one.safetensors:0.7, /b/two.safetensors\n/c/three.safetensors:-0.25")).unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].path, PathBuf::from("/a/one.safetensors"));
        assert!((specs[0].strength - 0.7).abs() < 1e-6);
        assert_eq!(specs[1].path, PathBuf::from("/b/two.safetensors"));
        assert!((specs[1].strength - 1.0).abs() < 1e-6);
        assert_eq!(specs[2].path, PathBuf::from("/c/three.safetensors"));
        assert!((specs[2].strength + 0.25).abs() < 1e-6);

        let dir = std::env::temp_dir().join(format!("klearu-desktop-krea2-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. GGUF Krea 2 Turbo checkpoint
        let gguf_path = dir.join("krea2-turbo-Q4_K_M.gguf");
        {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            let name = b"model.diffusion_model.txtfusion.projector.weight";
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name);
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 { buf.push(0); }
            buf.extend_from_slice(&1.0_f32.to_le_bytes());
            std::fs::write(&gguf_path, &buf).unwrap();
        }
        let lora_path = dir.join("style.safetensors");
        std::fs::write(&lora_path, b"dummy").unwrap();

        let cfg_gguf = DiffusionConfig {
            checkpoint: Some(gguf_path),
            krea2_loras: Some(format!("{}:0.8", lora_path.display())),
            ..Default::default()
        };
        let info = probe_checkpoint(&cfg_gguf);
        #[cfg(target_os = "macos")]
        {
            assert_eq!(info.family, "krea2");
            assert_eq!(info.format, "gguf");
            assert_eq!(info.krea2_variant.as_deref(), Some("turbo"));
            assert!(!info.has_embedded_vae);
            assert!(!info.has_embedded_text_encoder);
            assert!(!info.has_scaled_fp8);
            assert_eq!(info.lora_count, 1);
            assert!(info.lora_error.is_none());
        }

        // 2. Bundled all-in-one scaled-FP8 Krea 2 Raw checkpoint + missing LoRA
        let bundled_path = dir.join("civitai-krea2-raw-aio.safetensors");
        {
            // Minimal valid safetensors containing transformer, FP8 scale, VAE, and TE markers.
            let header = serde_json::json!({
                "model.diffusion_model.txtfusion.projector.weight": { "dtype": "F32", "shape": [1], "data_offsets": [0, 4] },
                "model.diffusion_model.blocks.0.attn.wq.scale_weight": { "dtype": "F32", "shape": [1], "data_offsets": [4, 8] },
                "first_stage_model.encoder.conv1.weight": { "dtype": "F32", "shape": [1], "data_offsets": [8, 12] },
                "first_stage_model.decoder.conv1.weight": { "dtype": "F32", "shape": [1], "data_offsets": [12, 16] },
                "cond_stage_model.embed_tokens.weight": { "dtype": "F32", "shape": [1], "data_offsets": [16, 20] },
                "cond_stage_model.layers.0.self_attn.q_proj.weight": { "dtype": "F32", "shape": [1], "data_offsets": [20, 24] }
            })
            .to_string();
            let hb = header.as_bytes();
            let mut st = Vec::with_capacity(8 + hb.len() + 24);
            st.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            st.extend_from_slice(hb);
            for _ in 0..6 {
                st.extend_from_slice(&1.0_f32.to_le_bytes());
            }
            std::fs::write(&bundled_path, &st).unwrap();
        }
        let cfg_aio = DiffusionConfig {
            checkpoint: Some(bundled_path),
            krea2_loras: Some(dir.join("missing.safetensors").display().to_string()),
            ..Default::default()
        };
        let info_aio = probe_checkpoint(&cfg_aio);
        #[cfg(target_os = "macos")]
        {
            assert_eq!(info_aio.family, "krea2");
            assert_eq!(info_aio.format, "safetensors");
            assert_eq!(info_aio.krea2_variant.as_deref(), Some("raw"));
            assert!(info_aio.has_embedded_vae);
            assert!(info_aio.has_embedded_text_encoder);
            assert!(info_aio.has_scaled_fp8);
            assert_eq!(info_aio.lora_count, 1);
            assert!(info_aio.lora_error.as_deref().unwrap_or("").contains("not found"));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diffusion_config_from_memory_signature_and_env() {
        let dir = std::env::temp_dir().join(format!(
            "klearu-desktop-diff-cfg-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = crate::memory::MemoryStore::open(&dir.join("test.sqlite")).unwrap();

        let env_keys = [
            "KLEARU_WEIGHT_QUANT",
            "KLEARU_WEIGHT_QUANT_WY",
            "KLEARU_TEXT_ENCODER_WY",
            "KLEARU_TEXT_ENCODER_LEECH",
            "KLEARU_TEXT_ENCODER_E8",
            "KLEARU_EXOTIC_ATTN",
            "KLEARU_HSS_ATTN",
            "KLEARU_AMG_DENOISE",
            "KLEARU_WAVELET_SMOOTH",
            "KLEARU_SD_DEEPCACHE",
            "KLEARU_TOME_RATIO",
            "KLEARU_GPU_BACKEND",
            "KLEARU_HIDREAM_TAYLOR",
            "KLEARU_FLUX_TAYLOR",
            "KLEARU_KREA2_TAYLOR",
            "KLEARU_TAYLOR_MODE",
        ];
        let saved: Vec<(&str, Option<String>)> = env_keys
            .iter()
            .map(|&k| (k, std::env::var(k).ok()))
            .collect();
        for &k in &env_keys {
            std::env::remove_var(k);
        }

        store.settings_set("image.weight_quant", "leech2.5").unwrap();
        store.settings_set("image.wy_rank", "16").unwrap();
        store.settings_set("image.text_encoder_quant", "leech1.5").unwrap();
        store.settings_set("image.exotic_attn", "maxvol").unwrap();
        store.settings_set("image.exotic_attn_param", "48").unwrap();
        store.settings_set("image.amg_denoise", "3:0.15").unwrap();
        store.settings_set("image.wavelet_smooth", "3:16:0:1.0:0.005").unwrap();
        store.settings_set("image.deepcache", "2").unwrap();
        store.settings_set("image.tome_ratio", "0.25").unwrap();
        store.settings_set("image.gpu_backend", "cuda").unwrap();
        store.settings_set("image.temporal_cache_threshold", "0.25").unwrap();
        store.settings_set("image.temporal_cache_mode", "aaa").unwrap();

        let cfg = DiffusionConfig::from_memory(&store);
        assert_eq!(cfg.weight_quant.as_deref(), Some("leech2.5"));
        assert_eq!(cfg.wy_rank, 16);
        assert_eq!(cfg.text_encoder_quant.as_deref(), Some("leech1.5"));
        assert_eq!(cfg.exotic_attn.as_deref(), Some("maxvol"));
        assert_eq!(cfg.exotic_attn_param, Some(48));
        assert_eq!(cfg.amg_denoise.as_deref(), Some("3:0.15"));
        assert_eq!(cfg.wavelet_smooth.as_deref(), Some("3:16:0:1.0:0.005"));
        assert_eq!(cfg.deepcache_interval, 2);
        assert!((cfg.tome_ratio.unwrap() - 0.25).abs() < 1e-6);
        assert_eq!(cfg.gpu_backend.as_deref(), Some("cuda"));
        assert!((cfg.temporal_cache_threshold.unwrap() - 0.25).abs() < 1e-6);
        assert_eq!(cfg.temporal_cache_mode.as_deref(), Some("aaa"));

        // Resident cache signature changes when load-time quant/WY/text-encoder changes,
        // but remains identical when runtime-only knobs change.
        let ck = Path::new("/models/sdxl.safetensors");
        let tok = Path::new("/models/clip_l.json");
        let sig1 = sd_resident_signature(ck, tok, None, &cfg);

        let mut cfg_runtime_change = cfg.clone();
        cfg_runtime_change.exotic_attn = Some("fmm".into());
        cfg_runtime_change.amg_denoise = Some("none".into());
        cfg_runtime_change.wavelet_smooth = Some("3:16:0:1.0:0.01".into());
        cfg_runtime_change.deepcache_interval = 3;
        cfg_runtime_change.tome_ratio = Some(0.5);
        cfg_runtime_change.temporal_cache_threshold = Some(0.35);
        cfg_runtime_change.temporal_cache_mode = Some("loewner".into());
        assert_eq!(sig1, sd_resident_signature(ck, tok, None, &cfg_runtime_change));

        let mut cfg_quant_change = cfg.clone();
        cfg_quant_change.weight_quant = Some("svdleech2.5".into());
        assert_ne!(sig1, sd_resident_signature(ck, tok, None, &cfg_quant_change));

        let mut cfg_wy_change = cfg.clone();
        cfg_wy_change.wy_rank = 32;
        assert_ne!(sig1, sd_resident_signature(ck, tok, None, &cfg_wy_change));

        let mut cfg_te_change = cfg.clone();
        cfg_te_change.text_encoder_quant = Some("e8-3".into());
        assert_ne!(sig1, sd_resident_signature(ck, tok, None, &cfg_te_change));

        let mut cfg_gpu_change = cfg.clone();
        cfg_gpu_change.gpu_backend = Some("hip".into());
        assert_ne!(sig1, sd_resident_signature(ck, tok, None, &cfg_gpu_change));

        // Applying runtime env sets every configured KLEARU_* variable.
        cfg.apply_runtime_env();
        assert_eq!(std::env::var("KLEARU_WEIGHT_QUANT").ok().as_deref(), Some("leech2.5"));
        assert_eq!(std::env::var("KLEARU_WEIGHT_QUANT_WY").ok().as_deref(), Some("16"));
        assert_eq!(std::env::var("KLEARU_TEXT_ENCODER_WY").ok().as_deref(), Some("16"));
        assert_eq!(std::env::var("KLEARU_TEXT_ENCODER_LEECH").ok().as_deref(), Some("1.5"));
        assert!(std::env::var("KLEARU_TEXT_ENCODER_E8").is_err());
        assert_eq!(std::env::var("KLEARU_EXOTIC_ATTN").ok().as_deref(), Some("maxvol:48"));
        assert!(std::env::var("KLEARU_HSS_ATTN").is_err());
        assert_eq!(std::env::var("KLEARU_AMG_DENOISE").ok().as_deref(), Some("3:0.15"));
        assert_eq!(
            std::env::var("KLEARU_WAVELET_SMOOTH").ok().as_deref(),
            Some("3:16:0:1.0:0.005")
        );
        assert_eq!(std::env::var("KLEARU_SD_DEEPCACHE").ok().as_deref(), Some("2"));
        assert_eq!(std::env::var("KLEARU_TOME_RATIO").ok().as_deref(), Some("0.25"));
        assert_eq!(std::env::var("KLEARU_GPU_BACKEND").ok().as_deref(), Some("cuda"));
        assert_eq!(std::env::var("KLEARU_HIDREAM_TAYLOR").ok().as_deref(), Some("0.25"));
        assert_eq!(std::env::var("KLEARU_FLUX_TAYLOR").ok().as_deref(), Some("0.25"));
        assert_eq!(std::env::var("KLEARU_KREA2_TAYLOR").ok().as_deref(), Some("0.25"));
        assert_eq!(std::env::var("KLEARU_TAYLOR_MODE").ok().as_deref(), Some("aaa"));

        // Switching to HSS + E8 text encoder + ROCm/HIP + Loewner swaps env vars cleanly.
        let mut cfg_hss = cfg.clone();
        cfg_hss.exotic_attn = Some("hss".into());
        cfg_hss.exotic_attn_param = None;
        cfg_hss.text_encoder_quant = Some("e8-3".into());
        cfg_hss.gpu_backend = Some("rocm".into());
        cfg_hss.temporal_cache_threshold = Some(0.35);
        cfg_hss.temporal_cache_mode = Some("loewner".into());
        cfg_hss.apply_runtime_env();
        assert_eq!(std::env::var("KLEARU_HSS_ATTN").ok().as_deref(), Some("1"));
        assert!(std::env::var("KLEARU_EXOTIC_ATTN").is_err());
        assert_eq!(std::env::var("KLEARU_TEXT_ENCODER_E8").ok().as_deref(), Some("3"));
        assert!(std::env::var("KLEARU_TEXT_ENCODER_LEECH").is_err());
        assert_eq!(std::env::var("KLEARU_GPU_BACKEND").ok().as_deref(), Some("hip"));
        assert_eq!(std::env::var("KLEARU_HIDREAM_TAYLOR").ok().as_deref(), Some("0.35"));
        assert_eq!(std::env::var("KLEARU_FLUX_TAYLOR").ok().as_deref(), Some("0.35"));
        assert_eq!(std::env::var("KLEARU_KREA2_TAYLOR").ok().as_deref(), Some("0.35"));
        assert_eq!(std::env::var("KLEARU_TAYLOR_MODE").ok().as_deref(), Some("loewner"));

        // Resetting everything clears Desktop-owned env vars cleanly.
        DiffusionConfig::default().apply_runtime_env();
        for &k in &env_keys {
            assert!(std::env::var(k).is_err(), "expected {k} to be cleared");
        }

        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validates_wavelet_smooth_specs() {
        assert!(validate_wavelet_smooth_opt(None).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("off")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("none")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("3:16:0:1.0:0.005")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("3:16:0:1.0:0.01")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("3:16:0:0.85:0.005:0.7")).is_ok());
        assert!(validate_wavelet_smooth_opt(Some("not-a-spec")).is_err());
        assert!(validate_wavelet_smooth_opt(Some("3:1:0:0.85")).is_err()); // poly_order < 2
    }
}
