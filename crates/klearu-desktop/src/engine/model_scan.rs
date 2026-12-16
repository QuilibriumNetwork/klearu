//! Header-only model file classifier and messy-folder scanner for the desktop app.
//!
//! Lets a user point at any disorganized directory (e.g. `~/Downloads` or
//! `~/models`) or drop arbitrary files onto Settings and immediately learn what
//! each `.safetensors`, `.gguf`, `tokenizer.json`, or diffusers folder is and
//! which setting slot it belongs in — without loading weight payloads into RAM.

use std::path::Path;

use serde::Serialize;

use crate::error::{DesktopError, Result};

/// One discovered model file, companion weight, tokenizer, LoRA, or model dir.
#[derive(Debug, Clone, Serialize)]
pub struct DiscoveredModelFile {
    pub path: String,
    pub name: String,
    /// Target setting key (e.g. `"image.checkpoint"`, `"image.krea2_vae"`),
    /// or `None` when recognized as unsupported / unrelated.
    pub setting_key: Option<String>,
    /// `"checkpoint"` | `"companion"` | `"lora"` | `"video"` | `"other"`
    pub category: String,
    /// `"krea2"` | `"flux"` | `"hidream"` | `"sdxl"` | `"sd15"` | `"sd"` | `"wan"` | `"unknown"`
    pub family: String,
    /// Short human-readable classification, e.g. `"Krea 2 Turbo (GGUF)"`.
    pub label: String,
    /// Plain-English explanation of what this file does / where it goes.
    pub detail: String,
    /// True for multi-entry settings (`image.krea2_loras`).
    pub append: bool,
    pub size_mb: u64,
}

const MAX_SCAN_DEPTH: usize = 4;
const MAX_SCAN_RESULTS: usize = 200;

/// Recursively scan `root` (up to depth 4) and classify every model directory,
/// `.safetensors`, `.gguf`, and `tokenizer*.json` found.
pub fn scan_folder(root: &Path) -> Result<Vec<DiscoveredModelFile>> {
    if !root.exists() {
        return Err(DesktopError::bad_input(format!(
            "folder not found: {}",
            root.display()
        )));
    }
    let mut out = Vec::new();
    if root.is_file() {
        if let Some(item) = classify_path(root) {
            out.push(item);
        }
        return Ok(out);
    }
    walk_dir(root, 0, &mut out);
    out.sort_by(|a, b| {
        category_rank(&a.category)
            .cmp(&category_rank(&b.category))
            .then_with(|| a.family.cmp(&b.family))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    Ok(out)
}

fn category_rank(cat: &str) -> u8 {
    match cat {
        "checkpoint" => 0,
        "companion" => 1,
        "lora" => 2,
        "video" => 3,
        _ => 4,
    }
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "node_modules" | "target" | "__pycache__" | "venv" | ".venv" | "dist" | "build"
        )
}

fn walk_dir(dir: &Path, depth: usize, out: &mut Vec<DiscoveredModelFile>) {
    if depth > MAX_SCAN_DEPTH || out.len() >= MAX_SCAN_RESULTS {
        return;
    }
    // Check whether this directory itself is a complete model or component dir
    // (only for depth > 0, or if the user directly picked a model directory).
    if let Some(classified) = classify_dir(dir) {
        out.push(classified);
        return; // Don't spam internal shards of a recognized diffusers directory.
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if out.len() >= MAX_SCAN_RESULTS {
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if p.is_dir() {
            if !should_skip_dir(name) {
                walk_dir(&p, depth + 1, out);
            }
        } else if p.is_file() {
            if let Some(item) = classify_file(&p) {
                out.push(item);
            }
        }
    }
}

/// Classify a single file or directory path (used by both folder scan and
/// drag-and-drop / single-file auto-assign).
pub fn classify_path(path: &Path) -> Option<DiscoveredModelFile> {
    if path.is_dir() {
        classify_dir(path)
    } else if path.is_file() {
        classify_file(path)
    } else {
        None
    }
}

fn dir_size_mb(dir: &Path) -> u64 {
    let mut bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_file() {
                    bytes = bytes.saturating_add(m.len());
                } else if m.is_dir() {
                    if let Ok(sub) = std::fs::read_dir(e.path()) {
                        for se in sub.flatten() {
                            if let Ok(sm) = se.metadata() {
                                if sm.is_file() {
                                    bytes = bytes.saturating_add(sm.len());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    bytes / (1024 * 1024)
}

fn file_size_mb(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len() / (1024 * 1024)).unwrap_or(0)
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(String::from)
        .unwrap_or_else(|| path.display().to_string())
}

fn is_wan22_dir(dir: &Path) -> bool {
    if !(dir.join("transformer").is_dir()
        && dir.join("vae").is_dir()
        && dir.join("text_encoder").is_dir()
        && dir.join("tokenizer").is_dir())
    {
        return false;
    }
    if let Ok(txt) = std::fs::read_to_string(dir.join("model_index.json")) {
        if txt.contains("WanPipeline") || txt.contains("WanImageToVideo") {
            return true;
        }
    }
    if let Ok(txt) = std::fs::read_to_string(dir.join("vae/config.json")) {
        if txt.contains("AutoencoderKLWan") && txt.contains("\"z_dim\": 48") {
            return true;
        }
    }
    false
}

fn classify_dir(dir: &Path) -> Option<DiscoveredModelFile> {
    let path = dir.display().to_string();
    let name = display_name(dir);

    #[cfg(target_os = "macos")]
    {
        if klearu_diffusion::krea2::runner::is_krea2_checkpoint(dir) {
            let v = match klearu_diffusion::krea2::runner::detect_variant(dir) {
                klearu_diffusion::krea2::runner::Krea2Variant::Turbo => "Turbo",
                klearu_diffusion::krea2::runner::Krea2Variant::Raw => "Raw",
            };
            return Some(DiscoveredModelFile {
                path,
                name,
                setting_key: Some("image.checkpoint".into()),
                category: "checkpoint".into(),
                family: "krea2".into(),
                label: format!("Krea 2 {v} (diffusers dir)"),
                detail: "Main Krea 2 model directory (includes transformer and companions).".into(),
                append: false,
                size_mb: dir_size_mb(dir),
            });
        }
        if klearu_diffusion::hidream::runner::is_hidream_dir(dir) {
            return Some(DiscoveredModelFile {
                path,
                name,
                setting_key: Some("image.checkpoint".into()),
                category: "checkpoint".into(),
                family: "hidream".into(),
                label: "HiDream-O1 (self-contained dir)".into(),
                detail: "Main HiDream-O1 model directory — needs no extra files.".into(),
                append: false,
                size_mb: dir_size_mb(dir),
            });
        }
        if klearu_diffusion::flux_runner::is_flux_checkpoint(dir) {
            return Some(DiscoveredModelFile {
                path,
                name,
                setting_key: Some("image.checkpoint".into()),
                category: "checkpoint".into(),
                family: "flux".into(),
                label: "Flux (diffusers dir)".into(),
                detail: "Main Flux model directory (needs CLIP-L & T5 tokenizers).".into(),
                append: false,
                size_mb: dir_size_mb(dir),
            });
        }
    }

    if is_wan22_dir(dir) {
        return Some(DiscoveredModelFile {
            path,
            name,
            setting_key: Some("image.wan_root".into()),
            category: "video".into(),
            family: "wan".into(),
            label: "Wan 2.2 video model (dir)".into(),
            detail: "Video generation model (used when switching composer to Video → Wan 2.2).".into(),
            append: false,
            size_mb: dir_size_mb(dir),
        });
    }

    // Standalone component directories (e.g. a downloaded Qwen3-VL-4B folder or Qwen-Image VAE folder).
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(cfg) = std::fs::read_to_string(&cfg_path) {
            if cfg.contains("AutoencoderKLQwenImage")
                || (cfg.contains("AutoencoderKLWan") && cfg.contains("latents_mean") && cfg.contains("\"z_dim\": 16"))
            {
                if dir_has_weights(dir) {
                    return Some(DiscoveredModelFile {
                        path,
                        name,
                        setting_key: Some("image.krea2_vae".into()),
                        category: "companion".into(),
                        family: "krea2".into(),
                        label: "Krea 2 VAE (Qwen-Image dir)".into(),
                        detail: "Decodes Krea 2 latents into RGB pixels.".into(),
                        append: false,
                        size_mb: dir_size_mb(dir),
                    });
                }
            }
            let is_qwen35_cfg = cfg.contains("qwen3_5") || cfg.contains("\"vocab_size\": 248320");
            if !is_qwen35_cfg
                && (cfg.contains("qwen3_vl") || (cfg.contains("\"hidden_size\": 2560") && cfg.contains("qwen3")))
            {
                if dir_has_weights(dir) {
                    return Some(DiscoveredModelFile {
                        path,
                        name,
                        setting_key: Some("image.krea2_text_encoder".into()),
                        category: "companion".into(),
                        family: "krea2".into(),
                        label: "Krea 2 text encoder (Qwen3-VL dir)".into(),
                        detail: "Encodes prompts for Krea 2.".into(),
                        append: false,
                        size_mb: dir_size_mb(dir),
                    });
                }
            }
        }
    }

    None
}

fn dir_has_weights(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
                    })
            })
        })
        .unwrap_or(false)
}

fn classify_file(path: &Path) -> Option<DiscoveredModelFile> {
    let ext = path.extension().and_then(|e| e.to_str())?.to_ascii_lowercase();
    match ext.as_str() {
        "json" => classify_tokenizer_json(path),
        "safetensors" | "gguf" => classify_weight_file(path, &ext),
        _ => None,
    }
}

fn classify_tokenizer_json(path: &Path) -> Option<DiscoveredModelFile> {
    let name = display_name(path);
    let lower_path = path.to_string_lossy().to_ascii_lowercase();
    if !name.to_ascii_lowercase().contains("tokenizer") {
        return None;
    }
    // Skip tiny tokenizer_config.json files; real HuggingFace `tokenizer.json`
    // has `"model"` and `"vocab"` (typically 500 KB – 15 MB).
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() < 10_000 || meta.len() > 64 * 1024 * 1024 {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let size_mb = meta.len() / (1024 * 1024);

    if text.contains("<|im_start|>") && text.contains("<|im_end|>") {
        use klearu_diffusion::krea2::text::{inspect_qwen3_tokenizer_text, Qwen3TokenizerCheck};
        return match inspect_qwen3_tokenizer_text(&text) {
            Qwen3TokenizerCheck::Compatible => Some(DiscoveredModelFile {
                path: path.display().to_string(),
                name,
                setting_key: Some("image.krea2_tokenizer".into()),
                category: "companion".into(),
                family: "krea2".into(),
                label: "Krea 2 tokenizer (Qwen3 / Qwen3-VL 151k)".into(),
                detail: "Splits prompts into tokens for Krea 2's Qwen3-VL-4B encoder.".into(),
                append: false,
                size_mb,
            }),
            Qwen3TokenizerCheck::Qwen35Incompatible { .. } => Some(DiscoveredModelFile {
                path: path.display().to_string(),
                name,
                setting_key: None,
                category: "other".into(),
                family: "unknown".into(),
                label: "Qwen 3.5 tokenizer (248k — not for Krea 2)".into(),
                detail: "Qwen 3.5 uses a 248k vocab (<|im_start|>=248045); Krea 2 needs a Qwen3 / Qwen3-VL 151k tokenizer.json (<|im_start|>=151644).".into(),
                append: false,
                size_mb,
            }),
            Qwen3TokenizerCheck::Incompatible(reason) => Some(DiscoveredModelFile {
                path: path.display().to_string(),
                name,
                setting_key: None,
                category: "other".into(),
                family: "unknown".into(),
                label: "ChatML tokenizer (not Qwen3 151k)".into(),
                detail: reason,
                append: false,
                size_mb,
            }),
        };
    }
    if text.contains("<|startoftext|>") && text.contains("<|endoftext|>") {
        let is_clip_g = lower_path.contains("clip_g")
            || lower_path.contains("clip-g")
            || lower_path.contains("clipg")
            || lower_path.contains("tokenizer_2")
            || lower_path.contains("tokenizer2")
            || lower_path.contains("open_clip");
        return Some(DiscoveredModelFile {
            path: path.display().to_string(),
            name,
            setting_key: Some(if is_clip_g { "image.tokenizer_g" } else { "image.tokenizer_l" }.into()),
            category: "companion".into(),
            family: if is_clip_g { "sdxl" } else { "sd" }.into(),
            label: if is_clip_g { "CLIP-G tokenizer (SDXL)" } else { "CLIP-L tokenizer (SD / SDXL / Flux)" }.into(),
            detail: if is_clip_g {
                "Second CLIP tokenizer required by SDXL checkpoints.".into()
            } else {
                "CLIP-L tokenizer used by SD 1.5, SDXL, and Flux.".into()
            },
            append: false,
            size_mb,
        });
    }
    if text.contains("<extra_id_0>") || (text.contains("</s>") && text.contains("<unk>") && text.contains("Unigram")) {
        return Some(DiscoveredModelFile {
            path: path.display().to_string(),
            name,
            setting_key: Some("image.flux_t5_tokenizer".into()),
            category: "companion".into(),
            family: "flux".into(),
            label: "T5 tokenizer (Flux)".into(),
            detail: "SentencePiece tokenizer for Flux's T5-XXL encoder.".into(),
            append: false,
            size_mb,
        });
    }
    None
}

fn classify_weight_file(path: &Path, ext: &str) -> Option<DiscoveredModelFile> {
    let comp = klearu_diffusion::weight::loader::ComponentTensors::open_file(path).ok()?;
    let name = display_name(path);
    let path_str = path.display().to_string();
    let size_mb = file_size_mb(path);
    let is_gguf = ext == "gguf";
    let has_fp8_scales = comp.tensors.keys().any(|k| {
        k.ends_with(".scale_weight")
            || k.ends_with(".weight_scale")
            || k.ends_with(".weight_scale_inv")
            || k.ends_with("_scale")
    });

    // 1. Krea 2 checkpoint (standalone transformer or all-in-one bundled; BF16/FP8/scaled-FP8/GGUF)
    if klearu_diffusion::krea2::names::is_krea2_transformer(&comp) {
        let lower = name.to_ascii_lowercase();
        let variant = if lower.contains("turbo") { "Turbo" } else { "Raw" };
        let has_vae = klearu_diffusion::vae3d::weight::has_qwen_vae(&comp);
        let has_te = klearu_diffusion::krea2::text::has_qwen3_text(&comp);
        let quant = if is_gguf {
            "GGUF"
        } else if has_fp8_scales {
            "scaled FP8"
        } else {
            "safetensors"
        };
        let bundle = match (has_vae, has_te) {
            (true, true) => " · all-in-one (bundled VAE + text encoder)",
            (true, false) => " · bundled VAE",
            (false, true) => " · bundled text encoder",
            (false, false) => "",
        };
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.checkpoint".into()),
            category: "checkpoint".into(),
            family: "krea2".into(),
            label: format!("Krea 2 {variant} ({quant}{bundle})"),
            detail: if has_vae && has_te {
                "All-in-one Krea 2 checkpoint — only needs tokenizer.json (or HF cache).".into()
            } else {
                "Main Krea 2 transformer checkpoint.".into()
            },
            append: false,
            size_mb,
        });
    }

    // 2. Flux / SDXL / SD 1.5 single-file checkpoints (safetensors) — check full
    //    diffusion checkpoints BEFORE standalone companions so a bundled model's
    //    embedded VAE or text encoder is never mistaken for a standalone companion.
    if !is_gguf {
        if let Ok(loader) = klearu_diffusion::weight::SingleFileLoader::open(path) {
            match loader.variant {
                klearu_diffusion::weight::SDFormat::Flux => {
                    let has_vae = comp.has("ae.encoder.conv_in.weight") || comp.has("vae.encoder.conv_in.weight");
                    let has_t5 = comp.tensors.keys().any(|k| k.starts_with("text_encoders.t5xxl."));
                    let note = if has_vae && has_t5 { "bundled" } else { "transformer-only" };
                    return Some(DiscoveredModelFile {
                        path: path_str,
                        name,
                        setting_key: Some("image.checkpoint".into()),
                        category: "checkpoint".into(),
                        family: "flux".into(),
                        label: format!("Flux checkpoint ({note})"),
                        detail: if has_vae && has_t5 {
                            "Main Flux all-in-one checkpoint (needs CLIP-L & T5 tokenizers).".into()
                        } else {
                            "Flux transformer — also needs Flux VAE, CLIP-L, T5-XXL, and tokenizers.".into()
                        },
                        append: false,
                        size_mb,
                    });
                }
                klearu_diffusion::weight::SDFormat::Sdxl => {
                    return Some(DiscoveredModelFile {
                        path: path_str,
                        name,
                        setting_key: Some("image.checkpoint".into()),
                        category: "checkpoint".into(),
                        family: "sdxl".into(),
                        label: "SDXL checkpoint".into(),
                        detail: "Main SDXL checkpoint (needs CLIP-L and CLIP-G tokenizers).".into(),
                        append: false,
                        size_mb,
                    });
                }
                klearu_diffusion::weight::SDFormat::Sd15 => {
                    return Some(DiscoveredModelFile {
                        path: path_str,
                        name,
                        setting_key: Some("image.checkpoint".into()),
                        category: "checkpoint".into(),
                        family: "sd15".into(),
                        label: "SD 1.5 checkpoint".into(),
                        detail: "Main SD 1.5 checkpoint (needs CLIP-L tokenizer).".into(),
                        append: false,
                        size_mb,
                    });
                }
                _ => {}
            }
        }
    }

    // 3. Krea 2 LoRA / DoRA
    if klearu_diffusion::krea2::lora::is_krea2_lora(&comp) {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.krea2_loras".into()),
            category: "lora".into(),
            family: "krea2".into(),
            label: "Krea 2 LoRA / DoRA".into(),
            detail: "Style/concept adapter merged into Krea 2 before GPU upload.".into(),
            append: true,
            size_mb,
        });
    }

    // 4. Qwen3-VL-4B text encoder (standalone safetensors or llama.cpp GGUF).
    //    Check hidden_size == 2560 (when real-sized, > 64) so chat LLMs like
    //    Qwen3-8B (4096) in the same folder aren't assigned to Krea 2.
    if klearu_diffusion::krea2::text::has_qwen3_text(&comp) {
        let embed_shape = comp
            .tensors
            .iter()
            .find(|(k, _)| k.ends_with("embed_tokens.weight") || k.ends_with("token_embd.weight"))
            .map(|(_, r)| r.shape.as_slice());
        let vocab = embed_shape.and_then(|s| s.first().copied());
        let hidden = embed_shape.and_then(|s| s.last().copied());
        if let Some(v) = vocab {
            if v > 64 && v != klearu_diffusion::krea2::text::QWEN3_VOCAB_SIZE {
                return Some(DiscoveredModelFile {
                    path: path_str,
                    name,
                    setting_key: None,
                    category: "other".into(),
                    family: "unknown".into(),
                    label: format!("Qwen LLM (vocab={v}, not Qwen3-VL 151k)"),
                    detail: "Krea 2 requires Qwen3-VL-4B (vocab=151936, hidden_size=2560); Qwen 3.5 (248k) is incompatible.".into(),
                    append: false,
                    size_mb,
                });
            }
        }
        if let Some(h) = hidden {
            if h > 64 && h != 2560 {
                return Some(DiscoveredModelFile {
                    path: path_str,
                    name,
                    setting_key: None,
                    category: "other".into(),
                    family: "unknown".into(),
                    label: format!("Qwen3 LLM (hidden_size={h}, not 4B)"),
                    detail: "Krea 2 requires Qwen3-VL-4B (hidden_size=2560); use this in Local Chat instead.".into(),
                    append: false,
                    size_mb,
                });
            }
        }
        let quant = if is_gguf { "GGUF" } else if has_fp8_scales { "scaled FP8" } else { "safetensors" };
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.krea2_text_encoder".into()),
            category: "companion".into(),
            family: "krea2".into(),
            label: format!("Krea 2 text encoder (Qwen3-VL-4B · {quant})"),
            detail: "Encodes text prompts for Krea 2.".into(),
            append: false,
            size_mb,
        });
    }

    // 5. Qwen-Image / Wan 2.1 VAE (Diffusers or ComfyUI naming)
    if klearu_diffusion::vae3d::weight::has_qwen_vae(&comp) {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.krea2_vae".into()),
            category: "companion".into(),
            family: "krea2".into(),
            label: "Krea 2 VAE (Qwen-Image)".into(),
            detail: "Decodes Krea 2 latents into RGB images (works in Diffusers & ComfyUI naming).".into(),
            append: false,
            size_mb,
        });
    }

    // 6. AnimateDiff motion adapter
    if comp.tensors.keys().any(|k| k.contains(".motion_modules.")) {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.motion_adapter".into()),
            category: "video".into(),
            family: "sd".into(),
            label: "AnimateDiff motion adapter".into(),
            detail: "Adds temporal motion for SD 1.5 / SDXL video mode.".into(),
            append: false,
            size_mb,
        });
    }

    // 7. Standalone 2D SD / SDXL VAE (4 latent channels — checkpoints already bundle one)
    if comp.has("encoder.conv_in.weight")
        && comp.has("decoder.conv_in.weight")
        && comp.shape("decoder.conv_in.weight").is_some_and(|s| s.len() == 4 && s[1] == 4)
    {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: None,
            category: "other".into(),
            family: "sd".into(),
            label: "SD / SDXL standalone VAE".into(),
            detail: "4-channel 2D VAE (SD 1.5 & SDXL checkpoints already include their own VAE).".into(),
            append: false,
            size_mb,
        });
    }

    // 7. Flux standalone companion weights (AE VAE, T5-XXL, CLIP-L)
    if comp.has("encoder.conv_in.weight")
        && comp.has("decoder.conv_in.weight")
        && comp.shape("decoder.conv_in.weight").is_some_and(|s| s.len() == 4 && s[1] == 16)
    {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.flux_vae".into()),
            category: "companion".into(),
            family: "flux".into(),
            label: "Flux VAE (ae.safetensors)".into(),
            detail: "16-channel AutoEncoder for standalone Flux checkpoints.".into(),
            append: false,
            size_mb,
        });
    }
    if comp.has("encoder.block.0.layer.0.SelfAttention.q.weight")
        || comp.has("transformer.encoder.block.0.layer.0.SelfAttention.q.weight")
    {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.flux_t5".into()),
            category: "companion".into(),
            family: "flux".into(),
            label: "Flux T5-XXL text encoder".into(),
            detail: "T5-XXL encoder for standalone Flux checkpoints.".into(),
            append: false,
            size_mb,
        });
    }
    if comp.has("text_model.encoder.layers.0.self_attn.q_proj.weight")
        && comp.shape("text_model.encoder.layers.0.self_attn.q_proj.weight").is_some_and(|s| s == [768, 768])
    {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: Some("image.flux_clip_l".into()),
            category: "companion".into(),
            family: "flux".into(),
            label: "Flux CLIP-L text encoder".into(),
            detail: "CLIP-L encoder for standalone Flux checkpoints.".into(),
            append: false,
            size_mb,
        });
    }

    // 8. Non-Krea2 LoRAs / unrecognized weights — report explicitly so users aren't left guessing.
    let is_some_lora = comp.tensors.keys().any(|k| {
        k.ends_with(".lora_down.weight")
            || k.ends_with(".lora_up.weight")
            || k.ends_with(".lora_A.weight")
            || k.ends_with(".lora_B.weight")
    });
    if is_some_lora {
        return Some(DiscoveredModelFile {
            path: path_str,
            name,
            setting_key: None,
            category: "other".into(),
            family: "unknown".into(),
            label: "LoRA (not Krea 2)".into(),
            detail: "Looks like a Flux / SDXL / SD LoRA — Klearu currently supports Krea 2 LoRAs.".into(),
            append: false,
            size_mb,
        });
    }

    Some(DiscoveredModelFile {
        path: path_str,
        name,
        setting_key: None,
        category: "other".into(),
        family: "unknown".into(),
        label: if is_gguf { "Unrecognized GGUF weights" } else { "Unrecognized safetensors" }.into(),
        detail: "Could not match this file to a known image checkpoint, VAE, text encoder, or LoRA.".into(),
        append: false,
        size_mb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_st(path: &Path, tensors: &[(&str, Vec<usize>)]) {
        let mut offset = 0usize;
        let mut map = serde_json::Map::new();
        for (name, shape) in tensors {
            let numel: usize = shape.iter().product::<usize>().max(1);
            let bytes = numel * 4;
            map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes]
                }),
            );
            offset += bytes;
        }
        let header = serde_json::Value::Object(map).to_string();
        let hb = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hb.len() + offset);
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(hb);
        buf.resize(8 + hb.len() + offset, 0);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn scans_and_classifies_disorganized_folder_accurately() {
        let dir = std::env::temp_dir().join(format!("klearu-model-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();

        // Krea 2 GGUF checkpoint
        let gguf = dir.join("krea2-turbo-Q4_K_M.gguf");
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
            std::fs::write(&gguf, buf).unwrap();
        }

        // Krea 2 LoRA
        write_st(
            &dir.join("painterly.safetensors"),
            &[
                ("transformer.transformer_blocks.0.attn.to_gate.lora_A.weight", vec![4, 8]),
                ("transformer.transformer_blocks.0.attn.to_gate.lora_B.weight", vec![8, 4]),
            ],
        );

        // Flux LoRA (must NOT be classified as Krea 2 LoRA)
        write_st(
            &dir.join("flux_style.safetensors"),
            &[
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", vec![4, 8]),
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight", vec![8, 4]),
            ],
        );

        // ComfyUI Qwen-Image VAE
        write_st(
            &dir.join("sub/qwen_image_vae.safetensors"),
            &[
                ("encoder.conv1.weight", vec![1]),
                ("decoder.conv1.weight", vec![1]),
            ],
        );

        // Flux 2D AE VAE (must NOT match Qwen-Image VAE!)
        write_st(
            &dir.join("sub/ae.safetensors"),
            &[
                ("encoder.conv_in.weight", vec![2, 3, 3, 3]),
                ("decoder.conv_in.weight", vec![2, 16, 3, 3]),
            ],
        );

        // SDXL checkpoint containing embedded 2D `first_stage_model.*` VAE with
        // 4D `quant_conv.weight` — must classify as SDXL checkpoint, NOT Krea 2 VAE!
        write_st(
            &dir.join("sdxl_base.safetensors"),
            &[
                ("model.diffusion_model.label_emb.0.0.weight", vec![2, 2]),
                ("conditioner.embedders.1.model.token_embedding.weight", vec![2, 2]),
                ("first_stage_model.encoder.conv_in.weight", vec![2, 3, 3, 3]),
                ("first_stage_model.decoder.conv_in.weight", vec![2, 4, 3, 3]),
                ("first_stage_model.quant_conv.weight", vec![8, 8, 1, 1]),
                ("first_stage_model.encoder.norm_out.weight", vec![2]),
            ],
        );

        // Standalone 2D SDXL VAE — must NOT match Krea 2 VAE!
        write_st(
            &dir.join("sdxl_vae.safetensors"),
            &[
                ("encoder.conv_in.weight", vec![2, 3, 3, 3]),
                ("decoder.conv_in.weight", vec![2, 4, 3, 3]),
                ("quant_conv.weight", vec![8, 8, 1, 1]),
                ("encoder.norm_out.weight", vec![2]),
            ],
        );

        // Qwen3-8B chat LLM (hidden_size=4096) — must NOT match Krea 2's 4B (2560) text encoder!
        write_st(
            &dir.join("qwen3_8b.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![2, 4096]),
                ("model.layers.0.self_attn.q_proj.weight", vec![2, 4096]),
            ],
        );

        // Standalone Qwen3-VL text encoder
        write_st(
            &dir.join("qwen_3_4b.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![2, 2]),
                ("model.layers.0.self_attn.q_proj.weight", vec![2, 2]),
            ],
        );

        // Qwen3 (151k) tokenizer.json (padded > 10KB like a real tokenizer.json)
        let mut qwen_tok = String::from(
            r#"{"added_tokens":[{"id":151644,"content":"<|im_start|>"},{"id":151645,"content":"<|im_end|>"}],"pad":""#,
        );
        qwen_tok.push_str(&"a".repeat(12_000));
        qwen_tok.push_str(r#""}"#);
        std::fs::write(dir.join("qwen_tokenizer.json"), qwen_tok).unwrap();

        // Qwen 3.5 (248k) tokenizer.json must NOT be assigned to Krea 2
        let mut qwen35_tok = String::from(
            r#"{"added_tokens":[{"id":248045,"content":"<|im_start|>"},{"id":248046,"content":"<|im_end|>"}],"pad":""#,
        );
        qwen35_tok.push_str(&"a".repeat(12_000));
        qwen35_tok.push_str(r#""}"#);
        std::fs::write(dir.join("qwen35_tokenizer.json"), qwen35_tok).unwrap();

        let found = scan_folder(&dir).unwrap();
        let by_name = |n: &str| found.iter().find(|f| f.name == n).unwrap_or_else(|| panic!("missing {n} in {found:?}"));

        assert_eq!(by_name("krea2-turbo-Q4_K_M.gguf").setting_key.as_deref(), Some("image.checkpoint"));
        assert_eq!(by_name("krea2-turbo-Q4_K_M.gguf").family, "krea2");

        assert_eq!(by_name("painterly.safetensors").setting_key.as_deref(), Some("image.krea2_loras"));
        assert!(by_name("painterly.safetensors").append);

        assert_eq!(by_name("flux_style.safetensors").setting_key, None);
        assert!(by_name("flux_style.safetensors").label.contains("not Krea 2"));

        assert_eq!(by_name("qwen_image_vae.safetensors").setting_key.as_deref(), Some("image.krea2_vae"));
        assert_eq!(by_name("ae.safetensors").setting_key.as_deref(), Some("image.flux_vae"));
        assert_eq!(by_name("sdxl_base.safetensors").setting_key.as_deref(), Some("image.checkpoint"));
        assert_eq!(by_name("sdxl_base.safetensors").family, "sdxl");
        assert_eq!(by_name("sdxl_vae.safetensors").setting_key, None);
        assert!(by_name("sdxl_vae.safetensors").label.contains("SD / SDXL"));
        assert_eq!(by_name("qwen3_8b.safetensors").setting_key, None);
        assert!(by_name("qwen3_8b.safetensors").label.contains("not 4B"));
        assert_eq!(by_name("qwen_3_4b.safetensors").setting_key.as_deref(), Some("image.krea2_text_encoder"));
        assert_eq!(by_name("qwen_tokenizer.json").setting_key.as_deref(), Some("image.krea2_tokenizer"));
        assert_eq!(by_name("qwen35_tokenizer.json").setting_key, None);
        assert!(by_name("qwen35_tokenizer.json").label.contains("Qwen 3.5"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
