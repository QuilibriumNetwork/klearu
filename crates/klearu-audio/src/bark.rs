//! 100% Native Pure-Rust **Suno Bark** (`suno/bark-small` & `suno/bark`) Text-to-Audio
//! & Neural Speech Synthesis Engine.
//!
//! Implements the complete 4-stage Bark generative audio pipeline directly in Rust with
//! zero Python or OS TTS dependencies, decoding directly through Klearu's native
//! `facebook/encodec_24khz` RVQ-8 neural audio codec ([`PretrainedAudioCodec`]):
//!
//! 1. **Stage 1 — Semantic (`BarkCausalModel`, 49.9 Hz)**: Tokenizes text with Hugging Face
//!    multilingual BERT (`tokenizer.json`), builds the 257-position `merge_context` prompt,
//!    and autoregressively generates semantic audio tokens (`0..10_000`) with a per-head
//!    contiguous KV-cache and early-EOS threshold (`min_eos_p`).
//! 2. **Stage 2 — Coarse Acoustics (`BarkCausalModel`, 75 Hz, RVQ codebooks 0–1)**:
//!    Translates semantic tokens into interleaved EnCodec coarse codebook tokens (`10_000..11_024`
//!    and `11_024..12_048`) using Bark's sliding-window causal generation loop.
//! 3. **Stage 3 — Fine Acoustics (`BarkFineModel`, 75 Hz, RVQ codebooks 2–7)**:
//!    Non-causal bidirectional transformer iteratively predicting EnCodec codebooks `2..8`
//!    from the cumulative embeddings of preceding codebooks plus the masked query embedding.
//! 4. **Stage 4 — Neural Waveform Decode (`PretrainedAudioCodec`, 24 kHz)**:
//!    Dequantizes the 8 RVQ codebooks and runs the full SEANet + LSTM causal EnCodec decoder
//!    to produce a `24 kHz` mono [`AudioBuffer`].
//!
//! Supports both `suno/bark-small` (~1.68 GB `model.safetensors`, 12 layers, `H = 768`) and
//! `suno/bark` (~4.5 GB, 24 layers, `H = 1024`), Apple AMX / BLAS-3 (`klearu_accel::blas`)
//! prefill & bidirectional attention, SIMD 4-row GEMV (`klearu_accel::simd`) KV-cache decode,
//! and cooperative cancellation via `AtomicBool`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use std::sync::OnceLock;
use std::sync::Arc;

use half::bf16;
use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::simd::{dense_dot_dense_simd, gemv_4rows_simd};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::encodec::{EncodecConfig, PretrainedAudioCodec};
use crate::error::{AudioError, Result};
use crate::io::AudioBuffer;
use crate::pytorch_bin::{parse_npy_i64, TensorArchive, ZipStoredArchive};

// ---------------------------------------------------------------------------
// Suno Bark Protocol Constants (exact Hugging Face / suno-ai/bark values)
// ---------------------------------------------------------------------------

pub const BARK_SAMPLE_RATE: u32 = 24_000;
pub const BARK_SEMANTIC_VOCAB_SIZE: usize = 10_000;
pub const BARK_SEMANTIC_PAD_TOKEN: usize = 10_000;
pub const BARK_TEXT_ENCODING_OFFSET: usize = 10_048;
pub const BARK_TEXT_PAD_TOKEN: usize = 129_595;
pub const BARK_SEMANTIC_INFER_TOKEN: usize = 129_599;
pub const BARK_COARSE_SEMANTIC_PAD_TOKEN: usize = 12_048;
pub const BARK_COARSE_INFER_TOKEN: usize = 12_050;
pub const BARK_CODEBOOK_SIZE: usize = 1_024;
pub const BARK_N_COARSE_CODEBOOKS: usize = 2;
pub const BARK_N_FINE_CODEBOOKS: usize = 8;
pub const BARK_SEMANTIC_RATE_HZ: f32 = 49.9;
pub const BARK_COARSE_RATE_HZ: f32 = 75.0;
pub const BARK_MAX_TEXT_TOKENS: usize = 256;
pub const BARK_MAX_COARSE_INPUT_LEN: usize = 256;
pub const BARK_MAX_FINE_HISTORY: usize = 512;
/// Bark's natural maximum single-chunk semantic window (~13.5 s at 49.9 Hz within `block_size = 1024`).
pub const BARK_MAX_SINGLE_CHUNK_SECS: f32 = 13.5;
/// Default soft character ceiling per sentence chunk when synthesizing long replies.
pub const BARK_DEFAULT_CHUNK_MAX_CHARS: usize = 200;
/// Default natural breath pause (ms) inserted between consecutive sentence chunks.
pub const BARK_DEFAULT_PAUSE_MS: u32 = 100;

// ---------------------------------------------------------------------------
// Configuration (`config.json`)
// ---------------------------------------------------------------------------

fn default_block_size() -> usize {
    1024
}
fn default_input_vocab_size() -> usize {
    10048
}
fn default_output_vocab_size() -> usize {
    10048
}
fn default_num_layers() -> usize {
    12
}
fn default_num_heads() -> usize {
    12
}
fn default_hidden_size() -> usize {
    768
}
fn default_layer_norm_eps() -> f32 {
    1e-5
}
fn default_n_codes_total() -> usize {
    8
}
fn default_n_codes_given() -> usize {
    1
}

/// Configuration for one Bark transformer sub-model (`semantic`, `coarse_acoustics`, or `fine_acoustics`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarkSubModelConfig {
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_input_vocab_size")]
    pub input_vocab_size: usize,
    #[serde(default = "default_output_vocab_size", alias = "vocab_size")]
    pub output_vocab_size: usize,
    #[serde(default = "default_num_layers", alias = "num_hidden_layers", alias = "n_layer")]
    pub num_layers: usize,
    #[serde(default = "default_num_heads", alias = "num_attention_heads", alias = "n_head")]
    pub num_heads: usize,
    #[serde(default = "default_hidden_size", alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(default)]
    pub bias: bool,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_epsilon: f32,
    #[serde(default = "default_n_codes_total")]
    pub n_codes_total: usize,
    #[serde(default = "default_n_codes_given")]
    pub n_codes_given: usize,
}

impl Default for BarkSubModelConfig {
    fn default() -> Self {
        Self {
            block_size: default_block_size(),
            input_vocab_size: default_input_vocab_size(),
            output_vocab_size: default_output_vocab_size(),
            num_layers: default_num_layers(),
            num_heads: default_num_heads(),
            hidden_size: default_hidden_size(),
            bias: false,
            layer_norm_epsilon: default_layer_norm_eps(),
            n_codes_total: default_n_codes_total(),
            n_codes_given: default_n_codes_given(),
        }
    }
}

/// Top-level Hugging Face `suno/bark-small` / `suno/bark` `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarkConfig {
    pub semantic_config: BarkSubModelConfig,
    pub coarse_acoustics_config: BarkSubModelConfig,
    pub fine_acoustics_config: BarkSubModelConfig,
    #[serde(default)]
    pub codec_config: Option<EncodecConfig>,
}

/// Generation controls for [`BarkModel::generate_audio`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarkGenerateConfig {
    /// Sampling temperature for Stage 1 (semantic tokens). Typical: `0.6–0.8`.
    pub semantic_temp: f32,
    /// Sampling temperature for Stage 2 (coarse EnCodec codebooks 0–1). Typical: `0.6–0.8`.
    pub coarse_temp: f32,
    /// Sampling temperature for Stage 3 (fine EnCodec codebooks 2–7). `<= 0.0` uses argmax.
    pub fine_temp: f32,
    /// Optional top-k filter for semantic & coarse sampling (`0` disables).
    pub top_k: usize,
    /// Optional nucleus (top-p) probability mass for semantic & coarse sampling (`>= 1.0` disables).
    pub top_p: f32,
    /// Early-EOS stopping threshold on `P(semantic_eos)` (Suno default: `0.20`).
    pub min_eos_p: f32,
    /// Maximum audio duration in seconds (caps Stage 1 semantic tokens).
    pub max_duration_secs: f32,
    /// Minimum semantic tokens generated before early-EOS triggers.
    pub min_semantic_tokens: usize,
    /// Sliding coarse history context length (must be even, Bark default `630`).
    pub max_coarse_history: usize,
    /// Coarse tokens generated per sliding window (must be even, Bark default `60`).
    pub sliding_window_len: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for BarkGenerateConfig {
    fn default() -> Self {
        Self {
            semantic_temp: 0.70,
            coarse_temp: 0.70,
            fine_temp: 0.50,
            top_k: 0,
            top_p: 1.0,
            min_eos_p: 0.20,
            max_duration_secs: BARK_MAX_SINGLE_CHUNK_SECS,
            min_semantic_tokens: 16,
            max_coarse_history: 630,
            sliding_window_len: 60,
            seed: 0xBA4C_504E_0001_0007,
        }
    }
}

fn default_one_chunk() -> usize {
    1
}

/// Diagnostics returned alongside synthesized audio from [`BarkModel::generate_audio_with_stats`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarkGenerationOutput {
    pub audio: AudioBuffer,
    pub semantic_tokens: usize,
    pub coarse_frames: usize,
    pub duration_secs: f32,
    pub voice_preset: Option<String>,
    /// Number of sentence chunks synthesized and stitched into `audio`.
    #[serde(default = "default_one_chunk")]
    pub chunks: usize,
}

/// Precomputed Suno Bark speaker voice preset (`semantic_prompt`, `coarse_prompt`, `fine_prompt`),
/// loaded directly from Hugging Face `speaker_embeddings/v2/<name>_{semantic,coarse,fine}_prompt.npy`
/// or an uncompressed `.npz` prompt archive.
#[derive(Debug, Clone)]
pub struct BarkVoicePreset {
    pub name: String,
    /// Semantic history tokens (`[T_sem]`, values in `0..10_000`).
    pub semantic_prompt: Vec<usize>,
    /// Coarse EnCodec history tokens (`[2, coarse_frames]` codebook-major, values in `0..1024`).
    pub coarse_prompt: Vec<u16>,
    pub coarse_frames: usize,
    /// Fine EnCodec history tokens (`[8, fine_frames]` codebook-major, values in `0..1024`).
    pub fine_prompt: Vec<u16>,
    pub fine_frames: usize,
}

impl BarkVoicePreset {
    /// Parse a voice preset from raw `.npy` byte slices for `(semantic, coarse, fine)`.
    pub fn from_npy_bytes(
        name: impl Into<String>,
        semantic_npy: &[u8],
        coarse_npy: &[u8],
        fine_npy: &[u8],
    ) -> Result<Self> {
        let (sem_raw, sem_shape) = parse_npy_i64(semantic_npy)?;
        let (coarse_raw, coarse_shape) = parse_npy_i64(coarse_npy)?;
        let (fine_raw, fine_shape) = parse_npy_i64(fine_npy)?;

        let semantic_prompt: Vec<usize> = sem_raw
            .into_iter()
            .map(|v| v.clamp(0, (BARK_SEMANTIC_VOCAB_SIZE - 1) as i64) as usize)
            .collect();
        if sem_shape.is_empty() || semantic_prompt.is_empty() {
            return Err(AudioError::InvalidConfig(
                "Bark voice preset semantic_prompt is empty".to_string(),
            ));
        }

        let (coarse_prompt, coarse_frames) =
            normalize_codebook_matrix(&coarse_raw, &coarse_shape, BARK_N_COARSE_CODEBOOKS)?;
        let (fine_prompt, fine_frames) =
            normalize_codebook_matrix(&fine_raw, &fine_shape, BARK_N_FINE_CODEBOOKS)?;

        Ok(Self {
            name: name.into(),
            semantic_prompt,
            coarse_prompt,
            coarse_frames,
            fine_prompt,
            fine_frames,
        })
    }

    /// Load a named voice preset (e.g. `"v2/en_speaker_6"` or `"en_speaker_6"`) from a Bark
    /// checkpoint directory (`speaker_embeddings/v2/<stem>_{semantic,coarse,fine}_prompt.npy` or `.npz`).
    pub fn load_from_dir(bark_dir: &Path, preset_name: &str) -> Result<Self> {
        let trimmed = preset_name.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Err(AudioError::InvalidConfig("empty Bark voice preset name".into()));
        }
        let stem = trimmed.strip_prefix("v2/").unwrap_or(trimmed);
        let canonical = if trimmed.contains('/') {
            trimmed.to_string()
        } else {
            format!("v2/{stem}")
        };

        let candidates = [
            bark_dir.join("speaker_embeddings").join(trimmed),
            bark_dir.join("speaker_embeddings").join("v2").join(stem),
            bark_dir.join("assets").join("prompts").join(trimmed),
            bark_dir.join("assets").join("prompts").join("v2").join(stem),
            bark_dir.join(trimmed),
        ];

        for base in &candidates {
            let base_str = base.to_string_lossy();
            let sem_p = PathBuf::from(format!("{base_str}_semantic_prompt.npy"));
            let coarse_p = PathBuf::from(format!("{base_str}_coarse_prompt.npy"));
            let fine_p = PathBuf::from(format!("{base_str}_fine_prompt.npy"));
            if sem_p.is_file() && coarse_p.is_file() && fine_p.is_file() {
                let s = fs::read(&sem_p)?;
                let c = fs::read(&coarse_p)?;
                let f = fs::read(&fine_p)?;
                return Self::from_npy_bytes(canonical, &s, &c, &f);
            }
            let npz_p = PathBuf::from(format!("{base_str}.npz"));
            if npz_p.is_file() {
                let npz_bytes = fs::read(&npz_p)?;
                let zip = ZipStoredArchive::parse(&npz_bytes)?;
                let s = zip.get("semantic_prompt.npy").ok_or_else(|| {
                    AudioError::InvalidConfig(format!("{} missing semantic_prompt.npy", npz_p.display()))
                })?;
                let c = zip.get("coarse_prompt.npy").ok_or_else(|| {
                    AudioError::InvalidConfig(format!("{} missing coarse_prompt.npy", npz_p.display()))
                })?;
                let f = zip.get("fine_prompt.npy").ok_or_else(|| {
                    AudioError::InvalidConfig(format!("{} missing fine_prompt.npy", npz_p.display()))
                })?;
                return Self::from_npy_bytes(canonical, s, c, f);
            }
        }

        Err(AudioError::InvalidConfig(format!(
            "Bark voice preset `{preset_name}` not found under {}",
            bark_dir.display()
        )))
    }

    /// Discover available speaker presets inside `<bark_dir>/speaker_embeddings/v2/`.
    pub fn list_in_dir(bark_dir: &Path) -> Vec<String> {
        let mut names = Vec::new();
        let v2_dir = bark_dir.join("speaker_embeddings").join("v2");
        if let Ok(rd) = fs::read_dir(&v2_dir) {
            for entry in rd.flatten() {
                let fname = entry.file_name().to_string_lossy().into_owned();
                if let Some(stem) = fname.strip_suffix("_semantic_prompt.npy") {
                    let c = v2_dir.join(format!("{stem}_coarse_prompt.npy"));
                    let f = v2_dir.join(format!("{stem}_fine_prompt.npy"));
                    if c.is_file() && f.is_file() {
                        names.push(format!("v2/{stem}"));
                    }
                } else if let Some(stem) = fname.strip_suffix(".npz") {
                    names.push(format!("v2/{stem}"));
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// Load the preferred voice preset if installed, otherwise fall back to curated English presets
    /// (`v2/en_speaker_6`, `v2/en_speaker_9`, `v2/en_speaker_1`, `v2/en_speaker_3`) or the first
    /// preset present in `speaker_embeddings/v2/`.
    pub fn load_default_in_dir(bark_dir: &Path, preferred: Option<&str>) -> Option<Self> {
        if let Some(pref) = preferred.map(str::trim).filter(|s| !s.is_empty()) {
            if pref.eq_ignore_ascii_case("none") || pref.eq_ignore_ascii_case("unconditional") {
                return None;
            }
            if let Ok(p) = Self::load_from_dir(bark_dir, pref) {
                return Some(p);
            }
        }
        for cand in [
            "v2/en_speaker_6",
            "v2/en_speaker_9",
            "v2/en_speaker_1",
            "v2/en_speaker_3",
            "v2/en_speaker_0",
        ] {
            if let Ok(p) = Self::load_from_dir(bark_dir, cand) {
                return Some(p);
            }
        }
        let avail = Self::list_in_dir(bark_dir);
        avail
            .first()
            .and_then(|first| Self::load_from_dir(bark_dir, first).ok())
    }
}

fn normalize_codebook_matrix(
    raw: &[i64],
    shape: &[usize],
    expected_codebooks: usize,
) -> Result<(Vec<u16>, usize)> {
    let max_code = (BARK_CODEBOOK_SIZE - 1) as i64;
    if shape.len() != 2 {
        return Err(AudioError::InvalidConfig(format!(
            "Bark prompt codebook array expected 2D shape, got {:?}",
            shape
        )));
    }
    if shape[0] == expected_codebooks {
        let frames = shape[1];
        let vals = raw
            .iter()
            .map(|&v| v.clamp(0, max_code) as u16)
            .collect();
        Ok((vals, frames))
    } else if shape[1] == expected_codebooks {
        // Transpose [T, C] -> [C, T]
        let frames = shape[0];
        let mut vals = vec![0u16; expected_codebooks * frames];
        for t in 0..frames {
            for c in 0..expected_codebooks {
                vals[c * frames + t] = raw[t * expected_codebooks + c].clamp(0, max_code) as u16;
            }
        }
        Ok((vals, frames))
    } else {
        Err(AudioError::InvalidConfig(format!(
            "Bark prompt codebook array expected one dimension == {expected_codebooks}, got {:?}",
            shape
        )))
    }
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 RNG & Exact Math Primitives
// ---------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// High-accuracy `erf(x)` (Abramowitz & Stegun 7.1.26, max error `< 1.5e-7`) for exact PyTorch GELU.
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f32(x * INV_SQRT2))
}

fn check_abort(abort: Option<&AtomicBool>) -> Result<()> {
    if abort.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Err(AudioError::Cancelled);
    }
    Ok(())
}

/// Softmax + temperature + top-k + top-p categorical sampling over `logits[range_start..range_end]`.
/// Returns an absolute index in `range_start..range_end`.
fn sample_from_logits(
    logits: &[f32],
    range_start: usize,
    range_end: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SplitMix64,
) -> usize {
    let start = range_start.min(logits.len());
    let end = range_end.min(logits.len());
    if start >= end {
        return start;
    }
    let slice = &logits[start..end];

    if temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return start + best_i;
    }

    let inv_temp = 1.0 / temperature;
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return start;
    }

    let mut candidates: Vec<(usize, f32)> = slice
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            if v.is_finite() {
                Some((i, ((v - max_v) * inv_temp).exp()))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() {
        return start;
    }

    // Apply top-k and/or top-p filtering.
    if (top_k > 0 && top_k < candidates.len()) || (top_p > 0.0 && top_p < 1.0) {
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if top_k > 0 && top_k < candidates.len() {
            candidates.truncate(top_k);
        }
        if top_p > 0.0 && top_p < 1.0 {
            let sum: f32 = candidates.iter().map(|(_, p)| *p).sum();
            let cutoff = sum * top_p;
            let mut cum = 0.0f32;
            let mut keep = 1usize;
            for (idx, &(_, p)) in candidates.iter().enumerate() {
                cum += p;
                keep = idx + 1;
                if cum >= cutoff {
                    break;
                }
            }
            candidates.truncate(keep);
        }
    }

    let total: f32 = candidates.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return start + candidates[0].0;
    }
    let mut u = rng.next_f32() * total;
    for &(idx, p) in &candidates {
        if u <= p {
            return start + idx;
        }
        u -= p;
    }
    start + candidates.last().map_or(0, |c| c.0)
}

/// Compute softmax probability of `target_idx` within `logits[0..vocab_limit]` at `temperature`.
fn token_prob_in_slice(
    logits: &[f32],
    vocab_limit: usize,
    target_idx: usize,
    temperature: f32,
) -> f32 {
    let lim = vocab_limit.min(logits.len());
    if target_idx >= lim || lim == 0 {
        return 0.0;
    }
    let inv_t = 1.0 / temperature.max(1e-4);
    let mut max_v = f32::NEG_INFINITY;
    for &v in &logits[..lim] {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut denom = 0.0f64;
    for &v in &logits[..lim] {
        if v.is_finite() {
            denom += (((v - max_v) * inv_t) as f64).exp();
        }
    }
    if denom <= 0.0 {
        return 0.0;
    }
    let num = (((logits[target_idx] - max_v) * inv_t) as f64).exp();
    (num / denom) as f32
}

// ---------------------------------------------------------------------------
// Core Neural Building Blocks
// ---------------------------------------------------------------------------

/// Embedding table supporting lossless FP32 (used for coarse & fine acoustic tables + tied
/// `lm_heads`) and compact BF16 (used for the 129,600-row semantic text table to save ~190 MB RAM).
#[derive(Debug, Clone)]
enum BarkEmbeddingData {
    F32(Vec<f32>),
    Bf16(Vec<bf16>),
}

#[derive(Debug, Clone)]
struct BarkEmbedding {
    vocab_size: usize,
    hidden_size: usize,
    data: BarkEmbeddingData,
}

impl BarkEmbedding {
    fn from_f32(vocab_size: usize, hidden_size: usize, weight: Vec<f32>) -> Result<Self> {
        if weight.len() != vocab_size * hidden_size {
            return Err(AudioError::DimensionMismatch {
                expected: vocab_size * hidden_size,
                actual: weight.len(),
                context: "BarkEmbedding::from_f32".to_string(),
            });
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            data: BarkEmbeddingData::F32(weight),
        })
    }

    fn from_bf16(vocab_size: usize, hidden_size: usize, weight: Vec<bf16>) -> Result<Self> {
        if weight.len() != vocab_size * hidden_size {
            return Err(AudioError::DimensionMismatch {
                expected: vocab_size * hidden_size,
                actual: weight.len(),
                context: "BarkEmbedding::from_bf16".to_string(),
            });
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            data: BarkEmbeddingData::Bf16(weight),
        })
    }

    /// Add row `token_id` into `dst[..hidden_size]`.
    #[inline]
    fn add_row(&self, token_id: usize, dst: &mut [f32]) {
        let id = token_id.min(self.vocab_size.saturating_sub(1));
        let start = id * self.hidden_size;
        let end = start + self.hidden_size;
        match &self.data {
            BarkEmbeddingData::F32(weight) => {
                for (d, &w) in dst.iter_mut().zip(weight[start..end].iter()) {
                    *d += w;
                }
            }
            BarkEmbeddingData::Bf16(weight) => {
                for (d, &w) in dst.iter_mut().zip(weight[start..end].iter()) {
                    *d += w.to_f32();
                }
            }
        }
    }

    /// Extract first `rows` rows in FP32 (used for weight-tied `lm_head`).
    fn to_f32_rows(&self, rows: usize) -> Vec<f32> {
        let n = rows.min(self.vocab_size) * self.hidden_size;
        match &self.data {
            BarkEmbeddingData::F32(weight) => weight[..n].to_vec(),
            BarkEmbeddingData::Bf16(weight) => weight[..n].iter().map(|w| w.to_f32()).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BarkLayerNorm {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
    pub(crate) eps: f32,
}

impl BarkLayerNorm {
    #[inline]
    fn forward_token(&self, x: &[f32], out: &mut [f32]) {
        let h = self.weight.len();
        let inv_h = 1.0 / (h as f32);
        let mut sum = 0.0f32;
        for &v in x {
            sum += v;
        }
        let mean = sum * inv_h;
        let mut var = 0.0f32;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_h + self.eps).sqrt();
        if let Some(ref b) = self.bias {
            for i in 0..h {
                out[i] = (x[i] - mean) * inv_std * self.weight[i] + b[i];
            }
        } else {
            for i in 0..h {
                out[i] = (x[i] - mean) * inv_std * self.weight[i];
            }
        }
    }

    fn forward_batch(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let h = self.weight.len();
        for t in 0..seq_len {
            self.forward_token(&x[t * h..(t + 1) * h], &mut out[t * h..(t + 1) * h]);
        }
    }
}

/// Row-major FP32 linear layer (`[out_features, in_features]`) accelerated via AMX/BLAS-3
/// (`sgemm_nt`) for batched prefill/fine passes and 4-row SIMD GEMV + Rayon for decode.
#[derive(Debug, Clone)]
pub(crate) struct BarkLinear {
    pub(crate) in_features: usize,
    pub(crate) out_features: usize,
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
}

impl BarkLinear {
    fn new(
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        if weight.len() != out_features * in_features {
            return Err(AudioError::DimensionMismatch {
                expected: out_features * in_features,
                actual: weight.len(),
                context: "BarkLinear weight".to_string(),
            });
        }
        if let Some(ref b) = bias {
            if b.len() != out_features {
                return Err(AudioError::DimensionMismatch {
                    expected: out_features,
                    actual: b.len(),
                    context: "BarkLinear bias".to_string(),
                });
            }
        }
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    /// Forward `y[seq_len, out_features] = x[seq_len, in_features] @ W^T + b`.
    fn forward_batch(&self, x: &[f32], seq_len: usize, y: &mut [f32]) {
        if seq_len == 0 {
            return;
        }
        if seq_len == 1 {
            self.forward_vec(&x[..self.in_features], &mut y[..self.out_features]);
            return;
        }
        sgemm_nt(
            seq_len,
            self.out_features,
            self.in_features,
            1.0,
            x,
            self.in_features,
            &self.weight,
            self.in_features,
            0.0,
            y,
            self.out_features,
        );
        if let Some(ref b) = self.bias {
            for t in 0..seq_len {
                let row = &mut y[t * self.out_features..(t + 1) * self.out_features];
                for (o, &bv) in row.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
        }
    }

    /// Single-token matvec `y[out_features] = W @ x + b` with 4-row SIMD tiling.
    fn forward_vec(&self, x: &[f32], y: &mut [f32]) {
        let k = self.in_features;
        let out_n = self.out_features;
        let w = &self.weight;
        let bias = self.bias.as_deref();

        // Parallelize across row blocks when the matrix is large enough to amortize rayon.
        const PAR_THRESHOLD: usize = 1024;
        if out_n >= PAR_THRESHOLD {
            const CHUNK: usize = 256;
            y.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, y_chunk)| {
                let r_base = ci * CHUNK;
                let len = y_chunk.len();
                let mut r = 0usize;
                while r + 4 <= len {
                    let g0 = r_base + r;
                    let dots = gemv_4rows_simd(
                        &w[g0 * k..(g0 + 1) * k],
                        &w[(g0 + 1) * k..(g0 + 2) * k],
                        &w[(g0 + 2) * k..(g0 + 3) * k],
                        &w[(g0 + 3) * k..(g0 + 4) * k],
                        x,
                    );
                    y_chunk[r] = dots[0];
                    y_chunk[r + 1] = dots[1];
                    y_chunk[r + 2] = dots[2];
                    y_chunk[r + 3] = dots[3];
                    r += 4;
                }
                while r < len {
                    let g = r_base + r;
                    y_chunk[r] = dense_dot_dense_simd(&w[g * k..(g + 1) * k], x);
                    r += 1;
                }
                if let Some(b) = bias {
                    for (j, o) in y_chunk.iter_mut().enumerate() {
                        *o += b[r_base + j];
                    }
                }
            });
        } else {
            let mut r = 0usize;
            while r + 4 <= out_n {
                let dots = gemv_4rows_simd(
                    &w[r * k..(r + 1) * k],
                    &w[(r + 1) * k..(r + 2) * k],
                    &w[(r + 2) * k..(r + 3) * k],
                    &w[(r + 3) * k..(r + 4) * k],
                    x,
                );
                y[r] = dots[0];
                y[r + 1] = dots[1];
                y[r + 2] = dots[2];
                y[r + 3] = dots[3];
                r += 4;
            }
            while r < out_n {
                y[r] = dense_dot_dense_simd(&w[r * k..(r + 1) * k], x);
                r += 1;
            }
            if let Some(b) = bias {
                for (o, &bv) in y.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
        }
    }
}

/// Per-layer head-major KV-cache (`[num_heads][max_len * head_dim]`) for fast causal decode.
struct LayerKvCache {
    num_heads: usize,
    head_dim: usize,
    max_len: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl LayerKvCache {
    fn new(num_heads: usize, head_dim: usize, max_len: usize) -> Self {
        Self {
            num_heads,
            head_dim,
            max_len,
            len: 0,
            k: vec![vec![0.0f32; max_len * head_dim]; num_heads],
            v: vec![vec![0.0f32; max_len * head_dim]; num_heads],
        }
    }

    #[inline]
    fn append_token(&mut self, k_tok: &[f32], v_tok: &[f32]) {
        let pos = self.len;
        debug_assert!(pos < self.max_len);
        let hd = self.head_dim;
        for h in 0..self.num_heads {
            self.k[h][pos * hd..(pos + 1) * hd].copy_from_slice(&k_tok[h * hd..(h + 1) * hd]);
            self.v[h][pos * hd..(pos + 1) * hd].copy_from_slice(&v_tok[h * hd..(h + 1) * hd]);
        }
        self.len += 1;
    }
}

enum BarkKvCache {
    Cpu(Vec<LayerKvCache>),
    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    Gpu(crate::bark_gpu::GpuBarkKvCache),
}

impl BarkKvCache {
    fn new_cpu(num_layers: usize, num_heads: usize, head_dim: usize, max_len: usize) -> Self {
        Self::Cpu(
            (0..num_layers)
                .map(|_| LayerKvCache::new(num_heads, head_dim, max_len))
                .collect(),
        )
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Cpu(layers) => layers.first().map_or(0, |l| l.len),
            #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
            Self::Gpu(g) => g.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BarkBlock {
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) hidden_size: usize,
    pub(crate) ln_1: BarkLayerNorm,
    pub(crate) att_proj: BarkLinear,
    pub(crate) out_proj: BarkLinear,
    pub(crate) ln_2: BarkLayerNorm,
    pub(crate) mlp_in: BarkLinear,
    pub(crate) mlp_out: BarkLinear,
}

impl BarkBlock {
    /// Causal prefill over `seq_len` tokens starting at `cache.len == 0`, populating `cache`.
    fn forward_causal_prefill(
        &self,
        x: &mut [f32],
        seq_len: usize,
        cache: &mut LayerKvCache,
        norm_buf: &mut [f32],
        qkv_buf: &mut [f32],
        attn_out_buf: &mut [f32],
        proj_buf: &mut [f32],
        mlp_buf: &mut [f32],
    ) {
        let h = self.hidden_size;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Pre-LN + fused QKV projection
        self.ln_1.forward_batch(x, seq_len, norm_buf);
        self.att_proj.forward_batch(norm_buf, seq_len, qkv_buf);

        // 2. Write K, V into head-major KV cache and pack Q per head
        for t in 0..seq_len {
            let row = &qkv_buf[t * 3 * h..(t + 1) * 3 * h];
            cache.append_token(&row[h..2 * h], &row[2 * h..3 * h]);
        }

        // 3. Causal multi-head attention (parallel across heads, BLAS-3 Q@K^T & P@V)
        let head_outputs: Vec<Vec<f32>> = (0..self.num_heads)
            .into_par_iter()
            .map(|head| {
                let mut q_h = vec![0.0f32; seq_len * hd];
                for t in 0..seq_len {
                    let src = &qkv_buf[t * 3 * h + head * hd..t * 3 * h + (head + 1) * hd];
                    q_h[t * hd..(t + 1) * hd].copy_from_slice(src);
                }
                let k_h = &cache.k[head][..seq_len * hd];
                let v_h = &cache.v[head][..seq_len * hd];

                let mut scores = vec![0.0f32; seq_len * seq_len];
                sgemm_nt(seq_len, seq_len, hd, scale, &q_h, hd, k_h, hd, 0.0, &mut scores, seq_len);

                // Causal mask + row-wise softmax
                for i in 0..seq_len {
                    let row = &mut scores[i * seq_len..(i + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for &s in &row[..=i] {
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut row[..=i] {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_e += e;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for s in &mut row[..=i] {
                        *s *= inv;
                    }
                    for s in &mut row[i + 1..] {
                        *s = 0.0;
                    }
                }

                let mut ctx_h = vec![0.0f32; seq_len * hd];
                sgemm_nn(seq_len, hd, seq_len, 1.0, &scores, seq_len, v_h, hd, 0.0, &mut ctx_h, hd);
                ctx_h
            })
            .collect();

        for t in 0..seq_len {
            let dst = &mut attn_out_buf[t * h..(t + 1) * h];
            for (head, ctx_h) in head_outputs.iter().enumerate() {
                dst[head * hd..(head + 1) * hd].copy_from_slice(&ctx_h[t * hd..(t + 1) * hd]);
            }
        }

        // 4. Output projection + residual
        self.out_proj.forward_batch(attn_out_buf, seq_len, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }

        // 5. Pre-LN + MLP (4H exact GELU) + residual
        self.ln_2.forward_batch(x, seq_len, norm_buf);
        self.mlp_in.forward_batch(norm_buf, seq_len, mlp_buf);
        for v in mlp_buf.iter_mut() {
            *v = gelu_exact(*v);
        }
        self.mlp_out.forward_batch(mlp_buf, seq_len, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }
    }

    /// Single-token causal decode step using KV-cache.
    fn forward_causal_step(
        &self,
        x: &mut [f32],
        cache: &mut LayerKvCache,
        norm_buf: &mut [f32],
        qkv_buf: &mut [f32],
        attn_out_buf: &mut [f32],
        proj_buf: &mut [f32],
        mlp_buf: &mut [f32],
    ) {
        let h = self.hidden_size;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        self.ln_1.forward_token(x, norm_buf);
        self.att_proj.forward_vec(norm_buf, qkv_buf);
        let q = &qkv_buf[..h];
        cache.append_token(&qkv_buf[h..2 * h], &qkv_buf[2 * h..3 * h]);
        let seq_len = cache.len;

        attn_out_buf.fill(0.0);
        attn_out_buf
            .par_chunks_mut(hd)
            .enumerate()
            .for_each(|(head, out_h)| {
                let q_h = &q[head * hd..(head + 1) * hd];
                let k_h = &cache.k[head];
                let v_h = &cache.v[head];

                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let s = dense_dot_dense_simd(q_h, &k_h[t * hd..(t + 1) * hd]) * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum_e += e;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for (t, &p) in scores.iter().enumerate() {
                    let w = p * inv;
                    let v_t = &v_h[t * hd..(t + 1) * hd];
                    for (o, &vv) in out_h.iter_mut().zip(v_t.iter()) {
                        *o += w * vv;
                    }
                }
            });

        self.out_proj.forward_vec(attn_out_buf, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }

        self.ln_2.forward_token(x, norm_buf);
        self.mlp_in.forward_vec(norm_buf, mlp_buf);
        for v in mlp_buf.iter_mut() {
            *v = gelu_exact(*v);
        }
        self.mlp_out.forward_vec(mlp_buf, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }
    }

    /// Non-causal full bidirectional forward pass (used by [`BarkFineModel`]).
    fn forward_bidirectional(
        &self,
        x: &mut [f32],
        seq_len: usize,
        norm_buf: &mut [f32],
        qkv_buf: &mut [f32],
        attn_out_buf: &mut [f32],
        proj_buf: &mut [f32],
        mlp_buf: &mut [f32],
    ) {
        let h = self.hidden_size;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        self.ln_1.forward_batch(x, seq_len, norm_buf);
        self.att_proj.forward_batch(norm_buf, seq_len, qkv_buf);

        let head_outputs: Vec<Vec<f32>> = (0..self.num_heads)
            .into_par_iter()
            .map(|head| {
                let mut q_h = vec![0.0f32; seq_len * hd];
                let mut k_h = vec![0.0f32; seq_len * hd];
                let mut v_h = vec![0.0f32; seq_len * hd];
                for t in 0..seq_len {
                    let row = &qkv_buf[t * 3 * h..(t + 1) * 3 * h];
                    q_h[t * hd..(t + 1) * hd].copy_from_slice(&row[head * hd..(head + 1) * hd]);
                    k_h[t * hd..(t + 1) * hd]
                        .copy_from_slice(&row[h + head * hd..h + (head + 1) * hd]);
                    v_h[t * hd..(t + 1) * hd]
                        .copy_from_slice(&row[2 * h + head * hd..2 * h + (head + 1) * hd]);
                }

                let mut scores = vec![0.0f32; seq_len * seq_len];
                sgemm_nt(
                    seq_len,
                    seq_len,
                    hd,
                    scale,
                    &q_h,
                    hd,
                    &k_h,
                    hd,
                    0.0,
                    &mut scores,
                    seq_len,
                );

                for i in 0..seq_len {
                    let row = &mut scores[i * seq_len..(i + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for &s in row.iter() {
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in row.iter_mut() {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_e += e;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for s in row.iter_mut() {
                        *s *= inv;
                    }
                }

                let mut ctx_h = vec![0.0f32; seq_len * hd];
                sgemm_nn(seq_len, hd, seq_len, 1.0, &scores, seq_len, &v_h, hd, 0.0, &mut ctx_h, hd);
                ctx_h
            })
            .collect();

        for t in 0..seq_len {
            let dst = &mut attn_out_buf[t * h..(t + 1) * h];
            for (head, ctx_h) in head_outputs.iter().enumerate() {
                dst[head * hd..(head + 1) * hd].copy_from_slice(&ctx_h[t * hd..(t + 1) * hd]);
            }
        }

        self.out_proj.forward_batch(attn_out_buf, seq_len, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }

        self.ln_2.forward_batch(x, seq_len, norm_buf);
        self.mlp_in.forward_batch(norm_buf, seq_len, mlp_buf);
        for v in mlp_buf.iter_mut() {
            *v = gelu_exact(*v);
        }
        self.mlp_out.forward_batch(mlp_buf, seq_len, proj_buf);
        for (xi, &pi) in x.iter_mut().zip(proj_buf.iter()) {
            *xi += pi;
        }
    }
}

// ---------------------------------------------------------------------------
// Bark Sub-Models: Causal (Semantic / Coarse) & Non-Causal (Fine)
// ---------------------------------------------------------------------------

/// Autoregressive GPT transformer used for Stage 1 (`semantic`) and Stage 2 (`coarse_acoustics`).
#[derive(Debug, Clone)]
pub struct BarkCausalModel {
    pub config: BarkSubModelConfig,
    input_embeds: BarkEmbedding,
    position_embeds: Vec<f32>, // [block_size, hidden_size]
    pub(crate) layers: Vec<BarkBlock>,
    pub(crate) ln_final: BarkLayerNorm,
    pub(crate) lm_head: BarkLinear,
    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    gpu: Arc<OnceLock<Option<crate::bark_gpu::GpuBarkCausal>>>,
}

impl BarkCausalModel {
    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    fn gpu_backend(&self) -> Option<&crate::bark_gpu::GpuBarkCausal> {
        self.gpu
            .get_or_init(|| crate::bark_gpu::GpuBarkCausal::from_cpu(self))
            .as_ref()
    }

    /// Run a causal prefill on precomputed input embeddings `[seq_len, hidden_size]` (position
    /// embeddings are added automatically for positions `0..seq_len`) and return the final-token
    /// logits `[output_vocab_size]` along with a populated [`BarkKvCache`].
    fn prefill_embeds(
        &self,
        embeds: &[f32],
        seq_len: usize,
        max_cache_len: usize,
    ) -> Result<(Vec<f32>, BarkKvCache)> {
        let h = self.config.hidden_size;
        if seq_len == 0 || seq_len > self.config.block_size {
            return Err(AudioError::InvalidConfig(format!(
                "BarkCausalModel prefill seq_len={seq_len} out of range 1..={}",
                self.config.block_size
            )));
        }
        let max_len = max_cache_len.max(seq_len).min(self.config.block_size);

        let mut x = embeds[..seq_len * h].to_vec();
        for t in 0..seq_len {
            let pos = &self.position_embeds[t * h..(t + 1) * h];
            let dst = &mut x[t * h..(t + 1) * h];
            for (d, &p) in dst.iter_mut().zip(pos.iter()) {
                *d += p;
            }
        }

        #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
        if let Some(gpu) = self.gpu_backend() {
            match gpu.prefill_embeds(&x, seq_len, max_len) {
                Ok((logits, gpu_cache)) if logits.iter().all(|v| v.is_finite()) => {
                    return Ok((logits, BarkKvCache::Gpu(gpu_cache)));
                }
                Ok(_) => {
                    tracing::warn!(
                        "Bark GPU prefill produced non-finite logits; falling back to CPU FP32"
                    );
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Bark GPU prefill failed; falling back to CPU");
                }
            }
        }

        self.prefill_embeds_cpu_with_pos(x, seq_len, max_len)
    }

    fn prefill_embeds_cpu_with_pos(
        &self,
        mut x: Vec<f32>,
        seq_len: usize,
        max_len: usize,
    ) -> Result<(Vec<f32>, BarkKvCache)> {
        let h = self.config.hidden_size;
        let head_dim = h / self.config.num_heads;
        let mut cache = BarkKvCache::new_cpu(self.layers.len(), self.config.num_heads, head_dim, max_len);

        let mut norm_buf = vec![0.0f32; seq_len * h];
        let mut qkv_buf = vec![0.0f32; seq_len * 3 * h];
        let mut attn_out_buf = vec![0.0f32; seq_len * h];
        let mut proj_buf = vec![0.0f32; seq_len * h];
        let mut mlp_buf = vec![0.0f32; seq_len * 4 * h];

        #[allow(irrefutable_let_patterns)]
        if let BarkKvCache::Cpu(ref mut layer_caches) = cache {
            for (layer, l_cache) in self.layers.iter().zip(layer_caches.iter_mut()) {
                layer.forward_causal_prefill(
                    &mut x,
                    seq_len,
                    l_cache,
                    &mut norm_buf,
                    &mut qkv_buf,
                    &mut attn_out_buf,
                    &mut proj_buf,
                    &mut mlp_buf,
                );
            }
        }

        // Only project the final position's hidden state to logits!
        let mut last_norm = vec![0.0f32; h];
        self.ln_final
            .forward_token(&x[(seq_len - 1) * h..seq_len * h], &mut last_norm);
        let mut logits = vec![0.0f32; self.lm_head.out_features];
        self.lm_head.forward_vec(&last_norm, &mut logits);
        Ok((logits, cache))
    }

    /// Run a causal prefill directly on token IDs `[seq_len]`.
    fn prefill_tokens(
        &self,
        tokens: &[usize],
        max_cache_len: usize,
    ) -> Result<(Vec<f32>, BarkKvCache)> {
        let h = self.config.hidden_size;
        let mut embeds = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            self.input_embeds.add_row(tok, &mut embeds[t * h..(t + 1) * h]);
        }
        self.prefill_embeds(&embeds, tokens.len(), max_cache_len)
    }

    /// Single-token cached causal decode step.
    fn decode_step(&self, token_id: usize, cache: &mut BarkKvCache) -> Result<Vec<f32>> {
        let pos = cache.len();
        if pos >= self.config.block_size {
            return Err(AudioError::InvalidConfig(format!(
                "BarkCausalModel KV-cache overflow at pos={pos} (block_size={})",
                self.config.block_size
            )));
        }
        let h = self.config.hidden_size;
        let mut x = vec![0.0f32; h];
        self.input_embeds.add_row(token_id, &mut x);
        let pos_emb = &self.position_embeds[pos * h..(pos + 1) * h];
        for (xi, &p) in x.iter_mut().zip(pos_emb.iter()) {
            *xi += p;
        }

        match cache {
            #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
            BarkKvCache::Gpu(gpu_cache) => {
                let gpu = self.gpu_backend().ok_or_else(|| {
                    AudioError::InvalidConfig("Bark GPU cache active without GPU model".to_string())
                })?;
                gpu.decode_step(&x, gpu_cache)
            }
            BarkKvCache::Cpu(layer_caches) => {
                let mut norm_buf = vec![0.0f32; h];
                let mut qkv_buf = vec![0.0f32; 3 * h];
                let mut attn_out_buf = vec![0.0f32; h];
                let mut proj_buf = vec![0.0f32; h];
                let mut mlp_buf = vec![0.0f32; 4 * h];

                for (layer, l_cache) in self.layers.iter().zip(layer_caches.iter_mut()) {
                    layer.forward_causal_step(
                        &mut x,
                        l_cache,
                        &mut norm_buf,
                        &mut qkv_buf,
                        &mut attn_out_buf,
                        &mut proj_buf,
                        &mut mlp_buf,
                    );
                }

                self.ln_final.forward_token(&x, &mut norm_buf);
                let mut logits = vec![0.0f32; self.lm_head.out_features];
                self.lm_head.forward_vec(&norm_buf, &mut logits);
                Ok(logits)
            }
        }
    }

    /// Build Bark's exact 257-position `merge_context` semantic prompt embeddings:
    /// - Positions `0..256`: `emb(text_256[i]) + emb(sem_hist_256[i])`
    /// - Position `256`: `emb(SEMANTIC_INFER_TOKEN)`
    fn build_semantic_merged_embeds(
        &self,
        text_tokens: &[usize],
        semantic_history: Option<&[usize]>,
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let prompt_slots = BARK_MAX_TEXT_TOKENS.min(self.config.block_size.saturating_sub(2));
        let prefix_len = prompt_slots + 1;
        let mut embeds = vec![0.0f32; prefix_len * h];

        for i in 0..prompt_slots {
            let text_tok = if i < text_tokens.len() {
                text_tokens[i]
            } else {
                BARK_TEXT_PAD_TOKEN
            };
            let hist_tok = match semantic_history {
                Some(hist) if i < hist.len() => hist[i],
                _ => BARK_SEMANTIC_PAD_TOKEN,
            };
            let dst = &mut embeds[i * h..(i + 1) * h];
            self.input_embeds.add_row(text_tok, dst);
            self.input_embeds.add_row(hist_tok, dst);
        }

        self.input_embeds.add_row(
            BARK_SEMANTIC_INFER_TOKEN,
            &mut embeds[prompt_slots * h..(prompt_slots + 1) * h],
        );
        embeds
    }
}

/// Non-causal bidirectional transformer predicting EnCodec codebooks `2..8` (Stage 3).
#[derive(Debug, Clone)]
pub struct BarkFineModel {
    pub config: BarkSubModelConfig,
    input_embeds_layers: Vec<BarkEmbedding>, // len = n_codes_total (8)
    position_embeds: Vec<f32>,               // [block_size, hidden_size]
    pub(crate) layers: Vec<BarkBlock>,
    pub(crate) ln_final: BarkLayerNorm,
    pub(crate) lm_heads: Vec<BarkLinear>, // len = n_codes_total - n_codes_given (7)
    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    gpu: Arc<OnceLock<Option<crate::bark_gpu::GpuBarkFine>>>,
}

impl BarkFineModel {
    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    fn gpu_backend(&self) -> Option<&crate::bark_gpu::GpuBarkFine> {
        self.gpu
            .get_or_init(|| crate::bark_gpu::GpuBarkFine::from_cpu(self))
            .as_ref()
    }

    /// Forward pass predicting codebook `codebook_idx` (`2..n_codes_total`) over a window
    /// `codes_buf` of layout `[seq_len, n_codes_total]`, returning logits `[seq_len, output_vocab_size]`.
    ///
    /// Matches Hugging Face `BarkFineModel.forward`:
    /// - Sums `input_embeds_layers[k](codes_buf[t, k])` for `k = 0..=codebook_idx` (where
    ///   `codes_buf[t, codebook_idx]` holds the pad/query token `1024`),
    /// - Adds `position_embeds[t]`,
    /// - Runs full bidirectional transformer blocks + `ln_final`,
    /// - Projects through `lm_heads[codebook_idx - config.n_codes_given]`.
    fn forward_codebook(
        &self,
        codebook_idx: usize,
        codes_buf: &[u16],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let n_codes = self.input_embeds_layers.len();
        if codebook_idx < self.config.n_codes_given || codebook_idx >= n_codes {
            return Err(AudioError::InvalidConfig(format!(
                "BarkFineModel codebook_idx={codebook_idx} out of range {}..{n_codes}",
                self.config.n_codes_given
            )));
        }
        let head_idx = codebook_idx - self.config.n_codes_given;
        if head_idx >= self.lm_heads.len() {
            return Err(AudioError::InvalidConfig(format!(
                "BarkFineModel lm_head index {head_idx} out of bounds (len={})",
                self.lm_heads.len()
            )));
        }

        let h = self.config.hidden_size;
        let mut x = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let dst = &mut x[t * h..(t + 1) * h];
            for k in 0..=codebook_idx {
                let tok = codes_buf[t * n_codes + k] as usize;
                self.input_embeds_layers[k].add_row(tok, dst);
            }
            let pos = &self.position_embeds[t * h..(t + 1) * h];
            for (d, &p) in dst.iter_mut().zip(pos.iter()) {
                *d += p;
            }
        }

        #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
        if let Some(gpu) = self.gpu_backend() {
            match gpu.forward_embeds(&x, seq_len, head_idx) {
                Ok(logits) if logits.iter().all(|v| v.is_finite()) => return Ok(logits),
                Ok(_) => {
                    tracing::warn!(
                        "Bark GPU fine forward produced non-finite logits; falling back to CPU FP32"
                    );
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Bark GPU fine forward failed; falling back to CPU");
                }
            }
        }

        self.forward_embeds_cpu(x, seq_len, head_idx)
    }

    fn forward_embeds_cpu(
        &self,
        mut x: Vec<f32>,
        seq_len: usize,
        head_idx: usize,
    ) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let mut norm_buf = vec![0.0f32; seq_len * h];
        let mut qkv_buf = vec![0.0f32; seq_len * 3 * h];
        let mut attn_out_buf = vec![0.0f32; seq_len * h];
        let mut proj_buf = vec![0.0f32; seq_len * h];
        let mut mlp_buf = vec![0.0f32; seq_len * 4 * h];

        for layer in &self.layers {
            layer.forward_bidirectional(
                &mut x,
                seq_len,
                &mut norm_buf,
                &mut qkv_buf,
                &mut attn_out_buf,
                &mut proj_buf,
                &mut mlp_buf,
            );
        }

        self.ln_final.forward_batch(&x, seq_len, &mut norm_buf);
        let lm_head = &self.lm_heads[head_idx];
        let mut logits = vec![0.0f32; seq_len * lm_head.out_features];
        lm_head.forward_batch(&norm_buf, seq_len, &mut logits);
        Ok(logits)
    }
}

// ---------------------------------------------------------------------------
// Unified Weight Loader (`model.safetensors` & `pytorch_model.bin`)
// ---------------------------------------------------------------------------

struct BarkTensorLoader<'a> {
    archive: &'a TensorArchive<'a>,
}

impl<'a> BarkTensorLoader<'a> {
    fn has(&self, name: &str) -> bool {
        self.archive.has(name)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.archive.shape(name)
    }

    fn load_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.archive.load_f32(name)
    }

    fn load_bf16(&self, name: &str) -> Result<(Vec<bf16>, Vec<usize>)> {
        self.archive.load_bf16(name)
    }

    fn load_first_f32(&self, candidates: &[String]) -> Result<(Vec<f32>, Vec<usize>)> {
        for c in candidates {
            if self.has(c) {
                return self.load_f32(c);
            }
        }
        Err(AudioError::Safetensors(format!(
            "none of expected tensors found: {:?}",
            candidates
        )))
    }

    fn load_opt_f32(&self, candidates: &[String]) -> Result<Option<Vec<f32>>> {
        for c in candidates {
            if self.has(c) {
                let (v, _) = self.load_f32(c)?;
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    fn load_layernorm(&self, base_candidates: &[String], eps: f32) -> Result<BarkLayerNorm> {
        let w_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.weight"))
            .collect();
        let b_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.bias"))
            .collect();
        let (weight, _) = self.load_first_f32(&w_cands)?;
        let bias = self.load_opt_f32(&b_cands)?;
        Ok(BarkLayerNorm { weight, bias, eps })
    }

    fn load_linear(&self, base_candidates: &[String]) -> Result<BarkLinear> {
        let w_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.weight"))
            .collect();
        let b_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.bias"))
            .collect();
        let (weight, shape) = self.load_first_f32(&w_cands)?;
        if shape.len() != 2 {
            return Err(AudioError::Safetensors(format!(
                "linear weight {:?} must be 2D, got {:?}",
                w_cands, shape
            )));
        }
        let bias = self.load_opt_f32(&b_cands)?;
        BarkLinear::new(shape[0], shape[1], weight, bias)
    }

    fn load_block(
        &self,
        prefix: &str,
        layer_idx: usize,
        cfg: &BarkSubModelConfig,
    ) -> Result<BarkBlock> {
        let p = format!("{prefix}.layers.{layer_idx}");
        let ln_1 = self.load_layernorm(
            &[format!("{p}.layernorm_1"), format!("{p}.ln_1")],
            cfg.layer_norm_epsilon,
        )?;
        let att_proj = self.load_linear(&[
            format!("{p}.attn.att_proj"),
            format!("{p}.self_attn.att_proj"),
            format!("{p}.attn.c_attn"),
        ])?;
        let out_proj = self.load_linear(&[
            format!("{p}.attn.out_proj"),
            format!("{p}.self_attn.out_proj"),
            format!("{p}.attn.c_proj"),
        ])?;
        let ln_2 = self.load_layernorm(
            &[format!("{p}.layernorm_2"), format!("{p}.ln_2")],
            cfg.layer_norm_epsilon,
        )?;
        let mlp_in = self.load_linear(&[
            format!("{p}.mlp.in_proj"),
            format!("{p}.mlp.c_fc"),
            format!("{p}.mlp.dense_h_to_4h"),
        ])?;
        let mlp_out = self.load_linear(&[
            format!("{p}.mlp.out_proj"),
            format!("{p}.mlp.c_proj"),
            format!("{p}.mlp.dense_4h_to_h"),
        ])?;

        let hidden_size = ln_1.weight.len();
        if cfg.num_heads == 0 || hidden_size % cfg.num_heads != 0 {
            return Err(AudioError::InvalidConfig(format!(
                "{p}: hidden_size={hidden_size} not divisible by num_heads={}",
                cfg.num_heads
            )));
        }
        let head_dim = hidden_size / cfg.num_heads;
        Ok(BarkBlock {
            num_heads: cfg.num_heads,
            head_dim,
            hidden_size,
            ln_1,
            att_proj,
            out_proj,
            ln_2,
            mlp_in,
            mlp_out,
        })
    }

    fn load_causal_model(
        &self,
        prefix: &str,
        cfg_in: &BarkSubModelConfig,
        keep_embeds_f32: bool,
    ) -> Result<BarkCausalModel> {
        let emb_name = format!("{prefix}.input_embeds_layer.weight");
        let (input_embeds, input_vocab_size, hidden_size) = if keep_embeds_f32 {
            let (emb_data, emb_shape) = self.load_f32(&emb_name)?;
            if emb_shape.len() != 2 {
                return Err(AudioError::Safetensors(format!(
                    "`{emb_name}` expected 2D, got {:?}",
                    emb_shape
                )));
            }
            (
                BarkEmbedding::from_f32(emb_shape[0], emb_shape[1], emb_data)?,
                emb_shape[0],
                emb_shape[1],
            )
        } else {
            let (emb_data, emb_shape) = self.load_bf16(&emb_name)?;
            if emb_shape.len() != 2 {
                return Err(AudioError::Safetensors(format!(
                    "`{emb_name}` expected 2D, got {:?}",
                    emb_shape
                )));
            }
            (
                BarkEmbedding::from_bf16(emb_shape[0], emb_shape[1], emb_data)?,
                emb_shape[0],
                emb_shape[1],
            )
        };

        let pos_name = format!("{prefix}.position_embeds_layer.weight");
        let (position_embeds, pos_shape) = self.load_f32(&pos_name)?;
        if pos_shape.len() != 2 || pos_shape[1] != hidden_size {
            return Err(AudioError::Safetensors(format!(
                "`{pos_name}` expected [block_size, {hidden_size}], got {:?}",
                pos_shape
            )));
        }
        let block_size = pos_shape[0];

        let mut cfg = cfg_in.clone();
        cfg.input_vocab_size = input_vocab_size;
        cfg.hidden_size = hidden_size;
        cfg.block_size = block_size;

        // Auto-verify num_layers from checkpoint if config differs.
        let mut actual_layers = 0usize;
        while self.has(&format!("{prefix}.layers.{actual_layers}.layernorm_1.weight"))
            || self.has(&format!("{prefix}.layers.{actual_layers}.ln_1.weight"))
        {
            actual_layers += 1;
        }
        if actual_layers > 0 {
            cfg.num_layers = actual_layers;
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            layers.push(self.load_block(prefix, l, &cfg)?);
        }

        let ln_final = self.load_layernorm(
            &[
                format!("{prefix}.layernorm_final"),
                format!("{prefix}.ln_f"),
            ],
            cfg.layer_norm_epsilon,
        )?;

        // Load lm_head, or reconstruct from weight-tied input_embeds if omitted by safetensors.
        let lm_head_w = format!("{prefix}.lm_head.weight");
        let lm_head = if self.has(&lm_head_w) {
            self.load_linear(&[format!("{prefix}.lm_head")])?
        } else {
            let out_v = cfg.output_vocab_size.min(input_vocab_size);
            let w = input_embeds.to_f32_rows(out_v);
            let b = self.load_opt_f32(&[format!("{prefix}.lm_head.bias")])?;
            BarkLinear::new(out_v, hidden_size, w, b)?
        };
        cfg.output_vocab_size = lm_head.out_features;

        Ok(BarkCausalModel {
            config: cfg,
            input_embeds,
            position_embeds,
            layers,
            ln_final,
            lm_head,
            #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
            gpu: Arc::new(OnceLock::new()),
        })
    }

    fn load_fine_model(&self, prefix: &str, cfg_in: &BarkSubModelConfig) -> Result<BarkFineModel> {
        let mut cfg = cfg_in.clone();
        let mut n_codes_total = 0usize;
        while self.has(&format!(
            "{prefix}.input_embeds_layers.{n_codes_total}.weight"
        )) {
            n_codes_total += 1;
        }
        if n_codes_total == 0 {
            return Err(AudioError::Safetensors(format!(
                "missing `{prefix}.input_embeds_layers.0.weight`"
            )));
        }
        cfg.n_codes_total = n_codes_total;

        let mut input_embeds_layers = Vec::with_capacity(n_codes_total);
        let mut hidden_size = cfg.hidden_size;
        let mut input_vocab_size = cfg.input_vocab_size;
        for k in 0..n_codes_total {
            let name = format!("{prefix}.input_embeds_layers.{k}.weight");
            // Keep fine acoustic embeddings (and weight-tied lm_heads) in full FP32 (~25 MB total)
            // to avoid BF16 quantization distortion on RVQ codebooks 2..8.
            let (data, shape) = self.load_f32(&name)?;
            if shape.len() != 2 {
                return Err(AudioError::Safetensors(format!(
                    "`{name}` expected 2D, got {:?}",
                    shape
                )));
            }
            input_vocab_size = shape[0];
            hidden_size = shape[1];
            input_embeds_layers.push(BarkEmbedding::from_f32(
                input_vocab_size,
                hidden_size,
                data,
            )?);
        }
        cfg.input_vocab_size = input_vocab_size;
        cfg.hidden_size = hidden_size;

        let pos_name = format!("{prefix}.position_embeds_layer.weight");
        let (position_embeds, pos_shape) = self.load_f32(&pos_name)?;
        if pos_shape.len() != 2 || pos_shape[1] != hidden_size {
            return Err(AudioError::Safetensors(format!(
                "`{pos_name}` expected [block_size, {hidden_size}], got {:?}",
                pos_shape
            )));
        }
        cfg.block_size = pos_shape[0];

        let mut actual_layers = 0usize;
        while self.has(&format!("{prefix}.layers.{actual_layers}.layernorm_1.weight"))
            || self.has(&format!("{prefix}.layers.{actual_layers}.ln_1.weight"))
        {
            actual_layers += 1;
        }
        if actual_layers > 0 {
            cfg.num_layers = actual_layers;
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            layers.push(self.load_block(prefix, l, &cfg)?);
        }

        let ln_final = self.load_layernorm(
            &[
                format!("{prefix}.layernorm_final"),
                format!("{prefix}.ln_f"),
            ],
            cfg.layer_norm_epsilon,
        )?;

        let n_heads_out = cfg.n_codes_total.saturating_sub(cfg.n_codes_given);
        let mut lm_heads = Vec::with_capacity(n_heads_out);
        for i in 0..n_heads_out {
            let w_name = format!("{prefix}.lm_heads.{i}.weight");
            let head = if self.has(&w_name) {
                self.load_linear(&[format!("{prefix}.lm_heads.{i}")])?
            } else {
                // Hugging Face BarkFineModel ties `lm_heads.{i}.weight` to
                // `input_embeds_layers.{i + n_codes_given}.weight`, so safetensors omits it!
                let tied_idx = i + cfg.n_codes_given;
                if tied_idx >= input_embeds_layers.len() {
                    return Err(AudioError::Safetensors(format!(
                        "missing `{w_name}` and tied index {tied_idx} out of range"
                    )));
                }
                let w = input_embeds_layers[tied_idx].to_f32_rows(input_vocab_size);
                let b = self.load_opt_f32(&[format!("{prefix}.lm_heads.{i}.bias")])?;
                BarkLinear::new(input_vocab_size, hidden_size, w, b)?
            };
            cfg.output_vocab_size = head.out_features;
            lm_heads.push(head);
        }

        Ok(BarkFineModel {
            config: cfg,
            input_embeds_layers,
            position_embeds,
            layers,
            ln_final,
            lm_heads,
            #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
            gpu: Arc::new(OnceLock::new()),
        })
    }
}

// ---------------------------------------------------------------------------
// Complete BarkModel
// ---------------------------------------------------------------------------

/// Complete pure-Rust **Suno Bark** model (`semantic` + `coarse_acoustics` + `fine_acoustics`
/// + multilingual BERT tokenizer + optional bundled `facebook/encodec_24khz` RVQ-8 decoder +
/// optional precomputed speaker voice preset).
pub struct BarkModel {
    pub config: BarkConfig,
    pub semantic: BarkCausalModel,
    pub coarse: BarkCausalModel,
    pub fine: BarkFineModel,
    tokenizer: Option<Tokenizer>,
    bundled_codec: Option<Arc<PretrainedAudioCodec>>,
    source_dir: Option<PathBuf>,
    default_voice_preset: Option<BarkVoicePreset>,
}

impl std::fmt::Debug for BarkModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BarkModel")
            .field("semantic_layers", &self.semantic.layers.len())
            .field("semantic_hidden", &self.semantic.config.hidden_size)
            .field("coarse_layers", &self.coarse.layers.len())
            .field("fine_layers", &self.fine.layers.len())
            .field("has_tokenizer", &self.tokenizer.is_some())
            .field("has_bundled_codec", &self.bundled_codec.is_some())
            .field(
                "default_voice_preset",
                &self.default_voice_preset.as_ref().map(|p| p.name.as_str()),
            )
            .finish()
    }
}

impl BarkModel {
    /// Resolve a Bark checkpoint directory, automatically descending into
    /// `<dir>/snapshots/<rev>/` when pointed at a Hugging Face hub cache folder
    /// (e.g. `~/.cache/huggingface/hub/models--suno--bark-small`).
    pub fn resolve_checkpoint_dir(dir: &Path) -> PathBuf {
        let is_direct = |p: &Path| {
            p.join("config.json").is_file()
                && p.join("tokenizer.json").is_file()
                && (p.join("model.safetensors").is_file() || p.join("pytorch_model.bin").is_file())
        };
        if is_direct(dir) {
            return dir.to_path_buf();
        }
        let snaps = dir.join("snapshots");
        if let Ok(rd) = fs::read_dir(&snaps) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && is_direct(p))
                .collect();
            dirs.sort();
            if let Some(found) = dirs.pop() {
                return found;
            }
        }
        dir.to_path_buf()
    }

    /// Load a pretrained Hugging Face `suno/bark-small` or `suno/bark` checkpoint from `dir`
    /// containing `config.json`, `tokenizer.json`, and either `model.safetensors` or
    /// `pytorch_model.bin` (with ZIP64 support for 4.5 GB full `suno/bark`), plus auto-detected
    /// `speaker_embeddings/v2/` voice presets.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let resolved = Self::resolve_checkpoint_dir(dir);
        let config_path = resolved.join("config.json");
        let tokenizer_path = resolved.join("tokenizer.json");
        let st_path = resolved.join("model.safetensors");
        let pt_path = resolved.join("pytorch_model.bin");

        let cfg_str = fs::read_to_string(&config_path).map_err(|e| {
            AudioError::InvalidConfig(format!(
                "failed to read Bark config {}: {e}",
                config_path.display()
            ))
        })?;
        let config: BarkConfig = serde_json::from_str(&cfg_str).map_err(|e| {
            AudioError::InvalidConfig(format!(
                "failed to parse Bark config {}: {e}",
                config_path.display()
            ))
        })?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            AudioError::Tokenizer(format!(
                "failed to load Bark tokenizer {}: {e}",
                tokenizer_path.display()
            ))
        })?;

        let mut model = if st_path.is_file() {
            let file = File::open(&st_path).map_err(|e| {
                AudioError::Safetensors(format!(
                    "failed to open Bark weights {}: {e}",
                    st_path.display()
                ))
            })?;
            // Safety: checkpoint file is opened read-only and never mutated while mapped.
            let mmap = unsafe { Mmap::map(&file)? };
            Self::from_safetensors_bytes(&mmap, config, Some(tokenizer))?
        } else if pt_path.is_file() {
            let file = File::open(&pt_path).map_err(|e| {
                AudioError::Safetensors(format!(
                    "failed to open Bark PyTorch weights {}: {e}",
                    pt_path.display()
                ))
            })?;
            // Safety: checkpoint file is opened read-only and never mutated while mapped.
            let mmap = unsafe { Mmap::map(&file)? };
            Self::from_pytorch_bytes(&mmap, config, Some(tokenizer))?
        } else {
            return Err(AudioError::Safetensors(format!(
                "neither model.safetensors nor pytorch_model.bin found in {}",
                resolved.display()
            )));
        };

        model.default_voice_preset = BarkVoicePreset::load_default_in_dir(&resolved, None);
        model.source_dir = Some(resolved);
        Ok(model)
    }

    /// Construct [`BarkModel`] from raw `safetensors` bytes, [`BarkConfig`], and an optional tokenizer.
    pub fn from_safetensors_bytes(
        bytes: &[u8],
        config: BarkConfig,
        tokenizer: Option<Tokenizer>,
    ) -> Result<Self> {
        let archive = TensorArchive::from_safetensors_bytes(bytes)?;
        Self::from_tensor_archive(&archive, config, tokenizer)
    }

    /// Construct [`BarkModel`] from raw PyTorch `pytorch_model.bin` bytes, [`BarkConfig`], and an
    /// optional tokenizer.
    pub fn from_pytorch_bytes(
        bytes: &[u8],
        config: BarkConfig,
        tokenizer: Option<Tokenizer>,
    ) -> Result<Self> {
        let archive = TensorArchive::from_pytorch_bytes(bytes)?;
        Self::from_tensor_archive(&archive, config, tokenizer)
    }

    /// Construct [`BarkModel`] from a unified [`TensorArchive`] (`safetensors` or `pytorch_model.bin`).
    pub fn from_tensor_archive(
        archive: &TensorArchive<'_>,
        config: BarkConfig,
        tokenizer: Option<Tokenizer>,
    ) -> Result<Self> {
        let loader = BarkTensorLoader { archive };

        // Semantic embedding table (129,600 × H) stays in bf16 to save ~190 MB RAM;
        // coarse (12,096 × H, ~37 MB) and fine (8 × 1,056 × H, ~25 MB) stay in exact FP32!
        let semantic = loader.load_causal_model("semantic", &config.semantic_config, false)?;
        let coarse =
            loader.load_causal_model("coarse_acoustics", &config.coarse_acoustics_config, true)?;
        let fine = loader.load_fine_model("fine_acoustics", &config.fine_acoustics_config)?;

        let has_bundled_codec = archive
            .names()
            .iter()
            .any(|n| n.starts_with("codec_model."));
        let bundled_codec = if has_bundled_codec {
            let codec_cfg = config.codec_config.clone().unwrap_or_default();
            match PretrainedAudioCodec::from_tensor_archive_prefixed(
                archive,
                "codec_model.",
                codec_cfg,
            ) {
                Ok(codec) => Some(Arc::new(codec)),
                Err(e) => {
                    tracing::warn!(
                        "Bark bundled codec_model.* failed to load ({e}); will require external EnCodec"
                    );
                    None
                }
            }
        } else {
            None
        };

        let _ = loader.shape("semantic.input_embeds_layer.weight")?;

        Ok(Self {
            config,
            semantic,
            coarse,
            fine,
            tokenizer,
            bundled_codec,
            source_dir: None,
            default_voice_preset: None,
        })
    }

    /// Load a named voice preset (e.g. `"v2/en_speaker_6"`) from this model's source directory.
    pub fn load_voice_preset(&self, preset_name: &str) -> Option<BarkVoicePreset> {
        let dir = self.source_dir.as_deref()?;
        BarkVoicePreset::load_default_in_dir(dir, Some(preset_name))
    }

    /// Strictly load the exact named voice preset without falling back to another default speaker.
    pub fn load_exact_voice_preset(&self, preset_name: &str) -> Option<BarkVoicePreset> {
        let dir = self.source_dir.as_deref()?;
        BarkVoicePreset::load_from_dir(dir, preset_name).ok()
    }

    /// List all speaker voice presets discovered under `<source_dir>/speaker_embeddings/v2/`.
    pub fn available_voice_presets(&self) -> Vec<String> {
        self.source_dir
            .as_deref()
            .map(BarkVoicePreset::list_in_dir)
            .unwrap_or_default()
    }

    /// Borrow the auto-loaded default voice preset (e.g. `v2/en_speaker_6`), if present.
    pub fn default_voice_preset(&self) -> Option<&BarkVoicePreset> {
        self.default_voice_preset.as_ref()
    }

    /// Source checkpoint directory (if loaded from disk).
    pub fn source_dir(&self) -> Option<&Path> {
        self.source_dir.as_deref()
    }

    /// Whether the bundled `codec_model.*` EnCodec-24kHz decoder was loaded from the checkpoint.
    pub fn has_bundled_codec(&self) -> bool {
        self.bundled_codec.is_some()
    }

    /// Borrow the bundled EnCodec-24kHz decoder if present.
    pub fn bundled_codec(&self) -> Option<&Arc<PretrainedAudioCodec>> {
        self.bundled_codec.as_ref()
    }

    /// Active execution backend label (`"Metal GPU BF16"`, `"CUDA GPU BF16"`, `"HIP GPU BF16"`,
    /// or `"CPU FP32"`).
    pub fn accelerator_label(&self) -> &'static str {
        #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
        {
            if let Some(gpu) = self.semantic.gpu_backend() {
                return gpu.backend_label();
            }
        }
        "CPU FP32"
    }

    /// Approximate summary label (e.g. `"suno/bark-small (12L×768 · Metal GPU BF16)"`).
    pub fn model_summary(&self) -> String {
        let variant = if self.semantic.config.hidden_size >= 1024 {
            "suno/bark"
        } else {
            "suno/bark-small"
        };
        format!(
            "{variant} ({}L×{} · {})",
            self.semantic.layers.len(),
            self.semantic.config.hidden_size,
            self.accelerator_label(),
        )
    }

    /// Tokenize text using Bark's multilingual BERT tokenizer (no `[CLS]`/`[SEP]`, offset by
    /// `+10_048`, truncated to `256` tokens).
    pub fn encode_text_tokens(&self, text: &str) -> Result<Vec<usize>> {
        let cleaned = normalize_bark_prompt(text);
        if let Some(ref tok) = self.tokenizer {
            let enc = tok
                .encode(cleaned.as_str(), false)
                .map_err(|e| AudioError::Tokenizer(e.to_string()))?;
            let ids: Vec<usize> = enc
                .get_ids()
                .iter()
                .take(BARK_MAX_TEXT_TOKENS)
                .map(|&id| (id as usize) + BARK_TEXT_ENCODING_OFFSET)
                .collect();
            Ok(ids)
        } else {
            // Deterministic byte fallback ONLY for tokenizer-less synthetic unit tests.
            let max_in = self.semantic.config.input_vocab_size.max(1);
            let ids: Vec<usize> = cleaned
                .bytes()
                .take(BARK_MAX_TEXT_TOKENS)
                .map(|b| (b as usize) % max_in)
                .collect();
            Ok(ids)
        }
    }

    /// Stage 1: Generate 49.9 Hz semantic tokens (`0..10_000`) from text tokens (unconditional).
    pub fn generate_semantic_from_tokens(
        &self,
        text_tokens: &[usize],
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<Vec<usize>> {
        self.generate_semantic_with_preset(text_tokens, None, cfg, abort)
    }

    /// Stage 1 with optional speaker voice preset: builds Bark's 257-position `merge_context`
    /// prompt using the trailing `<= 256` semantic history tokens of `preset` (right-padded with
    /// `SEMANTIC_PAD_TOKEN = 10_000`) summed with the text tokens, then autoregressively samples
    /// semantic tokens (`0..10_000`).
    pub fn generate_semantic_with_preset(
        &self,
        text_tokens: &[usize],
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<Vec<usize>> {
        check_abort(abort)?;
        let sem_hist_slice = voice_preset.map(|p| {
            let start = p.semantic_prompt.len().saturating_sub(BARK_MAX_TEXT_TOKENS);
            &p.semantic_prompt[start..]
        });
        let embeds = self
            .semantic
            .build_semantic_merged_embeds(text_tokens, sem_hist_slice);
        let prefix_len = embeds.len() / self.semantic.config.hidden_size;
        let max_room = self
            .semantic
            .config
            .block_size
            .saturating_sub(prefix_len + 1);
        let max_by_dur = ((cfg.max_duration_secs.max(0.5)) * BARK_SEMANTIC_RATE_HZ).round() as usize;
        let max_new = max_by_dur.clamp(4, 768).min(max_room).max(1);

        let (mut logits, mut cache) =
            self.semantic
                .prefill_embeds(&embeds, prefix_len, prefix_len + max_new)?;

        let mut rng = SplitMix64::new(cfg.seed ^ 0x1111_2222_3333_4444);
        let eos_tok = BARK_SEMANTIC_PAD_TOKEN.min(logits.len().saturating_sub(1));
        let valid_limit = (eos_tok + 1).min(logits.len());

        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            check_abort(abort)?;

            // Early-EOS stop (matches suno-ai/bark `min_eos_p = 0.20`).
            if step >= cfg.min_semantic_tokens && cfg.min_eos_p > 0.0 && cfg.min_eos_p < 1.0 {
                let p_eos = token_prob_in_slice(&logits, valid_limit, eos_tok, cfg.semantic_temp);
                if p_eos >= cfg.min_eos_p {
                    break;
                }
            }

            let range_end = if step < cfg.min_semantic_tokens && eos_tok > 0 {
                eos_tok
            } else {
                valid_limit
            };
            let next_tok = sample_from_logits(
                &logits,
                0,
                range_end,
                cfg.semantic_temp,
                cfg.top_k,
                cfg.top_p,
                &mut rng,
            );
            if next_tok == eos_tok {
                break;
            }
            generated.push(next_tok);

            if step + 1 < max_new {
                logits = self.semantic.decode_step(next_tok, &mut cache)?;
            }
        }

        if generated.is_empty() {
            // Ensure at least a tiny semantic seed if EOS triggered immediately.
            generated.push(0);
        }
        Ok(generated)
    }

    /// Stage 2: Generate 75 Hz coarse EnCodec tokens (`[2, n_frames]`, each in `0..1024`) from
    /// semantic tokens (unconditional).
    pub fn generate_coarse(
        &self,
        semantic_tokens: &[usize],
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<(Vec<u16>, usize)> {
        self.generate_coarse_with_preset(semantic_tokens, None, cfg, abort)
    }

    /// Stage 2 with optional speaker voice preset, matching Hugging Face `BarkCoarseModel.generate`:
    ///
    /// - Always right-pads the semantic conditioning slice to a **fixed `256` tokens** using
    ///   [`BARK_COARSE_SEMANTIC_PAD_TOKEN`] (`12_048`) so [`BARK_COARSE_INFER_TOKEN`] (`12_050`)
    ///   sits at exact learned position `256` and coarse acoustic tokens always begin at position
    ///   `257` (fixing positional-embedding misalignment on short/medium replies!).
    /// - Reuses the causal KV-cache seamlessly across windows whenever the semantic window has not
    ///   shifted and `x_coarse.len() <= max_coarse_history` (exact identical causal math, 3–5× faster).
    pub fn generate_coarse_with_preset(
        &self,
        semantic_tokens: &[usize],
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<(Vec<u16>, usize)> {
        check_abort(abort)?;
        if semantic_tokens.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let semantic_to_coarse_ratio =
            (BARK_COARSE_RATE_HZ / BARK_SEMANTIC_RATE_HZ) * (BARK_N_COARSE_CODEBOOKS as f32);
        let n_coarse_frames = ((semantic_tokens.len() as f32) * BARK_COARSE_RATE_HZ
            / BARK_SEMANTIC_RATE_HZ)
            .round()
            .max(1.0) as usize;
        let n_steps_total = n_coarse_frames * BARK_N_COARSE_CODEBOOKS;

        let block_size = self.coarse.config.block_size;
        let sliding_win = cfg
            .sliding_window_len
            .max(2)
            .min(block_size.saturating_sub(8).max(2))
            & !1;
        let max_hist = cfg
            .max_coarse_history
            .min(block_size.saturating_sub(sliding_win + 8))
            & !1;
        // Fixed 256-slot semantic window on real Bark (`block_size = 1024`), scaling cleanly for
        // tiny synthetic unit-test models (`block_size = 32`).
        let max_coarse_input_len = BARK_MAX_COARSE_INPUT_LEN
            .min(block_size.saturating_sub(max_hist + sliding_win + 1).max(1));
        let max_sem_hist = ((max_hist as f32) / semantic_to_coarse_ratio).floor() as usize;

        let codec_cb = self
            .bundled_codec
            .as_ref()
            .map_or(BARK_CODEBOOK_SIZE, |c| c.config.codebook_size);
        let cb_size = BARK_CODEBOOK_SIZE
            .min(codec_cb.max(1))
            .min(self.fine.config.output_vocab_size.max(1))
            .min(self.coarse.lm_head.out_features.max(1));
        let cb0_start = if self.coarse.lm_head.out_features >= BARK_SEMANTIC_VOCAB_SIZE + 2 * cb_size
        {
            BARK_SEMANTIC_VOCAB_SIZE
        } else {
            0
        };
        let cb1_start = if cb0_start > 0 {
            cb0_start + cb_size
        } else {
            0
        };
        let sem_pad_tok =
            BARK_COARSE_SEMANTIC_PAD_TOKEN.min(self.coarse.config.input_vocab_size - 1);
        let infer_tok = BARK_COARSE_INFER_TOKEN.min(self.coarse.config.input_vocab_size - 1);

        // Build optional speaker-preset semantic + coarse history (exact `preprocess_histories`).
        let mut full_semantic: Vec<usize> = Vec::with_capacity(
            semantic_tokens.len() + voice_preset.map_or(0, |p| p.semantic_prompt.len()),
        );
        let mut x_coarse: Vec<usize> = Vec::with_capacity(n_steps_total + max_hist);

        if let Some(preset) = voice_preset {
            let max_hist_frames = (max_hist / BARK_N_COARSE_CODEBOOKS)
                .min(preset.coarse_frames)
                .min(((max_sem_hist as f32) * BARK_COARSE_RATE_HZ / BARK_SEMANTIC_RATE_HZ).floor()
                    as usize);
            let max_sem_from_preset =
                ((max_hist_frames as f32) * BARK_SEMANTIC_RATE_HZ / BARK_COARSE_RATE_HZ)
                    .round() as usize;
            let sem_take = max_sem_from_preset
                .min(preset.semantic_prompt.len())
                .min(max_sem_hist);
            let coarse_take_frames =
                ((sem_take as f32) * BARK_COARSE_RATE_HZ / BARK_SEMANTIC_RATE_HZ)
                    .round() as usize;
            let coarse_take_frames = coarse_take_frames.min(max_hist_frames);

            if sem_take > 0 && coarse_take_frames > 0 {
                let sem_start = preset.semantic_prompt.len() - sem_take;
                full_semantic.extend_from_slice(&preset.semantic_prompt[sem_start..]);

                let cf_start = preset.coarse_frames - coarse_take_frames;
                for t in cf_start..preset.coarse_frames {
                    let c0 = (preset.coarse_prompt[t] as usize).min(cb_size - 1);
                    let c1 = (preset.coarse_prompt[preset.coarse_frames + t] as usize)
                        .min(cb_size - 1);
                    x_coarse.push(cb0_start + c0);
                    x_coarse.push(cb1_start + c1);
                }
            }
        }
        let base_semantic_idx = full_semantic.len();
        let base_coarse_len = x_coarse.len();
        full_semantic.extend_from_slice(semantic_tokens);

        let target_total_len = base_coarse_len + n_steps_total;
        let mut rng = SplitMix64::new(cfg.seed ^ 0x5555_6666_7777_8888);

        let mut active_cache: Option<(usize, usize, BarkKvCache, Vec<f32>)> = None;

        while x_coarse.len() < target_total_len {
            check_abort(abort)?;
            let generated_so_far = x_coarse.len() - base_coarse_len;
            let semantic_idx = base_semantic_idx
                + ((generated_so_far as f32) / semantic_to_coarse_ratio).round() as usize;
            let sem_begin = semantic_idx.saturating_sub(max_sem_hist).min(full_semantic.len());
            let sem_end = (sem_begin + max_coarse_input_len).min(full_semantic.len());

            let step_count = sliding_win.min(target_total_len - x_coarse.len());
            let can_reuse_cache = match &active_cache {
                Some((prev_b, prev_e, cache, _)) => {
                    *prev_b == sem_begin
                        && *prev_e == sem_end
                        && x_coarse.len() <= max_hist
                        && cache.len() + step_count <= block_size
                }
                None => false,
            };

            let (mut logits, mut cache) = if can_reuse_cache {
                let (_, _, c, l) = active_cache.take().unwrap();
                (l, c)
            } else {
                let hist_len = x_coarse.len().min(max_hist);
                let start_coarse = x_coarse.len() - hist_len;
                let mut prompt = Vec::with_capacity(max_coarse_input_len + 1 + hist_len);
                prompt.extend_from_slice(&full_semantic[sem_begin..sem_end]);
                // Critical: pad semantic prefix to exact `max_coarse_input_len` (256) with
                // `COARSE_SEMANTIC_PAD_TOKEN` (12048) so `COARSE_INFER_TOKEN` (12050) always lands
                // on learned positional embedding 256!
                while prompt.len() < max_coarse_input_len {
                    prompt.push(sem_pad_tok);
                }
                prompt.push(infer_tok);
                prompt.extend_from_slice(&x_coarse[start_coarse..]);

                // Reserve full room up to `block_size` so subsequent windows can reuse this KV-cache
                // without re-prefilling whenever `sem_begin..sem_end` stays unchanged!
                let alloc_len = (prompt.len() + (target_total_len - x_coarse.len()))
                    .min(block_size)
                    .max(prompt.len() + step_count);
                self.coarse.prefill_tokens(&prompt, alloc_len)?
            };

            for s in 0..step_count {
                check_abort(abort)?;
                let is_cb0 = (x_coarse.len() % 2) == 0;
                let (r_start, r_end) = if is_cb0 {
                    (cb0_start, (cb0_start + cb_size).min(logits.len()))
                } else {
                    (cb1_start, (cb1_start + cb_size).min(logits.len()))
                };
                let tok = sample_from_logits(
                    &logits,
                    r_start,
                    r_end,
                    cfg.coarse_temp,
                    cfg.top_k,
                    cfg.top_p,
                    &mut rng,
                );
                x_coarse.push(tok);

                let need_more_in_window = s + 1 < step_count;
                let can_keep_for_next_window = !need_more_in_window
                    && x_coarse.len() < target_total_len
                    && x_coarse.len() <= max_hist
                    && cache.len() + 1 < block_size;
                if need_more_in_window || can_keep_for_next_window {
                    logits = self.coarse.decode_step(tok, &mut cache)?;
                }
            }

            if x_coarse.len() < target_total_len && x_coarse.len() <= max_hist {
                active_cache = Some((sem_begin, sem_end, cache, logits));
            } else {
                active_cache = None;
            }
        }

        // Strip voice-preset coarse history and unpack into codebook-major `[2, n_coarse_frames]`.
        let gen_coarse = &x_coarse[base_coarse_len..];
        let mut coarse_codes = vec![0u16; BARK_N_COARSE_CODEBOOKS * n_coarse_frames];
        for t in 0..n_coarse_frames {
            let c0 = gen_coarse[2 * t].saturating_sub(cb0_start).min(cb_size - 1) as u16;
            let c1 = gen_coarse[2 * t + 1]
                .saturating_sub(cb1_start)
                .min(cb_size - 1) as u16;
            coarse_codes[t] = c0;
            coarse_codes[n_coarse_frames + t] = c1;
        }
        Ok((coarse_codes, n_coarse_frames))
    }

    /// Stage 3: Predict fine EnCodec codebooks `2..8` from coarse codebooks `0..2` (unconditional).
    pub fn generate_fine(
        &self,
        coarse_codes: &[u16],
        n_frames: usize,
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<Vec<u16>> {
        self.generate_fine_with_preset(coarse_codes, n_frames, None, cfg, abort)
    }

    /// Stage 3 with optional speaker voice preset: prepends up to 512 trailing frames of the
    /// preset's RVQ-8 `fine_prompt` so bidirectional attention locks onto the exact speaker timbre,
    /// iteratively predicts codebooks `2..8`, and strips the history frames before returning
    /// `[8, n_frames]` (codebook-major, directly accepted by [`PretrainedAudioCodec::dequantize_rvq`]).
    pub fn generate_fine_with_preset(
        &self,
        coarse_codes: &[u16],
        n_frames: usize,
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        abort: Option<&AtomicBool>,
    ) -> Result<Vec<u16>> {
        check_abort(abort)?;
        let n_codes_total = self.fine.config.n_codes_total;
        if coarse_codes.len() != BARK_N_COARSE_CODEBOOKS * n_frames {
            return Err(AudioError::DimensionMismatch {
                expected: BARK_N_COARSE_CODEBOOKS * n_frames,
                actual: coarse_codes.len(),
                context: "BarkModel::generate_fine coarse_codes".to_string(),
            });
        }
        if n_frames == 0 {
            return Ok(Vec::new());
        }

        let codec_cb = self
            .bundled_codec
            .as_ref()
            .map_or(BARK_CODEBOOK_SIZE, |c| c.config.codebook_size);
        let cb_size = BARK_CODEBOOK_SIZE
            .min(codec_cb.max(1))
            .min(self.fine.config.output_vocab_size);
        let pad_tok = cb_size.min(self.fine.config.input_vocab_size - 1) as u16;
        let window_len = self.fine.config.block_size.max(2);
        let half_window = (window_len / 2).max(1);

        // Prepend trailing `<= 512` frames of fine speaker history when a voice preset is active.
        let hist_frames = voice_preset.map_or(0, |p| {
            p.fine_frames
                .min(BARK_MAX_FINE_HISTORY)
                .min(half_window)
        });
        let total_frames = hist_frames + n_frames;

        let mut all_codes = vec![pad_tok; n_codes_total * total_frames];
        if let Some(preset) = voice_preset {
            if hist_frames > 0 {
                let src_start = preset.fine_frames - hist_frames;
                let cbs = n_codes_total.min(BARK_N_FINE_CODEBOOKS);
                for cb in 0..cbs {
                    for t in 0..hist_frames {
                        let v = (preset.fine_prompt[cb * preset.fine_frames + src_start + t]
                            as usize)
                            .min(cb_size - 1) as u16;
                        all_codes[cb * total_frames + t] = v;
                    }
                }
            }
        }
        for t in 0..n_frames {
            all_codes[hist_frames + t] = coarse_codes[t];
            all_codes[total_frames + hist_frames + t] = coarse_codes[n_frames + t];
        }

        let mut rng = SplitMix64::new(cfg.seed ^ 0x9999_AAAA_BBBB_CCCC);

        // Compute sliding window offsets (matching Hugging Face BarkFineModel chunking).
        let mut windows: Vec<(usize, usize)> = Vec::new(); // (win_start, rel_fill_start)
        if total_frames <= window_len {
            windows.push((0, hist_frames));
        } else {
            let mut start = 0usize;
            windows.push((0, hist_frames));
            while start + window_len < total_frames {
                start = (start + half_window).min(total_frames - window_len);
                let prev_end = windows.last().map_or(0, |w| w.0 + window_len);
                let rel_fill_start = prev_end
                    .max(hist_frames)
                    .saturating_sub(start)
                    .min(window_len);
                windows.push((start, rel_fill_start));
                if start + window_len >= total_frames {
                    break;
                }
            }
        }

        for (win_start, rel_fill_start) in windows {
            check_abort(abort)?;
            let valid_len = (total_frames - win_start).min(window_len);
            // Fixed `window_len` buffer padded on the right with `pad_tok` (1024), matching
            // Bark's exact fine-model pretraining geometry.
            let mut buf = vec![pad_tok; window_len * n_codes_total];
            for t in 0..valid_len {
                for cb in 0..n_codes_total {
                    buf[t * n_codes_total + cb] = all_codes[cb * total_frames + win_start + t];
                }
            }

            let out_v = self.fine.config.output_vocab_size;
            for cb in BARK_N_COARSE_CODEBOOKS..n_codes_total {
                check_abort(abort)?;
                let logits = self.fine.forward_codebook(cb, &buf, window_len)?;
                for t in rel_fill_start..window_len {
                    let row = &logits[t * out_v..(t + 1) * out_v];
                    let pred = sample_from_logits(
                        row,
                        0,
                        cb_size,
                        cfg.fine_temp,
                        0,
                        1.0,
                        &mut rng,
                    ) as u16;
                    buf[t * n_codes_total + cb] = pred;
                    if t < valid_len {
                        all_codes[cb * total_frames + win_start + t] = pred;
                    }
                }
            }
        }

        if hist_frames == 0 {
            return Ok(all_codes);
        }
        let mut trimmed = vec![0u16; n_codes_total * n_frames];
        for cb in 0..n_codes_total {
            trimmed[cb * n_frames..(cb + 1) * n_frames]
                .copy_from_slice(&all_codes[cb * total_frames + hist_frames..(cb + 1) * total_frames]);
        }
        Ok(trimmed)
    }

    /// Full end-to-end Text → Semantic → Coarse → Fine → EnCodec-24kHz RVQ-8 neural audio synthesis,
    /// automatically applying `self.default_voice_preset` if one was found in the model directory.
    pub fn generate_audio_with_stats(
        &self,
        prompt: &str,
        cfg: &BarkGenerateConfig,
        external_codec: Option<&PretrainedAudioCodec>,
        abort: Option<&AtomicBool>,
    ) -> Result<BarkGenerationOutput> {
        self.generate_audio_with_preset(
            prompt,
            self.default_voice_preset.as_ref(),
            cfg,
            external_codec,
            abort,
        )
    }

    /// Full end-to-end Text → Semantic → Coarse → Fine → EnCodec-24kHz RVQ-8 neural audio synthesis
    /// with an explicit optional [`BarkVoicePreset`].
    pub fn generate_audio_with_preset(
        &self,
        prompt: &str,
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        external_codec: Option<&PretrainedAudioCodec>,
        abort: Option<&AtomicBool>,
    ) -> Result<BarkGenerationOutput> {
        check_abort(abort)?;
        let codec = self
            .bundled_codec
            .as_deref()
            .or(external_codec)
            .ok_or_else(|| {
                AudioError::InvalidConfig(
                    "BarkModel has no bundled EnCodec decoder and no external PretrainedAudioCodec was supplied"
                        .to_string(),
                )
            })?;

        let text_tokens = self.encode_text_tokens(prompt)?;
        let semantic_tokens =
            self.generate_semantic_with_preset(&text_tokens, voice_preset, cfg, abort)?;
        let (coarse_codes, n_frames) =
            self.generate_coarse_with_preset(&semantic_tokens, voice_preset, cfg, abort)?;
        let fine_codes =
            self.generate_fine_with_preset(&coarse_codes, n_frames, voice_preset, cfg, abort)?;
        check_abort(abort)?;

        let n_cb = self.fine.config.n_codes_total.min(codec.num_codebooks());
        let q_latents = codec.dequantize_rvq(&fine_codes[..n_cb * n_frames], n_frames, n_cb)?;
        let mut wav = codec.decode_continuous(&q_latents, n_frames)?;
        postprocess_bark_waveform(&mut wav, codec.sample_rate());

        let duration_secs = wav.len() as f32 / codec.sample_rate().max(1) as f32;
        Ok(BarkGenerationOutput {
            audio: AudioBuffer::new(codec.sample_rate(), 1, wav)?,
            semantic_tokens: semantic_tokens.len(),
            coarse_frames: n_frames,
            duration_secs,
            voice_preset: voice_preset.map(|p| p.name.clone()),
            chunks: 1,
        })
    }

    /// Sentence-chunked end-to-end Bark + EnCodec-24kHz synthesis for arbitrary-length replies.
    ///
    /// Splits `prompt` on natural sentence/clause boundaries (`<= max_chunk_chars`, preserving
    /// Bark expressive tags such as `[laughter]`, `[sighs]`, `♪ ... ♪`), synthesizes every chunk
    /// using the same [`BarkVoicePreset`] for consistent voice identity, gently matches RMS level
    /// across chunks, and joins them with click-free `pause_ms` breath pauses.
    ///
    /// `cfg.max_duration_secs` acts as the **total** audio duration budget across all chunks;
    /// set `<= 0.0` or non-finite (`f32::INFINITY`) for unlimited total duration (each individual
    /// chunk remains naturally bounded by [`BARK_MAX_SINGLE_CHUNK_SECS`]).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_audio_chunked_with_preset<F>(
        &self,
        prompt: &str,
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        external_codec: Option<&PretrainedAudioCodec>,
        abort: Option<&AtomicBool>,
        max_chunk_chars: usize,
        pause_ms: u32,
        on_chunk_progress: F,
    ) -> Result<BarkGenerationOutput>
    where
        F: FnMut(usize, usize, &str),
    {
        self.generate_audio_chunked_streaming(
            prompt,
            voice_preset,
            cfg,
            external_codec,
            abort,
            max_chunk_chars,
            pause_ms,
            on_chunk_progress,
            |_, _, _| {},
        )
    }

    /// Progressive sentence-chunked synthesis: invokes `on_chunk_audio(chunk_idx_1based, total_chunks, &chunk_buf)`
    /// immediately as each sentence finishes decoding so callers can start audio playback on
    /// sentence 1 while sentences 2..N synthesize in the background, then returns the full stitched clip.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_audio_chunked_streaming<F, A>(
        &self,
        prompt: &str,
        voice_preset: Option<&BarkVoicePreset>,
        cfg: &BarkGenerateConfig,
        external_codec: Option<&PretrainedAudioCodec>,
        abort: Option<&AtomicBool>,
        max_chunk_chars: usize,
        pause_ms: u32,
        mut on_chunk_progress: F,
        mut on_chunk_audio: A,
    ) -> Result<BarkGenerationOutput>
    where
        F: FnMut(usize, usize, &str),
        A: FnMut(usize, usize, &AudioBuffer),
    {
        check_abort(abort)?;
        let chunks = split_bark_chunks(prompt, max_chunk_chars);
        let total_budget = if cfg.max_duration_secs <= 0.0 || !cfg.max_duration_secs.is_finite() {
            f32::INFINITY
        } else {
            cfg.max_duration_secs
        };

        if chunks.len() <= 1 {
            let chunk = chunks.first().map(String::as_str).unwrap_or("Hello.");
            on_chunk_progress(1, 1, chunk);
            let mut single_cfg = cfg.clone();
            single_cfg.max_duration_secs = total_budget.min(BARK_MAX_SINGLE_CHUNK_SECS);
            let out = self.generate_audio_with_preset(
                chunk,
                voice_preset,
                &single_cfg,
                external_codec,
                abort,
            )?;
            on_chunk_audio(1, 1, &out.audio);
            return Ok(out);
        }

        let total_chunks = chunks.len();
        let mut combined_samples: Vec<f32> = Vec::new();
        let mut sample_rate = BARK_SAMPLE_RATE;
        let mut total_sem = 0usize;
        let mut total_coarse = 0usize;
        let mut synthesized_chunks = 0usize;
        let mut target_rms: Option<f32> = None;
        let mut elapsed_secs = 0.0f32;

        for (idx, chunk) in chunks.iter().enumerate() {
            check_abort(abort)?;
            let chunk_max_secs = if total_budget.is_finite() {
                let remaining = total_budget - elapsed_secs;
                if synthesized_chunks > 0 && remaining < 0.75 {
                    break;
                }
                remaining.min(BARK_MAX_SINGLE_CHUNK_SECS).max(0.5)
            } else {
                BARK_MAX_SINGLE_CHUNK_SECS
            };

            on_chunk_progress(idx + 1, total_chunks, chunk);

            let mut chunk_cfg = cfg.clone();
            chunk_cfg.max_duration_secs = chunk_max_secs;
            chunk_cfg.seed = cfg
                .seed
                .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

            let mut out = self.generate_audio_with_preset(
                chunk,
                voice_preset,
                &chunk_cfg,
                external_codec,
                abort,
            )?;
            sample_rate = out.audio.sample_rate;

            // Gentle cross-chunk loudness leveling so multi-sentence replies stay smooth.
            let rms = waveform_rms(&out.audio.samples);
            if rms > 1e-4 {
                if let Some(ref_rms) = target_rms {
                    let peak = out
                        .audio
                        .samples
                        .iter()
                        .fold(0.0f32, |m, &s| m.max(s.abs()));
                    let desired_gain = (ref_rms / rms).clamp(0.65, 1.50);
                    let safe_gain = if peak > 1e-6 {
                        desired_gain.min(0.90 / peak)
                    } else {
                        desired_gain
                    };
                    if (safe_gain - 1.0).abs() > 0.02 {
                        for s in &mut out.audio.samples {
                            *s *= safe_gain;
                        }
                    }
                } else {
                    target_rms = Some(rms);
                }
            }

            // Stream this loudness-matched sentence chunk immediately so playback starts right away!
            on_chunk_audio(idx + 1, total_chunks, &out.audio);

            if !combined_samples.is_empty() && pause_ms > 0 {
                let pause_samples = ((sample_rate as usize) * (pause_ms as usize)) / 1000;
                combined_samples.resize(combined_samples.len() + pause_samples, 0.0);
            }
            combined_samples.extend_from_slice(&out.audio.samples);
            total_sem += out.semantic_tokens;
            total_coarse += out.coarse_frames;
            synthesized_chunks += 1;
            elapsed_secs = combined_samples.len() as f32 / sample_rate.max(1) as f32;
        }

        let duration_secs = combined_samples.len() as f32 / sample_rate.max(1) as f32;
        Ok(BarkGenerationOutput {
            audio: AudioBuffer::new(sample_rate, 1, combined_samples)?,
            semantic_tokens: total_sem,
            coarse_frames: total_coarse,
            duration_secs,
            voice_preset: voice_preset.map(|p| p.name.clone()),
            chunks: synthesized_chunks.max(1),
        })
    }

    /// Convenience wrapper returning only the decoded `24 kHz` mono [`AudioBuffer`].
    pub fn generate_audio(
        &self,
        prompt: &str,
        cfg: &BarkGenerateConfig,
        external_codec: Option<&PretrainedAudioCodec>,
        abort: Option<&AtomicBool>,
    ) -> Result<AudioBuffer> {
        Ok(self
            .generate_audio_with_stats(prompt, cfg, external_codec, abort)?
            .audio)
    }
}

/// Normalize whitespace & strip unsupported markdown tokens before mBERT tokenization while
/// preserving Bark's native expressive tags (`[laughter]`, `[sighs]`, `[music]`, `♪ ... ♪`).
pub fn normalize_bark_prompt(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => ' ',
            '*' | '`' | '#' => continue,
            other => other,
        };
        if mapped.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "Hello.".to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_bark_abbreviation(prefix: &str) -> bool {
    let word = prefix
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '"' | '\'' | '“' | '‘'))
        .next()
        .unwrap_or("");
    let lower = word.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "sr"
            | "jr"
            | "st"
            | "vs"
            | "etc"
            | "fig"
            | "no"
            | "e.g"
            | "i.e"
            | "u.s"
            | "a.m"
            | "p.m"
    ) || (word.len() == 1 && word.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
}

fn split_sentences_for_bark(normalized: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = normalized.char_indices().collect();
    let n = chars.len();
    let mut sentences: Vec<String> = Vec::new();
    let mut start_byte = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_music = false;
    let mut i = 0usize;

    while i < n {
        let (byte_idx, ch) = chars[i];
        match ch {
            '[' => {
                bracket_depth += 1;
                i += 1;
                continue;
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                i += 1;
                continue;
            }
            '♪' => {
                in_music = !in_music;
                i += 1;
                continue;
            }
            _ => {}
        }

        if bracket_depth == 0 && !in_music {
            let is_cjk_end = matches!(ch, '。' | '！' | '？');
            let is_ascii_end = matches!(ch, '.' | '!' | '?' | ';');
            if is_cjk_end || is_ascii_end {
                let mut should_break = true;
                if ch == '.' {
                    let prev_digit = i > 0 && chars[i - 1].1.is_ascii_digit();
                    let next_digit = i + 1 < n && chars[i + 1].1.is_ascii_digit();
                    if prev_digit && next_digit {
                        should_break = false;
                    } else if is_bark_abbreviation(&normalized[start_byte..byte_idx]) {
                        should_break = false;
                    }
                }
                if should_break {
                    // Consume trailing terminator runs (`...`, `?!`) and attached closing quotes.
                    let mut j = i + 1;
                    while j < n && matches!(chars[j].1, '.' | '!' | '?' | '。' | '！' | '？') {
                        j += 1;
                    }
                    while j < n && matches!(chars[j].1, '"' | '\'' | '”' | '’' | ')' | ']') {
                        j += 1;
                    }
                    let boundary_ok = is_cjk_end || j >= n || chars[j].1.is_whitespace();
                    if boundary_ok {
                        let end_byte = if j < n { chars[j].0 } else { normalized.len() };
                        let seg = normalized[start_byte..end_byte].trim();
                        if !seg.is_empty() {
                            sentences.push(seg.to_string());
                        }
                        while j < n && chars[j].1.is_whitespace() {
                            j += 1;
                        }
                        start_byte = if j < n { chars[j].0 } else { normalized.len() };
                        i = j;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    if start_byte < normalized.len() {
        let tail = normalized[start_byte..].trim();
        if !tail.is_empty() {
            sentences.push(tail.to_string());
        }
    }
    sentences
}

fn split_long_sentence_for_bark(sentence: &str, max_chars: usize) -> Vec<String> {
    if sentence.chars().count() <= max_chars {
        return vec![sentence.to_string()];
    }
    let mut parts: Vec<String> = Vec::new();
    let mut rest = sentence.trim();
    let min_clause_chars = (max_chars / 3).max(16);

    while rest.chars().count() > max_chars {
        let mut bracket_depth = 0usize;
        let mut in_music = false;
        let mut last_clause_byte: Option<usize> = None;
        let mut last_space_byte: Option<usize> = None;
        let mut hard_split_byte = rest.len();
        let mut char_count = 0usize;

        for (b_idx, ch) in rest.char_indices() {
            let next_byte = b_idx + ch.len_utf8();
            char_count += 1;
            if char_count <= max_chars {
                hard_split_byte = next_byte;
            }
            if char_count > max_chars {
                break;
            }
            match ch {
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                '♪' => in_music = !in_music,
                _ => {}
            }
            if bracket_depth == 0 && !in_music {
                if matches!(ch, ',' | ':' | ';' | '—' | '–') && char_count >= min_clause_chars {
                    last_clause_byte = Some(next_byte);
                } else if ch.is_whitespace() && b_idx > 0 {
                    last_space_byte = Some(b_idx);
                }
            }
        }

        let split_at = last_clause_byte
            .or(last_space_byte)
            .unwrap_or(hard_split_byte);
        let head = rest[..split_at].trim();
        if !head.is_empty() {
            parts.push(head.to_string());
        }
        rest = rest[split_at..].trim_start();
    }

    if !rest.is_empty() {
        parts.push(rest.to_string());
    }
    parts
}

/// Split an arbitrary-length prompt into natural sentence/clause chunks (`<= max_chars` each)
/// suitable for multi-chunk Suno Bark synthesis without cutting words or expressive tags
/// (`[laughter]`, `[sighs]`, `[music]`, `♪ ... ♪`).
pub fn split_bark_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(40);
    let normalized = normalize_bark_prompt(text);
    if normalized.chars().count() <= max_chars {
        return vec![normalized];
    }

    let sentences = split_sentences_for_bark(&normalized);
    let mut pieces: Vec<String> = Vec::with_capacity(sentences.len());
    for s in sentences {
        pieces.extend(split_long_sentence_for_bark(&s, max_chars));
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;
    for piece in pieces {
        let piece_chars = piece.chars().count();
        if current.is_empty() {
            current = piece;
            current_chars = piece_chars;
        } else if current_chars + 1 + piece_chars <= max_chars {
            current.push(' ');
            current.push_str(&piece);
            current_chars += 1 + piece_chars;
        } else {
            chunks.push(std::mem::take(&mut current));
            current = piece;
            current_chars = piece_chars;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    if chunks.is_empty() {
        chunks.push(normalized);
    }
    chunks
}

fn waveform_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Gentle 10 ms edge fade + peak limiter (keeps natural Bark dynamics without clipping).
fn postprocess_bark_waveform(wav: &mut [f32], sample_rate: u32) {
    if wav.is_empty() {
        return;
    }
    let mut peak = 0.0f32;
    for s in wav.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    if peak > 0.92 {
        let gain = 0.90 / peak;
        for s in wav.iter_mut() {
            *s *= gain;
        }
    } else if peak > 1e-4 && peak < 0.25 {
        let gain = (0.65 / peak).min(4.0);
        for s in wav.iter_mut() {
            *s *= gain;
        }
    }
    let fade = ((sample_rate as usize) / 100).min(wav.len() / 4);
    for i in 0..fade {
        let w = i as f32 / fade.max(1) as f32;
        wav[i] *= w;
        let j = wav.len() - 1 - i;
        wav[j] *= w;
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pytorch_bin::tests::{build_npy_i64, build_synthetic_pytorch_bin};
    use crate::pytorch_bin::TensorDtype;
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype, SafeTensors};
    use std::collections::HashMap;

    fn make_f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    }

    fn insert_f32(
        map: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        seed: u64,
        scale: f32,
    ) {
        let n: usize = shape.iter().product();
        map.insert(name, (shape, make_f32_bytes(&det_vec(n, seed, scale))));
    }

    fn build_synthetic_bark_safetensors(tie_fine_heads: bool) -> (Vec<u8>, BarkConfig) {
        let h = 16usize;
        let nh = 4usize;
        let nl = 2usize;
        let block = 32usize;

        let sem_cfg = BarkSubModelConfig {
            block_size: block,
            input_vocab_size: 64,
            output_vocab_size: 32,
            num_layers: nl,
            num_heads: nh,
            hidden_size: h,
            bias: false,
            layer_norm_epsilon: 1e-5,
            n_codes_total: 8,
            n_codes_given: 1,
        };
        let coarse_cfg = BarkSubModelConfig {
            block_size: block,
            input_vocab_size: 48,
            output_vocab_size: 48,
            num_layers: nl,
            num_heads: nh,
            hidden_size: h,
            bias: false,
            layer_norm_epsilon: 1e-5,
            n_codes_total: 8,
            n_codes_given: 1,
        };
        let fine_cfg = BarkSubModelConfig {
            block_size: block,
            input_vocab_size: 20, // cb_size = 16, pad = 16
            output_vocab_size: 16,
            num_layers: nl,
            num_heads: nh,
            hidden_size: h,
            bias: true,
            layer_norm_epsilon: 1e-5,
            n_codes_total: 8,
            n_codes_given: 1,
        };

        let mut raw: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        let mut s = 100u64;
        let mut add_causal = |prefix: &str, cfg: &BarkSubModelConfig| {
            insert_f32(
                &mut raw,
                format!("{prefix}.input_embeds_layer.weight"),
                vec![cfg.input_vocab_size, h],
                s,
                0.2,
            );
            s += 1;
            insert_f32(
                &mut raw,
                format!("{prefix}.position_embeds_layer.weight"),
                vec![block, h],
                s,
                0.05,
            );
            s += 1;
            for l in 0..nl {
                let p = format!("{prefix}.layers.{l}");
                insert_f32(&mut raw, format!("{p}.layernorm_1.weight"), vec![h], s, 0.5);
                s += 1;
                insert_f32(&mut raw, format!("{p}.attn.att_proj.weight"), vec![3 * h, h], s, 0.15);
                s += 1;
                insert_f32(&mut raw, format!("{p}.attn.out_proj.weight"), vec![h, h], s, 0.15);
                s += 1;
                insert_f32(&mut raw, format!("{p}.layernorm_2.weight"), vec![h], s, 0.5);
                s += 1;
                insert_f32(&mut raw, format!("{p}.mlp.in_proj.weight"), vec![4 * h, h], s, 0.15);
                s += 1;
                insert_f32(&mut raw, format!("{p}.mlp.out_proj.weight"), vec![h, 4 * h], s, 0.15);
                s += 1;
            }
            insert_f32(
                &mut raw,
                format!("{prefix}.layernorm_final.weight"),
                vec![h],
                s,
                0.5,
            );
            s += 1;
            insert_f32(
                &mut raw,
                format!("{prefix}.lm_head.weight"),
                vec![cfg.output_vocab_size, h],
                s,
                0.15,
            );
            s += 1;
        };

        add_causal("semantic", &sem_cfg);
        add_causal("coarse_acoustics", &coarse_cfg);

        // Fine model (with biases on LN & linears, optionally weight-tied lm_heads)
        for k in 0..8 {
            insert_f32(
                &mut raw,
                format!("fine_acoustics.input_embeds_layers.{k}.weight"),
                vec![fine_cfg.input_vocab_size, h],
                s,
                0.2,
            );
            s += 1;
        }
        insert_f32(
            &mut raw,
            "fine_acoustics.position_embeds_layer.weight".to_string(),
            vec![block, h],
            s,
            0.05,
        );
        s += 1;
        for l in 0..nl {
            let p = format!("fine_acoustics.layers.{l}");
            insert_f32(&mut raw, format!("{p}.layernorm_1.weight"), vec![h], s, 0.5);
            insert_f32(&mut raw, format!("{p}.layernorm_1.bias"), vec![h], s + 1000, 0.05);
            insert_f32(&mut raw, format!("{p}.attn.att_proj.weight"), vec![3 * h, h], s + 1, 0.15);
            insert_f32(&mut raw, format!("{p}.attn.att_proj.bias"), vec![3 * h], s + 1001, 0.02);
            insert_f32(&mut raw, format!("{p}.attn.out_proj.weight"), vec![h, h], s + 2, 0.15);
            insert_f32(&mut raw, format!("{p}.attn.out_proj.bias"), vec![h], s + 1002, 0.02);
            insert_f32(&mut raw, format!("{p}.layernorm_2.weight"), vec![h], s + 3, 0.5);
            insert_f32(&mut raw, format!("{p}.layernorm_2.bias"), vec![h], s + 1003, 0.05);
            insert_f32(&mut raw, format!("{p}.mlp.in_proj.weight"), vec![4 * h, h], s + 4, 0.15);
            insert_f32(&mut raw, format!("{p}.mlp.in_proj.bias"), vec![4 * h], s + 1004, 0.02);
            insert_f32(&mut raw, format!("{p}.mlp.out_proj.weight"), vec![h, 4 * h], s + 5, 0.15);
            insert_f32(&mut raw, format!("{p}.mlp.out_proj.bias"), vec![h], s + 1005, 0.02);
            s += 10;
        }
        insert_f32(&mut raw, "fine_acoustics.layernorm_final.weight".to_string(), vec![h], s, 0.5);
        insert_f32(&mut raw, "fine_acoustics.layernorm_final.bias".to_string(), vec![h], s + 1, 0.05);
        s += 2;
        if !tie_fine_heads {
            for i in 0..7 {
                insert_f32(
                    &mut raw,
                    format!("fine_acoustics.lm_heads.{i}.weight"),
                    vec![fine_cfg.output_vocab_size, h],
                    s + i as u64,
                    0.15,
                );
            }
        }

        let views: Vec<(String, TensorView<'_>)> = raw
            .iter()
            .map(|(k, (shape, bytes))| {
                (
                    k.clone(),
                    TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, &None).unwrap();
        let cfg = BarkConfig {
            semantic_config: sem_cfg,
            coarse_acoustics_config: coarse_cfg,
            fine_acoustics_config: fine_cfg,
            codec_config: None,
        };
        (bytes, cfg)
    }

    #[test]
    fn test_bark_config_aliases_parse() {
        let json = r#"{
            "semantic_config": {
                "block_size": 1024, "input_vocab_size": 129600, "output_vocab_size": 10048,
                "num_layers": 12, "num_heads": 12, "hidden_size": 768, "bias": false
            },
            "coarse_acoustics_config": {
                "block_size": 1024, "input_vocab_size": 12096, "vocab_size": 12096,
                "num_hidden_layers": 12, "num_attention_heads": 12, "hidden_size": 768
            },
            "fine_acoustics_config": {
                "block_size": 1024, "input_vocab_size": 1056, "output_vocab_size": 1056,
                "num_layers": 12, "num_heads": 12, "hidden_size": 768, "bias": true,
                "n_codes_total": 8, "n_codes_given": 1
            },
            "codec_config": {
                "sample_rate": 24000, "ratio": [8, 5, 4, 2], "causal": true, "hidden_size": 128
            }
        }"#;
        let parsed: BarkConfig = serde_json::from_str(json).expect("parse bark config");
        assert_eq!(parsed.semantic_config.num_layers, 12);
        assert_eq!(parsed.coarse_acoustics_config.num_layers, 12);
        assert_eq!(parsed.coarse_acoustics_config.output_vocab_size, 12096);
        assert!(parsed.fine_acoustics_config.bias);
        let codec = parsed.codec_config.expect("codec_config");
        assert_eq!(codec.sampling_rate, 24000);
        assert_eq!(codec.upsampling_ratios, vec![8, 5, 4, 2]);
        assert!(codec.use_causal_conv);
    }

    #[test]
    fn test_bark_kv_cache_matches_full_prefill() {
        let (bytes, cfg) = build_synthetic_bark_safetensors(true);
        let model = BarkModel::from_safetensors_bytes(&bytes, cfg, None).expect("load bark");

        let seq = [3usize, 7, 11, 2, 19, 5, 13];
        let (full_logits, _) = model.semantic.prefill_tokens(&seq, 32).expect("full");

        let (mut step_logits, mut cache) =
            model.semantic.prefill_tokens(&seq[..4], 32).expect("prefix");
        for &tok in &seq[4..] {
            step_logits = model.semantic.decode_step(tok, &mut cache).expect("step");
        }

        assert_eq!(full_logits.len(), step_logits.len());
        let max_diff = full_logits
            .iter()
            .zip(step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "KV-cache decode diverged from full prefill: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_bark_tied_fine_heads_and_full_3stage_pipeline() {
        let (bytes, cfg) = build_synthetic_bark_safetensors(true);
        let model = BarkModel::from_safetensors_bytes(&bytes, cfg, None).expect("load bark");
        assert_eq!(model.fine.lm_heads.len(), 7);

        let gen_cfg = BarkGenerateConfig {
            semantic_temp: 0.7,
            coarse_temp: 0.7,
            fine_temp: 0.5,
            min_semantic_tokens: 4,
            max_duration_secs: 0.2,
            max_coarse_history: 12,
            sliding_window_len: 8,
            ..Default::default()
        };

        let text_toks = model.encode_text_tokens("Hello Klearu! [laughter]").unwrap();
        let sem = model
            .generate_semantic_from_tokens(&text_toks, &gen_cfg, None)
            .expect("stage 1 semantic");
        assert!(!sem.is_empty());

        let (coarse, n_frames) = model
            .generate_coarse(&sem, &gen_cfg, None)
            .expect("stage 2 coarse");
        assert_eq!(coarse.len(), 2 * n_frames);
        assert!(n_frames >= 1);

        let fine = model
            .generate_fine(&coarse, n_frames, &gen_cfg, None)
            .expect("stage 3 fine");
        assert_eq!(fine.len(), 8 * n_frames);
        // Coarse codebooks 0 and 1 must be preserved intact in fine output.
        assert_eq!(&fine[..2 * n_frames], &coarse[..]);
        // Fine codebooks 2..8 must be valid indices in `0..output_vocab_size`.
        for &c in &fine[2 * n_frames..] {
            assert!((c as usize) < model.fine.config.output_vocab_size);
        }
    }

    #[test]
    fn test_bark_cooperative_abort() {
        let (bytes, cfg) = build_synthetic_bark_safetensors(false);
        let model = BarkModel::from_safetensors_bytes(&bytes, cfg, None).expect("load bark");
        let abort = AtomicBool::new(true);
        let gen_cfg = BarkGenerateConfig::default();
        let err = model
            .generate_semantic_from_tokens(&[1, 2, 3], &gen_cfg, Some(&abort))
            .unwrap_err();
        assert!(matches!(err, AudioError::Cancelled));
    }

    #[test]
    fn test_normalize_bark_prompt_preserves_expressive_tags() {
        let s = normalize_bark_prompt("  **Hello**, Klearu!\n\t[laughter] ♪ la la ♪  ");
        assert_eq!(s, "Hello, Klearu! [laughter] ♪ la la ♪");
    }

    #[test]
    fn test_bark_end_to_end_with_bundled_encodec_rvq8() {
        // Build a synthetic Bark + bundled `codec_model.*` EnCodec-24kHz safetensors blob
        // and verify the full 4-stage pipeline: text -> semantic -> coarse -> fine -> 24 kHz PCM!
        let (bark_bytes, mut cfg) = build_synthetic_bark_safetensors(true);
        let st_bark = SafeTensors::deserialize(&bark_bytes).unwrap();
        let mut raw: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        for name in st_bark.names() {
            let view = st_bark.tensor(name).unwrap();
            raw.insert(
                name.clone(),
                (view.shape().to_vec(), view.data().to_vec()),
            );
        }

        // Tiny valid EnCodec config (single ratio [4], num_filters=4, hidden_size=8, 8 codebooks × 16)
        let codec_cfg = EncodecConfig {
            audio_channels: 1,
            sampling_rate: 24_000,
            hidden_size: 8,
            codebook_dim: 8,
            codebook_size: 16,
            num_filters: 4,
            num_residual_layers: 1,
            upsampling_ratios: vec![4],
            kernel_size: 3,
            last_kernel_size: 3,
            residual_kernel_size: 3,
            dilation_growth_rate: 2,
            compress: 2,
            num_lstm_layers: 1,
            pad_mode: "reflect".to_string(),
            norm_type: "weight_norm".to_string(),
            use_causal_conv: true,
            trim_right_ratio: 1.0,
            normalize: false,
            target_bandwidths: vec![1.5, 6.0],
        };
        let p = "codec_model";
        let mut s = 9000u64;
        let add_conv = |raw: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
                        seed: &mut u64,
                        name: String,
                        c_out: usize,
                        c_in: usize,
                        k: usize| {
            insert_f32(raw, format!("{name}.conv.weight"), vec![c_out, c_in, k], *seed, 0.15);
            insert_f32(raw, format!("{name}.conv.bias"), vec![c_out], *seed + 1, 0.02);
            *seed += 2;
        };
        // Encoder: 0=stem, 1=resnet(4->2->4), 2=ELU, 3=down(4->8, k=8), 4=lstm(8), 5=ELU, 6=head(8->8)
        add_conv(&mut raw, &mut s, format!("{p}.encoder.layers.0"), 4, 1, 3);
        add_conv(&mut raw, &mut s, format!("{p}.encoder.layers.1.block.1"), 2, 4, 3);
        add_conv(&mut raw, &mut s, format!("{p}.encoder.layers.1.block.3"), 4, 2, 1);
        add_conv(&mut raw, &mut s, format!("{p}.encoder.layers.3"), 8, 4, 8);
        insert_f32(&mut raw, format!("{p}.encoder.layers.4.lstm.weight_ih_l0"), vec![32, 8], s, 0.1);
        insert_f32(&mut raw, format!("{p}.encoder.layers.4.lstm.weight_hh_l0"), vec![32, 8], s + 1, 0.1);
        insert_f32(&mut raw, format!("{p}.encoder.layers.4.lstm.bias_ih_l0"), vec![32], s + 2, 0.01);
        insert_f32(&mut raw, format!("{p}.encoder.layers.4.lstm.bias_hh_l0"), vec![32], s + 3, 0.01);
        s += 4;
        add_conv(&mut raw, &mut s, format!("{p}.encoder.layers.6"), 8, 8, 3);

        // Decoder: 0=stem(8->8), 1=lstm(8), 2=ELU, 3=up(8->4, k=8), 4=resnet(4->2->4), 5=ELU, 6=head(4->1)
        add_conv(&mut raw, &mut s, format!("{p}.decoder.layers.0"), 8, 8, 3);
        insert_f32(&mut raw, format!("{p}.decoder.layers.1.lstm.weight_ih_l0"), vec![32, 8], s, 0.1);
        insert_f32(&mut raw, format!("{p}.decoder.layers.1.lstm.weight_hh_l0"), vec![32, 8], s + 1, 0.1);
        insert_f32(&mut raw, format!("{p}.decoder.layers.1.lstm.bias_ih_l0"), vec![32], s + 2, 0.01);
        insert_f32(&mut raw, format!("{p}.decoder.layers.1.lstm.bias_hh_l0"), vec![32], s + 3, 0.01);
        s += 4;
        // ConvTranspose1d weight layout: [c_in, c_out, kernel]
        insert_f32(&mut raw, format!("{p}.decoder.layers.3.conv.weight"), vec![8, 4, 8], s, 0.15);
        insert_f32(&mut raw, format!("{p}.decoder.layers.3.conv.bias"), vec![4], s + 1, 0.02);
        s += 2;
        add_conv(&mut raw, &mut s, format!("{p}.decoder.layers.4.block.1"), 2, 4, 3);
        add_conv(&mut raw, &mut s, format!("{p}.decoder.layers.4.block.3"), 4, 2, 1);
        add_conv(&mut raw, &mut s, format!("{p}.decoder.layers.6"), 1, 4, 3);

        // 8 RVQ codebooks × [16, 8]
        for q in 0..8 {
            insert_f32(
                &mut raw,
                format!("{p}.quantizer.layers.{q}.codebook.embed"),
                vec![16, 8],
                s + q as u64,
                0.3,
            );
        }

        let views: Vec<(String, TensorView<'_>)> = raw
            .iter()
            .map(|(k, (shape, bytes))| {
                (
                    k.clone(),
                    TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let combined_bytes = safetensors::serialize(views, &None).unwrap();
        cfg.codec_config = Some(codec_cfg);

        let model = BarkModel::from_safetensors_bytes(&combined_bytes, cfg, None)
            .expect("load Bark with bundled EnCodec");
        assert!(model.has_bundled_codec());

        let gen_cfg = BarkGenerateConfig {
            min_semantic_tokens: 4,
            max_duration_secs: 0.15,
            max_coarse_history: 12,
            sliding_window_len: 8,
            ..Default::default()
        };
        let out = model
            .generate_audio_with_stats("Hello from Klearu!", &gen_cfg, None, None)
            .expect("4-stage Bark + EnCodec RVQ-8 synthesis");
        assert_eq!(out.audio.sample_rate, 24_000);
        assert_eq!(out.audio.channels, 1);
        assert!(out.coarse_frames >= 1);
        assert_eq!(out.audio.samples.len(), out.coarse_frames * 4);
        assert!(out.audio.samples.iter().all(|v| v.is_finite()));

        // Also test loading the EXACT same Bark + bundled EnCodec weights from `pytorch_model.bin`
        // (ZIP_STORED + Pickle protocol 2) and synthesizing with a `.npy` BarkVoicePreset!
        let st_all = SafeTensors::deserialize(&combined_bytes).unwrap();
        let pt_entries: Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)> = st_all
            .names()
            .into_iter()
            .map(|name| {
                let v = st_all.tensor(name).unwrap();
                (
                    name.clone(),
                    TensorDtype::F32,
                    v.shape().to_vec(),
                    v.data().to_vec(),
                )
            })
            .collect();
        let pt_refs: Vec<(&str, TensorDtype, Vec<usize>, Vec<u8>)> = pt_entries
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
            .collect();
        let pt_bytes = build_synthetic_pytorch_bin(&pt_refs);

        let pt_model = BarkModel::from_pytorch_bytes(&pt_bytes, model.config.clone(), None)
            .expect("load Bark + bundled EnCodec from pytorch_model.bin");
        assert!(pt_model.has_bundled_codec());

        // Synthetic `.npy` speaker voice preset (matching HF speaker_embeddings/v2/*.npy)
        let sem_npy = build_npy_i64(&[1, 2, 3, 4, 5, 6], &[6]);
        let coarse_npy = build_npy_i64(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], &[2, 6]);
        let fine_vals: Vec<i64> = (0..8 * 6).map(|i| (i % 16) as i64).collect();
        let fine_npy = build_npy_i64(&fine_vals, &[8, 6]);
        let preset =
            BarkVoicePreset::from_npy_bytes("v2/en_speaker_6", &sem_npy, &coarse_npy, &fine_npy)
                .expect("parse synthetic .npy voice preset");

        let out_pt = pt_model
            .generate_audio_with_preset(
                "Hello from Klearu!",
                Some(&preset),
                &gen_cfg,
                None,
                None,
            )
            .expect("4-stage Bark pytorch_model.bin + voice preset synthesis");
        assert_eq!(out_pt.audio.sample_rate, 24_000);
        assert_eq!(out_pt.voice_preset.as_deref(), Some("v2/en_speaker_6"));
        assert!(out_pt.coarse_frames >= 1);
        assert!(out_pt.audio.samples.iter().all(|v| v.is_finite()));

        // Multi-sentence chunked streaming synthesis should emit each chunk progressively
        // as soon as it finishes decoding, and produce the full combined clip at the end.
        let mut progress_log: Vec<(usize, usize)> = Vec::new();
        let mut streamed_chunks: Vec<(usize, usize, usize)> = Vec::new();
        let long_prompt = "Hello from Klearu! This is the second sentence in a longer reply. And here is a third sentence with [laughter] inside.";
        let chunked_cfg = BarkGenerateConfig {
            min_semantic_tokens: 4,
            max_duration_secs: 60.0,
            max_coarse_history: 12,
            sliding_window_len: 8,
            ..Default::default()
        };
        let out_chunked = pt_model
            .generate_audio_chunked_streaming(
                long_prompt,
                Some(&preset),
                &chunked_cfg,
                None,
                None,
                55,
                50,
                |idx, total, _txt| progress_log.push((idx, total)),
                |idx, total, buf| streamed_chunks.push((idx, total, buf.samples.len())),
            )
            .expect("chunked streaming Bark synthesis");
        assert!(out_chunked.chunks >= 2, "expected >=2 chunks, got {}", out_chunked.chunks);
        assert_eq!(progress_log.len(), out_chunked.chunks);
        assert_eq!(streamed_chunks.len(), out_chunked.chunks);
        for (i, &(idx, total, nsamp)) in streamed_chunks.iter().enumerate() {
            assert_eq!(idx, i + 1);
            assert_eq!(total, out_chunked.chunks);
            assert!(nsamp > 0);
        }
        assert!(out_chunked.audio.samples.len() > out_pt.audio.samples.len());
        assert!(out_chunked.audio.samples.iter().all(|v| v.is_finite()));

        // Verify Metal / CUDA / HIP BF16 GPU backend matches CPU FP32 logits closely across
        // causal prefill, multi-step KV-cache decode, and bidirectional fine model!
        #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
        {
            if let (Some(gpu_sem), Some(gpu_fine)) = (
                pt_model.semantic.gpu_backend(),
                pt_model.fine.gpu_backend(),
            ) {
                let h = pt_model.semantic.config.hidden_size;
                let seq_len = 6usize;
                let mut x_prefill = vec![0.0f32; seq_len * h];
                for t in 0..seq_len {
                    pt_model
                        .semantic
                        .input_embeds
                        .add_row(t + 1, &mut x_prefill[t * h..(t + 1) * h]);
                    for d in 0..h {
                        x_prefill[t * h + d] += pt_model.semantic.position_embeds[t * h + d];
                    }
                }
                let (cpu_logits0, mut cpu_cache) = pt_model
                    .semantic
                    .prefill_embeds_cpu_with_pos(x_prefill.clone(), seq_len, 16)
                    .expect("cpu prefill");
                let (gpu_logits0, mut gpu_cache) = gpu_sem
                    .prefill_embeds(&x_prefill, seq_len, 16)
                    .expect("gpu prefill");
                assert_eq!(cpu_logits0.len(), gpu_logits0.len());
                let max_diff0 = cpu_logits0
                    .iter()
                    .zip(gpu_logits0.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff0 < 0.08,
                    "GPU vs CPU prefill logit max diff too large: {max_diff0}"
                );

                // Multi-step KV-cache decode parity check (3 consecutive steps).
                for step in 0..3usize {
                    let tok = (step + 2) % pt_model.semantic.config.input_vocab_size;
                    let pos = cpu_cache.len();
                    let mut x_tok = vec![0.0f32; h];
                    pt_model.semantic.input_embeds.add_row(tok, &mut x_tok);
                    for d in 0..h {
                        x_tok[d] += pt_model.semantic.position_embeds[pos * h + d];
                    }
                    let cpu_step = pt_model
                        .semantic
                        .decode_step(tok, &mut cpu_cache)
                        .expect("cpu decode");
                    let gpu_step = gpu_sem
                        .decode_step(&x_tok, &mut gpu_cache)
                        .expect("gpu decode");
                    let max_step_diff = cpu_step
                        .iter()
                        .zip(gpu_step.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_step_diff < 0.08,
                        "GPU vs CPU decode step {step} logit max diff too large: {max_step_diff}"
                    );
                }

                // Bidirectional Fine model parity check.
                let fine_h = pt_model.fine.config.hidden_size;
                let fine_seq = 8usize;
                let mut fine_x = vec![0.0f32; fine_seq * fine_h];
                for t in 0..fine_seq {
                    for d in 0..fine_h {
                        fine_x[t * fine_h + d] =
                            ((t * 7 + d * 3) as f32 * 0.13).sin() * 0.25;
                    }
                }
                let cpu_fine = pt_model
                    .fine
                    .forward_embeds_cpu(fine_x.clone(), fine_seq, 0)
                    .expect("cpu fine");
                let gpu_fine_logits = gpu_fine
                    .forward_embeds(&fine_x, fine_seq, 0)
                    .expect("gpu fine");
                assert_eq!(cpu_fine.len(), gpu_fine_logits.len());
                let max_fine_diff = cpu_fine
                    .iter()
                    .zip(gpu_fine_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_fine_diff < 0.08,
                    "GPU vs CPU fine logit max diff too large: {max_fine_diff}"
                );
            }
        }
    }

    #[test]
    fn test_split_bark_chunks_preserves_sentences_abbrevs_and_tags() {
        // Short text stays in a single chunk.
        let short = split_bark_chunks("Hello, Klearu! Ready to explore.", 200);
        assert_eq!(short, vec!["Hello, Klearu! Ready to explore.".to_string()]);

        // Preserves decimals, abbreviations, and Bark expressive tags without splitting inside them.
        let text = "Dr. Smith measured 3.14 seconds in V4.1 mode. [laughter] It sounded super smooth! Next we test ♪ a little melody ♪ and another full sentence to force chunking cleanly across boundaries.";
        let chunks = split_bark_chunks(text, 90);
        assert!(chunks.len() >= 2, "expected multiple chunks: {chunks:?}");
        for c in &chunks {
            assert!(c.chars().count() <= 90, "chunk exceeded max_chars: {c}");
            assert!(!c.contains("Dr.\n"), "abbrevs must not break");
        }
        let rejoined = chunks.join(" ");
        assert!(rejoined.contains("Dr. Smith measured 3.14 seconds in V4.1 mode."));
        assert!(rejoined.contains("[laughter]"));
        assert!(rejoined.contains("♪ a little melody ♪"));

        // Overlong single run-on sentence splits gracefully on commas / spaces.
        let runon = "First clause about acoustic manifolds, second clause about harmonic resonance, third clause about neural synthesis, fourth clause about natural prosody and clarity.";
        let runon_chunks = split_bark_chunks(runon, 75);
        assert!(runon_chunks.len() >= 2);
        for c in &runon_chunks {
            assert!(c.chars().count() <= 75, "runon chunk too long: {c}");
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
    #[test]
    fn test_bark_real_scale_gpu_parity() {
        // Test EXACT real Suno Bark-small geometry:
        // 12 layers, hidden_size = 768, num_heads = 12, head_dim = 64, seq_len = 257,
        // max_seq = 1024, output_vocab = 10048, bias = false (semantic/coarse) AND bias = true (fine, seq_len = 1024).
        let h = 768usize;
        let nh = 12usize;
        let hd = h / nh;
        let nl = 12usize;
        let out_v = 10048usize;
        let block = 1024usize;
        let mut rng = SplitMix64::new(0xBA4C_7680);
        fn rv(r: &mut SplitMix64, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| (r.next_f32() * 2.0 - 1.0) * scale).collect()
        }
        let make_block = |with_bias: bool, rng_scale: f32, r: &mut SplitMix64| -> BarkBlock {
            let ln1_w: Vec<f32> = (0..h).map(|_| 1.0 + (r.next_f32() - 0.5) * 0.2).collect();
            let ln2_w: Vec<f32> = (0..h).map(|_| 1.0 + (r.next_f32() - 0.5) * 0.2).collect();
            BarkBlock {
                num_heads: nh,
                head_dim: hd,
                hidden_size: h,
                ln_1: BarkLayerNorm {
                    weight: ln1_w,
                    bias: with_bias.then(|| rv(r, h, 0.05)),
                    eps: 1e-5,
                },
                att_proj: BarkLinear::new(
                    3 * h,
                    h,
                    rv(r, 3 * h * h, rng_scale),
                    with_bias.then(|| rv(r, 3 * h, 0.02)),
                )
                .unwrap(),
                out_proj: BarkLinear::new(
                    h,
                    h,
                    rv(r, h * h, rng_scale),
                    with_bias.then(|| rv(r, h, 0.02)),
                )
                .unwrap(),
                ln_2: BarkLayerNorm {
                    weight: ln2_w,
                    bias: with_bias.then(|| rv(r, h, 0.05)),
                    eps: 1e-5,
                },
                mlp_in: BarkLinear::new(
                    4 * h,
                    h,
                    rv(r, 4 * h * h, rng_scale),
                    with_bias.then(|| rv(r, 4 * h, 0.02)),
                )
                .unwrap(),
                mlp_out: BarkLinear::new(
                    h,
                    4 * h,
                    rv(r, h * 4 * h, rng_scale),
                    with_bias.then(|| rv(r, h, 0.02)),
                )
                .unwrap(),
            }
        };

        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            layers.push(make_block(false, 0.02, &mut rng));
        }
        let sem_cfg = BarkSubModelConfig {
            block_size: block,
            input_vocab_size: 64,
            output_vocab_size: out_v,
            num_layers: nl,
            num_heads: nh,
            hidden_size: h,
            bias: false,
            layer_norm_epsilon: 1e-5,
            n_codes_total: 8,
            n_codes_given: 1,
        };
        let causal = BarkCausalModel {
            config: sem_cfg,
            input_embeds: BarkEmbedding::from_f32(64, h, rv(&mut rng, 64 * h, 0.1)).unwrap(),
            position_embeds: rv(&mut rng, block * h, 0.05),
            layers,
            ln_final: BarkLayerNorm {
                weight: vec![1.0; h],
                bias: None,
                eps: 1e-5,
            },
            lm_head: BarkLinear::new(out_v, h, rv(&mut rng, out_v * h, 0.02), None).unwrap(),
            gpu: Arc::new(OnceLock::new()),
        };

        let gpu = causal.gpu_backend().expect("Metal GPU must initialize");
        let seq_len = 257usize;
        let mut x = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            causal.input_embeds.add_row(t % 64, &mut x[t * h..(t + 1) * h]);
            for d in 0..h {
                x[t * h + d] += causal.position_embeds[t * h + d];
            }
        }
        let (cpu_l0, mut cpu_cache) = causal
            .prefill_embeds_cpu_with_pos(x.clone(), seq_len, 1024)
            .unwrap();
        let (gpu_l0, mut gpu_cache) = gpu.prefill_embeds(&x, seq_len, 1024).unwrap();
        let max_d0 = cpu_l0
            .iter()
            .zip(gpu_l0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cpu_nan = cpu_l0.iter().filter(|v| !v.is_finite()).count();
        let gpu_nan = gpu_l0.iter().filter(|v| !v.is_finite()).count();
        eprintln!(
            "REAL-SCALE PREFILL (12L x 768, seq=257, vocab=10048): max_diff={max_d0:.5}, cpu_nan={cpu_nan}, gpu_nan={gpu_nan}, cpu[0..4]={:?}, gpu[0..4]={:?}",
            &cpu_l0[..4],
            &gpu_l0[..4]
        );
        assert_eq!(gpu_nan, 0, "GPU prefill produced NaNs!");
        assert!(max_d0 < 0.15, "GPU prefill diverged: max_diff={max_d0}");

        for step in 0..10usize {
            let tok = (step * 7 + 3) % 64;
            let pos = cpu_cache.len();
            let mut xt = vec![0.0f32; h];
            causal.input_embeds.add_row(tok, &mut xt);
            for d in 0..h {
                xt[d] += causal.position_embeds[pos * h + d];
            }
            let cl = causal.decode_step(tok, &mut cpu_cache).unwrap();
            let gl = gpu.decode_step(&xt, &mut gpu_cache).unwrap();
            let md = cl
                .iter()
                .zip(gl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let gn = gl.iter().filter(|v| !v.is_finite()).count();
            eprintln!("REAL-SCALE DECODE step {step} (pos={pos}): max_diff={md:.5}, gpu_nan={gn}");
            assert_eq!(gn, 0);
            assert!(md < 0.15, "GPU decode step {step} diverged: max_diff={md}");
        }

        // Also test Fine bidirectional model at REAL seq_len=1024, 12L x 768, bias=true!
        let mut fine_layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            fine_layers.push(make_block(true, 0.02, &mut rng));
        }
        let fine_cfg = BarkSubModelConfig {
            block_size: block,
            input_vocab_size: 1056,
            output_vocab_size: 1056,
            num_layers: nl,
            num_heads: nh,
            hidden_size: h,
            bias: true,
            layer_norm_epsilon: 1e-5,
            n_codes_total: 8,
            n_codes_given: 1,
        };
        let fine = BarkFineModel {
            config: fine_cfg,
            input_embeds_layers: vec![],
            position_embeds: vec![],
            layers: fine_layers,
            ln_final: BarkLayerNorm {
                weight: vec![1.0; h],
                bias: Some(vec![0.0; h]),
                eps: 1e-5,
            },
            lm_heads: vec![BarkLinear::new(1056, h, rv(&mut rng, 1056 * h, 0.02), None).unwrap()],
            gpu: Arc::new(OnceLock::new()),
        };
        let gpu_f = fine.gpu_backend().expect("GPU fine init");
        let fx = rv(&mut rng, 256 * h, 0.15);
        let cf = fine.forward_embeds_cpu(fx.clone(), 256, 0).unwrap();
        let gf = gpu_f.forward_embeds(&fx, 256, 0).unwrap();
        let mdf = cf
            .iter()
            .zip(gf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let gnf = gf.iter().filter(|v| !v.is_finite()).count();
        eprintln!("REAL-SCALE FINE (12L x 768, seq=256, vocab=1056): max_diff={mdf:.5}, gpu_nan={gnf}");
        assert_eq!(gnf, 0);
        assert!(mdf < 0.15, "GPU fine diverged: max_diff={mdf}");

        // PROBE 1: Extreme activation probes across Metal/CUDA/HIP BF16 kernels
        // (regression test for Metal fast-math tanh overflow at v >= 10.5 in gelu_bf16).
        let dev = crate::bark_gpu::shared_gpu_device().expect("gpu device");
        let probe_in = vec![
            -200.0f32, -100.0, -50.0, -15.0, -11.0, -10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, 11.0,
            15.0, 50.0, 100.0, 200.0,
        ];
        let gelu_buf = dev.upload_f32_as_bf16(&probe_in).unwrap();
        dev.gelu_bf16(&gelu_buf, probe_in.len()).unwrap();
        let gelu_out = dev.download_bf16_as_f32(&gelu_buf, probe_in.len()).unwrap();
        for (&inp, &out) in probe_in.iter().zip(gelu_out.iter()) {
            let expected = gelu_exact(inp);
            assert!(
                out.is_finite() && (out - expected).abs() <= expected.abs() * 0.02 + 0.02,
                "gelu_bf16 broken at v={inp}: got {out}, expected {expected}"
            );
        }

        let silu_buf = dev.upload_f32_as_bf16(&probe_in).unwrap();
        dev.silu_bf16(&silu_buf, probe_in.len()).unwrap();
        let silu_out = dev.download_bf16_as_f32(&silu_buf, probe_in.len()).unwrap();
        for (&inp, &out) in probe_in.iter().zip(silu_out.iter()) {
            let sig = if inp >= 0.0 {
                1.0 / (1.0 + (-inp).exp())
            } else {
                let e = inp.exp();
                e / (1.0 + e)
            };
            let expected = inp * sig;
            assert!(
                out.is_finite() && (out - expected).abs() <= expected.abs() * 0.02 + 0.02,
                "silu_bf16 broken at v={inp}: got {out}, expected {expected}"
            );
        }

        let qgelu_buf = dev.upload_f32_as_bf16(&probe_in).unwrap();
        dev.quick_gelu_bf16(&qgelu_buf, probe_in.len()).unwrap();
        let qgelu_out = dev.download_bf16_as_f32(&qgelu_buf, probe_in.len()).unwrap();
        for (&inp, &out) in probe_in.iter().zip(qgelu_out.iter()) {
            let z = 1.702 * inp;
            let sig = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            let expected = inp * sig;
            assert!(
                out.is_finite() && (out - expected).abs() <= expected.abs() * 0.02 + 0.02,
                "quick_gelu_bf16 broken at v={inp}: got {out}, expected {expected}"
            );
        }

        // PROBE 2: High-magnitude Bark MLP activations (where mlp_in exceeds v = +20..+40,
        // matching real pretrained Suno Bark weights where unguarded Metal gelu_bf16 emitted NaN).
        let hot_layers: Vec<BarkBlock> = (0..4)
            .map(|_| {
                let mut blk = make_block(true, 0.05, &mut rng);
                // Push MLP input bias & scale into the |v| > 15 regime directly!
                if let Some(ref mut b) = blk.mlp_in.bias {
                    for (idx, v) in b.iter_mut().enumerate() {
                        *v = if idx % 3 == 0 { 24.0 } else if idx % 3 == 1 { -24.0 } else { 0.5 };
                    }
                }
                for w in &mut blk.mlp_out.weight {
                    *w *= 0.1;
                }
                blk
            })
            .collect();
        let hot_causal = BarkCausalModel {
            config: BarkSubModelConfig {
                block_size: 256,
                input_vocab_size: 64,
                output_vocab_size: 256,
                num_layers: 4,
                num_heads: nh,
                hidden_size: h,
                bias: true,
                layer_norm_epsilon: 1e-5,
                n_codes_total: 8,
                n_codes_given: 1,
            },
            input_embeds: BarkEmbedding::from_f32(64, h, rv(&mut rng, 64 * h, 0.25)).unwrap(),
            position_embeds: rv(&mut rng, 256 * h, 0.1),
            layers: hot_layers,
            ln_final: BarkLayerNorm {
                weight: vec![1.0; h],
                bias: Some(vec![0.0; h]),
                eps: 1e-5,
            },
            lm_head: BarkLinear::new(256, h, rv(&mut rng, 256 * h, 0.04), None).unwrap(),
            gpu: Arc::new(OnceLock::new()),
        };
        let hot_gpu = hot_causal.gpu_backend().expect("hot GPU init");
        let hot_seq = 32usize;
        let hot_x = rv(&mut rng, hot_seq * h, 0.35);
        let (hot_cpu_l, mut hot_cpu_c) = hot_causal
            .prefill_embeds_cpu_with_pos(hot_x.clone(), hot_seq, 64)
            .unwrap();
        let (hot_gpu_l, mut hot_gpu_c) = hot_gpu.prefill_embeds(&hot_x, hot_seq, 64).unwrap();
        assert!(
            hot_gpu_l.iter().all(|v| v.is_finite()),
            "High-magnitude Bark GPU prefill emitted non-finite logits!"
        );
        let hot_diff = hot_cpu_l
            .iter()
            .zip(hot_gpu_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            hot_diff < 0.25,
            "High-magnitude Bark GPU prefill diverged from CPU: max_diff={hot_diff}"
        );
        // Verify decode step under the same |v| > 20 MLP regime
        let mut hot_step_x = vec![0.0f32; h];
        hot_causal.input_embeds.add_row(5, &mut hot_step_x);
        for d in 0..h {
            hot_step_x[d] += hot_causal.position_embeds[hot_seq * h + d];
        }
        let hot_cpu_dec = hot_causal.decode_step(5, &mut hot_cpu_c).unwrap();
        let hot_gpu_dec = hot_gpu.decode_step(&hot_step_x, &mut hot_gpu_c).unwrap();
        assert!(
            hot_gpu_dec.iter().all(|v| v.is_finite()),
            "High-magnitude Bark GPU decode emitted non-finite logits!"
        );
        let hot_dec_diff = hot_cpu_dec
            .iter()
            .zip(hot_gpu_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            hot_dec_diff < 0.25,
            "High-magnitude Bark GPU decode diverged from CPU: max_diff={hot_dec_diff}"
        );
    }
}
