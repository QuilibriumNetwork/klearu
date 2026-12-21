//! Prompt encoding for Krea 2: the Qwen-Image chat template run through
//! Qwen3-VL-4B's language model, tapping 12 intermediate hidden states.
//!
//! The reference tokenizes `[prefix | prompt | PAD... | suffix]` to a fixed
//! length, masks the padding, and counts positions over real tokens only
//! (`cumsum(mask) - 1`), so the suffix's rotary phase continues straight on
//! from the prompt. That makes the padding invisible: dropping it, as done
//! here, gives the same hidden states for every real token, and the
//! transformer masks padded text tokens as attention keys anyway. The 34
//! system-prefix tokens are encoded (they condition everything after them)
//! and then discarded.
//!
//! The decoder layers are HiDream's (`hidream::gpu::GpuDecoderLayer`) — the
//! same Qwen3-VL architecture at a different size. Text-only positions are
//! equal on all three mRoPE axes, which collapses mRoPE to plain RoPE.

use crate::hidream::config::{RopeScaling, TextConfig};
use crate::weight::loader::ComponentTensors;
use crate::{DiffusionError, Result};

/// Built-in Qwen3-VL-4B language model hyperparameters used by Krea 2 when
/// loading a standalone single-file `.safetensors`/`.gguf` text encoder or an
/// all-in-one bundled checkpoint without a companion `config.json`.
pub fn qwen3_vl_4b_config() -> TextConfig {
    TextConfig {
        hidden_size: 2560,
        num_hidden_layers: 36,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        intermediate_size: 9728,
        vocab_size: 151936,
        rms_norm_eps: 1e-6,
        rope_theta: 5_000_000.0,
        attention_bias: false,
        rope_scaling: Some(RopeScaling {
            mrope_section: Some(vec![24, 20, 20]),
            rope_type: Some("default".to_string()),
        }),
        max_position_embeddings: 262_144,
    }
}

/// Prefixes under which Qwen3-VL-4B text encoder weights can live (standalone
/// HF / ComfyUI files or embedded inside an all-in-one bundled checkpoint).
const QWEN3_TEXT_PREFIXES: [&str; 14] = [
    "text_encoder.model.language_model.",
    "text_encoder.language_model.",
    "text_encoder.model.",
    "text_encoder.",
    "cond_stage_model.qwen3_vl.model.",
    "cond_stage_model.qwen3_vl.",
    "cond_stage_model.transformer.model.",
    "cond_stage_model.transformer.",
    "cond_stage_model.model.",
    "cond_stage_model.",
    "model.language_model.",
    "language_model.",
    "model.",
    "",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextLayout {
    Hf(&'static str),
    Gguf(&'static str),
}

fn detect_qwen3_text(comp: &ComponentTensors) -> Option<TextLayout> {
    for prefix in QWEN3_TEXT_PREFIXES {
        if comp.has(&format!("{prefix}embed_tokens.weight"))
            && comp.has(&format!("{prefix}layers.0.self_attn.q_proj.weight"))
        {
            return Some(TextLayout::Hf(prefix));
        }
        if comp.has(&format!("{prefix}token_embd.weight"))
            && comp.has(&format!("{prefix}blk.0.attn_q.weight"))
        {
            return Some(TextLayout::Gguf(prefix));
        }
    }
    None
}

/// True when `comp` contains a Qwen3-VL language model (HF safetensors or
/// llama.cpp GGUF naming, standalone or embedded inside a bundled checkpoint).
pub fn has_qwen3_text(comp: &ComponentTensors) -> bool {
    detect_qwen3_text(comp).is_some()
}

/// Map one llama.cpp GGUF Qwen3 tensor name (`token_embd.weight`, `blk.{i}.*`)
/// to canonical unprefixed HF naming (`embed_tokens.weight`, `layers.{i}.*`).
pub fn gguf_qwen3_to_hf(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("token_embd.") {
        return format!("embed_tokens.{rest}");
    }
    if let Some(rest) = name.strip_prefix("output_norm.") {
        return format!("norm.{rest}");
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            const MAP: [(&str, &str); 11] = [
                ("attn_norm.", "input_layernorm."),
                ("ffn_norm.", "post_attention_layernorm."),
                ("attn_q.", "self_attn.q_proj."),
                ("attn_k.", "self_attn.k_proj."),
                ("attn_v.", "self_attn.v_proj."),
                ("attn_output.", "self_attn.o_proj."),
                ("attn_q_norm.", "self_attn.q_norm."),
                ("attn_k_norm.", "self_attn.k_norm."),
                ("ffn_gate.", "mlp.gate_proj."),
                ("ffn_up.", "mlp.up_proj."),
                ("ffn_down.", "mlp.down_proj."),
            ];
            for (old, new) in MAP {
                if let Some(suffix) = tail.strip_prefix(old) {
                    return format!("layers.{idx}.{new}{suffix}");
                }
            }
        }
    }
    name.to_string()
}

/// Strip any bundled/HF prefix and translate llama.cpp GGUF Qwen3 keys into
/// unprefixed canonical HF names (`embed_tokens.weight`, `layers.{i}.*`).
pub fn canonicalize_qwen3_text(comp: &mut ComponentTensors) -> bool {
    let Some(layout) = detect_qwen3_text(comp) else {
        return false;
    };
    let (prefix, is_gguf) = match layout {
        TextLayout::Hf(p) => (p, false),
        TextLayout::Gguf(p) => (p, true),
    };
    if prefix.is_empty() && !is_gguf {
        return true;
    }
    let old = std::mem::take(&mut comp.tensors);
    comp.tensors = old
        .into_iter()
        .filter_map(|(name, r)| {
            let key = name.strip_prefix(prefix)?;
            let mapped = if is_gguf {
                gguf_qwen3_to_hf(key)
            } else {
                key.to_string()
            };
            Some((mapped, r))
        })
        .collect();
    true
}

/// System prompt and user-turn opener, prepended to every prompt.
pub const PROMPT_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
/// Closes the user turn and opens the assistant's.
pub const PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
/// Tokens in [`PROMPT_PREFIX`], dropped from the encoder output.
pub const PREFIX_TOKENS: usize = 34;
/// Tokens in [`PROMPT_SUFFIX`].
pub const SUFFIX_TOKENS: usize = 5;
/// Text tokens the transformer sees at most (prompt + suffix).
pub const MAX_SEQUENCE_LENGTH: usize = 512;
/// Qwen2 / Qwen2.5 / Qwen3 / Qwen3-VL 151k vocabulary constants.
/// Krea 2's Qwen3-VL-4B text encoder has 151,936 embedding rows with
/// `<|im_start|> = 151644` and `<|im_end|> = 151645`.
pub const QWEN3_VOCAB_SIZE: usize = 151_936;
pub const QWEN3_IM_START_ID: u32 = 151_644;
pub const QWEN3_IM_END_ID: u32 = 151_645;
/// Qwen 3.5 expanded its vocabulary to 248,320 and moved `<|im_start|>` to 248045.
pub const QWEN35_IM_START_ID: u32 = 248_045;

/// Result of checking whether a HuggingFace `tokenizer.json` matches Krea 2's
/// Qwen3-VL-4B (151k vocab) text encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3TokenizerCheck {
    /// Compatible Qwen2 / Qwen2.5 / Qwen3 / Qwen3-VL tokenizer (`<|im_start|> = 151644`).
    Compatible,
    /// Qwen 3.5 248k-vocab tokenizer (`<|im_start|> = 248045`), incompatible with Krea 2.
    Qwen35Incompatible { im_start_id: u32 },
    /// Any other incompatible or unreadable tokenizer.
    Incompatible(String),
}

impl Qwen3TokenizerCheck {
    pub fn is_compatible(&self) -> bool {
        matches!(self, Self::Compatible)
    }

    pub fn reason(&self) -> String {
        match self {
            Self::Compatible => "compatible Qwen3-VL (151k vocab) tokenizer".into(),
            Self::Qwen35Incompatible { im_start_id } => format!(
                "Qwen 3.5 tokenizer (<|im_start|>={im_start_id}, 248k vocab) is incompatible with \
                 Krea 2's Qwen3-VL-4B text encoder (151,936 vocab, <|im_start|>={QWEN3_IM_START_ID}); \
                 use a Qwen3 / Qwen3-VL tokenizer.json"
            ),
            Self::Incompatible(msg) => msg.clone(),
        }
    }
}

#[derive(serde::Deserialize)]
struct AddedTokenEntry {
    id: u32,
    content: String,
}

/// Extract the JSON array value following `"<key>" : [...]`, without parsing
/// the rest of a multi-megabyte `tokenizer.json`.
fn extract_added_tokens(text: &str) -> Option<Vec<AddedTokenEntry>> {
    let needle = "\"added_tokens\"";
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find(needle) {
        let mut i = search_from + rel + needle.len();
        let bytes = text.as_bytes();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            search_from = i;
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'[' {
            search_from = i;
            continue;
        }
        let start = i;
        let mut depth = 0usize;
        let mut in_str = false;
        let mut escape = false;
        let mut end = None;
        for (off, &b) in bytes[start..].iter().enumerate() {
            if in_str {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            end = Some(start + off);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(arr_end) = end {
            if let Ok(entries) = serde_json::from_str::<Vec<AddedTokenEntry>>(&text[start..=arr_end]) {
                return Some(entries);
            }
        }
        search_from = start + 1;
    }
    None
}

/// Classify a `tokenizer.json`'s text content for Krea 2 Qwen3-VL compatibility.
pub fn inspect_qwen3_tokenizer_text(text: &str) -> Qwen3TokenizerCheck {
    if let Some(entries) = extract_added_tokens(text) {
        let im_start = entries.iter().find(|e| e.content == "<|im_start|>").map(|e| e.id);
        let im_end = entries.iter().find(|e| e.content == "<|im_end|>").map(|e| e.id);
        return match (im_start, im_end) {
            (Some(s), Some(e)) if s == QWEN3_IM_START_ID && e == QWEN3_IM_END_ID => {
                Qwen3TokenizerCheck::Compatible
            }
            (Some(s), _) if s == QWEN35_IM_START_ID || s as usize >= QWEN3_VOCAB_SIZE => {
                Qwen3TokenizerCheck::Qwen35Incompatible { im_start_id: s }
            }
            (Some(s), e) => Qwen3TokenizerCheck::Incompatible(format!(
                "tokenizer maps <|im_start|>={s}, <|im_end|>={e:?} \
                 (Krea 2 requires Qwen3 / Qwen3-VL 151k tokenizer with <|im_start|>={QWEN3_IM_START_ID}, <|im_end|>={QWEN3_IM_END_ID})"
            )),
            (None, _) => Qwen3TokenizerCheck::Incompatible(
                "tokenizer.json does not define Qwen3 <|im_start|>/<|im_end|> special tokens".into(),
            ),
        };
    }
    Qwen3TokenizerCheck::Incompatible(
        "tokenizer.json is missing Qwen3 added_tokens (<|im_start|>/<|im_end|>)".into(),
    )
}

/// Inspect a `tokenizer.json` file (or directory containing `tokenizer.json`)
/// for Krea 2 Qwen3-VL compatibility without allocating GPU memory.
pub fn inspect_qwen3_tokenizer_file(path: &std::path::Path) -> Qwen3TokenizerCheck {
    let file = if path.is_dir() { path.join("tokenizer.json") } else { path.to_path_buf() };
    let Ok(meta) = std::fs::metadata(&file) else {
        return Qwen3TokenizerCheck::Incompatible(format!("{} not found", file.display()));
    };
    if !meta.is_file() {
        return Qwen3TokenizerCheck::Incompatible(format!("{} is not a file", file.display()));
    }
    if meta.len() > 64 * 1024 * 1024 {
        return Qwen3TokenizerCheck::Incompatible(format!("{} is too large to be a tokenizer.json", file.display()));
    }
    match std::fs::read_to_string(&file) {
        Ok(text) => inspect_qwen3_tokenizer_text(&text),
        Err(e) => Qwen3TokenizerCheck::Incompatible(format!("failed to read {}: {e}", file.display())),
    }
}

/// Tokenize one prompt into the full encoder input: prefix, prompt (truncated
/// as the reference truncates it), suffix. No padding.
pub fn tokenize_prompt(tok: &tokenizers::Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let enc = |s: &str| -> Result<Vec<u32>> {
        tok.encode(s, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| DiffusionError::Unsupported(format!("krea2 tokenizer: {e}")))
    };
    let mut ids = enc(&format!("{PROMPT_PREFIX}{prompt}"))?;
    let prefix = enc(PROMPT_PREFIX)?;
    if prefix.len() != PREFIX_TOKENS || ids[..PREFIX_TOKENS] != prefix[..] {
        return Err(DiffusionError::Unsupported(format!(
            "krea2 tokenizer splits the system prefix into {} tokens (expected {PREFIX_TOKENS}); \
             is this the Qwen2 tokenizer?",
            prefix.len()
        )));
    }
    // The reference pads/truncates prefix+prompt to this many tokens, then
    // appends the suffix: 512 text tokens survive the prefix drop.
    ids.truncate(MAX_SEQUENCE_LENGTH + PREFIX_TOKENS - SUFFIX_TOKENS);
    let suffix = enc(PROMPT_SUFFIX)?;
    if suffix.len() != SUFFIX_TOKENS {
        return Err(DiffusionError::Unsupported(format!(
            "krea2 tokenizer splits the suffix into {} tokens (expected {SUFFIX_TOKENS})",
            suffix.len()
        )));
    }
    ids.extend(suffix);
    Ok(ids)
}

#[cfg(feature = "metal")]
pub use gpu_encoder::Krea2TextEncoder;

#[cfg(feature = "metal")]
mod gpu_encoder {
    use std::path::Path;

    use super::*;
    use crate::hidream::config::{RopeScaling, TextConfig};
    use crate::hidream::gpu::GpuDecoderLayer;
    use crate::hidream::model::build_position_ids_t2i;
    use crate::hidream::mrope;
    use crate::krea2::config::TEXT_SELECT_LAYERS;
    use crate::metal_backend::{upload_f32_as_f16_buffer, GpuTensor};
    use crate::weight::loader::ComponentTensors;

    /// Qwen3-VL-4B language model on the GPU, truncated after the deepest tap.
    pub struct Krea2TextEncoder {
        pub tokenizer: tokenizers::Tokenizer,
        pub cfg: TextConfig,
        layers: Vec<GpuDecoderLayer>,
        /// Kept open for the embedding lookup, which borrows rows straight out
        /// of the mmap instead of holding a 778 MB copy of the table.
        comp: ComponentTensors,
        embed_name: String,
    }

    impl Krea2TextEncoder {
        /// `encoder_path` is either a `Qwen3VLModel` directory (Krea's
        /// `text_encoder/`, or a Qwen3-VL-4B-Instruct download) OR a single
        /// `.safetensors`/`.gguf` file (standalone Qwen3-VL-4B or an all-in-one
        /// bundled Krea 2 checkpoint).
        pub fn load(encoder_path: &Path, tokenizer_json: &Path) -> Result<Self> {
            let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_json)
                .map_err(|e| DiffusionError::Unsupported(format!("krea2 tokenizer: {e}")))?;
            let cfg = if encoder_path.is_dir() && encoder_path.join("config.json").is_file() {
                let cfg_text = std::fs::read_to_string(encoder_path.join("config.json"))
                    .map_err(|e| DiffusionError::Layout(format!("text_encoder/config.json: {e}")))?;
                parse_text_config(&cfg_text)?
            } else {
                qwen3_vl_4b_config()
            };
            let mut comp = ComponentTensors::open_path(encoder_path)?;
            if !canonicalize_qwen3_text(&mut comp) {
                return Err(DiffusionError::Layout(format!(
                    "{} holds no Qwen3-VL language model (no embed_tokens.weight / token_embd.weight)",
                    encoder_path.display()
                )));
            }
            // Validate tokenizer compatibility against the actual embedding
            // table BEFORE uploading 36 decoder layers (~7 GB) to the GPU.
            let vocab_rows = comp
                .tensors
                .get("embed_tokens.weight")
                .and_then(|r| r.shape.first().copied())
                .unwrap_or(cfg.vocab_size);
            let sample_ids = tokenize_prompt(&tokenizer, "a")?;
            let max_id = sample_ids.iter().copied().max().unwrap_or(0) as usize;
            let im_start = tokenizer.token_to_id("<|im_start|>");
            let im_end = tokenizer.token_to_id("<|im_end|>");
            if max_id >= vocab_rows {
                let hint = if im_start == Some(QWEN35_IM_START_ID) {
                    " (this looks like a Qwen 3.5 248k-vocab tokenizer; Krea 2 needs a Qwen3 / Qwen3-VL 151k tokenizer.json where <|im_start|>=151644)"
                } else {
                    " (Krea 2 requires a Qwen3 / Qwen3-VL 151k tokenizer.json)"
                };
                return Err(DiffusionError::Layout(format!(
                    "krea2 tokenizer {} produced token id {max_id}, which exceeds the text encoder's \
                     embedding table ({vocab_rows} rows){hint}",
                    tokenizer_json.display(),
                )));
            }
            if vocab_rows == QWEN3_VOCAB_SIZE
                && (im_start != Some(QWEN3_IM_START_ID) || im_end != Some(QWEN3_IM_END_ID))
            {
                return Err(DiffusionError::Layout(format!(
                    "krea2 tokenizer {} maps <|im_start|>={im_start:?}, <|im_end|>={im_end:?}; \
                     Krea 2's Qwen3-VL-4B text encoder expects <|im_start|>={QWEN3_IM_START_ID}, \
                     <|im_end|>={QWEN3_IM_END_ID}",
                    tokenizer_json.display(),
                )));
            }
            let depth = *TEXT_SELECT_LAYERS.iter().max().unwrap();
            if depth > cfg.num_hidden_layers {
                return Err(DiffusionError::Layout(format!(
                    "text encoder has {} layers; Krea 2 taps layer {depth}",
                    cfg.num_hidden_layers
                )));
            }
            let layers = (0..depth)
                .map(|i| GpuDecoderLayer::load(&comp, &format!("layers.{i}"), &cfg))
                .collect::<Result<Vec<_>>>()?;
            Ok(Self {
                tokenizer,
                cfg,
                layers,
                embed_name: "embed_tokens.weight".to_string(),
                comp,
            })
        }

        pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
            tokenize_prompt(&self.tokenizer, prompt)
        }

        /// Encode a prompt to its taps, `[n, 12, hidden]` with the system
        /// prefix dropped. Returns `(taps, n)`.
        pub fn encode(&self, prompt: &str) -> Result<(Vec<f32>, usize)> {
            let ids = self.tokenize(prompt)?;
            self.encode_ids(&ids)
        }

        /// Encode pre-tokenized ids (prefix included). Returns `(taps, n)` for
        /// the `n = ids.len() - PREFIX_TOKENS` tokens after the prefix.
        pub fn encode_ids(&self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
            let hidden = self.cfg.hidden_size;
            let seq = ids.len();
            if seq <= PREFIX_TOKENS {
                return Err(DiffusionError::Unsupported(format!(
                    "krea2 token sequence length {seq} is not longer than the {PREFIX_TOKENS}-token system prefix"
                )));
            }

            // Qwen3-VL's massive activations exceed f16 in the MLP outputs.
            let _f32_guard = crate::metal_backend::scoped_f32_sgemm(true);

            let table = self.comp.get_bf16(&self.embed_name)?;
            let row_bytes = hidden * 2;
            let vocab_rows = table.len() / row_bytes;
            let mut states = vec![0.0_f32; seq * hidden];
            for (row, &id) in states.chunks_mut(hidden).zip(ids) {
                if (id as usize) >= vocab_rows {
                    let hint = if id == QWEN35_IM_START_ID {
                        " (Qwen 3.5 248k tokenizer detected; Krea 2 requires a Qwen3 / Qwen3-VL 151k tokenizer.json)"
                    } else {
                        " (tokenizer vocabulary does not match this Qwen3-VL text encoder)"
                    };
                    return Err(DiffusionError::Layout(format!(
                        "krea2 token id {id} is out of range for embedding table ({vocab_rows} rows){hint}"
                    )));
                }
                let src = &table[id as usize * row_bytes..][..row_bytes];
                for (v, b) in row.iter_mut().zip(src.chunks_exact(2)) {
                    *v = half::bf16::from_le_bytes([b[0], b[1]]).to_f32();
                }
            }
            drop(table);

            // Positions 0..seq on every axis: plain 1-D RoPE.
            let pos = build_position_ids_t2i(seq, 0, 0);
            let rope = mrope::build_tables(
                &pos, seq, self.cfg.head_dim(), self.cfg.rope_theta, &self.cfg.mrope_section(),
            );
            let cos = upload_f32_as_f16_buffer(&rope.cos);
            let sin = upload_f32_as_f16_buffer(&rope.sin);

            let n_layers = TEXT_SELECT_LAYERS.len();
            let n = seq - PREFIX_TOKENS;
            let mut taps = vec![0.0_f32; n * n_layers * hidden];
            let mut hg = GpuTensor::upload_f32_as_f16(vec![seq, hidden], &states);
            crate::metal_backend::begin_batch();
            for (i, layer) in self.layers.iter().enumerate() {
                causal_layer_forward(layer, &mut hg, seq, &cos, &sin);
                // hidden_states[i + 1] is the stream after layer i.
                if let Some(slot) = TEXT_SELECT_LAYERS.iter().position(|&s| s == i + 1) {
                    let h = hg.download_to_f32();
                    for t in 0..n {
                        let src = &h[(PREFIX_TOKENS + t) * hidden..][..hidden];
                        taps[(t * n_layers + slot) * hidden..][..hidden].copy_from_slice(src);
                    }
                    crate::metal_backend::begin_batch();
                }
            }
            Ok((taps, n))
        }
    }

    /// One Qwen3-VL decoder layer with fully causal attention on the GPU.
    ///
    /// Delegates to `GpuDecoderLayer::forward_causal`, which uses the fused
    /// QKV / Gate+Up projections, out-of-place RMSNorm, and causal GQA flash
    /// attention directly on the GPU.
    fn causal_layer_forward(
        layer: &GpuDecoderLayer, hidden: &mut GpuTensor, n: usize, cos: &metal::Buffer, sin: &metal::Buffer,
    ) {
        layer.forward_causal(hidden, n, cos, sin);
    }

    /// Parse `text_config` from a Qwen3-VL `config.json`, accepting both the
    /// transformers 4 layout (`rope_theta` + `rope_scaling`) and the
    /// transformers 5 one (`rope_parameters`), which Krea's checkpoint uses.
    pub fn parse_text_config(text: &str) -> Result<TextConfig> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let tc = v.get("text_config").cloned().unwrap_or(v);
        let mut cfg: TextConfig = serde_json::from_value(tc.clone())?;
        if let Some(rp) = tc.get("rope_parameters") {
            if let Some(theta) = rp.get("rope_theta").and_then(|t| t.as_f64()) {
                cfg.rope_theta = theta as f32;
            }
            let section = rp.get("mrope_section").and_then(|s| {
                s.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            });
            if section.is_some() {
                cfg.rope_scaling = Some(RopeScaling {
                    mrope_section: section,
                    rope_type: rp.get("rope_type").and_then(|t| t.as_str()).map(String::from),
                });
            }
        }
        Ok(cfg)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parses_transformers5_rope_parameters() {
            let text = r#"{"model_type":"qwen3_vl","text_config":{
                "hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":32,
                "num_key_value_heads":8,"head_dim":128,"intermediate_size":9728,
                "vocab_size":151936,"rms_norm_eps":1e-6,
                "rope_parameters":{"mrope_interleaved":true,"mrope_section":[24,20,20],
                    "rope_theta":5000000,"rope_type":"default"}}}"#;
            let cfg = parse_text_config(text).unwrap();
            assert_eq!(cfg.rope_theta, 5_000_000.0);
            assert_eq!(cfg.mrope_section(), vec![24, 20, 20]);
            assert_eq!(cfg.kv_groups(), 4);

            let builtin = qwen3_vl_4b_config();
            assert_eq!(builtin.hidden_size, cfg.hidden_size);
            assert_eq!(builtin.num_hidden_layers, cfg.num_hidden_layers);
            assert_eq!(builtin.num_attention_heads, cfg.num_attention_heads);
            assert_eq!(builtin.num_key_value_heads, cfg.num_key_value_heads);
            assert_eq!(builtin.head_dim(), cfg.head_dim());
            assert_eq!(builtin.intermediate_size, cfg.intermediate_size);
            assert_eq!(builtin.vocab_size, cfg.vocab_size);
            assert_eq!(builtin.rope_theta, cfg.rope_theta);
            assert_eq!(builtin.mrope_section(), cfg.mrope_section());
        }

        #[test]
        fn canonicalizes_bundled_hf_and_gguf_qwen3_text_encoders() {
            let gguf_keys = [
                ("token_embd.weight", "embed_tokens.weight"),
                ("blk.0.attn_norm.weight", "layers.0.input_layernorm.weight"),
                ("blk.0.ffn_norm.weight", "layers.0.post_attention_layernorm.weight"),
                ("blk.0.attn_q.weight", "layers.0.self_attn.q_proj.weight"),
                ("blk.0.attn_k.weight", "layers.0.self_attn.k_proj.weight"),
                ("blk.0.attn_v.weight", "layers.0.self_attn.v_proj.weight"),
                ("blk.0.attn_output.weight", "layers.0.self_attn.o_proj.weight"),
                ("blk.0.attn_q_norm.weight", "layers.0.self_attn.q_norm.weight"),
                ("blk.0.attn_k_norm.weight", "layers.0.self_attn.k_norm.weight"),
                ("blk.0.ffn_gate.weight", "layers.0.mlp.gate_proj.weight"),
                ("blk.0.ffn_up.weight", "layers.0.mlp.up_proj.weight"),
                ("blk.0.ffn_down.weight", "layers.0.mlp.down_proj.weight"),
            ];
            let mut comp = ComponentTensors {
                mmaps: Vec::new(),
                owned: Vec::new(),
                tensors: Default::default(),
            };
            for (k, _) in gguf_keys {
                comp.append_synth_tensor(k, safetensors::Dtype::F32, vec![1], &2.0_f32.to_le_bytes())
                    .unwrap();
            }
            assert!(has_qwen3_text(&comp));
            assert!(canonicalize_qwen3_text(&mut comp));
            for (_, want) in gguf_keys {
                assert!(comp.has(want), "missing canonical GGUF key {want}");
            }

            // Bundled checkpoint with transformer + cond_stage_model.qwen3_vl.*
            let mut bundled = ComponentTensors {
                mmaps: Vec::new(),
                owned: Vec::new(),
                tensors: Default::default(),
            };
            bundled
                .append_synth_tensor("txtfusion.projector.weight", safetensors::Dtype::F32, vec![1], &1.0_f32.to_le_bytes())
                .unwrap();
            bundled
                .append_synth_tensor("cond_stage_model.qwen3_vl.embed_tokens.weight", safetensors::Dtype::F32, vec![1], &3.0_f32.to_le_bytes())
                .unwrap();
            bundled
                .append_synth_tensor("cond_stage_model.qwen3_vl.layers.0.self_attn.q_proj.weight", safetensors::Dtype::F32, vec![1], &4.0_f32.to_le_bytes())
                .unwrap();
            assert!(has_qwen3_text(&bundled));
            assert!(canonicalize_qwen3_text(&mut bundled));
            assert!(bundled.has("embed_tokens.weight"));
            assert!(bundled.has("layers.0.self_attn.q_proj.weight"));
            assert!(!bundled.has("txtfusion.projector.weight"));
        }

        #[test]
        fn distinguishes_qwen3_151k_from_qwen35_248k_tokenizers() {
            let qwen3 = r#"{
                "version": "1.0",
                "added_tokens": [
                    {"id": 151643, "content": "<|endoftext|>", "special": true},
                    {"id": 151644, "content": "<|im_start|>", "special": true},
                    {"id": 151645, "content": "<|im_end|>", "special": true}
                ],
                "model": {"vocab": {}}
            }"#;
            assert_eq!(inspect_qwen3_tokenizer_text(qwen3), Qwen3TokenizerCheck::Compatible);

            let qwen35 = r#"{
                "version": "1.0",
                "added_tokens": [
                    {"id": 248044, "content": "<|endoftext|>", "special": true},
                    {"id": 248045, "content": "<|im_start|>", "special": true},
                    {"id": 248046, "content": "<|im_end|>", "special": true}
                ],
                "model": {"vocab": {}}
            }"#;
            assert_eq!(
                inspect_qwen3_tokenizer_text(qwen35),
                Qwen3TokenizerCheck::Qwen35Incompatible { im_start_id: 248045 }
            );
            assert!(inspect_qwen3_tokenizer_text(qwen35).reason().contains("Qwen 3.5"));

            let other_chatml = r#"{
                "added_tokens": [
                    {"id": 32000, "content": "<|im_start|>"},
                    {"id": 32001, "content": "<|im_end|>"}
                ]
            }"#;
            assert!(matches!(
                inspect_qwen3_tokenizer_text(other_chatml),
                Qwen3TokenizerCheck::Incompatible(_)
            ));
            assert!(matches!(
                inspect_qwen3_tokenizer_text("{}"),
                Qwen3TokenizerCheck::Incompatible(_)
            ));
        }
    }
}
