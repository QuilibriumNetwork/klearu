use std::path::Path;

use serde::Deserialize;

use crate::error::{LlmError, Result};

/// A single message in a chat conversation.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: Role::System, content: content.into() }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: content.into() }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: content.into() }
    }
}

/// Known chat template formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// TinyLlama / Zephyr style:
    /// `<|system|>\n{content}</s>\n<|user|>\n{content}</s>\n<|assistant|>\n`
    Zephyr,
    /// ChatML (used by many models):
    /// `<|im_start|>system\n{content}<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n`
    ChatML,
    /// Llama-2 chat format:
    /// `[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST] `
    Llama2,
    /// Llama-3 / Llama-3.1 chat format:
    /// `<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>...`
    Llama3,
    /// Mistral Instruct v0.1 format:
    /// `[INST] {user} [/INST]`
    MistralInstruct,
    /// DeepSeek-V4.1 / V4.1-Flash native format:
    /// `<｜begin▁of▁sentence｜>{system}\n\nReasoning Effort: {effort}\n\n<｜User｜>{user}<｜Assistant｜>...<｜end▁of▁sentence｜>`
    DeepSeekV41,
    /// Raw: no template, just concatenate content.
    Raw,
}

/// Partial tokenizer_config.json for auto-detection.
#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    chat_template: Option<serde_json::Value>,
    #[serde(default)]
    added_tokens_decoder: Option<serde_json::Value>,
}

fn extract_chat_template_str(val: &serde_json::Value) -> Option<&str> {
    match val {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then_some(s.as_str())
        }
        serde_json::Value::Array(items) => {
            // HuggingFace named chat_template list: prefer "default", else first non-empty template.
            let mut first: Option<&str> = None;
            for item in items {
                let Some(tmpl) = item.get("template").and_then(|v| v.as_str()) else {
                    continue;
                };
                if tmpl.trim().is_empty() {
                    continue;
                }
                if item.get("name").and_then(|v| v.as_str()) == Some("default") {
                    return Some(tmpl);
                }
                if first.is_none() {
                    first = Some(tmpl);
                }
            }
            first
        }
        serde_json::Value::Object(map) => map
            .get("default")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                map.values()
                    .find_map(|v| v.as_str().filter(|s| !s.trim().is_empty()))
            }),
        _ => None,
    }
}

impl ChatTemplate {
    /// Returns `true` if `model_dir` ships an explicit chat template (`chat_template` in
    /// `tokenizer_config.json` or a non-empty `chat_template.jinja`).
    ///
    /// Pretrained **Base** checkpoints (such as `Qwen/Qwen3.5-0.8B-Base`) include `<|im_start|>`
    /// in `added_tokens_decoder` for fine-tuning compatibility but omit any chat template;
    /// distinguishing them lets callers warn users when a Base completion model is loaded
    /// in a conversational chat UI.
    pub fn has_explicit_template(model_dir: &Path) -> bool {
        let config_path = model_dir.join("tokenizer_config.json");
        if let Ok(json) = std::fs::read_to_string(&config_path) {
            if let Ok(parsed) = serde_json::from_str::<TokenizerConfig>(&json) {
                if parsed
                    .chat_template
                    .as_ref()
                    .and_then(extract_chat_template_str)
                    .is_some()
                {
                    return true;
                }
            }
        }
        let jinja_path = model_dir.join("chat_template.jinja");
        std::fs::read_to_string(&jinja_path)
            .ok()
            .is_some_and(|s| !s.trim().is_empty())
    }

    /// Try to auto-detect the chat template from a model directory.
    ///
    /// Checks (in priority order):
    /// 1. `tokenizer_config.json` → `chat_template` (string, array, or object)
    /// 2. `chat_template.jinja` (used by newer HuggingFace checkpoints such as Qwen3.5)
    /// 3. `tokenizer_config.json` → `added_tokens_decoder` for `<|im_start|>` / `<|start_header_id|>`
    pub fn detect(model_dir: &Path) -> Result<Self> {
        let config_path = model_dir.join("tokenizer_config.json");
        let parsed_config: Option<TokenizerConfig> = if config_path.exists() {
            let json = std::fs::read_to_string(&config_path)?;
            Some(serde_json::from_str(&json).map_err(LlmError::Json)?)
        } else {
            None
        };

        if let Some(tmpl) = parsed_config
            .as_ref()
            .and_then(|c| c.chat_template.as_ref())
            .and_then(extract_chat_template_str)
        {
            return Ok(Self::from_template_string(tmpl));
        }

        // Modern HuggingFace checkpoints (e.g., Qwen3.5) store the template in
        // a standalone `chat_template.jinja` file rather than `tokenizer_config.json`.
        let jinja_path = model_dir.join("chat_template.jinja");
        if jinja_path.exists() {
            if let Ok(jinja) = std::fs::read_to_string(&jinja_path) {
                if !jinja.trim().is_empty() {
                    return Ok(Self::from_template_string(&jinja));
                }
            }
        }

        // Fallback: inspect added special tokens in `tokenizer_config.json`.
        if let Some(decoder) = parsed_config
            .as_ref()
            .and_then(|c| c.added_tokens_decoder.as_ref())
            .and_then(|v| v.as_object())
        {
            let mut has_im_start = false;
            let mut has_llama3_hdr = false;
            let mut has_ds_v41 = false;
            for info in decoder.values() {
                if let Some(content) = info.get("content").and_then(|c| c.as_str()) {
                    if content == "<|im_start|>" {
                        has_im_start = true;
                    } else if content == "<|start_header_id|>" {
                        has_llama3_hdr = true;
                    } else if content == "<｜User｜>"
                        || content == "<｜Assistant｜>"
                        || content == "<｜begin▁of▁sentence｜>"
                    {
                        has_ds_v41 = true;
                    }
                }
            }
            if has_ds_v41 {
                return Ok(ChatTemplate::DeepSeekV41);
            }
            if has_im_start {
                return Ok(ChatTemplate::ChatML);
            }
            if has_llama3_hdr {
                return Ok(ChatTemplate::Llama3);
            }
        }

        // Check `config.json` model_type for DeepSeek-V4.1 checkpoints whose template wasn't inlined.
        let model_cfg_path = model_dir.join("config.json");
        if let Ok(cfg_str) = std::fs::read_to_string(model_cfg_path) {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&cfg_str) {
                let mt = json
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .or_else(|| {
                        json.get("text_config")
                            .and_then(|tc| tc.get("model_type"))
                            .and_then(|v| v.as_str())
                    })
                    .unwrap_or("");
                if mt.starts_with("deepseek_v41") || mt.starts_with("deepseek_v4") {
                    return Ok(ChatTemplate::DeepSeekV41);
                }
            }
        }

        Ok(ChatTemplate::Raw)
    }

    /// Detect template format from a Jinja-style template string.
    fn from_template_string(tmpl: &str) -> Self {
        if tmpl.contains("<｜User｜>")
            || tmpl.contains("<｜Assistant｜>")
            || tmpl.contains("<｜begin▁of▁sentence｜>")
            || tmpl.contains("Reasoning Effort:")
        {
            ChatTemplate::DeepSeekV41
        } else if tmpl.contains("<|im_start|>") {
            ChatTemplate::ChatML
        } else if tmpl.contains("<|start_header_id|>") {
            ChatTemplate::Llama3
        } else if tmpl.contains("<|system|>") || tmpl.contains("<|user|>") {
            ChatTemplate::Zephyr
        } else if tmpl.contains("<<SYS>>") {
            ChatTemplate::Llama2
        } else if tmpl.contains("[INST]") {
            ChatTemplate::MistralInstruct
        } else {
            ChatTemplate::Raw
        }
    }

    /// Format a conversation into a prompt string.
    pub fn apply(&self, messages: &[ChatMessage]) -> String {
        match self {
            ChatTemplate::Zephyr => format_zephyr(messages),
            ChatTemplate::ChatML => format_chatml(messages),
            ChatTemplate::Llama2 => format_llama2(messages),
            ChatTemplate::Llama3 => format_llama3(messages),
            ChatTemplate::MistralInstruct => format_mistral_instruct(messages),
            ChatTemplate::DeepSeekV41 => Self::format_deepseek_v41_with_thinking(messages, true, 75),
            ChatTemplate::Raw => format_raw(messages),
        }
    }

    /// Format a DeepSeek-V4.1 conversation with explicit thinking / `Reasoning Effort` control.
    ///
    /// Matches the official DeepSeek-V4.1-Flash `chat_template.jinja` / `encoding/encoding.py`:
    /// - BOS token `<｜begin▁of▁sentence｜>`
    /// - `<｜System｜>` when thinking is enabled OR a leading system message is present
    /// - In thinking mode: `Reasoning Effort: {1..100} (range 1-100, the higher the value, the more thorough the reasoning)\n\n`
    ///   immediately before any leading system message content
    /// - `<｜User｜>{content}` / `<｜Assistant｜></think>{content}<｜end▁of▁sentence｜>` prior turns
    ///   (dropping prior reasoning per default `drop_thinking = true`)
    /// - Final generation prompt `<｜Assistant｜><think>` (thinking) or `<｜Assistant｜></think>` (chat).
    pub fn format_deepseek_v41_with_thinking(
        messages: &[ChatMessage],
        enable_thinking: bool,
        reasoning_effort: u8,
    ) -> String {
        let mut out = String::from("<｜begin▁of▁sentence｜>");
        let mut system_parts: Vec<&str> = Vec::new();
        for msg in messages {
            if msg.role == Role::System && !msg.content.trim().is_empty() {
                system_parts.push(msg.content.as_str());
            }
        }
        let has_system = !system_parts.is_empty();
        if enable_thinking || has_system {
            out.push_str("<｜System｜>");
        }
        if enable_thinking {
            let effort = reasoning_effort.clamp(1, 100);
            out.push_str(&format!(
                "Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ));
        }
        if has_system {
            out.push_str(&system_parts.join("\n\n"));
        }

        for msg in messages {
            match msg.role {
                Role::System => {}
                Role::User => {
                    out.push_str("<｜User｜>");
                    out.push_str(&msg.content);
                }
                Role::Assistant => {
                    out.push_str("<｜Assistant｜></think>");
                    out.push_str(strip_deepseek_thinking_trace(&msg.content));
                    out.push_str("<｜end▁of▁sentence｜>");
                }
            }
        }

        out.push_str("<｜Assistant｜>");
        if enable_thinking {
            out.push_str("<think>");
        } else {
            out.push_str("</think>");
        }
        out
    }
}

/// Strip leading/embedded `<think>...</think>` reasoning traces (including prefilled traces
/// that start without `<think>` and end with `</think>`) from a prior assistant turn, matching
/// official DeepSeek-V4.1 `drop_thinking = true` multi-turn history formatting.
pub fn strip_deepseek_thinking_trace(raw: &str) -> &str {
    // 1. Handle balanced `<think>...</think>` or bare prefilled `...reasoning...</think>answer`.
    if let Some(close_idx) = raw.rfind("</think>") {
        return raw[close_idx + "</think>".len()..].trim_start();
    }
    // 2. Unclosed `<think>...` (e.g. aborted mid-reasoning): drop everything from `<think>`.
    if let Some(open_idx) = raw.find("<think>") {
        return raw[..open_idx].trim();
    }
    raw
}

fn format_zephyr(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|{role}|>\n{}</s>\n", msg.content));
    }
    out.push_str("<|assistant|>\n");
    out
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", msg.content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn format_llama2(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    let system_msg = messages
        .iter()
        .find(|m| m.role == Role::System)
        .map(|m| m.content.as_str());

    let non_system: Vec<_> = messages.iter().filter(|m| m.role != Role::System).collect();

    if non_system.is_empty() {
        if let Some(sys) = system_msg {
            out.push_str(&format!("[INST] <<SYS>>\n{sys}\n<</SYS>>\n [/INST] "));
        }
        return out;
    }

    let mut system_emitted = false;
    for (i, msg) in non_system.iter().enumerate() {
        match msg.role {
            Role::User => {
                out.push_str("[INST] ");
                if i == 0 && !system_emitted {
                    if let Some(sys) = system_msg {
                        out.push_str(&format!("<<SYS>>\n{sys}\n<</SYS>>\n\n"));
                        system_emitted = true;
                    }
                }
                out.push_str(&msg.content);
                out.push_str(" [/INST] ");
            }
            Role::Assistant => {
                if i == 0 && !system_emitted {
                    if let Some(sys) = system_msg {
                        out.push_str(&format!("[INST] <<SYS>>\n{sys}\n<</SYS>>\n [/INST] "));
                        system_emitted = true;
                    }
                }
                out.push_str(&msg.content);
                out.push_str(" </s>");
            }
            Role::System => {}
        }
    }

    // Native assistant continuation when history ends on an Assistant turn without a synthetic User turn.
    if matches!(non_system.last().map(|m| m.role), Some(Role::Assistant)) {
        out.push_str("[INST]  [/INST] ");
    }
    out
}

fn format_llama3(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!(
            "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.content
        ));
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn format_mistral_instruct(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    let mut pending_user = String::new();

    for msg in messages {
        match msg.role {
            Role::System => {
                // Mistral doesn't have system role; prepend to first user message
                pending_user.push_str(&msg.content);
                pending_user.push_str("\n\n");
            }
            Role::User => {
                pending_user.push_str(&msg.content);
                out.push_str(&format!("[INST] {pending_user} [/INST]"));
                pending_user.clear();
            }
            Role::Assistant => {
                out.push_str(&msg.content);
                out.push_str("</s>");
            }
        }
    }

    // If there's an unanswered user/system message at the end, or history ends on an
    // Assistant turn (native assistant continuation without a synthetic User turn).
    if !pending_user.is_empty() {
        out.push_str(&format!("[INST] {pending_user} [/INST]"));
    } else if matches!(messages.last().map(|m| m.role), Some(Role::Assistant)) {
        out.push_str("[INST]  [/INST]");
    }

    out
}

fn format_raw(messages: &[ChatMessage]) -> String {
    messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zephyr_format() {
        let messages = vec![
            ChatMessage::user("Hello"),
            ChatMessage::assistant("Hi there!"),
            ChatMessage::user("How are you?"),
        ];
        let prompt = ChatTemplate::Zephyr.apply(&messages);
        assert!(prompt.contains("<|user|>\nHello</s>"));
        assert!(prompt.contains("<|assistant|>\nHi there!</s>"));
        assert!(prompt.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn test_chatml_format() {
        let messages = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hi"),
        ];
        let prompt = ChatTemplate::ChatML.apply(&messages);
        assert!(prompt.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(prompt.contains("<|im_start|>user\nHi<|im_end|>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_llama2_format() {
        let messages = vec![
            ChatMessage::system("Be concise."),
            ChatMessage::user("Hello"),
        ];
        let prompt = ChatTemplate::Llama2.apply(&messages);
        assert!(prompt.contains("<<SYS>>"));
        assert!(prompt.contains("Be concise."));
        assert!(prompt.contains("[INST]"));
        assert!(prompt.contains("Hello"));
    }

    #[test]
    fn test_llama3_format() {
        let messages = vec![ChatMessage::user("What is 2+2?")];
        let prompt = ChatTemplate::Llama3.apply(&messages);
        assert!(prompt.starts_with("<|begin_of_text|>"));
        assert!(prompt.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(prompt.contains("What is 2+2?"));
        assert!(prompt.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn test_mistral_instruct_format() {
        let messages = vec![
            ChatMessage::user("Hello"),
            ChatMessage::assistant("Hi!"),
            ChatMessage::user("Bye"),
        ];
        let prompt = ChatTemplate::MistralInstruct.apply(&messages);
        assert!(prompt.contains("[INST] Hello [/INST]"));
        assert!(prompt.contains("Hi!</s>"));
        assert!(prompt.contains("[INST] Bye [/INST]"));
    }

    #[test]
    fn test_detect_from_template_string() {
        assert_eq!(
            ChatTemplate::from_template_string("{% for m in messages %}<|im_start|>..."),
            ChatTemplate::ChatML
        );
        assert_eq!(
            ChatTemplate::from_template_string("{% if messages %}<|start_header_id|>..."),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::from_template_string("{% for m %}<|user|>..."),
            ChatTemplate::Zephyr
        );
        assert_eq!(
            ChatTemplate::from_template_string("{% for m %}<<SYS>>..."),
            ChatTemplate::Llama2
        );
        assert_eq!(
            ChatTemplate::from_template_string("{% for m %}[INST]..."),
            ChatTemplate::MistralInstruct
        );
        assert_eq!(
            ChatTemplate::from_template_string("just plain text"),
            ChatTemplate::Raw
        );
        assert_eq!(
            ChatTemplate::from_template_string("<｜begin▁of▁sentence｜>{% for m in messages %}<｜User｜>{{ m.content }}<｜Assistant｜>"),
            ChatTemplate::DeepSeekV41
        );
    }

    #[test]
    fn test_deepseek_v41_format_and_detect() {
        let messages = vec![
            ChatMessage::system("You are Klearu."),
            ChatMessage::user("Hello!"),
            ChatMessage::assistant("Hi there!"),
            ChatMessage::user("What is 2+2?"),
        ];
        let with_think = ChatTemplate::DeepSeekV41.apply(&messages);
        assert!(with_think.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are Klearu."));
        assert!(with_think.contains("<｜User｜>Hello!<｜Assistant｜></think>Hi there!<｜end▁of▁sentence｜>"));
        assert!(with_think.ends_with("<｜User｜>What is 2+2?<｜Assistant｜><think>"));

        let no_think = ChatTemplate::format_deepseek_v41_with_thinking(&messages, false, 0);
        assert!(!no_think.contains("Reasoning Effort:"));
        assert!(no_think.starts_with("<｜begin▁of▁sentence｜><｜System｜>You are Klearu."));
        assert!(no_think.ends_with("<｜Assistant｜></think>"));

        let no_sys_chat = ChatTemplate::format_deepseek_v41_with_thinking(
            &[ChatMessage::user("Hi")],
            false,
            0,
        );
        assert_eq!(no_sys_chat, "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>");

        // Prior assistant turns with balanced `<think>...</think>` OR bare prefilled `...</think>`
        // must drop prior reasoning cleanly so Turn 2+ never emits double `</think>`!
        let multi = vec![
            ChatMessage::user("hello"),
            ChatMessage::assistant("internal reasoning...</think>Hi there!"),
            ChatMessage::user("next?"),
            ChatMessage::assistant("<think>more reasoning</think>\nSure thing."),
            ChatMessage::user("third"),
        ];
        let multi_fmt = ChatTemplate::format_deepseek_v41_with_thinking(&multi, false, 0);
        assert!(
            multi_fmt.contains("<｜Assistant｜></think>Hi there!<｜end▁of▁sentence｜>"),
            "bare prefilled </think> must be stripped in history: {multi_fmt:?}"
        );
        assert!(
            multi_fmt.contains("<｜Assistant｜></think>Sure thing.<｜end▁of▁sentence｜>"),
            "balanced <think>...</think> must be stripped in history: {multi_fmt:?}"
        );
        assert!(!multi_fmt.contains("internal reasoning"));
        assert!(!multi_fmt.contains("more reasoning"));
    }

    #[test]
    fn test_detect_from_chat_template_jinja_and_added_tokens() {
        let pid = std::process::id();
        let dir_jinja = std::env::temp_dir().join(format!("klearu_tmpl_jinja_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_jinja);
        std::fs::create_dir_all(&dir_jinja).unwrap();
        // Qwen3.5 layout: tokenizer_config.json without inline chat_template + standalone chat_template.jinja
        std::fs::write(dir_jinja.join("tokenizer_config.json"), r#"{"eos_token": "<|im_end|>"}"#).unwrap();
        std::fs::write(
            dir_jinja.join("chat_template.jinja"),
            "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endfor %}",
        )
        .unwrap();
        assert!(ChatTemplate::has_explicit_template(&dir_jinja));
        assert_eq!(ChatTemplate::detect(&dir_jinja).unwrap(), ChatTemplate::ChatML);
        let _ = std::fs::remove_dir_all(&dir_jinja);

        // Qwen3.5-Base layout: <|im_start|> in added_tokens_decoder, NO chat_template or jinja!
        let dir_added = std::env::temp_dir().join(format!("klearu_tmpl_added_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_added);
        std::fs::create_dir_all(&dir_added).unwrap();
        std::fs::write(
            dir_added.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"248045": {"content": "<|im_start|>"}, "248046": {"content": "<|im_end|>"}}}"#,
        )
        .unwrap();
        assert!(!ChatTemplate::has_explicit_template(&dir_added));
        assert_eq!(ChatTemplate::detect(&dir_added).unwrap(), ChatTemplate::ChatML);
        let _ = std::fs::remove_dir_all(&dir_added);

        // Multi-template array layout in tokenizer_config.json
        let dir_arr = std::env::temp_dir().join(format!("klearu_tmpl_arr_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_arr);
        std::fs::create_dir_all(&dir_arr).unwrap();
        std::fs::write(
            dir_arr.join("tokenizer_config.json"),
            r#"{"chat_template": [{"name": "default", "template": "<|im_start|>user\n{{ content }}<|im_end|>"}]}"#,
        )
        .unwrap();
        assert!(ChatTemplate::has_explicit_template(&dir_arr));
        assert_eq!(ChatTemplate::detect(&dir_arr).unwrap(), ChatTemplate::ChatML);
        let _ = std::fs::remove_dir_all(&dir_arr);
    }

    #[test]
    fn test_all_templates_native_assistant_continuation_without_user_turn() {
        let sys_only = vec![ChatMessage::system("You are Klearu.")];
        let sys_history = vec![
            ChatMessage::system("You are Klearu."),
            ChatMessage::user("What do you see?"),
            ChatMessage::assistant("I see warm afternoon light across the room."),
        ];

        for (label, msgs) in [("sys_only", &sys_only), ("sys_history", &sys_history)] {
            let chatml = ChatTemplate::ChatML.apply(msgs);
            assert!(
                chatml.contains("You are Klearu.") && chatml.ends_with("<|im_start|>assistant\n"),
                "ChatML {label} invalid: {chatml:?}"
            );

            let ds_think = ChatTemplate::DeepSeekV41.apply(msgs);
            assert!(
                ds_think.contains("You are Klearu.")
                    && ds_think.ends_with("<｜Assistant｜><think>"),
                "DeepSeekV41 think {label} invalid: {ds_think:?}"
            );
            let ds_direct = ChatTemplate::format_deepseek_v41_with_thinking(msgs, false, 0);
            assert!(
                ds_direct.contains("You are Klearu.")
                    && ds_direct.ends_with("<｜Assistant｜></think>"),
                "DeepSeekV41 direct {label} invalid: {ds_direct:?}"
            );

            let zephyr = ChatTemplate::Zephyr.apply(msgs);
            assert!(
                zephyr.contains("You are Klearu.") && zephyr.ends_with("<|assistant|>\n"),
                "Zephyr {label} invalid: {zephyr:?}"
            );

            let llama2 = ChatTemplate::Llama2.apply(msgs);
            assert!(
                llama2.contains("<<SYS>>\nYou are Klearu.\n<</SYS>>")
                    && llama2.ends_with("[/INST] "),
                "Llama2 {label} invalid: {llama2:?}"
            );

            let llama3 = ChatTemplate::Llama3.apply(msgs);
            assert!(
                llama3.contains("You are Klearu.")
                    && llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"),
                "Llama3 {label} invalid: {llama3:?}"
            );

            let mistral = ChatTemplate::MistralInstruct.apply(msgs);
            assert!(
                mistral.contains("You are Klearu.") && mistral.ends_with("[/INST]"),
                "MistralInstruct {label} invalid: {mistral:?}"
            );
        }

        // Exact Llama-2 system-only contract
        assert_eq!(
            ChatTemplate::Llama2.apply(&sys_only),
            "[INST] <<SYS>>\nYou are Klearu.\n<</SYS>>\n [/INST] "
        );
    }
}
