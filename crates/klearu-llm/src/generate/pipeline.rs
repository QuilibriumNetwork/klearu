use std::collections::BinaryHeap;
use std::path::Path;

use rand::Rng;

use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::Tokenizer;

use super::sampler::{SamplerConfig, sample};

/// Detect EOS token ID from a model directory's config files.
///
/// Returns the first EOS token from [`detect_eos_tokens`].
/// Use `detect_eos_tokens` to get all EOS token IDs.
pub fn detect_eos_token(model_dir: &Path) -> Option<u32> {
    detect_eos_tokens(model_dir).into_iter().next()
}

/// Detect all EOS token IDs from a model directory's config files.
///
/// Priority:
/// 1. `generation_config.json` → `eos_token_id` (most authoritative for generation)
/// 2. `tokenizer_config.json` → `eos_token_id` (integer or array)
/// 3. `tokenizer_config.json` → resolve `eos_token` string via `added_tokens_decoder`
/// 4. `config.json` → top-level `eos_token_id` (integer or array)
/// 5. `config.json` → `text_config.eos_token_id` (integer or array)
/// 6. Fallback to `[2]`
///
/// Handles both integer and array `eos_token_id` fields.
/// For Qwen models, `generation_config.json` contains both `<|endoftext|>`
/// (151645) and `<|im_end|>` (151643), while other files may only list one.
pub fn detect_eos_tokens(model_dir: &Path) -> Vec<u32> {
    // generation_config.json is checked FIRST because it's the most authoritative
    // for generation behavior. It often has the full array of EOS tokens (e.g.,
    // Qwen: [151645, 151643] for both <|endoftext|> and <|im_end|>), while
    // tokenizer_config.json may only list a single eos_token_id.
    let gen_config_path = model_dir.join("generation_config.json");
    if let Ok(content) = std::fs::read_to_string(gen_config_path) {
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(ids) = parse_eos_token_id_field(&json, "eos_token_id") {
                return ids;
            }
        }
    }

    let tok_config_path = model_dir.join("tokenizer_config.json");
    if let Ok(content) = std::fs::read_to_string(&tok_config_path) {
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) {
            // Try "eos_token_id" (integer or array)
            if let Some(ids) = parse_eos_token_id_field(&json, "eos_token_id") {
                return ids;
            }

            // Try resolving "eos_token" string via "added_tokens_decoder"
            let eos_token_str = json.get("eos_token").and_then(|v| {
                // Can be a plain string or an object with "content" field
                v.as_str().map(|s| s.to_string())
                    .or_else(|| v.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()))
            });

            if let Some(eos_str) = eos_token_str {
                if let Some(decoder) = json.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                    for (id_str, info) in decoder {
                        if let Some(content) = info.get("content").and_then(|c| c.as_str()) {
                            if content == eos_str {
                                if let Ok(id) = id_str.parse::<u32>() {
                                    return vec![id];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Try config.json (supports nested Qwen3.5 format)
    let config_path = model_dir.join("config.json");
    if let Ok(content) = std::fs::read_to_string(config_path) {
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(ids) = parse_eos_token_id_field(&json, "eos_token_id") {
                return ids;
            }
            if let Some(tc) = json.get("text_config") {
                if let Some(ids) = parse_eos_token_id_field(tc, "eos_token_id") {
                    return ids;
                }
            }
        }
    }

    // Fallback
    vec![2]
}

/// Parse `eos_token_id` from a JSON value — handles both integer and array.
fn parse_eos_token_id_field(json: &serde_json::Value, field: &str) -> Option<Vec<u32>> {
    let val = json.get(field)?;
    if let Some(id) = val.as_u64() {
        return Some(vec![id as u32]);
    }
    if let Some(arr) = val.as_array() {
        let ids: Vec<u32> = arr.iter().filter_map(|v| v.as_u64().map(|id| id as u32)).collect();
        if !ids.is_empty() {
            return Some(ids);
        }
    }
    None
}

/// Numerically stable $O(V)$ extraction of the top-`k` `(token_id, probability)` pairs
/// from raw vocabulary `logits` without sorting the full vocabulary.
///
/// - Pass 1 finds the maximum finite logit.
/// - Pass 2 accumulates the exact full-vocabulary normalizer in `f64` while maintaining
///   a bounded size-`k` min-heap of the highest finite logits.
/// - Non-finite entries (`NaN`, `±inf`) are safely filtered out.
/// - Returned entries are sorted descending by probability (tie-breaking by ascending `token_id`).
pub fn top_k_softmax_from_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    if k == 0 || logits.is_empty() {
        return Vec::new();
    }

    let mut max_logit = f32::NEG_INFINITY;
    let mut found_finite = false;
    for &v in logits {
        if v.is_finite() && (!found_finite || v > max_logit) {
            max_logit = v;
            found_finite = true;
        }
    }
    if !found_finite {
        return Vec::new();
    }

    #[derive(Clone, Copy)]
    struct HeapEntry {
        id: u32,
        logit: f32,
    }
    impl PartialEq for HeapEntry {
        fn eq(&self, other: &Self) -> bool {
            self.id == other.id && self.logit.to_bits() == other.logit.to_bits()
        }
    }
    impl Eq for HeapEntry {}
    impl Ord for HeapEntry {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Max-heap root = worst entry to evict (smallest logit, tie-break largest id).
            other
                .logit
                .total_cmp(&self.logit)
                .then_with(|| self.id.cmp(&other.id))
        }
    }
    impl PartialOrd for HeapEntry {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let cap = k.min(logits.len());
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(cap);
    let max_f64 = max_logit as f64;
    let mut sum_exp = 0.0f64;

    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += ((v as f64) - max_f64).exp();

        let id = idx as u32;
        if heap.len() < cap {
            heap.push(HeapEntry { id, logit: v });
        } else if let Some(mut worst) = heap.peek_mut() {
            if v > worst.logit || (v == worst.logit && id < worst.id) {
                *worst = HeapEntry { id, logit: v };
            }
        }
    }

    if !(sum_exp > 0.0 && sum_exp.is_finite()) {
        return Vec::new();
    }
    let inv_sum = 1.0 / sum_exp;

    let mut entries: Vec<HeapEntry> = heap.into_vec();
    entries.sort_unstable_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.id.cmp(&b.id)));
    entries
        .into_iter()
        .map(|entry| {
            let prob = (((entry.logit as f64) - max_f64).exp() * inv_sum) as f32;
            (entry.id, prob)
        })
        .collect()
}

/// Generation configuration.
#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
    /// EOS token IDs. Generation stops when any of these tokens is produced.
    pub eos_token_ids: Vec<u32>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            sampler: SamplerConfig::default(),
            eos_token_ids: vec![2], // common default for LLaMA
        }
    }
}

/// Full generation pipeline: tokenize -> prefill -> decode -> detokenize.
pub struct Pipeline {
    pub model: Model,
    pub tokenizer: Tokenizer,
}

impl Pipeline {
    /// Load a pipeline from a model directory containing config.json, tokenizer.json, and .safetensors.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let mut model = crate::weight::load_model(model_dir)?;
        let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json"))?;
        model.attach_tokenizer_for_engram(&tokenizer);
        Ok(Self { model, tokenizer })
    }

    /// Create a pipeline from an already-loaded model and tokenizer.
    pub fn new(mut model: Model, tokenizer: Tokenizer) -> Self {
        model.attach_tokenizer_for_engram(&tokenizer);
        Self { model, tokenizer }
    }

    /// Generate text from a prompt (non-streaming).
    pub fn generate(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl Rng,
    ) -> Result<String> {
        let input_ids = self.tokenizer.encode(prompt)?;
        let output_ids = self.generate_ids(&input_ids, config, rng);
        let new_tokens = &output_ids[input_ids.len()..];
        self.tokenizer.decode(new_tokens)
    }

    /// Generate text with streaming: calls `on_token` for each new token as it's generated.
    ///
    /// `on_token` receives the token text and returns `true` to continue or `false` to stop.
    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl Rng,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<String> {
        let input_ids = self.tokenizer.encode(prompt)?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        // Prefill the full prompt in one pass (LM head runs only on the final token).
        let mut logits = if input_ids.is_empty() {
            self.model.forward_decode(0, 0)
        } else {
            self.model.forward_prefill(&input_ids)
        };

        let max_ctx = self.model.max_context_len();
        let base_pos = input_ids.len().max(1);
        let max_steps = config.max_new_tokens.min(max_ctx.saturating_sub(base_pos));
        for step in 0..max_steps {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);

            if config.eos_token_ids.contains(&next_token) {
                break;
            }

            all_ids.push(next_token);
            generated.push(next_token);

            // Decode this token to text and stream it
            let token_text = self.tokenizer.decode(&[next_token])?;
            if !on_token(&token_text) {
                break;
            }

            if step + 1 < max_steps {
                let pos = base_pos + step;
                logits = self.model.forward_decode(next_token, pos);
            }
        }

        self.tokenizer.decode(&generated)
    }

    /// Generate text with streaming, applying a per-user steering vector
    /// to the post-final-norm hidden at every step. The vector is added
    /// scaled by `alpha`, and an LM head is run on the steered hidden to
    /// produce the actual logits used for sampling.
    ///
    /// `steering_vec` must be `model.config.hidden_size` floats. Pass a
    /// zero vector or `alpha = 0.0` to disable steering and recover
    /// `generate_streaming` behaviour exactly.
    ///
    /// Also calls `on_response_hidden` once at the end with the post-
    /// final-norm hidden of the *last* token of the response — useful
    /// for feedback-driven Welford updates of the user vector.
    pub fn generate_streaming_steered(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl Rng,
        steering_vec: &[f32],
        alpha: f32,
        mut on_token: impl FnMut(&str) -> bool,
        mut on_response_hidden: impl FnMut(&[f32]),
    ) -> Result<String> {
        assert_eq!(
            steering_vec.len(),
            self.model.config.hidden_size,
            "steering_vec length {} ≠ hidden_size {}",
            steering_vec.len(),
            self.model.config.hidden_size
        );

        let input_ids = self.tokenizer.encode(prompt)?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        let mut hidden = if input_ids.is_empty() {
            self.model.forward_decode_hidden(0, 0)
        } else {
            self.model.forward_prefill_hidden(&input_ids)
        };
        let mut last_hidden = hidden.clone();
        if alpha != 0.0 {
            for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                *h += alpha * v;
            }
        }
        let mut logits = self.model.apply_lm_head(&hidden);

        let max_ctx = self.model.max_context_len();
        let base_pos = input_ids.len().max(1);
        let max_steps = config.max_new_tokens.min(max_ctx.saturating_sub(base_pos));
        for step in 0..max_steps {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);

            if config.eos_token_ids.contains(&next_token) {
                break;
            }

            all_ids.push(next_token);
            generated.push(next_token);

            let token_text = self.tokenizer.decode(&[next_token])?;
            if !on_token(&token_text) {
                break;
            }

            if step + 1 < max_steps {
                let pos = base_pos + step;
                hidden = self.model.forward_decode_hidden(next_token, pos);
                last_hidden = hidden.clone();
                if alpha != 0.0 {
                    for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                        *h += alpha * v;
                    }
                }
                logits = self.model.apply_lm_head(&hidden);
            }
        }

        on_response_hidden(&last_hidden);
        self.tokenizer.decode(&generated)
    }

    /// Generate text with streaming conditioned on `n_prefix` continuous soft-prompt
    /// embeddings prepended directly in the model's embedding space before the tokenized
    /// `prompt`, plus optional per-step post-final-norm steering (`steering_vec * alpha`).
    ///
    /// `prefix_embeds` must have length `n_prefix * model.config.hidden_size`. When
    /// `n_prefix == 0`, prefill delegates directly to `forward_prefill_hidden` for exact
    /// backward parity with [`Self::generate_streaming_steered`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_prefix_embeds<F, H>(
        &mut self,
        prefix_embeds: &[f32],
        n_prefix: usize,
        prompt: &str,
        config: &GenerateConfig,
        rng: &mut impl Rng,
        steering_vec: &[f32],
        alpha: f32,
        mut on_token: F,
        mut on_response_hidden: H,
    ) -> Result<String>
    where
        F: FnMut(&str) -> bool,
        H: FnMut(&[f32]),
    {
        let hidden_size = self.model.config.hidden_size;
        assert_eq!(
            prefix_embeds.len(),
            n_prefix * hidden_size,
            "prefix_embeds length {} ≠ n_prefix ({}) * hidden_size ({})",
            prefix_embeds.len(),
            n_prefix,
            hidden_size
        );
        if alpha != 0.0 || !steering_vec.is_empty() {
            assert_eq!(
                steering_vec.len(),
                hidden_size,
                "steering_vec length {} ≠ hidden_size {}",
                steering_vec.len(),
                hidden_size
            );
        }

        let input_ids = self.tokenizer.encode(prompt)?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        let mut hidden = if n_prefix == 0 && input_ids.is_empty() {
            self.model.forward_decode_hidden(0, 0)
        } else {
            self.model
                .forward_prefill_hidden_with_prefix_embeds(prefix_embeds, n_prefix, &input_ids)
        };
        let mut last_hidden = hidden.clone();
        if alpha != 0.0 {
            for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                *h += alpha * v;
            }
        }
        let mut logits = self.model.apply_lm_head(&hidden);

        let max_ctx = self.model.max_context_len();
        let base_pos = (n_prefix + input_ids.len()).max(1);
        let max_steps = config.max_new_tokens.min(max_ctx.saturating_sub(base_pos));
        for step in 0..max_steps {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);

            if config.eos_token_ids.contains(&next_token) {
                break;
            }

            all_ids.push(next_token);
            generated.push(next_token);

            let token_text = self.tokenizer.decode(&[next_token])?;
            if !on_token(&token_text) {
                break;
            }

            if step + 1 < max_steps {
                let pos = base_pos + step;
                hidden = self.model.forward_decode_hidden(next_token, pos);
                last_hidden = hidden.clone();
                if alpha != 0.0 {
                    for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                        *h += alpha * v;
                    }
                }
                logits = self.model.apply_lm_head(&hidden);
            }
        }

        on_response_hidden(&last_hidden);
        self.tokenizer.decode(&generated)
    }

    /// Generate token IDs from input token IDs (non-streaming).
    pub fn generate_ids(
        &mut self,
        input_ids: &[u32],
        config: &GenerateConfig,
        rng: &mut impl Rng,
    ) -> Vec<u32> {
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();

        let mut logits = if input_ids.is_empty() {
            self.model.forward_decode(0, 0)
        } else {
            self.model.forward_prefill(input_ids)
        };

        let max_ctx = self.model.max_context_len();
        let base_pos = input_ids.len().max(1);
        let max_steps = config.max_new_tokens.min(max_ctx.saturating_sub(base_pos));
        for step in 0..max_steps {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);

            if config.eos_token_ids.contains(&next_token) {
                break;
            }

            all_ids.push(next_token);

            if step + 1 < max_steps {
                let pos = base_pos + step;
                logits = self.model.forward_decode(next_token, pos);
            }
        }

        all_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_k_softmax_from_logits_accuracy_and_ordering() {
        // Edge cases: empty, k == 0, all non-finite.
        assert!(top_k_softmax_from_logits(&[], 5).is_empty());
        assert!(top_k_softmax_from_logits(&[1.0, 2.0, 3.0], 0).is_empty());
        assert!(top_k_softmax_from_logits(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 3).is_empty());

        // Exact full-vocabulary softmax check with large shift (+1000) & non-finite entries.
        let mut logits: Vec<f32> = (0..512)
            .map(|i| 1000.0 + ((i as f32) * 0.137).sin() * 4.5 - 2.0)
            .collect();
        logits[42] = 1008.75;
        logits[319] = 1007.25;
        logits[7] = 1007.25; // exact tie with 319 -> smaller token_id (7) must come first!
        logits[100] = f32::NAN;
        logits[200] = f32::INFINITY;
        logits[300] = f32::NEG_INFINITY;

        // Naive f64 reference softmax over finite entries.
        let finite: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v as f64))
            .collect();
        let max_v = finite
            .iter()
            .map(|&(_, v)| v)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = finite.iter().map(|&(_, v)| (v - max_v).exp()).sum();
        let mut ref_probs: Vec<(u32, f32)> = finite
            .iter()
            .map(|&(id, v)| (id, (((v - max_v).exp()) / sum_exp) as f32))
            .collect();
        ref_probs.sort_by(|a, b| {
            logits[b.0 as usize]
                .total_cmp(&logits[a.0 as usize])
                .then_with(|| a.0.cmp(&b.0))
        });

        let top8 = top_k_softmax_from_logits(&logits, 8);
        assert_eq!(top8.len(), 8);
        assert_eq!(top8[0].0, 42);
        assert_eq!(top8[1].0, 7);
        assert_eq!(top8[2].0, 319);
        assert!((top8[1].1 - top8[2].1).abs() < 1e-7);

        for (rank, (&(id, p), &(ref_id, ref_p))) in top8.iter().zip(ref_probs.iter()).enumerate() {
            assert_eq!(id, ref_id, "rank {rank} token id mismatch");
            assert!(
                (p - ref_p).abs() < 1e-6,
                "rank {rank} prob mismatch: got {p}, expected {ref_p}"
            );
            assert!(p.is_finite() && p >= 0.0 && p <= 1.0);
            if rank > 0 {
                assert!(
                    top8[rank - 1].1 >= p,
                    "probabilities not sorted descending at rank {rank}"
                );
            }
        }

        // k larger than finite count returns all finite entries sorted descending.
        let small = vec![2.0f32, f32::NAN, 5.0, f32::NEG_INFINITY, 1.0];
        let all_fin = top_k_softmax_from_logits(&small, 10);
        assert_eq!(all_fin.len(), 3);
        assert_eq!(all_fin.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![2, 0, 4]);
        let total_p: f32 = all_fin.iter().map(|&(_, p)| p).sum();
        assert!((total_p - 1.0).abs() < 1e-6);

        // Large vocabulary (160K tokens) O(V) scan with planted peaks.
        let vocab = 160_000usize;
        let mut big_logits = vec![-12.0f32; vocab];
        big_logits[150_123] = 9.0;
        big_logits[12_345] = 8.0;
        big_logits[99_999] = 7.0;
        big_logits[3] = 6.0;
        let big_top = top_k_softmax_from_logits(&big_logits, 4);
        assert_eq!(
            big_top.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![150_123, 12_345, 99_999, 3]
        );
        let big_sum: f32 = big_top.iter().map(|&(_, p)| p).sum();
        assert!(big_sum > 0.99 && big_sum <= 1.0001);
    }
}
