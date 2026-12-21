use std::path::Path;

use rand::Rng;

use crate::error::Result;
use crate::sparse::predictor_store::PredictorStore;
use crate::sparse::SparseModel;
use crate::tokenizer::Tokenizer;

use super::pipeline::GenerateConfig;
use super::sampler::sample;

/// Generation pipeline that uses DejaVu predictor-based sparse inference for decode steps.
///
/// Prefill is done densely via batched BLAS SGEMM (all heads/neurons), while each
/// decode step uses calibrated sparsity predictors to select active heads/neurons
/// (falling back to dense on any layer without a predictor).
pub struct SparsePipeline {
    pub model: SparseModel,
    pub tokenizer: Tokenizer,
}

impl SparsePipeline {
    /// Load a sparse pipeline from a model directory.
    ///
    /// `head_keep_ratio` and `neuron_keep_ratio` are keep fractions in `[0.0, 1.0]`
    /// (e.g. `0.5` keeps 50% of heads/neurons; `1.0` keeps 100% / dense).
    ///
    /// If `model_dir/predictors/` exists, trained predictors are loaded and validated
    /// against the model dimensions — corrupt or mismatched predictors return an `Err`
    /// instead of silently degrading. If `predictors/` does not exist, a warning is
    /// logged and all layers safely fall back to dense execution.
    pub fn from_dir(
        model_dir: &Path,
        head_keep_ratio: f32,
        neuron_keep_ratio: f32,
    ) -> Result<Self> {
        let model = crate::weight::load_model(model_dir)?;
        let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json"))?;

        let num_layers = model.config.num_layers;
        let predictors_dir = model_dir.join("predictors");

        let store = if predictors_dir.is_dir() {
            PredictorStore::load_validated(&predictors_dir, &model.config)?
        } else {
            tracing::warn!(
                path = %predictors_dir.display(),
                "no predictors directory found; SparsePipeline will fall back to dense inference"
            );
            PredictorStore::new(num_layers)
        };

        if store.is_calibrated() && neuron_keep_ratio < 1.0 {
            for layer in &model.layers {
                layer.mlp.prepare_transposed();
            }
        }

        let sparse_model = SparseModel::new(model, store, head_keep_ratio, neuron_keep_ratio);
        Ok(Self {
            model: sparse_model,
            tokenizer,
        })
    }

    /// Create a pipeline from an already-loaded sparse model and tokenizer.
    pub fn new(model: SparseModel, tokenizer: Tokenizer) -> Self {
        Self { model, tokenizer }
    }

    /// Borrow the underlying dense `Model`.
    pub fn inner_model(&self) -> &crate::model::Model {
        &self.model.model
    }

    /// Mutably borrow the underlying dense `Model`.
    pub fn inner_model_mut(&mut self) -> &mut crate::model::Model {
        &mut self.model.model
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

    /// Generate text with streaming: calls `on_token` for each new token.
    ///
    /// Prefill is dense (skipping `lm_head` on prompt tokens `0..N-1`); decode
    /// steps use sparse inference. `on_token` returns `true` to continue or `false` to stop.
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

        // Dense batched prefill on tokens 0..N-1 WITHOUT running lm_head.
        if input_ids.len() > 1 {
            let _ = self
                .model
                .model
                .forward_prefill_hidden(&input_ids[..input_ids.len() - 1]);
        }

        let base_pos = input_ids.len().max(1);
        let last_input = *input_ids.last().unwrap_or(&0);
        let mut logits = self.model.forward_decode_sparse(last_input, base_pos - 1);

        for step in 0..config.max_new_tokens {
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

            if step + 1 < config.max_new_tokens {
                let pos = base_pos + step;
                logits = self.model.forward_decode_sparse(next_token, pos);
            }
        }

        self.tokenizer.decode(&generated)
    }

    /// Steered streaming generation matching [`super::pipeline::Pipeline::generate_streaming_steered`].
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
        let hidden_size = self.model.config().hidden_size;
        assert_eq!(
            steering_vec.len(),
            hidden_size,
            "steering_vec length {} != hidden_size {}",
            steering_vec.len(),
            hidden_size
        );

        let input_ids = self.tokenizer.encode(prompt)?;
        self.model.reset_kv_caches();

        let mut all_ids: Vec<u32> = input_ids.to_vec();
        let mut generated = Vec::new();

        if input_ids.len() > 1 {
            let _ = self
                .model
                .model
                .forward_prefill_hidden(&input_ids[..input_ids.len() - 1]);
        }

        let base_pos = input_ids.len().max(1);
        let last_input = *input_ids.last().unwrap_or(&0);
        let mut hidden = self
            .model
            .forward_decode_sparse_hidden(last_input, base_pos - 1);
        let mut last_hidden = hidden.clone();
        if alpha != 0.0 {
            for (h, &v) in hidden.iter_mut().zip(steering_vec.iter()) {
                *h += alpha * v;
            }
        }
        let mut logits = self.model.apply_lm_head(&hidden);

        for step in 0..config.max_new_tokens {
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

            if step + 1 < config.max_new_tokens {
                let pos = base_pos + step;
                hidden = self.model.forward_decode_sparse_hidden(next_token, pos);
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

        if input_ids.len() > 1 {
            let _ = self
                .model
                .model
                .forward_prefill_hidden(&input_ids[..input_ids.len() - 1]);
        }

        let base_pos = input_ids.len().max(1);
        let last_input = *input_ids.last().unwrap_or(&0);
        let mut logits = self.model.forward_decode_sparse(last_input, base_pos - 1);

        for step in 0..config.max_new_tokens {
            let next_token = sample(&mut logits, &config.sampler, &all_ids, rng);

            if config.eos_token_ids.contains(&next_token) {
                break;
            }

            all_ids.push(next_token);

            if step + 1 < config.max_new_tokens {
                let pos = base_pos + step;
                logits = self.model.forward_decode_sparse(next_token, pos);
            }
        }

        all_ids
    }
}
