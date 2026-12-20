use std::path::Path;

use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::LlmConfig;
use crate::error::{LlmError, Result};

/// Per-layer storage for head and neuron sparsity predictors.
pub struct PredictorStore {
    head_predictors: Vec<Option<SparsityPredictor>>,
    neuron_predictors: Vec<Option<SparsityPredictor>>,
    num_layers: usize,
}

impl PredictorStore {
    pub fn new(num_layers: usize) -> Self {
        Self {
            head_predictors: (0..num_layers).map(|_| None).collect(),
            neuron_predictors: (0..num_layers).map(|_| None).collect(),
            num_layers,
        }
    }

    pub fn set_head_predictor(&mut self, layer: usize, predictor: SparsityPredictor) {
        self.head_predictors[layer] = Some(predictor);
    }

    pub fn set_neuron_predictor(&mut self, layer: usize, predictor: SparsityPredictor) {
        self.neuron_predictors[layer] = Some(predictor);
    }

    pub fn head_predictor(&self, layer: usize) -> Option<&SparsityPredictor> {
        self.head_predictors.get(layer).and_then(|p| p.as_ref())
    }

    pub fn neuron_predictor(&self, layer: usize) -> Option<&SparsityPredictor> {
        self.neuron_predictors.get(layer).and_then(|p| p.as_ref())
    }

    /// Predict top-`k` important head indices for a layer.
    ///
    /// Returns `None` when no head predictor is installed for `layer` (or on
    /// input dimension mismatch) so the caller falls back to exact dense attention.
    pub fn predict_heads(&self, layer: usize, input: &[f32], k: usize) -> Option<Vec<usize>> {
        let mut hidden = Vec::new();
        let mut logits = Vec::new();
        self.predict_heads_into(layer, input, k, &mut hidden, &mut logits)
    }

    /// Scratch-buffered version of [`Self::predict_heads`] (avoids per-layer allocations).
    pub fn predict_heads_into(
        &self,
        layer: usize,
        input: &[f32],
        k: usize,
        hidden: &mut Vec<f32>,
        logits: &mut Vec<f32>,
    ) -> Option<Vec<usize>> {
        let predictor = self.head_predictors.get(layer)?.as_ref()?;
        if predictor.input_dim() != input.len() {
            tracing::warn!(
                layer,
                expected = predictor.input_dim(),
                got = input.len(),
                "head predictor input_dim mismatch; falling back to dense attention"
            );
            return None;
        }
        Some(predictor.select_top_k_into(input, k, hidden, logits))
    }

    /// Predict top-`k` important neuron indices for a layer.
    ///
    /// Returns `None` when no neuron predictor is installed for `layer` (or on
    /// input dimension mismatch) so the caller falls back to exact dense MLP.
    pub fn predict_neurons(&self, layer: usize, input: &[f32], k: usize) -> Option<Vec<usize>> {
        let mut hidden = Vec::new();
        let mut logits = Vec::new();
        self.predict_neurons_into(layer, input, k, &mut hidden, &mut logits)
    }

    /// Scratch-buffered version of [`Self::predict_neurons`] (avoids per-layer allocations).
    pub fn predict_neurons_into(
        &self,
        layer: usize,
        input: &[f32],
        k: usize,
        hidden: &mut Vec<f32>,
        logits: &mut Vec<f32>,
    ) -> Option<Vec<usize>> {
        let predictor = self.neuron_predictors.get(layer)?.as_ref()?;
        if predictor.input_dim() != input.len() {
            tracing::warn!(
                layer,
                expected = predictor.input_dim(),
                got = input.len(),
                "neuron predictor input_dim mismatch; falling back to dense MLP"
            );
            return None;
        }
        Some(predictor.select_top_k_into(input, k, hidden, logits))
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Returns true if any layer has a calibrated head or neuron predictor.
    pub fn is_calibrated(&self) -> bool {
        self.head_predictors.iter().any(|p| p.is_some())
            || self.neuron_predictors.iter().any(|p| p.is_some())
    }

    /// Validate all loaded predictor dimensions against `config`.
    pub fn validate_for_config(&self, config: &LlmConfig) -> Result<()> {
        if self.num_layers != config.num_layers {
            return Err(LlmError::ShapeMismatch {
                expected: format!("{} layers", config.num_layers),
                got: format!("{} layers", self.num_layers),
            });
        }
        for (i, pred) in self.head_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.validate_dims(config.hidden_size, config.num_heads)
                    .map_err(|msg| LlmError::ShapeMismatch {
                        expected: format!("layer {i} head ({} -> {})", config.hidden_size, config.num_heads),
                        got: msg,
                    })?;
            }
        }
        for (i, pred) in self.neuron_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.validate_dims(config.hidden_size, config.intermediate_size)
                    .map_err(|msg| LlmError::ShapeMismatch {
                        expected: format!(
                            "layer {i} neuron ({} -> {})",
                            config.hidden_size, config.intermediate_size
                        ),
                        got: msg,
                    })?;
            }
        }
        Ok(())
    }

    /// Save all predictors in compact binary format (`layer_{i}_head.bin` / `layer_{i}_neuron.bin`).
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        for (i, pred) in self.head_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.save_binary(&dir.join(format!("layer_{i}_head.bin")))?;
            }
        }
        for (i, pred) in self.neuron_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.save_binary(&dir.join(format!("layer_{i}_neuron.bin")))?;
            }
        }
        Ok(())
    }

    /// Save all predictors as legacy JSON files (`layer_{i}_head.json` / `layer_{i}_neuron.json`).
    pub fn save_json(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        for (i, pred) in self.head_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.save(&dir.join(format!("layer_{i}_head.json")))?;
            }
        }
        for (i, pred) in self.neuron_predictors.iter().enumerate() {
            if let Some(p) = pred {
                p.save(&dir.join(format!("layer_{i}_neuron.json")))?;
            }
        }
        Ok(())
    }

    /// Load predictors from a directory, preferring compact binary `.bin` files and
    /// falling back to `.json`. Missing per-layer files are left as `None` (dense fallback),
    /// while unreadable or corrupt files return an `Err`.
    pub fn load(dir: &Path, num_layers: usize) -> std::io::Result<Self> {
        let mut store = Self::new(num_layers);
        for i in 0..num_layers {
            let head_bin = dir.join(format!("layer_{i}_head.bin"));
            let head_json = dir.join(format!("layer_{i}_head.json"));
            if head_bin.exists() {
                store.head_predictors[i] = Some(SparsityPredictor::load(&head_bin)?);
            } else if head_json.exists() {
                store.head_predictors[i] = Some(SparsityPredictor::load(&head_json)?);
            }

            let neuron_bin = dir.join(format!("layer_{i}_neuron.bin"));
            let neuron_json = dir.join(format!("layer_{i}_neuron.json"));
            if neuron_bin.exists() {
                store.neuron_predictors[i] = Some(SparsityPredictor::load(&neuron_bin)?);
            } else if neuron_json.exists() {
                store.neuron_predictors[i] = Some(SparsityPredictor::load(&neuron_json)?);
            }
        }
        Ok(store)
    }

    /// Load predictors from `dir` and strictly validate every predictor's dimensions
    /// against `config`.
    pub fn load_validated(dir: &Path, config: &LlmConfig) -> Result<Self> {
        let store = Self::load(dir, config.num_layers)?;
        store.validate_for_config(config)?;
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictor_store_missing_returns_none_for_dense_fallback() {
        let store = PredictorStore::new(4);
        let input = vec![0.1; 16];
        assert!(store.predict_heads(0, &input, 4).is_none());
        assert!(store.predict_neurons(0, &input, 8).is_none());
    }

    #[test]
    fn test_predictor_store_binary_and_json_roundtrip() {
        let mut store = PredictorStore::new(2);
        let head_pred = SparsityPredictor::new(8, 4, 6, 42);
        let neuron_pred = SparsityPredictor::new(8, 4, 12, 43);
        store.set_head_predictor(0, head_pred);
        store.set_neuron_predictor(0, neuron_pred);

        // Compact binary roundtrip
        let dir_bin = std::env::temp_dir().join(format!("klearu_test_store_bin_{}", std::process::id()));
        store.save(&dir_bin).unwrap();
        assert!(dir_bin.join("layer_0_head.bin").exists());
        assert!(dir_bin.join("layer_0_neuron.bin").exists());

        let loaded_bin = PredictorStore::load(&dir_bin, 2).unwrap();
        let input = vec![0.1f32; 8];
        assert_eq!(
            store.predict_heads(0, &input, 3),
            loaded_bin.predict_heads(0, &input, 3)
        );
        assert_eq!(
            store.predict_neurons(0, &input, 4),
            loaded_bin.predict_neurons(0, &input, 4)
        );
        // Layer 1 has no predictors -> must return None (dense fallback!)
        assert!(loaded_bin.predict_heads(1, &input, 3).is_none());
        assert!(loaded_bin.predict_neurons(1, &input, 4).is_none());
        std::fs::remove_dir_all(&dir_bin).ok();

        // Legacy JSON fallback roundtrip
        let dir_json = std::env::temp_dir().join(format!("klearu_test_store_json_{}", std::process::id()));
        store.save_json(&dir_json).unwrap();
        let loaded_json = PredictorStore::load(&dir_json, 2).unwrap();
        assert_eq!(
            store.predict_heads(0, &input, 3),
            loaded_json.predict_heads(0, &input, 3)
        );
        std::fs::remove_dir_all(&dir_json).ok();
    }

    #[test]
    fn test_predictor_store_dimension_validation() {
        let config = LlmConfig {
            hidden_size: 8,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 2,
            intermediate_size: 16,
            num_layers: 2,
            ..LlmConfig::default()
        };
        let mut store = PredictorStore::new(2);
        store.set_head_predictor(0, SparsityPredictor::new(8, 4, 4, 1));
        store.set_neuron_predictor(0, SparsityPredictor::new(8, 4, 16, 2));
        store.validate_for_config(&config).unwrap();

        // Wrong output dim must fail validation
        store.set_neuron_predictor(1, SparsityPredictor::new(8, 4, 32, 3));
        assert!(store.validate_for_config(&config).is_err());

        // Mismatched input dim at runtime returns None instead of panicking
        let bad_input = vec![0.1f32; 12];
        assert!(store.predict_heads(0, &bad_input, 2).is_none());
    }

    #[test]
    fn test_predictor_store_with_predictor() {
        let mut store = PredictorStore::new(2);
        let predictor = SparsityPredictor::new(8, 4, 6, 42);
        store.set_head_predictor(0, predictor);

        let input = vec![0.1; 8];
        let heads = store.predict_heads(0, &input, 3).unwrap();
        assert_eq!(heads.len(), 3);
        assert!(heads.iter().all(|&h| h < 6));
    }
}
