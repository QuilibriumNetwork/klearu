use std::collections::HashMap;

use klearu_core::bucket::NeuronId;
use klearu_core::config::LshConfig;
use klearu_core::lsh::{create_lsh_index, LshIndexTrait};

/// Sparsity predictor that uses LSH to select important heads/neurons.
///
/// Includes deterministic tie-breaking, ascending output indices, observation
/// deduplication, and global frequency backfill when LSH buckets return fewer
/// than `top_k` candidates on non-empty indexes.
pub struct LshSparsityPredictor {
    /// LSH index mapping input representations to important neuron/head IDs.
    index: Box<dyn LshIndexTrait>,
    /// Number of items (heads or neurons) to select.
    top_k: usize,
    /// Global frequency fallback sorted by `(freq desc, id asc)`, populated by
    /// `build_from_observations` so sparse buckets never silently zero out a layer.
    fallback_order: Vec<usize>,
}

impl LshSparsityPredictor {
    pub fn new(config: LshConfig, input_dim: usize, top_k: usize, seed: u64) -> Self {
        let index = create_lsh_index(&config, input_dim, seed);
        Self {
            index,
            top_k,
            fallback_order: Vec::new(),
        }
    }

    /// Build the LSH index from observed `(input, important_indices)` pairs.
    pub fn build_from_observations(&mut self, observations: &[(Vec<f32>, Vec<usize>)]) {
        self.index.clear();
        let mut freq: HashMap<usize, u32> = HashMap::new();
        for (input, important_indices) in observations {
            let mut uniq: Vec<usize> = important_indices.clone();
            uniq.sort_unstable();
            uniq.dedup();
            for &idx in &uniq {
                self.index.insert(idx as NeuronId, input);
                *freq.entry(idx).or_insert(0) += 1;
            }
        }
        let mut ordered: Vec<(usize, u32)> = freq.into_iter().collect();
        ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.fallback_order = ordered.into_iter().map(|(id, _)| id).collect();
    }

    /// Predict which heads/neurons to activate for `input` (deterministic, ascending order).
    pub fn predict(&self, input: &[f32]) -> Vec<usize> {
        if self.top_k == 0 {
            return Vec::new();
        }
        let candidates = self.index.query(input);
        let mut sorted: Vec<(NeuronId, u32)> =
            candidates.iter().map(|c| (c.neuron_id, c.count)).collect();
        // Deterministic tie-breaking on neuron_id (independent of HashMap random seed).
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out: Vec<usize> = sorted
            .into_iter()
            .take(self.top_k)
            .map(|(id, _)| id as usize)
            .collect();

        // Backfill from global frequency order only if index was built AND buckets underfilled.
        if !self.fallback_order.is_empty() && out.len() < self.top_k {
            for &id in &self.fallback_order {
                if out.len() >= self.top_k {
                    break;
                }
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }

        out.sort_unstable();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsh_predictor_empty_returns_empty() {
        let config = LshConfig::default();
        let predictor = LshSparsityPredictor::new(config, 32, 5, 42);
        let input = vec![1.0f32; 32];
        assert!(predictor.predict(&input).is_empty());
    }

    #[test]
    fn test_lsh_predictor_returns_relevant_indices_deterministically() {
        let config = LshConfig {
            num_tables: 16,
            num_hashes: 4,
            ..LshConfig::default()
        };
        let dim = 16;
        let mut predictor = LshSparsityPredictor::new(config, dim, 2, 42);

        let obs: Vec<(Vec<f32>, Vec<usize>)> = vec![
            (vec![1.0; dim], vec![0, 1]),
            (vec![0.9; dim], vec![0, 1]),
            (vec![0.8; dim], vec![0, 1]),
            (vec![-1.0; dim], vec![5, 6]),
            (vec![-0.9; dim], vec![5, 6]),
            (vec![-0.8; dim], vec![5, 6]),
        ];
        predictor.build_from_observations(&obs);

        let pos = predictor.predict(&vec![1.0; dim]);
        let pos2 = predictor.predict(&vec![1.0; dim]);
        assert_eq!(pos, pos2, "predictions must be deterministic");
        assert_eq!(pos, vec![0, 1], "positive input should retrieve [0, 1], got {pos:?}");

        let neg = predictor.predict(&vec![-1.0; dim]);
        assert_eq!(neg, vec![5, 6], "negative input should retrieve [5, 6], got {neg:?}");
    }

    #[test]
    fn test_lsh_predictor_respects_top_k() {
        let config = LshConfig {
            num_tables: 10,
            num_hashes: 4,
            ..LshConfig::default()
        };
        let dim = 16;
        let mut predictor = LshSparsityPredictor::new(config, dim, 2, 42);

        let obs: Vec<(Vec<f32>, Vec<usize>)> = vec![
            (vec![1.0; dim], vec![0, 1, 2, 3, 4]),
            (vec![0.9; dim], vec![0, 1, 2, 3, 4]),
        ];
        predictor.build_from_observations(&obs);

        let result = predictor.predict(&vec![1.0; dim]);
        assert_eq!(result.len(), 2);
        assert!(result[0] < result[1]);
    }
}
