use std::collections::HashMap;

use klearu_accel::simd::dense_dot_dense_simd;
use klearu_core::bucket::NeuronId;
use klearu_core::lsh::LshIndexTrait;

/// Sparse inference engine that uses LSH at inference time.
///
/// Unlike vanilla SLIDE which disables LSH at inference, BOLT re-enables it
/// with an optional `sparsity_multiplier` on the candidate budget.
pub struct SparseInferenceEngine {
    /// Multiplier on number of active neurons compared to training.
    /// `> 1.0` evaluates more neurons at inference for higher accuracy.
    sparsity_multiplier: f32,
}

impl SparseInferenceEngine {
    pub fn new(sparsity_multiplier: f32) -> Self {
        Self { sparsity_multiplier }
    }

    /// Get the current sparsity multiplier.
    pub fn sparsity_multiplier(&self) -> f32 {
        self.sparsity_multiplier
    }

    /// Compute effective top-k budget, clamping `>= 1` whenever `base_top_k > 0`
    /// and `sparsity_multiplier > 0.0`.
    #[inline]
    fn effective_k(&self, base_top_k: usize) -> usize {
        if base_top_k == 0 || self.sparsity_multiplier <= 0.0 {
            return 0;
        }
        ((base_top_k as f32 * self.sparsity_multiplier).round() as usize).max(1)
    }

    /// Select the top `k` candidates using `O(C)` quickselect with deterministic
    /// `(count desc, neuron_id asc)` tie-breaking.
    fn select_candidates(&self, input: &[f32], lsh_index: &dyn LshIndexTrait, k: usize) -> Vec<NeuronId> {
        if k == 0 {
            return Vec::new();
        }
        let candidates = lsh_index.query_with_counts(input);
        if candidates.is_empty() {
            return Vec::new();
        }

        let mut pairs: Vec<(NeuronId, u32)> = candidates
            .into_iter()
            .map(|c| (c.neuron_id, c.count))
            .collect();

        let cmp = |a: &(NeuronId, u32), b: &(NeuronId, u32)| {
            b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };

        if pairs.len() > k {
            pairs.select_nth_unstable_by(k - 1, cmp);
            pairs.truncate(k);
        }

        let mut ids: Vec<NeuronId> = pairs.into_iter().map(|(id, _)| id).collect();
        // Sort ascending by NeuronId as documented.
        ids.sort_unstable();
        ids
    }

    /// Fast `O(1)` slice-indexed sparse inference with ReLU activation.
    ///
    /// - `weights`: contiguous row-major `[num_neurons * dim]` weight buffer.
    /// - `biases`: contiguous `[num_neurons]` bias slice (missing entries default to `0.0`).
    /// - `dim`: input dimensionality (`input.len()`).
    ///
    /// Returns `(neuron_id, activation)` pairs sorted by `NeuronId` ascending.
    pub fn infer_indexed(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[f32],
        biases: &[f32],
        dim: usize,
        base_top_k: usize,
    ) -> Vec<(NeuronId, f32)> {
        self.infer_indexed_impl(input, lsh_index, weights, biases, dim, base_top_k, true)
    }

    /// Fast `O(1)` slice-indexed sparse inference returning raw pre-activations (no ReLU).
    ///
    /// Returns `(neuron_id, pre_activation)` pairs sorted by `NeuronId` ascending.
    pub fn infer_linear_indexed(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[f32],
        biases: &[f32],
        dim: usize,
        base_top_k: usize,
    ) -> Vec<(NeuronId, f32)> {
        self.infer_indexed_impl(input, lsh_index, weights, biases, dim, base_top_k, false)
    }

    fn infer_indexed_impl(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[f32],
        biases: &[f32],
        dim: usize,
        base_top_k: usize,
        apply_relu: bool,
    ) -> Vec<(NeuronId, f32)> {
        if dim == 0 || input.len() != dim {
            return Vec::new();
        }
        let num_neurons = weights.len() / dim;
        if num_neurons == 0 {
            return Vec::new();
        }

        let eff_k = self.effective_k(base_top_k);
        let selected_ids = self.select_candidates(input, lsh_index, eff_k);

        let mut results = Vec::with_capacity(selected_ids.len());
        for neuron_id in selected_ids {
            let idx = neuron_id as usize;
            if idx >= num_neurons {
                continue;
            }
            let row = &weights[idx * dim..(idx + 1) * dim];
            let bias = biases.get(idx).copied().unwrap_or(0.0);
            let pre = dense_dot_dense_simd(input, row) + bias;
            let act = if apply_relu { pre.max(0.0) } else { pre };
            results.push((neuron_id, act));
        }
        results
    }

    /// Perform sparse inference on a single input with ReLU activation.
    ///
    /// Uses `O(1)` direct indexing when `weights`/`biases` are dense-ordered by
    /// `NeuronId` and falls back to a lazily built `HashMap` (never `O(k * N)`
    /// linear `.find()`). Returns `(neuron_id, activation)` sorted by `NeuronId`
    /// ascending.
    pub fn infer(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[(NeuronId, Vec<f32>)],
        biases: &[(NeuronId, f32)],
        base_top_k: usize,
    ) -> Vec<(NeuronId, f32)> {
        self.infer_pairs_impl(input, lsh_index, weights, biases, base_top_k, true)
    }

    /// Perform sparse inference returning raw pre-activation values (no ReLU),
    /// sorted by `NeuronId` ascending.
    pub fn infer_linear(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[(NeuronId, Vec<f32>)],
        biases: &[(NeuronId, f32)],
        base_top_k: usize,
    ) -> Vec<(NeuronId, f32)> {
        self.infer_pairs_impl(input, lsh_index, weights, biases, base_top_k, false)
    }

    fn infer_pairs_impl(
        &self,
        input: &[f32],
        lsh_index: &dyn LshIndexTrait,
        weights: &[(NeuronId, Vec<f32>)],
        biases: &[(NeuronId, f32)],
        base_top_k: usize,
        apply_relu: bool,
    ) -> Vec<(NeuronId, f32)> {
        let eff_k = self.effective_k(base_top_k);
        let selected_ids = self.select_candidates(input, lsh_index, eff_k);
        if selected_ids.is_empty() || weights.is_empty() {
            return Vec::new();
        }

        // Lazy O(1) lookup maps constructed ONLY if direct indexing misses (sparse/reordered IDs).
        let mut weight_map: Option<HashMap<NeuronId, &[f32]>> = None;
        let mut bias_map: Option<HashMap<NeuronId, f32>> = None;

        let mut results = Vec::with_capacity(selected_ids.len());
        for neuron_id in selected_ids {
            let idx = neuron_id as usize;

            // O(1) direct check first, then O(1) lazy map lookup.
            let w_opt: Option<&[f32]> = match weights.get(idx) {
                Some((id, w)) if *id == neuron_id => Some(w.as_slice()),
                _ => {
                    let map = weight_map.get_or_insert_with(|| {
                        weights
                            .iter()
                            .map(|(id, w)| (*id, w.as_slice()))
                            .collect()
                    });
                    map.get(&neuron_id).copied()
                }
            };

            let Some(w) = w_opt else {
                continue;
            };

            let bias = match biases.get(idx) {
                Some((id, b)) if *id == neuron_id => *b,
                _ if biases.is_empty() => 0.0,
                _ => {
                    let map = bias_map.get_or_insert_with(|| {
                        biases.iter().copied().collect()
                    });
                    map.get(&neuron_id).copied().unwrap_or(0.0)
                }
            };

            let pre = dense_dot_dense_simd(input, w) + bias;
            let act = if apply_relu { pre.max(0.0) } else { pre };
            results.push((neuron_id, act));
        }

        // `selected_ids` is already sorted ascending, so `results` is sorted by NeuronId ascending.
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_core::config::{BucketType, HashFunctionType, LshConfig};
    use klearu_core::lsh::create_lsh_index;

    fn make_test_index(neurons: &[(NeuronId, Vec<f32>)], dim: usize) -> Box<dyn LshIndexTrait> {
        let config = LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 50,
            range_pow: 4,
            num_hashes: 4,
            bucket_capacity: 128,
            rebuild_interval_base: 1000,
            rebuild_decay: 0.0,
        };
        let mut index = create_lsh_index(&config, dim, 42);
        for (id, weights) in neurons {
            index.insert(*id, weights);
        }
        index
    }

    #[test]
    fn test_sparse_inference_basic_and_sorted_ascending() {
        let dim = 4;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![
            (0, vec![1.0, 0.0, 0.0, 0.0]),
            (1, vec![0.0, 1.0, 0.0, 0.0]),
            (2, vec![0.0, 0.0, 1.0, 0.0]),
            (3, vec![0.0, 0.0, 0.0, 1.0]),
        ];
        let biases: Vec<(NeuronId, f32)> = vec![(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0)];

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let input = vec![1.0, 0.0, 0.0, 0.0];
        let results = engine.infer(&input, index.as_ref(), &neurons, &biases, 4);

        assert!(!results.is_empty());
        assert!(results.windows(2).all(|w| w[0].0 < w[1].0), "results must be sorted ascending by NeuronId: {results:?}");
    }

    #[test]
    fn test_infer_indexed_matches_infer_pairs() {
        let dim = 4;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![
            (0, vec![1.0, 0.2, -0.1, 0.3]),
            (1, vec![0.8, 0.4, 0.1, -0.2]),
            (2, vec![-0.5, 0.9, 0.2, 0.1]),
            (3, vec![0.9, 0.1, 0.0, 0.5]),
        ];
        let biases_pairs = vec![(0, 0.1), (1, -0.2), (2, 0.3), (3, 0.05)];
        let flat_weights: Vec<f32> = neurons.iter().flat_map(|(_, w)| w.iter().copied()).collect();
        let flat_biases: Vec<f32> = biases_pairs.iter().map(|(_, b)| *b).collect();

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);
        let input = vec![1.0, 0.2, 0.0, 0.3];

        let r_pairs = engine.infer(&input, index.as_ref(), &neurons, &biases_pairs, 3);
        let r_indexed = engine.infer_indexed(&input, index.as_ref(), &flat_weights, &flat_biases, dim, 3);
        assert_eq!(r_pairs.len(), r_indexed.len());
        for (a, b) in r_pairs.iter().zip(r_indexed.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }

        let r_lin_pairs = engine.infer_linear(&input, index.as_ref(), &neurons, &biases_pairs, 3);
        let r_lin_indexed = engine.infer_linear_indexed(&input, index.as_ref(), &flat_weights, &flat_biases, dim, 3);
        assert_eq!(r_lin_pairs, r_lin_indexed);
    }

    #[test]
    fn test_sparse_noncontiguous_neuron_ids_lookup() {
        let dim = 2;
        let neurons = vec![(100, vec![1.0, 0.0]), (250, vec![0.9, 0.1])];
        let biases = vec![(100, 0.5), (250, -0.25)];
        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let res = engine.infer_linear(&[2.0, 0.0], index.as_ref(), &neurons, &biases, 2);
        assert!(res.windows(2).all(|w| w[0].0 < w[1].0));
        for &(id, val) in &res {
            if id == 100 {
                assert!((val - 2.5).abs() < 1e-6);
            } else if id == 250 {
                assert!((val - (1.8 - 0.25)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_effective_k_clamped_at_least_one_when_base_positive() {
        let engine = SparseInferenceEngine::new(0.01);
        assert_eq!(engine.effective_k(1), 1);
        assert_eq!(engine.effective_k(0), 0);

        let dim = 2;
        let neurons = vec![(0, vec![1.0, 0.0])];
        let biases = vec![(0, 0.0)];
        let index = make_test_index(&neurons, dim);
        let res = engine.infer(&[1.0, 0.0], index.as_ref(), &neurons, &biases, 1);
        assert_eq!(res.len(), 1);
    }

    #[test]
    fn test_sparse_inference_with_bias() {
        let dim = 2;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![
            (0, vec![1.0, 0.0]),
            (1, vec![0.0, 1.0]),
        ];
        let biases: Vec<(NeuronId, f32)> = vec![(0, 0.5), (1, -0.5)];

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let input = vec![1.0, 0.0];
        let results = engine.infer(&input, index.as_ref(), &neurons, &biases, 2);

        for (_, act) in &results {
            assert!(*act >= 0.0);
        }
    }

    #[test]
    fn test_sparse_inference_relu() {
        let dim = 2;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![(0, vec![-1.0, -1.0])];
        let biases: Vec<(NeuronId, f32)> = vec![(0, 0.0)];

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let input = vec![1.0, 1.0];
        let results = engine.infer(&input, index.as_ref(), &neurons, &biases, 1);

        for (_, act) in &results {
            assert!((*act - 0.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_sparse_inference_linear_no_relu() {
        let dim = 2;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![(0, vec![-1.0, -1.0])];
        let biases: Vec<(NeuronId, f32)> = vec![(0, 0.0)];

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let input = vec![1.0, 1.0];
        let results = engine.infer_linear(&input, index.as_ref(), &neurons, &biases, 1);

        for (_, act) in &results {
            assert!(*act <= 0.0);
        }
    }

    #[test]
    fn test_sparsity_multiplier() {
        let engine = SparseInferenceEngine::new(2.5);
        assert!((engine.sparsity_multiplier() - 2.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_sparse_inference_empty_index() {
        let config = LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 10,
            range_pow: 4,
            num_hashes: 4,
            bucket_capacity: 128,
            rebuild_interval_base: 1000,
            rebuild_decay: 0.0,
        };
        let index = create_lsh_index(&config, 4, 42);
        let engine = SparseInferenceEngine::new(1.0);

        let results = engine.infer(&[1.0, 0.0, 0.0, 0.0], index.as_ref(), &[], &[], 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_sparse_inference_missing_bias() {
        let dim = 2;
        let neurons: Vec<(NeuronId, Vec<f32>)> = vec![(0, vec![1.0, 0.0])];
        let biases: Vec<(NeuronId, f32)> = vec![];

        let index = make_test_index(&neurons, dim);
        let engine = SparseInferenceEngine::new(1.0);

        let input = vec![2.0, 0.0];
        let results = engine.infer(&input, index.as_ref(), &neurons, &biases, 1);

        for (id, act) in &results {
            if *id == 0 {
                assert!((*act - 2.0).abs() < f32::EPSILON);
            }
        }
    }

    #[test]
    fn test_sparse_inference_multiplier_reduces_candidates() {
        let dim = 4;
        let neurons: Vec<(NeuronId, Vec<f32>)> = (0..20)
            .map(|i| {
                let mut w = vec![0.0f32; dim];
                w[i % dim] = 1.0;
                (i as NeuronId, w)
            })
            .collect();
        let biases: Vec<(NeuronId, f32)> = neurons.iter().map(|(id, _)| (*id, 0.0)).collect();

        let index = make_test_index(&neurons, dim);
        let input = vec![1.0, 0.0, 0.0, 0.0];

        let engine_small = SparseInferenceEngine::new(0.5);
        let engine_large = SparseInferenceEngine::new(2.0);

        let results_small = engine_small.infer(&input, index.as_ref(), &neurons, &biases, 10);
        let results_large = engine_large.infer(&input, index.as_ref(), &neurons, &biases, 10);

        assert!(results_large.len() >= results_small.len());
    }
}
