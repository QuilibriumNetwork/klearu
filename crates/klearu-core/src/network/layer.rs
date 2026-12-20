use std::collections::HashMap;

use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd, gemv_4rows_simd};

use crate::bucket::NeuronId;
use crate::config::{ActivationType, LayerConfig, SamplingType};
use crate::hash::splitmix64;
use crate::lsh::{create_lsh_index, LshIndexTrait};
use crate::optim::Optimizer;
use crate::sampling::{SamplingStrategy, ThresholdSampling, TopKSampling, VanillaSampling};
use crate::tensor::SparseVector;

use super::neuron::Neuron;

/// Per-neuron accumulated weight gradient (either dense or sparse for layer 0).
#[derive(Debug, Clone)]
pub enum NeuronWeightGrad {
    Dense(Vec<f32>),
    Sparse(HashMap<u32, f32>),
}

/// Accumulated gradients for all active neurons in a single layer across a mini-batch.
#[derive(Debug, Default, Clone)]
pub struct LayerGradients {
    pub neurons: HashMap<NeuronId, (NeuronWeightGrad, f32)>,
}

impl LayerGradients {
    pub fn new() -> Self {
        Self {
            neurons: HashMap::new(),
        }
    }

    /// Merge another `LayerGradients` (e.g. from a parallel worker chunk) into `self`.
    pub fn merge(&mut self, other: LayerGradients) {
        for (nid, (w_grad, b_grad)) in other.neurons {
            match self.neurons.get_mut(&nid) {
                Some((existing_w, existing_b)) => {
                    *existing_b += b_grad;
                    match (existing_w, w_grad) {
                        (NeuronWeightGrad::Dense(dst), NeuronWeightGrad::Dense(src)) => {
                            axpy_simd(dst, &src, 1.0);
                        }
                        (NeuronWeightGrad::Sparse(dst), NeuronWeightGrad::Sparse(src)) => {
                            for (idx, val) in src {
                                *dst.entry(idx).or_insert(0.0) += val;
                            }
                        }
                        (NeuronWeightGrad::Dense(dst), NeuronWeightGrad::Sparse(src)) => {
                            for (idx, val) in src {
                                dst[idx as usize] += val;
                            }
                        }
                        (dst @ NeuronWeightGrad::Sparse(_), NeuronWeightGrad::Dense(mut src)) => {
                            if let NeuronWeightGrad::Sparse(map) = dst {
                                for (&idx, &val) in map.iter() {
                                    src[idx as usize] += val;
                                }
                            }
                            *dst = NeuronWeightGrad::Dense(src);
                        }
                    }
                }
                None => {
                    self.neurons.insert(nid, (w_grad, b_grad));
                }
            }
        }
    }
}

/// A single layer in the SLIDE network.
pub struct Layer {
    pub neurons: Vec<Neuron>,
    pub lsh_index: Box<dyn LshIndexTrait>,
    pub sampling: Box<dyn SamplingStrategy>,
    pub config: LayerConfig,
    /// When `true` (default), automatically bypasses LSH overhead when LSH is
    /// disabled or `num_neurons` is below the dense-vs-sparse crossover.
    use_dense_crossover: bool,
    /// Seed & rebuild counter used to shuffle neuron insertion order on rebuild
    /// so FIFO/Reservoir buckets never deterministically evict low-ID neurons.
    seed: u64,
    rebuild_counter: u64,
}

/// Result of a forward pass through a layer.
#[derive(Debug, Clone)]
pub struct LayerOutput {
    /// Dense output vector (full dimension, zeros for inactive neurons).
    pub activations: Vec<f32>,
    /// Which neurons were activated (deduplicated).
    pub active_neurons: Vec<NeuronId>,
    /// Pre-activation values for active neurons only (aligned with `active_neurons`).
    pub pre_activations: Vec<f32>,
}

impl Layer {
    /// Create a new layer from configuration.
    pub fn new(config: LayerConfig, seed: u64) -> Self {
        let num_neurons = config.num_neurons;
        let input_dim = config.input_dim;

        // Activation-appropriate initialization (He for ReLU, Xavier for others).
        let neurons: Vec<Neuron> = (0..num_neurons)
            .map(|i| {
                Neuron::new_for_activation(
                    input_dim,
                    num_neurons,
                    config.activation,
                    seed.wrapping_add(i as u64),
                )
            })
            .collect();

        // Create LSH index and populate in shuffled order so buckets are unbiased.
        let mut lsh_index = create_lsh_index(&config.lsh, input_dim, seed.wrapping_add(1_000_000));
        if num_neurons > 0 && config.lsh.num_tables > 0 {
            let mut order: Vec<usize> = (0..num_neurons).collect();
            fisher_yates_shuffle(&mut order, seed ^ 0xD1B5_4A32_D192_ED03);
            let refs: Vec<(NeuronId, &[f32])> = order
                .iter()
                .map(|&i| (i as NeuronId, neurons[i].weights.as_slice()))
                .collect();
            lsh_index.rebuild_from_refs(&refs);
        }

        let sampling: Box<dyn SamplingStrategy> = create_sampling_strategy(
            config.sampling,
            config.top_k,
            config.sampling_threshold,
            seed.wrapping_add(2_000_000),
        );

        Self {
            neurons,
            lsh_index,
            sampling,
            config,
            use_dense_crossover: true,
            seed,
            rebuild_counter: 0,
        }
    }

    /// Enable or disable the automatic dense-vs-sparse crossover guard.
    ///
    /// Disabling this forces LSH querying even on small layers (useful for
    /// unit tests explicitly exercising LSH recall / forced-label inclusion).
    pub fn set_dense_crossover(&mut self, enabled: bool) {
        self.use_dense_crossover = enabled;
    }

    /// Builder-style toggle for the automatic dense-vs-sparse crossover guard.
    pub fn with_dense_crossover(mut self, enabled: bool) -> Self {
        self.use_dense_crossover = enabled;
        self
    }

    /// Returns `true` when this layer should execute fast dense forward rather
    /// than querying the LSH index.
    #[inline]
    pub fn should_use_dense(&self) -> bool {
        let n = self.neurons.len();
        if n == 0 {
            return true;
        }
        if self.config.lsh.num_tables == 0 || self.config.lsh.num_hashes == 0 {
            return true;
        }
        if !self.use_dense_crossover {
            return false;
        }
        if self.config.sampling == SamplingType::TopK && self.config.top_k >= n {
            return true;
        }
        let lsh_overhead = self
            .config
            .lsh
            .num_tables
            .saturating_mul(self.config.lsh.num_hashes)
            .saturating_add(self.config.top_k);
        lsh_overhead >= n / 2
    }

    /// Select active neurons from LSH candidates, force-including `forced_neurons`,
    /// deduplicating, and falling back to all neurons if none were selected.
    fn finalize_active_neurons(
        &self,
        candidate_pairs: &[(NeuronId, u32)],
        forced_neurons: &[NeuronId],
    ) -> Vec<NeuronId> {
        let num_neurons = self.neurons.len();
        let mut active = self.sampling.select(candidate_pairs, num_neurons);
        active.retain(|&id| (id as usize) < num_neurons);

        // Deduplicate while preserving selection order.
        if active.len() > 1 {
            let mut seen = vec![false; num_neurons];
            active.retain(|&id| {
                let idx = id as usize;
                if seen[idx] {
                    false
                } else {
                    seen[idx] = true;
                    true
                }
            });
        }

        // Force-include ground-truth labels (e.g. during output layer training)
        // so missed true classes ALWAYS receive gradients.
        for &forced in forced_neurons {
            if (forced as usize) < num_neurons && !active.contains(&forced) {
                active.push(forced);
            }
        }

        if active.is_empty() && num_neurons > 0 {
            active = (0..num_neurons as NeuronId).collect();
        }

        active
    }

    /// Build `LayerOutput` from pre-activations and active neuron IDs.
    fn finish_forward(&self, active_neurons: Vec<NeuronId>, pre_activations: Vec<f32>) -> LayerOutput {
        let num_neurons = self.neurons.len();
        let post_activations = match self.config.activation {
            ActivationType::Softmax => apply_softmax(&pre_activations),
            act => pre_activations
                .iter()
                .map(|&x| apply_activation(x, act))
                .collect(),
        };

        let mut activations = vec![0.0f32; num_neurons];
        for (i, &id) in active_neurons.iter().enumerate() {
            activations[id as usize] = post_activations[i];
        }

        LayerOutput {
            activations,
            active_neurons,
            pre_activations,
        }
    }

    /// Forward pass through this layer for a dense input.
    pub fn forward(&self, input: &[f32]) -> LayerOutput {
        self.forward_with_forced_neurons(input, &[])
    }

    /// Training forward pass that force-includes `forced_neurons` (e.g., true
    /// labels on the output layer) in `active_neurons`.
    pub fn forward_train(&self, input: &[f32], forced_neurons: &[NeuronId]) -> LayerOutput {
        self.forward_with_forced_neurons(input, forced_neurons)
    }

    /// Forward pass for a dense input, force-including `forced_neurons`.
    pub fn forward_with_forced_neurons(
        &self,
        input: &[f32],
        forced_neurons: &[NeuronId],
    ) -> LayerOutput {
        let num_neurons = self.neurons.len();
        if num_neurons == 0 {
            return LayerOutput {
                activations: Vec::new(),
                active_neurons: Vec::new(),
                pre_activations: Vec::new(),
            };
        }

        if self.should_use_dense() {
            // Fast dense SIMD 4-row tiled GEMV forward.
            let active_neurons: Vec<NeuronId> = (0..num_neurons as NeuronId).collect();
            let mut pre_activations = Vec::with_capacity(num_neurons);
            let mut i = 0;
            while i + 4 <= num_neurons {
                let dots = gemv_4rows_simd(
                    &self.neurons[i].weights,
                    &self.neurons[i + 1].weights,
                    &self.neurons[i + 2].weights,
                    &self.neurons[i + 3].weights,
                    input,
                );
                pre_activations.push(dots[0] + self.neurons[i].bias);
                pre_activations.push(dots[1] + self.neurons[i + 1].bias);
                pre_activations.push(dots[2] + self.neurons[i + 2].bias);
                pre_activations.push(dots[3] + self.neurons[i + 3].bias);
                i += 4;
            }
            while i < num_neurons {
                pre_activations.push(
                    dense_dot_dense_simd(&self.neurons[i].weights, input) + self.neurons[i].bias,
                );
                i += 1;
            }
            return self.finish_forward(active_neurons, pre_activations);
        }

        let candidates = self.lsh_index.query_with_counts(input);
        let candidate_pairs: Vec<(NeuronId, u32)> = candidates
            .iter()
            .map(|c| (c.neuron_id, c.count))
            .collect();
        let active_neurons = self.finalize_active_neurons(&candidate_pairs, forced_neurons);

        let pre_activations: Vec<f32> = active_neurons
            .iter()
            .map(|&id| self.neurons[id as usize].forward(input))
            .collect();

        self.finish_forward(active_neurons, pre_activations)
    }

    /// End-to-end sparse forward pass (used on layer 0 to avoid expanding sparse
    /// features into a dense vector).
    pub fn forward_sparse(&self, input: &SparseVector) -> LayerOutput {
        self.forward_sparse_with_forced_neurons(input, &[])
    }

    /// End-to-end sparse forward pass with forced neuron inclusion.
    pub fn forward_sparse_with_forced_neurons(
        &self,
        input: &SparseVector,
        forced_neurons: &[NeuronId],
    ) -> LayerOutput {
        let num_neurons = self.neurons.len();
        if num_neurons == 0 {
            return LayerOutput {
                activations: Vec::new(),
                active_neurons: Vec::new(),
                pre_activations: Vec::new(),
            };
        }

        let active_neurons = if self.should_use_dense() {
            (0..num_neurons as NeuronId).collect()
        } else {
            let candidates = self.lsh_index.query_sparse_with_counts(input);
            let candidate_pairs: Vec<(NeuronId, u32)> = candidates
                .iter()
                .map(|c| (c.neuron_id, c.count))
                .collect();
            self.finalize_active_neurons(&candidate_pairs, forced_neurons)
        };

        let pre_activations: Vec<f32> = active_neurons
            .iter()
            .map(|&id| self.neurons[id as usize].forward_sparse(input))
            .collect();

        self.finish_forward(active_neurons, pre_activations)
    }

    /// Compute `dL/dz_i` (pre-activation local gradients) from `dL/da` (`grad_output`).
    ///
    /// For [`ActivationType::Softmax`], evaluates the exact Jacobian-vector
    /// product in `O(|S|)`: `dot = sum_j(s_j * go_j); local_i = s_i * (go_i - dot)`.
    pub fn compute_local_grads(&self, output: &LayerOutput, grad_output: &[f32]) -> Vec<f32> {
        if output.active_neurons.is_empty() {
            return Vec::new();
        }
        match self.config.activation {
            ActivationType::Softmax => {
                // O(|S|) Softmax JVP: local_i = s_i * (go_i - sum_j s_j * go_j).
                let softmax_out = apply_softmax(&output.pre_activations);
                let mut dot = 0.0f32;
                for (i, &id) in output.active_neurons.iter().enumerate() {
                    let idx = id as usize;
                    let go_i = if idx < grad_output.len() {
                        grad_output[idx]
                    } else {
                        0.0
                    };
                    dot += softmax_out[i] * go_i;
                }
                output
                    .active_neurons
                    .iter()
                    .enumerate()
                    .map(|(i, &id)| {
                        let idx = id as usize;
                        let go_i = if idx < grad_output.len() {
                            grad_output[idx]
                        } else {
                            0.0
                        };
                        softmax_out[i] * (go_i - dot)
                    })
                    .collect()
            }
            act => output
                .active_neurons
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    let pre_act = output.pre_activations[i];
                    let post_act = output.activations[id as usize];
                    let go = if (id as usize) < grad_output.len() {
                        grad_output[id as usize]
                    } else {
                        0.0
                    };
                    go * activation_derivative(pre_act, post_act, act)
                })
                .collect(),
        }
    }

    /// Accumulate gradients for a dense-input layer given pre-activation `local_grads`
    /// (`dL/dz_i` aligned with `output.active_neurons`).
    ///
    /// When `compute_grad_input` is `false` (e.g., layer 0), skips allocating and
    /// computing `grad_input` completely and returns an empty `Vec`.
    pub fn accumulate_backward_dense(
        &self,
        input: &[f32],
        output: &LayerOutput,
        local_grads: &[f32],
        compute_grad_input: bool,
        accum: &mut LayerGradients,
    ) -> Vec<f32> {
        let input_dim = self.config.input_dim;
        let mut grad_input = if compute_grad_input {
            vec![0.0f32; input_dim]
        } else {
            Vec::new()
        };

        for (i, &neuron_id) in output.active_neurons.iter().enumerate() {
            let local_grad = local_grads[i];
            if local_grad == 0.0 {
                continue;
            }
            let idx = neuron_id as usize;

            if compute_grad_input {
                axpy_simd(&mut grad_input, &self.neurons[idx].weights, local_grad);
            }

            let entry = accum
                .neurons
                .entry(neuron_id)
                .or_insert_with(|| (NeuronWeightGrad::Dense(vec![0.0f32; input_dim]), 0.0));
            entry.1 += local_grad;
            match &mut entry.0 {
                NeuronWeightGrad::Dense(gw) => {
                    axpy_simd(gw, input, local_grad);
                }
                NeuronWeightGrad::Sparse(map) => {
                    for (j, &x) in input.iter().enumerate() {
                        if x != 0.0 {
                            *map.entry(j as u32).or_insert(0.0) += local_grad * x;
                        }
                    }
                }
            }
        }

        grad_input
    }

    /// Accumulate sparse weight gradients on a sparse-input layer (e.g., layer 0),
    /// touching ONLY `input.indices`!
    pub fn accumulate_backward_sparse(
        &self,
        input: &SparseVector,
        output: &LayerOutput,
        local_grads: &[f32],
        compute_grad_input: bool,
        accum: &mut LayerGradients,
    ) -> Vec<f32> {
        let input_dim = self.config.input_dim;
        let mut grad_input = if compute_grad_input {
            vec![0.0f32; input_dim]
        } else {
            Vec::new()
        };

        for (i, &neuron_id) in output.active_neurons.iter().enumerate() {
            let local_grad = local_grads[i];
            if local_grad == 0.0 {
                continue;
            }
            let idx = neuron_id as usize;

            if compute_grad_input {
                axpy_simd(&mut grad_input, &self.neurons[idx].weights, local_grad);
            }

            let entry = accum
                .neurons
                .entry(neuron_id)
                .or_insert_with(|| (NeuronWeightGrad::Sparse(HashMap::new()), 0.0));
            entry.1 += local_grad;
            match &mut entry.0 {
                NeuronWeightGrad::Sparse(map) => {
                    for (&feat_idx, &feat_val) in input.indices.iter().zip(input.values.iter()) {
                        *map.entry(feat_idx).or_insert(0.0) += local_grad * feat_val;
                    }
                }
                NeuronWeightGrad::Dense(gw) => {
                    for (&feat_idx, &feat_val) in input.indices.iter().zip(input.values.iter()) {
                        gw[feat_idx as usize] += local_grad * feat_val;
                    }
                }
            }
        }

        grad_input
    }

    /// Apply accumulated mini-batch gradients scaled by `inv_batch_size` (`1 / B`)
    /// using `optimizer`.
    pub fn apply_gradients(
        &mut self,
        accum: LayerGradients,
        inv_batch_size: f32,
        optimizer: &dyn Optimizer,
        lr: f64,
        step: u64,
    ) {
        let mut sorted_ids: Vec<NeuronId> = accum.neurons.keys().copied().collect();
        sorted_ids.sort_unstable();

        let mut map = accum.neurons;
        for neuron_id in sorted_ids {
            let (w_grad, b_grad) = map.remove(&neuron_id).unwrap();
            let neuron = &mut self.neurons[neuron_id as usize];
            let avg_b = b_grad * inv_batch_size;
            match w_grad {
                NeuronWeightGrad::Dense(mut gw) => {
                    if inv_batch_size != 1.0 {
                        for g in &mut gw {
                            *g *= inv_batch_size;
                        }
                    }
                    optimizer.update(
                        &mut neuron.weights,
                        &gw,
                        &mut neuron.bias,
                        avg_b,
                        lr,
                        step,
                        &mut neuron.optimizer_state,
                    );
                }
                NeuronWeightGrad::Sparse(gmap) => {
                    let mut pairs: Vec<(u32, f32)> = gmap
                        .into_iter()
                        .map(|(idx, g)| (idx, g * inv_batch_size))
                        .collect();
                    pairs.sort_unstable_by_key(|&(idx, _)| idx);
                    let indices: Vec<u32> = pairs.iter().map(|&(idx, _)| idx).collect();
                    let values: Vec<f32> = pairs.iter().map(|&(_, v)| v).collect();
                    optimizer.update_sparse(
                        &mut neuron.weights,
                        &indices,
                        &values,
                        &mut neuron.bias,
                        avg_b,
                        lr,
                        step,
                        &mut neuron.optimizer_state,
                    );
                }
            }
        }
    }

    /// Backward pass taking generic `grad_output = dL/da` (applies activation
    /// derivative / O(|S|) Softmax JVP), updates active neuron weights, and
    /// returns `grad_input = dL/dx`.
    pub fn backward(
        &mut self,
        input: &[f32],
        output: &LayerOutput,
        grad_output: &[f32],
        optimizer: &dyn Optimizer,
        lr: f64,
        step: u64,
    ) -> Vec<f32> {
        let local_grads = self.compute_local_grads(output, grad_output);
        self.backward_with_local_grads(input, output, &local_grads, true, optimizer, lr, step)
    }

    /// Backward pass taking pre-activation gradients `local_grads = dL/dz`
    /// directly (for fused losses such as Softmax + Cross-Entropy or Sigmoid +
    /// BCE, never applying the activation derivative a second time).
    #[allow(clippy::too_many_arguments)]
    pub fn backward_with_local_grads(
        &mut self,
        input: &[f32],
        output: &LayerOutput,
        local_grads: &[f32],
        compute_grad_input: bool,
        optimizer: &dyn Optimizer,
        lr: f64,
        step: u64,
    ) -> Vec<f32> {
        let input_dim = self.config.input_dim;
        let mut grad_input = if compute_grad_input {
            vec![0.0f32; input_dim]
        } else {
            Vec::new()
        };

        if output.active_neurons.is_empty() {
            return grad_input;
        }

        let mut grad_weights = vec![0.0f32; input_dim];
        for (i, &neuron_id) in output.active_neurons.iter().enumerate() {
            let idx = neuron_id as usize;
            let local_grad = local_grads[i];

            if compute_grad_input {
                axpy_simd(&mut grad_input, &self.neurons[idx].weights, local_grad);
            }

            for (gw, &x) in grad_weights.iter_mut().zip(input.iter()) {
                *gw = local_grad * x;
            }

            let neuron = &mut self.neurons[idx];
            optimizer.update(
                &mut neuron.weights,
                &grad_weights,
                &mut neuron.bias,
                local_grad,
                lr,
                step,
                &mut neuron.optimizer_state,
            );
        }

        grad_input
    }

    /// Rebuild the LSH index by rehashing all neuron weights in a shuffled order
    /// (parallelized across tables) so ordered rebuilds never deterministically
    /// evict low-ID neurons from fixed-capacity buckets.
    pub fn rebuild_index(&mut self) {
        let num_neurons = self.neurons.len();
        if num_neurons == 0 || self.config.lsh.num_tables == 0 {
            self.lsh_index.clear();
            return;
        }

        self.rebuild_counter = self.rebuild_counter.wrapping_add(1);
        let shuffle_seed = splitmix64(self.seed ^ self.rebuild_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let mut order: Vec<usize> = (0..num_neurons).collect();
        fisher_yates_shuffle(&mut order, shuffle_seed);

        let refs: Vec<(NeuronId, &[f32])> = order
            .iter()
            .map(|&i| (i as NeuronId, self.neurons[i].weights.as_slice()))
            .collect();
        self.lsh_index.rebuild_from_refs(&refs);
    }
}

fn fisher_yates_shuffle(indices: &mut [usize], seed: u64) {
    let mut state = seed;
    for i in (1..indices.len()).rev() {
        state = splitmix64(state);
        let j = (state as usize) % (i + 1);
        indices.swap(i, j);
    }
}

/// Create a sampling strategy from configuration parameters.
fn create_sampling_strategy(
    sampling_type: SamplingType,
    top_k: usize,
    threshold: usize,
    seed: u64,
) -> Box<dyn SamplingStrategy> {
    match sampling_type {
        SamplingType::Vanilla => Box::new(VanillaSampling),
        SamplingType::TopK => Box::new(TopKSampling::with_seed(top_k, seed)),
        SamplingType::Threshold => Box::new(ThresholdSampling::new(threshold as u32)),
    }
}

/// Apply an activation function to a single value.
pub(crate) fn apply_activation(x: f32, act: ActivationType) -> f32 {
    match act {
        ActivationType::Relu => x.max(0.0),
        ActivationType::Sigmoid => {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        }
        ActivationType::Tanh => x.tanh(),
        ActivationType::Identity | ActivationType::Softmax => x,
    }
}

/// Compute the derivative of an activation function.
pub(crate) fn activation_derivative(pre_act: f32, post_act: f32, act: ActivationType) -> f32 {
    match act {
        ActivationType::Relu => {
            if pre_act > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        ActivationType::Sigmoid => post_act * (1.0 - post_act),
        ActivationType::Tanh => 1.0 - post_act * post_act,
        ActivationType::Identity | ActivationType::Softmax => 1.0,
    }
}

/// Apply softmax to a vector using the log-sum-exp trick for numerical stability.
pub(crate) fn apply_softmax(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }

    let max_val = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();

    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        exps.iter().map(|&e| e * inv).collect()
    } else {
        let uniform = 1.0 / values.len() as f32;
        vec![uniform; values.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LshConfig;

    fn make_hidden_config(input_dim: usize, num_neurons: usize) -> LayerConfig {
        LayerConfig {
            input_dim,
            num_neurons,
            activation: ActivationType::Relu,
            lsh: LshConfig {
                num_tables: 3,
                num_hashes: 4,
                ..LshConfig::default()
            },
            sampling: SamplingType::TopK,
            sampling_threshold: 1,
            top_k: num_neurons,
            is_output: false,
        }
    }

    fn make_output_config(input_dim: usize, num_neurons: usize) -> LayerConfig {
        LayerConfig {
            input_dim,
            num_neurons,
            activation: ActivationType::Softmax,
            lsh: LshConfig {
                num_tables: 3,
                num_hashes: 4,
                ..LshConfig::default()
            },
            sampling: SamplingType::TopK,
            sampling_threshold: 1,
            top_k: num_neurons,
            is_output: true,
        }
    }

    #[test]
    fn test_layer_new() {
        let config = make_hidden_config(4, 8);
        let layer = Layer::new(config, 42);
        assert_eq!(layer.neurons.len(), 8);
        for n in &layer.neurons {
            assert_eq!(n.dim(), 4);
        }
    }

    #[test]
    fn test_layer_forward_hidden() {
        let config = make_hidden_config(4, 8);
        let layer = Layer::new(config, 42);
        let input = vec![1.0, 0.5, -0.3, 0.2];
        let output = layer.forward(&input);

        assert_eq!(output.activations.len(), 8);
        assert!(!output.active_neurons.is_empty());
        for &a in &output.activations {
            assert!(a >= 0.0, "ReLU output should be non-negative, got {a}");
        }
    }

    #[test]
    fn test_layer_forward_output_softmax() {
        let config = make_output_config(4, 3);
        let layer = Layer::new(config, 42);
        let input = vec![1.0, 0.5, -0.3, 0.2];
        let output = layer.forward(&input);

        assert_eq!(output.activations.len(), 3);
        let active_sum: f32 = output
            .active_neurons
            .iter()
            .map(|&id| output.activations[id as usize])
            .sum();
        assert!((active_sum - 1.0).abs() < 1e-5);
        for &a in &output.activations {
            assert!((0.0..=1.0).contains(&a));
        }
    }

    #[test]
    fn test_layer_force_includes_labels_in_sparse_mode() {
        // Explicit LSH mode (dense crossover disabled) with small top_k=2 on 32 neurons.
        let mut config = make_output_config(8, 32);
        config.top_k = 2;
        config.lsh.num_tables = 4;
        config.lsh.num_hashes = 4;
        config.lsh.range_pow = 4;
        let layer = Layer::new(config, 42).with_dense_crossover(false);
        let input = vec![1.0; 8];

        let out = layer.forward_with_forced_neurons(&input, &[0, 17, 31]);
        assert!(out.active_neurons.contains(&0));
        assert!(out.active_neurons.contains(&17));
        assert!(out.active_neurons.contains(&31));
        // Softmax over active neurons must still sum to 1.0.
        let sum: f32 = out.active_neurons.iter().map(|&id| out.activations[id as usize]).sum();
        assert!((sum - 1.0).abs() < 1e-5, "softmax sum={sum}");
    }

    #[test]
    fn test_layer_dense_crossover_guard_and_opt_out() {
        // Small layer (8 neurons, L=3, K=4 -> 3*4 + 2 >= 4) triggers dense mode by default.
        let mut config = make_hidden_config(4, 8);
        config.top_k = 2;
        let mut layer = Layer::new(config, 42);
        assert!(layer.should_use_dense());

        // Opting out forces sparse LSH path.
        layer.set_dense_crossover(false);
        assert!(!layer.should_use_dense());

        // Large layer (256 neurons, L=4, K=4, top_k=16 -> 32 < 128) uses sparse LSH automatically.
        let mut large_cfg = make_hidden_config(16, 256);
        large_cfg.lsh.num_tables = 4;
        large_cfg.lsh.num_hashes = 4;
        large_cfg.lsh.range_pow = 4;
        large_cfg.top_k = 16;
        let large_layer = Layer::new(large_cfg, 42);
        assert!(!large_layer.should_use_dense());
    }

    #[test]
    fn test_softmax_jvp_o_s_matches_finite_difference() {
        // Verify O(|S|) Softmax JVP matches numerical finite differences.
        let config = make_output_config(4, 5);
        let layer = Layer::new(config, 7);
        let input = vec![0.3, -0.7, 1.1, 0.2];
        let output = layer.forward(&input);
        let grad_output = vec![0.4, -1.2, 0.7, 0.1, -0.5];

        let analytical = layer.compute_local_grads(&output, &grad_output);

        let eps = 1e-4f32;
        for i in 0..output.pre_activations.len() {
            let mut z_plus = output.pre_activations.clone();
            let mut z_minus = output.pre_activations.clone();
            z_plus[i] += eps;
            z_minus[i] -= eps;
            let s_plus = apply_softmax(&z_plus);
            let s_minus = apply_softmax(&z_minus);
            let loss_plus: f32 = s_plus
                .iter()
                .zip(output.active_neurons.iter())
                .map(|(&s, &id)| s * grad_output[id as usize])
                .sum();
            let loss_minus: f32 = s_minus
                .iter()
                .zip(output.active_neurons.iter())
                .map(|(&s, &id)| s * grad_output[id as usize])
                .sum();
            let numeric = (loss_plus - loss_minus) / (2.0 * eps);
            assert!(
                (analytical[i] - numeric).abs() < 1e-3,
                "idx {i}: analytical={} vs numeric={}",
                analytical[i],
                numeric
            );
        }
    }

    #[test]
    fn test_layer_backward() {
        let config = make_hidden_config(4, 8);
        let mut layer = Layer::new(config, 42);

        let optimizer = crate::optim::Sgd::new(0.0);
        for neuron in &mut layer.neurons {
            neuron.optimizer_state = optimizer.create_state(neuron.dim());
        }

        let input = vec![1.0, 0.5, -0.3, 0.2];
        let output = layer.forward(&input);

        let grad_output = vec![0.1; 8];
        let grad_input = layer.backward(&input, &output, &grad_output, &optimizer, 0.01, 1);

        assert_eq!(grad_input.len(), 4);
        assert!(grad_input.iter().any(|&g| g.abs() > 1e-10));
    }

    #[test]
    fn test_layer_rebuild_index_shuffles_and_works() {
        let mut config = make_hidden_config(4, 16);
        config.lsh.bucket_capacity = 4;
        config.top_k = 4;
        let mut layer = Layer::new(config, 42).with_dense_crossover(false);

        layer.neurons[0].weights = vec![10.0, 10.0, 10.0, 10.0];
        layer.rebuild_index();

        let input = vec![1.0, 0.5, -0.3, 0.2];
        let output = layer.forward(&input);
        assert_eq!(output.activations.len(), 16);
    }

    #[test]
    fn test_apply_activation_relu() {
        assert_eq!(apply_activation(1.0, ActivationType::Relu), 1.0);
        assert_eq!(apply_activation(-1.0, ActivationType::Relu), 0.0);
        assert_eq!(apply_activation(0.0, ActivationType::Relu), 0.0);
    }

    #[test]
    fn test_apply_activation_sigmoid() {
        assert!((apply_activation(0.0, ActivationType::Sigmoid) - 0.5).abs() < 1e-6);
        assert!((apply_activation(100.0, ActivationType::Sigmoid) - 1.0).abs() < 1e-6);
        assert!(apply_activation(-100.0, ActivationType::Sigmoid).abs() < 1e-6);
    }

    #[test]
    fn test_apply_activation_tanh() {
        assert!(apply_activation(0.0, ActivationType::Tanh).abs() < 1e-6);
        assert!((apply_activation(100.0, ActivationType::Tanh) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_apply_activation_identity() {
        assert_eq!(apply_activation(42.0, ActivationType::Identity), 42.0);
        assert_eq!(apply_activation(-3.25, ActivationType::Identity), -3.25);
    }

    #[test]
    fn test_activation_derivative_relu() {
        assert_eq!(activation_derivative(1.0, 1.0, ActivationType::Relu), 1.0);
        assert_eq!(activation_derivative(-1.0, 0.0, ActivationType::Relu), 0.0);
        assert_eq!(activation_derivative(0.0, 0.0, ActivationType::Relu), 0.0);
    }

    #[test]
    fn test_activation_derivative_sigmoid() {
        assert!((activation_derivative(0.0, 0.5, ActivationType::Sigmoid) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_activation_derivative_tanh() {
        assert!((activation_derivative(0.0, 0.0, ActivationType::Tanh) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_apply_softmax() {
        let result = apply_softmax(&[1.0, 2.0, 3.0]);
        assert_eq!(result.len(), 3);
        let sum: f32 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(result[0] < result[1] && result[1] < result[2]);
    }

    #[test]
    fn test_apply_softmax_empty() {
        assert!(apply_softmax(&[]).is_empty());
    }

    #[test]
    fn test_apply_softmax_single() {
        let result = apply_softmax(&[5.0]);
        assert_eq!(result.len(), 1);
        assert!((result[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_apply_softmax_numerical_stability() {
        let result = apply_softmax(&[1000.0, 1001.0, 1002.0]);
        let sum: f32 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(result.iter().all(|&x| x.is_finite()));

        let neg = apply_softmax(&[-1000.0, -999.0, -998.0]);
        let nsum: f32 = neg.iter().sum();
        assert!((nsum - 1.0).abs() < 1e-5);
        assert!(neg.iter().all(|&x| x.is_finite()));
    }
}
