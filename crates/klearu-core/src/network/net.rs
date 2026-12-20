use crate::config::{ActivationType, NetworkConfig, OptimizerType, SlideConfig};
use crate::data::Example;
use crate::lsh::RebuildScheduler;
use crate::optim::{Adam, Optimizer, Sgd};
use crate::tensor::SparseVector;

use super::layer::{activation_derivative, Layer, LayerGradients, LayerOutput};

/// Accumulated gradients across all layers of a [`Network`] for a mini-batch
/// or parallel worker chunk.
#[derive(Debug, Clone)]
pub struct BatchGradients {
    pub layers: Vec<LayerGradients>,
}

impl BatchGradients {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerGradients::new()).collect(),
        }
    }

    /// Merge another worker's `BatchGradients` into `self`.
    pub fn merge(&mut self, other: BatchGradients) {
        debug_assert_eq!(self.layers.len(), other.layers.len());
        for (dst, src) in self.layers.iter_mut().zip(other.layers.into_iter()) {
            dst.merge(src);
        }
    }
}

/// A SLIDE neural network: a stack of layers with LSH-accelerated forward
/// and backward passes.
pub struct Network {
    pub layers: Vec<Layer>,
    pub config: NetworkConfig,
    pub step: u64,
    pub rebuild_scheduler: RebuildScheduler,
}

impl Network {
    /// Create a new network from the SLIDE configuration.
    pub fn new(config: SlideConfig) -> Self {
        let seed = config.seed;
        let net_config = config.network;

        let layers: Vec<Layer> = net_config
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer_config)| {
                Layer::new(layer_config.clone(), seed.wrapping_add(i as u64 * 100_000))
            })
            .collect();

        let (rebuild_base, rebuild_decay) = if let Some(first) = net_config.layers.first() {
            (first.lsh.rebuild_interval_base, first.lsh.rebuild_decay)
        } else {
            (100, 0.1)
        };

        let rebuild_scheduler = RebuildScheduler::new(rebuild_base, rebuild_decay);

        let optimizer = create_optimizer(&net_config);
        let mut network = Self {
            layers,
            config: net_config,
            step: 0,
            rebuild_scheduler,
        };

        for layer in &mut network.layers {
            for neuron in &mut layer.neurons {
                neuron.optimizer_state = optimizer.create_state(neuron.dim());
            }
        }

        network
    }

    /// Forward pass through all layers for a dense input.
    pub fn forward(&self, input: &[f32]) -> Vec<LayerOutput> {
        let mut outputs: Vec<LayerOutput> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_input: &[f32] = if i == 0 {
                input
            } else {
                &outputs[i - 1].activations
            };
            let output = layer.forward(layer_input);
            outputs.push(output);
        }
        outputs
    }

    /// End-to-end sparse forward pass keeping layer 0's input as [`SparseVector`].
    pub fn forward_sparse(&self, input: &SparseVector) -> Vec<LayerOutput> {
        let mut outputs: Vec<LayerOutput> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let output = if i == 0 {
                layer.forward_sparse(input)
            } else {
                layer.forward(&outputs[i - 1].activations)
            };
            outputs.push(output);
        }
        outputs
    }

    /// Training forward pass keeping layer 0 sparse and force-including
    /// ground-truth `labels` in the output layer's `active_neurons` so missed
    /// true classes always receive gradients.
    pub fn forward_train(&self, input: &SparseVector, labels: &[u32]) -> Vec<LayerOutput> {
        let num_layers = self.layers.len();
        let mut outputs: Vec<LayerOutput> = Vec::with_capacity(num_layers);
        for (i, layer) in self.layers.iter().enumerate() {
            let is_last = i + 1 == num_layers;
            let forced: &[u32] = if is_last { labels } else { &[] };
            let output = if i == 0 {
                layer.forward_sparse_with_forced_neurons(input, forced)
            } else {
                layer.forward_with_forced_neurons(&outputs[i - 1].activations, forced)
            };
            outputs.push(output);
        }
        outputs
    }

    /// Accumulate sparse/dense mini-batch gradients over a slice of examples
    /// without mutating weights (safe to run concurrently across threads under
    /// a shared `&Network` reference).
    ///
    /// Returns `(accumulated_gradients, total_loss_sum)`.
    pub fn accumulate_chunk_gradients(&self, examples: &[&Example]) -> (BatchGradients, f64) {
        let num_layers = self.layers.len();
        let mut batch_grads = BatchGradients::new(num_layers);
        if num_layers == 0 || examples.is_empty() {
            return (batch_grads, 0.0);
        }

        let output_activation = self.layers[num_layers - 1].config.activation;
        let mut total_loss = 0.0f64;

        for example in examples {
            let outputs = self.forward_train(&example.features, &example.labels);
            let last_output = &outputs[num_layers - 1];

            // Fused output loss & exact dL/dz (NEVER multiplies by Softmax Jacobian twice!).
            let (loss, output_local_grads) =
                compute_output_loss_and_local_grads(last_output, &example.labels, output_activation);
            total_loss += loss as f64;

            // Backpropagate from output layer down to layer 0.
            // Skip computing/allocating grad_input on layer 0 (`compute_grad_input = i > 0`).
            let mut grad_for_prev: Vec<f32> = Vec::new();
            for i in (0..num_layers).rev() {
                let compute_grad_input = i > 0;
                let layer = &self.layers[i];
                let local_grads: Vec<f32> = if i == num_layers - 1 {
                    output_local_grads.clone()
                } else {
                    layer.compute_local_grads(&outputs[i], &grad_for_prev)
                };

                grad_for_prev = if i == 0 {
                    layer.accumulate_backward_sparse(
                        &example.features,
                        &outputs[0],
                        &local_grads,
                        compute_grad_input,
                        &mut batch_grads.layers[0],
                    )
                } else {
                    layer.accumulate_backward_dense(
                        &outputs[i - 1].activations,
                        &outputs[i],
                        &local_grads,
                        compute_grad_input,
                        &mut batch_grads.layers[i],
                    )
                };
            }
        }

        (batch_grads, total_loss)
    }

    /// Apply accumulated mini-batch gradients to the network, increment `step`
    /// BEFORE optimizer updates, and trigger scheduled LSH rebuilds.
    pub fn apply_batch_gradients(&mut self, grads: BatchGradients, batch_len: usize, lr: f64) {
        if self.layers.is_empty() || batch_len == 0 {
            return;
        }

        // Increment step BEFORE applying optimizer updates so step 1 is never 0.
        self.step = self.step.saturating_add(1);
        let step = self.step;
        let inv_batch_size = 1.0 / batch_len as f32;
        let optimizer = create_optimizer(&self.config);

        for (layer, layer_grads) in self.layers.iter_mut().zip(grads.layers.into_iter()) {
            layer.apply_gradients(layer_grads, inv_batch_size, &*optimizer, lr, step);
        }

        if self.rebuild_scheduler.should_rebuild(step) {
            for layer in &mut self.layers {
                layer.rebuild_index();
            }
        }
    }

    /// Train on examples using true mini-batch gradient accumulation honoring
    /// `self.config.batch_size`, returning the sample-weighted average loss.
    pub fn train_step(&mut self, examples: &[&Example], lr: f64) -> f32 {
        if examples.is_empty() || self.layers.is_empty() {
            return 0.0;
        }

        let mb_size = self.config.batch_size.max(1);
        let mut total_loss = 0.0f64;

        for chunk in examples.chunks(mb_size) {
            let (grads, chunk_loss) = self.accumulate_chunk_gradients(chunk);
            total_loss += chunk_loss;
            self.apply_batch_gradients(grads, chunk.len(), lr);
        }

        (total_loss / examples.len() as f64) as f32
    }

    /// Predict output for a dense input. Returns empty `Vec` if network has no layers.
    pub fn predict(&self, input: &[f32]) -> Vec<f32> {
        if self.layers.is_empty() {
            return Vec::new();
        }
        let outputs = self.forward(input);
        outputs.last().map(|o| o.activations.clone()).unwrap_or_default()
    }

    /// Predict output for a sparse input without densifying layer 0.
    pub fn predict_sparse(&self, input: &SparseVector) -> Vec<f32> {
        if self.layers.is_empty() {
            return Vec::new();
        }
        let outputs = self.forward_sparse(input);
        outputs.last().map(|o| o.activations.clone()).unwrap_or_default()
    }

    /// Predict the top-k labels with their scores, sorted by score descending.
    pub fn predict_top_k(&self, input: &[f32], k: usize) -> Vec<(u32, f32)> {
        let output = self.predict(input);

        let mut indexed: Vec<(u32, f32)> = output
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();

        indexed.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        indexed.truncate(k);
        indexed
    }
}

/// Deduplicate and validate ground-truth labels against `num_outputs`.
fn valid_unique_labels(labels: &[u32], num_outputs: usize) -> Vec<u32> {
    let mut uniq: Vec<u32> = labels
        .iter()
        .copied()
        .filter(|&l| (l as usize) < num_outputs)
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    uniq
}

/// Compute cross-entropy loss over active neurons for Softmax classification.
pub fn compute_loss(output: &LayerOutput, labels: &[u32]) -> f32 {
    if labels.is_empty() || output.activations.is_empty() {
        return 0.0;
    }

    let eps = 1e-7_f32;
    let mut loss = 0.0_f32;
    let mut count = 0usize;

    for &label in labels {
        let idx = label as usize;
        if idx >= output.activations.len() {
            continue;
        }
        let prob = if output.active_neurons.contains(&label) {
            output.activations[idx].max(eps)
        } else {
            eps
        };
        loss -= prob.ln();
        count += 1;
    }

    if count == 0 {
        0.0
    } else {
        loss / count as f32
    }
}

/// Compute numerically stable multi-label Binary Cross-Entropy loss summed over
/// active neurons for a [`ActivationType::Sigmoid`] output layer.
///
/// Exact loss per active neuron `i`:
/// `max(z_i, 0) - z_i * y_i + ln(1 + exp(-|z_i|))`
/// whose exact gradient w.r.t. logit `z_i` is `sigmoid(z_i) - y_i`.
pub fn compute_bce_loss(output: &LayerOutput, labels: &[u32]) -> f32 {
    let num_outputs = output.activations.len();
    let valid = valid_unique_labels(labels, num_outputs);
    let mut loss = 0.0f32;
    for (i, &id) in output.active_neurons.iter().enumerate() {
        let z = output.pre_activations[i];
        let y = if valid.binary_search(&id).is_ok() {
            1.0f32
        } else {
            0.0f32
        };
        loss += z.max(0.0) - z * y + (-z.abs()).exp().ln_1p();
    }
    loss
}

/// Compute exact `(loss, local_grads = dL/dz)` for the output layer using fused
/// loss+activation derivatives (never multiplying by the Softmax Jacobian or
/// Sigmoid derivative twice!).
pub(crate) fn compute_output_loss_and_local_grads(
    output: &LayerOutput,
    labels: &[u32],
    activation: ActivationType,
) -> (f32, Vec<f32>) {
    let n_active = output.active_neurons.len();
    let num_outputs = output.activations.len();
    if n_active == 0 {
        return (0.0, Vec::new());
    }

    match activation {
        ActivationType::Softmax => {
            let valid = valid_unique_labels(labels, num_outputs);
            if valid.is_empty() {
                return (0.0, vec![0.0; n_active]);
            }

            // Numerically stable log-softmax directly on active logits.
            let max_z = output
                .pre_activations
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = output
                .pre_activations
                .iter()
                .map(|&z| (z - max_z).exp())
                .sum();
            let log_sum_exp = max_z + sum_exp.ln();

            let label_weight = 1.0 / valid.len() as f32;
            let mut loss = 0.0f32;
            let mut local_grads = Vec::with_capacity(n_active);

            for (i, &id) in output.active_neurons.iter().enumerate() {
                let z = output.pre_activations[i];
                let log_p = z - log_sum_exp;
                let p = log_p.exp();
                let y = if valid.binary_search(&id).is_ok() {
                    loss -= label_weight * log_p;
                    label_weight
                } else {
                    0.0
                };
                // Fused Cross-Entropy + Softmax gradient w.r.t. logit z_i: dL/dz_i = p_i - y_i.
                local_grads.push(p - y);
            }

            (loss, local_grads)
        }
        ActivationType::Sigmoid => {
            let valid = valid_unique_labels(labels, num_outputs);
            let mut loss = 0.0f32;
            let mut local_grads = Vec::with_capacity(n_active);

            for (i, &id) in output.active_neurons.iter().enumerate() {
                let z = output.pre_activations[i];
                let p = output.activations[id as usize];
                let y = if valid.binary_search(&id).is_ok() {
                    1.0f32
                } else {
                    0.0f32
                };
                loss += z.max(0.0) - z * y + (-z.abs()).exp().ln_1p();
                // Fused BCE + Sigmoid gradient w.r.t. logit z_i: dL/dz_i = p_i - y_i.
                local_grads.push(p - y);
            }

            (loss, local_grads)
        }
        other => {
            // Squared error fallback: L = 0.5 * sum_i (a_i - y_i)^2.
            let valid = valid_unique_labels(labels, num_outputs);
            let mut loss = 0.0f32;
            let mut local_grads = Vec::with_capacity(n_active);
            for (i, &id) in output.active_neurons.iter().enumerate() {
                let a = output.activations[id as usize];
                let y = if valid.binary_search(&id).is_ok() {
                    1.0f32
                } else {
                    0.0f32
                };
                let diff = a - y;
                loss += 0.5 * diff * diff;
                local_grads.push(diff * activation_derivative(output.pre_activations[i], a, other));
            }
            (loss, local_grads)
        }
    }
}

/// Create the appropriate optimizer from network config.
fn create_optimizer(config: &NetworkConfig) -> Box<dyn Optimizer> {
    match config.optimizer {
        OptimizerType::Sgd => Box::new(Sgd::new(0.9)),
        OptimizerType::Adam => Box::new(Adam::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::*;
    use crate::network::layer::NeuronWeightGrad;

    fn make_tiny_config() -> SlideConfig {
        SlideConfig {
            network: NetworkConfig {
                layers: vec![
                    LayerConfig {
                        input_dim: 4,
                        num_neurons: 8,
                        activation: ActivationType::Relu,
                        lsh: LshConfig {
                            num_tables: 3,
                            num_hashes: 4,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 8,
                        is_output: false,
                    },
                    LayerConfig {
                        input_dim: 8,
                        num_neurons: 3,
                        activation: ActivationType::Softmax,
                        lsh: LshConfig {
                            num_tables: 3,
                            num_hashes: 4,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 3,
                        is_output: true,
                    },
                ],
                optimizer: OptimizerType::Sgd,
                learning_rate: 0.01,
                batch_size: 4,
                num_threads: 1,
            },
            seed: 42,
            hogwild: false,
        }
    }

    #[test]
    fn test_network_new() {
        let config = make_tiny_config();
        let net = Network::new(config);
        assert_eq!(net.layers.len(), 2);
        assert_eq!(net.layers[0].neurons.len(), 8);
        assert_eq!(net.layers[1].neurons.len(), 3);
        assert_eq!(net.step, 0);
    }

    #[test]
    fn test_empty_layers_guarded() {
        let config = SlideConfig {
            network: NetworkConfig {
                layers: vec![],
                ..NetworkConfig::default()
            },
            seed: 42,
            hogwild: false,
        };
        let mut net = Network::new(config);
        let example = Example::new(vec![1.0, 2.0], vec![0]);
        assert_eq!(net.train_step(&[&example], 0.01), 0.0);
        assert!(net.forward(&[1.0, 2.0]).is_empty());
        assert!(net.predict(&[1.0, 2.0]).is_empty());
        assert!(net.predict_top_k(&[1.0, 2.0], 3).is_empty());
    }

    #[test]
    fn test_network_forward_output_dimension() {
        let config = make_tiny_config();
        let net = Network::new(config);
        let input = vec![1.0, 0.5, -0.3, 0.2];
        let outputs = net.forward(&input);

        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].activations.len(), 8);
        assert_eq!(outputs[1].activations.len(), 3);
    }

    #[test]
    fn test_network_predict() {
        let config = make_tiny_config();
        let net = Network::new(config);
        let input = vec![1.0, 0.5, -0.3, 0.2];
        let prediction = net.predict(&input);

        assert_eq!(prediction.len(), 3);
        for &v in &prediction {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_network_predict_top_k() {
        let config = make_tiny_config();
        let net = Network::new(config);
        let input = vec![1.0, 0.5, -0.3, 0.2];
        let top = net.predict_top_k(&input, 2);

        assert_eq!(top.len(), 2);
        assert!(top[0].1 >= top[1].1);
    }

    #[test]
    fn test_network_train_step_returns_finite_loss() {
        let config = make_tiny_config();
        let mut net = Network::new(config);
        let example = Example::new(vec![1.0, 0.5, -0.3, 0.2], vec![1]);
        let loss = net.train_step(&[&example], 0.01);

        assert!(loss.is_finite());
        assert!(loss >= 0.0);
    }

    #[test]
    fn test_network_real_loss_convergence_softmax() {
        // Real convergence test: loss must drop well below 0.2 * loss_before!
        let mut config = make_tiny_config();
        config.network.optimizer = OptimizerType::Adam;
        let mut net = Network::new(config);

        let examples: Vec<Example> = vec![
            Example::new(vec![1.0, 0.0, 0.0, 0.0], vec![0]),
            Example::new(vec![0.0, 1.0, 0.0, 0.0], vec![1]),
            Example::new(vec![0.0, 0.0, 1.0, 0.0], vec![2]),
            Example::new(vec![0.9, 0.1, 0.0, 0.0], vec![0]),
        ];
        let refs: Vec<&Example> = examples.iter().collect();

        let loss_before = net.train_step(&refs, 0.05);
        let mut loss_after = loss_before;
        for _ in 0..80 {
            loss_after = net.train_step(&refs, 0.05);
        }

        assert!(loss_after.is_finite());
        assert!(
            loss_after < 0.2 * loss_before,
            "Softmax CE network failed to converge: before={loss_before:.4}, after={loss_after:.4}"
        );
    }

    #[test]
    fn test_network_real_loss_convergence_sigmoid_multilabel_bce() {
        let mut config = make_tiny_config();
        config.network.layers[1].activation = ActivationType::Sigmoid;
        config.network.optimizer = OptimizerType::Adam;
        let mut net = Network::new(config);

        let examples: Vec<Example> = vec![
            Example::new(vec![1.0, 0.0, 0.0, 0.0], vec![0, 2]),
            Example::new(vec![0.0, 1.0, 0.0, 0.0], vec![1]),
            Example::new(vec![0.0, 0.0, 1.0, 0.0], vec![1, 2]),
            Example::new(vec![0.0, 0.0, 0.0, 1.0], vec![0]),
        ];
        let refs: Vec<&Example> = examples.iter().collect();

        let loss_before = net.train_step(&refs, 0.05);
        let mut loss_after = loss_before;
        for _ in 0..100 {
            loss_after = net.train_step(&refs, 0.05);
        }

        assert!(loss_after.is_finite());
        assert!(
            loss_after < 0.2 * loss_before,
            "Sigmoid BCE network failed to converge: before={loss_before:.4}, after={loss_after:.4}"
        );
    }

    #[test]
    fn test_finite_difference_gradient_check_softmax_and_sigmoid() {
        for out_act in [ActivationType::Softmax, ActivationType::Sigmoid] {
            let mut config = make_tiny_config();
            // Use Tanh on hidden layer so loss is smooth everywhere for central finite differences.
            config.network.layers[0].activation = ActivationType::Tanh;
            config.network.layers[1].activation = out_act;
            let mut net = Network::new(config);

            let example = Example::new(vec![0.6, -0.4, 0.9, -0.2], vec![0, 2]);
            let (grads, _) = net.accumulate_chunk_gradients(&[&example]);

            let eval_loss = |n: &Network| -> f32 {
                let outs = n.forward_train(&example.features, &example.labels);
                let (l, _) = compute_output_loss_and_local_grads(
                    outs.last().unwrap(),
                    &example.labels,
                    out_act,
                );
                l
            };

            let eps = 1e-3f32;
            for layer_idx in 0..net.layers.len() {
                for nid in 0..net.layers[layer_idx].neurons.len() {
                    let (w_grad, b_grad) = grads.layers[layer_idx]
                        .neurons
                        .get(&(nid as u32))
                        .expect("all dense neurons should have grads");

                    // Check bias gradient.
                    let orig_b = net.layers[layer_idx].neurons[nid].bias;
                    net.layers[layer_idx].neurons[nid].bias = orig_b + eps;
                    let lp = eval_loss(&net);
                    net.layers[layer_idx].neurons[nid].bias = orig_b - eps;
                    let lm = eval_loss(&net);
                    net.layers[layer_idx].neurons[nid].bias = orig_b;
                    let num_b = (lp - lm) / (2.0 * eps);
                    assert!(
                        (b_grad - num_b).abs() < 2e-3,
                        "{out_act:?} layer={layer_idx} nid={nid} bias grad mismatch: analytical={b_grad} numeric={num_b}"
                    );

                    // Check each weight gradient.
                    let dim = net.layers[layer_idx].neurons[nid].weights.len();
                    for j in 0..dim {
                        let anal_w = match w_grad {
                            NeuronWeightGrad::Dense(v) => v[j],
                            NeuronWeightGrad::Sparse(m) => m.get(&(j as u32)).copied().unwrap_or(0.0),
                        };
                        let orig_w = net.layers[layer_idx].neurons[nid].weights[j];
                        net.layers[layer_idx].neurons[nid].weights[j] = orig_w + eps;
                        let lp = eval_loss(&net);
                        net.layers[layer_idx].neurons[nid].weights[j] = orig_w - eps;
                        let lm = eval_loss(&net);
                        net.layers[layer_idx].neurons[nid].weights[j] = orig_w;
                        let num_w = (lp - lm) / (2.0 * eps);
                        assert!(
                            (anal_w - num_w).abs() < 2e-3,
                            "{out_act:?} layer={layer_idx} nid={nid} w[{j}] grad mismatch: analytical={anal_w} numeric={num_w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_minibatch_honors_batch_size_and_step_timing() {
        let mut config = make_tiny_config();
        config.network.batch_size = 2;
        let mut net = Network::new(config);

        let examples: Vec<Example> = (0..5)
            .map(|i| Example::new(vec![1.0, i as f32 * 0.2, -0.3, 0.1], vec![i % 3]))
            .collect();
        let refs: Vec<&Example> = examples.iter().collect();

        assert_eq!(net.step, 0);
        // 5 examples with batch_size=2 => 3 mini-batches (2, 2, 1) => 3 optimizer steps.
        let loss = net.train_step(&refs, 0.01);
        assert!(loss.is_finite());
        assert_eq!(net.step, 3);
    }

    #[test]
    fn test_network_train_step_increments_step() {
        let config = make_tiny_config();
        let mut net = Network::new(config);
        let example = Example::new(vec![1.0, 0.5, -0.3, 0.2], vec![0]);

        assert_eq!(net.step, 0);
        net.train_step(&[&example], 0.01);
        assert_eq!(net.step, 1);
        net.train_step(&[&example], 0.01);
        assert_eq!(net.step, 2);
    }

    #[test]
    fn test_network_train_step_empty_batch() {
        let config = make_tiny_config();
        let mut net = Network::new(config);
        assert_eq!(net.train_step(&[], 0.01), 0.0);
    }

    #[test]
    fn test_compute_loss_single_label() {
        let output = LayerOutput {
            activations: vec![0.1, 0.7, 0.2],
            active_neurons: vec![0, 1, 2],
            pre_activations: vec![0.0, 0.0, 0.0],
        };
        let loss = compute_loss(&output, &[1]);
        let expected = -(0.7_f32.ln());
        assert!((loss - expected).abs() < 1e-4);
    }

    #[test]
    fn test_compute_loss_multi_label() {
        let output = LayerOutput {
            activations: vec![0.3, 0.5, 0.2],
            active_neurons: vec![0, 1, 2],
            pre_activations: vec![0.0, 0.0, 0.0],
        };
        let loss = compute_loss(&output, &[0, 1]);
        let expected = (-(0.3_f32.ln()) + -(0.5_f32.ln())) / 2.0;
        assert!((loss - expected).abs() < 1e-4);
    }

    #[test]
    fn test_compute_loss_empty_labels() {
        let output = LayerOutput {
            activations: vec![0.5, 0.5],
            active_neurons: vec![0, 1],
            pre_activations: vec![0.0, 0.0],
        };
        assert_eq!(compute_loss(&output, &[]), 0.0);
    }

    #[test]
    fn test_compute_loss_inactive_label() {
        let output = LayerOutput {
            activations: vec![0.5, 0.5, 0.0],
            active_neurons: vec![0, 1],
            pre_activations: vec![0.0, 0.0],
        };
        let loss = compute_loss(&output, &[2]);
        let expected = -(1e-7_f32.ln());
        assert!((loss - expected).abs() < 1.0);
    }

    #[test]
    fn test_sparse_layer0_only_updates_nonzero_input_weights() {
        // Verify layer 0 keeps inputs sparse and never modifies weights at zero feature indices!
        let config = SlideConfig {
            network: NetworkConfig {
                layers: vec![
                    LayerConfig {
                        input_dim: 64,
                        num_neurons: 8,
                        activation: ActivationType::Relu,
                        lsh: LshConfig {
                            num_tables: 4,
                            num_hashes: 4,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 8,
                        is_output: false,
                    },
                    LayerConfig {
                        input_dim: 8,
                        num_neurons: 4,
                        activation: ActivationType::Softmax,
                        lsh: LshConfig {
                            num_tables: 4,
                            num_hashes: 4,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 4,
                        is_output: true,
                    },
                ],
                optimizer: OptimizerType::Adam,
                learning_rate: 0.01,
                batch_size: 4,
                num_threads: 1,
            },
            seed: 42,
            hogwild: false,
        };
        let mut net = Network::new(config);
        let orig_w: Vec<Vec<f32>> = net.layers[0]
            .neurons
            .iter()
            .map(|n| n.weights.clone())
            .collect();

        // Only features 3 and 41 are non-zero.
        let example = Example {
            features: SparseVector::from_pairs(64, vec![(3, 1.5), (41, -2.0)]),
            labels: vec![2],
        };
        let loss = net.train_step(&[&example], 0.05);
        assert!(loss.is_finite());

        for (n_idx, neuron) in net.layers[0].neurons.iter().enumerate() {
            for j in 0..64 {
                if j != 3 && j != 41 {
                    assert_eq!(
                        neuron.weights[j], orig_w[n_idx][j],
                        "layer 0 weight [{n_idx}][{j}] for zero input feature must not be modified"
                    );
                }
            }
        }
    }

    #[test]
    fn test_network_with_adam_optimizer() {
        let mut config = make_tiny_config();
        config.network.optimizer = OptimizerType::Adam;
        let mut net = Network::new(config);
        let example = Example::new(vec![1.0, 0.5, -0.3, 0.2], vec![0]);
        let loss = net.train_step(&[&example], 0.001);
        assert!(loss.is_finite());
    }

    #[test]
    fn test_network_multiple_labels() {
        let config = make_tiny_config();
        let mut net = Network::new(config);
        let example = Example::new(vec![1.0, 0.5, -0.3, 0.2], vec![0, 2]);
        let loss = net.train_step(&[&example], 0.01);
        assert!(loss.is_finite() && loss >= 0.0);
    }

    #[test]
    fn test_sparse_lsh_forced_labels_convergence() {
        // Explicit sparse LSH training (crossover disabled) on a 64-class output layer
        // with top_k=4 so LSH initially misses most classes; forced-label inclusion
        // guarantees true classes always receive gradients and loss converges!
        let config = SlideConfig {
            network: NetworkConfig {
                layers: vec![
                    LayerConfig {
                        input_dim: 16,
                        num_neurons: 32,
                        activation: ActivationType::Relu,
                        lsh: LshConfig {
                            num_tables: 6,
                            range_pow: 4,
                            num_hashes: 4,
                            bucket_capacity: 32,
                            rebuild_interval_base: 10,
                            rebuild_decay: 0.0,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 8,
                        is_output: false,
                    },
                    LayerConfig {
                        input_dim: 32,
                        num_neurons: 64,
                        activation: ActivationType::Softmax,
                        lsh: LshConfig {
                            num_tables: 6,
                            range_pow: 4,
                            num_hashes: 4,
                            bucket_capacity: 32,
                            rebuild_interval_base: 10,
                            rebuild_decay: 0.0,
                            ..LshConfig::default()
                        },
                        sampling: SamplingType::TopK,
                        sampling_threshold: 1,
                        top_k: 4,
                        is_output: true,
                    },
                ],
                optimizer: OptimizerType::Adam,
                learning_rate: 0.03,
                batch_size: 4,
                num_threads: 1,
            },
            seed: 42,
            hogwild: false,
        };
        let mut net = Network::new(config);
        for layer in &mut net.layers {
            layer.set_dense_crossover(false);
        }

        let examples: Vec<Example> = vec![
            Example {
                features: SparseVector::from_pairs(16, vec![(0, 1.0), (1, 0.5)]),
                labels: vec![5],
            },
            Example {
                features: SparseVector::from_pairs(16, vec![(4, 1.0), (5, 0.5)]),
                labels: vec![23],
            },
            Example {
                features: SparseVector::from_pairs(16, vec![(8, 1.0), (9, 0.5)]),
                labels: vec![47],
            },
            Example {
                features: SparseVector::from_pairs(16, vec![(12, 1.0), (13, 0.5)]),
                labels: vec![63],
            },
        ];
        let refs: Vec<&Example> = examples.iter().collect();

        // Confirm forward_train force-includes ground-truth labels even under sparse LSH.
        let outs = net.forward_train(&examples[0].features, &examples[0].labels);
        assert!(outs[1].active_neurons.contains(&5));

        let loss_before = net.train_step(&refs, 0.03);
        let mut loss_after = loss_before;
        for _ in 0..80 {
            loss_after = net.train_step(&refs, 0.03);
        }
        assert!(
            loss_after < 0.2 * loss_before,
            "sparse LSH network with forced labels failed to converge: before={loss_before:.4}, after={loss_after:.4}"
        );
    }

    #[test]
    fn test_network_deterministic_with_same_seed() {
        let net1 = Network::new(make_tiny_config());
        let net2 = Network::new(make_tiny_config());

        let input = vec![1.0, 0.5, -0.3, 0.2];
        let pred1 = net1.predict(&input);
        let pred2 = net2.predict(&input);

        for (a, b) in pred1.iter().zip(pred2.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
