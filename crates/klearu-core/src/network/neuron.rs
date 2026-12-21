use klearu_accel::simd::dense_dot_dense_simd;

use crate::config::ActivationType;
use crate::optim::OptimizerState;
use crate::tensor::SparseVector;

/// A single neuron with a weight vector, bias, and optimizer state.
#[derive(Debug, Clone)]
pub struct Neuron {
    pub weights: Vec<f32>,
    pub bias: f32,
    pub optimizer_state: OptimizerState,
}

impl Neuron {
    /// Create a new neuron with He (Kaiming) initialization:
    /// weights drawn from `N(0, sqrt(2 / dim))`.
    pub fn new(dim: usize) -> Self {
        Self::new_with_seed(dim, rand::random::<u64>())
    }

    /// Create a new neuron with deterministic He (Kaiming) initialization:
    /// weights drawn from `N(0, sqrt(2 / dim))` using the given seed.
    pub fn new_with_seed(dim: usize, seed: u64) -> Self {
        let stddev = if dim > 0 {
            (2.0 / dim as f64).sqrt() as f32
        } else {
            1.0
        };
        Self::new_normal(dim, stddev, seed)
    }

    /// Create a new neuron with deterministic Glorot / Xavier normal
    /// initialization: weights drawn from `N(0, sqrt(2 / (fan_in + fan_out)))`.
    pub fn new_xavier(fan_in: usize, fan_out: usize, seed: u64) -> Self {
        let denom = fan_in.saturating_add(fan_out);
        let stddev = if denom > 0 {
            (2.0 / denom as f64).sqrt() as f32
        } else {
            1.0
        };
        Self::new_normal(fan_in, stddev, seed)
    }

    /// Create a new neuron using the appropriate initialization for `activation`:
    /// - [`ActivationType::Relu`]: He / Kaiming `N(0, sqrt(2 / fan_in))`.
    /// - [`ActivationType::Sigmoid`], [`ActivationType::Tanh`],
    ///   [`ActivationType::Softmax`], [`ActivationType::Identity`]:
    ///   Glorot / Xavier `N(0, sqrt(2 / (fan_in + fan_out)))`.
    pub fn new_for_activation(
        fan_in: usize,
        fan_out: usize,
        activation: ActivationType,
        seed: u64,
    ) -> Self {
        match activation {
            ActivationType::Relu => Self::new_with_seed(fan_in, seed),
            ActivationType::Sigmoid
            | ActivationType::Tanh
            | ActivationType::Softmax
            | ActivationType::Identity => Self::new_xavier(fan_in, fan_out, seed),
        }
    }

    fn new_normal(dim: usize, stddev: f32, seed: u64) -> Self {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};

        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let normal = Normal::new(0.0f32, stddev).unwrap();
        let weights: Vec<f32> = (0..dim).map(|_| normal.sample(&mut rng)).collect();

        Self {
            weights,
            bias: 0.0,
            optimizer_state: OptimizerState::None,
        }
    }

    /// Compute the forward pass: `dot(weights, input) + bias` (SIMD-accelerated).
    #[inline]
    pub fn forward(&self, input: &[f32]) -> f32 {
        debug_assert_eq!(
            self.weights.len(),
            input.len(),
            "input dim {} != weight dim {}",
            input.len(),
            self.weights.len(),
        );
        dense_dot_dense_simd(&self.weights, input) + self.bias
    }

    /// Compute the forward pass for a sparse input (SIMD gather dot + bias).
    #[inline]
    pub fn forward_sparse(&self, input: &SparseVector) -> f32 {
        input.dot_dense(&self.weights) + self.bias
    }

    /// The dimensionality (number of weights) of this neuron.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weights.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neuron_new_with_seed_deterministic() {
        let n1 = Neuron::new_with_seed(10, 42);
        let n2 = Neuron::new_with_seed(10, 42);
        assert_eq!(n1.weights, n2.weights);
        assert_eq!(n1.bias, n2.bias);
    }

    #[test]
    fn test_neuron_new_with_seed_different_seeds() {
        let n1 = Neuron::new_with_seed(10, 42);
        let n2 = Neuron::new_with_seed(10, 43);
        assert_ne!(n1.weights, n2.weights);
    }

    #[test]
    fn test_neuron_dim() {
        let n = Neuron::new_with_seed(16, 0);
        assert_eq!(n.dim(), 16);
    }

    #[test]
    fn test_neuron_dim_zero() {
        let n = Neuron::new_with_seed(0, 0);
        assert_eq!(n.dim(), 0);
    }

    #[test]
    fn test_neuron_he_and_xavier_scales() {
        // He init: stddev = sqrt(2 / fan_in) = sqrt(2 / 1000) ~ 0.04472
        let n_he = Neuron::new_for_activation(1000, 1000, ActivationType::Relu, 42);
        let std_he = {
            let mean: f32 = n_he.weights.iter().sum::<f32>() / n_he.weights.len() as f32;
            (n_he.weights.iter().map(|w| (w - mean).powi(2)).sum::<f32>()
                / n_he.weights.len() as f32)
                .sqrt()
        };
        assert!(
            (std_he - (2.0f32 / 1000.0).sqrt()).abs() < 0.01,
            "He stddev {std_he} not close to sqrt(2/1000)"
        );

        // Xavier init: stddev = sqrt(2 / (fan_in + fan_out)) = sqrt(2 / 2000) ~ 0.03162
        let n_xav = Neuron::new_for_activation(1000, 1000, ActivationType::Tanh, 42);
        let std_xav = {
            let mean: f32 = n_xav.weights.iter().sum::<f32>() / n_xav.weights.len() as f32;
            (n_xav.weights.iter().map(|w| (w - mean).powi(2)).sum::<f32>()
                / n_xav.weights.len() as f32)
                .sqrt()
        };
        assert!(
            (std_xav - (2.0f32 / 2000.0).sqrt()).abs() < 0.01,
            "Xavier stddev {std_xav} not close to sqrt(2/2000)"
        );
        assert!(std_he > std_xav, "He variance should exceed Xavier variance for equal fan_in/fan_out");
    }

    #[test]
    fn test_neuron_forward() {
        let mut n = Neuron::new_with_seed(3, 0);
        n.weights = vec![1.0, 2.0, 3.0];
        n.bias = 0.5;

        let input = [1.0, 1.0, 1.0];
        assert!((n.forward(&input) - 6.5).abs() < 1e-6);
    }

    #[test]
    fn test_neuron_forward_zero_input() {
        let mut n = Neuron::new_with_seed(3, 0);
        n.weights = vec![1.0, 2.0, 3.0];
        n.bias = 0.5;

        let input = [0.0, 0.0, 0.0];
        assert!((n.forward(&input) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_neuron_forward_sparse() {
        let mut n = Neuron::new_with_seed(5, 0);
        n.weights = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        n.bias = 1.0;

        let sparse = SparseVector::from_pairs(5, vec![(1, 3.0), (3, 2.0)]);
        assert!((n.forward_sparse(&sparse) - 15.0).abs() < 1e-6);
    }

    #[test]
    fn test_neuron_forward_sparse_empty() {
        let mut n = Neuron::new_with_seed(5, 0);
        n.weights = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        n.bias = 1.0;

        let sparse = SparseVector::new(5);
        assert!((n.forward_sparse(&sparse) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_neuron_forward_dense_sparse_agree() {
        let n = Neuron::new_with_seed(10, 99);

        let dense = vec![0.0, 1.0, 0.0, -2.0, 0.0, 0.5, 0.0, 0.0, 3.0, 0.0];
        let sparse = SparseVector::from_dense(&dense);

        let f_dense = n.forward(&dense);
        let f_sparse = n.forward_sparse(&sparse);

        assert!((f_dense - f_sparse).abs() < 1e-5);
    }

    #[test]
    fn test_neuron_initial_bias_zero() {
        let n = Neuron::new_with_seed(10, 0);
        assert_eq!(n.bias, 0.0);
    }

    #[test]
    fn test_neuron_initial_optimizer_state_none() {
        let n = Neuron::new_with_seed(10, 0);
        assert!(matches!(n.optimizer_state, OptimizerState::None));
    }

    #[test]
    fn test_neuron_clone() {
        let n1 = Neuron::new_with_seed(5, 42);
        let n2 = n1.clone();
        assert_eq!(n1.weights, n2.weights);
        assert_eq!(n1.bias, n2.bias);
    }
}
