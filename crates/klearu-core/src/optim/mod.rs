mod adam;
mod hogwild;
mod sgd;

pub use adam::Adam;
pub use hogwild::HogwildNetwork;
pub use sgd::Sgd;

/// Trait for parameter optimizers.
pub trait Optimizer: Send + Sync {
    /// Update weights and bias given dense gradients.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        weights: &mut [f32],
        grad_weights: &[f32],
        bias: &mut f32,
        grad_bias: f32,
        lr: f64,
        step: u64,
        state: &mut OptimizerState,
    );

    /// Update weights and bias given sparse gradients (touching ONLY `grad_indices`).
    ///
    /// Default implementation expands to a dense gradient vector; built-in
    /// optimizers (`Sgd`, `Adam`) override this to run in `O(nnz)` time.
    #[allow(clippy::too_many_arguments)]
    fn update_sparse(
        &self,
        weights: &mut [f32],
        grad_indices: &[u32],
        grad_values: &[f32],
        bias: &mut f32,
        grad_bias: f32,
        lr: f64,
        step: u64,
        state: &mut OptimizerState,
    ) {
        let mut dense = vec![0.0f32; weights.len()];
        for (&idx, &val) in grad_indices.iter().zip(grad_values.iter()) {
            dense[idx as usize] += val;
        }
        self.update(weights, &dense, bias, grad_bias, lr, step, state);
    }

    /// Create fresh optimizer state for a neuron with given dimension.
    fn create_state(&self, dim: usize) -> OptimizerState;
}

/// Per-neuron optimizer state (momentum, Adam moments + per-neuron step count).
#[derive(Debug, Clone)]
pub enum OptimizerState {
    None,
    Sgd {
        momentum_w: Vec<f32>,
        momentum_b: f32,
    },
    Adam {
        m_w: Vec<f32>,
        v_w: Vec<f32>,
        m_b: f32,
        v_b: f32,
        /// Number of updates applied to this specific neuron (for exact sparse
        /// bias correction independent of global step).
        update_count: u64,
    },
}
