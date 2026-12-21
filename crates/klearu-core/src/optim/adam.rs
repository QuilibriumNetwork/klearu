use super::{Optimizer, OptimizerState};

/// Adam optimizer (Kingma & Ba, 2014) with per-neuron step tracking.
///
/// Tracks `update_count: u64` inside each neuron's [`OptimizerState::Adam`] so
/// sparsely activated neurons receive exact bias correction
/// `(1.0 - beta.powf(t as f64))` without `i32` overflow or global-step skew.
pub struct Adam {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Default for Adam {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}

impl Adam {
    /// Create a new Adam optimizer with custom hyperparameters.
    pub fn new(beta1: f32, beta2: f32, eps: f32) -> Self {
        Self { beta1, beta2, eps }
    }

    /// Compute `(1 - beta1^t, 1 - beta2^t)` in `f64` using the neuron's own `t: u64`
    /// (no `step as i32` truncation/overflow).
    #[inline]
    fn bias_corrections(&self, t: u64) -> (f32, f32) {
        let tf = t.max(1) as f64;
        let c1 = (1.0 - (self.beta1 as f64).powf(tf)).max(1e-12) as f32;
        let c2 = (1.0 - (self.beta2 as f64).powf(tf)).max(1e-12) as f32;
        (c1, c2)
    }
}

impl Optimizer for Adam {
    fn update(
        &self,
        weights: &mut [f32],
        grad_weights: &[f32],
        bias: &mut f32,
        grad_bias: f32,
        lr: f64,
        _step: u64,
        state: &mut OptimizerState,
    ) {
        let lr = lr as f32;

        let (m_w, v_w, m_b, v_b, update_count) = match state {
            OptimizerState::Adam {
                m_w,
                v_w,
                m_b,
                v_b,
                update_count,
            } => (m_w, v_w, m_b, v_b, update_count),
            _ => panic!("Adam optimizer received non-Adam state"),
        };

        *update_count = update_count.saturating_add(1);
        let (correction1, correction2) = self.bias_corrections(*update_count);
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;

        for i in 0..weights.len() {
            let g = grad_weights[i];
            m_w[i] = self.beta1 * m_w[i] + one_minus_b1 * g;
            v_w[i] = self.beta2 * v_w[i] + one_minus_b2 * g * g;
            let m_hat = m_w[i] / correction1;
            let v_hat = v_w[i] / correction2;
            weights[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
        }

        *m_b = self.beta1 * *m_b + one_minus_b1 * grad_bias;
        *v_b = self.beta2 * *v_b + one_minus_b2 * grad_bias * grad_bias;
        let m_hat_b = *m_b / correction1;
        let v_hat_b = *v_b / correction2;
        *bias -= lr * m_hat_b / (v_hat_b.sqrt() + self.eps);
    }

    fn update_sparse(
        &self,
        weights: &mut [f32],
        grad_indices: &[u32],
        grad_values: &[f32],
        bias: &mut f32,
        grad_bias: f32,
        lr: f64,
        _step: u64,
        state: &mut OptimizerState,
    ) {
        let lr = lr as f32;

        let (m_w, v_w, m_b, v_b, update_count) = match state {
            OptimizerState::Adam {
                m_w,
                v_w,
                m_b,
                v_b,
                update_count,
            } => (m_w, v_w, m_b, v_b, update_count),
            _ => panic!("Adam optimizer received non-Adam state"),
        };

        *update_count = update_count.saturating_add(1);
        let (correction1, correction2) = self.bias_corrections(*update_count);
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;

        for (&idx, &g) in grad_indices.iter().zip(grad_values.iter()) {
            let i = idx as usize;
            m_w[i] = self.beta1 * m_w[i] + one_minus_b1 * g;
            v_w[i] = self.beta2 * v_w[i] + one_minus_b2 * g * g;
            let m_hat = m_w[i] / correction1;
            let v_hat = v_w[i] / correction2;
            weights[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
        }

        *m_b = self.beta1 * *m_b + one_minus_b1 * grad_bias;
        *v_b = self.beta2 * *v_b + one_minus_b2 * grad_bias * grad_bias;
        let m_hat_b = *m_b / correction1;
        let v_hat_b = *v_b / correction2;
        *bias -= lr * m_hat_b / (v_hat_b.sqrt() + self.eps);
    }

    fn create_state(&self, dim: usize) -> OptimizerState {
        OptimizerState::Adam {
            m_w: vec![0.0; dim],
            v_w: vec![0.0; dim],
            m_b: 0.0,
            v_b: 0.0,
            update_count: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adam_default() {
        let adam = Adam::default();
        assert!((adam.beta1 - 0.9).abs() < 1e-6);
        assert!((adam.beta2 - 0.999).abs() < 1e-6);
        assert!((adam.eps - 1e-8).abs() < 1e-12);
    }

    #[test]
    fn test_adam_custom() {
        let adam = Adam::new(0.8, 0.99, 1e-7);
        assert!((adam.beta1 - 0.8).abs() < 1e-6);
        assert!((adam.beta2 - 0.99).abs() < 1e-6);
        assert!((adam.eps - 1e-7).abs() < 1e-12);
    }

    #[test]
    fn test_adam_create_state() {
        let adam = Adam::default();
        let state = adam.create_state(5);
        match state {
            OptimizerState::Adam {
                m_w,
                v_w,
                m_b,
                v_b,
                update_count,
            } => {
                assert_eq!(m_w.len(), 5);
                assert_eq!(v_w.len(), 5);
                assert!(m_w.iter().all(|&v| v == 0.0));
                assert!(v_w.iter().all(|&v| v == 0.0));
                assert_eq!(m_b, 0.0);
                assert_eq!(v_b, 0.0);
                assert_eq!(update_count, 0);
            }
            _ => panic!("Expected Adam state"),
        }
    }

    #[test]
    fn test_adam_single_step() {
        let adam = Adam::default();
        let mut weights = vec![1.0];
        let grads = vec![0.1];
        let mut bias = 0.5;
        let grad_bias = 0.05;
        let lr = 0.001;
        let mut state = adam.create_state(1);

        adam.update(&mut weights, &grads, &mut bias, grad_bias, lr, 1, &mut state);

        assert!(weights[0] < 1.0);
        assert!(bias < 0.5);
    }

    #[test]
    fn test_adam_per_neuron_step_tracking_and_no_i32_overflow() {
        let adam = Adam::default();

        // A sparsely activated neuron receiving its FIRST update at global step 10_000
        // must receive the exact same step-1 bias correction as at global step 1.
        let mut w_a = vec![1.0];
        let mut b_a = 0.0;
        let mut s_a = adam.create_state(1);
        adam.update(&mut w_a, &[1.0], &mut b_a, 1.0, 0.01, 1, &mut s_a);

        let mut w_b = vec![1.0];
        let mut b_b = 0.0;
        let mut s_b = adam.create_state(1);
        adam.update(&mut w_b, &[1.0], &mut b_b, 1.0, 0.01, 10_000, &mut s_b);

        assert!((w_a[0] - w_b[0]).abs() < 1e-7);

        // Huge update_count (> i32::MAX) must never overflow or produce NaN/Inf.
        let mut w_big = vec![1.0];
        let mut b_big = 0.0;
        let mut s_big = OptimizerState::Adam {
            m_w: vec![0.5],
            v_w: vec![0.25],
            m_b: 0.5,
            v_b: 0.25,
            update_count: (i32::MAX as u64) + 1000,
        };
        adam.update(&mut w_big, &[1.0], &mut b_big, 1.0, 0.01, u64::MAX, &mut s_big);
        assert!(w_big[0].is_finite());
        assert!(b_big.is_finite());
    }

    #[test]
    fn test_adam_multiple_steps_converge() {
        let adam = Adam::default();
        let mut weights = vec![5.0];
        let mut bias = 2.0;
        let lr = 0.01;
        let mut state = adam.create_state(1);

        for step in 1..=100 {
            adam.update(&mut weights, &[1.0], &mut bias, 1.0, lr, step, &mut state);
        }

        assert!(weights[0] < 5.0);
        assert!(bias < 2.0);
    }

    #[test]
    fn test_adam_zero_gradient() {
        let adam = Adam::default();
        let mut weights = vec![1.0, 2.0];
        let grads = vec![0.0, 0.0];
        let mut bias = 0.5;
        let lr = 0.001;
        let mut state = adam.create_state(2);

        adam.update(&mut weights, &grads, &mut bias, 0.0, lr, 1, &mut state);

        assert!((weights[0] - 1.0).abs() < 1e-6);
        assert!((weights[1] - 2.0).abs() < 1e-6);
        assert!((bias - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_adam_negative_gradient() {
        let adam = Adam::default();
        let mut weights = vec![0.0];
        let grads = vec![-1.0];
        let mut bias = 0.0;
        let lr = 0.001;
        let mut state = adam.create_state(1);

        adam.update(&mut weights, &grads, &mut bias, -1.0, lr, 1, &mut state);

        assert!(weights[0] > 0.0);
        assert!(bias > 0.0);
    }

    #[test]
    fn test_adam_bias_correction() {
        let adam = Adam::default();

        // Update 1 (fresh neuron).
        let mut w1 = vec![0.0];
        let mut b1 = 0.0;
        let mut s1 = adam.create_state(1);
        adam.update(&mut w1, &[1.0], &mut b1, 1.0, 0.001, 1, &mut s1);

        // Update after 100 previous updates on the neuron (same initial moment=0, different count).
        let mut w100 = vec![0.0];
        let mut b100 = 0.0;
        let mut s100 = OptimizerState::Adam {
            m_w: vec![0.0],
            v_w: vec![0.0],
            m_b: 0.0,
            v_b: 0.0,
            update_count: 99,
        };
        adam.update(&mut w100, &[1.0], &mut b100, 1.0, 0.001, 100, &mut s100);

        assert!(
            (w1[0] - w100[0]).abs() > 1e-6,
            "per-neuron bias correction should differ between update 1 and update 100"
        );
    }

    #[test]
    fn test_adam_sparse_update_touches_only_indices() {
        let adam = Adam::default();
        let mut weights = vec![1.0, 2.0, 3.0, 4.0];
        let mut bias = 0.0;
        let mut state = adam.create_state(4);

        adam.update_sparse(&mut weights, &[0, 2], &[1.0, -1.0], &mut bias, 0.5, 0.01, 1, &mut state);
        assert!(weights[0] < 1.0);
        assert_eq!(weights[1], 2.0, "untouched weight must not change");
        assert!(weights[2] > 3.0);
        assert_eq!(weights[3], 4.0, "untouched weight must not change");
        assert!(bias < 0.0);
    }

    #[test]
    fn test_adam_momentum_accumulation() {
        let adam = Adam::default();
        let mut weights = vec![0.0];
        let mut bias = 0.0;
        let lr = 0.01;
        let mut state = adam.create_state(1);

        let mut prev_weights = 0.0_f32;
        let mut deltas = Vec::new();
        for step in 1..=5 {
            adam.update(&mut weights, &[1.0], &mut bias, 1.0, lr, step, &mut state);
            deltas.push(prev_weights - weights[0]);
            prev_weights = weights[0];
        }

        for (i, &d) in deltas.iter().enumerate() {
            assert!(d > 0.0, "step {}: delta should be positive, got {}", i + 1, d);
        }
    }
}
