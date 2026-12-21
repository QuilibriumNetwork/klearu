use crate::transformer::{safe_silu, Linear};

/// Sparse SwiGLU MLP that computes only selected intermediate neurons using
/// SIMD dot products on `gate_proj`/`up_proj` and contiguous SIMD AXPY on
/// transposed `down_proj` (with deduplication and zero `O(intermediate_size)` buffers).
pub struct SparseMlp {
    pub intermediate_size: usize,
    pub hidden_size: usize,
}

impl SparseMlp {
    pub fn new(hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            intermediate_size,
            hidden_size,
        }
    }

    /// Forward pass computing only selected intermediate neurons.
    ///
    /// Deduplicates and sorts `selected_neurons` so duplicate indices never
    /// double-count and memory accesses are strictly sequential.
    pub fn forward(
        &self,
        input: &[f32],
        gate_proj: &Linear,
        up_proj: &Linear,
        down_proj: &Linear,
        selected_neurons: &[usize],
    ) -> Vec<f32> {
        let mut unique: Vec<usize> = selected_neurons
            .iter()
            .copied()
            .filter(|&i| i < self.intermediate_size)
            .collect();
        unique.sort_unstable();
        unique.dedup();

        // Compute SwiGLU activations strictly for the k unique selected neurons (O(k), not O(inter)).
        let gate_vals = gate_proj.forward_sparse(input, &unique);
        let up_vals = up_proj.forward_sparse(input, &unique);

        let active_pairs: Vec<(usize, f32)> = gate_vals
            .into_iter()
            .zip(up_vals)
            .map(|((gi, gv), (_, uv))| (gi, safe_silu(gv) * uv))
            .collect();

        // Contiguous SIMD AXPY via transposed down_proj (or scalar fallback if untransposed).
        let mut output = vec![0.0f32; self.hidden_size];
        down_proj.forward_sparse_input(&active_pairs, &mut output);
        output
    }

    /// Fraction of MLP FLOPs saved in `[0.0, 1.0]`.
    pub fn flops_savings(&self, num_selected: usize) -> f32 {
        if self.intermediate_size == 0 {
            return 0.0;
        }
        let keep = (num_selected.min(self.intermediate_size) as f32) / self.intermediate_size as f32;
        (1.0 - keep).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_mlp_output_shape() {
        let hidden_size = 64;
        let intermediate_size = 128;
        let smlp = SparseMlp::new(hidden_size, intermediate_size);

        let gate_proj = Linear::new(hidden_size, intermediate_size, 20);
        let up_proj = Linear::new(hidden_size, intermediate_size, 21);
        let down_proj = Linear::new(intermediate_size, hidden_size, 22).with_transposed();

        let input = vec![0.5f32; hidden_size];
        let selected = vec![0, 10, 50, 100, 127];
        let output = smlp.forward(&input, &gate_proj, &up_proj, &down_proj, &selected);
        assert_eq!(output.len(), hidden_size);
    }

    #[test]
    fn test_sparse_matches_dense_all_neurons_and_dedups() {
        let hidden_size = 32;
        let intermediate_size = 64;
        let smlp = SparseMlp::new(hidden_size, intermediate_size);

        let gate_proj = Linear::new(hidden_size, intermediate_size, 20);
        let up_proj = Linear::new(hidden_size, intermediate_size, 21);
        let down_proj = Linear::new(intermediate_size, hidden_size, 22).with_transposed();

        let input: Vec<f32> = (0..hidden_size).map(|i| (i as f32 * 0.17).sin()).collect();
        let all_neurons: Vec<usize> = (0..intermediate_size).collect();
        let sparse_out = smlp.forward(&input, &gate_proj, &up_proj, &down_proj, &all_neurons);

        // Dense forward
        let gate_full = gate_proj.forward(&input);
        let up_full = up_proj.forward(&input);
        let mlp_hidden: Vec<f32> = gate_full
            .iter()
            .zip(up_full.iter())
            .map(|(&g, &u)| safe_silu(g) * u)
            .collect();
        let dense_out = down_proj.forward(&mlp_hidden);

        for (i, (s, d)) in sparse_out.iter().zip(dense_out.iter()).enumerate() {
            assert!((s - d).abs() < 1e-4, "Mismatch at {i}: sparse={s}, dense={d}");
        }

        // Duplicate selected indices must NOT double-count!
        let once = smlp.forward(&input, &gate_proj, &up_proj, &down_proj, &[3, 7, 15]);
        let dup = smlp.forward(&input, &gate_proj, &up_proj, &down_proj, &[7, 3, 7, 15, 3]);
        for (a, b) in once.iter().zip(dup.iter()) {
            assert!((a - b).abs() < 1e-6, "duplicate index double-counted: {a} vs {b}");
        }
    }

    #[test]
    fn test_mlp_flops_savings() {
        let smlp = SparseMlp::new(64, 256);
        assert!((smlp.flops_savings(64) - 0.75).abs() < 1e-6);
        assert!(smlp.flops_savings(256).abs() < 1e-6);
        assert!(smlp.flops_savings(999).abs() < 1e-6);
        assert_eq!(SparseMlp::new(64, 0).flops_savings(0), 0.0);
    }
}
