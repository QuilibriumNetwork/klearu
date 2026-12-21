/// SwiGLU MLP layer used in EVA-02.
///
/// Forward: `down_proj(silu(gate_proj(x)) * up_proj(x))`.

use crate::layers::LinearBias;

pub struct SwiGluMlp {
    pub gate_proj: LinearBias,
    pub up_proj: LinearBias,
    pub down_proj: LinearBias,
}

impl SwiGluMlp {
    pub fn new(in_dim: usize, hidden_dim: usize) -> Self {
        Self {
            gate_proj: LinearBias::new(in_dim, hidden_dim),
            up_proj: LinearBias::new(in_dim, hidden_dim),
            down_proj: LinearBias::new(hidden_dim, in_dim),
        }
    }

    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        let hidden = self.gate_proj.out_features();
        let mut gate = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; hidden];

        self.gate_proj.forward(input, &mut gate);
        self.up_proj.forward(input, &mut up);

        // SiLU(gate) * up
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = *g * (1.0 / (1.0 + (-*g).exp())) * u;
        }

        self.down_proj.forward(&gate, output);
    }

    /// Batched dense forward: `[seq_len, in_dim]` → `[seq_len, in_dim]` using BLAS SGEMM.
    pub fn forward_batch(&self, input: &[f32], seq_len: usize, output: &mut [f32]) {
        if seq_len == 0 {
            return;
        }
        let mut gate = self.gate_proj.forward_batch_alloc(input, seq_len);
        let up = self.up_proj.forward_batch_alloc(input, seq_len);

        // SiLU(gate) * up
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }

        self.down_proj.forward_batch(&gate, seq_len, output);
    }

    /// Convenience allocating wrapper around [`Self::forward_batch`].
    pub fn forward_batch_alloc(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; seq_len * self.down_proj.out_features()];
        self.forward_batch(input, seq_len, &mut output);
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swiglu_mlp() {
        let mut mlp = SwiGluMlp::new(8, 16);
        for r in 0..16 {
            let g_row: Vec<f32> = (0..8).map(|c| ((r * 8 + c) as f32 * 0.11).sin()).collect();
            let u_row: Vec<f32> = (0..8).map(|c| ((r * 8 + c) as f32 * 0.19).cos()).collect();
            mlp.gate_proj.weights.set_weights(r, &g_row);
            mlp.up_proj.weights.set_weights(r, &u_row);
            mlp.gate_proj.bias[r] = 0.05 * (r as f32 - 8.0);
            mlp.up_proj.bias[r] = -0.03 * (r as f32);
        }
        for r in 0..8 {
            let d_row: Vec<f32> = (0..16).map(|c| ((r * 16 + c) as f32 * 0.23).sin() * 0.3).collect();
            mlp.down_proj.weights.set_weights(r, &d_row);
            mlp.down_proj.bias[r] = 0.02 * r as f32;
        }

        let seq_len = 5;
        let input: Vec<f32> = (0..seq_len * 8).map(|i| (i as f32 * 0.17).cos()).collect();
        let batch_out = mlp.forward_batch_alloc(&input, seq_len);

        let mut single_out = vec![0.0f32; 8];
        for t in 0..seq_len {
            mlp.forward(&input[t * 8..(t + 1) * 8], &mut single_out);
            for d in 0..8 {
                let diff = (batch_out[t * 8 + d] - single_out[d]).abs();
                assert!(diff < 1e-4, "t={t} d={d}: diff={diff}");
            }
        }
    }
}
