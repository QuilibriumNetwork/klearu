use klearu_accel::blas::sgemm_nt;
use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::simd::{dense_dot_dense_simd, gemv_4rows_simd};

/// Linear layer with bias, backed by ContiguousWeightStore.
///
/// Weight layout: `[out_features × in_features]` (row-major).
pub struct LinearBias {
    pub weights: ContiguousWeightStore,
    pub bias: Vec<f32>,
    in_features: usize,
    out_features: usize,
}

impl LinearBias {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let store = ContiguousWeightStore::new(out_features, in_features);
        Self {
            weights: store,
            bias: vec![0.0; out_features],
            in_features,
            out_features,
        }
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Dense forward: `output[i] = dot(weights[i], input) + bias[i]`.
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= self.out_features);

        let quads = self.out_features / 4;
        for q in 0..quads {
            let r = q * 4;
            let dots = gemv_4rows_simd(
                self.weights.get_weights(r),
                self.weights.get_weights(r + 1),
                self.weights.get_weights(r + 2),
                self.weights.get_weights(r + 3),
                input,
            );
            output[r] = dots[0] + self.bias[r];
            output[r + 1] = dots[1] + self.bias[r + 1];
            output[r + 2] = dots[2] + self.bias[r + 2];
            output[r + 3] = dots[3] + self.bias[r + 3];
        }
        for i in (quads * 4)..self.out_features {
            let w = self.weights.get_weights(i);
            output[i] = dense_dot_dense_simd(&w[..self.in_features], input) + self.bias[i];
        }
    }

    /// Batched dense forward using BLAS SGEMM:
    /// `output[t, o] = dot(weights[o], input[t]) + bias[o]` for `t in 0..seq_len`.
    ///
    /// - `input`: `[seq_len, in_features]`
    /// - `output`: `[seq_len, out_features]`
    pub fn forward_batch(&self, input: &[f32], seq_len: usize, output: &mut [f32]) {
        debug_assert_eq!(input.len(), seq_len * self.in_features);
        debug_assert_eq!(output.len(), seq_len * self.out_features);
        if seq_len == 0 || self.out_features == 0 {
            return;
        }

        sgemm_nt(
            seq_len,
            self.out_features,
            self.in_features,
            1.0,
            input,
            self.in_features,
            self.weights.as_raw_slice(),
            self.weights.stride(),
            0.0,
            output,
            self.out_features,
        );

        let out_f = self.out_features;
        for t in 0..seq_len {
            let row = &mut output[t * out_f..(t + 1) * out_f];
            for (o, &b) in row.iter_mut().zip(self.bias.iter()) {
                *o += b;
            }
        }
    }

    /// Convenience allocating wrapper around [`Self::forward_batch`].
    pub fn forward_batch_alloc(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; seq_len * self.out_features];
        self.forward_batch(input, seq_len, &mut output);
        output
    }

    /// Sparse forward: only compute selected output indices.
    pub fn forward_sparse(&self, input: &[f32], indices: &[usize], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_features);
        debug_assert!(output.len() >= indices.len());

        let quads = indices.len() / 4;
        for q in 0..quads {
            let o = q * 4;
            let (n0, n1, n2, n3) = (indices[o], indices[o + 1], indices[o + 2], indices[o + 3]);
            let dots = gemv_4rows_simd(
                self.weights.get_weights(n0),
                self.weights.get_weights(n1),
                self.weights.get_weights(n2),
                self.weights.get_weights(n3),
                input,
            );
            output[o] = dots[0] + self.bias[n0];
            output[o + 1] = dots[1] + self.bias[n1];
            output[o + 2] = dots[2] + self.bias[n2];
            output[o + 3] = dots[3] + self.bias[n3];
        }
        for out_idx in (quads * 4)..indices.len() {
            let neuron_idx = indices[out_idx];
            let w = self.weights.get_weights(neuron_idx);
            output[out_idx] =
                dense_dot_dense_simd(&w[..self.in_features], input) + self.bias[neuron_idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_bias_forward() {
        let mut lb = LinearBias::new(3, 2);
        lb.weights.set_weights(0, &[1.0, 0.0, 0.0]);
        lb.weights.set_weights(1, &[0.0, 1.0, 0.0]);
        lb.bias = vec![10.0, 20.0];

        let input = vec![5.0, 7.0, 9.0];
        let mut output = vec![0.0; 2];
        lb.forward(&input, &mut output);

        assert!((output[0] - 15.0).abs() < 1e-5); // 5 + 10
        assert!((output[1] - 27.0).abs() < 1e-5); // 7 + 20
    }

    #[test]
    fn test_linear_bias_sparse() {
        let mut lb = LinearBias::new(3, 4);
        for i in 0..4 {
            let mut w = vec![0.0; 3];
            w[i % 3] = 1.0;
            lb.weights.set_weights(i, &w);
        }
        lb.bias = vec![1.0, 2.0, 3.0, 4.0];

        let input = vec![10.0, 20.0, 30.0];
        let indices = vec![1, 3];
        let mut output = vec![0.0; 2];
        lb.forward_sparse(&input, &indices, &mut output);

        // neuron 1: w=[0,1,0], bias=2 → 20+2=22
        assert!((output[0] - 22.0).abs() < 1e-5);
        // neuron 3: w=[0,1,0] (3%3=0, wait: i=3, i%3=0), bias=4 → 10+4=14
        assert!((output[1] - 14.0).abs() < 1e-5);
    }

    #[test]
    fn test_linear_bias_dot_product() {
        let mut lb = LinearBias::new(4, 1);
        lb.weights.set_weights(0, &[1.0, 2.0, 3.0, 4.0]);
        lb.bias = vec![0.5];

        let input = vec![1.0, 1.0, 1.0, 1.0];
        let mut output = vec![0.0; 1];
        lb.forward(&input, &mut output);

        // dot = 10, + 0.5 = 10.5
        assert!((output[0] - 10.5).abs() < 1e-4);
    }

    #[test]
    fn test_linear_bias_forward_batch_matches_forward() {
        let (in_f, out_f, seq_len) = (19, 13, 7);
        let mut lb = LinearBias::new(in_f, out_f);
        for r in 0..out_f {
            let row: Vec<f32> = (0..in_f)
                .map(|c| ((r * in_f + c) as f32 * 0.17).sin() * 0.5)
                .collect();
            lb.weights.set_weights(r, &row);
            lb.bias[r] = (r as f32 * 0.31).cos() * 0.25;
        }

        let input: Vec<f32> = (0..seq_len * in_f)
            .map(|i| (i as f32 * 0.13).cos() * 0.8)
            .collect();
        let batch_out = lb.forward_batch_alloc(&input, seq_len);

        let mut single_out = vec![0.0f32; out_f];
        for t in 0..seq_len {
            lb.forward(&input[t * in_f..(t + 1) * in_f], &mut single_out);
            for o in 0..out_f {
                let got = batch_out[t * out_f + o];
                let want = single_out[o];
                assert!(
                    (got - want).abs() < 1e-4,
                    "t={t} o={o}: batch={got}, single={want}"
                );
            }
        }
    }
}
