//! LayerNorm — normalises over the last dimension, then scales+shifts by γ, β.

pub struct LayerNorm {
    pub gamma: Vec<f32>, // scale, length = normalized_shape
    pub beta: Vec<f32>,  // shift, length = normalized_shape
    pub eps: f32,
    pub normalized_shape: usize,
}

impl LayerNorm {
    pub fn new(normalized_shape: usize, eps: f32) -> Self {
        Self {
            gamma: vec![1.0; normalized_shape],
            beta: vec![0.0; normalized_shape],
            eps,
            normalized_shape,
        }
    }

    /// Apply over the last dimension of the flat input. `x.len()` must be a
    /// multiple of `normalized_shape`. Each chunk is normalised independently.
    pub fn forward_inplace(&self, x: &mut [f32]) {
        let n = self.normalized_shape;
        debug_assert_eq!(x.len() % n, 0);
        // Only pay for a synchronous CPU→GPU→CPU Metal round-trip on very large
        // CPU-resident tensors (>= 1M elements); CLIP-L/G (60K–788K elements)
        // runs much faster in parallel on CPU without stalling the GPU queue.
        #[cfg(feature = "metal")]
        if x.len() >= 1 << 20 {
            crate::metal_backend::layer_norm_metal(x, &self.gamma, &self.beta, n, self.eps);
            return;
        }
        let inv_n = 1.0 / n as f32;
        let gamma = &self.gamma;
        let beta = &self.beta;
        let eps = self.eps;
        let norm_row = |chunk: &mut [f32]| {
            let mut sum = 0.0f32;
            for &v in chunk.iter() {
                sum += v;
            }
            let mean = sum * inv_n;
            let mut var_sum = 0.0f32;
            for &v in chunk.iter() {
                let d = v - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / (var_sum * inv_n + eps).sqrt();
            for ((v, &g), &b) in chunk.iter_mut().zip(gamma.iter()).zip(beta.iter()) {
                *v = (*v - mean) * inv_std * g + b;
            }
        };
        if x.len() >= 1 << 15 {
            use rayon::prelude::*;
            x.par_chunks_mut(n).for_each(norm_row);
        } else {
            for chunk in x.chunks_mut(n) {
                norm_row(chunk);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_centres_and_scales() {
        let ln = LayerNorm::new(4, 1e-5);
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        ln.forward_inplace(&mut x);
        let mean: f32 = x.iter().sum::<f32>() / 4.0;
        let var: f32 = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean ≈ 0, got {mean}");
        assert!((var - 1.0).abs() < 1e-3, "var ≈ 1, got {var}");
    }

    #[test]
    fn ln_per_row() {
        let ln = LayerNorm::new(3, 1e-5);
        // 2 rows, normalise each independently
        let mut x = vec![1.0, 2.0, 3.0, 100.0, 200.0, 300.0];
        ln.forward_inplace(&mut x);
        // Both rows should normalise to roughly the same shape: -1.22, 0, 1.22
        assert!((x[0] - x[3]).abs() < 1e-3);
        assert!((x[1] - x[4]).abs() < 1e-3);
        assert!((x[2] - x[5]).abs() < 1e-3);
    }
}
