use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd, gemv_4rows_simd};
use serde::{Deserialize, Serialize};

use crate::attention::SparseAttention;
use crate::mlp::SparseMlp;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub layer_norm_eps: f64,
    /// Fraction of heads to keep active (`0.0..=1.0`; keep ratio / density).
    pub head_sparsity: f32,
    /// Fraction of MLP neurons to keep active (`0.0..=1.0`; keep ratio / density).
    pub mlp_sparsity: f32,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            num_heads: 12,
            head_dim: 64,
            intermediate_size: 3072,
            num_layers: 12,
            max_seq_len: 512,
            layer_norm_eps: 1e-5,
            head_sparsity: 0.5,
            mlp_sparsity: 0.1,
        }
    }
}

/// Simple layer normalization.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f64,
}

impl LayerNorm {
    pub fn new(size: usize, eps: f64) -> Self {
        Self {
            weight: vec![1.0; size],
            bias: vec![0.0; size],
            eps,
        }
    }

    /// Apply layer normalization to a vector.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != self.weight.len()`.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(
            input.len(),
            self.weight.len(),
            "LayerNorm::forward: input len {} != weight len {}",
            input.len(),
            self.weight.len(),
        );
        if input.is_empty() {
            return Vec::new();
        }
        let n = input.len() as f64;
        let mean: f64 = input.iter().map(|&x| x as f64).sum::<f64>() / n;
        let var: f64 = input
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let inv_std = 1.0 / (var + self.eps).sqrt();

        input
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let normalized = ((x as f64 - mean) * inv_std) as f32;
                normalized * self.weight[i] + self.bias[i]
            })
            .collect()
    }
}

/// Cache-line-aligned SIMD linear projection layer with optional transposed
/// storage for contiguous SIMD AXPY column accumulation (`down_proj`, `o_proj`).
#[derive(Debug, Clone)]
pub struct Linear {
    /// Row-major weights `[out_features, in_features]`.
    pub weights: ContiguousWeightStore,
    /// Optional transposed weights `[in_features, out_features]` for O(1)-stride SIMD AXPY.
    pub weights_t: Option<ContiguousWeightStore>,
    pub bias: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, seed: u64) -> Self {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};

        let mut rng = StdRng::seed_from_u64(seed);
        let std = (2.0 / (in_features + out_features).max(1) as f64).sqrt();
        let dist = Normal::new(0.0, std).unwrap();

        let mut weights = ContiguousWeightStore::new(out_features, in_features);
        for r in 0..out_features {
            let row = weights.get_weights_mut(r);
            for w in row.iter_mut() {
                *w = dist.sample(&mut rng) as f32;
            }
        }
        let bias = vec![0.0; out_features];

        Self {
            weights,
            weights_t: None,
            bias,
            in_features,
            out_features,
        }
    }

    /// Precompute transposed `[in_features, out_features]` weights so sparse
    /// input accumulation uses contiguous SIMD AXPY instead of scalar column gathers.
    pub fn with_transposed(mut self) -> Self {
        self.weights_t = Some(self.weights.transpose());
        self
    }

    /// Ensure transposed weights are populated.
    pub fn ensure_transposed(&mut self) {
        if self.weights_t.is_none() {
            self.weights_t = Some(self.weights.transpose());
        }
    }

    /// Full forward pass: `output = W * input + bias` using 4-row tiled SIMD GEMV.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(
            input.len(),
            self.in_features,
            "Linear::forward: input len {} != in_features {}",
            input.len(),
            self.in_features,
        );
        let mut out = vec![0.0f32; self.out_features];
        let chunks = self.out_features / 4;
        for c in 0..chunks {
            let r = c * 4;
            let dots = gemv_4rows_simd(
                self.weights.get_weights(r),
                self.weights.get_weights(r + 1),
                self.weights.get_weights(r + 2),
                self.weights.get_weights(r + 3),
                input,
            );
            out[r] = dots[0] + self.bias[r];
            out[r + 1] = dots[1] + self.bias[r + 1];
            out[r + 2] = dots[2] + self.bias[r + 2];
            out[r + 3] = dots[3] + self.bias[r + 3];
        }
        for r in (chunks * 4)..self.out_features {
            out[r] = dense_dot_dense_simd(self.weights.get_weights(r), input) + self.bias[r];
        }
        out
    }

    /// Sparse output forward: compute only selected output rows using SIMD dot products.
    pub fn forward_sparse(&self, input: &[f32], indices: &[usize]) -> Vec<(usize, f32)> {
        assert_eq!(
            input.len(),
            self.in_features,
            "Linear::forward_sparse: input len {} != in_features {}",
            input.len(),
            self.in_features,
        );
        indices
            .iter()
            .map(|&i| {
                let dot = dense_dot_dense_simd(self.weights.get_weights(i), input);
                (i, dot + self.bias[i])
            })
            .collect()
    }

    /// Sparse input accumulation: `out = bias + sum_{(idx, val)} val * W[:, idx]`.
    ///
    /// Uses contiguous SIMD AXPY when `weights_t` is present, falling back to
    /// row-wise scatter otherwise.
    pub fn forward_sparse_input(&self, active_pairs: &[(usize, f32)], out: &mut [f32]) {
        assert_eq!(out.len(), self.out_features);
        out.copy_from_slice(&self.bias);
        if let Some(wt) = &self.weights_t {
            for &(idx, val) in active_pairs {
                if val != 0.0 {
                    axpy_simd(out, wt.get_weights(idx), val);
                }
            }
        } else {
            for r in 0..self.out_features {
                let row = self.weights.get_weights(r);
                let mut acc = 0.0f32;
                for &(idx, val) in active_pairs {
                    acc += row[idx] * val;
                }
                out[r] += acc;
            }
        }
    }
}

/// Simple per-layer KV cache `[seq_len, num_heads * head_dim]` for autoregressive decoding.
#[derive(Debug, Clone)]
pub struct SimpleKvCache {
    pub num_heads: usize,
    pub head_dim: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub seq_len: usize,
}

impl SimpleKvCache {
    pub fn new(num_heads: usize, head_dim: usize) -> Self {
        Self {
            num_heads,
            head_dim,
            keys: Vec::new(),
            values: Vec::new(),
            seq_len: 0,
        }
    }

    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        let dim = self.num_heads * self.head_dim;
        assert_eq!(k.len(), dim);
        assert_eq!(v.len(), dim);
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        self.seq_len += 1;
    }

    #[inline]
    pub fn key_head(&self, pos: usize, head: usize) -> &[f32] {
        let off = pos * (self.num_heads * self.head_dim) + head * self.head_dim;
        &self.keys[off..off + self.head_dim]
    }

    #[inline]
    pub fn value_head(&self, pos: usize, head: usize) -> &[f32] {
        let off = pos * (self.num_heads * self.head_dim) + head * self.head_dim;
        &self.values[off..off + self.head_dim]
    }
}

#[inline]
pub(crate) fn safe_silu(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else if x < -80.0 {
        0.0
    } else {
        let e = x.exp();
        x * (e / (1.0 + e))
    }
}

/// A single transformer layer supporting both dense and sparse attention + MLP.
#[derive(Debug, Clone)]
pub struct TransformerLayer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub attn_norm: LayerNorm,
    pub mlp_norm: LayerNorm,
    pub config: TransformerConfig,
}

impl TransformerLayer {
    pub fn new(config: TransformerConfig, seed: u64) -> Self {
        let h = config.hidden_size;
        let nh = config.num_heads * config.head_dim;
        let inter = config.intermediate_size;

        Self {
            q_proj: Linear::new(h, nh, seed),
            k_proj: Linear::new(h, nh, seed + 1),
            v_proj: Linear::new(h, nh, seed + 2),
            o_proj: Linear::new(nh, h, seed + 3).with_transposed(),
            gate_proj: Linear::new(h, inter, seed + 4),
            up_proj: Linear::new(h, inter, seed + 5),
            down_proj: Linear::new(inter, h, seed + 6).with_transposed(),
            attn_norm: LayerNorm::new(h, config.layer_norm_eps),
            mlp_norm: LayerNorm::new(h, config.layer_norm_eps),
            config,
        }
    }

    /// Dense single-token forward pass (consistent per-head math with [`SparseAttention`]).
    pub fn forward_dense(&self, input: &[f32]) -> Vec<f32> {
        let all_heads: Vec<usize> = (0..self.config.num_heads).collect();
        let all_neurons: Vec<usize> = (0..self.config.intermediate_size).collect();
        self.forward_sparse(input, &all_heads, &all_neurons)
    }

    /// Sparse single-token forward pass using `selected_heads` and `selected_neurons`.
    pub fn forward_sparse(
        &self,
        input: &[f32],
        selected_heads: &[usize],
        selected_neurons: &[usize],
    ) -> Vec<f32> {
        let normed = self.attn_norm.forward(input);
        let sa = SparseAttention::new(self.config.clone());
        let proj = sa.forward(
            &normed,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            selected_heads,
        );
        let residual: Vec<f32> = input.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();

        let normed2 = self.mlp_norm.forward(&residual);
        let smlp = SparseMlp::new(self.config.hidden_size, self.config.intermediate_size);
        let mlp_out = smlp.forward(
            &normed2,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
            selected_neurons,
        );
        residual
            .iter()
            .zip(mlp_out.iter())
            .map(|(a, b)| a + b)
            .collect()
    }

    /// Real multi-token autoregressive decode step with causal softmax attention
    /// and a KV cache (always computes & caches dense K/V for cache integrity,
    /// while executing sparse Q, sparse softmax-V, sparse transposed `o_proj`,
    /// and sparse SwiGLU MLP).
    pub fn forward_decode_kv(
        &self,
        input: &[f32],
        kv_cache: &mut SimpleKvCache,
        selected_heads: &[usize],
        selected_neurons: &[usize],
    ) -> Vec<f32> {
        let normed = self.attn_norm.forward(input);
        let sa = SparseAttention::new(self.config.clone());
        let proj = sa.forward_decode_kv(
            &normed,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            kv_cache,
            selected_heads,
        );
        let residual: Vec<f32> = input.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();

        let normed2 = self.mlp_norm.forward(&residual);
        let smlp = SparseMlp::new(self.config.hidden_size, self.config.intermediate_size);
        let mlp_out = smlp.forward(
            &normed2,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
            selected_neurons,
        );
        residual
            .iter()
            .zip(mlp_out.iter())
            .map(|(a, b)| a + b)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm_shape_and_empty() {
        let ln = LayerNorm::new(64, 1e-5);
        assert_eq!(ln.forward(&vec![1.0f32; 64]).len(), 64);
        let empty = LayerNorm::new(0, 1e-5);
        assert!(empty.forward(&[]).is_empty());
    }

    #[test]
    fn test_layer_norm_normalizes() {
        let ln = LayerNorm::new(128, 1e-5);
        let input: Vec<f32> = (0..128).map(|i| i as f32 * 0.1 - 6.4).collect();
        let output = ln.forward(&input);

        let mean: f64 = output.iter().map(|&x| x as f64).sum::<f64>() / output.len() as f64;
        assert!(mean.abs() < 1e-5, "mean={mean}");

        let var: f64 = output
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / output.len() as f64;
        assert!((var - 1.0).abs() < 1e-3, "var={var}");
    }

    #[test]
    fn test_linear_sparse_matches_dense() {
        let linear = Linear::new(32, 64, 42);
        let input: Vec<f32> = (0..32).map(|i| (i as f32 * 0.13).sin()).collect();
        let indices = vec![0, 5, 10, 63];
        let sparse_out = linear.forward_sparse(&input, &indices);
        let dense_out = linear.forward(&input);

        for (idx, val) in &sparse_out {
            assert!((val - dense_out[*idx]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_transformer_layer_dense_matches_full_sparse_kv() {
        let cfg = TransformerConfig {
            hidden_size: 32,
            num_heads: 4,
            head_dim: 8,
            intermediate_size: 64,
            num_layers: 1,
            max_seq_len: 16,
            layer_norm_eps: 1e-5,
            head_sparsity: 1.0,
            mlp_sparsity: 1.0,
        };
        let layer = TransformerLayer::new(cfg.clone(), 7);
        let tokens: Vec<Vec<f32>> = (0..4)
            .map(|t| (0..32).map(|i| ((t * 32 + i) as f32 * 0.11).sin()).collect())
            .collect();
        let all_heads: Vec<usize> = (0..4).collect();
        let all_neurons: Vec<usize> = (0..64).collect();

        let mut kv1 = SimpleKvCache::new(4, 8);
        let mut kv2 = SimpleKvCache::new(4, 8);
        for tok in &tokens {
            let o1 = layer.forward_decode_kv(tok, &mut kv1, &all_heads, &all_neurons);
            // Also verify duplicate head/neuron indices do not double-count!
            let dup_heads = vec![0, 1, 1, 2, 3, 0];
            let o2 = layer.forward_decode_kv(tok, &mut kv2, &dup_heads, &all_neurons);
            for (a, b) in o1.iter().zip(o2.iter()) {
                assert!((a - b).abs() < 1e-5, "o1={a} o2={b}");
            }
        }
        assert_eq!(kv1.seq_len, 4);
    }
}
