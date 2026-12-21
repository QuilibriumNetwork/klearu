use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd};

use crate::transformer::{Linear, SimpleKvCache, TransformerConfig};

/// Sparse multi-head attention computing only selected heads, with sparse
/// transposed `o_proj` accumulation (never running `o_proj` densely on zeroed heads).
pub struct SparseAttention {
    pub config: TransformerConfig,
}

impl SparseAttention {
    pub fn new(config: TransformerConfig) -> Self {
        Self { config }
    }

    fn normalize_heads(&self, selected_heads: &[usize]) -> Vec<usize> {
        let mut heads: Vec<usize> = selected_heads
            .iter()
            .copied()
            .filter(|&h| h < self.config.num_heads)
            .collect();
        heads.sort_unstable();
        heads.dedup();
        heads
    }

    /// Single-token sparse attention forward (per-head `softmax([s]) == 1.0`,
    /// consistent with multi-token causal attention at `seq_len = 1`, and using
    /// sparse transposed `o_proj` accumulation).
    pub fn forward(
        &self,
        input: &[f32],
        q_proj: &Linear,
        k_proj: &Linear,
        v_proj: &Linear,
        o_proj: &Linear,
        selected_heads: &[usize],
    ) -> Vec<f32> {
        let mut kv = SimpleKvCache::new(self.config.num_heads, self.config.head_dim);
        self.forward_decode_kv(input, q_proj, k_proj, v_proj, o_proj, &mut kv, selected_heads)
    }

    /// Real autoregressive multi-token causal attention step with a KV cache:
    /// - Projects & appends **dense** `K` and `V` for all heads so future decode
    ///   steps never see stale/zero KV cache entries when head selection changes.
    /// - Projects `Q`, runs scaled dot-product `softmax(Q K^T / sqrt(d_k)) V`,
    ///   and accumulates `o_proj` **only** for `selected_heads` via SIMD AXPY.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_kv(
        &self,
        input: &[f32],
        q_proj: &Linear,
        k_proj: &Linear,
        v_proj: &Linear,
        o_proj: &Linear,
        kv_cache: &mut SimpleKvCache,
        selected_heads: &[usize],
    ) -> Vec<f32> {
        let head_dim = self.config.head_dim;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        // Always update KV cache densely so every head has valid history on future steps.
        let k_all = k_proj.forward(input);
        let v_all = v_proj.forward(input);
        kv_cache.append(&k_all, &v_all);

        let heads = self.normalize_heads(selected_heads);
        let mut output = o_proj.bias.clone();
        if heads.is_empty() {
            return output;
        }

        let seq_len = kv_cache.seq_len;
        let mut q_head = vec![0.0f32; head_dim];
        let mut scores = vec![0.0f32; seq_len];
        let mut head_out = vec![0.0f32; head_dim];

        for &head in &heads {
            let start = head * head_dim;
            for d in 0..head_dim {
                let row = start + d;
                q_head[d] = dense_dot_dense_simd(q_proj.weights.get_weights(row), input)
                    + q_proj.bias[row];
            }

            // Scaled dot-product attention scores over 0..seq_len
            let mut max_score = f32::NEG_INFINITY;
            for pos in 0..seq_len {
                let s = dense_dot_dense_simd(&q_head, kv_cache.key_head(pos, head)) * inv_sqrt_d;
                scores[pos] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            // Numerically stable softmax
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            // Weighted V accumulation via SIMD AXPY
            head_out.fill(0.0);
            for (pos, &w) in scores.iter().enumerate() {
                let prob = w * inv_sum;
                axpy_simd(&mut head_out, kv_cache.value_head(pos, head), prob);
            }

            // Sparse o_proj accumulation strictly for this head's columns
            if let Some(ot) = &o_proj.weights_t {
                for d in 0..head_dim {
                    axpy_simd(&mut output, ot.get_weights(start + d), head_out[d]);
                }
            } else {
                for r in 0..o_proj.out_features {
                    let row = o_proj.weights.get_weights(r);
                    output[r] += dense_dot_dense_simd(&row[start..start + head_dim], &head_out);
                }
            }
        }

        output
    }

    /// True FLOPs savings fraction for KV-cached decode (K/V stay dense for cache
    /// integrity; Q, attention, and O scale linearly with `num_selected / num_heads`).
    pub fn flops_savings(&self, num_selected: usize) -> f32 {
        if self.config.num_heads == 0 {
            return 0.0;
        }
        let keep = (num_selected.min(self.config.num_heads) as f32) / self.config.num_heads as f32;
        // Of the 4 linear projections (Q, K, V, O), Q and O (50%) are sparsified while K/V stay dense.
        (0.5 * (1.0 - keep)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::TransformerConfig;

    fn make_config() -> TransformerConfig {
        TransformerConfig {
            hidden_size: 64,
            num_heads: 4,
            head_dim: 16,
            intermediate_size: 128,
            num_layers: 1,
            max_seq_len: 32,
            layer_norm_eps: 1e-5,
            head_sparsity: 0.5,
            mlp_sparsity: 0.1,
        }
    }

    #[test]
    fn test_sparse_attention_output_shape() {
        let config = make_config();
        let sa = SparseAttention::new(config.clone());

        let q_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 10);
        let k_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 11);
        let v_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 12);
        let o_proj = Linear::new(config.num_heads * config.head_dim, config.hidden_size, 13)
            .with_transposed();

        let input = vec![0.5f32; config.hidden_size];
        let output = sa.forward(&input, &q_proj, &k_proj, &v_proj, &o_proj, &[0, 2]);
        assert_eq!(output.len(), config.hidden_size);
    }

    #[test]
    fn test_sparse_kv_decode_matches_exact_causal_softmax_dense() {
        let config = make_config();
        let sa = SparseAttention::new(config.clone());

        let q_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 10);
        let k_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 11);
        let v_proj = Linear::new(config.hidden_size, config.num_heads * config.head_dim, 12);
        let o_proj = Linear::new(config.num_heads * config.head_dim, config.hidden_size, 13)
            .with_transposed();

        let seq: Vec<Vec<f32>> = (0..5)
            .map(|t| (0..64).map(|i| ((t * 64 + i) as f32 * 0.19).sin()).collect())
            .collect();
        let all_heads: Vec<usize> = (0..config.num_heads).collect();
        let mut kv = SimpleKvCache::new(config.num_heads, config.head_dim);

        // Reference: accumulate K, V and compute exact causal softmax attention manually.
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for tok in &seq {
            let sparse_out = sa.forward_decode_kv(
                tok, &q_proj, &k_proj, &v_proj, &o_proj, &mut kv, &all_heads,
            );
            let q = q_proj.forward(tok);
            ks.push(k_proj.forward(tok));
            vs.push(v_proj.forward(tok));

            let mut concat = vec![0.0f32; config.num_heads * config.head_dim];
            let scale = 1.0 / (config.head_dim as f32).sqrt();
            for h in 0..config.num_heads {
                let s = h * config.head_dim;
                let e = s + config.head_dim;
                let mut sc: Vec<f32> = ks
                    .iter()
                    .map(|k| q[s..e].iter().zip(&k[s..e]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in &mut sc {
                    *v = (*v - m).exp();
                    sum += *v;
                }
                for (pos, &w) in sc.iter().enumerate() {
                    let p = w / sum;
                    for d in 0..config.head_dim {
                        concat[s + d] += p * vs[pos][s + d];
                    }
                }
            }
            let dense_out = o_proj.forward(&concat);
            for (i, (a, b)) in sparse_out.iter().zip(dense_out.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "mismatch at {i}: sparse={a}, dense={b}");
            }
        }
    }

    #[test]
    fn test_flops_savings() {
        let sa = SparseAttention::new(make_config());
        // 2 of 4 heads kept -> 50% of Q & O saved = 25% of QKVO projection FLOPs.
        assert!((sa.flops_savings(2) - 0.25).abs() < 1e-6);
        assert!(sa.flops_savings(4).abs() < 1e-6);
    }
}
