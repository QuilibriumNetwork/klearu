use crate::model::attention::Attention;
use crate::model::kv_cache::KvCache;
use crate::model::rope::RotaryEmbedding;
use klearu_accel::simd::dense_dot_dense_simd;

/// Sparse attention: only project Q and O for selected heads, while keeping
/// full K/V cache updates for future tokens (standard DejaVu semantics).
pub fn forward_sparse(
    attn: &Attention,
    input: &[f32],
    position: usize,
    rope: &RotaryEmbedding,
    kv_cache: &mut KvCache,
    active_heads: &[usize],
) -> Vec<f32> {
    let num_heads = attn.num_heads();
    let num_kv_heads = attn.num_kv_heads();
    let head_dim = attn.head_dim();
    let gqa_group_size = num_heads / num_kv_heads;
    let kv_dim = num_kv_heads * head_dim;

    // Filter valid active heads once.
    let valid_heads: Vec<usize> = active_heads
        .iter()
        .copied()
        .filter(|&h| h < num_heads)
        .collect();

    // Project K, V fully so future positions always have complete KV history.
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    attn.k_proj.forward(input, &mut k);
    attn.v_proj.forward(input, &mut v);
    for h in 0..num_kv_heads {
        rope.apply(&mut k[h * head_dim..(h + 1) * head_dim], position);
    }
    kv_cache.append(&k, &v);

    let hidden_size = attn.o_proj.out_features();
    if valid_heads.is_empty() {
        return vec![0.0f32; hidden_size];
    }

    // Sparse Q projection: compute ONLY rows belonging to active heads.
    let mut q_row_indices = Vec::with_capacity(valid_heads.len() * head_dim);
    for &h in &valid_heads {
        let base = h * head_dim;
        for d in 0..head_dim {
            q_row_indices.push(base + d);
        }
    }
    let mut q_active = vec![0.0f32; q_row_indices.len()];
    attn.q_proj.forward_sparse(input, &q_row_indices, &mut q_active);
    for i in 0..valid_heads.len() {
        rope.apply(&mut q_active[i * head_dim..(i + 1) * head_dim], position);
    }

    let seq_len = kv_cache.current_len();
    let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();

    // Compute attention ONLY for active heads.
    let mut active_out = vec![0.0f32; valid_heads.len() * head_dim];
    let mut scores = vec![0.0f32; seq_len];
    for (idx, &h) in valid_heads.iter().enumerate() {
        let kv_h = h / gqa_group_size;
        let q_head = &q_active[idx * head_dim..(idx + 1) * head_dim];
        for j in 0..seq_len {
            let k_j = kv_cache.k_at(kv_h, j);
            scores[j] = dense_dot_dense_simd(q_head, k_j) * inv_sqrt_dk;
        }
        softmax_inplace(&mut scores);

        let head_out = &mut active_out[idx * head_dim..(idx + 1) * head_dim];
        for (j, &score) in scores.iter().enumerate() {
            let v_j = kv_cache.v_at(kv_h, j);
            for (d, &vv) in head_out.iter_mut().zip(v_j.iter()) {
                *d += score * vv;
            }
        }
    }

    // Sparse O projection: accumulate dot products over active head blocks only.
    let mut output = vec![0.0f32; hidden_size];
    let o_weights = &attn.o_proj.weights;
    let compute_row = |j: usize| -> f32 {
        let w = o_weights.get_weights(j);
        let mut sum = 0.0f32;
        for (idx, &h) in valid_heads.iter().enumerate() {
            let w_blk = &w[h * head_dim..(h + 1) * head_dim];
            let a_blk = &active_out[idx * head_dim..(idx + 1) * head_dim];
            sum += dense_dot_dense_simd(w_blk, a_blk);
        }
        sum
    };

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        if hidden_size * valid_heads.len() * head_dim >= 131_072 {
            output
                .par_iter_mut()
                .enumerate()
                .for_each(|(j, out)| *out = compute_row(j));
            return output;
        }
    }
    for (j, out) in output.iter_mut().enumerate() {
        *out = compute_row(j);
    }
    output
}

fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_attention_subset() {
        let hidden_size = 16;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 4;

        let attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let mut kv_cache = KvCache::new(num_kv_heads, 32, head_dim);

        let input = vec![0.1; hidden_size];

        // Use only 2 of 4 heads
        let active_heads = vec![0, 2];
        let output = forward_sparse(&attn, &input, 0, &rope, &mut kv_cache, &active_heads);

        assert_eq!(output.len(), hidden_size);
        assert!(output.iter().all(|x| x.is_finite()));
    }
}
