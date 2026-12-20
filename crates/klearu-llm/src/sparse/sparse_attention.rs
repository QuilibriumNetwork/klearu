use crate::model::attention::{
    compute_head_attention_into, rms_norm_one_plus, Attention, KvSparsityConfig,
};
use crate::model::kv_cache::KvCache;
use crate::model::rope::RotaryEmbedding;

/// Reusable scratch buffers for zero-allocation sparse attention decode.
#[derive(Default)]
pub struct SparseAttentionScratch {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub valid_heads: Vec<usize>,
    pub q_row_indices: Vec<usize>,
    pub q_active: Vec<f32>,
    pub active_out: Vec<f32>,
    pub scores: Vec<f32>,
    pub positions: Vec<usize>,
}

impl SparseAttentionScratch {
    pub fn new(num_heads: usize, num_kv_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        Self {
            k: vec![0.0; num_kv_heads * head_dim],
            v: vec![0.0; num_kv_heads * head_dim],
            valid_heads: Vec::with_capacity(num_heads),
            q_row_indices: Vec::with_capacity(num_heads * head_dim),
            q_active: Vec::with_capacity(num_heads * head_dim),
            active_out: Vec::with_capacity(num_heads * head_dim),
            scores: Vec::with_capacity(max_seq_len),
            positions: Vec::new(),
        }
    }
}

/// Sparse attention: only project Q and O for selected heads, while keeping
/// full K/V cache updates (including per-head K RMSNorm + RoPE!) for future tokens.
///
/// Falls back to dense attention automatically when `attn.output_gate` is enabled
/// (Qwen3.5 gated full attention).
pub fn forward_sparse(
    attn: &Attention,
    input: &[f32],
    position: usize,
    rope: &RotaryEmbedding,
    kv_cache: &mut KvCache,
    active_heads: &[usize],
) -> Vec<f32> {
    let hidden_size = attn.o_proj.out_features();
    let mut output = vec![0.0f32; hidden_size];
    let mut scratch = SparseAttentionScratch::default();
    forward_sparse_into(
        attn,
        input,
        position,
        rope,
        kv_cache,
        active_heads,
        None,
        &mut output,
        &mut scratch,
    );
    output
}

/// Scratch-buffered sparse attention writing into `output[..hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_sparse_into(
    attn: &Attention,
    input: &[f32],
    position: usize,
    rope: &RotaryEmbedding,
    kv_cache: &mut KvCache,
    active_heads: &[usize],
    kv_sparsity: Option<&KvSparsityConfig>,
    output: &mut [f32],
    scratch: &mut SparseAttentionScratch,
) {
    // Gated full attention (doubled q_proj + sigmoid gate) always runs dense.
    if attn.output_gate {
        attn.forward_into_with_kv_sparsity(input, position, rope, kv_cache, output, kv_sparsity);
        return;
    }

    let num_heads = attn.num_heads();
    let num_kv_heads = attn.num_kv_heads();
    let head_dim = attn.head_dim();
    let gqa_group_size = num_heads / num_kv_heads;
    let kv_dim = num_kv_heads * head_dim;
    let hidden_size = attn.o_proj.out_features();

    // Filter, sort, and deduplicate active heads once.
    scratch.valid_heads.clear();
    scratch
        .valid_heads
        .extend(active_heads.iter().copied().filter(|&h| h < num_heads));
    scratch.valid_heads.sort_unstable();
    scratch.valid_heads.dedup();

    // Project K, V fully so future positions always have complete, exact KV history.
    scratch.k.resize(kv_dim, 0.0);
    scratch.v.resize(kv_dim, 0.0);
    attn.k_proj.forward(input, &mut scratch.k[..kv_dim]);
    attn.v_proj.forward(input, &mut scratch.v[..kv_dim]);

    // Per-head K RMSNorm (matches dense Attention::forward_into_opt exactly so
    // Qwen3/Gemma2/3 never corrupt K vectors in kv_cache!).
    if let Some(ref kw) = attn.k_norm_weight {
        for h in 0..num_kv_heads {
            let off = h * head_dim;
            rms_norm_one_plus(&mut scratch.k[off..off + head_dim], kw, attn.qk_norm_eps);
        }
    }

    for h in 0..num_kv_heads {
        rope.apply(&mut scratch.k[h * head_dim..(h + 1) * head_dim], position);
    }
    kv_cache.append(&scratch.k[..kv_dim], &scratch.v[..kv_dim]);

    let n_active = scratch.valid_heads.len();
    if n_active == 0 {
        output[..hidden_size].fill(0.0);
        return;
    }

    // Sparse Q projection: compute ONLY rows belonging to active heads.
    scratch.q_row_indices.clear();
    for &h in &scratch.valid_heads {
        let base = h * head_dim;
        for d in 0..head_dim {
            scratch.q_row_indices.push(base + d);
        }
    }
    let q_active_len = scratch.q_row_indices.len();
    scratch.q_active.resize(q_active_len, 0.0);
    attn.q_proj
        .forward_sparse(input, &scratch.q_row_indices, &mut scratch.q_active[..q_active_len]);

    // Per-head Q RMSNorm (matches dense Attention::forward_into_opt exactly).
    if let Some(ref qw) = attn.q_norm_weight {
        for i in 0..n_active {
            let off = i * head_dim;
            rms_norm_one_plus(&mut scratch.q_active[off..off + head_dim], qw, attn.qk_norm_eps);
        }
    }
    for i in 0..n_active {
        rope.apply(
            &mut scratch.q_active[i * head_dim..(i + 1) * head_dim],
            position,
        );
    }

    let seq_len = kv_cache.current_len();
    let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();

    // Compute attention ONLY for active heads (with SIMD V-accumulation and optional KV sparsity).
    scratch.active_out.resize(q_active_len, 0.0);
    for (idx, &h) in scratch.valid_heads.iter().enumerate() {
        let kv_h = h / gqa_group_size;
        let q_head = &scratch.q_active[idx * head_dim..(idx + 1) * head_dim];
        let head_out = &mut scratch.active_out[idx * head_dim..(idx + 1) * head_dim];
        compute_head_attention_into(
            q_head,
            kv_cache,
            kv_h,
            seq_len,
            inv_sqrt_dk,
            kv_sparsity,
            &mut scratch.scores,
            &mut scratch.positions,
            head_out,
            None,
        );
    }

    // Sparse O projection over active head blocks (supports both FP32 and native BF16 weights!).
    attn.o_proj.forward_sparse_blocks(
        &scratch.valid_heads,
        head_dim,
        &scratch.active_out[..q_active_len],
        output,
    );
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
        let active_heads = vec![0, 2];
        let output = forward_sparse(&attn, &input, 0, &rope, &mut kv_cache, &active_heads);

        assert_eq!(output.len(), hidden_size);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_sparse_attention_with_qk_rmsnorm_matches_dense_and_preserves_kv_cache() {
        let (hidden_size, num_heads, num_kv_heads, head_dim) = (16, 4, 2, 4);
        let mut attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        // Enable Q/K RMSNorm (Qwen3 / Gemma2/3 style) with non-trivial weights!
        attn.q_norm_weight = Some(vec![0.25, -0.1, 0.5, 0.15]);
        attn.k_norm_weight = Some(vec![-0.2, 0.4, 0.1, -0.3]);
        attn.qk_norm_eps = 1e-6;

        for r in 0..attn.q_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 3 + c * 5) as f32 * 0.13).sin() * 0.4)
                .collect();
            attn.q_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.k_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 7 + c * 2) as f32 * 0.17).cos() * 0.4)
                .collect();
            attn.k_proj.weights.set_weights(r, &row);
            attn.v_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.o_proj.out_features() {
            let row: Vec<f32> = (0..attn.o_proj.in_features())
                .map(|c| ((r * 2 + c * 9) as f32 * 0.11).sin() * 0.3)
                .collect();
            attn.o_proj.weights.set_weights(r, &row);
        }

        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let mut kv_dense = KvCache::new(num_kv_heads, 32, head_dim);
        let mut kv_sparse = KvCache::new(num_kv_heads, 32, head_dim);

        // Pass unsorted + duplicate head indices covering all heads
        let all_heads_duped = vec![3, 1, 2, 0, 2, 1];
        for pos in 0..4 {
            let input: Vec<f32> = (0..hidden_size)
                .map(|i| ((pos * 11 + i * 3) as f32 * 0.21).sin())
                .collect();
            let d_out = attn.forward(&input, pos, &rope, &mut kv_dense);
            let s_out = forward_sparse(&attn, &input, pos, &rope, &mut kv_sparse, &all_heads_duped);

            for (a, b) in d_out.iter().zip(s_out.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "pos={pos}: Q/K norm sparse vs dense mismatch: {a} vs {b}"
                );
            }
        }

        // Exact KV cache match across all positions and KV heads!
        assert_eq!(kv_dense.current_len(), kv_sparse.current_len());
        for kv_h in 0..num_kv_heads {
            let k_d = kv_dense.k_head_positions(kv_h, 4);
            let k_s = kv_sparse.k_head_positions(kv_h, 4);
            let v_d = kv_dense.v_head_positions(kv_h, 4);
            let v_s = kv_sparse.v_head_positions(kv_h, 4);
            for (a, b) in k_d.iter().zip(k_s.iter()) {
                assert!((a - b).abs() < 1e-6, "KV K cache corrupted: {a} vs {b}");
            }
            for (a, b) in v_d.iter().zip(v_s.iter()) {
                assert!((a - b).abs() < 1e-6, "KV V cache mismatch: {a} vs {b}");
            }
        }
    }
}
