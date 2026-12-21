use std::borrow::Cow;

use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::simd::{dense_dot_dense_simd, sparse_dot_dense_simd};

use crate::layers::{LinearBias, gelu_inplace};

/// Filter out-of-bounds indices, sort ascending, and deduplicate.
///
/// Zero allocations when `indices` is already strictly ascending and in-bounds
/// (the common case when coming from `SparsityPredictor::select_top_k`).
pub fn sanitize_active_indices<'a>(indices: &'a [usize], limit: usize) -> Cow<'a, [usize]> {
    let is_clean = indices.iter().all(|&i| i < limit) && indices.windows(2).all(|w| w[0] < w[1]);
    if is_clean {
        Cow::Borrowed(indices)
    } else {
        let mut clean: Vec<usize> = indices.iter().copied().filter(|&i| i < limit).collect();
        clean.sort_unstable();
        clean.dedup();
        Cow::Owned(clean)
    }
}

/// Pack selected columns `active` of a `[out_dim, hidden_dim]` weight matrix into a
/// cache-friendly transposed `[active.len(), out_dim]` row-major buffer for `sgemm_nn`.
///
/// Specifically: `dst[si * out_dim + out_d] = weights[out_d, active[si]]`.
pub(crate) fn pack_transposed_columns(
    layer: &LinearBias,
    active: &[usize],
) -> Vec<f32> {
    let k = active.len();
    let out_dim = layer.out_features();
    let mut packed_t = vec![0.0f32; k * out_dim];

    const TILE: usize = 32;
    for d0 in (0..out_dim).step_by(TILE) {
        let d_end = (d0 + TILE).min(out_dim);
        for out_d in d0..d_end {
            let src_row = layer.weights.get_weights(out_d);
            for (si, &neuron_idx) in active.iter().enumerate() {
                packed_t[si * out_dim + out_d] = src_row[neuron_idx];
            }
        }
    }

    packed_t
}

/// Pack selected rows `active` of a `[hidden_dim, in_dim]` weight matrix and bias vector
/// into contiguous `[active.len(), in_dim]` and `[active.len()]` buffers for `sgemm_nt`.
pub(crate) fn pack_selected_rows(
    layer: &LinearBias,
    active: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    let k = active.len();
    let in_dim = layer.in_features();
    let mut w_packed = vec![0.0f32; k * in_dim];
    let mut b_packed = Vec::with_capacity(k);

    for (si, &neuron_idx) in active.iter().enumerate() {
        w_packed[si * in_dim..(si + 1) * in_dim]
            .copy_from_slice(layer.weights.get_weights(neuron_idx));
        b_packed.push(layer.bias[neuron_idx]);
    }

    (w_packed, b_packed)
}

/// Block-level batched sparse MLP forward using packed-weight BLAS SGEMM:
///
/// 1. Deduplicates & sorts `active_neurons` ascending (`K = active.len()`).
/// 2. Packs `W_fc1[active, :]` (`[K, D_in]`) and `W_fc2_T[active, :]` (`[K, D_out]`) ONCE per block.
/// 3. Computes `hidden [N, K] = X [N, D_in] @ W_fc1_packed^T + b1_packed` via `sgemm_nt`.
/// 4. Applies GELU in-place.
/// 5. Computes `out [N, D_out] = hidden [N, K] @ W_fc2_packed_T + b2` via `sgemm_nn`.
///
/// - `input`: `[seq_len, fc1.in_features()]`
/// - Returns: `[seq_len, fc2.out_features()]`
pub fn forward_sparse_mlp_batch(
    fc1: &LinearBias,
    fc2: &LinearBias,
    input: &[f32],
    seq_len: usize,
    active_neurons: &[usize],
) -> Vec<f32> {
    let d_in = fc1.in_features();
    let h = fc1.out_features().min(fc2.in_features());
    let d_out = fc2.out_features();
    debug_assert_eq!(input.len(), seq_len * d_in);

    if seq_len == 0 || d_out == 0 {
        return Vec::new();
    }

    let active = sanitize_active_indices(active_neurons, h);
    let k = active.len();
    if k == 0 {
        let mut output = vec![0.0f32; seq_len * d_out];
        for t in 0..seq_len {
            output[t * d_out..(t + 1) * d_out].copy_from_slice(&fc2.bias);
        }
        return output;
    }

    // 1. Pack W_fc1[active, :] and b1[active] ONCE for the whole block
    let (w1_packed, b1_packed) = pack_selected_rows(fc1, &active);

    // 2. hidden[N, K] = X[N, D_in] @ W_fc1_packed[K, D_in]^T + b1_packed
    let mut hidden = vec![0.0f32; seq_len * k];
    sgemm_nt(
        seq_len,
        k,
        d_in,
        1.0,
        input,
        d_in,
        &w1_packed,
        d_in,
        0.0,
        &mut hidden,
        k,
    );
    for t in 0..seq_len {
        let row = &mut hidden[t * k..(t + 1) * k];
        for (o, &b) in row.iter_mut().zip(b1_packed.iter()) {
            *o += b;
        }
    }

    // 3. GELU activation in-place
    gelu_inplace(&mut hidden);

    // 4. Pack W_fc2_T[active, :] ([K, D_out]) ONCE for the whole block
    let w2_packed_t = pack_transposed_columns(fc2, &active);

    // 5. out[N, D_out] = hidden[N, K] @ W_fc2_packed_T[K, D_out] + b2
    let mut output = vec![0.0f32; seq_len * d_out];
    sgemm_nn(
        seq_len,
        d_out,
        k,
        1.0,
        &hidden,
        k,
        &w2_packed_t,
        d_out,
        0.0,
        &mut output,
        d_out,
    );
    for t in 0..seq_len {
        let row = &mut output[t * d_out..(t + 1) * d_out];
        for (o, &b) in row.iter_mut().zip(fc2.bias.iter()) {
            *o += b;
        }
    }

    output
}

/// Single-token sparse MLP forward (backwards-compatible API).
///
/// Deduplicates & sorts `active_neurons`, uses 4-row tiled SIMD GEMV for `fc1`,
/// GELU activation, and SIMD dot products (`dense_dot_dense_simd` / `sparse_dot_dense_simd`)
/// for `fc2`.
pub fn forward_sparse_mlp(
    fc1: &LinearBias,
    fc2: &LinearBias,
    input: &[f32],
    active_neurons: &[usize],
) -> Vec<f32> {
    let h = fc1.out_features().min(fc2.in_features());
    let dim = fc2.out_features();
    let active = sanitize_active_indices(active_neurons, h);
    let k = active.len();

    if k == 0 {
        return fc2.bias.clone();
    }

    // Sparse fc1 using 4-row tiled SIMD GEMV
    let mut fc1_out = vec![0.0f32; k];
    fc1.forward_sparse(input, &active, &mut fc1_out);

    // GELU activation on sparse intermediate
    gelu_inplace(&mut fc1_out);

    let mut output = vec![0.0f32; dim];
    if k == h {
        // All neurons active: contiguous dense SIMD dot product
        for out_d in 0..dim {
            let w_row = fc2.weights.get_weights(out_d);
            output[out_d] = dense_dot_dense_simd(&w_row[..h], &fc1_out) + fc2.bias[out_d];
        }
    } else {
        // Sparse gather-dot using SIMD
        let indices_u32: Vec<u32> = active.iter().map(|&idx| idx as u32).collect();
        for out_d in 0..dim {
            let w_row = fc2.weights.get_weights(out_d);
            output[out_d] =
                sparse_dot_dense_simd(&indices_u32, &fc1_out, w_row) + fc2.bias[out_d];
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_nonzero_mlp(d_in: usize, hidden: usize, d_out: usize) -> (LinearBias, LinearBias) {
        let mut fc1 = LinearBias::new(d_in, hidden);
        let mut fc2 = LinearBias::new(hidden, d_out);
        for r in 0..hidden {
            let row: Vec<f32> = (0..d_in)
                .map(|c| ((r * d_in + c) as f32 * 0.13 + 0.1).sin() * 0.4)
                .collect();
            fc1.weights.set_weights(r, &row);
            fc1.bias[r] = ((r as f32) * 0.27).cos() * 0.15;
        }
        for r in 0..d_out {
            let row: Vec<f32> = (0..hidden)
                .map(|c| ((r * hidden + c) as f32 * 0.19 + 0.2).cos() * 0.3)
                .collect();
            fc2.weights.set_weights(r, &row);
            fc2.bias[r] = ((r as f32) * 0.31).sin() * 0.2;
        }
        (fc1, fc2)
    }

    #[test]
    fn test_sparse_mlp_all_neurons_matches_dense() {
        let (fc1, fc2) = make_nonzero_mlp(16, 48, 16);
        let input: Vec<f32> = (0..16).map(|i| (i as f32 * 0.23).sin() * 1.2).collect();

        let mut dense_fc1 = vec![0.0f32; 48];
        fc1.forward(&input, &mut dense_fc1);
        gelu_inplace(&mut dense_fc1);
        let mut dense_out = vec![0.0f32; 16];
        fc2.forward(&dense_fc1, &mut dense_out);

        let all_neurons: Vec<usize> = (0..48).collect();
        let sparse_out = forward_sparse_mlp(&fc1, &fc2, &input, &all_neurons);

        for i in 0..16 {
            assert!(
                (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                "dim[{i}]: dense={}, sparse={}",
                dense_out[i],
                sparse_out[i]
            );
        }
    }

    #[test]
    fn test_packed_sparse_mlp_batch_matches_dense_and_single() {
        let (d_in, hidden, d_out, seq_len) = (24, 64, 24, 9);
        let (fc1, fc2) = make_nonzero_mlp(d_in, hidden, d_out);
        let input: Vec<f32> = (0..seq_len * d_in)
            .map(|i| (i as f32 * 0.11).cos() * 0.9)
            .collect();

        // 1. Full-keep packed SGEMM vs dense BLAS SGEMM
        let mut dense_h = fc1.forward_batch_alloc(&input, seq_len);
        gelu_inplace(&mut dense_h);
        let dense_out = fc2.forward_batch_alloc(&dense_h, seq_len);

        let all: Vec<usize> = (0..hidden).collect();
        let packed_full = forward_sparse_mlp_batch(&fc1, &fc2, &input, seq_len, &all);
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - packed_full[i]).abs() < 1e-4,
                "full idx {i}: dense={}, packed={}",
                dense_out[i],
                packed_full[i]
            );
        }

        // 2. Partial active subset (with unsorted duplicates & OOB index!) vs single-token sparse
        let messy_active = vec![17, 3, 42, 3, 999, 0, 63, 17, 29, 8, 51];
        let packed_sub = forward_sparse_mlp_batch(&fc1, &fc2, &input, seq_len, &messy_active);
        for t in 0..seq_len {
            let single = forward_sparse_mlp(
                &fc1,
                &fc2,
                &input[t * d_in..(t + 1) * d_in],
                &messy_active,
            );
            for d in 0..d_out {
                assert!(
                    (packed_sub[t * d_out + d] - single[d]).abs() < 1e-4,
                    "sub t={t} d={d}: packed={}, single={}",
                    packed_sub[t * d_out + d],
                    single[d]
                );
            }
        }
    }
}
