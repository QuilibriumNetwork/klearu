#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::model::mlp::{silu, Mlp};

/// Sparse MLP: only compute selected neurons in the intermediate layer.
///
/// Deduplicates & sorts `active_neurons`, fuses `gate_proj` + `up_proj` over
/// active neurons using SIMD dot products (both FP32 and native BF16), and
/// accumulates `down_proj` via contiguous SIMD AXPY over lazily-transposed
/// `down_proj_t` — eliminating scalar random gathers.
pub fn forward_sparse(mlp: &Mlp, input: &[f32], active_neurons: &[usize]) -> Vec<f32> {
    let hidden_size = mlp.down_proj.out_features();
    let mut output = vec![0.0f32; hidden_size];
    let mut scratch_indices = Vec::with_capacity(active_neurons.len());
    let mut scratch_acts = Vec::with_capacity(active_neurons.len());
    forward_sparse_into(
        mlp,
        input,
        active_neurons,
        &mut output,
        &mut scratch_indices,
        &mut scratch_acts,
    );
    output
}

/// Scratch-buffered sparse MLP writing into `output[..hidden_size]`.
pub fn forward_sparse_into(
    mlp: &Mlp,
    input: &[f32],
    active_neurons: &[usize],
    output: &mut [f32],
    scratch_indices: &mut Vec<usize>,
    scratch_acts: &mut Vec<f32>,
) {
    let hidden_size = mlp.down_proj.out_features();
    let intermediate_size = mlp.intermediate_size();

    // Filter out-of-range indices, sort ascending for sequential memory access, and deduplicate.
    scratch_indices.clear();
    scratch_indices.extend(
        active_neurons
            .iter()
            .copied()
            .filter(|&n| n < intermediate_size),
    );
    scratch_indices.sort_unstable();
    scratch_indices.dedup();

    let k = scratch_indices.len();
    if k == 0 {
        output[..hidden_size].fill(0.0);
        return;
    }

    // Fused gate_proj + up_proj + SiLU(gate) * up over sorted active neurons.
    scratch_acts.resize(k, 0.0);
    let gate_proj = &mlp.gate_proj;
    let up_proj = &mlp.up_proj;

    #[cfg(feature = "parallel")]
    const PARALLEL_THRESHOLD: usize = 65_536;

    #[cfg(feature = "parallel")]
    if k * input.len() >= PARALLEL_THRESHOLD {
        scratch_acts[..k]
            .par_chunks_mut(32)
            .zip(scratch_indices.par_chunks(32))
            .for_each(|(act_chunk, idx_chunk)| {
                for (a, &neuron_idx) in act_chunk.iter_mut().zip(idx_chunk.iter()) {
                    let g = gate_proj.dot_row(neuron_idx, input);
                    let u = up_proj.dot_row(neuron_idx, input);
                    *a = silu(g) * u;
                }
            });
    } else {
        for (a, &neuron_idx) in scratch_acts[..k].iter_mut().zip(scratch_indices.iter()) {
            let g = gate_proj.dot_row(neuron_idx, input);
            let u = up_proj.dot_row(neuron_idx, input);
            *a = silu(g) * u;
        }
    }

    #[cfg(not(feature = "parallel"))]
    for (a, &neuron_idx) in scratch_acts[..k].iter_mut().zip(scratch_indices.iter()) {
        let g = gate_proj.dot_row(neuron_idx, input);
        let u = up_proj.dot_row(neuron_idx, input);
        *a = silu(g) * u;
    }

    // Contiguous SIMD AXPY over transposed down_proj (FP32 `axpy_simd` or BF16 `bf16_axpy_f32_simd`).
    mlp.down_proj
        .forward_axpy_sparse(scratch_indices, &scratch_acts[..k], output);
}

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_accel::bf16::ContiguousBf16WeightStore;

    #[test]
    fn test_sparse_mlp_output_shape() {
        let mlp = Mlp::new(8, 16);
        let input = vec![0.1; 8];
        let active = vec![0, 2, 5, 10];
        let output = forward_sparse(&mlp, &input, &active);
        assert_eq!(output.len(), 8);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_sparse_mlp_all_neurons_matches_dense_f32_and_dedups() {
        let mut mlp = Mlp::new(12, 24);
        for i in 0..24 {
            let gw: Vec<f32> = (0..12).map(|j| ((i * 5 + j * 3) as f32 * 0.13).sin()).collect();
            let uw: Vec<f32> = (0..12).map(|j| ((i * 7 + j * 2) as f32 * 0.17).cos()).collect();
            mlp.gate_proj.weights.set_weights(i, &gw);
            mlp.up_proj.weights.set_weights(i, &uw);
        }
        for j in 0..12 {
            let dw: Vec<f32> = (0..24).map(|c| ((j * 11 + c * 3) as f32 * 0.09).sin()).collect();
            mlp.down_proj.weights.set_weights(j, &dw);
        }

        let input: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.29).cos()).collect();
        let dense_out = mlp.forward(&input);

        // Pass unsorted + duplicated indices + out-of-range index 999
        let mut all_duped: Vec<usize> = (0..24).rev().collect();
        all_duped.extend([0, 5, 5, 23, 999]);
        let sparse_out = forward_sparse(&mlp, &input, &all_duped);

        for (d, s) in dense_out.iter().zip(sparse_out.iter()) {
            assert!(
                (d - s).abs() < 1e-4,
                "F32 sparse transposed MLP should match dense: {d} vs {s}"
            );
        }
    }

    #[test]
    fn test_sparse_mlp_all_neurons_matches_dense_bf16() {
        let (hidden, inter) = (16, 32);
        let mut mlp = Mlp::new(hidden, inter);
        let g_raw: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i as f32) * 0.11).sin() * 0.5)
            .collect();
        let u_raw: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let d_raw: Vec<f32> = (0..hidden * inter)
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();
        mlp.gate_proj
            .set_bf16(ContiguousBf16WeightStore::from_f32_row_major(inter, hidden, &g_raw));
        mlp.up_proj
            .set_bf16(ContiguousBf16WeightStore::from_f32_row_major(inter, hidden, &u_raw));
        mlp.down_proj
            .set_bf16(ContiguousBf16WeightStore::from_f32_row_major(hidden, inter, &d_raw));

        let input: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.31).sin()).collect();
        let dense_out = mlp.forward(&input);
        let all_neurons: Vec<usize> = (0..inter).collect();
        let sparse_out = forward_sparse(&mlp, &input, &all_neurons);

        for (d, s) in dense_out.iter().zip(sparse_out.iter()) {
            assert!(
                (d - s).abs() < 1e-4,
                "BF16 sparse transposed MLP should match dense: {d} vs {s}"
            );
        }
    }
}
