//! Dense training SDPA. BLAS performs the contractions (including zero-transpose
//! `sgemm_atrans_b` in backward); heads run in parallel with Rayon.
use crate::model::ImageTransformerConfig;
use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_atrans_b, sgemm_row_major};
use rayon::prelude::*;

fn head(x: &[f32], n: usize, d: usize, dh: usize, hi: usize, out: &mut [f32]) {
    for t in 0..n {
        out[t * dh..(t + 1) * dh].copy_from_slice(&x[t * d + hi * dh..t * d + (hi + 1) * dh]);
    }
}
fn scatter(x: &[f32], n: usize, d: usize, dh: usize, hi: usize, out: &mut [f32]) {
    for t in 0..n {
        out[t * d + hi * dh..t * d + (hi + 1) * dh].copy_from_slice(&x[t * dh..(t + 1) * dh]);
    }
}
fn mm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    sgemm_row_major(m, n, k, 1.0, a, k, b, n, 0.0, out, n);
}

pub(crate) fn forward(
    cfg: &ImageTransformerConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
) -> (Vec<f32>, Vec<f32>) {
    let d = cfg.hidden_size;
    let dh = cfg.head_dim();
    let inv_sqrt_dh = 1.0_f32 / (dh as f32).sqrt();
    let mut weights = vec![0.0; cfg.num_heads * n * n];
    let head_outs: Vec<Vec<f32>> = weights
        .par_chunks_mut(n * n)
        .enumerate()
        .map(|(hi, aw)| {
            let mut qh = vec![0.0; n * dh];
            let mut kh = vec![0.0; n * dh];
            let mut vh = vec![0.0; n * dh];
            let mut oh = vec![0.0; n * dh];
            head(q, n, d, dh, hi, &mut qh);
            head(k, n, d, dh, hi, &mut kh);
            head(v, n, d, dh, hi, &mut vh);
            sgemm_a_btrans(n, n, dh, &qh, &kh, aw);
            for i in 0..n {
                let row = &mut aw[i * n..(i + 1) * n];
                let mut max = f32::NEG_INFINITY;
                for x in &mut row[..=i] {
                    *x *= inv_sqrt_dh;
                    if *x > max {
                        max = *x;
                    }
                }
                let mut sum = 0.0_f32;
                for x in &mut row[..=i] {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                let inv_sum = 1.0 / sum;
                for x in &mut row[..=i] {
                    *x *= inv_sum;
                }
                row[i + 1..].fill(0.0);
            }
            mm(n, dh, n, aw, &vh, &mut oh);
            oh
        })
        .collect();

    let mut out = vec![0.0; n * d];
    for (hi, oh) in head_outs.iter().enumerate() {
        scatter(oh, n, d, dh, hi, &mut out);
    }
    (weights, out)
}

pub(crate) fn backward(
    cfg: &ImageTransformerConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    weights: &[f32],
    grad_out: &[f32],
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = cfg.hidden_size;
    let dh = cfg.head_dim();
    let inv_sqrt_dh = 1.0_f32 / (dh as f32).sqrt();
    let per_head: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..cfg.num_heads)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0; n * dh];
            let mut kh = vec![0.0; n * dh];
            let mut vh = vec![0.0; n * dh];
            let mut gh = vec![0.0; n * dh];
            let mut gqh = vec![0.0; n * dh];
            let mut gkh = vec![0.0; n * dh];
            let mut gvh = vec![0.0; n * dh];
            let mut scores_grad = vec![0.0; n * n];
            head(q, n, d, dh, hi, &mut qh);
            head(k, n, d, dh, hi, &mut kh);
            head(v, n, d, dh, hi, &mut vh);
            head(grad_out, n, d, dh, hi, &mut gh);
            let aw = &weights[hi * n * n..(hi + 1) * n * n];
            // gvh = aw^T @ gh (zero transpose!)
            sgemm_atrans_b(n, dh, n, 1.0, aw, &gh, 0.0, &mut gvh);
            sgemm_a_btrans(n, n, dh, &gh, &vh, &mut scores_grad);
            for i in 0..n {
                let row = &mut scores_grad[i * n..(i + 1) * n];
                let a = &aw[i * n..(i + 1) * n];
                let dot: f32 = (0..=i).map(|j| row[j] * a[j]).sum();
                for j in 0..=i {
                    row[j] = a[j] * (row[j] - dot) * inv_sqrt_dh;
                }
                row[i + 1..].fill(0.0);
            }
            mm(n, dh, n, &scores_grad, &kh, &mut gqh);
            // gkh = scores_grad^T @ qh (zero transpose!)
            sgemm_atrans_b(n, dh, n, 1.0, &scores_grad, &qh, 0.0, &mut gkh);
            (gqh, gkh, gvh)
        })
        .collect();

    let (mut gq, mut gk, mut gv) = (vec![0.0; n * d], vec![0.0; n * d], vec![0.0; n * d]);
    for (hi, (gqh, gkh, gvh)) in per_head.iter().enumerate() {
        scatter(gqh, n, d, dh, hi, &mut gq);
        scatter(gkh, n, d, dh, hi, &mut gk);
        scatter(gvh, n, d, dh, hi, &mut gv);
    }
    (gq, gk, gv)
}
