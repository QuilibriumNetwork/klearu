//! Dense linear layer (fully connected). y = x · Wᵀ + b.
//!
//! Weight layout: row-major [out_features, in_features], matching
//! HuggingFace / PyTorch convention. The forward computes one output
//! row at a time as a dot product across the input.

use klearu_accel::blas::sgemm_nt;
use klearu_accel::e8::{
    choose_hadamard_block_size, fwht_block_inplace, fwht_rows_inplace, ContiguousE8WeightStore,
    E8Bits, HadamardMode, PreparedE8Input, DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;

#[derive(Clone)]
pub struct Linear {
    pub weight: Vec<f32>, // [out, in]; emptied when `e8` or `leech` is populated to free f32 RAM
    pub bias: Option<Vec<f32>>, // [out] or None
    pub e8: Option<ContiguousE8WeightStore>,
    pub leech: Option<ContiguousLeechWeightStore>,
    pub wy: Option<CompactWy>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    /// Minimum MACs (`out * in`) before parallelizing single-sample E8 / Leech row dots.
    const E8_PAR_THRESHOLD: usize = 131_072;

    pub fn new(in_features: usize, out_features: usize, has_bias: bool) -> Self {
        Self {
            weight: vec![0.0; in_features * out_features],
            bias: if has_bias { Some(vec![0.0; out_features]) } else { None },
            e8: None,
            leech: None,
            wy: None,
            in_features,
            out_features,
        }
    }

    /// Reconstruct dense FP32 row-major `[out_features, in_features]` weights from whichever
    /// backing store (`leech` + optional `wy`, `e8`, or raw `weight`) is currently active.
    fn materialize_f32_weights(&self) -> Option<Vec<f32>> {
        let expected = self.out_features * self.in_features;
        if expected == 0 {
            return None;
        }
        if let Some(ref store) = self.leech {
            let mut w = store.to_f32_row_major();
            if let Some(ref wy) = self.wy {
                if wy.k > 0 {
                    let mut unrot = vec![0.0f32; w.len()];
                    wy.apply(&w, self.out_features, &mut unrot);
                    w = unrot;
                    let hb = choose_hadamard_block_size(self.in_features, DEFAULT_HADAMARD_BLOCK);
                    if hb > 1 && store.right_block() == 1 {
                        fwht_rows_inplace(&mut w, self.out_features, self.in_features, hb);
                    }
                }
            }
            return Some(w);
        }
        if let Some(ref store) = self.e8 {
            return Some(store.to_f32_row_major());
        }
        if self.weight.len() == expected {
            return Some(self.weight.clone());
        }
        None
    }

    /// Quantize FP32 weights in-place into Hadamard (`Right`) + $E_8$ lattice storage
    /// (`3.25 bpw` or `2.25 bpw`) and release the FP32 weight vector to free host RAM.
    pub fn quantize_to_e8(&mut self, bits: E8Bits) {
        if let Some(ref existing) = self.e8 {
            if existing.bits() == bits {
                return;
            }
        }
        let Some(src) = self.materialize_f32_weights() else {
            return;
        };
        let store = ContiguousE8WeightStore::from_f32_row_major(
            self.out_features,
            self.in_features,
            &src,
            bits,
            HadamardMode::Right,
        );
        self.e8 = Some(store);
        self.leech = None;
        self.wy = None;
        // Drop and release the FP32 allocation back to the allocator.
        self.weight = Vec::new();
    }

    /// Quantize FP32 weights in-place into Hadamard (`Right`) + optional Compact WY Householder
    /// outlier alignment (`W' = (W H) Q`) + zero-LUT Leech $\Lambda_{24}$ lattice storage
    /// (`1.667 bpw` at `Bit1_5` or `2.667 bpw` at `Bit2_5`) and free the FP32 weight buffer.
    pub fn quantize_to_leech(&mut self, bits: LeechBits, wy_rank: usize) {
        if let Some(ref existing) = self.leech {
            let cur_wy = self.wy.as_ref().map_or(0, |w| w.k);
            if existing.bits() == bits && cur_wy == wy_rank {
                return;
            }
        }
        let Some(src) = self.materialize_f32_weights() else {
            return;
        };
        let (store, wy) = if wy_rank > 0 && self.in_features > 1 && self.out_features > 0 {
            let hb = choose_hadamard_block_size(self.in_features, DEFAULT_HADAMARD_BLOCK);
            let mut work_h = src.clone();
            if hb > 1 {
                fwht_rows_inplace(&mut work_h, self.out_features, self.in_features, hb);
            }
            let wy = CompactWy::fit_outlier_alignment(
                &work_h,
                self.out_features,
                self.in_features,
                wy_rank,
            );
            if wy.k > 0 {
                let mut rotated = vec![0.0f32; work_h.len()];
                wy.apply_right(&work_h, self.out_features, &mut rotated);
                let store = ContiguousLeechWeightStore::from_f32_row_major(
                    self.out_features,
                    self.in_features,
                    &rotated,
                    bits,
                    HadamardMode::None,
                );
                (store, Some(wy))
            } else {
                let store = ContiguousLeechWeightStore::from_f32_row_major(
                    self.out_features,
                    self.in_features,
                    &src,
                    bits,
                    HadamardMode::Right,
                );
                (store, None)
            }
        } else {
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                self.out_features,
                self.in_features,
                &src,
                bits,
                HadamardMode::Right,
            );
            (store, None)
        };
        self.leech = Some(store);
        self.wy = wy;
        self.e8 = None;
        self.weight = Vec::new();
    }

    /// Returns `true` if this layer is backed by Hadamard + $E_8$ quantized weights.
    #[inline]
    pub fn is_e8(&self) -> bool {
        self.e8.is_some()
    }

    /// Returns `true` if this layer is backed by Hadamard + Leech $\Lambda_{24}$ quantized weights.
    #[inline]
    pub fn is_leech(&self) -> bool {
        self.leech.is_some()
    }

    /// Active weight + bias memory footprint in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let w_bytes = if let Some(ref store) = self.leech {
            store.memory_bytes()
        } else if let Some(ref store) = self.e8 {
            store.memory_bytes()
        } else {
            self.weight.len() * std::mem::size_of::<f32>()
        };
        let wy_bytes = self
            .wy
            .as_ref()
            .map_or(0, |w| (w.y.len() + w.t.len()) * std::mem::size_of::<f32>());
        let b_bytes = self
            .bias
            .as_ref()
            .map_or(0, |b| b.len() * std::mem::size_of::<f32>());
        w_bytes + wy_bytes + b_bytes
    }

    /// y[..out_features] = x · Wᵀ + b for a single sample.
    pub fn forward(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(y.len(), self.out_features);
        let out_f = self.out_features;
        let in_f = self.in_features;
        if out_f == 0 {
            return;
        }

        if let Some(ref store) = self.leech {
            use rayon::prelude::*;

            if in_f == 0 {
                y.fill(0.0);
            } else {
                let active_wy = self.wy.as_ref().filter(|w| w.k > 0);
                let rb = if active_wy.is_some() && store.right_block() == 1 {
                    choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK)
                } else {
                    store.right_block()
                };
                let mut x_rot_buf;
                let x_eff: &[f32] = if active_wy.is_some() || rb > 1 {
                    x_rot_buf = x.to_vec();
                    if rb > 1 {
                        fwht_block_inplace(&mut x_rot_buf, rb);
                    }
                    if let Some(wy) = active_wy {
                        let mut x_wy = vec![0.0f32; in_f];
                        wy.apply_inverse(&x_rot_buf, 1, &mut x_wy);
                        x_rot_buf = x_wy;
                    }
                    &x_rot_buf
                } else {
                    x
                };
                if out_f * in_f >= Self::E8_PAR_THRESHOLD {
                    y.par_chunks_mut(64)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let base = chunk_idx * 64;
                            let len = chunk.len();
                            let quads = len / 4;
                            for q in 0..quads {
                                let dots = store.dot_rotated_4rows(base + q * 4, x_eff);
                                chunk[q * 4] = dots[0];
                                chunk[q * 4 + 1] = dots[1];
                                chunk[q * 4 + 2] = dots[2];
                                chunk[q * 4 + 3] = dots[3];
                            }
                            for local in (quads * 4)..len {
                                chunk[local] = store.dot_rotated_row(base + local, x_eff);
                            }
                        });
                } else {
                    let quads = out_f / 4;
                    for q in 0..quads {
                        let r = q * 4;
                        let dots = store.dot_rotated_4rows(r, x_eff);
                        y[r] = dots[0];
                        y[r + 1] = dots[1];
                        y[r + 2] = dots[2];
                        y[r + 3] = dots[3];
                    }
                    for r in (quads * 4)..out_f {
                        y[r] = store.dot_rotated_row(r, x_eff);
                    }
                }
                let lb = store.left_block();
                if lb > 1 {
                    fwht_block_inplace(y, lb);
                }
            }
            if let Some(ref b) = self.bias {
                for (yv, &bv) in y.iter_mut().zip(b.iter()) {
                    *yv += bv;
                }
            }
            return;
        }

        if let Some(ref store) = self.e8 {
            use rayon::prelude::*;

            if in_f == 0 {
                y.fill(0.0);
            } else {
                let rb = store.right_block();
                let mut x_rot_buf;
                let x_eff: &[f32] = if rb > 1 {
                    x_rot_buf = x.to_vec();
                    fwht_block_inplace(&mut x_rot_buf, rb);
                    &x_rot_buf
                } else {
                    x
                };
                let prepared = PreparedE8Input::from_rotated(x_eff);
                if out_f * in_f >= Self::E8_PAR_THRESHOLD {
                    y.par_chunks_mut(64)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let base = chunk_idx * 64;
                            let len = chunk.len();
                            let quads = len / 4;
                            for q in 0..quads {
                                let dots = store.dot_prepared_4rows(base + q * 4, &prepared);
                                chunk[q * 4] = dots[0];
                                chunk[q * 4 + 1] = dots[1];
                                chunk[q * 4 + 2] = dots[2];
                                chunk[q * 4 + 3] = dots[3];
                            }
                            for local in (quads * 4)..len {
                                chunk[local] = store.dot_prepared_row(base + local, &prepared);
                            }
                        });
                } else {
                    let quads = out_f / 4;
                    for q in 0..quads {
                        let r = q * 4;
                        let dots = store.dot_prepared_4rows(r, &prepared);
                        y[r] = dots[0];
                        y[r + 1] = dots[1];
                        y[r + 2] = dots[2];
                        y[r + 3] = dots[3];
                    }
                    for r in (quads * 4)..out_f {
                        y[r] = store.dot_prepared_row(r, &prepared);
                    }
                }
                let lb = store.left_block();
                if lb > 1 {
                    fwht_block_inplace(y, lb);
                }
            }
            if let Some(ref b) = self.bias {
                for (yv, &bv) in y.iter_mut().zip(b.iter()) {
                    *yv += bv;
                }
            }
            return;
        }

        for o in 0..out_f {
            let mut s = match &self.bias {
                Some(b) => b[o],
                None => 0.0,
            };
            let row = &self.weight[o * in_f..(o + 1) * in_f];
            for i in 0..in_f {
                s += row[i] * x[i];
            }
            y[o] = s;
        }
    }

    /// Apply to a batch: x is [n × in], y is [n × out].
    /// Uses sgemm: y = x · Wᵀ (then add bias broadcast per-row).
    pub fn forward_batch(&self, x: &[f32], y: &mut [f32]) {
        if self.in_features == 0 || self.out_features == 0 {
            return;
        }
        let n = x.len() / self.in_features;
        debug_assert_eq!(y.len(), n * self.out_features);
        if n == 0 {
            return;
        }

        if let Some(ref store) = self.leech {
            use rayon::prelude::*;

            let in_f = self.in_features;
            let out_f = self.out_features;
            if n < 8 {
                for s in 0..n {
                    self.forward(
                        &x[s * in_f..(s + 1) * in_f],
                        &mut y[s * out_f..(s + 1) * out_f],
                    );
                }
                return;
            }

            let active_wy = self.wy.as_ref().filter(|w| w.k > 0);
            let rb = if active_wy.is_some() && store.right_block() == 1 {
                choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK)
            } else {
                store.right_block()
            };
            let mut x_rot_buf;
            let x_eff: &[f32] = if active_wy.is_some() || rb > 1 {
                x_rot_buf = x.to_vec();
                if rb > 1 {
                    x_rot_buf.par_chunks_mut(in_f).for_each(|row| {
                        fwht_block_inplace(row, rb);
                    });
                }
                if let Some(wy) = active_wy {
                    let mut x_wy = vec![0.0f32; n * in_f];
                    wy.apply_inverse(&x_rot_buf, n, &mut x_wy);
                    x_rot_buf = x_wy;
                }
                &x_rot_buf
            } else {
                x
            };

            const ROW_TILE: usize = 256;
            let tile_cap = ROW_TILE.min(out_f);
            let mut tile_f32 = vec![0.0f32; tile_cap * in_f];
            let mut r0 = 0usize;
            while r0 < out_f {
                let rows = (out_f - r0).min(ROW_TILE);
                tile_f32[..rows * in_f]
                    .par_chunks_mut(in_f)
                    .enumerate()
                    .for_each(|(local, dst)| {
                        store.dequantize_rotated_row(r0 + local, dst);
                    });
                sgemm_nt(
                    n,
                    rows,
                    in_f,
                    1.0,
                    x_eff,
                    in_f,
                    &tile_f32[..rows * in_f],
                    in_f,
                    0.0,
                    &mut y[r0..],
                    out_f,
                );
                r0 += rows;
            }

            let lb = store.left_block();
            if lb > 1 {
                y.par_chunks_mut(out_f).for_each(|row| {
                    fwht_block_inplace(row, lb);
                });
            }
            if let Some(b) = &self.bias {
                y.par_chunks_mut(out_f).for_each(|row| {
                    for (rv, bv) in row.iter_mut().zip(b.iter()) {
                        *rv += bv;
                    }
                });
            }
            return;
        }

        if let Some(ref store) = self.e8 {
            use rayon::prelude::*;

            let in_f = self.in_features;
            let out_f = self.out_features;
            if n < 8 {
                for s in 0..n {
                    self.forward(
                        &x[s * in_f..(s + 1) * in_f],
                        &mut y[s * out_f..(s + 1) * out_f],
                    );
                }
                return;
            }

            let rb = store.right_block();
            let mut x_rot_buf;
            let x_eff: &[f32] = if rb > 1 {
                x_rot_buf = x.to_vec();
                x_rot_buf.par_chunks_mut(in_f).for_each(|row| {
                    fwht_block_inplace(row, rb);
                });
                &x_rot_buf
            } else {
                x
            };

            // 256-row parallel tile dequant + Accelerate/SIMD sgemm_nt
            const ROW_TILE: usize = 256;
            let tile_cap = ROW_TILE.min(out_f);
            let mut tile_f32 = vec![0.0f32; tile_cap * in_f];
            let mut r0 = 0usize;
            while r0 < out_f {
                let rows = (out_f - r0).min(ROW_TILE);
                tile_f32[..rows * in_f]
                    .par_chunks_mut(in_f)
                    .enumerate()
                    .for_each(|(local, dst)| {
                        store.dequantize_rotated_row(r0 + local, dst);
                    });
                sgemm_nt(
                    n,
                    rows,
                    in_f,
                    1.0,
                    x_eff,
                    in_f,
                    &tile_f32[..rows * in_f],
                    in_f,
                    0.0,
                    &mut y[r0..],
                    out_f,
                );
                r0 += rows;
            }

            let lb = store.left_block();
            if lb > 1 {
                y.par_chunks_mut(out_f).for_each(|row| {
                    fwht_block_inplace(row, lb);
                });
            }
            if let Some(b) = &self.bias {
                y.par_chunks_mut(out_f).for_each(|row| {
                    for (rv, bv) in row.iter_mut().zip(b.iter()) {
                        *rv += bv;
                    }
                });
            }
            return;
        }

        // y = x · Wᵀ where x is [n × in] and W is [out × in]; output is [n × out].
        crate::blas::sgemm_a_btrans(
            n, self.out_features, self.in_features,
            x, &self.weight, y,
        );
        // Bias broadcast — parallelise across rows. For SD attention layers
        // this is 8192 rows × 320-1280 features per call; sequential was a
        // measurable cost in the per-step budget.
        if let Some(b) = &self.bias {
            use rayon::prelude::*;
            y.par_chunks_mut(self.out_features).for_each(|row| {
                for (rv, bv) in row.iter_mut().zip(b.iter()) { *rv += bv; }
            });
        }
    }

    /// GPU-resident batched forward. Input is an fp16 GpuTensor `[n × in]`;
    /// output is a freshly-allocated fp16 GpuTensor `[n × out]`. Uses native
    /// Apple7 MMA GEMM with fused bias epilogue (single dispatch).
    #[cfg(feature = "metal")]
    pub fn forward_gpu(&self, x: &crate::metal_backend::GpuTensor)
        -> crate::metal_backend::GpuTensor
    {
        use crate::metal_backend::*;
        debug_assert_eq!(x.dtype, GpuDtype::F16);
        let n = x.elements() / self.in_features;
        let mut out = GpuTensor::new_f16(vec![n, self.out_features]);

        let w_buf = weight_f16_buffer(&self.weight);
        let b_buf = self.bias.as_deref().map(weight_f16_buffer);
        sgemm_f16_a_btrans_epilogue_gpu(
            &mut out, x, &w_buf, b_buf.as_ref(), false,
            n, self.out_features, self.in_features,
        );
        out
    }

    /// GPU-resident batched forward with fused bias AND residual accumulate:
    /// `dst += x · Wᵀ + b` in a single GEMM dispatch (zero temp buffer, zero `eadd`).
    #[cfg(feature = "metal")]
    pub fn forward_gpu_add_into(
        &self,
        x: &crate::metal_backend::GpuTensor,
        dst: &mut crate::metal_backend::GpuTensor,
    ) {
        use crate::metal_backend::*;
        debug_assert_eq!(x.dtype, GpuDtype::F16);
        debug_assert_eq!(dst.dtype, GpuDtype::F16);
        let n = x.elements() / self.in_features;
        debug_assert_eq!(dst.elements(), n * self.out_features);

        let w_buf = weight_f16_buffer(&self.weight);
        let b_buf = self.bias.as_deref().map(weight_f16_buffer);
        sgemm_f16_a_btrans_epilogue_gpu(
            dst, x, &w_buf, b_buf.as_ref(), true,
            n, self.out_features, self.in_features,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_identity() {
        let mut l = Linear::new(3, 3, false);
        // Identity weight: I_3
        l.weight[0*3+0] = 1.0;
        l.weight[1*3+1] = 1.0;
        l.weight[2*3+2] = 1.0;
        let x = vec![5.0, 6.0, 7.0];
        let mut y = vec![0.0; 3];
        l.forward(&x, &mut y);
        assert_eq!(y, x);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn linear_forward_gpu_matches_cpu() {
        // Random-ish but deterministic Linear with bias.
        let in_f = 32; let out_f = 16;
        let mut l = Linear::new(in_f, out_f, true);
        for (i, w) in l.weight.iter_mut().enumerate() {
            *w = ((i * 31) % 13) as f32 / 13.0 - 0.5;
        }
        if let Some(b) = &mut l.bias {
            for (i, v) in b.iter_mut().enumerate() {
                *v = (i as f32 * 0.1) - 0.5;
            }
        }

        let n = 8;
        let x: Vec<f32> = (0..n*in_f).map(|i| ((i * 7) % 11) as f32 / 11.0 - 0.5).collect();

        // CPU reference.
        let mut y_cpu = vec![0.0f32; n * out_f];
        l.forward_batch(&x, &mut y_cpu);

        // GPU-resident path.
        let x_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(vec![n, in_f], &x);
        let y_gpu_t = l.forward_gpu(&x_gpu);
        let y_gpu = y_gpu_t.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, c) in y_gpu.iter().zip(y_cpu.iter()) {
            let d = (g - c).abs();
            if d > max_diff { max_diff = d; }
        }
        // fp16 quantization at this scale gives ~0.05 absolute error in worst case.
        assert!(max_diff < 0.1, "Linear::forward_gpu diverges from CPU: max_diff={max_diff}");
    }

    #[test]
    fn linear_with_bias() {
        let mut l = Linear::new(2, 2, true);
        // [[1, 2], [3, 4]] with bias [0.5, 0.5]
        l.weight = vec![1.0, 2.0, 3.0, 4.0];
        l.bias = Some(vec![0.5, 0.5]);
        let x = vec![1.0, 1.0];
        let mut y = vec![0.0; 2];
        l.forward(&x, &mut y);
        // y[0] = 1*1 + 2*1 + 0.5 = 3.5
        // y[1] = 3*1 + 4*1 + 0.5 = 7.5
        assert!((y[0] - 3.5).abs() < 1e-6);
        assert!((y[1] - 7.5).abs() < 1e-6);
    }

    #[test]
    fn linear_e8_quantization_forward_and_batch_match_dense() {
        // Non-multiple-of-4 out_f > 256 to exercise both remainder rows and multi-tile BLAS
        let (in_f, out_f) = (256, 303);
        let mut s = 0x1357_9BDF_2468_ACE0u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
        };

        let mut dense = Linear::new(in_f, out_f, true);
        for w in &mut dense.weight {
            *w = next();
        }
        if let Some(ref mut b) = dense.bias {
            for bv in b.iter_mut() {
                *bv = next() * 0.5;
            }
        }
        let fp32_mem = dense.memory_bytes();

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        for &bits in &[E8Bits::Bit3, E8Bits::Bit2] {
            let mut q = dense.clone();
            assert!(!q.is_e8());
            q.quantize_to_e8(bits);
            assert!(q.is_e8());
            assert!(q.weight.is_empty(), "weight vec should be freed after E8 quantization");
            let ratio = fp32_mem as f32 / q.memory_bytes() as f32;
            let min_ratio = if bits == E8Bits::Bit3 { 8.5 } else { 12.0 };
            assert!(ratio > min_ratio, "bits={bits:?} ratio={ratio:.2}x <= {min_ratio}x");

            // Dequantized FP32 reference to verify exact E8 kernel parity
            let mut deq = Linear::new(in_f, out_f, true);
            deq.weight = q.e8.as_ref().unwrap().to_f32_row_major();
            deq.bias = dense.bias.clone();

            // Single sample forward
            let x1: Vec<f32> = (0..in_f).map(|_| next() * 2.0).collect();
            let mut y1_ref = vec![0.0f32; out_f];
            let mut y1_deq = vec![0.0f32; out_f];
            let mut y1_q = vec![0.0f32; out_f];
            dense.forward(&x1, &mut y1_ref);
            deq.forward(&x1, &mut y1_deq);
            q.forward(&x1, &mut y1_q);
            let max_diff1 = y1_q
                .iter()
                .zip(y1_deq.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff1 < 1e-3, "bits={bits:?} single E8 kernel diff={max_diff1}");

            let min_cos = if bits == E8Bits::Bit3 { 0.975 } else { 0.92 };
            let c1 = cosine(&y1_ref, &y1_q);
            assert!(c1 > min_cos, "bits={bits:?} single cosine {c1:.5} < {min_cos}");

            // Small batch (n < 8) and large batch (n >= 8, 256-row tiled BLAS)
            for &batch in &[4usize, 16usize] {
                let xb: Vec<f32> = (0..batch * in_f).map(|_| next() * 2.0).collect();
                let mut yb_ref = vec![0.0f32; batch * out_f];
                let mut yb_deq = vec![0.0f32; batch * out_f];
                let mut yb_q = vec![0.0f32; batch * out_f];
                dense.forward_batch(&xb, &mut yb_ref);
                deq.forward_batch(&xb, &mut yb_deq);
                q.forward_batch(&xb, &mut yb_q);
                let max_diffb = yb_q
                    .iter()
                    .zip(yb_deq.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diffb < 1e-3,
                    "bits={bits:?} batch={batch} E8 kernel diff={max_diffb}"
                );
                let cb = cosine(&yb_ref, &yb_q);
                assert!(cb > min_cos, "bits={bits:?} batch={batch} cosine {cb:.5} < {min_cos}");
            }
        }
    }

    #[test]
    fn linear_leech_and_wy_quantization_forward_and_batch_match_dense() {
        let (in_f, out_f) = (192, 275);
        let mut s = 0x2468_ACE0_1357_9BDFu64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
        };

        let mut dense = Linear::new(in_f, out_f, true);
        for w in &mut dense.weight {
            *w = next();
        }
        // Inject channel outlier spikes to exercise Compact WY alignment.
        for r in 0..out_f {
            dense.weight[r * in_f + 11] += 3.5;
            dense.weight[r * in_f + 97] -= 3.0;
        }
        if let Some(ref mut b) = dense.bias {
            for bv in b.iter_mut() {
                *bv = next() * 0.5;
            }
        }
        let fp32_mem = dense.memory_bytes();

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        for &(bits, wy_rank) in &[
            (LeechBits::Bit2_5, 0usize),
            (LeechBits::Bit2_5, 4usize),
            (LeechBits::Bit1_5, 4usize),
        ] {
            let mut q = dense.clone();
            assert!(!q.is_leech());
            q.quantize_to_leech(bits, wy_rank);
            assert!(q.is_leech());
            assert!(q.weight.is_empty());
            if wy_rank == 0 {
                let ratio = fp32_mem as f32 / q.memory_bytes() as f32;
                assert!(ratio > 9.0, "expected >9x RAM shrink vs fp32, got {ratio:.2}x");
            }

            let mut deq = Linear::new(in_f, out_f, true);
            deq.weight = q.materialize_f32_weights().unwrap();
            deq.bias = dense.bias.clone();

            // Single sample + small batch + large tiled BLAS batch
            for &batch in &[1usize, 4usize, 12usize] {
                let xb: Vec<f32> = (0..batch * in_f).map(|_| next() * 2.0).collect();
                let mut yb_ref = vec![0.0f32; batch * out_f];
                let mut yb_deq = vec![0.0f32; batch * out_f];
                let mut yb_q = vec![0.0f32; batch * out_f];
                if batch == 1 {
                    dense.forward(&xb, &mut yb_ref);
                    deq.forward(&xb, &mut yb_deq);
                    q.forward(&xb, &mut yb_q);
                } else {
                    dense.forward_batch(&xb, &mut yb_ref);
                    deq.forward_batch(&xb, &mut yb_deq);
                    q.forward_batch(&xb, &mut yb_q);
                }
                let max_diff = yb_q
                    .iter()
                    .zip(yb_deq.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 2e-3,
                    "bits={bits:?} wy={wy_rank} batch={batch} Leech kernel diff={max_diff}"
                );
                let min_cos = if bits == LeechBits::Bit2_5 { 0.94 } else { 0.85 };
                let c = cosine(&yb_ref, &yb_q);
                assert!(
                    c > min_cos,
                    "bits={bits:?} wy={wy_rank} batch={batch} cosine {c:.5} < {min_cos}"
                );
            }
        }
    }
}
