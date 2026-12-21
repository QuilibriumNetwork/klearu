//! 2D Convolution. NCHW row-major.
//!
//! Direct implementation (im2col + matmul would be faster but we want
//! correctness first; SD's 3×3 stride-1 padding-1 is the dominant case
//! and direct conv keeps memory low).

use std::cell::RefCell;

// Thread-local scratch buffer for im2col. Reused across all Conv2d::forward
// calls on a thread to eliminate ~3500 large allocations per SD generation.
// (Per-call sizes can reach ~200 MB for the largest convs in SDXL UNet.)
thread_local! {
    static IM2COL_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Transform 3×3 convolution weights `[out_c, in_c, 3, 3]` into Winograd
/// F(2×2, 3×3) domain `U = G · g · Gᵀ`, laid out as `[16, out_c, in_c]` in f32.
///
/// Exact Lavin & Gray (2016) matrices:
///   G = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]
#[cfg(test)]
pub(crate) fn winograd_f2x2_transform_weights_f32(
    weight_f32: &[f32],
    out_c: usize,
    in_c: usize,
) -> Vec<f32> {
    use rayon::prelude::*;
    debug_assert_eq!(weight_f32.len(), out_c * in_c * 9);
    let plane = out_c * in_c;
    let mut out = vec![0.0f32; 16 * plane];
    let mut tmp = vec![0.0f32; out_c * 16 * in_c];
    tmp.par_chunks_mut(16 * in_c)
        .enumerate()
        .for_each(|(oc, dst_oc)| {
            for ic in 0..in_c {
                let g = &weight_f32[(oc * in_c + ic) * 9..];
                let (g00, g01, g02) = (g[0], g[1], g[2]);
                let (g10, g11, g12) = (g[3], g[4], g[5]);
                let (g20, g21, g22) = (g[6], g[7], g[8]);

                // T = G * g (4 x 3)
                let t00 = g00;
                let t01 = g01;
                let t02 = g02;
                let t10 = 0.5 * (g00 + g10 + g20);
                let t11 = 0.5 * (g01 + g11 + g21);
                let t12 = 0.5 * (g02 + g12 + g22);
                let t20 = 0.5 * (g00 - g10 + g20);
                let t21 = 0.5 * (g01 - g11 + g21);
                let t22 = 0.5 * (g02 - g12 + g22);
                let t30 = g20;
                let t31 = g21;
                let t32 = g22;

                // U = T * G^T (4 x 4), stored at [alpha * in_c + ic]
                dst_oc[0 * in_c + ic] = t00;
                dst_oc[1 * in_c + ic] = 0.5 * (t00 + t01 + t02);
                dst_oc[2 * in_c + ic] = 0.5 * (t00 - t01 + t02);
                dst_oc[3 * in_c + ic] = t02;

                dst_oc[4 * in_c + ic] = t10;
                dst_oc[5 * in_c + ic] = 0.5 * (t10 + t11 + t12);
                dst_oc[6 * in_c + ic] = 0.5 * (t10 - t11 + t12);
                dst_oc[7 * in_c + ic] = t12;

                dst_oc[8 * in_c + ic] = t20;
                dst_oc[9 * in_c + ic] = 0.5 * (t20 + t21 + t22);
                dst_oc[10 * in_c + ic] = 0.5 * (t20 - t21 + t22);
                dst_oc[11 * in_c + ic] = t22;

                dst_oc[12 * in_c + ic] = t30;
                dst_oc[13 * in_c + ic] = 0.5 * (t30 + t31 + t32);
                dst_oc[14 * in_c + ic] = 0.5 * (t30 - t31 + t32);
                dst_oc[15 * in_c + ic] = t32;
            }
        });

    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(alpha, dst_plane)| {
            for oc in 0..out_c {
                let src = &tmp[(oc * 16 + alpha) * in_c..(oc * 16 + alpha + 1) * in_c];
                dst_plane[oc * in_c..(oc + 1) * in_c].copy_from_slice(src);
            }
        });
    out
}

/// Transform 3×3 convolution weights `[out_c, in_c, 3, 3]` into Winograd
/// F(2×2, 3×3) domain `[16, out_c, in_c]` directly in `bf16` (parallelised with rayon).
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub(crate) fn winograd_f2x2_transform_weights_bf16(
    weight_f32: &[f32],
    out_c: usize,
    in_c: usize,
) -> Vec<half::bf16> {
    use half::bf16;
    use rayon::prelude::*;
    debug_assert_eq!(weight_f32.len(), out_c * in_c * 9);
    let plane = out_c * in_c;
    let mut out = vec![bf16::ZERO; 16 * plane];
    // Parallelise directly over the 16 alpha planes — zero intermediate allocation,
    // each plane writes a disjoint `[out_c, in_c]` slab in bf16.
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(alpha, dst_plane)| {
            let r = alpha / 4;
            let c = alpha % 4;
            for oc in 0..out_c {
                let dst_row = &mut dst_plane[oc * in_c..(oc + 1) * in_c];
                let w_oc = &weight_f32[oc * in_c * 9..];
                for ic in 0..in_c {
                    let g = &w_oc[ic * 9..ic * 9 + 9];
                    // Row transform: t = G[r, :] · g[:, j]
                    let (t0, t1, t2) = match r {
                        0 => (g[0], g[1], g[2]),
                        1 => (
                            0.5 * (g[0] + g[3] + g[6]),
                            0.5 * (g[1] + g[4] + g[7]),
                            0.5 * (g[2] + g[5] + g[8]),
                        ),
                        2 => (
                            0.5 * (g[0] - g[3] + g[6]),
                            0.5 * (g[1] - g[4] + g[7]),
                            0.5 * (g[2] - g[5] + g[8]),
                        ),
                        _ => (g[6], g[7], g[8]),
                    };
                    // Col transform: u = t · G[c, :]^T
                    let u = match c {
                        0 => t0,
                        1 => 0.5 * (t0 + t1 + t2),
                        2 => 0.5 * (t0 - t1 + t2),
                        _ => t2,
                    };
                    dst_row[ic] = bf16::from_f32(u);
                }
            }
        });
    out
}

pub struct Conv2d {
    pub weight: Vec<f32>,     // [out_c, in_c, kh, kw]
    pub bias: Option<Vec<f32>>, // [out_c]
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride: usize,
    pub padding: usize,
    /// Optional Activation-Whitened Tucker-2 factorization (`1×1 → k×k → 1×1`).
    /// When `Some`, both CPU `forward` and GPU `forward_gpu_fused` execute the
    /// compact 3-stage factored convolution instead of the full dense kernel.
    pub tucker2: Option<Box<crate::factorize::Tucker2Conv2d>>,
}

impl Conv2d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        has_bias: bool,
    ) -> Self {
        Self {
            weight: vec![0.0; out_channels * in_channels * kernel_size * kernel_size],
            bias: if has_bias { Some(vec![0.0; out_channels]) } else { None },
            in_channels,
            out_channels,
            kernel_h: kernel_size,
            kernel_w: kernel_size,
            stride,
            padding,
            tucker2: None,
        }
    }

    /// Factorize this `Conv2d` into an Activation-Whitened Tucker-2 decomposition
    /// (`1×1 proj_in → compact k×k core → 1×1 proj_out`) if it is a spatial conv
    /// (`kernel_h > 1 || kernel_w > 1`) and `rank_ratio` yields a genuine FLOP reduction.
    ///
    /// Returns `true` if factorization was applied.
    pub fn factorize_tucker2(&mut self, rank_ratio: f32, act_channel_rms: Option<&[f32]>) -> bool {
        if (self.kernel_h <= 1 && self.kernel_w <= 1)
            || self.in_channels < 32
            || self.out_channels < 32
            || self.weight.len() != self.out_channels * self.in_channels * self.kernel_h * self.kernel_w
        {
            return false;
        }
        let tk = crate::factorize::Tucker2Conv2d::from_conv2d_weight(
            &self.weight,
            self.bias.as_deref(),
            self.out_channels,
            self.in_channels,
            self.kernel_h,
            self.kernel_w,
            self.stride,
            self.padding,
            rank_ratio,
            act_channel_rms,
        );
        if tk.flop_reduction() <= 1.05 {
            return false;
        }
        self.tucker2 = Some(Box::new(tk));
        true
    }

    /// Compute output spatial dimensions.
    pub fn output_dims(&self, h_in: usize, w_in: usize) -> (usize, usize) {
        let h_out = (h_in + 2 * self.padding).saturating_sub(self.kernel_h) / self.stride + 1;
        let w_out = (w_in + 2 * self.padding).saturating_sub(self.kernel_w) / self.stride + 1;
        (h_out, w_out)
    }

    /// Forward via im2col + SGEMM. Per-batch loop is sequential because
    /// SGEMM internally parallelises with rayon-equivalent threads anyway.
    /// For batch sizes >1 we'd parallelise here, but SD inference is batch=1
    /// so this isn't the bottleneck.
    ///
    /// Reshape the input patches into a [C_in·K_h·K_w, H_out·W_out] matrix
    /// per batch, then output[oc, *] = weight[oc, :] · im2col, computed as
    /// a single matmul:  W[C_out, K] · X[K, H_out·W_out] = Y[C_out, H_out·W_out]
    /// with K = C_in · K_h · K_w. This is ~50-100× faster than the direct
    /// six-loop convolution for typical SD shapes.
    pub fn forward(
        &self,
        input: &[f32],
        n: usize,
        h_in: usize,
        w_in: usize,
        output: &mut Vec<f32>,
    ) -> (usize, usize) {
        if let Some(ref tk) = self.tucker2 {
            let (out, h_out, w_out) = tk.forward_nchw(input, n, h_in, w_in);
            *output = out;
            return (h_out, w_out);
        }
        let (h_out, w_out) = self.output_dims(h_in, w_in);
        output.clear();
        output.resize(n * self.out_channels * h_out * w_out, 0.0);

        let kh = self.kernel_h;
        let kw = self.kernel_w;
        let kk = self.in_channels * kh * kw;
        let hw_out = h_out * w_out;
        let pad = self.padding as isize;
        let stride = self.stride;

        // Per-batch im2col + sgemm. The im2col matrix is built into a
        // thread-local scratch buffer that's reused across all Conv2d
        // forward calls (resized as needed; never freed).
        IM2COL_SCRATCH.with_borrow_mut(|col| {
            let needed = kk * hw_out;
            col.clear();
            col.resize(needed, 0.0);

            for ni in 0..n {
                if ni > 0 {
                    // Reset for next batch (we've already cleared on first pass).
                    for v in col.iter_mut() { *v = 0.0; }
                }
                let in_n_offset = ni * self.in_channels * h_in * w_in;
                for ic in 0..self.in_channels {
                    let in_c_offset = in_n_offset + ic * h_in * w_in;
                    for ki in 0..kh {
                        for kj in 0..kw {
                            let row = ic * kh * kw + ki * kw + kj;
                            let row_offset = row * hw_out;
                            for oh in 0..h_out {
                                let ih = oh as isize * stride as isize - pad + ki as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                let in_h_offset = in_c_offset + (ih as usize) * w_in;
                                let dst_h_offset = row_offset + oh * w_out;
                                for ow in 0..w_out {
                                    let iw = ow as isize * stride as isize - pad + kj as isize;
                                    if iw < 0 || iw >= w_in as isize { continue; }
                                    col[dst_h_offset + ow] = input[in_h_offset + iw as usize];
                                }
                            }
                        }
                    }
                }

                let out_n_offset = ni * self.out_channels * hw_out;

                // For multi-threaded sgemm backends (Accelerate / MPS), chunking
                // hurts: 8 sgemm calls × ~250μs MPS dispatch overhead × redundant
                // reads of the full 47MB im2col matrix per chunk = 8× memory
                // bandwidth waste. Single sgemm lets the backend parallelise
                // internally and reads `col` once.
                //
                // For the unaccelerated matrixmultiply path (default features),
                // chunking still gives meaningful multi-core parallelism since
                // matrixmultiply is single-threaded.
                let oc_total = self.out_channels;
                let weight = &self.weight;
                let col_ref: &[f32] = col;

                #[cfg(any(feature = "accelerate", feature = "metal"))]
                {
                    crate::blas::sgemm_row_major(
                        oc_total, hw_out, kk,
                        1.0,
                        weight, kk,
                        col_ref, hw_out,
                        0.0,
                        &mut output[out_n_offset..out_n_offset + oc_total * hw_out], hw_out,
                    );
                }

                #[cfg(not(any(feature = "accelerate", feature = "metal")))]
                {
                    let target_chunks = 8usize;
                    let chunk_size = ((oc_total + target_chunks - 1) / target_chunks).max(1);
                    use rayon::prelude::*;
                    output[out_n_offset..out_n_offset + oc_total * hw_out]
                        .par_chunks_mut(chunk_size * hw_out)
                        .enumerate()
                        .for_each(|(chunk_i, out_chunk)| {
                            let oc_start = chunk_i * chunk_size;
                            let chunk_oc = out_chunk.len() / hw_out;
                            let weight_chunk = &weight[oc_start * kk..(oc_start + chunk_oc) * kk];
                            crate::blas::sgemm_row_major(
                                chunk_oc, hw_out, kk,
                                1.0,
                                weight_chunk, kk,
                                col_ref, hw_out,
                                0.0,
                                out_chunk, hw_out,
                            );
                        });
                }

                if let Some(b) = &self.bias {
                    use rayon::prelude::*;
                    output[out_n_offset..out_n_offset + oc_total * hw_out]
                        .par_chunks_mut(hw_out)
                        .enumerate()
                        .for_each(|(oc, row)| {
                            let bias = b[oc];
                            for j in 0..hw_out {
                                row[j] += bias;
                            }
                        });
                }
            }
        });
        (h_out, w_out)
    }

    /// GPU-resident 2D convolution. Input is an fp16 GpuTensor
    /// `[N × C_in × H_in × W_in]`; output is a freshly-allocated fp16 GpuTensor
    /// `[N × C_out × H_out × W_out]`. Returns `(output, h_out, w_out)`.
    ///
    /// Dispatch hierarchy:
    ///   1. 1×1 stride-1 pad-0 → direct GEMM (zero im2col)
    ///   2. 3×3 stride-1 pad-1 with `out_c <= 16` → zero-scratch direct 3×3 kernel
    ///   3. 3×3 stride-1 pad-1 with `in_c >= 32 && out_c >= 32` → Winograd F(2×2, 3×3)
    ///      (2.25× fewer FLOPs, automatic H-strip tiling, fused bias/temb/residual)
    ///   4. Fallback → batched NHWC im2col + NT GEMM (N ≥ 2) or per-batch im2col + NN GEMM
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h_in: usize, w_in: usize,
    ) -> (crate::metal_backend::GpuTensor, usize, usize) {
        self.forward_gpu_fused(input, n, h_in, w_in, None, None)
    }

    /// Same as `forward_gpu`, with optional fused per-batch `temb_nc [N, out_c]`
    /// broadcast add and optional fused NCHW `residual [N, out_c, h_out, w_out]` add.
    /// On the Winograd F(2×2, 3×3) path, bias + temb + residual are folded directly
    /// into the output transform kernel (zero extra passes or memory traffic).
    #[cfg(feature = "metal")]
    pub fn forward_gpu_fused(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h_in: usize, w_in: usize,
        temb_nc: Option<&metal::Buffer>,
        residual: Option<&crate::metal_backend::GpuTensor>,
    ) -> (crate::metal_backend::GpuTensor, usize, usize) {
        use crate::metal_backend::*;
        debug_assert_eq!(input.dtype, GpuDtype::F16);

        // Tucker-2 factored GPU path: 1×1 proj_in -> compact k×k core -> 1×1 proj_out (+ bias/temb/residual).
        if let Some(ref tk) = self.tucker2 {
            let hw_in = h_in * w_in;
            let (h_out, w_out) = self.output_dims(h_in, w_in);
            let hw_out = h_out * w_out;

            // 1. 1×1 channel compression [in_c -> r_in]
            let h1 = GpuTensor::new_f16(vec![n, tk.r_in, h_in, w_in]);
            let w_in_buf = weight_f16_buffer(&tk.proj_in);
            for ni in 0..n {
                sgemm_f16_buf_with_offsets(
                    &h1.buffer, ni * tk.r_in * hw_in,
                    &w_in_buf, 0,
                    &input.buffer, ni * tk.in_c * hw_in,
                    tk.r_in, hw_in, tk.in_c,
                );
            }

            // 2. Compact k×k core convolution [r_in -> r_out] (reuses Winograd F(2×2,3×3) / im2col!)
            let core_conv = Conv2d {
                weight: tk.core.clone(),
                bias: None,
                in_channels: tk.r_in,
                out_channels: tk.r_out,
                kernel_h: tk.kh,
                kernel_w: tk.kw,
                stride: tk.stride,
                padding: tk.pad,
                tucker2: None,
            };
            let (h2, h2_h, h2_w) = core_conv.forward_gpu(&h1, n, h_in, w_in);
            debug_assert_eq!((h2_h, h2_w), (h_out, w_out));

            // 3. 1×1 channel expansion [r_out -> out_c] + fused epilogues
            let mut out = GpuTensor::new_f16(vec![n, tk.out_c, h_out, w_out]);
            let w_out_buf = weight_f16_buffer(&tk.proj_out);
            for ni in 0..n {
                sgemm_f16_buf_with_offsets(
                    &out.buffer, ni * tk.out_c * hw_out,
                    &w_out_buf, 0,
                    &h2.buffer, ni * tk.r_out * hw_out,
                    tk.out_c, hw_out, tk.r_out,
                );
            }
            if let Some(bias) = tk.bias.as_ref().or(self.bias.as_ref()) {
                let b_buf = weight_f16_buffer(bias);
                bias_add_f16_gpu(&mut out, &b_buf, hw_out, tk.out_c);
            }
            if let Some(t) = temb_nc {
                bias_add_nc_to_nchw_f16_gpu(&mut out, t, tk.out_c, hw_out);
            }
            if let Some(res) = residual {
                eadd_f16_gpu(&mut out, res);
            }
            return (out, h_out, w_out);
        }

        let h_out = (h_in + 2 * self.padding - self.kernel_h) / self.stride + 1;
        let w_out = (w_in + 2 * self.padding - self.kernel_w) / self.stride + 1;
        let kk = self.in_channels * self.kernel_h * self.kernel_w;
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;

        // 1×1 stride-1 pad-0 convolution is a direct GEMM on the input buffer.
        if self.kernel_h == 1 && self.kernel_w == 1 && self.stride == 1 && self.padding == 0 {
            let mut out = GpuTensor::new_f16(vec![n, self.out_channels, h_out, w_out]);
            let w_buf = weight_f16_buffer(&self.weight);
            for ni in 0..n {
                sgemm_f16_buf_with_offsets(
                    &out.buffer, ni * self.out_channels * hw_out,
                    &w_buf, 0,
                    &input.buffer, ni * self.in_channels * hw_in,
                    self.out_channels, hw_out, self.in_channels,
                );
            }
            if let Some(bias) = &self.bias {
                let b_buf = weight_f16_buffer(bias);
                bias_add_f16_gpu(&mut out, &b_buf, hw_out, self.out_channels);
            }
            if let Some(t) = temb_nc {
                bias_add_nc_to_nchw_f16_gpu(&mut out, t, self.out_channels, hw_out);
            }
            if let Some(res) = residual {
                eadd_f16_gpu(&mut out, res);
            }
            return (out, h_out, w_out);
        }

        // MPSGraph path (opt-in via KLEARU_MPSGRAPH_CONV=1).
        static USE_MPSGRAPH_CONV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_mpsgraph = *USE_MPSGRAPH_CONV
            .get_or_init(|| std::env::var_os("KLEARU_MPSGRAPH_CONV").is_some());
        if use_mpsgraph {
            let (out_buf, h_out, w_out) = mpsgraph_conv2d(
                &input.buffer, &self.weight, self.weight.as_ptr() as u64,
                n, self.in_channels, h_in, w_in,
                self.out_channels, self.kernel_h, self.kernel_w,
                self.stride, self.padding,
            );
            let mut out = GpuTensor::from_pooled_buffer(
                out_buf,
                vec![n, self.out_channels, h_out, w_out],
                GpuDtype::F16,
            );
            if let Some(bias) = &self.bias {
                let b_buf = weight_f16_buffer(bias);
                bias_add_f16_gpu(&mut out, &b_buf, h_out * w_out, self.out_channels);
            }
            if let Some(t) = temb_nc {
                bias_add_nc_to_nchw_f16_gpu(&mut out, t, self.out_channels, h_out * w_out);
            }
            if let Some(res) = residual {
                eadd_f16_gpu(&mut out, res);
            }
            return (out, h_out, w_out);
        }

        let is_3x3_s1_p1 = self.kernel_h == 3
            && self.kernel_w == 3
            && self.stride == 1
            && self.padding == 1;

        // Zero-scratch direct 3×3 kernel for small out_channels <= 16
        // (VAE conv_out 128->3 @ 1024×1024, UNet conv_out 320->4 @ 128×128).
        if is_3x3_s1_p1 && self.out_channels <= 16 {
            let w_buf = weight_f16_buffer(&self.weight);
            let b_buf = self.bias.as_deref().map(weight_f16_buffer);
            let mut out = conv2d_3x3_direct_f16_gpu(
                input, &w_buf, b_buf.as_ref(),
                n, self.in_channels, h_in, w_in, self.out_channels,
            );
            if let Some(t) = temb_nc {
                bias_add_nc_to_nchw_f16_gpu(&mut out, t, self.out_channels, hw_out);
            }
            if let Some(res) = residual {
                eadd_f16_gpu(&mut out, res);
            }
            return (out, h_out, w_out);
        }

        // Winograd F(2×2, 3×3) for all main UNet & VAE 3×3 stride-1 pad-1 convs
        // (2.25× fewer FLOPs + fused bias/temb/residual + H-strip memory bounding).
        static DISABLE_WINOGRAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable_winograd = *DISABLE_WINOGRAD
            .get_or_init(|| std::env::var_os("KLEARU_DISABLE_WINOGRAD").is_some());
        if is_3x3_s1_p1
            && !disable_winograd
            && self.in_channels >= 32
            && self.out_channels >= 32
        {
            let b_buf = self.bias.as_deref().map(weight_f16_buffer);
            let out = conv2d_winograd_f16_gpu(
                input,
                &self.weight,
                b_buf.as_ref(),
                temb_nc,
                residual,
                n, self.in_channels, h_in, w_in, self.out_channels,
            );
            return (out, h_out, w_out);
        }

        let w_buf = weight_f16_buffer(&self.weight);

        // Batched N >= 2 path (e.g. N=2 CFG downsamplers / conv_in).
        const MAX_BATCHED_IM2COL_BYTES: usize = 512 * 1024 * 1024;
        let col_elems = n.checked_mul(hw_out).and_then(|v| v.checked_mul(kk));
        if n >= 2
            && col_elems
                .and_then(|e| e.checked_mul(2))
                .is_some_and(|bytes| bytes > 0 && bytes <= MAX_BATCHED_IM2COL_BYTES)
        {
            let col_buf = acquire_f16_buffer(col_elems.unwrap());
            im2col_batched_nhwc_f16_gpu(
                &input.buffer, &col_buf,
                n, self.in_channels, h_in, w_in,
                self.kernel_h, self.kernel_w,
                self.stride, self.padding,
                h_out, w_out,
            );

            let out_nhwc = GpuTensor::new_f16(vec![n * hw_out, self.out_channels]);
            sgemm_f16_a_btrans_buf(
                &out_nhwc.buffer, &col_buf, &w_buf,
                n * hw_out, self.out_channels, kk,
            );
            release_pool_buffer(col_buf);

            let mut out = if let Some(bias) = &self.bias {
                let b_buf = weight_f16_buffer(bias);
                nhwc_to_nchw_bias_f16_gpu(&out_nhwc, &b_buf, n, self.out_channels, hw_out)
            } else {
                nhwc_to_nchw_f16_gpu(&out_nhwc, n, self.out_channels, hw_out)
            }
            .reshape(vec![n, self.out_channels, h_out, w_out]);
            drop(out_nhwc);
            if let Some(t) = temb_nc {
                bias_add_nc_to_nchw_f16_gpu(&mut out, t, self.out_channels, hw_out);
            }
            if let Some(res) = residual {
                eadd_f16_gpu(&mut out, res);
            }
            return (out, h_out, w_out);
        }

        let mut out = GpuTensor::new_f16(vec![n, self.out_channels, h_out, w_out]);

        // Per-batch im2col → sgemm.
        for ni in 0..n {
            let col_buf = acquire_f16_buffer(kk * hw_out);

            im2col_per_batch_dispatch(
                &input.buffer, ni, hw_in,
                &col_buf,
                self.in_channels, h_in, w_in,
                self.kernel_h, self.kernel_w,
                self.stride, self.padding,
                h_out, w_out,
            );

            sgemm_f16_buf_with_offsets(
                &out.buffer, ni * self.out_channels * hw_out,
                &w_buf, 0,
                &col_buf, 0,
                self.out_channels, hw_out, kk,
            );

            release_pool_buffer(col_buf);
        }

        if let Some(bias) = &self.bias {
            let b_buf = weight_f16_buffer(bias);
            bias_add_f16_gpu(&mut out, &b_buf, hw_out, self.out_channels);
        }
        if let Some(t) = temb_nc {
            bias_add_nc_to_nchw_f16_gpu(&mut out, t, self.out_channels, hw_out);
        }
        if let Some(res) = residual {
            eadd_f16_gpu(&mut out, res);
        }

        (out, h_out, w_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "metal")]
    #[test]
    fn conv2d_forward_gpu_matches_cpu_3x3() {
        // 3×3 stride=1 padding=1 conv, in_channels=4, out_channels=8, H=W=8.
        let mut c = Conv2d::new(4, 8, 3, 1, 1, true);
        for (i, w) in c.weight.iter_mut().enumerate() {
            *w = ((i * 19) % 23) as f32 / 23.0 - 0.5;
        }
        if let Some(b) = &mut c.bias {
            for (i, v) in b.iter_mut().enumerate() {
                *v = (i as f32 * 0.05) - 0.2;
            }
        }
        let n = 1; let h_in = 8; let w_in = 8;
        let input: Vec<f32> = (0..n*4*h_in*w_in)
            .map(|i| ((i * 7) % 11) as f32 / 11.0 - 0.5).collect();

        // CPU reference.
        let mut out_cpu = Vec::new();
        let (h_out, w_out) = c.forward(&input, n, h_in, w_in, &mut out_cpu);

        // GPU-resident path.
        let in_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(
            vec![n, c.in_channels, h_in, w_in], &input);
        let (out_gpu_t, h_g, w_g) = c.forward_gpu(&in_gpu, n, h_in, w_in);
        assert_eq!((h_g, w_g), (h_out, w_out));
        let out_gpu = out_gpu_t.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, cpu) in out_gpu.iter().zip(out_cpu.iter()) {
            let d = (g - cpu).abs();
            if d > max_diff { max_diff = d; }
        }
        // fp16 with kk=36 accumulations + 0.5-magnitude inputs: ~0.1 worst-case.
        assert!(max_diff < 0.2,
            "Conv2d::forward_gpu diverges from CPU: max_diff={max_diff}");
    }

    #[cfg(feature = "metal")]
    #[test]
    fn conv2d_forward_gpu_batched_n2_matches_cpu_and_n1() {
        for &(has_bias, stride) in &[(true, 1usize), (false, 1), (true, 2), (false, 2)] {
            let in_c = 12;
            let out_c = 16;
            let mut c = Conv2d::new(in_c, out_c, 3, stride, 1, has_bias);
            for (i, w) in c.weight.iter_mut().enumerate() {
                *w = ((i * 19 + 5) % 29) as f32 / 29.0 - 0.5;
            }
            if let Some(b) = &mut c.bias {
                for (i, v) in b.iter_mut().enumerate() {
                    *v = (i as f32 * 0.07) - 0.3;
                }
            }

            let n = 2;
            let h_in = 10;
            let w_in = 12;
            let per_batch_in = in_c * h_in * w_in;
            // Make batch 0 and batch 1 distinct so cross-batch indexing bugs are caught.
            let input: Vec<f32> = (0..n * per_batch_in)
                .map(|i| {
                    let b = i / per_batch_in;
                    let base = ((i * 7 + b * 13) % 17) as f32 / 17.0 - 0.5;
                    if b == 1 { -base * 0.8 + 0.15 } else { base }
                })
                .collect();

            // CPU reference.
            let mut out_cpu = Vec::new();
            let (h_out, w_out) = c.forward(&input, n, h_in, w_in, &mut out_cpu);

            // Batched N=2 GPU path.
            let in_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(
                vec![n, in_c, h_in, w_in], &input,
            );
            let (out_gpu_t, h_g, w_g) = c.forward_gpu(&in_gpu, n, h_in, w_in);
            assert_eq!((h_g, w_g), (h_out, w_out));
            assert_eq!(out_gpu_t.shape, vec![n, out_c, h_out, w_out]);
            let out_gpu = out_gpu_t.download_to_f32();

            let mut max_diff_cpu = 0.0f32;
            for (g, cpu) in out_gpu.iter().zip(out_cpu.iter()) {
                max_diff_cpu = max_diff_cpu.max((g - cpu).abs());
            }
            assert!(
                max_diff_cpu < 0.2,
                "batched N=2 Conv2d (bias={has_bias}, stride={stride}) diverges from CPU: max_diff={max_diff_cpu}"
            );

            // Also verify each batch element tightly matches single-batch N=1 GPU forward.
            let per_batch_out = out_c * h_out * w_out;
            for b in 0..n {
                let in_b = crate::metal_backend::GpuTensor::upload_f32_as_f16(
                    vec![1, in_c, h_in, w_in],
                    &input[b * per_batch_in..(b + 1) * per_batch_in],
                );
                let (out_n1_t, _, _) = c.forward_gpu(&in_b, 1, h_in, w_in);
                let out_n1 = out_n1_t.download_to_f32();
                let mut max_diff_n1 = 0.0f32;
                for (g2, g1) in out_gpu[b * per_batch_out..(b + 1) * per_batch_out]
                    .iter()
                    .zip(out_n1.iter())
                {
                    max_diff_n1 = max_diff_n1.max((g2 - g1).abs());
                }
                assert!(
                    max_diff_n1 < 0.1,
                    "batched N=2 vs N=1 Conv2d (bias={has_bias}, stride={stride}, batch={b}) max_diff={max_diff_n1}"
                );
            }
        }
    }

    #[test]
    fn conv_1x1_is_channel_linear() {
        // 1×1 conv with identity weight and zero bias should be a per-pixel
        // channel-wise linear projection. Set out=in=2 with identity weight.
        let mut c = Conv2d::new(2, 2, 1, 1, 0, false);
        // weight [out=2, in=2, 1, 1] = identity
        c.weight = vec![1.0, 0.0, 0.0, 1.0];
        // input [N=1, C=2, H=1, W=1]: [[3, 5]]
        let input = vec![3.0, 5.0];
        let mut out = Vec::new();
        let (h, w) = c.forward(&input, 1, 1, 1, &mut out);
        assert_eq!((h, w), (1, 1));
        assert_eq!(out, vec![3.0, 5.0]);
    }

    #[test]
    fn conv_3x3_padding_1_preserves_spatial() {
        // 3×3 conv with stride=1, padding=1: output H/W same as input.
        let c = Conv2d::new(1, 1, 3, 1, 1, false);
        let input = vec![0.0; 16]; // 1×1×4×4
        let mut out = Vec::new();
        let (h, w) = c.forward(&input, 1, 4, 4, &mut out);
        assert_eq!((h, w), (4, 4));
        assert_eq!(out.len(), 16);
    }

    #[test]
    fn conv_stride_2_downsamples() {
        let c = Conv2d::new(1, 1, 3, 2, 1, false);
        let input = vec![0.0; 16]; // 1×1×4×4
        let mut out = Vec::new();
        let (h, w) = c.forward(&input, 1, 4, 4, &mut out);
        assert_eq!((h, w), (2, 2));
    }

    #[test]
    fn conv_constant_input_constant_output() {
        // All-1s input, all-1s 3×3 weight, no bias, no padding → output is 9 at center.
        // With padding=1, edges sum fewer cells.
        let mut c = Conv2d::new(1, 1, 3, 1, 1, false);
        c.weight = vec![1.0; 9];
        let input = vec![1.0; 9]; // 1×1×3×3
        let mut out = Vec::new();
        c.forward(&input, 1, 3, 3, &mut out);
        // Center pixel sees 9 ones → 9. Edges see fewer.
        assert_eq!(out[1*3+1], 9.0);
        // Corner sees 4 ones (2×2 window of valid input).
        assert_eq!(out[0], 4.0);
    }

    /// Pure-CPU verification of our exact Winograd F(2×2, 3×3) transforms
    /// (`winograd_f2x2_transform_weights_f32` / `_bf16`, `B^T d B`, 16-way GEMM,
    /// `A^T M A`, H-strip tiling, odd/even spatial sizes, N=2, bias+temb+residual).
    #[test]
    fn winograd_f2x2_cpu_matches_conv2d_exact_and_bf16() {
        for &(h, w, strip_cap) in &[(7usize, 9usize, 2usize), (8, 8, 4)] {
            let n = 2usize;
            let in_c = 6usize;
            let out_c = 5usize;
            let mut conv = Conv2d::new(in_c, out_c, 3, 1, 1, true);
            for (i, v) in conv.weight.iter_mut().enumerate() {
                *v = (((i * 29 + 7) % 31) as f32 / 31.0 - 0.5) * 0.6;
            }
            if let Some(b) = &mut conv.bias {
                for (i, v) in b.iter_mut().enumerate() {
                    *v = (i as f32 * 0.09) - 0.2;
                }
            }

            let input: Vec<f32> = (0..n * in_c * h * w)
                .map(|i| (((i * 17 + 3) % 23) as f32 / 23.0 - 0.5) * 1.4)
                .collect();
            let temb: Vec<f32> = (0..n * out_c)
                .map(|i| (((i * 13 + 5) % 19) as f32 / 19.0 - 0.5) * 0.5)
                .collect();
            let residual: Vec<f32> = (0..n * out_c * h * w)
                .map(|i| (((i * 11 + 2) % 17) as f32 / 17.0 - 0.5) * 0.8)
                .collect();

            // Reference: Conv2d::forward + temb[n, oc] + residual[n, oc, h, w]
            let mut expected = Vec::new();
            let (ho, wo) = conv.forward(&input, n, h, w, &mut expected);
            assert_eq!((ho, wo), (h, w));
            for ni in 0..n {
                for oc in 0..out_c {
                    let t = temb[ni * out_c + oc];
                    let base = (ni * out_c + oc) * h * w;
                    for p in 0..h * w {
                        expected[base + p] += t + residual[base + p];
                    }
                }
            }

            // Transform weights with BOTH f32 and bf16 production functions.
            let u_f32 = winograd_f2x2_transform_weights_f32(&conv.weight, out_c, in_c);
            let u_bf16 = winograd_f2x2_transform_weights_bf16(&conv.weight, out_c, in_c);
            assert_eq!(u_f32.len(), 16 * out_c * in_c);
            assert_eq!(u_bf16.len(), 16 * out_c * in_c);
            for (&a, &b) in u_f32.iter().zip(u_bf16.iter()) {
                assert!(
                    (a - b.to_f32()).abs() <= a.abs() * 0.01 + 1e-4,
                    "u_f32={a} vs u_bf16={}",
                    b.to_f32()
                );
            }

            let run_winograd = |u_weights: &[f32], quantize_bf16: bool| -> Vec<f32> {
                let q = |x: f32| if quantize_bf16 { half::bf16::from_f32(x).to_f32() } else { x };
                let n_th = h.div_ceil(2);
                let n_tw = w.div_ceil(2);
                let mut out = vec![0.0f32; n * out_c * h * w];
                let mut th_start = 0usize;
                while th_start < n_th {
                    let n_th_strip = strip_cap.min(n_th - th_start);
                    let p_strip = n * n_th_strip * n_tw;
                    let mut v_buf = vec![0.0f32; 16 * p_strip * in_c];

                    // Input transform matching `winograd_in_f16`:
                    for ni in 0..n {
                        for th_local in 0..n_th_strip {
                            let th_abs = th_start + th_local;
                            for tw in 0..n_tw {
                                let p_idx = (ni * n_th_strip + th_local) * n_tw + tw;
                                for c in 0..in_c {
                                    let mut d = [[0.0f32; 4]; 4];
                                    for r in 0..4 {
                                        let ih = (2 * th_abs + r) as isize - 1;
                                        if ih >= 0 && ih < h as isize {
                                            for col in 0..4 {
                                                let iw = (2 * tw + col) as isize - 1;
                                                if iw >= 0 && iw < w as isize {
                                                    let idx = ((ni * in_c + c) * h + ih as usize) * w + iw as usize;
                                                    d[r][col] = q(input[idx]);
                                                }
                                            }
                                        }
                                    }
                                    // t = B^T * d
                                    let mut t = [[0.0f32; 4]; 4];
                                    for j in 0..4 {
                                        t[0][j] = d[0][j] - d[2][j];
                                        t[1][j] = d[1][j] + d[2][j];
                                        t[2][j] = d[2][j] - d[1][j];
                                        t[3][j] = d[1][j] - d[3][j];
                                    }
                                    // v = t * B
                                    for i in 0..4 {
                                        let row = [
                                            t[i][0] - t[i][2],
                                            t[i][1] + t[i][2],
                                            t[i][2] - t[i][1],
                                            t[i][1] - t[i][3],
                                        ];
                                        for j in 0..4 {
                                            let alpha = i * 4 + j;
                                            v_buf[(alpha * p_strip + p_idx) * in_c + c] = q(row[j]);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 16-way batched GEMM: M[alpha, p, oc] = sum_ic V[alpha, p, ic] * U[alpha, oc, ic]
                    let mut m_buf = vec![0.0f32; 16 * p_strip * out_c];
                    for alpha in 0..16 {
                        for p in 0..p_strip {
                            for oc in 0..out_c {
                                let mut s = 0.0f32;
                                for ic in 0..in_c {
                                    s += v_buf[(alpha * p_strip + p) * in_c + ic]
                                        * u_weights[(alpha * out_c + oc) * in_c + ic];
                                }
                                m_buf[(alpha * p_strip + p) * out_c + oc] = q(s);
                            }
                        }
                    }

                    // Output transform matching `winograd_out_f16`:
                    for ni in 0..n {
                        for th_local in 0..n_th_strip {
                            let th_abs = th_start + th_local;
                            for tw in 0..n_tw {
                                let p_idx = (ni * n_th_strip + th_local) * n_tw + tw;
                                for oc in 0..out_c {
                                    let mut m = [[0.0f32; 4]; 4];
                                    for i in 0..4 {
                                        for j in 0..4 {
                                            let alpha = i * 4 + j;
                                            m[i][j] = m_buf[(alpha * p_strip + p_idx) * out_c + oc];
                                        }
                                    }
                                    // t = A^T * m
                                    let mut t = [[0.0f32; 4]; 2];
                                    for j in 0..4 {
                                        t[0][j] = m[0][j] + m[1][j] + m[2][j];
                                        t[1][j] = m[1][j] - m[2][j] - m[3][j];
                                    }
                                    let add_val = q(conv.bias.as_ref().unwrap()[oc])
                                        + q(temb[ni * out_c + oc]);
                                    let y = [
                                        [t[0][0] + t[0][1] + t[0][2] + add_val, t[0][1] - t[0][2] - t[0][3] + add_val],
                                        [t[1][0] + t[1][1] + t[1][2] + add_val, t[1][1] - t[1][2] - t[1][3] + add_val],
                                    ];
                                    for dy in 0..2 {
                                        let oh = 2 * th_abs + dy;
                                        if oh >= h { continue; }
                                        for dx in 0..2 {
                                            let ow = 2 * tw + dx;
                                            if ow >= w { continue; }
                                            let dst_idx = ((ni * out_c + oc) * h + oh) * w + ow;
                                            out[dst_idx] = q(y[dy][dx] + q(residual[dst_idx]));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    th_start += n_th_strip;
                }
                out
            };

            let got_f32 = run_winograd(&u_f32, false);
            let max_diff_f32 = got_f32
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_f32 < 1e-5,
                "Winograd f32 mismatch for {h}x{w} (strip={strip_cap}): max_diff={max_diff_f32}"
            );

            let u_bf16_as_f32: Vec<f32> = u_bf16.iter().map(|x| x.to_f32()).collect();
            let got_bf16 = run_winograd(&u_bf16_as_f32, true);
            let max_diff_bf16 = got_bf16
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_bf16 < 0.05,
                "Winograd bf16 mismatch for {h}x{w} (strip={strip_cap}): max_diff={max_diff_bf16}"
            );
        }
    }
}
