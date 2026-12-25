//! Unified NVIDIA CUDA & AMD ROCm HIP GPU inference for both
//! [`ImageTransformer`] (including KV-cached [`CudaHipDecodeSession`]) and
//! [`FlowImageTransformer`] (Rectified-Flow ODE sampling with batched CFG).
//!
//! Built on top of [`klearu_accel::gpu::ComputeDevice`], every dense and exotic
//! architecture variant runs natively on both NVIDIA CUDA (Driver API + NVRTC)
//! and AMD ROCm HIP (HIP Runtime + HIPRTC) through one backend-agnostic BF16
//! execution path with FP32 internal accumulation:
//!
//! - **Compact WY** orthogonal outlier-alignment input preconditioner
//! - **Low-Displacement-Rank (LDR)** `O(alpha * n log n)` FFT attention output projection
//! - **Non-Abelian `SO(d)` Cayley Rotor** via precomputed Sherman-Morrison-Woodbury factors
//! - **Zero-Weight-Matrix Kerdock/Gold MUB ETF** sparse-superposition MLP
//! - **Reversible `Sp(2n)` Symplectic** Strang-Verlet leapfrog MLP stack
//! - **Tropical `(max, +)`** multiplication-free candidate-pruned attention (causal & bidirectional)

use std::sync::Arc;

use klearu_accel::etf::ZeroWeightEtfMlp;
use klearu_accel::gpu::{etf_sign_masks_u32, AttentionMaskMode, ComputeBuffer, ComputeDevice, GpuError};
use klearu_accel::ldr::LdrOperator;
use klearu_accel::wy::CompactWy;
use rand::SeedableRng;

use crate::error::ImageGenError;
use crate::exotic_arch::{NonAbelianCayleyRotor, SymplecticActivation, SymplecticStack};
use crate::flow::backward::sample_standard_normal;
use crate::flow::model::{
    patchify_latents, sinusoidal_timesteps, unpatchify_latents, FlowBlock, FlowConfig,
    FlowImageTransformer, FlowLinear,
};
use crate::flow::sample::{flow_time_schedule, FlowSampleConfig, OdeSolver};
use crate::model::{
    ImageBlock, ImageTransformer, ImageTransformerConfig, LinearNoBias, RopeState,
};
use crate::port_hamiltonian::PortHamiltonianStack;
use crate::sample::{build_prefix, sample_from_logits, SampleConfig, SplitMix64};
use crate::sparse_attention::build_tropical_keep_list;

// ============================================================================
// Pure-CPU Precompute & Conversion Helpers
// ============================================================================

#[inline]
fn map_img_err(e: ImageGenError) -> GpuError {
    GpuError::InvalidArgument(e.to_string())
}

/// Pack separate `(cos, sin)` interleaved-pair tables (`[seq, head_dim]` each, with
/// duplicate entries `[c_k, c_k]` / `[s_k, s_k]`) into the `[seq, head_dim]` FP32
/// interleaved `(cos, sin)` layout expected by `ComputeDevice::rope_2d_pairs_bf16`.
fn pack_rope_2d_cos_sin(cos: &[f32], sin: &[f32], seq: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut packed = vec![0.0_f32; seq * head_dim];
    for t in 0..seq {
        let base = t * head_dim;
        for k in 0..pairs {
            packed[base + 2 * k] = cos[base + 2 * k];
            packed[base + 2 * k + 1] = sin[base + 2 * k];
        }
    }
    packed
}

/// Local Sherman-Morrison-Woodbury precompute `(W, M_inv)` for [`NonAbelianCayleyRotor`]
/// so CUDA/HIP inference executes `Q x = x - 2 (x W M_inv^T) W^T` via
/// [`ComputeDevice::cayley_rotor_apply_bf16`]:
/// - `W = [U, V]` of shape `[dim, 2 * rank]` (row-major)
/// - `M_inv = J (I_{2k} + W^T W J)^{-1}` of shape `[2 * rank, 2 * rank]` (row-major)
fn precompute_cayley_woodbury_local(rotor: &NonAbelianCayleyRotor) -> (Vec<f32>, Vec<f32>) {
    let d = rotor.dim;
    let k = rotor.rank;
    let k2 = 2 * k;
    if k == 0 {
        return (Vec::new(), Vec::new());
    }

    // 1. Pack W = [U, V] [d, 2k]
    let mut w = vec![0.0_f32; d * k2];
    for i in 0..d {
        let row = &mut w[i * k2..(i + 1) * k2];
        row[..k].copy_from_slice(&rotor.u[i * k..(i + 1) * k]);
        row[k..k2].copy_from_slice(&rotor.v[i * k..(i + 1) * k]);
    }

    // 2. Gram matrix G = W^T W [2k, 2k] in f64
    let mut g = vec![0.0_f64; k2 * k2];
    for i in 0..d {
        let row = &w[i * k2..(i + 1) * k2];
        for r in 0..k2 {
            let wr = row[r] as f64;
            let g_row = &mut g[r * k2..(r + 1) * k2];
            for c in 0..k2 {
                g_row[c] += wr * (row[c] as f64);
            }
        }
    }

    // 3. Augmented [M | I] where M = I + G J, J = [[0, I_k], [-I_k, 0]]
    let stride = 2 * k2;
    let mut aug = vec![0.0_f64; k2 * stride];
    for r in 0..k2 {
        for c in 0..k {
            let gj_left = -g[r * k2 + (c + k)];
            let gj_right = g[r * k2 + c];
            aug[r * stride + c] = if r == c { 1.0 } else { 0.0 } + gj_left;
            aug[r * stride + (c + k)] = if r == c + k { 1.0 } else { 0.0 } + gj_right;
        }
        aug[r * stride + k2 + r] = 1.0;
    }

    // 4. Gauss-Jordan elimination with partial pivoting in f64 (|det(M)| >= 1 always).
    for col in 0..k2 {
        let mut piv_row = col;
        let mut piv_val = aug[col * stride + col].abs();
        for r in (col + 1)..k2 {
            let v = aug[r * stride + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_row != col {
            for j in 0..stride {
                aug.swap(col * stride + j, piv_row * stride + j);
            }
        }
        let inv_piv = 1.0 / aug[col * stride + col];
        for j in col..stride {
            aug[col * stride + j] *= inv_piv;
        }
        for r in 0..k2 {
            if r == col {
                continue;
            }
            let factor = aug[r * stride + col];
            if factor != 0.0 {
                for j in col..stride {
                    let v = aug[col * stride + j];
                    aug[r * stride + j] -= factor * v;
                }
            }
        }
    }

    // 5. Left-multiply M^{-1} by J = [[0, I_k], [-I_k, 0]]
    let mut m_inv = vec![0.0_f32; k2 * k2];
    for r in 0..k {
        for c in 0..k2 {
            m_inv[r * k2 + c] = aug[(r + k) * stride + k2 + c] as f32;
            m_inv[(r + k) * k2 + c] = (-aug[r * stride + k2 + c]) as f32;
        }
    }

    (w, m_inv)
}

// ============================================================================
// Shared Dense & Exotic GPU Block Components (Image + Flow Transformers)
// ============================================================================

struct CudaHipLinear {
    weight: ComputeBuffer,
    bias: Option<ComputeBuffer>,
    in_features: usize,
    out_features: usize,
}

impl CudaHipLinear {
    fn from_no_bias(dev: &ComputeDevice, lin: &LinearNoBias) -> Result<Self, GpuError> {
        Ok(Self {
            weight: dev.upload_f32_as_bf16(&lin.weight)?,
            bias: None,
            in_features: lin.in_features,
            out_features: lin.out_features,
        })
    }

    fn from_flow_linear(dev: &ComputeDevice, lin: &FlowLinear) -> Result<Self, GpuError> {
        let bias = match &lin.bias {
            Some(b) => Some(dev.upload_f32_as_bf16(b)?),
            None => None,
        };
        Ok(Self {
            weight: dev.upload_f32_as_bf16(&lin.weight)?,
            bias,
            in_features: lin.in_features,
            out_features: lin.out_features,
        })
    }

    fn forward(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let out = dev.alloc(rows * self.out_features * 2)?;
        dev.sgemm_bf16_nt(
            x,
            &self.weight,
            &out,
            rows,
            self.out_features,
            self.in_features,
            self.bias.as_ref(),
            false,
        )?;
        Ok(out)
    }
}

/// GPU-resident Compact WY orthogonal outlier-alignment preconditioner (`X' = X Q`).
struct CudaHipCompactWy {
    y: ComputeBuffer,
    t: ComputeBuffer,
    k: usize,
}

impl CudaHipCompactWy {
    fn from_wy(dev: &ComputeDevice, wy: &CompactWy) -> Result<Option<Self>, GpuError> {
        if wy.k == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            y: dev.upload_f32_as_bf16(&wy.y)?,
            t: dev.upload_f32_as_bf16(&wy.t)?,
            k: wy.k,
        }))
    }

    fn apply_inverse(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        dev.compact_wy_apply_inverse_bf16(x, &self.y, &self.t, rows, dim, self.k)
    }
}

/// GPU-resident Low-Displacement-Rank (`LDR`) `O(alpha * n log n)` FFT linear operator.
struct CudaHipLdrOp {
    g_hat: Option<ComputeBuffer>,
    h_hat: Option<ComputeBuffer>,
    twist: Option<ComputeBuffer>,
    n: usize,
    alpha: usize,
    cpu_fallback: Option<LdrOperator>,
}

impl CudaHipLdrOp {
    fn from_ldr(dev: &ComputeDevice, ldr: &LdrOperator) -> Result<Self, GpuError> {
        if (1..=1024).contains(&ldr.n) && ldr.n.is_power_of_two() {
            let (g_hat, h_hat, twist) = dev.upload_ldr_operator(ldr)?;
            Ok(Self {
                g_hat: Some(g_hat),
                h_hat: Some(h_hat),
                twist: Some(twist),
                n: ldr.n,
                alpha: ldr.alpha,
                cpu_fallback: None,
            })
        } else {
            Ok(Self {
                g_hat: None,
                h_hat: None,
                twist: None,
                n: ldr.n,
                alpha: ldr.alpha,
                cpu_fallback: Some(ldr.clone()),
            })
        }
    }

    fn apply(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref cpu_ldr) = self.cpu_fallback {
            let x_cpu = dev.download_bf16_as_f32(x, rows * self.n)?;
            let mut out_cpu = vec![0.0_f32; rows * self.n];
            cpu_ldr.forward_batch(&x_cpu, rows, &mut out_cpu);
            return dev.upload_f32_as_bf16(&out_cpu);
        }
        dev.ldr_apply_bf16(
            x,
            self.g_hat.as_ref().expect("GPU LDR g_hat present"),
            self.h_hat.as_ref().expect("GPU LDR h_hat present"),
            self.twist.as_ref().expect("GPU LDR twist present"),
            rows,
            self.n,
            self.alpha,
        )
    }
}

enum CudaHipOProj {
    Dense(CudaHipLinear),
    Ldr(CudaHipLdrOp),
}

impl CudaHipOProj {
    fn apply(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            Self::Dense(lin) => lin.forward(dev, x, rows),
            Self::Ldr(ldr) => ldr.apply(dev, x, rows),
        }
    }
}

/// GPU-resident non-Abelian `SO(d)` Cayley Rotor using precomputed Woodbury matrices.
struct CudaHipCayleyRotor {
    w_uv: ComputeBuffer,
    m_inv: ComputeBuffer,
    dim: usize,
    k2: usize,
}

impl CudaHipCayleyRotor {
    fn from_rotor(
        dev: &ComputeDevice,
        rotor: &NonAbelianCayleyRotor,
    ) -> Result<Option<Self>, GpuError> {
        if rotor.rank == 0 {
            return Ok(None);
        }
        let k2 = 2 * rotor.rank;
        let (w_uv, m_inv) = precompute_cayley_woodbury_local(rotor);
        Ok(Some(Self {
            w_uv: dev.upload_f32_as_bf16(&w_uv)?,
            m_inv: dev.upload_f32_as_bf16(&m_inv)?,
            dim: rotor.dim,
            k2,
        }))
    }

    fn apply(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        dev.cayley_rotor_apply_bf16(x, &self.w_uv, &self.m_inv, rows, self.dim, self.k2)
    }
}

/// GPU-resident Zero-Weight-Matrix Kerdock/Gold MUB ETF sparse-superposition MLP.
struct CudaHipEtfMlp {
    sign_masks: Option<ComputeBuffer>,
    gate_scale: Option<ComputeBuffer>,
    gate_bias: Option<ComputeBuffer>,
    out_scale: Option<ComputeBuffer>,
    dim: usize,
    num_bases: usize,
    top_k: usize,
    cpu_fallback: Option<ZeroWeightEtfMlp>,
}

impl CudaHipEtfMlp {
    fn from_etf(dev: &ComputeDevice, etf: &ZeroWeightEtfMlp) -> Result<Self, GpuError> {
        let dim = etf.dim();
        let num_bases = etf.num_bases();
        if (4..=512).contains(&dim) && dim.is_power_of_two() {
            let masks = etf_sign_masks_u32(dim, num_bases);
            Ok(Self {
                sign_masks: Some(dev.upload_u32(&masks)?),
                gate_scale: Some(dev.upload_f32_as_bf16(etf.gate_scale())?),
                gate_bias: Some(dev.upload_f32_as_bf16(etf.gate_bias())?),
                out_scale: Some(dev.upload_f32_as_bf16(etf.out_scale())?),
                dim,
                num_bases,
                top_k: etf.top_k(),
                cpu_fallback: None,
            })
        } else {
            Ok(Self {
                sign_masks: None,
                gate_scale: None,
                gate_bias: None,
                out_scale: None,
                dim,
                num_bases,
                top_k: etf.top_k(),
                cpu_fallback: Some(etf.clone()),
            })
        }
    }

    fn apply(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref cpu_etf) = self.cpu_fallback {
            let x_cpu = dev.download_bf16_as_f32(x, rows * self.dim)?;
            let mut out_cpu = vec![0.0_f32; rows * self.dim];
            cpu_etf.forward_batch(&x_cpu, rows, &mut out_cpu);
            return dev.upload_f32_as_bf16(&out_cpu);
        }
        dev.etf_mlp_bf16(
            x,
            self.sign_masks.as_ref().expect("GPU ETF sign_masks present"),
            self.gate_scale.as_ref().expect("GPU ETF gate_scale present"),
            self.gate_bias.as_ref().expect("GPU ETF gate_bias present"),
            self.out_scale.as_ref().expect("GPU ETF out_scale present"),
            rows,
            self.dim,
            self.num_bases,
            self.top_k,
        )
    }
}

struct CudaHipSymplecticLayer {
    w_v: ComputeBuffer,
    b_v: ComputeBuffer,
    w_t: ComputeBuffer,
    b_t: ComputeBuffer,
    hidden: usize,
    dt: f32,
    act_kind: u32,
}

/// GPU-resident reversible `Sp(2n)` symplectic Strang-Verlet leapfrog MLP stack.
struct CudaHipSymplecticStack {
    layers: Vec<CudaHipSymplecticLayer>,
    dim: usize,
}

impl CudaHipSymplecticStack {
    fn from_stack(dev: &ComputeDevice, symp: &SymplecticStack) -> Result<Self, GpuError> {
        let mut layers = Vec::with_capacity(symp.blocks.len());
        let mut dim = 0usize;
        for sb in &symp.blocks {
            dim = sb.dim;
            let act_kind = match sb.activation {
                SymplecticActivation::Tanh => 0,
                SymplecticActivation::Sigmoid => 2,
            };
            layers.push(CudaHipSymplecticLayer {
                w_v: dev.upload_f32_as_bf16(&sb.w_v)?,
                b_v: dev.upload_f32_as_bf16(&sb.b_v)?,
                w_t: dev.upload_f32_as_bf16(&sb.w_t)?,
                b_t: dev.upload_f32_as_bf16(&sb.b_t)?,
                hidden: sb.hidden_dim,
                dt: sb.dt,
                act_kind,
            });
        }
        Ok(Self { layers, dim })
    }

    fn apply(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        if self.layers.is_empty() || rows == 0 {
            return dev.clone_buffer(x);
        }
        let half_d = self.dim / 2;
        let q = dev.slice_cols_bf16(x, rows, self.dim, 0, half_d)?;
        let p = dev.slice_cols_bf16(x, rows, self.dim, half_d, half_d)?;
        for layer in &self.layers {
            dev.symplectic_block_forward_bf16(
                &q,
                &p,
                &layer.w_v,
                &layer.b_v,
                &layer.w_t,
                &layer.b_t,
                rows,
                half_d,
                layer.hidden,
                layer.dt,
                layer.act_kind,
            )?;
        }
        dev.concat_cols_bf16(&q, &p, rows, half_d, half_d)
    }
}

/// GPU-accelerated tropical `(max, +)` candidate-pruned causal attention over head-major
/// `qh [h, n, dh]` and `k_buf, v_buf [h, kv_stride, dh]` (valid keys `0..past_len + n`).
/// Returns `oh [h, n, dh]` on device.
#[allow(clippy::too_many_arguments)]
fn cuda_hip_tropical_causal_attention(
    dev: &ComputeDevice,
    qh: &ComputeBuffer,
    k_buf: &ComputeBuffer,
    v_buf: &ComputeBuffer,
    h: usize,
    n: usize,
    past_len: usize,
    kv_stride: usize,
    dh: usize,
    scale: f32,
    top_k: usize,
    pinned_prefix: usize,
) -> Result<ComputeBuffer, GpuError> {
    let end = past_len + n;
    let req_k = if n == 1 {
        (top_k + pinned_prefix + 1).min(end)
    } else {
        end
    };

    let q_head = dev.alloc(n * dh * 2)?;
    let k_head = dev.alloc(end * dh * 2)?;
    let v_head = dev.alloc(end * dh * 2)?;

    let mut of = vec![0.0_f32; h * n * dh];
    for hi in 0..h {
        dev.copy_d2d(&q_head, 0, qh, hi * n * dh * 2, n * dh * 2)?;
        dev.copy_d2d(&k_head, 0, k_buf, hi * kv_stride * dh * 2, end * dh * 2)?;
        dev.copy_d2d(&v_head, 0, v_buf, hi * kv_stride * dh * 2, end * dh * 2)?;

        let ranked = dev.tropical_attention_candidates_bf16(&q_head, &k_head, n, end, dh, req_k)?;
        let qf = dev.download_bf16_as_f32(&q_head, n * dh)?;
        let kf = dev.download_bf16_as_f32(&k_head, end * dh)?;
        let vf = dev.download_bf16_as_f32(&v_head, end * dh)?;

        for t in 0..n {
            let pos = past_len + t;
            let keep = if pos + 1 > top_k {
                build_tropical_keep_list(&ranked[t], pos, pinned_prefix, Some(pos), top_k)
            } else {
                (0..=pos).collect()
            };
            let q_row = &qf[t * dh..(t + 1) * dh];
            let mut scores = vec![0.0_f32; keep.len()];
            let mut max_s = f32::NEG_INFINITY;
            for (idx, &kj) in keep.iter().enumerate() {
                let k_row = &kf[kj * dh..(kj + 1) * dh];
                let mut s = 0.0_f32;
                for di in 0..dh {
                    s += q_row[di] * k_row[di];
                }
                let scaled = s * scale;
                scores[idx] = scaled;
                if scaled > max_s {
                    max_s = scaled;
                }
            }
            let mut sum = 0.0_f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_off = (hi * n + t) * dh;
            for (idx, &kj) in keep.iter().enumerate() {
                let w = scores[idx] * inv;
                let v_row = &vf[kj * dh..(kj + 1) * dh];
                for di in 0..dh {
                    of[o_off + di] += w * v_row[di];
                }
            }
        }
    }

    dev.upload_f32_as_bf16(&of)
}

/// GPU-accelerated tropical `(max, +)` candidate-pruned bidirectional attention over
/// head-major `[bh_total, seq_len, dh]` tensors for [`CudaHipFlowTransformer`].
#[allow(clippy::too_many_arguments)]
fn cuda_hip_tropical_bidirectional_attention(
    dev: &ComputeDevice,
    qh: &ComputeBuffer,
    kh: &ComputeBuffer,
    vh: &ComputeBuffer,
    bh_total: usize,
    seq_len: usize,
    dh: usize,
    scale: f32,
    top_k: usize,
    pinned_prefix: usize,
) -> Result<ComputeBuffer, GpuError> {
    let req_k = (top_k + pinned_prefix + 1).min(seq_len);
    let head_elems = seq_len * dh;
    let head_bytes = head_elems * 2;

    let q_head = dev.alloc(head_bytes)?;
    let k_head = dev.alloc(head_bytes)?;
    let v_head = dev.alloc(head_bytes)?;

    let mut of = vec![0.0_f32; bh_total * head_elems];
    for bh in 0..bh_total {
        let byte_off = bh * head_bytes;
        dev.copy_d2d(&q_head, 0, qh, byte_off, head_bytes)?;
        dev.copy_d2d(&k_head, 0, kh, byte_off, head_bytes)?;
        dev.copy_d2d(&v_head, 0, vh, byte_off, head_bytes)?;

        let ranked =
            dev.tropical_attention_candidates_bf16(&q_head, &k_head, seq_len, seq_len, dh, req_k)?;
        let qf = dev.download_bf16_as_f32(&q_head, head_elems)?;
        let kf = dev.download_bf16_as_f32(&k_head, head_elems)?;
        let vf = dev.download_bf16_as_f32(&v_head, head_elems)?;

        for qi in 0..seq_len {
            let keep = build_tropical_keep_list(
                &ranked[qi],
                seq_len - 1,
                pinned_prefix,
                Some(qi),
                top_k,
            );
            let q_row = &qf[qi * dh..(qi + 1) * dh];
            let mut scores = vec![0.0_f32; keep.len()];
            let mut max_s = f32::NEG_INFINITY;
            for (idx, &kj) in keep.iter().enumerate() {
                let k_row = &kf[kj * dh..(kj + 1) * dh];
                let mut s = 0.0_f32;
                for di in 0..dh {
                    s += q_row[di] * k_row[di];
                }
                let scaled = s * scale;
                scores[idx] = scaled;
                if scaled > max_s {
                    max_s = scaled;
                }
            }
            let mut sum = 0.0_f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_off = (bh * seq_len + qi) * dh;
            for (idx, &kj) in keep.iter().enumerate() {
                let w = scores[idx] * inv;
                let v_row = &vf[kj * dh..(kj + 1) * dh];
                for di in 0..dh {
                    of[o_off + di] += w * v_row[di];
                }
            }
        }
    }

    dev.upload_f32_as_bf16(&of)
}

// ============================================================================
// Part A: `CudaHipImageTransformer` & `CudaHipDecodeSession`
// ============================================================================

enum CudaHipImageMlp {
    SwiGlu {
        gate: CudaHipLinear,
        up: CudaHipLinear,
        down: CudaHipLinear,
    },
    Etf(CudaHipEtfMlp),
    Symplectic(CudaHipSymplecticStack),
}

struct CudaHipImageBlock {
    norm_attn: ComputeBuffer,
    attn_wy: Option<CudaHipCompactWy>,
    q_proj: CudaHipLinear,
    k_proj: CudaHipLinear,
    v_proj: CudaHipLinear,
    o_proj: CudaHipOProj,
    cayley_rotor: Option<CudaHipCayleyRotor>,
    norm_mlp: ComputeBuffer,
    mlp: CudaHipImageMlp,
}

impl CudaHipImageBlock {
    fn from_block(dev: &ComputeDevice, blk: &ImageBlock) -> Result<Self, GpuError> {
        let attn_wy = match &blk.attn_wy {
            Some(wy) => CudaHipCompactWy::from_wy(dev, wy)?,
            None => None,
        };
        let o_proj = if let Some(ref ldr) = blk.o_proj_ldr {
            CudaHipOProj::Ldr(CudaHipLdrOp::from_ldr(dev, ldr)?)
        } else {
            CudaHipOProj::Dense(CudaHipLinear::from_no_bias(dev, &blk.o_proj)?)
        };
        let cayley_rotor = match &blk.cayley_rotor {
            Some(r) => CudaHipCayleyRotor::from_rotor(dev, r)?,
            None => None,
        };
        let mlp = if let Some(ref etf) = blk.etf_mlp {
            CudaHipImageMlp::Etf(CudaHipEtfMlp::from_etf(dev, etf)?)
        } else if let Some(ref symp) = blk.symplectic {
            CudaHipImageMlp::Symplectic(CudaHipSymplecticStack::from_stack(dev, symp)?)
        } else {
            CudaHipImageMlp::SwiGlu {
                gate: CudaHipLinear::from_no_bias(dev, &blk.mlp_gate)?,
                up: CudaHipLinear::from_no_bias(dev, &blk.mlp_up)?,
                down: CudaHipLinear::from_no_bias(dev, &blk.mlp_down)?,
            }
        };

        Ok(Self {
            norm_attn: dev.upload_f32_as_bf16(&blk.norm_attn.gamma)?,
            attn_wy,
            q_proj: CudaHipLinear::from_no_bias(dev, &blk.q_proj)?,
            k_proj: CudaHipLinear::from_no_bias(dev, &blk.k_proj)?,
            v_proj: CudaHipLinear::from_no_bias(dev, &blk.v_proj)?,
            o_proj,
            cayley_rotor,
            norm_mlp: dev.upload_f32_as_bf16(&blk.norm_mlp.gamma)?,
            mlp,
        })
    }
}

/// GPU-resident NVIDIA CUDA / AMD HIP runner for [`ImageTransformer`].
///
/// Supports absolute position embeddings, 2D M-RoPE (`rope_2d_pairs_bf16`),
/// online-softmax FlashAttention (`flash_attention_gqa_bf16`), KV-cached
/// autoregressive decoding (`kv_cache_append_bf16`), lockstep CFG sampling,
/// and all exotic block architectures (`ZeroWeightEtf`, `Symplectic`,
/// `NonAbelianCayleyRotor`, `LdrOperator`, `CompactWy`, `Tropical` attention).
pub struct CudaHipImageTransformer {
    pub config: ImageTransformerConfig,
    dev: Arc<ComputeDevice>,
    embed_gpu: ComputeBuffer,
    pos_embed_gpu: Option<ComputeBuffer>,
    blocks: Vec<CudaHipImageBlock>,
    final_norm: ComputeBuffer,
    lm_head: CudaHipLinear,
}

impl CudaHipImageTransformer {
    /// Upload an [`ImageTransformer`] onto an NVIDIA CUDA or AMD HIP [`ComputeDevice`].
    pub fn from_model(
        dev: Arc<ComputeDevice>,
        model: &ImageTransformer,
    ) -> Result<Self, GpuError> {
        let embed_gpu = dev.upload_f32_as_bf16(&model.embed)?;
        let pos_embed_gpu = if model.config.use_rope_2d {
            None
        } else {
            Some(dev.upload_f32_as_bf16(&model.pos_embed)?)
        };
        let mut blocks = Vec::with_capacity(model.blocks.len());
        for blk in &model.blocks {
            blocks.push(CudaHipImageBlock::from_block(&dev, blk)?);
        }
        let final_norm = dev.upload_f32_as_bf16(&model.final_norm.gamma)?;
        let lm_head = CudaHipLinear::from_no_bias(&dev, &model.lm_head)?;

        Ok(Self {
            config: model.config.clone(),
            dev,
            embed_gpu,
            pos_embed_gpu,
            blocks,
            final_norm,
            lm_head,
        })
    }

    /// Borrow the underlying CUDA/HIP [`ComputeDevice`].
    #[inline]
    pub fn device(&self) -> &Arc<ComputeDevice> {
        &self.dev
    }

    /// Map a VQ codeword (`0..vocab_image`) to its unified vocabulary token ID.
    #[inline]
    pub fn image_token_to_id(&self, codeword: u32) -> u32 {
        self.config.image_id_offset() + codeword
    }

    /// Decode a unified vocabulary token ID back to a VQ codeword if it lies in the image range.
    #[inline]
    pub fn id_to_image_token(&self, id: u32) -> Option<u32> {
        let off = self.config.image_id_offset();
        if id >= off && id < off + self.config.vocab_image as u32 {
            Some(id - off)
        } else {
            None
        }
    }

    fn embed_tokens_gpu(
        &self,
        ids: &[u32],
        positions: &[usize],
    ) -> Result<ComputeBuffer, GpuError> {
        let n = ids.len();
        let d = self.config.hidden_size;
        let ids_buf = self.dev.upload_u32(ids)?;
        let x = self.dev.alloc(n * d * 2)?;
        self.dev
            .embedding_lookup_bf16(&self.embed_gpu, &ids_buf, &x, n, d)?;
        if let Some(ref pos_table) = self.pos_embed_gpu {
            let pos_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
            let pos_ids = self.dev.upload_u32(&pos_u32)?;
            let pos_emb = self.dev.alloc(n * d * 2)?;
            self.dev
                .embedding_lookup_bf16(pos_table, &pos_ids, &pos_emb, n, d)?;
            self.dev.eadd_bf16(&x, &pos_emb, n * d)?;
        }
        Ok(x)
    }

    fn post_attn_and_mlp(
        &self,
        blk: &CudaHipImageBlock,
        x: &ComputeBuffer,
        ctx: &ComputeBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        let d = self.config.hidden_size;
        let m = self.config.mlp_intermediate;
        let dev = &self.dev;

        let mut o = blk.o_proj.apply(dev, ctx, n)?;
        if let Some(ref rotor) = blk.cayley_rotor {
            o = rotor.apply(dev, &o, n)?;
        }
        dev.eadd_bf16(x, &o, n * d)?;

        let xn2 = dev.alloc(n * d * 2)?;
        dev.rms_norm_bf16(x, Some(&blk.norm_mlp), &xn2, n, d, self.config.rms_norm_eps)?;

        let mlp_out = match &blk.mlp {
            CudaHipImageMlp::SwiGlu { gate, up, down } => {
                let g = gate.forward(dev, &xn2, n)?;
                let u = up.forward(dev, &xn2, n)?;
                dev.swiglu_bf16(&g, &u, &g, n * m)?;
                down.forward(dev, &g, n)?
            }
            CudaHipImageMlp::Etf(etf) => etf.apply(dev, &xn2, n)?,
            CudaHipImageMlp::Symplectic(symp) => symp.apply(dev, &xn2, n)?,
        };
        dev.eadd_bf16(x, &mlp_out, n * d)
    }

    /// Full sequence forward pass on CUDA/HIP GPU, returning `[tokens.len(), vocab_image]`
    /// row-major FP32 logits.
    pub fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        let cfg = &self.config;
        let n = tokens.len();
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let v = cfg.vocab_image;
        if n == 0 || n > cfg.max_seq_len() {
            return Err(GpuError::InvalidArgument(format!(
                "sequence length {n} outside 1..={}",
                cfg.max_seq_len()
            )));
        }
        let unified = cfg.unified_vocab_size();
        if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= unified) {
            return Err(GpuError::InvalidArgument(format!(
                "token id {bad} >= unified_vocab_size ({unified})"
            )));
        }

        let (positions, _) = cfg.position_indices(tokens, 0, None).map_err(map_img_err)?;
        let rope_cs_gpu = if cfg.use_rope_2d {
            let (coords, _) = cfg
                .rope_2d_coords(tokens, 0, RopeState::default())
                .map_err(map_img_err)?;
            let (cos, sin) = cfg.rope_2d_cos_sin(&coords).map_err(map_img_err)?;
            let packed = pack_rope_2d_cos_sin(&cos, &sin, n, dh);
            Some(self.dev.upload_f32(&packed)?)
        } else {
            None
        };

        let x = self.embed_tokens_gpu(tokens, &positions)?;
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let pinned_prefix = tokens
            .iter()
            .position(|&t| t == cfg.sep_image_token)
            .map(|pos| pos + 1)
            .unwrap_or(n);
        let use_tropical = cfg.tropical_attn_topk > 0 && n > cfg.tropical_attn_topk;

        let xn1_buf = self.dev.alloc(n * d * 2)?;
        let qh_buf = if n > 1 { Some(self.dev.alloc(h * n * dh * 2)?) } else { None };
        let kh_buf = if n > 1 { Some(self.dev.alloc(h * n * dh * 2)?) } else { None };
        let vh_buf = if n > 1 { Some(self.dev.alloc(h * n * dh * 2)?) } else { None };
        let ctx_buf = if n > 1 { Some(self.dev.alloc(n * d * 2)?) } else { None };

        for blk in &self.blocks {
            self.dev
                .rms_norm_bf16(&x, Some(&blk.norm_attn), &xn1_buf, n, d, cfg.rms_norm_eps)?;
            let xn1_wy = match &blk.attn_wy {
                Some(wy) => Some(wy.apply_inverse(&self.dev, &xn1_buf, n, d)?),
                None => None,
            };
            let xn1_ref = xn1_wy.as_ref().unwrap_or(&xn1_buf);

            let q = blk.q_proj.forward(&self.dev, xn1_ref, n)?;
            let k = blk.k_proj.forward(&self.dev, xn1_ref, n)?;
            let v_t = blk.v_proj.forward(&self.dev, xn1_ref, n)?;

            if let Some(ref cs) = rope_cs_gpu {
                self.dev.rope_2d_pairs_bf16(&q, cs, n, h, dh, 0)?;
                self.dev.rope_2d_pairs_bf16(&k, cs, n, h, dh, 0)?;
            }

            let (qh, kh, vh) = if n == 1 {
                (&q, &k, &v_t)
            } else {
                let qh_b = qh_buf.as_ref().unwrap();
                let kh_b = kh_buf.as_ref().unwrap();
                let vh_b = vh_buf.as_ref().unwrap();
                self.dev.permute_lh_to_hl_bf16(&q, qh_b, n, h, dh)?;
                self.dev.permute_lh_to_hl_bf16(&k, kh_b, n, h, dh)?;
                self.dev.permute_lh_to_hl_bf16(&v_t, vh_b, n, h, dh)?;
                (qh_b, kh_b, vh_b)
            };

            let oh = if use_tropical {
                cuda_hip_tropical_causal_attention(
                    &self.dev,
                    qh,
                    kh,
                    vh,
                    h,
                    n,
                    0,
                    n,
                    dh,
                    scale,
                    cfg.tropical_attn_topk,
                    pinned_prefix,
                )?
            } else {
                let oh_out = self.dev.alloc(h * n * dh * 2)?;
                self.dev.flash_attention_gqa_bf16(
                    qh,
                    kh,
                    vh,
                    &oh_out,
                    n,
                    n,
                    h,
                    h,
                    dh,
                    scale,
                    AttentionMaskMode::Causal as u32,
                    0,
                )?;
                oh_out
            };

            let ctx = if n == 1 {
                &oh
            } else {
                let c = ctx_buf.as_ref().unwrap();
                self.dev.permute_hl_to_lh_bf16(&oh, c, n, h, dh)?;
                c
            };
            self.post_attn_and_mlp(blk, &x, ctx, n)?;
        }

        self.dev
            .rms_norm_bf16(&x, Some(&self.final_norm), &x, n, d, cfg.rms_norm_eps)?;
        let logits = self.lm_head.forward(&self.dev, &x, n)?;
        self.dev.download_bf16_as_f32(&logits, n * v)
    }

    /// Create a GPU-resident KV-cached autoregressive decode session with pre-allocated
    /// `[num_heads, max_seq_len, head_dim]` K/V cache buffers per layer.
    pub fn new_session(&self) -> Result<CudaHipDecodeSession<'_>, GpuError> {
        let h = self.config.num_heads;
        let max_seq = self.config.max_seq_len();
        let dh = self.config.head_dim();
        let cache_bytes = h * max_seq * dh * 2;
        let mut layers = Vec::with_capacity(self.blocks.len());
        for _ in 0..self.blocks.len() {
            layers.push((self.dev.alloc(cache_bytes)?, self.dev.alloc(cache_bytes)?));
        }
        Ok(CudaHipDecodeSession {
            model: self,
            len: 0,
            image_next: None,
            pinned_prefix: None,
            rope_state: RopeState::default(),
            layers,
        })
    }

    /// Convenience helper matching [`crate::gpu::GpuImageTransformer::sample_image_tokens`]:
    /// builds `[BOS, text_tokens..., SEP_IMAGE]` (and unconditional `[BOS, SEP_IMAGE]` when
    /// `cfg.cfg_scale != 1.0 && !text_tokens.is_empty()`) and samples a full grid of image
    /// codewords on CUDA/HIP GPU.
    pub fn sample_image_tokens(
        &self,
        text_tokens: &[u32],
        cfg: &SampleConfig,
    ) -> Result<Vec<u32>, GpuError> {
        let prefix = build_prefix(&self.config, text_tokens).map_err(map_img_err)?;
        let use_cfg = (cfg.cfg_scale - 1.0).abs() > 1e-6 && !text_tokens.is_empty();
        let uncond_prefix = if use_cfg {
            Some(build_prefix(&self.config, &[]).map_err(map_img_err)?)
        } else {
            None
        };
        self.sample_image_tokens_from_prefix(&prefix, cfg, uncond_prefix.as_deref())
    }

    /// Autoregressively sample a full grid of image codewords (`0..vocab_image`) from a
    /// pre-built unified-vocab `prefix` (e.g. `[BOS, text..., SEP_IMAGE, img_prefix...]`),
    /// with lockstep Classifier-Free Guidance whenever `uncond_prefix` is supplied and
    /// `(cfg.cfg_scale - 1.0).abs() > 1e-6`.
    pub fn sample_image_tokens_from_prefix(
        &self,
        prefix: &[u32],
        cfg: &SampleConfig,
        uncond_prefix: Option<&[u32]>,
    ) -> Result<Vec<u32>, GpuError> {
        let mcfg = &self.config;
        let n_image = mcfg.image_grid_h * mcfg.image_grid_w;
        if !cfg.cfg_scale.is_finite() {
            return Err(GpuError::InvalidArgument("cfg_scale must be finite".into()));
        }
        if prefix.is_empty() || prefix.len() > mcfg.max_seq_len() {
            return Err(GpuError::InvalidArgument(format!(
                "invalid prefix length {} (expected 1..={})",
                prefix.len(),
                mcfg.max_seq_len()
            )));
        }

        // Recover any raster-order image codewords already present after SEP_IMAGE in `prefix`.
        let mut tokens = Vec::with_capacity(n_image);
        if let Some(sep_pos) = prefix.iter().position(|&id| id == mcfg.sep_image_token) {
            for &id in &prefix[sep_pos + 1..] {
                let cw = self.id_to_image_token(id).ok_or_else(|| {
                    GpuError::InvalidArgument(format!(
                        "non-image token id {id} found after SEP_IMAGE in prefix"
                    ))
                })?;
                tokens.push(cw);
            }
        }
        if tokens.len() > n_image {
            return Err(GpuError::InvalidArgument(format!(
                "prefix already contains {} image tokens > grid size {n_image}",
                tokens.len()
            )));
        }
        if tokens.len() == n_image {
            return Ok(tokens);
        }

        let use_cfg = (cfg.cfg_scale - 1.0).abs() > 1e-6 && uncond_prefix.is_some();
        let mut session = self.new_session()?;
        let mut row = session.forward(prefix)?;
        let mut uncond_state = if use_cfg {
            let up = uncond_prefix.expect("checked is_some");
            let mut us = self.new_session()?;
            let urow = us.forward(up)?;
            Some((us, urow))
        } else {
            None
        };

        let mut rng = SplitMix64::new(cfg.seed);
        let mut guided = if use_cfg {
            vec![0.0_f32; row.len()]
        } else {
            Vec::new()
        };

        let start_step = tokens.len();
        for step in start_step..n_image {
            let logits_row: &[f32] = if let Some((_, ref urow)) = uncond_state {
                let s = cfg.cfg_scale;
                for ((g, &c), &u) in guided.iter_mut().zip(row.iter()).zip(urow.iter()) {
                    *g = u + s * (c - u);
                }
                &guided
            } else {
                &row
            };
            let codeword = sample_from_logits(logits_row, cfg, &mut rng);
            tokens.push(codeword);
            if step + 1 < n_image {
                let next_id = self.image_token_to_id(codeword);
                row = session.forward(&[next_id])?;
                if let Some((ref mut us, ref mut urow)) = uncond_state {
                    *urow = us.forward(&[next_id])?;
                }
            }
        }
        Ok(tokens)
    }
}

/// GPU-resident KV-cached autoregressive decode session on NVIDIA CUDA or AMD HIP.
pub struct CudaHipDecodeSession<'a> {
    model: &'a CudaHipImageTransformer,
    len: usize,
    image_next: Option<usize>,
    pinned_prefix: Option<usize>,
    rope_state: RopeState,
    /// Per-layer `(k_cache, v_cache)` each pre-allocated as `[num_heads, max_seq_len, head_dim]`.
    layers: Vec<(ComputeBuffer, ComputeBuffer)>,
}

impl CudaHipDecodeSession<'_> {
    /// Number of tokens currently stored in the KV cache.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no tokens have been fed into this session yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reset the session cursor to 0 without reallocating device KV buffers.
    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
        self.image_next = None;
        self.pinned_prefix = None;
        self.rope_state = RopeState::default();
    }

    /// Append `ids` (prefill batch, single decode token, or arbitrary consecutive chunk)
    /// into the GPU KV cache and return the final position's image-vocabulary FP32 logits.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        let cfg = &self.model.config;
        let n = ids.len();
        let end = self
            .len
            .checked_add(n)
            .ok_or_else(|| GpuError::InvalidArgument("sequence length overflow".into()))?;
        if n == 0
            || end > cfg.max_seq_len()
            || ids.iter().any(|&id| id as usize >= cfg.unified_vocab_size())
        {
            return Err(GpuError::InvalidArgument(
                "invalid decode chunk: empty, out-of-range ID, or context exceeded".into(),
            ));
        }

        // Validate position & 2D RoPE metadata upfront so errors never mutate session state.
        let (positions, image_next) = cfg
            .position_indices(ids, self.len, self.image_next)
            .map_err(map_img_err)?;
        let (rope_cs_gpu, next_rope_state) = if cfg.use_rope_2d {
            let (coords, st) = cfg
                .rope_2d_coords(ids, self.len, self.rope_state)
                .map_err(map_img_err)?;
            let (cos, sin) = cfg.rope_2d_cos_sin(&coords).map_err(map_img_err)?;
            let packed = pack_rope_2d_cos_sin(&cos, &sin, n, cfg.head_dim());
            (Some(self.model.dev.upload_f32(&packed)?), st)
        } else {
            (None, self.rope_state)
        };

        let next_pinned_prefix = self.pinned_prefix.or_else(|| {
            ids.iter()
                .position(|&id| id == cfg.sep_image_token)
                .map(|pos| self.len + pos + 1)
        });
        let eff_pinned = next_pinned_prefix.unwrap_or(end);

        let dev = &self.model.dev;
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let v = cfg.vocab_image;
        let max_seq = cfg.max_seq_len();
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let use_tropical = cfg.tropical_attn_topk > 0 && end > cfg.tropical_attn_topk;

        let x = self.model.embed_tokens_gpu(ids, &positions)?;
        let xn1_buf = dev.alloc(n * d * 2)?;
        let qh_buf = if n > 1 { Some(dev.alloc(h * n * dh * 2)?) } else { None };
        let kh_buf = if n > 1 { Some(dev.alloc(h * n * dh * 2)?) } else { None };
        let vh_buf = if n > 1 { Some(dev.alloc(h * n * dh * 2)?) } else { None };
        let ctx_buf = if n > 1 { Some(dev.alloc(n * d * 2)?) } else { None };

        for (blk, (k_cache, v_cache)) in self.model.blocks.iter().zip(&mut self.layers) {
            dev.rms_norm_bf16(&x, Some(&blk.norm_attn), &xn1_buf, n, d, cfg.rms_norm_eps)?;
            let xn1_wy = match &blk.attn_wy {
                Some(wy) => Some(wy.apply_inverse(dev, &xn1_buf, n, d)?),
                None => None,
            };
            let xn1_ref = xn1_wy.as_ref().unwrap_or(&xn1_buf);

            let q = blk.q_proj.forward(dev, xn1_ref, n)?;
            let k = blk.k_proj.forward(dev, xn1_ref, n)?;
            let v_t = blk.v_proj.forward(dev, xn1_ref, n)?;

            if let Some(ref cs) = rope_cs_gpu {
                dev.rope_2d_pairs_bf16(&q, cs, n, h, dh, 0)?;
                dev.rope_2d_pairs_bf16(&k, cs, n, h, dh, 0)?;
            }

            let (qh, kh, vh) = if n == 1 {
                (&q, &k, &v_t)
            } else {
                let qh_b = qh_buf.as_ref().unwrap();
                let kh_b = kh_buf.as_ref().unwrap();
                let vh_b = vh_buf.as_ref().unwrap();
                dev.permute_lh_to_hl_bf16(&q, qh_b, n, h, dh)?;
                dev.permute_lh_to_hl_bf16(&k, kh_b, n, h, dh)?;
                dev.permute_lh_to_hl_bf16(&v_t, vh_b, n, h, dh)?;
                (qh_b, kh_b, vh_b)
            };

            dev.kv_cache_append_bf16(kh, k_cache, h, n, max_seq, self.len, dh)?;
            dev.kv_cache_append_bf16(vh, v_cache, h, n, max_seq, self.len, dh)?;

            let oh = if use_tropical {
                cuda_hip_tropical_causal_attention(
                    dev,
                    qh,
                    k_cache,
                    v_cache,
                    h,
                    n,
                    self.len,
                    max_seq,
                    dh,
                    scale,
                    cfg.tropical_attn_topk,
                    eff_pinned,
                )?
            } else {
                // `k_cache`/`v_cache` have head stride `max_seq * dh`. With
                // `AttentionMaskMode::Causal` and `causal_offset = self.len`, query `lq`
                // attends strictly to `0..(self.len + lq + 1)` without touching unused slots!
                let oh_out = dev.alloc(h * n * dh * 2)?;
                dev.flash_attention_gqa_bf16(
                    qh,
                    k_cache,
                    v_cache,
                    &oh_out,
                    n,
                    max_seq,
                    h,
                    h,
                    dh,
                    scale,
                    AttentionMaskMode::Causal as u32,
                    self.len,
                )?;
                oh_out
            };

            let ctx = if n == 1 {
                &oh
            } else {
                let c = ctx_buf.as_ref().unwrap();
                dev.permute_hl_to_lh_bf16(&oh, c, n, h, dh)?;
                c
            };
            self.model.post_attn_and_mlp(blk, &x, ctx, n)?;
        }

        // Only project the final token through final_norm + lm_head.
        let last = if n == 1 {
            x
        } else {
            let row = dev.alloc(d * 2)?;
            dev.copy_d2d(&row, 0, &x, (n - 1) * d * 2, d * 2)?;
            row
        };
        dev.rms_norm_bf16(&last, Some(&self.model.final_norm), &last, 1, d, cfg.rms_norm_eps)?;
        let logits = self.model.lm_head.forward(dev, &last, 1)?;
        let out = dev.download_bf16_as_f32(&logits, v)?;

        self.len = end;
        self.image_next = image_next;
        self.pinned_prefix = next_pinned_prefix;
        self.rope_state = next_rope_state;
        Ok(out)
    }
}

// ============================================================================
// Part B: `CudaHipFlowTransformer` (Rectified-Flow DiT on CUDA & HIP)
// ============================================================================

enum CudaHipFlowMlp {
    SwiGlu {
        gu: CudaHipLinear,
        down: CudaHipLinear,
    },
    Etf(CudaHipEtfMlp),
    Symplectic(CudaHipSymplecticStack),
    PortHamiltonian(PortHamiltonianStack),
}

struct CudaHipFlowBlock {
    adaln_bias: ComputeBuffer,
    attn_wy: Option<CudaHipCompactWy>,
    qkv_proj: CudaHipLinear,
    q_norm: ComputeBuffer,
    k_norm: ComputeBuffer,
    o_proj: CudaHipOProj,
    cayley_rotor: Option<CudaHipCayleyRotor>,
    mlp: CudaHipFlowMlp,
}

impl CudaHipFlowBlock {
    fn from_block(dev: &ComputeDevice, blk: &FlowBlock) -> Result<Self, GpuError> {
        let attn_wy = match &blk.attn_wy {
            Some(wy) => CudaHipCompactWy::from_wy(dev, wy)?,
            None => None,
        };
        let o_proj = if let Some(ref ldr) = blk.o_proj_ldr {
            CudaHipOProj::Ldr(CudaHipLdrOp::from_ldr(dev, ldr)?)
        } else {
            CudaHipOProj::Dense(CudaHipLinear::from_flow_linear(dev, &blk.o_proj)?)
        };
        let cayley_rotor = match &blk.cayley_rotor {
            Some(r) => CudaHipCayleyRotor::from_rotor(dev, r)?,
            None => None,
        };
        let mlp = if let Some(ref etf) = blk.etf_mlp {
            CudaHipFlowMlp::Etf(CudaHipEtfMlp::from_etf(dev, etf)?)
        } else if let Some(ref symp) = blk.symplectic {
            CudaHipFlowMlp::Symplectic(CudaHipSymplecticStack::from_stack(dev, symp)?)
        } else if let Some(ref ph) = blk.ph_mlp {
            CudaHipFlowMlp::PortHamiltonian(ph.clone())
        } else {
            CudaHipFlowMlp::SwiGlu {
                gu: CudaHipLinear::from_flow_linear(dev, &blk.mlp_gu)?,
                down: CudaHipLinear::from_flow_linear(dev, &blk.mlp_down)?,
            }
        };

        Ok(Self {
            adaln_bias: dev.upload_f32_as_bf16(&blk.adaln_bias)?,
            attn_wy,
            qkv_proj: CudaHipLinear::from_flow_linear(dev, &blk.qkv_proj)?,
            q_norm: dev.upload_f32_as_bf16(&blk.q_norm.gamma)?,
            k_norm: dev.upload_f32_as_bf16(&blk.k_norm.gamma)?,
            o_proj,
            cayley_rotor,
            mlp,
        })
    }
}

/// Reusable per-batch scratch buffers for `batch > 1` AdaLN modulation, gated residual add,
/// and LH <-> HL head layout permutations.
struct FlowBatchScratch {
    shift_b: ComputeBuffer,
    scale_b: ComputeBuffer,
    gate_b: ComputeBuffer,
    u_b: Option<ComputeBuffer>,
    out_b: Option<ComputeBuffer>,
    res_b: Option<ComputeBuffer>,
    br_b: Option<ComputeBuffer>,
    perm_lh: Option<ComputeBuffer>,
    perm_hl: Option<ComputeBuffer>,
}

impl FlowBatchScratch {
    fn new(dev: &ComputeDevice, batch: usize, max_rows: usize, d: usize) -> Result<Self, GpuError> {
        let shift_b = dev.alloc(d * 2)?;
        let scale_b = dev.alloc(d * 2)?;
        let gate_b = dev.alloc(d * 2)?;
        if batch <= 1 {
            Ok(Self {
                shift_b,
                scale_b,
                gate_b,
                u_b: None,
                out_b: None,
                res_b: None,
                br_b: None,
                perm_lh: None,
                perm_hl: None,
            })
        } else {
            let slice_bytes = max_rows * d * 2;
            Ok(Self {
                shift_b,
                scale_b,
                gate_b,
                u_b: Some(dev.alloc(slice_bytes)?),
                out_b: Some(dev.alloc(slice_bytes)?),
                res_b: Some(dev.alloc(slice_bytes)?),
                br_b: Some(dev.alloc(slice_bytes)?),
                perm_lh: Some(dev.alloc(slice_bytes)?),
                perm_hl: Some(dev.alloc(slice_bytes)?),
            })
        }
    }

    /// Batched AdaLN modulation: `out[b, r, c] = u[b, r, c] * (1 + scale[b, c]) + shift[b, c]`.
    #[allow(clippy::too_many_arguments)]
    fn modulate(
        &self,
        dev: &ComputeDevice,
        u: &ComputeBuffer,
        mod_buf: &ComputeBuffer,
        mod_stride: usize,
        shift_col: usize,
        scale_col: usize,
        out: &ComputeBuffer,
        batch: usize,
        rows_per_batch: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if batch == 1 {
            dev.copy_d2d(&self.shift_b, 0, mod_buf, shift_col * 2, d * 2)?;
            dev.copy_d2d(&self.scale_b, 0, mod_buf, scale_col * 2, d * 2)?;
            return dev.modulate_rows_bf16(
                u,
                Some(&self.shift_b),
                Some(&self.scale_b),
                out,
                rows_per_batch,
                d,
                true,
            );
        }
        let u_b = self.u_b.as_ref().expect("batch > 1 u_b");
        let out_b = self.out_b.as_ref().expect("batch > 1 out_b");
        let row_bytes = rows_per_batch * d * 2;
        for b in 0..batch {
            let m_off = b * mod_stride;
            dev.copy_d2d(&self.shift_b, 0, mod_buf, (m_off + shift_col) * 2, d * 2)?;
            dev.copy_d2d(&self.scale_b, 0, mod_buf, (m_off + scale_col) * 2, d * 2)?;
            dev.copy_d2d(u_b, 0, u, b * row_bytes, row_bytes)?;
            dev.modulate_rows_bf16(
                u_b,
                Some(&self.shift_b),
                Some(&self.scale_b),
                out_b,
                rows_per_batch,
                d,
                true,
            )?;
            dev.copy_d2d(out, b * row_bytes, out_b, 0, row_bytes)?;
        }
        Ok(())
    }

    /// Batched gated residual add: `residual[b, r, c] += branch[b, r, c] * gate[b, c]`.
    #[allow(clippy::too_many_arguments)]
    fn gate_add(
        &self,
        dev: &ComputeDevice,
        residual: &ComputeBuffer,
        branch: &ComputeBuffer,
        mod_buf: &ComputeBuffer,
        mod_stride: usize,
        gate_col: usize,
        batch: usize,
        rows_per_batch: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if batch == 1 {
            dev.copy_d2d(&self.gate_b, 0, mod_buf, gate_col * 2, d * 2)?;
            return dev.gate_rows_add_bf16(residual, branch, &self.gate_b, rows_per_batch, d, true);
        }
        let res_b = self.res_b.as_ref().expect("batch > 1 res_b");
        let br_b = self.br_b.as_ref().expect("batch > 1 br_b");
        let row_bytes = rows_per_batch * d * 2;
        for b in 0..batch {
            let m_off = b * mod_stride;
            dev.copy_d2d(&self.gate_b, 0, mod_buf, (m_off + gate_col) * 2, d * 2)?;
            dev.copy_d2d(res_b, 0, residual, b * row_bytes, row_bytes)?;
            dev.copy_d2d(br_b, 0, branch, b * row_bytes, row_bytes)?;
            dev.gate_rows_add_bf16(res_b, br_b, &self.gate_b, rows_per_batch, d, true)?;
            dev.copy_d2d(residual, b * row_bytes, res_b, 0, row_bytes)?;
        }
        Ok(())
    }

    /// Permute batched LH `[batch, s, h, dh]` -> head-major `[batch * h, s, dh]`.
    #[allow(clippy::too_many_arguments)]
    fn permute_batched_lh_to_hl(
        &self,
        dev: &ComputeDevice,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        batch: usize,
        s: usize,
        h: usize,
        dh: usize,
    ) -> Result<(), GpuError> {
        if batch == 1 {
            return dev.permute_lh_to_hl_bf16(src, dst, s, h, dh);
        }
        let tmp_lh = self.perm_lh.as_ref().expect("batch > 1 perm_lh");
        let tmp_hl = self.perm_hl.as_ref().expect("batch > 1 perm_hl");
        let slice_bytes = s * h * dh * 2;
        for b in 0..batch {
            dev.copy_d2d(tmp_lh, 0, src, b * slice_bytes, slice_bytes)?;
            dev.permute_lh_to_hl_bf16(tmp_lh, tmp_hl, s, h, dh)?;
            dev.copy_d2d(dst, b * slice_bytes, tmp_hl, 0, slice_bytes)?;
        }
        Ok(())
    }

    /// Permute batched head-major `[batch * h, s, dh]` -> LH `[batch, s, h, dh]`.
    #[allow(clippy::too_many_arguments)]
    fn permute_batched_hl_to_lh(
        &self,
        dev: &ComputeDevice,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        batch: usize,
        s: usize,
        h: usize,
        dh: usize,
    ) -> Result<(), GpuError> {
        if batch == 1 {
            return dev.permute_hl_to_lh_bf16(src, dst, s, h, dh);
        }
        let tmp_lh = self.perm_lh.as_ref().expect("batch > 1 perm_lh");
        let tmp_hl = self.perm_hl.as_ref().expect("batch > 1 perm_hl");
        let slice_bytes = s * h * dh * 2;
        for b in 0..batch {
            dev.copy_d2d(tmp_hl, 0, src, b * slice_bytes, slice_bytes)?;
            dev.permute_hl_to_lh_bf16(tmp_hl, tmp_lh, s, h, dh)?;
            dev.copy_d2d(dst, b * slice_bytes, tmp_lh, 0, slice_bytes)?;
        }
        Ok(())
    }
}

/// GPU-resident NVIDIA CUDA / AMD HIP runner for [`FlowImageTransformer`]
/// (Rectified-Flow DiT/Flux with PixArt-α AdaLN-Single, QK-Norm, Flux 2D RoPE,
/// bidirectional FlashAttention / Tropical attention, all 5 exotic block types,
/// and Euler/Heun ODE sampling with batched `B = 2` CFG).
pub struct CudaHipFlowTransformer {
    pub config: FlowConfig,
    dev: Arc<ComputeDevice>,
    patch_in: CudaHipLinear,
    ref_type_embed: ComputeBuffer,
    text_in: CudaHipLinear,
    text_in_norm: ComputeBuffer,
    null_text_embed: ComputeBuffer,
    pooled_in: CudaHipLinear,
    null_pooled_embed: ComputeBuffer,
    t_mlp1: CudaHipLinear,
    t_mlp2: CudaHipLinear,
    shared_adaln: CudaHipLinear,
    blocks: Vec<CudaHipFlowBlock>,
    final_adaln: CudaHipLinear,
    patch_out: CudaHipLinear,
}

impl CudaHipFlowTransformer {
    /// Upload a [`FlowImageTransformer`] onto an NVIDIA CUDA or AMD HIP [`ComputeDevice`].
    pub fn from_model(
        dev: Arc<ComputeDevice>,
        model: &FlowImageTransformer,
    ) -> Result<Self, GpuError> {
        model.config.validate().map_err(map_img_err)?;
        let patch_in = CudaHipLinear::from_flow_linear(&dev, &model.patch_in)?;
        let ref_type_embed = dev.upload_f32_as_bf16(&model.ref_type_embed)?;
        let text_in = CudaHipLinear::from_flow_linear(&dev, &model.text_in)?;
        let text_in_norm = dev.upload_f32_as_bf16(&model.text_in_norm.gamma)?;
        let null_text_embed = dev.upload_f32_as_bf16(&model.null_text_embed)?;
        let pooled_in = CudaHipLinear::from_flow_linear(&dev, &model.pooled_in)?;
        let null_pooled_embed = dev.upload_f32_as_bf16(&model.null_pooled_embed)?;
        let t_mlp1 = CudaHipLinear::from_flow_linear(&dev, &model.t_mlp1)?;
        let t_mlp2 = CudaHipLinear::from_flow_linear(&dev, &model.t_mlp2)?;
        let shared_adaln = CudaHipLinear::from_flow_linear(&dev, &model.shared_adaln)?;
        let mut blocks = Vec::with_capacity(model.blocks.len());
        for blk in &model.blocks {
            blocks.push(CudaHipFlowBlock::from_block(&dev, blk)?);
        }
        let final_adaln = CudaHipLinear::from_flow_linear(&dev, &model.final_adaln)?;
        let patch_out = CudaHipLinear::from_flow_linear(&dev, &model.patch_out)?;

        Ok(Self {
            config: model.config.clone(),
            dev,
            patch_in,
            ref_type_embed,
            text_in,
            text_in_norm,
            null_text_embed,
            pooled_in,
            null_pooled_embed,
            t_mlp1,
            t_mlp2,
            shared_adaln,
            blocks,
            final_adaln,
            patch_out,
        })
    }

    /// Borrow the underlying CUDA/HIP [`ComputeDevice`].
    #[inline]
    pub fn device(&self) -> &Arc<ComputeDevice> {
        &self.dev
    }

    /// Batched forward pass on CUDA/HIP GPU predicting velocities `v_pred [batch * N_img, patch_dim]`.
    ///
    /// - `noisy_latents`: `[batch * N_img, patch_dim]` patchified noisy latents
    /// - `timesteps`: `[batch]` values in `[0.0, 1.0]`
    /// - `text_embeds`: `[batch * l_text, text_dim]` (`l_text` inferred from length)
    /// - `pooled_embeds`: `[batch, text_dim]`
    /// - `drop_mask`: `[batch]` CFG dropout flags (`true` substitutes learned nulls)
    /// - `ref_latents`: optional `[batch * N_img, patch_dim]` patchified reference image latents
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        noisy_latents: &[f32],
        timesteps: &[f32],
        text_embeds: &[f32],
        pooled_embeds: &[f32],
        drop_mask: &[bool],
        ref_latents: Option<&[f32]>,
        batch: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let cfg = &self.config;
        if batch == 0 {
            return Err(GpuError::InvalidArgument("batch size must be > 0".into()));
        }
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let pd = cfg.patch_dim();
        let n_img = cfg.num_image_tokens();
        let td = cfg.text_dim;

        let batch_td = batch * td;
        if batch_td == 0 || text_embeds.len() % batch_td != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "text_embeds len {} must be divisible by batch * text_dim ({batch_td})",
                text_embeds.len()
            )));
        }
        let l_text = text_embeds.len() / batch_td;
        if l_text == 0 || l_text > cfg.max_text_tokens {
            return Err(GpuError::InvalidArgument(format!(
                "inferred l_text {l_text} outside 1..={}",
                cfg.max_text_tokens
            )));
        }
        let check_len = |got: usize, exp: usize, name: &str| -> Result<(), GpuError> {
            if got != exp {
                return Err(GpuError::InvalidArgument(format!(
                    "{name}: expected {exp} elements, got {got}"
                )));
            }
            Ok(())
        };
        check_len(noisy_latents.len(), batch * n_img * pd, "noisy_latents")?;
        check_len(timesteps.len(), batch, "timesteps")?;
        check_len(pooled_embeds.len(), batch * td, "pooled_embeds")?;
        check_len(drop_mask.len(), batch, "drop_mask")?;
        if let Some(r) = ref_latents {
            check_len(r.len(), batch * n_img * pd, "ref_latents")?;
        }

        let dev = &self.dev;
        let has_ref = ref_latents.is_some();
        let l_ref = if has_ref { n_img } else { 0 };
        let s = l_text + l_ref + n_img;
        let bs = batch * s;
        let bh_total = batch * h;
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let use_tropical = cfg.tropical_attn_topk > 0 && s > cfg.tropical_attn_topk;

        // 1. Conditioning vector c = t_mlp(t) + pooled_in(pooled) (or null_pooled_embed).
        let t_freq = sinusoidal_timesteps(timesteps, cfg.time_embed_dim);
        let t_freq_gpu = dev.upload_f32_as_bf16(&t_freq)?;
        let t_h1 = self.t_mlp1.forward(dev, &t_freq_gpu, batch)?;
        dev.silu_bf16(&t_h1, batch * d)?;
        let c = self.t_mlp2.forward(dev, &t_h1, batch)?;

        let pooled_gpu = dev.upload_f32_as_bf16(pooled_embeds)?;
        let pooled_proj = self.pooled_in.forward(dev, &pooled_gpu, batch)?;
        for (b, &dropped) in drop_mask.iter().enumerate() {
            if dropped {
                dev.copy_d2d(&pooled_proj, b * d * 2, &self.null_pooled_embed, 0, d * 2)?;
            }
        }
        dev.eadd_bf16(&c, &pooled_proj, batch * d)?;
        dev.silu_bf16(&c, batch * d)?;

        let mod_shared = self.shared_adaln.forward(dev, &c, batch)?;
        let final_mod = self.final_adaln.forward(dev, &c, batch)?;

        // 2. Build joint token sequence x [batch * s, d] = [text(L_t), ref(L_ref), target(N_img)].
        let text_gpu = dev.upload_f32_as_bf16(text_embeds)?;
        let text_proj = self.text_in.forward(dev, &text_gpu, batch * l_text)?;
        dev.rms_norm_bf16(
            &text_proj,
            Some(&self.text_in_norm),
            &text_proj,
            batch * l_text,
            d,
            cfg.rms_norm_eps,
        )?;

        let tgt_gpu = dev.upload_f32_as_bf16(noisy_latents)?;
        let tgt_emb = self.patch_in.forward(dev, &tgt_gpu, batch * n_img)?;

        let ref_emb = if let Some(ref_p) = ref_latents {
            let ref_gpu = dev.upload_f32_as_bf16(ref_p)?;
            let rb = self.patch_in.forward(dev, &ref_gpu, batch * n_img)?;
            dev.add_bias_rows_bf16(&rb, &self.ref_type_embed, batch * n_img, d)?;
            Some(rb)
        } else {
            None
        };

        let null_text_tiled = if drop_mask.iter().any(|&d_flag| d_flag) {
            let nb = dev.alloc(l_text * d * 2)?;
            dev.memset_zero(&nb, l_text * d * 2)?;
            dev.add_bias_rows_bf16(&nb, &self.null_text_embed, l_text, d)?;
            Some(nb)
        } else {
            None
        };

        let x = dev.alloc(bs * d * 2)?;
        for (b, &dropped) in drop_mask.iter().enumerate() {
            let x_b_off = b * s * d * 2;
            if dropped {
                let nb = null_text_tiled.as_ref().expect("null_text_tiled created");
                dev.copy_d2d(&x, x_b_off, nb, 0, l_text * d * 2)?;
            } else {
                dev.copy_d2d(&x, x_b_off, &text_proj, b * l_text * d * 2, l_text * d * 2)?;
            }
            if let Some(ref rb) = ref_emb {
                dev.copy_d2d(
                    &x,
                    x_b_off + l_text * d * 2,
                    rb,
                    b * n_img * d * 2,
                    n_img * d * 2,
                )?;
            }
            dev.copy_d2d(
                &x,
                x_b_off + (l_text + l_ref) * d * 2,
                &tgt_emb,
                b * n_img * d * 2,
                n_img * d * 2,
            )?;
        }

        // 3. Flux 2D RoPE packed (cos, sin) table tiled across batch [batch * s, dh].
        let (rope_cos, rope_sin) = cfg.rope_2d_cos_sin(l_text, has_ref);
        let packed_one = pack_rope_2d_cos_sin(&rope_cos, &rope_sin, s, dh);
        let rope_cs_gpu = if batch == 1 {
            dev.upload_f32(&packed_one)?
        } else {
            let mut tiled = Vec::with_capacity(batch * packed_one.len());
            for _ in 0..batch {
                tiled.extend_from_slice(&packed_one);
            }
            dev.upload_f32(&tiled)?
        };

        // 4. Bidirectional DiT/Flux blocks.
        let scratch = FlowBatchScratch::new(dev, batch, s, d)?;
        let u_buf = dev.alloc(bs * d * 2)?;
        let h_buf = dev.alloc(bs * d * 2)?;
        let q_lh = dev.alloc(bs * d * 2)?;
        let k_lh = dev.alloc(bs * d * 2)?;
        let v_lh = dev.alloc(bs * d * 2)?;
        let qh = dev.alloc(bh_total * s * dh * 2)?;
        let kh = dev.alloc(bh_total * s * dh * 2)?;
        let vh = dev.alloc(bh_total * s * dh * 2)?;
        let oh = dev.alloc(bh_total * s * dh * 2)?;
        let attn_pre_o = dev.alloc(bs * d * 2)?;

        for blk in &self.blocks {
            let mod_l = dev.clone_buffer(&mod_shared)?;
            dev.add_bias_rows_bf16(&mod_l, &blk.adaln_bias, batch, 6 * d)?;

            // ---- Attention sub-block ----
            dev.rms_norm_bf16(&x, None, &u_buf, bs, d, cfg.rms_norm_eps)?;
            scratch.modulate(dev, &u_buf, &mod_l, 6 * d, 0, d, &h_buf, batch, s, d)?;

            let h1_wy = match &blk.attn_wy {
                Some(wy) => Some(wy.apply_inverse(dev, &h_buf, bs, d)?),
                None => None,
            };
            let h1_ref = h1_wy.as_ref().unwrap_or(&h_buf);

            let qkv = blk.qkv_proj.forward(dev, h1_ref, bs)?;
            dev.split_3_bf16(&qkv, &q_lh, &k_lh, &v_lh, bs, d, d, d)?;

            // Per-head QK-Norm on contiguous [batch * s * h, dh] views + Flux 2D RoPE (LH).
            dev.rms_norm_bf16(&q_lh, Some(&blk.q_norm), &q_lh, bs * h, dh, cfg.rms_norm_eps)?;
            dev.rms_norm_bf16(&k_lh, Some(&blk.k_norm), &k_lh, bs * h, dh, cfg.rms_norm_eps)?;
            dev.rope_2d_pairs_bf16(&q_lh, &rope_cs_gpu, bs, h, dh, 0)?;
            dev.rope_2d_pairs_bf16(&k_lh, &rope_cs_gpu, bs, h, dh, 0)?;

            scratch.permute_batched_lh_to_hl(dev, &q_lh, &qh, batch, s, h, dh)?;
            scratch.permute_batched_lh_to_hl(dev, &k_lh, &kh, batch, s, h, dh)?;
            scratch.permute_batched_lh_to_hl(dev, &v_lh, &vh, batch, s, h, dh)?;

            if use_tropical {
                let oh_trop = cuda_hip_tropical_bidirectional_attention(
                    dev,
                    &qh,
                    &kh,
                    &vh,
                    bh_total,
                    s,
                    dh,
                    scale,
                    cfg.tropical_attn_topk,
                    l_text,
                )?;
                scratch.permute_batched_hl_to_lh(dev, &oh_trop, &attn_pre_o, batch, s, h, dh)?;
            } else {
                dev.flash_attention_gqa_bf16(
                    &qh,
                    &kh,
                    &vh,
                    &oh,
                    s,
                    s,
                    bh_total,
                    bh_total,
                    dh,
                    scale,
                    AttentionMaskMode::None as u32,
                    0,
                )?;
                scratch.permute_batched_hl_to_lh(dev, &oh, &attn_pre_o, batch, s, h, dh)?;
            }

            let mut o_out = blk.o_proj.apply(dev, &attn_pre_o, bs)?;
            if let Some(ref rotor) = blk.cayley_rotor {
                o_out = rotor.apply(dev, &o_out, bs)?;
            }
            scratch.gate_add(dev, &x, &o_out, &mod_l, 6 * d, 2 * d, batch, s, d)?;

            // ---- MLP sub-block ----
            dev.rms_norm_bf16(&x, None, &u_buf, bs, d, cfg.rms_norm_eps)?;
            scratch.modulate(dev, &u_buf, &mod_l, 6 * d, 3 * d, 4 * d, &h_buf, batch, s, d)?;

            let mlp_out = match &blk.mlp {
                CudaHipFlowMlp::SwiGlu { gu, down } => {
                    let gu_out = gu.forward(dev, &h_buf, bs)?;
                    let sw = dev.alloc(bs * m * 2)?;
                    dev.swiglu_split_bf16(&gu_out, &sw, bs, m)?;
                    down.forward(dev, &sw, bs)?
                }
                CudaHipFlowMlp::Etf(etf) => etf.apply(dev, &h_buf, bs)?,
                CudaHipFlowMlp::Symplectic(symp) => symp.apply(dev, &h_buf, bs)?,
                CudaHipFlowMlp::PortHamiltonian(ph) => {
                    let h_cpu = dev.download_bf16_as_f32(&h_buf, bs * d)?;
                    let (out_cpu, _) = ph.forward_batch(&h_cpu, None, bs);
                    dev.upload_f32_as_bf16(&out_cpu)?
                }
            };
            scratch.gate_add(dev, &x, &mlp_out, &mod_l, 6 * d, 5 * d, batch, s, d)?;
        }

        // 5. Final AdaLN + velocity projection on target image tokens ONLY.
        let x_final_img = dev.alloc(batch * n_img * d * 2)?;
        for b in 0..batch {
            dev.copy_d2d(
                &x_final_img,
                b * n_img * d * 2,
                &x,
                (b * s + l_text + l_ref) * d * 2,
                n_img * d * 2,
            )?;
        }
        let u_final = dev.alloc(batch * n_img * d * 2)?;
        let h_final = dev.alloc(batch * n_img * d * 2)?;
        dev.rms_norm_bf16(
            &x_final_img,
            None,
            &u_final,
            batch * n_img,
            d,
            cfg.rms_norm_eps,
        )?;
        scratch.modulate(dev, &u_final, &final_mod, 2 * d, 0, d, &h_final, batch, n_img, d)?;

        let v_pred_gpu = self.patch_out.forward(dev, &h_final, batch * n_img)?;
        dev.download_bf16_as_f32(&v_pred_gpu, batch * n_img * pd)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_velocity_cfg_gpu(
        &self,
        x_patches: &[f32],
        t: f32,
        text_embeds: &[f32],
        pooled_embeds: &[f32],
        ref_patches: Option<&[f32]>,
        cfg: &FlowSampleConfig,
    ) -> Result<Vec<f32>, GpuError> {
        if cfg.unconditional {
            return self.forward(
                x_patches,
                &[t],
                text_embeds,
                pooled_embeds,
                &[true],
                ref_patches,
                1,
            );
        }
        if (cfg.cfg_scale - 1.0).abs() < 1e-6 {
            return self.forward(
                x_patches,
                &[t],
                text_embeds,
                pooled_embeds,
                &[false],
                ref_patches,
                1,
            );
        }

        // Batched B = 2 CFG evaluation on CUDA/HIP GPU: slot 0 = cond, slot 1 = uncond.
        let n = x_patches.len();
        let mut x2 = Vec::with_capacity(2 * n);
        x2.extend_from_slice(x_patches);
        x2.extend_from_slice(x_patches);

        let mut text2 = Vec::with_capacity(2 * text_embeds.len());
        text2.extend_from_slice(text_embeds);
        text2.extend_from_slice(text_embeds);

        let mut pooled2 = Vec::with_capacity(2 * pooled_embeds.len());
        pooled2.extend_from_slice(pooled_embeds);
        pooled2.extend_from_slice(pooled_embeds);

        let ref2 = ref_patches.map(|rp| {
            let mut buf = Vec::with_capacity(2 * rp.len());
            buf.extend_from_slice(rp);
            buf.extend_from_slice(rp);
            buf
        });

        let v_both = self.forward(
            &x2,
            &[t, t],
            &text2,
            &pooled2,
            &[false, true],
            ref2.as_deref(),
            2,
        )?;

        let (v_cond, v_uncond) = v_both.split_at(n);
        let s = cfg.cfg_scale;
        let mut v_out = vec![0.0_f32; n];
        for i in 0..n {
            v_out[i] = v_uncond[i] + s * (v_cond[i] - v_uncond[i]);
        }
        Ok(v_out)
    }

    /// Sample continuous NCHW latents `[C, H, W]` on CUDA/HIP GPU using Euler or 2nd-order
    /// Heun ODE integration with native batched `B = 2` Classifier-Free Guidance.
    ///
    /// - `text_embeds`: `[l_text, text_dim]`
    /// - `pooled_embeds`: `[text_dim]`
    /// - `ref_latents`: optional NCHW `[C, H, W]` reference image latent for in-context editing
    pub fn sample_flow_latents_gpu(
        &self,
        text_embeds: &[f32],
        pooled_embeds: &[f32],
        ref_latents: Option<&[f32]>,
        cfg: &FlowSampleConfig,
    ) -> Result<Vec<f32>, GpuError> {
        if cfg.steps == 0 {
            return Err(GpuError::InvalidArgument("sample steps must be > 0".into()));
        }
        let mcfg = &self.config;
        let n_img = mcfg.num_image_tokens();
        let pd = mcfg.patch_dim();

        let ref_patches = match ref_latents {
            Some(r) => Some(patchify_latents(mcfg, r, 1).map_err(map_img_err)?),
            None => None,
        };

        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let mut x = sample_standard_normal(n_img * pd, &mut rng);
        let schedule = flow_time_schedule(cfg.steps, cfg.time_shift);

        for k in 0..cfg.steps {
            let t0 = schedule[k];
            let t1 = schedule[k + 1];
            let dt = t1 - t0;

            let v0 = self.eval_velocity_cfg_gpu(
                &x,
                t0,
                text_embeds,
                pooled_embeds,
                ref_patches.as_deref(),
                cfg,
            )?;

            match cfg.solver {
                OdeSolver::Euler => {
                    for (xi, &vi) in x.iter_mut().zip(v0.iter()) {
                        *xi += dt * vi;
                    }
                }
                OdeSolver::Heun => {
                    let mut x_pred = vec![0.0_f32; x.len()];
                    for i in 0..x.len() {
                        x_pred[i] = x[i] + dt * v0[i];
                    }
                    let v1 = self.eval_velocity_cfg_gpu(
                        &x_pred,
                        t1,
                        text_embeds,
                        pooled_embeds,
                        ref_patches.as_deref(),
                        cfg,
                    )?;
                    let half_dt = 0.5 * dt;
                    for i in 0..x.len() {
                        x[i] += half_dt * (v0[i] + v1[i]);
                    }
                }
            }
        }

        unpatchify_latents(mcfg, &x, 1).map_err(map_img_err)
    }
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Hardware Required)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_row_major};

    #[test]
    fn test_cuda_and_hip_missing_driver_returns_clean_err() {
        #[cfg(feature = "cuda")]
        {
            let res = ComputeDevice::new_cuda(0);
            #[cfg(target_os = "macos")]
            assert!(
                matches!(res, Err(GpuError::LibraryNotFound(_))),
                "expected Err(GpuError::LibraryNotFound(_)) on macOS without CUDA, got {:?}",
                res.err()
            );
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = res {
                assert!(
                    matches!(e, GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }),
                    "unexpected CUDA error variant: {e:?}"
                );
            }
        }

        #[cfg(feature = "hip")]
        {
            let res = ComputeDevice::new_hip(0);
            #[cfg(target_os = "macos")]
            assert!(
                matches!(res, Err(GpuError::LibraryNotFound(_))),
                "expected Err(GpuError::LibraryNotFound(_)) on macOS without HIP, got {:?}",
                res.err()
            );
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = res {
                assert!(
                    matches!(e, GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }),
                    "unexpected HIP error variant: {e:?}"
                );
            }
        }
    }

    #[test]
    fn test_precompute_cayley_woodbury_local_matches_cpu_rotor() {
        let rotor = NonAbelianCayleyRotor::new(32, 4, 0xCAFE_BEEF);
        let (w, m_inv) = precompute_cayley_woodbury_local(&rotor);
        let batch = 5;
        let d = 32;
        let k2 = 8;
        let x: Vec<f32> = (0..batch * d)
            .map(|i| ((i as f32) * 0.41).sin() * 1.25)
            .collect();

        let mut want = vec![0.0_f32; batch * d];
        rotor.forward(&x, batch, &mut want);

        // Emulate ComputeDevice::cayley_rotor_apply_bf16: P = X W, T = P M_inv^T, Out = X - 2 T W^T.
        let mut p = vec![0.0_f32; batch * k2];
        sgemm_row_major(batch, k2, d, 1.0, &x, d, &w, k2, 0.0, &mut p, k2);
        let mut t = vec![0.0_f32; batch * k2];
        sgemm_a_btrans(batch, k2, k2, &p, &m_inv, &mut t);
        let mut delta = vec![0.0_f32; batch * d];
        sgemm_a_btrans(batch, d, k2, &t, &w, &mut delta);
        let got: Vec<f32> = x
            .iter()
            .zip(delta.iter())
            .map(|(&xi, &di)| xi - 2.0 * di)
            .collect();

        let max_err = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "local Cayley Woodbury precompute mismatch: max_err={max_err}"
        );
    }

    #[test]
    fn test_pack_rope_2d_cos_sin_matches_flow_and_image_configs() {
        let fcfg = FlowConfig::pilot();
        let (cos, sin) = fcfg.rope_2d_cos_sin(4, false);
        let s = 4 + fcfg.num_image_tokens();
        let dh = fcfg.head_dim();
        let packed = pack_rope_2d_cos_sin(&cos, &sin, s, dh);
        assert_eq!(packed.len(), s * dh);
        for t in 0..s {
            for k in 0..(dh / 2) {
                assert_eq!(packed[t * dh + 2 * k], cos[t * dh + 2 * k]);
                assert_eq!(packed[t * dh + 2 * k + 1], sin[t * dh + 2 * k]);
            }
        }
    }
}
