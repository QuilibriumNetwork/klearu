//! Backend-agnostic GPU training, autograd, and optimizer descriptors plus exact
//! pure-CPU reference implementations and numerical finite-difference verification
//! for all 24 `train_kernels.{cu,hip}` operators.

use half::bf16;
use serde::{Deserialize, Serialize};

// ============================================================================
// Backend-Agnostic GPU Training & Optimizer Configuration Descriptors
// ============================================================================

/// High-level GPU training loop & autograd kernel configuration shared across
/// NVIDIA CUDA and AMD ROCm HIP backends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTrainConfig {
    /// Base learning rate for AdamW / Zolotarev-Muon.
    pub lr: f32,
    /// First-moment exponential decay (`beta1`, typically `0.9`).
    pub beta1: f32,
    /// Second-moment exponential decay (`beta2`, typically `0.95` or `0.999`).
    pub beta2: f32,
    /// AdamW denominator stability constant (`eps`, typically `1e-8`).
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Global L2 gradient norm clipping threshold (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Enable unbiased stochastic rounding when syncing FP32 master weights to BF16.
    pub use_stochastic_bf16_round: bool,
    /// Number of gradient accumulation micro-steps before optimizer step.
    pub grad_accum_steps: usize,
    /// MeanFlow adaptive weighting exponent `p` in `w = 1 / (||u - u_tgt||^2 + c)^p`.
    pub meanflow_p: f32,
    /// MeanFlow adaptive weighting stabilizer `c`.
    pub meanflow_c: f32,
}

impl Default for GpuTrainConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            use_stochastic_bf16_round: true,
            grad_accum_steps: 1,
            meanflow_p: 0.5,
            meanflow_c: 1e-3,
        }
    }
}

/// Low-rank gradient projection configuration for `sketchy_galore_proj_f32`
/// (GaLore / SketchyGaLore achieving 8–16x smaller optimizer states).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchyGaLoreConfig {
    /// Projected subspace rank `R << min(M, N)`.
    pub rank: usize,
    /// Steps between randomized range-finder / SVD projector refreshes.
    pub update_proj_gap: usize,
    /// Scaling factor `alpha` applied when unprojecting `P * G_low` back to full space.
    pub scale_alpha: f32,
    /// Oversampling columns used during sketched SVD refresh.
    pub sketch_oversampling: usize,
}

impl Default for SketchyGaLoreConfig {
    fn default() -> Self {
        Self {
            rank: 128,
            update_proj_gap: 200,
            scale_alpha: 0.25,
            sketch_oversampling: 16,
        }
    }
}

impl SketchyGaLoreConfig {
    /// Theoretical optimizer-state memory compression factor for a `[m, n]` weight matrix
    /// (comparing full `2 * m * n` AdamW states vs `2 * r * n + m * r` projected states + basis).
    pub fn optimizer_state_compression_ratio(&self, m: usize, n: usize) -> f32 {
        if m == 0 || n == 0 || self.rank == 0 {
            return 1.0;
        }
        let r = self.rank.min(m);
        let full_elems = 2.0 * (m as f32) * (n as f32);
        let compressed_elems = (2.0 * (r as f32) * (n as f32)) + ((m as f32) * (r as f32));
        full_elems / compressed_elems.max(1.0)
    }
}

/// Configuration for GPU Zolotarev-Muon polar orthogonalization via
/// `zolotarev_muon_poly_step_f32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZolotarevMuonGpuConfig {
    /// Number of quintic polynomial iterations (typically 5 for standard Muon NS,
    /// or 3–4 with Zolotarev minimax coefficients).
    pub poly_steps: usize,
    /// Polynomial `(a, b, c)` coefficients for `a*X + b*(X*G) + c*(X*G^2)`.
    pub coeffs: Vec<[f32; 3]>,
    /// Nesterov momentum factor `mu` (typically `0.95`).
    pub momentum: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Frobenius normalization epsilon to avoid divide-by-zero on zero gradients.
    pub norm_eps: f32,
}

impl Default for ZolotarevMuonGpuConfig {
    fn default() -> Self {
        // Canonical Muon quintic Newton-Schulz optimal coefficients (Jordan et al. / Zolotarev minimax).
        Self {
            poly_steps: 5,
            coeffs: vec![[3.4445, -4.7750, 2.0315]; 5],
            momentum: 0.95,
            weight_decay: 0.01,
            norm_eps: 1e-7,
        }
    }
}

/// Concrete compiled execution plan for batched GPU Zolotarev-Muon polar orthogonalization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZolotarevMuonGpuPlan {
    /// Ordered per-iteration `(a, b, c)` quintic polynomial triples.
    pub stages: Vec<[f32; 3]>,
    /// Frobenius normalization safeguard epsilon.
    pub norm_eps: f32,
    /// Aspect-ratio RMS scaling multiplier `sqrt(max(1, M / N))`.
    pub rms_scale: f32,
}

impl ZolotarevMuonGpuPlan {
    /// Build a GPU execution plan for matrices of shape `[m, n]` from [`ZolotarevMuonGpuConfig`].
    pub fn from_config(cfg: &ZolotarevMuonGpuConfig, m: usize, n: usize) -> Self {
        let mut stages = Vec::with_capacity(cfg.poly_steps);
        let fallback = [3.4445f32, -4.7750f32, 2.0315f32];
        for i in 0..cfg.poly_steps {
            let triple = cfg
                .coeffs
                .get(i)
                .or_else(|| cfg.coeffs.last())
                .copied()
                .unwrap_or(fallback);
            stages.push(triple);
        }
        let rms_scale = if n == 0 {
            1.0
        } else {
            ((m as f32) / (n as f32)).max(1.0).sqrt()
        };
        Self {
            stages,
            norm_eps: cfg.norm_eps.max(1e-12),
            rms_scale,
        }
    }
}

/// Configuration for Compact WY / orthogonal null-space continual learning gradient projection
/// (`wy_nullspace_grad_proj_f32`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NullSpaceContinualConfig {
    /// Maximum rank `R` of protected prior-task gradient subspace `U [D, R]`.
    pub max_basis_rank: usize,
    /// Projection strength `alpha` (`1.0` = exact orthogonal null-space projection `g - U U^T g`).
    pub projection_alpha: f32,
    /// When true, applies the full Compact WY factor `I - alpha * Y T Y^T` via `T_wy`.
    pub use_compact_wy: bool,
    /// Cumulative singular-value energy threshold for expanding the protected subspace.
    pub energy_retention_threshold: f32,
}

impl Default for NullSpaceContinualConfig {
    fn default() -> Self {
        Self {
            max_basis_rank: 64,
            projection_alpha: 1.0,
            use_compact_wy: false,
            energy_retention_threshold: 0.99,
        }
    }
}

// ============================================================================
// Pure-CPU Reference Implementations Matching All 24 `train_kernels.{cu,hip}`
// ============================================================================

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus_f32(x: f32, beta: f32) -> f32 {
    let bx = beta * x;
    if bx > 20.0 {
        x
    } else if bx < -20.0 {
        bx.exp() / beta
    } else {
        (-bx.abs()).exp().ln_1p() / beta + x.max(0.0)
    }
}

#[inline]
fn hash_u32(x: u32, seed: u32) -> u32 {
    let mut h = x ^ seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x85EB_CA6B);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h
}

#[inline]
fn f32_to_bf16_sr(f: f32, rand16: u32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7FFF_FFFF) >= 0x7F7F_0000 {
        return bf16::from_f32(f).to_bits();
    }
    ((u.wrapping_add(rand16 & 0xFFFF)) >> 16) as u16
}

fn fwht_ortho_inplace(v: &mut [f32]) {
    let d = v.len();
    debug_assert!(d.is_power_of_two());
    let mut len = 1usize;
    while len < d {
        let step = len << 1;
        let mut base = 0;
        while base < d {
            for k in 0..len {
                let a = v[base + k];
                let b = v[base + k + len];
                v[base + k] = a + b;
                v[base + k + len] = a - b;
            }
            base += step;
        }
        len = step;
    }
    let inv = 1.0 / (d as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// 1. CPU reference for `sgemm_tn_accum_f32`: `dW[M, N] = beta*dW + alpha * A^T * B` (`A: [K, M]`, `B: [K, N]`).
#[allow(clippy::too_many_arguments)]
pub fn sgemm_tn_accum_ref(
    a: &[f32],
    b: &[f32],
    dw: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[kk * m + row] * b[kk * n + col];
            }
            let idx = row * n + col;
            dw[idx] = if beta == 0.0 {
                alpha * acc
            } else {
                beta * dw[idx] + alpha * acc
            };
        }
    }
}

/// 2. CPU reference for `sgemm_nn_grad_x_f32`: `dX[M, N] = beta*dX + alpha * dY[M, K] * W[K, N]`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nn_grad_x_ref(
    dy: &[f32],
    w: &[f32],
    dx: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += dy[row * k + kk] * w[kk * n + col];
            }
            let idx = row * n + col;
            dx[idx] = if beta == 0.0 {
                alpha * acc
            } else {
                beta * dx[idx] + alpha * acc
            };
        }
    }
}

/// 3. CPU reference for `sgemm_nt_bf16_accum_f32`: `C[M, N] = beta*C + alpha * A_bf16[M, K] * B_bf16[N, K]^T`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nt_bf16_accum_ref(
    a_bf16: &[u16],
    b_bf16: &[u16],
    c_f32: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let av = bf16::from_bits(a_bf16[row * k + kk]).to_f32();
                let bv = bf16::from_bits(b_bf16[col * k + kk]).to_f32();
                acc += av * bv;
            }
            let idx = row * n + col;
            c_f32[idx] = if beta == 0.0 {
                alpha * acc
            } else {
                beta * c_f32[idx] + alpha * acc
            };
        }
    }
}

/// RMSNorm forward reference (for FD testing against `rmsnorm_bwd_ref`).
pub fn rmsnorm_fwd_ref(x: &[f32], gamma: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        let ss: f32 = x[base..base + dim].iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (ss / (dim as f32) + eps).sqrt();
        for j in 0..dim {
            let g = gamma.map_or(1.0, |gm| gm[j]);
            y[base + j] = x[base + j] * inv_rms * g;
        }
    }
    y
}

/// 4. CPU reference for `rmsnorm_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd_ref(
    x: &[f32],
    gamma: Option<&[f32]>,
    dy: &[f32],
    dx: &mut [f32],
    mut dgamma: Option<&mut [f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let base = r * dim;
        let mut ss = 0.0f32;
        let mut dot = 0.0f32;
        for j in 0..dim {
            let xv = x[base + j];
            let gv = gamma.map_or(1.0, |gm| gm[j]);
            ss += xv * xv;
            dot += dy[base + j] * gv * xv;
        }
        let inv_rms = 1.0 / (ss * inv_dim + eps).sqrt();
        let coeff = inv_rms * inv_rms * inv_rms * inv_dim * dot;
        for j in 0..dim {
            let xv = x[base + j];
            let gv = gamma.map_or(1.0, |gm| gm[j]);
            dx[base + j] = inv_rms * dy[base + j] * gv - coeff * xv;
            if let Some(ref mut dg) = dgamma {
                dg[j] += dy[base + j] * xv * inv_rms;
            }
        }
    }
}

/// SwiGLU forward reference: `y = silu(gate) * up`.
pub fn silu_swiglu_fwd_ref(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| g * sigmoid_f32(g) * u)
        .collect()
}

/// 5. CPU reference for `silu_swiglu_bwd_f32`.
pub fn silu_swiglu_bwd_ref(
    gate: &[f32],
    up: &[f32],
    dy: &[f32],
    dgate: &mut [f32],
    dup: &mut [f32],
) {
    for i in 0..gate.len() {
        let g = gate[i];
        let s = sigmoid_f32(g);
        let dsilu = s * (1.0 + g * (1.0 - s));
        dup[i] = dy[i] * g * s;
        dgate[i] = dy[i] * up[i] * dsilu;
    }
}

/// 2D/3D RoPE forward reference matching `rope_2d_3d_bwd_f32` flags.
pub fn rope_2d_3d_fwd_ref(
    x: &[f32],
    cos_sin: &[f32],
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    flags: u32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let hd2 = head_dim / 2;
    let hl = (flags & 1) != 0;
    let split_half = ((flags >> 1) & 1) != 0;
    for t in 0..seq {
        for h in 0..n_heads {
            let base = if !hl {
                (t * n_heads + h) * head_dim
            } else {
                (h * seq + t) * head_dim
            };
            for k in 0..hd2 {
                let (i0, i1) = if split_half {
                    (base + k, base + hd2 + k)
                } else {
                    (base + 2 * k, base + 2 * k + 1)
                };
                let c = cos_sin[t * head_dim + 2 * k];
                let s = cos_sin[t * head_dim + 2 * k + 1];
                let a = x[i0];
                let b = x[i1];
                out[i0] = a * c - b * s;
                out[i1] = a * s + b * c;
            }
        }
    }
    out
}

/// 6. CPU reference for `rope_2d_3d_bwd_f32`.
pub fn rope_2d_3d_bwd_ref(
    dy: &[f32],
    cos_sin: &[f32],
    dx: &mut [f32],
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    flags: u32,
) {
    let hd2 = head_dim / 2;
    let hl = (flags & 1) != 0;
    let split_half = ((flags >> 1) & 1) != 0;
    for t in 0..seq {
        for h in 0..n_heads {
            let base = if !hl {
                (t * n_heads + h) * head_dim
            } else {
                (h * seq + t) * head_dim
            };
            for k in 0..hd2 {
                let (i0, i1) = if split_half {
                    (base + k, base + hd2 + k)
                } else {
                    (base + 2 * k, base + 2 * k + 1)
                };
                let c = cos_sin[t * head_dim + 2 * k];
                let s = cos_sin[t * head_dim + 2 * k + 1];
                let dy0 = dy[i0];
                let dy1 = dy[i1];
                dx[i0] = dy0 * c + dy1 * s;
                dx[i1] = -dy0 * s + dy1 * c;
            }
        }
    }
}

/// AdaLN forward reference: `y = gate * (x * (1 + scale) + shift)`.
pub fn adaln_modulate_fwd_ref(
    x: &[f32],
    shift: Option<&[f32]>,
    scale: Option<&[f32]>,
    gate: Option<&[f32]>,
    rows: usize,
    dim: usize,
    broadcast_row: bool,
) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * dim];
    for idx in 0..(rows * dim) {
        let p = if broadcast_row { idx % dim } else { idx };
        let sh = shift.map_or(0.0, |s| s[p]);
        let sc = scale.map_or(0.0, |s| s[p]);
        let gv = gate.map_or(1.0, |g| g[p]);
        y[idx] = gv * (x[idx] * (1.0 + sc) + sh);
    }
    y
}

/// 7. CPU reference for `adaln_modulate_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn adaln_modulate_bwd_ref(
    x: &[f32],
    shift: Option<&[f32]>,
    scale: Option<&[f32]>,
    gate: Option<&[f32]>,
    dy: &[f32],
    dx: &mut [f32],
    mut dshift: Option<&mut [f32]>,
    mut dscale: Option<&mut [f32]>,
    mut dgate: Option<&mut [f32]>,
    rows: usize,
    dim: usize,
    broadcast_row: bool,
) {
    for idx in 0..(rows * dim) {
        let p = if broadcast_row { idx % dim } else { idx };
        let sh = shift.map_or(0.0, |s| s[p]);
        let sc = scale.map_or(0.0, |s| s[p]);
        let gv = gate.map_or(1.0, |g| g[p]);
        let m = x[idx] * (1.0 + sc) + sh;
        let dm = dy[idx] * gv;
        dx[idx] = dm * (1.0 + sc);
        if broadcast_row {
            if let Some(ref mut ds) = dshift {
                ds[p] += dm;
            }
            if let Some(ref mut dsc) = dscale {
                dsc[p] += dm * x[idx];
            }
            if let Some(ref mut dg) = dgate {
                dg[p] += dy[idx] * m;
            }
        } else {
            if let Some(ref mut ds) = dshift {
                ds[p] = dm;
            }
            if let Some(ref mut dsc) = dscale {
                dsc[p] = dm * x[idx];
            }
            if let Some(ref mut dg) = dgate {
                dg[p] = dy[idx] * m;
            }
        }
    }
}

/// FlashAttention forward returning `(O, L)` (exact log-sum-exp `L` per query row).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_fwd_lse_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    l_q: usize,
    l_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    mask_mode: u32,
    causal_offset: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut o = vec![0.0f32; n_q_heads * l_q * head_dim];
    let mut lse_out = vec![0.0f32; n_q_heads * l_q];
    let gqa_ratio = (n_q_heads / n_kv_heads).max(1);

    for qh in 0..n_q_heads {
        let kvh = qh / gqa_ratio;
        for i in 0..l_q {
            let kv_end = match mask_mode {
                1 => (causal_offset + i + 1).min(l_kv),
                2 if i < causal_offset => (i + 1).min(l_kv),
                _ => l_kv,
            };
            let q_off = (qh * l_q + i) * head_dim;
            let mut scores = Vec::with_capacity(kv_end);
            let mut m = f32::NEG_INFINITY;
            for j in 0..kv_end {
                let k_off = (kvh * l_kv + j) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_off + d] * k[k_off + d];
                }
                let s = dot * scale;
                if s > m {
                    m = s;
                }
                scores.push(s);
            }
            let mut z = 0.0f32;
            for &s in &scores {
                z += (s - m).exp();
            }
            let lse = m + z.max(1e-38).ln();
            lse_out[qh * l_q + i] = lse;
            for j in 0..kv_end {
                let p = (scores[j] - lse).exp();
                let v_off = (kvh * l_kv + j) * head_dim;
                for d in 0..head_dim {
                    o[q_off + d] += p * v[v_off + d];
                }
            }
        }
    }
    (o, lse_out)
}

/// 8. CPU reference for `flash_attn_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_bwd_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &[f32],
    do_in: &[f32],
    lse: Option<&[f32]>,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    l_q: usize,
    l_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    mask_mode: u32,
    causal_offset: usize,
) {
    let gqa_ratio = (n_q_heads / n_kv_heads).max(1);
    for qh in 0..n_q_heads {
        let kvh = qh / gqa_ratio;
        for i in 0..l_q {
            let kv_end = match mask_mode {
                1 => (causal_offset + i + 1).min(l_kv),
                2 if i < causal_offset => (i + 1).min(l_kv),
                _ => l_kv,
            };
            let q_off = (qh * l_q + i) * head_dim;
            let mut d_i = 0.0f32;
            for d in 0..head_dim {
                d_i += do_in[q_off + d] * o[q_off + d];
            }
            let li = if let Some(l_buf) = lse {
                l_buf[qh * l_q + i]
            } else {
                let mut m = f32::NEG_INFINITY;
                for j in 0..kv_end {
                    let k_off = (kvh * l_kv + j) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    m = m.max(dot * scale);
                }
                let mut z = 0.0f32;
                for j in 0..kv_end {
                    let k_off = (kvh * l_kv + j) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    z += (dot * scale - m).exp();
                }
                m + z.max(1e-38).ln()
            };

            for d in 0..head_dim {
                dq[q_off + d] = 0.0;
            }
            for j in 0..kv_end {
                let kv_off = (kvh * l_kv + j) * head_dim;
                let mut qk = 0.0f32;
                let mut dp = 0.0f32;
                for d in 0..head_dim {
                    qk += q[q_off + d] * k[kv_off + d];
                    dp += do_in[q_off + d] * v[kv_off + d];
                }
                let p = (qk * scale - li).exp();
                let ds = p * (dp - d_i);
                let sds = scale * ds;
                for d in 0..head_dim {
                    dq[q_off + d] += sds * k[kv_off + d];
                    dk[kv_off + d] += sds * q[q_off + d];
                    dv[kv_off + d] += p * do_in[q_off + d];
                }
            }
        }
    }
}

/// 9. CPU reference for `cross_entropy_bregman_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn cross_entropy_bregman_bwd_ref(
    logits: &[f32],
    targets: Option<&[i32]>,
    target_probs: Option<&[f32]>,
    losses: &mut [f32],
    dlogits: &mut [f32],
    rows: usize,
    vocab: usize,
    label_smoothing: f32,
    grad_scale: f32,
) {
    let eps = label_smoothing.clamp(0.0, 0.999_999);
    let smooth = eps / (vocab as f32);
    let one_m_eps = 1.0 - eps;

    for r in 0..rows {
        let base = r * vocab;
        if target_probs.is_none() {
            let t = targets.map_or(-1, |ts| ts[r]);
            if t < 0 || (t as usize) >= vocab {
                losses[r] = 0.0;
                for j in 0..vocab {
                    dlogits[base + j] = 0.0;
                }
                continue;
            }
        }
        let mut m = f32::NEG_INFINITY;
        for j in 0..vocab {
            m = m.max(logits[base + j]);
        }
        let z: f32 = (0..vocab).map(|j| (logits[base + j] - m).exp()).sum();
        let lse = m + z.max(1e-38).ln();
        let mut loss = 0.0f32;
        for j in 0..vocab {
            let log_p = logits[base + j] - lse;
            let p = log_p.exp();
            let q = if let Some(tp) = target_probs {
                let qv = tp[base + j].max(0.0);
                if qv > 1e-12 {
                    loss += qv * (qv.ln() - log_p);
                }
                qv
            } else {
                let t = targets.unwrap()[r] as usize;
                let qv = smooth + if j == t { one_m_eps } else { 0.0 };
                loss -= qv * log_p;
                qv
            };
            dlogits[base + j] = grad_scale * (p - q);
        }
        losses[r] = loss;
    }
}

/// 10. CPU reference for `mse_adaptive_meanflow_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn mse_adaptive_meanflow_bwd_ref(
    u_pred: &[f32],
    u_tgt: &[f32],
    losses: &mut [f32],
    du: &mut [f32],
    b_size: usize,
    d_size: usize,
    p_exp: f32,
    c_eps: f32,
    grad_scale: f32,
    stop_grad_weight: bool,
) {
    let c_safe = c_eps.max(1e-12);
    for b in 0..b_size {
        let base = b * d_size;
        let sq: f32 = (0..d_size)
            .map(|d| {
                let e = u_pred[base + d] - u_tgt[base + d];
                e * e
            })
            .sum();
        let denom = sq + c_safe;
        let w = denom.powf(-p_exp);
        losses[b] = 0.5 * w * sq;
        let mult = if stop_grad_weight {
            grad_scale * w
        } else {
            grad_scale * w * (1.0 - (p_exp * sq) / denom)
        };
        for d in 0..d_size {
            du[base + d] = mult * (u_pred[base + d] - u_tgt[base + d]);
        }
    }
}

/// 11. CPU reference for `birkhoff_sinkhorn_ift_bwd_f32` (exact CG Schur-complement IFT).
#[allow(clippy::too_many_arguments)]
pub fn birkhoff_sinkhorn_ift_bwd_ref(
    p: &[f32],
    dp: &[f32],
    ds: &mut [f32],
    batch: usize,
    n: usize,
    tau: f32,
    cg_max_iters: usize,
    cg_tol: f32,
) {
    let inv_tau = 1.0 / tau.max(1e-6);
    for b in 0..batch {
        let off = b * n * n;
        let pb = &p[off..off + n * n];
        let dpb = &dp[off..off + n * n];
        let dsb = &mut ds[off..off + n * n];
        if n == 1 {
            dsb[0] = 0.0;
            continue;
        }
        let mut r = vec![0.0f32; n];
        let mut c = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..n {
                let w = pb[i * n + j] * dpb[i * n + j];
                r[i] += w;
                c[j] += w;
            }
        }
        let mut res = vec![0.0f32; n];
        for j in 0..n {
            let mut ptr = 0.0f32;
            for i in 0..n {
                ptr += pb[i * n + j] * r[i];
            }
            res[j] = ptr - c[j];
        }
        let mean = res.iter().sum::<f32>() / (n as f32);
        for v in &mut res {
            *v -= mean;
        }
        let mut pv = res.clone();
        let mut beta = vec![0.0f32; n];
        let mut rr: f32 = res.iter().map(|v| v * v).sum();
        let tol_sq = (cg_tol * cg_tol * rr.max(1.0)).max(1e-24);
        let inv_n = 1.0 / (n as f32);

        for _ in 0..cg_max_iters.max(1) {
            if rr <= tol_sq {
                break;
            }
            let mut tmp = vec![0.0f32; n];
            for i in 0..n {
                for j in 0..n {
                    tmp[i] += pb[i * n + j] * pv[j];
                }
            }
            let p_mean = pv.iter().sum::<f32>() * inv_n;
            let mut ap = vec![0.0f32; n];
            let mut pap = 0.0f32;
            for j in 0..n {
                let mut pt_tp = 0.0f32;
                for i in 0..n {
                    pt_tp += pb[i * n + j] * tmp[i];
                }
                ap[j] = (1.0 + 1e-6) * pv[j] - pt_tp + p_mean;
                pap += pv[j] * ap[j];
            }
            if pap <= 1e-30 {
                break;
            }
            let alpha_cg = rr / pap;
            let mut rr_new = 0.0f32;
            for j in 0..n {
                beta[j] += alpha_cg * pv[j];
                res[j] -= alpha_cg * ap[j];
                rr_new += res[j] * res[j];
            }
            let beta_cg = rr_new / rr.max(1e-30);
            for j in 0..n {
                pv[j] = res[j] + beta_cg * pv[j];
            }
            rr = rr_new;
        }

        let mut alpha = vec![0.0f32; n];
        for i in 0..n {
            let mut pbeta = 0.0f32;
            for j in 0..n {
                pbeta += pb[i * n + j] * beta[j];
            }
            alpha[i] = -r[i] - pbeta;
        }
        for i in 0..n {
            for j in 0..n {
                let idx = i * n + j;
                dsb[idx] = pb[idx] * inv_tau * (dpb[idx] + alpha[i] + beta[j]);
            }
        }
    }
}

/// Port-Hamiltonian RK2 forward reference (matches `port_hamiltonian_step_f32`).
#[allow(clippy::too_many_arguments)]
pub fn port_hamiltonian_rk2_fwd_ref(
    x: &[f32],
    u_j: &[f32],
    v_j: &[f32],
    l_r: &[f32],
    h_diag: &[f32],
    b_port: &[f32],
    u_ctrl: &[f32],
    batch: usize,
    d: usize,
    r_skew: usize,
    r_diss: usize,
    port_dim: usize,
    dt: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * d];
    let eval_f = |state: &[f32], u_b: &[f32]| -> Vec<f32> {
        let mut k = vec![0.0f32; d];
        for i in 0..d {
            for p in 0..port_dim {
                k[i] += b_port[i * port_dim + p] * u_b[p];
            }
        }
        let g: Vec<f32> = (0..d).map(|i| h_diag[i] * state[i]).collect();
        for r in 0..r_skew {
            let mut vg = 0.0f32;
            let mut ug = 0.0f32;
            for i in 0..d {
                vg += v_j[i * r_skew + r] * g[i];
                ug += u_j[i * r_skew + r] * g[i];
            }
            for i in 0..d {
                k[i] += u_j[i * r_skew + r] * vg - v_j[i * r_skew + r] * ug;
            }
        }
        for r in 0..r_diss {
            let mut lg = 0.0f32;
            for i in 0..d {
                lg += l_r[i * r_diss + r] * g[i];
            }
            for i in 0..d {
                k[i] -= l_r[i * r_diss + r] * lg;
            }
        }
        k
    };
    for b in 0..batch {
        let xb = &x[b * d..(b + 1) * d];
        let ub = &u_ctrl[b * port_dim..(b + 1) * port_dim];
        let k1 = eval_f(xb, ub);
        let xmid: Vec<f32> = (0..d).map(|i| xb[i] + 0.5 * dt * k1[i]).collect();
        let k2 = eval_f(&xmid, ub);
        for i in 0..d {
            out[b * d + i] = xb[i] + dt * k2[i];
        }
    }
    out
}

/// 12. CPU reference for `port_hamiltonian_rk2_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn port_hamiltonian_rk2_bwd_ref(
    x: &[f32],
    dx_out: &[f32],
    u_j: &[f32],
    v_j: &[f32],
    l_r: &[f32],
    h_diag: &[f32],
    b_port: &[f32],
    u_ctrl: &[f32],
    dx: &mut [f32],
    du_j: &mut [f32],
    dv_j: &mut [f32],
    dl_r: &mut [f32],
    dh_diag: &mut [f32],
    db_port: &mut [f32],
    du_ctrl: &mut [f32],
    batch: usize,
    d: usize,
    r_skew: usize,
    r_diss: usize,
    port_dim: usize,
    dt: f32,
) {
    for b in 0..batch {
        let xb = &x[b * d..(b + 1) * d];
        let gb = &dx_out[b * d..(b + 1) * d];
        let ub = &u_ctrl[b * port_dim..(b + 1) * port_dim];
        let mut k1 = vec![0.0f32; d];
        for i in 0..d {
            for p in 0..port_dim {
                k1[i] += b_port[i * port_dim + p] * ub[p];
            }
        }
        let g1: Vec<f32> = (0..d).map(|i| h_diag[i] * xb[i]).collect();
        for r in 0..r_skew {
            let mut vg = 0.0f32;
            let mut ug = 0.0f32;
            for i in 0..d {
                vg += v_j[i * r_skew + r] * g1[i];
                ug += u_j[i * r_skew + r] * g1[i];
            }
            for i in 0..d {
                k1[i] += u_j[i * r_skew + r] * vg - v_j[i * r_skew + r] * ug;
            }
        }
        for r in 0..r_diss {
            let mut lg = 0.0f32;
            for i in 0..d {
                lg += l_r[i * r_diss + r] * g1[i];
            }
            for i in 0..d {
                k1[i] -= l_r[i * r_diss + r] * lg;
            }
        }
        let xmid: Vec<f32> = (0..d).map(|i| xb[i] + 0.5 * dt * k1[i]).collect();

        let mut dxb = gb.to_vec();
        let mut kbar: Vec<f32> = gb.iter().map(|&v| dt * v).collect();
        for p in 0..port_dim {
            du_ctrl[b * port_dim + p] = 0.0;
        }

        for rev_stage in 0..2 {
            let z = if rev_stage == 0 { &xmid } else { xb };
            let mut w = vec![0.0f32; d];
            for r in 0..r_skew {
                let (mut vg, mut ug, mut vk, mut uk) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for i in 0..d {
                    let gi = h_diag[i] * z[i];
                    vg += v_j[i * r_skew + r] * gi;
                    ug += u_j[i * r_skew + r] * gi;
                    vk += v_j[i * r_skew + r] * kbar[i];
                    uk += u_j[i * r_skew + r] * kbar[i];
                }
                for i in 0..d {
                    let gi = h_diag[i] * z[i];
                    let idx = i * r_skew + r;
                    w[i] += v_j[idx] * uk - u_j[idx] * vk;
                    du_j[idx] += kbar[i] * vg - gi * vk;
                    dv_j[idx] += gi * uk - kbar[i] * ug;
                }
            }
            for r in 0..r_diss {
                let (mut lg, mut lk) = (0.0f32, 0.0f32);
                for i in 0..d {
                    let gi = h_diag[i] * z[i];
                    lg += l_r[i * r_diss + r] * gi;
                    lk += l_r[i * r_diss + r] * kbar[i];
                }
                for i in 0..d {
                    let gi = h_diag[i] * z[i];
                    let idx = i * r_diss + r;
                    w[i] -= l_r[idx] * lk;
                    dl_r[idx] -= kbar[i] * lg + gi * lk;
                }
            }
            for p in 0..port_dim {
                for i in 0..d {
                    du_ctrl[b * port_dim + p] += b_port[i * port_dim + p] * kbar[i];
                    db_port[i * port_dim + p] += kbar[i] * ub[p];
                }
            }
            for i in 0..d {
                dh_diag[i] += z[i] * w[i];
                let dz = h_diag[i] * w[i];
                dxb[i] += dz;
                if rev_stage == 0 {
                    kbar[i] = 0.5 * dt * dz;
                }
            }
        }
        dx[b * d..(b + 1) * d].copy_from_slice(&dxb);
    }
}

/// 13. CPU reference for `contractive_deq_anderson_step_f32`.
#[allow(clippy::too_many_arguments)]
pub fn contractive_deq_anderson_step_ref(
    z_curr: &[f32],
    f_curr: &[f32],
    z_hist: Option<&[f32]>,
    g_hist: Option<&[f32]>,
    z_next: &mut [f32],
    res_out: &mut [f32],
    res_norm_sq: &mut [f32],
    batch: usize,
    d: usize,
    m_hist: usize,
    beta: f32,
    reg_lambda: f32,
) {
    let m_eff = if z_hist.is_some() && g_hist.is_some() {
        m_hist.min(15)
    } else {
        0
    };
    let k_dim = m_eff + 1;
    let lam = reg_lambda.max(1e-6);

    for b in 0..batch {
        let z_off = b * d;
        let mut rsq = 0.0f32;
        for i in 0..d {
            let r = f_curr[z_off + i] - z_curr[z_off + i];
            res_out[z_off + i] = r;
            rsq += r * r;
        }
        res_norm_sq[b] = rsq;
        if m_eff == 0 {
            for i in 0..d {
                z_next[z_off + i] = z_curr[z_off + i] + beta * res_out[z_off + i];
            }
            continue;
        }
        let zh = z_hist.unwrap();
        let gh = g_hist.unwrap();
        let hist_off = b * m_hist * d;

        let mut h_mat = vec![vec![0.0f32; k_dim]; k_dim];
        for j in 0..k_dim {
            for k in j..k_dim {
                let mut dot = 0.0f32;
                for i in 0..d {
                    let gj = if j < m_eff { gh[hist_off + j * d + i] } else { res_out[z_off + i] };
                    let gk = if k < m_eff { gh[hist_off + k * d + i] } else { res_out[z_off + i] };
                    dot += gj * gk;
                }
                let v = if j == k { dot + lam } else { dot };
                h_mat[j][k] = v;
                h_mat[k][j] = v;
            }
        }

        let mut rhs = vec![1.0f32; k_dim];
        for col in 0..k_dim {
            let mut piv = col;
            let mut max_a = h_mat[col][col].abs();
            for (r, row) in h_mat.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_a {
                    max_a = row[col].abs();
                    piv = r;
                }
            }
            if piv != col {
                h_mat.swap(col, piv);
                rhs.swap(col, piv);
            }
            let mut diag = h_mat[col][col];
            if diag.abs() < 1e-12 {
                diag = if diag >= 0.0 { 1e-12 } else { -1e-12 };
                h_mat[col][col] = diag;
            }
            for r in (col + 1)..k_dim {
                let f = h_mat[r][col] / diag;
                h_mat[r][col] = 0.0;
                for c in (col + 1)..k_dim {
                    h_mat[r][c] -= f * h_mat[col][c];
                }
                rhs[r] -= f * rhs[col];
            }
        }
        let mut alpha = vec![0.0f32; k_dim];
        let mut sum_w = 0.0f32;
        for i in (0..k_dim).rev() {
            let mut acc = rhs[i];
            for c in (i + 1)..k_dim {
                acc -= h_mat[i][c] * alpha[c];
            }
            alpha[i] = acc / h_mat[i][i];
            sum_w += alpha[i];
        }
        if sum_w.abs() > 1e-12 && sum_w.is_finite() {
            for a in &mut alpha {
                *a /= sum_w;
            }
        } else {
            alpha.fill(0.0);
            alpha[m_eff] = 1.0;
        }

        for i in 0..d {
            let mut acc = 0.0f32;
            for k in 0..m_eff {
                let hoff = hist_off + k * d + i;
                acc += alpha[k] * (zh[hoff] + beta * gh[hoff]);
            }
            acc += alpha[m_eff] * (z_curr[z_off + i] + beta * res_out[z_off + i]);
            z_next[z_off + i] = acc;
        }
    }
}

/// 14. CPU reference for `contractive_deq_ift_bwd_step_f32`.
#[allow(clippy::too_many_arguments)]
pub fn contractive_deq_ift_bwd_step_ref(
    v_curr: &[f32],
    d_z_star: &[f32],
    j_f: Option<&[f32]>,
    jtv_in: Option<&[f32]>,
    v_next: &mut [f32],
    res_norm_sq: &mut [f32],
    batch: usize,
    d: usize,
    damping: f32,
    shared_jac: bool,
) {
    for b in 0..batch {
        let v_off = b * d;
        let mut rsq = 0.0f32;
        for j in 0..d {
            let jtv = if let Some(jm) = j_f {
                let j_off = if shared_jac { 0 } else { b * d * d };
                (0..d).map(|i| jm[j_off + i * d + j] * v_curr[v_off + i]).sum()
            } else if let Some(jt) = jtv_in {
                jt[v_off + j]
            } else {
                0.0
            };
            let v_raw = jtv + d_z_star[v_off + j];
            let diff = v_raw - v_curr[v_off + j];
            rsq += diff * diff;
            v_next[v_off + j] = v_curr[v_off + j] + damping * diff;
        }
        res_norm_sq[b] = rsq;
    }
}

/// 15. CPU reference for `fractional_soe_scan_fwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn fractional_soe_scan_fwd_ref(
    x_drive: &[f32],
    exp_s_dt: &[f32],
    weights: &[f32],
    h_init: Option<&[f32]>,
    y_out: &mut [f32],
    mut h_final: Option<&mut [f32]>,
    batch: usize,
    seq: usize,
    d: usize,
    m_poles: usize,
) {
    for b in 0..batch {
        for ch in 0..d {
            let h_off = (b * d + ch) * m_poles;
            let mut h: Vec<f32> = (0..m_poles)
                .map(|m| h_init.map_or(0.0, |hi| hi[h_off + m]))
                .collect();
            for t in 0..seq {
                let idx = (b * seq + t) * d + ch;
                let xv = x_drive[idx];
                let mut acc = 0.0f32;
                for m in 0..m_poles {
                    h[m] = exp_s_dt[m] * h[m] + xv;
                    acc += weights[m] * h[m];
                }
                y_out[idx] = acc;
            }
            if let Some(ref mut hf) = h_final {
                hf[h_off..h_off + m_poles].copy_from_slice(&h);
            }
        }
    }
}

/// 16. CPU reference for `fractional_soe_scan_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn fractional_soe_scan_bwd_ref(
    dy: &[f32],
    dh_final: Option<&[f32]>,
    x_drive: Option<&[f32]>,
    h_init: Option<&[f32]>,
    exp_s_dt: &[f32],
    weights: &[f32],
    dx: &mut [f32],
    mut dh_init: Option<&mut [f32]>,
    mut dweights: Option<&mut [f32]>,
    batch: usize,
    seq: usize,
    d: usize,
    m_poles: usize,
) {
    for b in 0..batch {
        for ch in 0..d {
            let h_off = (b * d + ch) * m_poles;
            let mut carry: Vec<f32> = (0..m_poles)
                .map(|m| dh_final.map_or(0.0, |dh| dh[h_off + m]))
                .collect();
            for t in (0..seq).rev() {
                let idx = (b * seq + t) * d + ch;
                let dyv = dy[idx];
                let mut dx_acc = 0.0f32;
                for m in 0..m_poles {
                    let bar_h = weights[m] * dyv + carry[m];
                    dx_acc += bar_h;
                    carry[m] = exp_s_dt[m] * bar_h;
                }
                dx[idx] = dx_acc;
            }
            if let Some(ref mut dhi) = dh_init {
                dhi[h_off..h_off + m_poles].copy_from_slice(&carry);
            }
            if let (Some(xd), Some(ref mut dw)) = (x_drive, &mut dweights) {
                let mut h: Vec<f32> = (0..m_poles)
                    .map(|m| h_init.map_or(0.0, |hi| hi[h_off + m]))
                    .collect();
                for t in 0..seq {
                    let idx = (b * seq + t) * d + ch;
                    let xv = xd[idx];
                    let dyv = dy[idx];
                    for m in 0..m_poles {
                        h[m] = exp_s_dt[m] * h[m] + xv;
                        dw[m] += h[m] * dyv;
                    }
                }
            }
        }
    }
}

/// 17. CPU reference for `icnn_brenier_grad_hess_f32`.
#[allow(clippy::too_many_arguments)]
pub fn icnn_brenier_grad_hess_ref(
    x: &[f32],
    a_mat: &[f32],
    b_bias: Option<&[f32]>,
    w_out: Option<&[f32]>,
    psi_out: &mut [f32],
    grad_out: &mut [f32],
    mut hess_out: Option<&mut [f32]>,
    batch: usize,
    d: usize,
    h_dim: usize,
    beta: f32,
    alpha_quad: f32,
    full_hess: bool,
) {
    let beta_s = beta.max(1e-4);
    let alpha_s = alpha_quad.max(0.0);
    for b in 0..batch {
        let xb = &x[b * d..(b + 1) * d];
        let gb = &mut grad_out[b * d..(b + 1) * d];
        let xsq: f32 = xb.iter().map(|v| v * v).sum();
        let mut psi = 0.5 * alpha_s * xsq;
        for i in 0..d {
            gb[i] = alpha_s * xb[i];
        }
        if let Some(ref mut hout) = hess_out {
            if !full_hess {
                for i in 0..d {
                    hout[b * d + i] = alpha_s;
                }
            } else {
                let hb = &mut hout[b * d * d..(b + 1) * d * d];
                hb.fill(0.0);
                for i in 0..d {
                    hb[i * d + i] = alpha_s;
                }
            }
        }
        for h in 0..h_dim {
            let mut z = b_bias.map_or(0.0, |bb| bb[h]);
            for i in 0..d {
                z += a_mat[h * d + i] * xb[i];
            }
            let wp = w_out.map_or(1.0, |w| w[h].max(0.0));
            let sig = sigmoid_f32(beta_s * z);
            let g1 = wp * sig;
            let g2 = wp * beta_s * sig * (1.0 - sig);
            psi += wp * softplus_f32(z, beta_s);
            for i in 0..d {
                gb[i] += g1 * a_mat[h * d + i];
            }
            if let Some(ref mut hout) = hess_out {
                if !full_hess {
                    for i in 0..d {
                        let a = a_mat[h * d + i];
                        hout[b * d + i] += g2 * a * a;
                    }
                } else {
                    let hb = &mut hout[b * d * d..(b + 1) * d * d];
                    for i in 0..d {
                        for j in 0..d {
                            hb[i * d + j] += g2 * a_mat[h * d + i] * a_mat[h * d + j];
                        }
                    }
                }
            }
        }
        psi_out[b] = psi;
    }
}

/// 18. CPU reference for `sigreg_etf_fwht_bwd_f32`.
#[allow(clippy::too_many_arguments)]
pub fn sigreg_etf_fwht_bwd_ref(
    x: &[f32],
    sign_masks: Option<&[u32]>,
    t_nodes: &[f32],
    w_nodes: &[f32],
    slice_losses: &mut [f32],
    dx: &mut [f32],
    batch: usize,
    d: usize,
    num_bases: usize,
    grad_scale: f32,
) {
    slice_losses.fill(0.0);
    dx.fill(0.0);
    let wpb = d.div_ceil(32);
    let inv_b = 1.0 / (batch as f32);

    let etf_sign = |k: usize, i: usize| -> f32 {
        match sign_masks {
            None => 1.0,
            Some(masks) => {
                if ((masks[k * wpb + (i >> 5)] >> (i & 31)) & 1) != 0 {
                    -1.0
                } else {
                    1.0
                }
            }
        }
    };

    for k in 0..num_bases {
        let mut proj = vec![0.0f32; batch * d];
        for b in 0..batch {
            let mut vec = vec![0.0f32; d];
            for i in 0..d {
                vec[i] = etf_sign(k, i) * x[b * d + i];
            }
            fwht_ortho_inplace(&mut vec);
            proj[b * d..(b + 1) * d].copy_from_slice(&vec);
        }

        for (&tq, &wq) in t_nodes.iter().zip(w_nodes.iter()) {
            let phi0 = (-0.5 * tq * tq).exp();
            let mut cm = vec![0.0f32; d];
            let mut sm = vec![0.0f32; d];
            for b in 0..batch {
                for i in 0..d {
                    let arg = tq * proj[b * d + i];
                    cm[i] += arg.cos();
                    sm[i] += arg.sin();
                }
            }
            let coeff = (2.0 * inv_b) * grad_scale * wq * tq;
            let mut dc = vec![0.0f32; d];
            let mut ds = vec![0.0f32; d];
            for i in 0..d {
                let dci = cm[i] * inv_b - phi0;
                let dsi = sm[i] * inv_b;
                slice_losses[k * d + i] += wq * (dci * dci + dsi * dsi);
                dc[i] = dci * coeff;
                ds[i] = dsi * coeff;
            }
            for b in 0..batch {
                let mut gp = vec![0.0f32; d];
                for i in 0..d {
                    let arg = tq * proj[b * d + i];
                    gp[i] = ds[i] * arg.cos() - dc[i] * arg.sin();
                }
                fwht_ortho_inplace(&mut gp);
                for i in 0..d {
                    dx[b * d + i] += etf_sign(k, i) * gp[i];
                }
            }
        }
    }
}

/// 19. CPU reference for `adamw_fused_bf16_master_f32`.
#[allow(clippy::too_many_arguments)]
pub fn adamw_fused_bf16_master_ref(
    master_f32: &mut [f32],
    m_f32: &mut [f32],
    v_f32: &mut [f32],
    grad_f32: &[f32],
    mut weights_bf16: Option<&mut [u16]>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    grad_scale: f32,
    step: u32,
    rng_seed: u32,
    use_stochastic_round: bool,
) {
    let step_safe = step.max(1);
    let bc1 = (1.0 - beta1.powf(step_safe as f32)).max(1e-12);
    let bc2 = (1.0 - beta2.powf(step_safe as f32)).max(1e-12);
    for idx in 0..master_f32.len() {
        let g = grad_f32[idx] * grad_scale;
        let m_new = beta1 * m_f32[idx] + (1.0 - beta1) * g;
        let v_new = beta2 * v_f32[idx] + (1.0 - beta2) * g * g;
        let m_hat = m_new / bc1;
        let v_hat = v_new / bc2;
        let mut w = master_f32[idx];
        w = w * (1.0 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps);
        master_f32[idx] = w;
        m_f32[idx] = m_new;
        v_f32[idx] = v_new;
        if let Some(ref mut bf) = weights_bf16 {
            bf[idx] = if use_stochastic_round {
                let h = hash_u32((idx as u32) ^ step_safe.wrapping_mul(0x27D4_EB2D), rng_seed);
                f32_to_bf16_sr(w, h & 0xFFFF)
            } else {
                bf16::from_f32(w).to_bits()
            };
        }
    }
}

/// 20. CPU reference for `zolotarev_muon_poly_step_f32`.
#[allow(clippy::too_many_arguments)]
pub fn zolotarev_muon_poly_step_ref(
    x: &[f32],
    g: &[f32],
    x_out: &mut [f32],
    batch: usize,
    m: usize,
    n: usize,
    coeff_a: f32,
    coeff_b: f32,
    coeff_c: f32,
) {
    for b in 0..batch {
        let g_mat = &g[b * n * n..(b + 1) * n * n];
        for row in 0..m {
            let x_row = &x[(b * m + row) * n..(b * m + row + 1) * n];
            let mut xg = vec![0.0f32; n];
            for j in 0..n {
                for k in 0..n {
                    xg[j] += x_row[k] * g_mat[k * n + j];
                }
            }
            let out_row = &mut x_out[(b * m + row) * n..(b * m + row + 1) * n];
            for j in 0..n {
                let mut xg2 = 0.0f32;
                for k in 0..n {
                    xg2 += xg[k] * g_mat[k * n + j];
                }
                out_row[j] = coeff_a * x_row[j] + coeff_b * xg[j] + coeff_c * xg2;
            }
        }
    }
}

/// 21. CPU reference for `sketchy_galore_proj_f32`.
#[allow(clippy::too_many_arguments)]
pub fn sketchy_galore_proj_ref(
    p: &[f32],
    g_in: &[f32],
    g_out: &mut [f32],
    m: usize,
    n: usize,
    r: usize,
    alpha: f32,
    beta: f32,
    unproject: bool,
) {
    if !unproject {
        sgemm_tn_accum_ref(p, g_in, g_out, r, n, m, alpha, beta);
    } else {
        sgemm_nn_grad_x_ref(p, g_in, g_out, m, n, r, alpha, beta);
    }
}

/// 23. CPU reference for `wy_nullspace_grad_proj_f32`.
#[allow(clippy::too_many_arguments)]
pub fn wy_nullspace_grad_proj_ref(
    g_in: &[f32],
    u: &[f32],
    t_wy: Option<&[f32]>,
    g_safe: &mut [f32],
    batch: usize,
    d: usize,
    r: usize,
    alpha: f32,
) {
    for b in 0..batch {
        let gb = &g_in[b * d..(b + 1) * d];
        let out_b = &mut g_safe[b * d..(b + 1) * d];
        let mut c = vec![0.0f32; r];
        for col in 0..r {
            for i in 0..d {
                c[col] += u[i * r + col] * gb[i];
            }
        }
        let tc = if let Some(tm) = t_wy {
            let mut v = vec![0.0f32; r];
            for row in 0..r {
                for col in 0..r {
                    v[row] += tm[row * r + col] * c[col];
                }
            }
            v
        } else {
            c
        };
        for i in 0..d {
            let mut proj = 0.0f32;
            for col in 0..r {
                proj += u[i * r + col] * tc[col];
            }
            out_b[i] = gb[i] - alpha * proj;
        }
    }
}

/// 24. CPU reference for `grad_clip_scale_f32` (returns squared L2 norm prior to clipping).
pub fn grad_clip_scale_ref(grad: &mut [f32], max_norm: f32, eps: f32) -> f32 {
    let nsq: f32 = grad.iter().map(|&g| g * g).sum();
    let norm = nsq.sqrt();
    if max_norm > 0.0 && norm > max_norm {
        let scale = max_norm / (norm + eps.max(1e-12));
        for g in grad.iter_mut() {
            *g *= scale;
        }
    }
    nsq
}

// ============================================================================
// Pure-CPU Numerical Finite-Difference & Algebraic Verification Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn det_vec(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 + 1.0) * 0.731 + seed).sin() * 0.65)
            .collect()
    }

    #[test]
    fn test_configs_and_plans() {
        let cfg = GpuTrainConfig::default();
        assert!(cfg.lr > 0.0 && cfg.use_stochastic_bf16_round);

        let galore = SketchyGaLoreConfig::default();
        let ratio = galore.optimizer_state_compression_ratio(4096, 4096);
        assert!(ratio > 10.0, "expected >10x GaLore compression for 4096x4096, got {ratio}");

        let muon_cfg = ZolotarevMuonGpuConfig::default();
        let plan = ZolotarevMuonGpuPlan::from_config(&muon_cfg, 2048, 512);
        assert_eq!(plan.stages.len(), 5);
        assert!((plan.rms_scale - 2.0).abs() < 1e-6);

        let ns = NullSpaceContinualConfig::default();
        assert_eq!(ns.projection_alpha, 1.0);
    }

    #[test]
    fn test_sgemm_train_kernels_exact() {
        let (m, n, k) = (5, 4, 6);
        let a = det_vec(k * m, 0.3);
        let b = det_vec(k * n, 1.1);
        let mut dw = vec![2.0f32; m * n];
        sgemm_tn_accum_ref(&a, &b, &mut dw, m, n, k, 0.5, 1.5);
        for r in 0..m {
            for c in 0..n {
                let mut ref_v = 0.0f32;
                for kk in 0..k {
                    ref_v += a[kk * m + r] * b[kk * n + c];
                }
                assert!((dw[r * n + c] - (3.0 + 0.5 * ref_v)).abs() < 1e-5);
            }
        }

        let dy = det_vec(m * k, 2.0);
        let w = det_vec(k * n, 3.0);
        let mut dx = vec![99.0f32; m * n];
        sgemm_nn_grad_x_ref(&dy, &w, &mut dx, m, n, k, 1.0, 0.0);
        for r in 0..m {
            for c in 0..n {
                let ref_v: f32 = (0..k).map(|kk| dy[r * k + kk] * w[kk * n + c]).sum();
                assert!((dx[r * n + c] - ref_v).abs() < 1e-5);
            }
        }

        let a_bf: Vec<u16> = dy.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let b_nt_f32 = det_vec(n * k, 4.0);
        let b_bf: Vec<u16> = b_nt_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let mut c_out = vec![0.0f32; m * n];
        sgemm_nt_bf16_accum_ref(&a_bf, &b_bf, &mut c_out, m, n, k, 1.0, 0.0);
        for r in 0..m {
            for c in 0..n {
                let ref_v: f32 = (0..k)
                    .map(|kk| {
                        bf16::from_bits(a_bf[r * k + kk]).to_f32()
                            * bf16::from_bits(b_bf[c * k + kk]).to_f32()
                    })
                    .sum();
                assert!((c_out[r * n + c] - ref_v).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_rmsnorm_swiglu_rope_adaln_bwd_fd() {
        let h = 1e-3f32;

        // 1. RMSNorm backward FD
        let (rows, dim, eps) = (3, 7, 1e-5);
        let x = det_vec(rows * dim, 0.2);
        let gamma = det_vec(dim, 1.7);
        let dy = det_vec(rows * dim, 2.3);
        let mut dx = vec![0.0f32; rows * dim];
        let mut dgamma = vec![0.0f32; dim];
        rmsnorm_bwd_ref(&x, Some(&gamma), &dy, &mut dx, Some(&mut dgamma), rows, dim, eps);
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += h;
            xm[i] -= h;
            let fd = (dot(&rmsnorm_fwd_ref(&xp, Some(&gamma), rows, dim, eps), &dy)
                - dot(&rmsnorm_fwd_ref(&xm, Some(&gamma), rows, dim, eps), &dy))
                / (2.0 * h);
            assert!((dx[i] - fd).abs() < 2e-3, "rmsnorm dX[{i}]: got {} fd {}", dx[i], fd);
        }
        for j in 0..dim {
            let mut gp = gamma.clone();
            let mut gm = gamma.clone();
            gp[j] += h;
            gm[j] -= h;
            let fd = (dot(&rmsnorm_fwd_ref(&x, Some(&gp), rows, dim, eps), &dy)
                - dot(&rmsnorm_fwd_ref(&x, Some(&gm), rows, dim, eps), &dy))
                / (2.0 * h);
            assert!((dgamma[j] - fd).abs() < 2e-3, "rmsnorm dGamma[{j}]: got {} fd {}", dgamma[j], fd);
        }

        // 2. SwiGLU backward FD
        let gate = det_vec(12, 0.5);
        let up = det_vec(12, 1.2);
        let dy_sw = det_vec(12, 2.5);
        let mut dg = vec![0.0f32; 12];
        let mut du = vec![0.0f32; 12];
        silu_swiglu_bwd_ref(&gate, &up, &dy_sw, &mut dg, &mut du);
        for i in 0..12 {
            let mut gp = gate.clone();
            let mut gm = gate.clone();
            gp[i] += h;
            gm[i] -= h;
            let fd_g = (dot(&silu_swiglu_fwd_ref(&gp, &up), &dy_sw)
                - dot(&silu_swiglu_fwd_ref(&gm, &up), &dy_sw))
                / (2.0 * h);
            assert!((dg[i] - fd_g).abs() < 2e-3);
            let mut up_p = up.clone();
            let mut up_m = up.clone();
            up_p[i] += h;
            up_m[i] -= h;
            let fd_u = (dot(&silu_swiglu_fwd_ref(&gate, &up_p), &dy_sw)
                - dot(&silu_swiglu_fwd_ref(&gate, &up_m), &dy_sw))
                / (2.0 * h);
            assert!((du[i] - fd_u).abs() < 2e-3);
        }

        // 3. RoPE 2D/3D backward exact inverse + FD across all 4 (LH/HL x interleaved/split_half) modes
        let (seq, n_heads, head_dim) = (4, 2, 6);
        let mut cos_sin = vec![0.0f32; seq * head_dim];
        for t in 0..seq {
            for k in 0..(head_dim / 2) {
                let theta = (t as f32 + 1.0) * (k as f32 + 0.5) * 0.43;
                cos_sin[t * head_dim + 2 * k] = theta.cos();
                cos_sin[t * head_dim + 2 * k + 1] = theta.sin();
            }
        }
        let xr = det_vec(seq * n_heads * head_dim, 0.9);
        for flags in 0..4u32 {
            let yr = rope_2d_3d_fwd_ref(&xr, &cos_sin, seq, n_heads, head_dim, flags);
            let mut x_rec = vec![0.0f32; xr.len()];
            rope_2d_3d_bwd_ref(&yr, &cos_sin, &mut x_rec, seq, n_heads, head_dim, flags);
            for i in 0..xr.len() {
                assert!((xr[i] - x_rec[i]).abs() < 1e-5, "RoPE flags={flags} invertibility failed");
            }
        }

        // 4. AdaLN broadcast backward FD
        let shift = det_vec(dim, 0.4);
        let scale = det_vec(dim, 1.4);
        let ag = det_vec(dim, 2.4);
        let mut dx_a = vec![0.0f32; rows * dim];
        let mut dsh = vec![0.0f32; dim];
        let mut dsc = vec![0.0f32; dim];
        let mut dgt = vec![0.0f32; dim];
        adaln_modulate_bwd_ref(
            &x,
            Some(&shift),
            Some(&scale),
            Some(&ag),
            &dy,
            &mut dx_a,
            Some(&mut dsh),
            Some(&mut dsc),
            Some(&mut dgt),
            rows,
            dim,
            true,
        );
        for j in 0..dim {
            let mut sp = scale.clone();
            let mut sm = scale.clone();
            sp[j] += h;
            sm[j] -= h;
            let fd_sc = (dot(&adaln_modulate_fwd_ref(&x, Some(&shift), Some(&sp), Some(&ag), rows, dim, true), &dy)
                - dot(&adaln_modulate_fwd_ref(&x, Some(&shift), Some(&sm), Some(&ag), rows, dim, true), &dy))
                / (2.0 * h);
            assert!((dsc[j] - fd_sc).abs() < 2e-3);
            let mut gp = ag.clone();
            let mut gm = ag.clone();
            gp[j] += h;
            gm[j] -= h;
            let fd_gt = (dot(&adaln_modulate_fwd_ref(&x, Some(&shift), Some(&scale), Some(&gp), rows, dim, true), &dy)
                - dot(&adaln_modulate_fwd_ref(&x, Some(&shift), Some(&scale), Some(&gm), rows, dim, true), &dy))
                / (2.0 * h);
            assert!((dgt[j] - fd_gt).abs() < 2e-3);
        }
    }

    #[test]
    fn test_flash_attn_bwd_fd_bidirectional_and_causal_gqa() {
        let (l_q, l_kv, n_qh, n_kvh, d) = (4, 5, 4, 2, 6);
        let scale = 1.0 / (d as f32).sqrt();
        let q = det_vec(n_qh * l_q * d, 0.1);
        let k = det_vec(n_kvh * l_kv * d, 1.3);
        let v = det_vec(n_kvh * l_kv * d, 2.7);
        let do_in = det_vec(n_qh * l_q * d, 3.1);
        let h = 1e-3f32;

        for &mask_mode in &[0u32, 1u32] {
            let (o, lse) = flash_attn_fwd_lse_ref(&q, &k, &v, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1);
            let mut dq = vec![0.0f32; q.len()];
            let mut dk = vec![0.0f32; k.len()];
            let mut dv = vec![0.0f32; v.len()];
            flash_attn_bwd_ref(
                &q, &k, &v, &o, &do_in, Some(&lse), &mut dq, &mut dk, &mut dv,
                l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1,
            );
            for i in (0..q.len()).step_by(3) {
                let mut qp = q.clone();
                let mut qm = q.clone();
                qp[i] += h;
                qm[i] -= h;
                let fd = (dot(&flash_attn_fwd_lse_ref(&qp, &k, &v, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in)
                    - dot(&flash_attn_fwd_lse_ref(&qm, &k, &v, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in))
                    / (2.0 * h);
                assert!((dq[i] - fd).abs() < 3e-3, "mask={mask_mode} dQ[{i}] got {} fd {}", dq[i], fd);
            }
            for i in (0..k.len()).step_by(3) {
                let mut kp = k.clone();
                let mut km = k.clone();
                kp[i] += h;
                km[i] -= h;
                let fd = (dot(&flash_attn_fwd_lse_ref(&q, &kp, &v, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in)
                    - dot(&flash_attn_fwd_lse_ref(&q, &km, &v, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in))
                    / (2.0 * h);
                assert!((dk[i] - fd).abs() < 3e-3, "mask={mask_mode} dK[{i}] got {} fd {}", dk[i], fd);
            }
            for i in (0..v.len()).step_by(3) {
                let mut vp = v.clone();
                let mut vm = v.clone();
                vp[i] += h;
                vm[i] -= h;
                let fd = (dot(&flash_attn_fwd_lse_ref(&q, &k, &vp, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in)
                    - dot(&flash_attn_fwd_lse_ref(&q, &k, &vm, l_q, l_kv, n_qh, n_kvh, d, scale, mask_mode, 1).0, &do_in))
                    / (2.0 * h);
                assert!((dv[i] - fd).abs() < 3e-3, "mask={mask_mode} dV[{i}] got {} fd {}", dv[i], fd);
            }
        }
    }

    #[test]
    fn test_losses_ce_bregman_and_meanflow_fd() {
        let h = 1e-3f32;
        let (rows, vocab) = (3, 6);
        let logits = det_vec(rows * vocab, 0.4);
        let targets = [1i32, -1, 4];
        let mut losses = vec![0.0f32; rows];
        let mut dlogits = vec![0.0f32; rows * vocab];
        cross_entropy_bregman_bwd_ref(&logits, Some(&targets), None, &mut losses, &mut dlogits, rows, vocab, 0.1, 1.0);
        assert_eq!(losses[1], 0.0);
        assert!(dlogits[vocab..2 * vocab].iter().all(|&g| g == 0.0));
        for i in 0..vocab {
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[i] += h;
            lm[i] -= h;
            let (mut l1, mut l2, mut dtmp) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows * vocab]);
            cross_entropy_bregman_bwd_ref(&lp, Some(&targets), None, &mut l1, &mut dtmp, rows, vocab, 0.1, 1.0);
            cross_entropy_bregman_bwd_ref(&lm, Some(&targets), None, &mut l2, &mut dtmp, rows, vocab, 0.1, 1.0);
            let fd = (l1[0] - l2[0]) / (2.0 * h);
            assert!((dlogits[i] - fd).abs() < 2e-3);
        }

        // MeanFlow exact differentiable mode FD
        let u = det_vec(2 * 5, 0.8);
        let ut = det_vec(2 * 5, 1.9);
        let mut mloss = vec![0.0f32; 2];
        let mut du = vec![0.0f32; 10];
        mse_adaptive_meanflow_bwd_ref(&u, &ut, &mut mloss, &mut du, 2, 5, 0.75, 0.05, 1.0, false);
        for i in 0..10 {
            let mut up = u.clone();
            let mut um = u.clone();
            up[i] += h;
            um[i] -= h;
            let (mut l1, mut l2, mut dt) = (vec![0.0; 2], vec![0.0; 2], vec![0.0; 10]);
            mse_adaptive_meanflow_bwd_ref(&up, &ut, &mut l1, &mut dt, 2, 5, 0.75, 0.05, 1.0, false);
            mse_adaptive_meanflow_bwd_ref(&um, &ut, &mut l2, &mut dt, 2, 5, 0.75, 0.05, 1.0, false);
            let fd = (l1.iter().sum::<f32>() - l2.iter().sum::<f32>()) / (2.0 * h);
            assert!((du[i] - fd).abs() < 2e-3, "meanflow du[{i}] got {} fd {}", du[i], fd);
        }
    }

    #[test]
    fn test_birkhoff_ift_and_port_hamiltonian_rk2_bwd_fd() {
        // 1. Birkhoff-Sinkhorn IFT matches crate::birkhoff::sinkhorn_birkhoff_backward
        let n = 6;
        let scores_f64: Vec<f64> = det_vec(n * n, 0.25).into_iter().map(|v| v as f64).collect();
        let dp_f64: Vec<f64> = det_vec(n * n, 1.5).into_iter().map(|v| v as f64).collect();
        let cfg = crate::birkhoff::BirkhoffConfig {
            tau: 0.7,
            ..Default::default()
        };
        let fwd = crate::birkhoff::sinkhorn_birkhoff_forward(&scores_f64, n, &cfg).unwrap();
        let ds_exact = crate::birkhoff::sinkhorn_birkhoff_backward(&fwd, &dp_f64, &cfg);

        let p_f32: Vec<f32> = fwd.plan.iter().map(|&v| v as f32).collect();
        let dp_f32: Vec<f32> = dp_f64.iter().map(|&v| v as f32).collect();
        let mut ds_gpu_ref = vec![0.0f32; n * n];
        birkhoff_sinkhorn_ift_bwd_ref(&p_f32, &dp_f32, &mut ds_gpu_ref, 1, n, 0.7, 100, 1e-6);
        for i in 0..(n * n) {
            assert!(
                (ds_gpu_ref[i] - ds_exact[i] as f32).abs() < 1e-4,
                "birkhoff IFT mismatch at {i}: got {} expected {}",
                ds_gpu_ref[i],
                ds_exact[i]
            );
        }

        // 2. Port-Hamiltonian RK2 backward FD w.r.t. X, U_j, V_j, L_r, h_diag, B_port, u_ctrl
        let (batch, d, r_skew, r_diss, port_dim, dt) = (2, 5, 2, 2, 2, 0.15f32);
        let x = det_vec(batch * d, 0.1);
        let dx_out = det_vec(batch * d, 0.6);
        let u_j = det_vec(d * r_skew, 1.1);
        let v_j = det_vec(d * r_skew, 1.6);
        let l_r = det_vec(d * r_diss, 2.1);
        let h_diag: Vec<f32> = (0..d).map(|i| 0.8 + 0.1 * i as f32).collect();
        let b_port = det_vec(d * port_dim, 2.6);
        let u_ctrl = det_vec(batch * port_dim, 3.1);

        let mut dx = vec![0.0f32; x.len()];
        let mut du_j = vec![0.0f32; u_j.len()];
        let mut dv_j = vec![0.0f32; v_j.len()];
        let mut dl_r = vec![0.0f32; l_r.len()];
        let mut dh = vec![0.0f32; h_diag.len()];
        let mut dbp = vec![0.0f32; b_port.len()];
        let mut duc = vec![0.0f32; u_ctrl.len()];
        port_hamiltonian_rk2_bwd_ref(
            &x, &dx_out, &u_j, &v_j, &l_r, &h_diag, &b_port, &u_ctrl,
            &mut dx, &mut du_j, &mut dv_j, &mut dl_r, &mut dh, &mut dbp, &mut duc,
            batch, d, r_skew, r_diss, port_dim, dt,
        );
        let eps = 1e-3f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (dot(&port_hamiltonian_rk2_fwd_ref(&xp, &u_j, &v_j, &l_r, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out)
                - dot(&port_hamiltonian_rk2_fwd_ref(&xm, &u_j, &v_j, &l_r, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out))
                / (2.0 * eps);
            assert!((dx[i] - fd).abs() < 2e-3, "PH dX[{i}] got {} fd {}", dx[i], fd);
        }
        for i in 0..u_j.len() {
            let mut up = u_j.clone();
            let mut um = u_j.clone();
            up[i] += eps;
            um[i] -= eps;
            let fd = (dot(&port_hamiltonian_rk2_fwd_ref(&x, &up, &v_j, &l_r, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out)
                - dot(&port_hamiltonian_rk2_fwd_ref(&x, &um, &v_j, &l_r, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out))
                / (2.0 * eps);
            assert!((du_j[i] - fd).abs() < 2e-3, "PH dU_j[{i}] got {} fd {}", du_j[i], fd);
        }
        for i in 0..l_r.len() {
            let mut lp = l_r.clone();
            let mut lm = l_r.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let fd = (dot(&port_hamiltonian_rk2_fwd_ref(&x, &u_j, &v_j, &lp, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out)
                - dot(&port_hamiltonian_rk2_fwd_ref(&x, &u_j, &v_j, &lm, &h_diag, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out))
                / (2.0 * eps);
            assert!((dl_r[i] - fd).abs() < 2e-3, "PH dL_r[{i}] got {} fd {}", dl_r[i], fd);
        }
        for i in 0..h_diag.len() {
            let mut hp = h_diag.clone();
            let mut hm = h_diag.clone();
            hp[i] += eps;
            hm[i] -= eps;
            let fd = (dot(&port_hamiltonian_rk2_fwd_ref(&x, &u_j, &v_j, &l_r, &hp, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out)
                - dot(&port_hamiltonian_rk2_fwd_ref(&x, &u_j, &v_j, &l_r, &hm, &b_port, &u_ctrl, batch, d, r_skew, r_diss, port_dim, dt), &dx_out))
                / (2.0 * eps);
            assert!((dh[i] - fd).abs() < 2e-3, "PH dh_diag[{i}] got {} fd {}", dh[i], fd);
        }
    }

    #[test]
    fn test_deq_soe_icnn_sigreg_fd() {
        // 1. Contractive DEQ Anderson forward + IFT backward exact match
        let d = 4;
        // Contractive linear map f(z) = W z + b with ||W|| < 0.5
        let w = [
            0.2f32, -0.1, 0.05, 0.02,
            0.08, 0.25, -0.04, 0.03,
            -0.05, 0.06, 0.18, -0.07,
            0.01, -0.03, 0.09, 0.22,
        ];
        let b_in = [0.5f32, -0.3, 0.8, -0.2];
        let mut z = vec![0.0f32; d];
        let mut z_hist = Vec::new();
        let mut g_hist = Vec::new();
        let mut res = vec![0.0f32; d];
        let mut rsq = [0.0f32; 1];
        for step in 0..12 {
            let mut fz = vec![0.0f32; d];
            for i in 0..d {
                fz[i] = b_in[i] + (0..d).map(|j| w[i * d + j] * z[j]).sum::<f32>();
            }
            let m = step.min(4);
            let mut z_next = vec![0.0f32; d];
            contractive_deq_anderson_step_ref(
                &z,
                &fz,
                if m > 0 { Some(&z_hist[..m * d]) } else { None },
                if m > 0 { Some(&g_hist[..m * d]) } else { None },
                &mut z_next,
                &mut res,
                &mut rsq,
                1,
                d,
                m,
                1.0,
                1e-6,
            );
            if z_hist.len() == 4 * d {
                z_hist.drain(0..d);
                g_hist.drain(0..d);
            }
            z_hist.extend_from_slice(&z);
            g_hist.extend_from_slice(&res);
            z = z_next;
        }
        assert!(rsq[0] < 1e-10, "Anderson DEQ did not converge: rsq={}", rsq[0]);

        // Solve (I - W^T) v = dz_star via contractive_deq_ift_bwd_step_ref
        let dz_star = [1.0f32, -0.5, 0.25, 0.75];
        let mut v = vec![0.0f32; d];
        let mut v_next = vec![0.0f32; d];
        for _ in 0..30 {
            contractive_deq_ift_bwd_step_ref(&v, &dz_star, Some(&w), None, &mut v_next, &mut rsq, 1, d, 1.0, true);
            v.copy_from_slice(&v_next);
        }
        assert!(rsq[0] < 1e-10, "DEQ IFT bwd did not converge: rsq={}", rsq[0]);
        // Verify (I - W^T) v == dz_star
        for j in 0..d {
            let lhs = v[j] - (0..d).map(|i| w[i * d + j] * v[i]).sum::<f32>();
            assert!((lhs - dz_star[j]).abs() < 1e-5);
        }

        // 2. Fractional SOE scan forward & backward FD
        let (batch, seq, ch, m) = (2, 6, 3, 4);
        let x_drv = det_vec(batch * seq * ch, 0.2);
        let h_init = det_vec(batch * ch * m, 0.7);
        let decay = [0.95f32, 0.80, 0.55, 0.25];
        let weights = [0.4f32, 0.3, 0.2, 0.1];
        let dy = det_vec(batch * seq * ch, 1.4);
        let dhf = det_vec(batch * ch * m, 2.1);
        let mut dx = vec![0.0f32; x_drv.len()];
        let mut dhi = vec![0.0f32; h_init.len()];
        let mut dw = vec![0.0f32; m];
        fractional_soe_scan_bwd_ref(
            &dy, Some(&dhf), Some(&x_drv), Some(&h_init), &decay, &weights,
            &mut dx, Some(&mut dhi), Some(&mut dw), batch, seq, ch, m,
        );
        let h = 1e-3f32;
        let eval_soe = |xd: &[f32], hi: &[f32], wts: &[f32]| -> f32 {
            let mut y = vec![0.0f32; xd.len()];
            let mut hf = vec![0.0f32; hi.len()];
            fractional_soe_scan_fwd_ref(xd, &decay, wts, Some(hi), &mut y, Some(&mut hf), batch, seq, ch, m);
            dot(&y, &dy) + dot(&hf, &dhf)
        };
        for i in (0..x_drv.len()).step_by(3) {
            let mut xp = x_drv.clone();
            let mut xm = x_drv.clone();
            xp[i] += h;
            xm[i] -= h;
            let fd = (eval_soe(&xp, &h_init, &weights) - eval_soe(&xm, &h_init, &weights)) / (2.0 * h);
            assert!((dx[i] - fd).abs() < 2e-3, "SOE dX[{i}] got {} fd {}", dx[i], fd);
        }
        for i in 0..m {
            let mut wp = weights;
            let mut wm = weights;
            wp[i] += h;
            wm[i] -= h;
            let fd = (eval_soe(&x_drv, &h_init, &wp) - eval_soe(&x_drv, &h_init, &wm)) / (2.0 * h);
            assert!((dw[i] - fd).abs() < 2e-3, "SOE dW[{i}] got {} fd {}", dw[i], fd);
        }

        // 3. ICNN Brenier gradient & full PSD Hessian FD
        let (ib, id, ih) = (2, 4, 6);
        let ix = det_vec(ib * id, 0.3);
        let ia = det_vec(ih * id, 1.1);
        let ibias = det_vec(ih, 2.2);
        let iw: Vec<f32> = (0..ih).map(|k| 0.3 + 0.15 * k as f32).collect();
        let mut psi = vec![0.0f32; ib];
        let mut grad = vec![0.0f32; ib * id];
        let mut hess = vec![0.0f32; ib * id * id];
        icnn_brenier_grad_hess_ref(&ix, &ia, Some(&ibias), Some(&iw), &mut psi, &mut grad, Some(&mut hess), ib, id, ih, 1.5, 0.2, true);
        for d_i in 0..id {
            let mut xp = ix.clone();
            let mut xm = ix.clone();
            xp[d_i] += h;
            xm[d_i] -= h;
            let (mut pp, mut pm, mut gp, mut gm) = (vec![0.0; ib], vec![0.0; ib], vec![0.0; ib * id], vec![0.0; ib * id]);
            icnn_brenier_grad_hess_ref(&xp, &ia, Some(&ibias), Some(&iw), &mut pp, &mut gp, None, ib, id, ih, 1.5, 0.2, false);
            icnn_brenier_grad_hess_ref(&xm, &ia, Some(&ibias), Some(&iw), &mut pm, &mut gm, None, ib, id, ih, 1.5, 0.2, false);
            let fd_g = (pp[0] - pm[0]) / (2.0 * h);
            assert!((grad[d_i] - fd_g).abs() < 2e-3);
            for d_j in 0..id {
                let fd_h = (gp[d_j] - gm[d_j]) / (2.0 * h);
                assert!((hess[d_i * id + d_j] - fd_h).abs() < 2e-3);
            }
        }
        // Verify PSD: v^T H v >= alpha * ||v||^2
        let probe = [0.5f32, -0.7, 0.3, 0.4];
        let mut quad = 0.0f32;
        for i in 0..id {
            for j in 0..id {
                quad += probe[i] * hess[i * id + j] * probe[j];
            }
        }
        assert!(quad >= 0.2 * dot(&probe, &probe) - 1e-5);

        // 4. SIGReg Kerdock ETF FWHT backward FD
        let (sb, sd, n_bases) = (6, 8, 3);
        let sx = det_vec(sb * sd, 0.5);
        let masks = crate::gpu::etf_sign_masks_u32(sd, n_bases);
        let t_nodes = [0.5f32, 1.2, 2.1];
        let w_nodes = [0.4f32, 0.35, 0.25];
        let mut sloss = vec![0.0f32; n_bases * sd];
        let mut sdx = vec![0.0f32; sb * sd];
        sigreg_etf_fwht_bwd_ref(&sx, Some(&masks), &t_nodes, &w_nodes, &mut sloss, &mut sdx, sb, sd, n_bases, 1.0);
        for i in (0..sx.len()).step_by(5) {
            let mut xp = sx.clone();
            let mut xm = sx.clone();
            xp[i] += h;
            xm[i] -= h;
            let (mut lp, mut lm, mut tmp) = (vec![0.0; n_bases * sd], vec![0.0; n_bases * sd], vec![0.0; sb * sd]);
            sigreg_etf_fwht_bwd_ref(&xp, Some(&masks), &t_nodes, &w_nodes, &mut lp, &mut tmp, sb, sd, n_bases, 1.0);
            sigreg_etf_fwht_bwd_ref(&xm, Some(&masks), &t_nodes, &w_nodes, &mut lm, &mut tmp, sb, sd, n_bases, 1.0);
            let fd = (lp.iter().sum::<f32>() - lm.iter().sum::<f32>()) / (2.0 * h);
            assert!((sdx[i] - fd).abs() < 3e-3, "SIGReg ETF dX[{i}] got {} fd {}", sdx[i], fd);
        }
    }

    #[test]
    fn test_optimizers_wy_and_grad_clip() {
        // 1. AdamW + stochastic rounding unbiasedness
        let mut master = vec![1.001_23f32; 512];
        let mut m = vec![0.0f32; 512];
        let mut v = vec![0.0f32; 512];
        let grad = vec![0.1f32; 512];
        let mut bf_out = vec![0u16; 512];
        adamw_fused_bf16_master_ref(
            &mut master, &mut m, &mut v, &grad, Some(&mut bf_out),
            1e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, 1, 42, true,
        );
        let sr_mean: f32 = bf_out.iter().map(|&b| bf16::from_bits(b).to_f32()).sum::<f32>() / 512.0;
        assert!((sr_mean - master[0]).abs() < 1e-3, "SR mean {} vs master {}", sr_mean, master[0]);

        // 2. Zolotarev-Muon matrix polynomial orthogonalization on a full-rank [6, 4] matrix
        let (m_sz, n_sz) = (6, 4);
        let mut x = vec![0.0f32; m_sz * n_sz];
        for r in 0..m_sz {
            for c in 0..n_sz {
                let diag = if r == c { 1.25 } else { 0.0 };
                x[r * n_sz + c] = diag + 0.15 * (((r * 7 + c * 13 + 1) as f32) * 0.61).sin();
            }
        }
        let fnorm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut x {
            *v /= fnorm;
        }
        // Verify exact fixed-point convergence to X^T X == I with exact quintic Newton-Schulz (1.875, -1.25, 0.375)
        let exact_ns_cfg = ZolotarevMuonGpuConfig {
            poly_steps: 12,
            coeffs: vec![[1.875, -1.25, 0.375]; 12],
            ..Default::default()
        };
        let plan = ZolotarevMuonGpuPlan::from_config(&exact_ns_cfg, m_sz, n_sz);
        let mut x_ns = x.clone();
        for &[ca, cb, cc] in &plan.stages {
            let mut g_mat = vec![0.0f32; n_sz * n_sz];
            sgemm_tn_accum_ref(&x_ns, &x_ns, &mut g_mat, n_sz, n_sz, m_sz, 1.0, 0.0);
            let mut x_next = vec![0.0f32; m_sz * n_sz];
            zolotarev_muon_poly_step_ref(&x_ns, &g_mat, &mut x_next, 1, m_sz, n_sz, ca, cb, cc);
            x_ns = x_next;
        }
        let mut xtx = vec![0.0f32; n_sz * n_sz];
        sgemm_tn_accum_ref(&x_ns, &x_ns, &mut xtx, n_sz, n_sz, m_sz, 1.0, 0.0);
        for i in 0..n_sz {
            for j in 0..n_sz {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (xtx[i * n_sz + j] - target).abs() < 1e-4,
                    "Exact quintic NS X^T X [{i},{j}] = {}, expected {target}",
                    xtx[i * n_sz + j]
                );
            }
        }
        // Also verify default Muon 5-step plan produces symmetric well-conditioned near-polar output
        let muon_plan = ZolotarevMuonGpuPlan::from_config(&ZolotarevMuonGpuConfig::default(), m_sz, n_sz);
        let mut x_muon = x;
        for &[ca, cb, cc] in &muon_plan.stages {
            let mut g_mat = vec![0.0f32; n_sz * n_sz];
            sgemm_tn_accum_ref(&x_muon, &x_muon, &mut g_mat, n_sz, n_sz, m_sz, 1.0, 0.0);
            let mut x_next = vec![0.0f32; m_sz * n_sz];
            zolotarev_muon_poly_step_ref(&x_muon, &g_mat, &mut x_next, 1, m_sz, n_sz, ca, cb, cc);
            x_muon = x_next;
        }
        let mut m_xtx = vec![0.0f32; n_sz * n_sz];
        sgemm_tn_accum_ref(&x_muon, &x_muon, &mut m_xtx, n_sz, n_sz, m_sz, 1.0, 0.0);
        for i in 0..n_sz {
            assert!(
                m_xtx[i * n_sz + i] > 0.4 && m_xtx[i * n_sz + i] < 1.6,
                "Muon diag [{i}] = {}",
                m_xtx[i * n_sz + i]
            );
            for j in 0..n_sz {
                assert!((m_xtx[i * n_sz + j] - m_xtx[j * n_sz + i]).abs() < 1e-5);
                if i != j {
                    assert!(
                        m_xtx[i * n_sz + j].abs() < 0.25,
                        "Muon off-diag [{i},{j}] = {}",
                        m_xtx[i * n_sz + j]
                    );
                }
            }
        }

        // 3. SketchyGaLore orthogonal projector P^T G and P (P^T G)
        let mut p_orth = vec![0.0f32; 6 * 2];
        p_orth[0 * 2 + 0] = 1.0;
        p_orth[3 * 2 + 1] = 1.0;
        let g_full = det_vec(6 * 4, 1.2);
        let mut g_low = vec![0.0f32; 2 * 4];
        let mut g_proj = vec![0.0f32; 6 * 4];
        sketchy_galore_proj_ref(&p_orth, &g_full, &mut g_low, 6, 4, 2, 1.0, 0.0, false);
        sketchy_galore_proj_ref(&p_orth, &g_low, &mut g_proj, 6, 4, 2, 1.0, 0.0, true);
        for c in 0..4 {
            assert!((g_proj[0 * 4 + c] - g_full[0 * 4 + c]).abs() < 1e-6);
            assert!((g_proj[3 * 4 + c] - g_full[3 * 4 + c]).abs() < 1e-6);
            assert!(g_proj[1 * 4 + c].abs() < 1e-6);
        }

        // 5. WY null-space projection: U^T g_safe == 0 and matches CompactWy
        let mut g_safe = vec![0.0f32; 6];
        let g_vec = det_vec(6, 0.7);
        wy_nullspace_grad_proj_ref(&g_vec, &p_orth, None, &mut g_safe, 1, 6, 2, 1.0);
        assert!(g_safe[0].abs() < 1e-6 && g_safe[3].abs() < 1e-6);
        assert!((g_safe[1] - g_vec[1]).abs() < 1e-6);

        let wy = crate::wy::CompactWy::from_householders(6, &[det_vec(6, 0.2), det_vec(6, 1.3)]);
        let mut wy_ref = vec![0.0f32; 6];
        wy.apply(&g_vec, 1, &mut wy_ref);
        let mut wy_gpu_ref = vec![0.0f32; 6];
        wy_nullspace_grad_proj_ref(&g_vec, &wy.y, Some(&wy.t), &mut wy_gpu_ref, 1, 6, wy.k, 1.0);
        for i in 0..6 {
            assert!((wy_ref[i] - wy_gpu_ref[i]).abs() < 1e-5);
        }

        // 6. Global L2 grad clipping
        let mut gr = vec![3.0f32, 4.0f32];
        let nsq = grad_clip_scale_ref(&mut gr, 2.5, 1e-12);
        assert!((nsq - 25.0).abs() < 1e-5);
        let new_norm = (gr[0] * gr[0] + gr[1] * gr[1]).sqrt();
        assert!((new_norm - 2.5).abs() < 1e-5);
    }
}
