//! Audio-JEPA: Zero-EMA continuous audio Joint-Embedding Predictive Architecture
//! combining **Birkhoff–Sinkhorn doubly-stochastic attention** (`klearu_accel::birkhoff`),
//! **Caputo Fractional SSM (`SOE-20`)** power-law acoustic memory (`klearu_accel::fractional_ssm`),
//! and **Cramér–Wold `SIGReg-ETF`** isotropic regularization (`klearu_accel::etf`).
//!
//! Produces synchronized semantic audio tokens `[T_a, d_embed]` ready for cross-modal
//! continuous latent representations for downstream audio modeling.

use std::f64::consts::PI;

use klearu_accel::birkhoff::{
    attention_sink_metrics, birkhoff_attention_backward, birkhoff_attention_forward,
    BirkhoffConfig, BirkhoffForward,
};
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::etf::AnalyticEtf;
use klearu_accel::fractional_ssm::{gamma_fn, FractionalSsmConfig, FractionalSsmLayer};
use serde::{Deserialize, Serialize};

use crate::error::{AudioError, Result};

// ---------------------------------------------------------------------------
// Deterministic PRNG & Small Math Utilities
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos()) as f32
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn soe_increment_coeff(z: f64) -> f64 {
    let e = (-z).exp();
    if z < 1e-5 {
        e * (1.0 - 0.5 * z + (z * z) / 6.0 - (z * z * z) / 24.0)
    } else {
        e * (1.0 - e) / z
    }
}

fn sinusoidal_pos_encoding(seq_len: usize, d_embed: usize) -> Vec<f32> {
    let mut pe = vec![0.0_f32; seq_len * d_embed];
    for t in 0..seq_len {
        let tf = t as f64;
        for i in (0..d_embed).step_by(2) {
            let div = (1000.0_f64).powf((i as f64) / (d_embed.max(2) as f64));
            let angle = tf / div;
            let (s, c) = angle.sin_cos();
            pe[t * d_embed + i] = (0.15 * s) as f32;
            if i + 1 < d_embed {
                pe[t * d_embed + i + 1] = (0.15 * c) as f32;
            }
        }
    }
    pe
}

/// RMSNorm forward across rows `[rows, dim]`: `y = x / sqrt(mean(x^2) + eps)`.
fn rms_norm_forward(x: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0_f32; rows * dim];
    let mut inv_rms = vec![0.0_f32; rows];
    let inv_d = 1.0_f32 / (dim.max(1) as f32);
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut y[r * dim..(r + 1) * dim];
        let mean_sq: f32 = src.iter().map(|&v| v * v).sum::<f32>() * inv_d;
        let ir = 1.0_f32 / (mean_sq + eps).sqrt();
        inv_rms[r] = ir;
        for c in 0..dim {
            dst[c] = src[c] * ir;
        }
    }
    (y, inv_rms)
}

/// Exact RMSNorm backward across rows `[rows, dim]`.
fn rms_norm_backward(
    x: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0_f32; rows * dim];
    let inv_d = 1.0_f32 / (dim.max(1) as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let ir = inv_rms[r];
        let ir3 = ir * ir * ir;
        let dot: f32 = xr.iter().zip(dyr.iter()).map(|(&a, &b)| a * b).sum();
        let coeff = inv_d * dot * ir3;
        for c in 0..dim {
            dxr[c] = dyr[c] * ir - xr[c] * coeff;
        }
    }
    dx
}

// ---------------------------------------------------------------------------
// Zero-EMA SIGReg-ETF Isotropic Regularizer (`klearu_accel::etf::AnalyticEtf`)
// ---------------------------------------------------------------------------

/// Golub–Welsch positive half-line Gauss–Hermite quadrature nodes & folded weights.
fn gauss_hermite_positive_nodes(q_pos: usize, quad_scale: f64) -> (Vec<f64>, Vec<f64>) {
    let n = 2 * q_pos;
    // Symmetric tridiagonal Jacobi matrix for probabilist Hermite polynomials (weight e^{-x^2/2}/sqrt(2pi))
    let mut a = vec![0.0_f64; n * n];
    for k in 1..n {
        let off = (k as f64).sqrt();
        a[(k - 1) * n + k] = off;
        a[k * n + (k - 1)] = off;
    }
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    // Cyclic Jacobi eigensolver
    for _ in 0..80 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, f64)> = (0..n)
        .filter_map(|k| {
            let node = a[k * n + k];
            if node > 0.0 {
                // Folded symmetric weight: 2 * v[0, k]^2 sums to 1.0 across positive nodes
                let w = 2.0 * v[k] * v[k];
                Some((node * quad_scale, w))
            } else {
                None
            }
        })
        .collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let w_sum: f64 = pairs.iter().map(|p| p.1).sum::<f64>().max(1e-12);
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1 / w_sum).collect();
    (nodes, weights)
}

/// Cramér–Wold + Epps–Pulley `SIGReg-ETF` isotropic Gaussian regularizer backed by
/// [`klearu_accel::etf::AnalyticEtf`] Kerdock/Gold Mutually Unbiased Bases.
#[derive(Debug, Clone)]
pub struct AudioSigRegEtf {
    pub dim: usize,
    etf: Option<(AnalyticEtf, f32)>,
    quad_nodes: Vec<f64>,
    quad_weights: Vec<f64>,
    target_cf: Vec<f64>,
}

impl AudioSigRegEtf {
    /// Construct a `SIGReg-ETF` operator for embedding dimension `dim`.
    pub fn new(dim: usize) -> Self {
        let etf = if dim >= 4 && dim.is_power_of_two() {
            let log2 = dim.trailing_zeros();
            let num_bases = if log2 % 2 == 0 {
                (1usize << (log2 / 2)).min(8)
            } else {
                4
            };
            let frame = AnalyticEtf::new(dim, num_bases);
            let unit_scale = (num_bases as f32).sqrt();
            Some((frame, unit_scale))
        } else {
            None
        };
        let (quad_nodes, quad_weights) = gauss_hermite_positive_nodes(6, 0.45);
        let target_cf = quad_nodes.iter().map(|&t| (-0.5 * t * t).exp()).collect();
        Self {
            dim,
            etf,
            quad_nodes,
            quad_weights,
            target_cf,
        }
    }

    /// Total number of spherical slices (Kerdock MUB atoms + canonical basis).
    pub fn num_slices(&self) -> usize {
        match &self.etf {
            Some((frame, _)) => frame.num_atoms() + self.dim,
            None => self.dim,
        }
    }

    /// Compute `SIGReg-ETF` loss and exact analytical gradient `dL/dZ` (`[batch, dim]`).
    pub fn loss_and_grad(&self, z: &[f32], batch: usize) -> (f32, Vec<f32>) {
        let d = self.dim;
        assert_eq!(z.len(), batch * d, "AudioSigRegEtf z length mismatch");
        if batch == 0 {
            return (0.0, Vec::new());
        }

        let m = self.num_slices();
        let etf_atoms = self.etf.as_ref().map(|(f, _)| f.num_atoms()).unwrap_or(0);
        let mut proj = vec![0.0_f32; batch * m];

        for b in 0..batch {
            let zb = &z[b * d..(b + 1) * d];
            if let Some((frame, scale)) = &self.etf {
                let pb = &mut proj[b * m..b * m + etf_atoms];
                frame.analysis(zb, pb);
                for v in pb.iter_mut() {
                    *v *= *scale;
                }
            }
            proj[b * m + etf_atoms..(b + 1) * m].copy_from_slice(zb);
        }

        let inv_b = 1.0 / (batch as f64);
        let inv_m = 1.0 / (m as f64);
        let grad_scale = 2.0 * inv_m * inv_b;
        let q_len = self.quad_nodes.len();

        let mut total_loss = 0.0_f64;
        let mut grad_p = vec![0.0_f32; batch * m];
        let mut cos_v = vec![0.0_f64; batch];
        let mut sin_v = vec![0.0_f64; batch];

        for s in 0..m {
            for q in 0..q_len {
                let tq = self.quad_nodes[q];
                let wq = self.quad_weights[q];
                let target = self.target_cf[q];
                let mut mc = 0.0_f64;
                let mut ms = 0.0_f64;
                for b in 0..batch {
                    let (sn, cs) = (tq * (proj[b * m + s] as f64)).sin_cos();
                    cos_v[b] = cs;
                    sin_v[b] = sn;
                    mc += cs;
                    ms += sn;
                }
                mc *= inv_b;
                ms *= inv_b;
                let rc = mc - target;
                let rs = ms;
                total_loss += wq * (rc * rc + rs * rs);

                let wt = grad_scale * wq * tq;
                for b in 0..batch {
                    grad_p[b * m + s] += (wt * (rs * cos_v[b] - rc * sin_v[b])) as f32;
                }
            }
        }
        total_loss *= inv_m;

        // Exact adjoint via AnalyticEtf::synthesis_with_scratch + canonical basis
        let mut grad_z = vec![0.0_f32; batch * d];
        let mut scratch = vec![0.0_f32; d];
        let mut tmp_out = vec![0.0_f32; d];
        for b in 0..batch {
            let gz = &mut grad_z[b * d..(b + 1) * d];
            if let Some((frame, scale)) = &self.etf {
                let gp_etf = &grad_p[b * m..b * m + etf_atoms];
                frame.synthesis_with_scratch(gp_etf, &mut tmp_out, &mut scratch);
                for c in 0..d {
                    gz[c] = tmp_out[c] * (*scale);
                }
            }
            let gp_can = &grad_p[b * m + etf_atoms..(b + 1) * m];
            for c in 0..d {
                gz[c] += gp_can[c];
            }
        }

        (total_loss as f32, grad_z)
    }
}

// ---------------------------------------------------------------------------
// Dense Linear Layer with Adam State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LinearParam {
    in_dim: usize,
    out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    w: Vec<f32>,
    b: Vec<f32>,
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl LinearParam {
    fn new(in_dim: usize, out_dim: usize, scale: f32, rng: &mut SplitMix64) -> Self {
        let std = scale / (in_dim.max(1) as f32).sqrt();
        let w = (0..out_dim * in_dim)
            .map(|_| rng.next_normal_f32() * std)
            .collect();
        let b = vec![0.0_f32; out_dim];
        Self {
            in_dim,
            out_dim,
            m_w: vec![0.0; out_dim * in_dim],
            v_w: vec![0.0; out_dim * in_dim],
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
            w,
            b,
        }
    }

    /// `y [rows, out_dim] = x [rows, in_dim] @ W^T + b`.
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0_f32; rows * self.out_dim];
        sgemm_nt(
            rows,
            self.out_dim,
            self.in_dim,
            1.0,
            x,
            self.in_dim,
            &self.w,
            self.in_dim,
            0.0,
            &mut y,
            self.out_dim,
        );
        for r in 0..rows {
            let row = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
            for c in 0..self.out_dim {
                row[c] += self.b[c];
            }
        }
        y
    }

    /// Backward: returns `(dx [rows, in_dim], dw [out_dim, in_dim], db [out_dim])`.
    fn backward(&self, x: &[f32], dy: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut dx = vec![0.0_f32; rows * self.in_dim];
        sgemm_nn(
            rows,
            self.in_dim,
            self.out_dim,
            1.0,
            dy,
            self.out_dim,
            &self.w,
            self.in_dim,
            0.0,
            &mut dx,
            self.in_dim,
        );

        let mut dw = vec![0.0_f32; self.out_dim * self.in_dim];
        sgemm_tn(
            self.out_dim,
            self.in_dim,
            rows,
            1.0,
            dy,
            self.out_dim,
            x,
            self.in_dim,
            0.0,
            &mut dw,
            self.in_dim,
        );

        let mut db = vec![0.0_f32; self.out_dim];
        for r in 0..rows {
            let dyr = &dy[r * self.out_dim..(r + 1) * self.out_dim];
            for c in 0..self.out_dim {
                db[c] += dyr[c];
            }
        }
        (dx, dw, db)
    }

    fn adam_step(&mut self, dw: &[f32], db: &[f32], lr: f32, step: usize, clip_scale: f32) {
        adam_update_slice(&mut self.w, &mut self.m_w, &mut self.v_w, dw, lr, step, clip_scale);
        adam_update_slice(&mut self.b, &mut self.m_b, &mut self.v_b, db, lr, step, clip_scale);
    }
}

fn adam_update_slice(
    param: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    lr: f32,
    step: usize,
    clip_scale: f32,
) {
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;
    let t = step.max(1) as i32;
    let bc1 = 1.0 - beta1.powi(t);
    let bc2 = 1.0 - beta2.powi(t);
    let step_lr = lr * bc2.sqrt() / bc1;

    for i in 0..param.len() {
        let g = grad[i] * clip_scale;
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        param[i] -= step_lr * m[i] / (v[i].sqrt() + eps);
    }
}

// ---------------------------------------------------------------------------
// Exact Reverse-Mode Adjoint for Caputo FractionalSsmLayer (SOE-20)
// ---------------------------------------------------------------------------

struct FractionalSsmCache {
    u_f64: Vec<f64>,
    x_hist: Vec<f64>, // [seq_len, d_state]
    gamma0: f64,
    decays: Vec<f64>,
    betas: Vec<f64>,
}

fn fractional_ssm_forward_cached(
    ssm: &mut FractionalSsmLayer,
    inputs: &[f32],
    seq_len: usize,
) -> (Vec<f32>, FractionalSsmCache) {
    let d_model = ssm.config.d_model;
    let d_state = ssm.config.d_state;
    let dt = ssm.config.dt;
    let gamma0 = dt.powf(-ssm.config.alpha) / gamma_fn(2.0 - ssm.config.alpha);
    let decays: Vec<f64> = ssm.soe_kernel.nodes.iter().map(|&s| (-s * dt).exp()).collect();
    let betas: Vec<f64> = ssm
        .soe_kernel
        .nodes
        .iter()
        .map(|&s| soe_increment_coeff(s * dt))
        .collect();

    let u_f64: Vec<f64> = inputs.iter().map(|&v| v as f64).collect();
    let mut x_hist = vec![0.0_f64; seq_len * d_state];
    let mut out = vec![0.0_f32; seq_len * d_model];

    ssm.reset_state();
    for t in 0..seq_len {
        let yt = ssm.step(&u_f64[t * d_model..(t + 1) * d_model]);
        x_hist[t * d_state..(t + 1) * d_state].copy_from_slice(ssm.state());
        let dst = &mut out[t * d_model..(t + 1) * d_model];
        for o in 0..d_model {
            dst[o] = yt[o] as f32;
        }
    }

    (
        out,
        FractionalSsmCache {
            u_f64,
            x_hist,
            gamma0,
            decays,
            betas,
        },
    )
}

/// Exact reverse-mode adjoint of [`FractionalSsmLayer::forward_sequence`], returning
/// `(du [seq_len * d_model], d_b [d_state * d_model], d_c [d_model * d_state], d_skip [d_model])`.
fn fractional_ssm_backward(
    ssm: &FractionalSsmLayer,
    cache: &FractionalSsmCache,
    dy: &[f32],
    seq_len: usize,
) -> (Vec<f32>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let d_model = ssm.config.d_model;
    let d_state = ssm.config.d_state;
    let m = ssm.soe_kernel.num_poles();
    let weights = &ssm.soe_kernel.weights;

    let mut du = vec![0.0_f64; seq_len * d_model];
    let mut d_b = vec![0.0_f64; d_state * d_model];
    let mut d_c = vec![0.0_f64; d_model * d_state];
    let mut d_skip = vec![0.0_f64; d_model];

    let mut adj_x = vec![0.0_f64; d_state];
    let mut adj_h = vec![0.0_f64; d_state * m];

    for t in (0..seq_len).rev() {
        let u_t = &cache.u_f64[t * d_model..(t + 1) * d_model];
        let x_t = &cache.x_hist[t * d_state..(t + 1) * d_state];
        let dy_t = &dy[t * d_model..(t + 1) * d_model];
        let du_t = &mut du[t * d_model..(t + 1) * d_model];

        // 1. Readout y_t = C x_t + D u_t
        for o in 0..d_model {
            let gyo = dy_t[o] as f64;
            d_skip[o] += gyo * u_t[o];
            du_t[o] += ssm.d_skip[o] * gyo;
            let c_row = &ssm.c_proj[o * d_state..(o + 1) * d_state];
            let dc_row = &mut d_c[o * d_state..(o + 1) * d_state];
            for i in 0..d_state {
                dc_row[i] += gyo * x_t[i];
                adj_x[i] += c_row[i] * gyo;
            }
        }

        // 2. Backprop through implicit L1-SOE update and history pole shift
        let mut next_adj_x = vec![0.0_f64; d_state];
        for i in 0..d_state {
            let ah_row = &mut adj_h[i * m..(i + 1) * m];
            let mut g_dx = 0.0_f64;
            for k in 0..m {
                g_dx += cache.betas[k] * ah_row[k];
                ah_row[k] *= cache.decays[k];
            }
            let gx_total = adj_x[i] + g_dx;
            let s = gx_total / (cache.gamma0 + ssm.lambdas[i]);

            // Propagate to x_{t-1} and H_t
            next_adj_x[i] = -g_dx + cache.gamma0 * s;
            for k in 0..m {
                ah_row[k] -= weights[k] * s;
            }

            // Propagate to B and u_t
            let b_row = &ssm.b_proj[i * d_model..(i + 1) * d_model];
            let db_row = &mut d_b[i * d_model..(i + 1) * d_model];
            for j in 0..d_model {
                db_row[j] += s * u_t[j];
                du_t[j] += s * b_row[j];
            }
        }
        adj_x = next_adj_x;
    }

    (du.into_iter().map(|v| v as f32).collect(), d_b, d_c, d_skip)
}

// ---------------------------------------------------------------------------
// AudioJepaConfig, AudioJepaMetrics & AudioJepaModel
// ---------------------------------------------------------------------------

/// Configuration for [`AudioJepaModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioJepaConfig {
    /// Input continuous audio feature/codec channel count `C_a`.
    pub latent_dim: usize,
    /// Semantic token embedding dimension (power of 2 >= 4 uses exact Kerdock `AnalyticEtf`).
    pub d_embed: usize,
    /// Fractional SSM hidden state dimension.
    pub d_state: usize,
    /// Number of Birkhoff–Sinkhorn doubly-stochastic attention heads (must divide `d_embed`).
    pub num_heads: usize,
    /// Number of contiguous temporal frames grouped per patch token (default `1` for 1:1 sync).
    pub patch_frames: usize,
    /// Caputo fractional derivative order `alpha in (0, 1)` for power-law acoustic memory.
    pub fractional_alpha: f64,
    /// Number of Beylkin–Monzón SOE poles (`20` = `SOE-20`).
    pub soe_poles: usize,
    /// Birkhoff–Sinkhorn attention temperature `tau > 0`.
    pub birkhoff_tau: f64,
    /// Weight on the Zero-EMA `SIGReg-ETF` isotropic Gaussianity regularizer.
    pub sigreg_weight: f32,
    /// Deterministic PRNG initialization seed.
    pub seed: u64,
}

impl Default for AudioJepaConfig {
    fn default() -> Self {
        Self {
            latent_dim: 32,
            d_embed: 32,
            d_state: 16,
            num_heads: 4,
            patch_frames: 1,
            fractional_alpha: 0.5,
            soe_poles: 20,
            birkhoff_tau: 1.0,
            sigreg_weight: 0.25,
            seed: 0xAE01_0E4A,
        }
    }
}

impl AudioJepaConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if self.latent_dim == 0 || self.d_embed == 0 || self.d_state == 0 {
            return Err(AudioError::InvalidConfig(
                "latent_dim, d_embed, and d_state must be > 0".to_string(),
            ));
        }
        if self.num_heads == 0 || self.d_embed % self.num_heads != 0 {
            return Err(AudioError::InvalidConfig(format!(
                "num_heads ({}) must divide d_embed ({})",
                self.num_heads, self.d_embed
            )));
        }
        if self.patch_frames == 0 {
            return Err(AudioError::InvalidConfig(
                "patch_frames must be >= 1".to_string(),
            ));
        }
        if !(self.fractional_alpha > 0.0 && self.fractional_alpha < 1.0) {
            return Err(AudioError::InvalidConfig(format!(
                "fractional_alpha must be in (0, 1), got {}",
                self.fractional_alpha
            )));
        }
        if self.soe_poles == 0 {
            return Err(AudioError::InvalidConfig(
                "soe_poles must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Scalar metrics returned by [`AudioJepaModel::train_masked_step`].
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AudioJepaMetrics {
    /// Combined objective `pred_loss + sigreg_weight * sigreg_loss`.
    pub total_loss: f32,
    /// Masked latent prediction MSE across masked temporal indices.
    pub pred_loss: f32,
    /// Zero-EMA `SIGReg-ETF` isotropic characteristic-function loss.
    pub sigreg_loss: f32,
    /// Mean cosine similarity between predicted and online target embeddings on masked positions.
    pub masked_cosine: f32,
    /// Mean per-dimension standard deviation of online token embeddings (anti-collapse check).
    pub embedding_std: f32,
    /// Maximum column sum of the Birkhoff doubly-stochastic attention matrix (`== 1.0`, sink-free!).
    pub birkhoff_max_col_sum: f32,
    /// Pre-clip Euclidean gradient norm across all trainable parameters.
    pub grad_norm: f32,
}

/// Deterministic contiguous block/future mask sampler for Audio-JEPA training.
pub fn sample_block_mask(t_frames: usize, mask_ratio: f32, seed: u64) -> Vec<usize> {
    if t_frames <= 1 {
        return Vec::new();
    }
    let n_mask = ((t_frames as f32) * mask_ratio.clamp(0.05, 0.85))
        .round()
        .max(1.0) as usize;
    let n_mask = n_mask.min(t_frames - 1);
    let mut rng = SplitMix64::new(seed);
    let max_start = t_frames - n_mask;
    let start = if max_start == 0 {
        0
    } else {
        (rng.next_u64() as usize) % (max_start + 1)
    };
    (start..start + n_mask).collect()
}

struct EncoderCache {
    t_patches: usize,
    patches: Vec<f32>,
    h0: Vec<f32>,
    n1: Vec<f32>,
    inv_rms1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    birkhoff_fwds: Vec<BirkhoffForward>,
    attn_concat: Vec<f32>,
    h1: Vec<f32>,
    inv_rms2: Vec<f32>,
    ssm_cache: FractionalSsmCache,
    max_col_sum: f32,
}

/// Zero-EMA Audio-JEPA encoder + masked predictor using Birkhoff–Sinkhorn attention,
/// Caputo `FractionalSsmLayer` (`SOE-20`), and `SIGReg-ETF` isotropic regularization.
#[derive(Debug, Clone)]
pub struct AudioJepaModel {
    pub config: AudioJepaConfig,
    patch_proj: LinearParam,
    mask_token: Vec<f32>,
    m_mask: Vec<f32>,
    v_mask: Vec<f32>,
    w_q: LinearParam,
    w_k: LinearParam,
    w_v: LinearParam,
    w_o: LinearParam,
    /// Caputo Fractional-Order State-Space Model (`SOE-20` power-law acoustic memory).
    pub ssm: FractionalSsmLayer,
    m_ssm_b: Vec<f32>,
    v_ssm_b: Vec<f32>,
    m_ssm_c: Vec<f32>,
    v_ssm_c: Vec<f32>,
    m_ssm_d: Vec<f32>,
    v_ssm_d: Vec<f32>,
    pred_w1: LinearParam,
    pred_w2: LinearParam,
    /// Zero-EMA Kerdock/Gold `SIGReg-ETF` isotropic regularizer.
    pub sigreg: AudioSigRegEtf,
    birkhoff_cfg: BirkhoffConfig,
    step_count: usize,
}

impl AudioJepaModel {
    /// Construct a new [`AudioJepaModel`] with deterministic initialization.
    pub fn new(config: AudioJepaConfig) -> Result<Self> {
        config.validate()?;
        let mut rng = SplitMix64::new(config.seed);
        let d = config.d_embed;
        let patch_dim = config.latent_dim * config.patch_frames;

        let patch_proj = LinearParam::new(patch_dim, d, 1.0, &mut rng);
        let mask_token: Vec<f32> = (0..d).map(|_| rng.next_normal_f32() * 0.1).collect();
        let w_q = LinearParam::new(d, d, 0.8, &mut rng);
        let w_k = LinearParam::new(d, d, 0.8, &mut rng);
        let w_v = LinearParam::new(d, d, 0.8, &mut rng);
        let w_o = LinearParam::new(d, d, 0.5, &mut rng);

        let ssm_cfg = FractionalSsmConfig {
            d_model: d,
            d_state: config.d_state,
            alpha: config.fractional_alpha,
            num_poles: config.soe_poles,
            dt: 1.0,
            t_max: 2048.0,
            seed: config.seed ^ 0x554D_2026,
        };
        let ssm = FractionalSsmLayer::new(ssm_cfg).map_err(AudioError::Accel)?;
        let ssm_b_len = ssm.b_proj.len();
        let ssm_c_len = ssm.c_proj.len();
        let ssm_d_len = ssm.d_skip.len();

        let pred_w1 = LinearParam::new(d, d * 2, 0.8, &mut rng);
        let pred_w2 = LinearParam::new(d * 2, d, 0.5, &mut rng);
        let sigreg = AudioSigRegEtf::new(d);

        let birkhoff_cfg = BirkhoffConfig {
            tau: config.birkhoff_tau,
            max_iters: 200,
            tol: 1e-8,
            cg_max_iters: 120,
            cg_tol: 1e-8,
        };

        Ok(Self {
            config,
            patch_proj,
            mask_token,
            m_mask: vec![0.0; d],
            v_mask: vec![0.0; d],
            w_q,
            w_k,
            w_v,
            w_o,
            ssm,
            m_ssm_b: vec![0.0; ssm_b_len],
            v_ssm_b: vec![0.0; ssm_b_len],
            m_ssm_c: vec![0.0; ssm_c_len],
            v_ssm_c: vec![0.0; ssm_c_len],
            m_ssm_d: vec![0.0; ssm_d_len],
            v_ssm_d: vec![0.0; ssm_d_len],
            pred_w1,
            pred_w2,
            sigreg,
            birkhoff_cfg,
            step_count: 0,
        })
    }

    /// Patchify channel-first audio latents `[C_a, T_a]` into row-major patches `[T_p, C_a * patch_frames]`.
    fn patchify(&self, latents_ct: &[f32], t_frames: usize) -> Result<(Vec<f32>, usize)> {
        let c_a = self.config.latent_dim;
        let expected = c_a * t_frames;
        if latents_ct.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: latents_ct.len(),
                context: "AudioJepaModel::patchify latents_ct".to_string(),
            });
        }
        let pf = self.config.patch_frames;
        let t_patches = t_frames.div_ceil(pf);
        let patch_dim = c_a * pf;
        let mut patches = vec![0.0_f32; t_patches * patch_dim];
        for p in 0..t_patches {
            let dst = &mut patches[p * patch_dim..(p + 1) * patch_dim];
            for dt in 0..pf {
                let t = p * pf + dt;
                if t < t_frames {
                    for c in 0..c_a {
                        dst[dt * c_a + c] = latents_ct[c * t_frames + t];
                    }
                }
            }
        }
        Ok((patches, t_patches))
    }

    fn forward_encoder_cached(
        &mut self,
        patches: &[f32],
        t_patches: usize,
        mask_flags: Option<&[bool]>,
    ) -> Result<(Vec<f32>, EncoderCache)> {
        let d = self.config.d_embed;
        let pe = sinusoidal_pos_encoding(t_patches, d);
        let mut h0 = self.patch_proj.forward(patches, t_patches);
        if let Some(flags) = mask_flags {
            for t in 0..t_patches {
                if flags[t] {
                    h0[t * d..(t + 1) * d].copy_from_slice(&self.mask_token);
                }
            }
        }
        for i in 0..(t_patches * d) {
            h0[i] += pe[i];
        }

        // 1. Multi-head Birkhoff–Sinkhorn doubly-stochastic attention (sink-free!)
        let (n1, inv_rms1) = rms_norm_forward(&h0, t_patches, d, 1e-5);
        let q = self.w_q.forward(&n1, t_patches);
        let k = self.w_k.forward(&n1, t_patches);
        let v = self.w_v.forward(&n1, t_patches);

        let n_heads = self.config.num_heads;
        let d_head = d / n_heads;
        let mut attn_concat = vec![0.0_f32; t_patches * d];
        let mut birkhoff_fwds = Vec::with_capacity(n_heads);
        let mut max_col_sum = 0.0_f32;

        for h in 0..n_heads {
            let mut qh = vec![0.0_f64; t_patches * d_head];
            let mut kh = vec![0.0_f64; t_patches * d_head];
            let mut vh = vec![0.0_f64; t_patches * d_head];
            for t in 0..t_patches {
                for j in 0..d_head {
                    let idx = t * d + h * d_head + j;
                    qh[t * d_head + j] = q[idx] as f64;
                    kh[t * d_head + j] = k[idx] as f64;
                    vh[t * d_head + j] = v[idx] as f64;
                }
            }
            let (oh, fwd) =
                birkhoff_attention_forward(&qh, &kh, &vh, t_patches, d_head, d_head, &self.birkhoff_cfg)
                    .map_err(AudioError::Accel)?;
            let (head_col_max, _, _) = attention_sink_metrics(&fwd.plan, t_patches);
            max_col_sum = max_col_sum.max(head_col_max as f32);
            for t in 0..t_patches {
                for j in 0..d_head {
                    attn_concat[t * d + h * d_head + j] = oh[t * d_head + j] as f32;
                }
            }
            birkhoff_fwds.push(fwd);
        }

        let attn_out = self.w_o.forward(&attn_concat, t_patches);
        let mut h1 = vec![0.0_f32; t_patches * d];
        for i in 0..(t_patches * d) {
            h1[i] = h0[i] + attn_out[i];
        }

        // 2. Caputo Fractional SSM (SOE-20 power-law acoustic memory)
        let (n2, inv_rms2) = rms_norm_forward(&h1, t_patches, d, 1e-5);
        let (ssm_out, ssm_cache) = fractional_ssm_forward_cached(&mut self.ssm, &n2, t_patches);
        let mut z = vec![0.0_f32; t_patches * d];
        for i in 0..(t_patches * d) {
            z[i] = h1[i] + 0.5 * ssm_out[i];
        }

        Ok((
            z,
            EncoderCache {
                t_patches,
                patches: patches.to_vec(),
                h0,
                n1,
                inv_rms1,
                q,
                k,
                v,
                birkhoff_fwds,
                attn_concat,
                h1,
                inv_rms2,
                ssm_cache,
                max_col_sum,
            },
        ))
    }

    /// Encode continuous audio latents `[C_a, T_a]` into synchronized semantic audio tokens
    /// `[T_a, d_embed]` (row-major) continuous audio embedding sequence.
    pub fn encode_frames(&self, latents_ct: &[f32], t_frames: usize) -> Vec<f32> {
        if t_frames == 0 {
            return Vec::new();
        }
        let Ok((patches, t_patches)) = self.patchify(latents_ct, t_frames) else {
            return vec![0.0_f32; t_frames * self.config.d_embed];
        };
        let mut scratch_model = self.clone();
        let Ok((z_patches, _)) = scratch_model.forward_encoder_cached(&patches, t_patches, None)
        else {
            return vec![0.0_f32; t_frames * self.config.d_embed];
        };
        let d = self.config.d_embed;
        if self.config.patch_frames == 1 && t_patches == t_frames {
            return z_patches;
        }
        // Synchronize patch embeddings back to per-frame [T_a, d_embed]
        let mut out = vec![0.0_f32; t_frames * d];
        for t in 0..t_frames {
            let p = (t / self.config.patch_frames).min(t_patches - 1);
            out[t * d..(t + 1) * d].copy_from_slice(&z_patches[p * d..(p + 1) * d]);
        }
        out
    }

    /// Backward pass through the encoder stack, accumulating gradients into `grads`.
    fn backward_encoder(
        &self,
        cache: &EncoderCache,
        dz: &[f32],
        mask_flags: Option<&[bool]>,
        grads: &mut EncoderGrads,
    ) {
        let t_p = cache.t_patches;
        let d = self.config.d_embed;

        // 2. Backprop through residual z = h1 + 0.5 * ssm_out
        let dy_ssm: Vec<f32> = dz.iter().map(|&g| 0.5 * g).collect();
        let (dn2, db_ssm, dc_ssm, dd_ssm) =
            fractional_ssm_backward(&self.ssm, &cache.ssm_cache, &dy_ssm, t_p);
        for (dst, &src) in grads.d_ssm_b.iter_mut().zip(db_ssm.iter()) {
            *dst += src as f32;
        }
        for (dst, &src) in grads.d_ssm_c.iter_mut().zip(dc_ssm.iter()) {
            *dst += src as f32;
        }
        for (dst, &src) in grads.d_ssm_d.iter_mut().zip(dd_ssm.iter()) {
            *dst += src as f32;
        }

        let dh1_from_ssm = rms_norm_backward(&cache.h1, &cache.inv_rms2, &dn2, t_p, d);
        let mut dh1 = vec![0.0_f32; t_p * d];
        for i in 0..(t_p * d) {
            dh1[i] = dz[i] + dh1_from_ssm[i];
        }

        // 1. Backprop through residual h1 = h0 + w_o(attn_concat)
        let (d_attn_concat, dw_o, db_o) = self.w_o.backward(&cache.attn_concat, &dh1, t_p);
        acc_slice(&mut grads.dw_o, &dw_o);
        acc_slice(&mut grads.db_o, &db_o);

        let n_heads = self.config.num_heads;
        let d_head = d / n_heads;
        let mut dq = vec![0.0_f32; t_p * d];
        let mut dk = vec![0.0_f32; t_p * d];
        let mut dv = vec![0.0_f32; t_p * d];

        for h in 0..n_heads {
            let mut qh = vec![0.0_f64; t_p * d_head];
            let mut kh = vec![0.0_f64; t_p * d_head];
            let mut vh = vec![0.0_f64; t_p * d_head];
            let mut doh = vec![0.0_f64; t_p * d_head];
            for t in 0..t_p {
                for j in 0..d_head {
                    let idx = t * d + h * d_head + j;
                    qh[t * d_head + j] = cache.q[idx] as f64;
                    kh[t * d_head + j] = cache.k[idx] as f64;
                    vh[t * d_head + j] = cache.v[idx] as f64;
                    doh[t * d_head + j] = d_attn_concat[idx] as f64;
                }
            }
            let (dqh, dkh, dvh) = birkhoff_attention_backward(
                &qh,
                &kh,
                &vh,
                &cache.birkhoff_fwds[h],
                &doh,
                t_p,
                d_head,
                d_head,
                &self.birkhoff_cfg,
            );
            for t in 0..t_p {
                for j in 0..d_head {
                    let idx = t * d + h * d_head + j;
                    dq[idx] = dqh[t * d_head + j] as f32;
                    dk[idx] = dkh[t * d_head + j] as f32;
                    dv[idx] = dvh[t * d_head + j] as f32;
                }
            }
        }

        let (dn1_q, dw_q, db_q) = self.w_q.backward(&cache.n1, &dq, t_p);
        let (dn1_k, dw_k, db_k) = self.w_k.backward(&cache.n1, &dk, t_p);
        let (dn1_v, dw_v, db_v) = self.w_v.backward(&cache.n1, &dv, t_p);
        acc_slice(&mut grads.dw_q, &dw_q);
        acc_slice(&mut grads.db_q, &db_q);
        acc_slice(&mut grads.dw_k, &dw_k);
        acc_slice(&mut grads.db_k, &db_k);
        acc_slice(&mut grads.dw_v, &dw_v);
        acc_slice(&mut grads.db_v, &db_v);

        let mut dn1 = vec![0.0_f32; t_p * d];
        for i in 0..(t_p * d) {
            dn1[i] = dn1_q[i] + dn1_k[i] + dn1_v[i];
        }
        let dh0_from_attn = rms_norm_backward(&cache.h0, &cache.inv_rms1, &dn1, t_p, d);
        let mut dh0 = vec![0.0_f32; t_p * d];
        for i in 0..(t_p * d) {
            dh0[i] = dh1[i] + dh0_from_attn[i];
        }

        // 0. Backprop through mask token vs patch stem projection
        let mut dh0_unmasked = dh0;
        if let Some(flags) = mask_flags {
            for t in 0..t_p {
                if flags[t] {
                    for c in 0..d {
                        grads.d_mask_token[c] += dh0_unmasked[t * d + c];
                        dh0_unmasked[t * d + c] = 0.0;
                    }
                }
            }
        }
        let (_dx_in, dw_in, db_in) = self.patch_proj.backward(&cache.patches, &dh0_unmasked, t_p);
        acc_slice(&mut grads.dw_in, &dw_in);
        acc_slice(&mut grads.db_in, &db_in);
    }

    /// Execute one exact analytical **Zero-EMA Audio-JEPA** masked prediction +
    /// `SIGReg-ETF` isotropic regularization training step on `[C_a, T_a]` continuous audio latents.
    pub fn train_masked_step(
        &mut self,
        latents_ct: &[f32],
        t_frames: usize,
        mask_indices: &[usize],
        lr: f32,
    ) -> Result<AudioJepaMetrics> {
        let (patches, t_p) = self.patchify(latents_ct, t_frames)?;
        if t_p < 2 {
            return Err(AudioError::InvalidConfig(
                "AudioJepaModel::train_masked_step requires at least 2 temporal patches".to_string(),
            ));
        }

        let mut mask_flags = vec![false; t_p];
        for &idx in mask_indices {
            let p_idx = idx / self.config.patch_frames;
            if p_idx < t_p {
                mask_flags[p_idx] = true;
            }
        }
        let n_masked = mask_flags.iter().filter(|&&f| f).count();
        if n_masked == 0 {
            // Default to masking final 25% if caller passed an empty mask
            let start = (t_p * 3) / 4;
            for f in &mut mask_flags[start..] {
                *f = true;
            }
        }
        let n_masked = mask_flags.iter().filter(|&&f| f).count().max(1);
        let d = self.config.d_embed;

        // 1. Online full-sequence pass (Zero-EMA target + SIGReg-ETF isotropic regularizer)
        let (z_tgt, tgt_cache) = self.forward_encoder_cached(&patches, t_p, None)?;
        let (sigreg_loss, dz_sigreg) = self.sigreg.loss_and_grad(&z_tgt, t_p);

        // 2. Masked context pass + predictor head
        let (z_ctx, ctx_cache) = self.forward_encoder_cached(&patches, t_p, Some(&mask_flags))?;
        let pre1 = self.pred_w1.forward(&z_ctx, t_p);
        let act1: Vec<f32> = pre1.iter().map(|&v| silu(v)).collect();
        let pred_delta = self.pred_w2.forward(&act1, t_p);
        let mut z_pred = vec![0.0_f32; t_p * d];
        for i in 0..(t_p * d) {
            z_pred[i] = z_ctx[i] + pred_delta[i];
        }

        // 3. Masked prediction MSE loss against stop-gradient online targets sg(z_tgt)
        let denom = (n_masked * d) as f32;
        let mut pred_loss = 0.0_f32;
        let mut dz_pred = vec![0.0_f32; t_p * d];
        let mut cos_sum = 0.0_f64;

        for t in 0..t_p {
            if !mask_flags[t] {
                continue;
            }
            let zp = &z_pred[t * d..(t + 1) * d];
            let zt = &z_tgt[t * d..(t + 1) * d];
            let gp = &mut dz_pred[t * d..(t + 1) * d];
            let mut dot = 0.0_f64;
            let mut np = 0.0_f64;
            let mut nt = 0.0_f64;
            for c in 0..d {
                let diff = zp[c] - zt[c];
                pred_loss += diff * diff;
                gp[c] = (2.0 / denom) * diff;
                dot += (zp[c] as f64) * (zt[c] as f64);
                np += (zp[c] as f64) * (zp[c] as f64);
                nt += (zt[c] as f64) * (zt[c] as f64);
            }
            cos_sum += dot / (np.sqrt() * nt.sqrt()).max(1e-12);
        }
        pred_loss /= denom;
        let masked_cosine = (cos_sum / (n_masked as f64)) as f32;
        let total_loss = pred_loss + self.config.sigreg_weight * sigreg_loss;

        // 4. Exact analytical backward through predictor + masked context encoder + SIGReg online encoder
        let (d_act1, dw_p2, db_p2) = self.pred_w2.backward(&act1, &dz_pred, t_p);
        let d_pre1: Vec<f32> = d_act1
            .iter()
            .zip(pre1.iter())
            .map(|(&g, &u)| g * silu_deriv(u))
            .collect();
        let (dz_ctx_mlp, dw_p1, db_p1) = self.pred_w1.backward(&z_ctx, &d_pre1, t_p);
        let mut dz_ctx = vec![0.0_f32; t_p * d];
        for i in 0..(t_p * d) {
            dz_ctx[i] = dz_pred[i] + dz_ctx_mlp[i];
        }

        let mut enc_grads = EncoderGrads::zeros(self);
        self.backward_encoder(&ctx_cache, &dz_ctx, Some(&mask_flags), &mut enc_grads);

        if self.config.sigreg_weight > 0.0 {
            let scaled_sigreg: Vec<f32> = dz_sigreg
                .iter()
                .map(|&g| g * self.config.sigreg_weight)
                .collect();
            self.backward_encoder(&tgt_cache, &scaled_sigreg, None, &mut enc_grads);
        }

        // 5. Global gradient clipping + Adam update
        let grad_norm_sq = enc_grads.norm_sq()
            + norm_sq_slice(&dw_p1)
            + norm_sq_slice(&db_p1)
            + norm_sq_slice(&dw_p2)
            + norm_sq_slice(&db_p2);
        let grad_norm = grad_norm_sq.sqrt();
        let max_norm = 2.0_f32;
        let clip_scale = if grad_norm > max_norm {
            max_norm / grad_norm
        } else {
            1.0
        };

        self.step_count += 1;
        let step = self.step_count;
        self.patch_proj
            .adam_step(&enc_grads.dw_in, &enc_grads.db_in, lr, step, clip_scale);
        adam_update_slice(
            &mut self.mask_token,
            &mut self.m_mask,
            &mut self.v_mask,
            &enc_grads.d_mask_token,
            lr,
            step,
            clip_scale,
        );
        self.w_q
            .adam_step(&enc_grads.dw_q, &enc_grads.db_q, lr, step, clip_scale);
        self.w_k
            .adam_step(&enc_grads.dw_k, &enc_grads.db_k, lr, step, clip_scale);
        self.w_v
            .adam_step(&enc_grads.dw_v, &enc_grads.db_v, lr, step, clip_scale);
        self.w_o
            .adam_step(&enc_grads.dw_o, &enc_grads.db_o, lr, step, clip_scale);
        self.pred_w1.adam_step(&dw_p1, &db_p1, lr, step, clip_scale);
        self.pred_w2.adam_step(&dw_p2, &db_p2, lr, step, clip_scale);

        // Update FractionalSsmLayer projections B, C, D (keeping positive stable lambdas intact!)
        adam_update_f64_param(
            &mut self.ssm.b_proj,
            &mut self.m_ssm_b,
            &mut self.v_ssm_b,
            &enc_grads.d_ssm_b,
            lr,
            step,
            clip_scale,
        );
        adam_update_f64_param(
            &mut self.ssm.c_proj,
            &mut self.m_ssm_c,
            &mut self.v_ssm_c,
            &enc_grads.d_ssm_c,
            lr,
            step,
            clip_scale,
        );
        adam_update_f64_param(
            &mut self.ssm.d_skip,
            &mut self.m_ssm_d,
            &mut self.v_ssm_d,
            &enc_grads.d_ssm_d,
            lr,
            step,
            clip_scale,
        );

        let embedding_std = mean_feature_std(&z_tgt, t_p, d);
        Ok(AudioJepaMetrics {
            total_loss,
            pred_loss,
            sigreg_loss,
            masked_cosine,
            embedding_std,
            birkhoff_max_col_sum: tgt_cache.max_col_sum.max(ctx_cache.max_col_sum),
            grad_norm,
        })
    }
}

struct EncoderGrads {
    dw_in: Vec<f32>,
    db_in: Vec<f32>,
    d_mask_token: Vec<f32>,
    dw_q: Vec<f32>,
    db_q: Vec<f32>,
    dw_k: Vec<f32>,
    db_k: Vec<f32>,
    dw_v: Vec<f32>,
    db_v: Vec<f32>,
    dw_o: Vec<f32>,
    db_o: Vec<f32>,
    d_ssm_b: Vec<f32>,
    d_ssm_c: Vec<f32>,
    d_ssm_d: Vec<f32>,
}

impl EncoderGrads {
    fn zeros(m: &AudioJepaModel) -> Self {
        Self {
            dw_in: vec![0.0; m.patch_proj.w.len()],
            db_in: vec![0.0; m.patch_proj.b.len()],
            d_mask_token: vec![0.0; m.mask_token.len()],
            dw_q: vec![0.0; m.w_q.w.len()],
            db_q: vec![0.0; m.w_q.b.len()],
            dw_k: vec![0.0; m.w_k.w.len()],
            db_k: vec![0.0; m.w_k.b.len()],
            dw_v: vec![0.0; m.w_v.w.len()],
            db_v: vec![0.0; m.w_v.b.len()],
            dw_o: vec![0.0; m.w_o.w.len()],
            db_o: vec![0.0; m.w_o.b.len()],
            d_ssm_b: vec![0.0; m.ssm.b_proj.len()],
            d_ssm_c: vec![0.0; m.ssm.c_proj.len()],
            d_ssm_d: vec![0.0; m.ssm.d_skip.len()],
        }
    }

    fn norm_sq(&self) -> f32 {
        norm_sq_slice(&self.dw_in)
            + norm_sq_slice(&self.db_in)
            + norm_sq_slice(&self.d_mask_token)
            + norm_sq_slice(&self.dw_q)
            + norm_sq_slice(&self.db_q)
            + norm_sq_slice(&self.dw_k)
            + norm_sq_slice(&self.db_k)
            + norm_sq_slice(&self.dw_v)
            + norm_sq_slice(&self.db_v)
            + norm_sq_slice(&self.dw_o)
            + norm_sq_slice(&self.db_o)
            + norm_sq_slice(&self.d_ssm_b)
            + norm_sq_slice(&self.d_ssm_c)
            + norm_sq_slice(&self.d_ssm_d)
    }
}

#[inline]
fn acc_slice(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn norm_sq_slice(x: &[f32]) -> f32 {
    x.iter().map(|&v| v * v).sum()
}

fn adam_update_f64_param(
    param: &mut [f64],
    m: &mut [f32],
    v: &mut [f32],
    grad: &[f32],
    lr: f32,
    step: usize,
    clip_scale: f32,
) {
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;
    let t = step.max(1) as i32;
    let bc1 = 1.0 - beta1.powi(t);
    let bc2 = 1.0 - beta2.powi(t);
    let step_lr = lr * bc2.sqrt() / bc1;

    for i in 0..param.len() {
        let g = grad[i] * clip_scale;
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        param[i] -= (step_lr * m[i] / (v[i].sqrt() + eps)) as f64;
    }
}

fn mean_feature_std(z: &[f32], rows: usize, dim: usize) -> f32 {
    if rows <= 1 || dim == 0 {
        return 0.0;
    }
    let inv_r = 1.0 / (rows as f64);
    let mut sum_std = 0.0_f64;
    for c in 0..dim {
        let mut mean = 0.0_f64;
        for r in 0..rows {
            mean += z[r * dim + c] as f64;
        }
        mean *= inv_r;
        let mut var = 0.0_f64;
        for r in 0..rows {
            let d = (z[r * dim + c] as f64) - mean;
            var += d * d;
        }
        sum_std += (var * inv_r).sqrt();
    }
    (sum_std / (dim as f64)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fractional_ssm_backward_matches_finite_differences() {
        let cfg = FractionalSsmConfig {
            d_model: 4,
            d_state: 6,
            alpha: 0.5,
            num_poles: 20,
            dt: 1.0,
            t_max: 256.0,
            seed: 777,
        };
        let mut ssm = FractionalSsmLayer::new(cfg).unwrap();
        let seq_len = 8;
        let mut rng = SplitMix64::new(1234);
        let u: Vec<f32> = (0..seq_len * 4).map(|_| rng.next_normal_f32() * 0.5).collect();
        let w_loss: Vec<f32> = (0..seq_len * 4).map(|_| rng.next_normal_f32()).collect();

        let (_out, cache) = fractional_ssm_forward_cached(&mut ssm, &u, seq_len);
        let (du, d_b, d_c, d_d) = fractional_ssm_backward(&ssm, &cache, &w_loss, seq_len);

        let eps = 1e-6_f64;
        let eval_loss_f64 = |model: &mut FractionalSsmLayer, inp: &[f64]| -> f64 {
            model.reset_state();
            let y = model.forward_sequence(inp, seq_len);
            y.iter()
                .zip(w_loss.iter())
                .map(|(&a, &b)| a * (b as f64))
                .sum()
        };
        let u_f64: Vec<f64> = u.iter().map(|&v| v as f64).collect();

        // Check du
        let mut max_du_err = 0.0_f64;
        for i in 0..u_f64.len() {
            let mut up = u_f64.clone();
            let mut um = u_f64.clone();
            up[i] += eps;
            um[i] -= eps;
            let fd = (eval_loss_f64(&mut ssm, &up) - eval_loss_f64(&mut ssm, &um)) / (2.0 * eps);
            max_du_err = max_du_err.max((fd - du[i] as f64).abs());
        }
        assert!(max_du_err < 1e-5, "SSM du grad err={max_du_err}");

        // Check dB, dC, dD to f64 precision
        let mut max_param_err = 0.0_f64;
        for i in 0..ssm.b_proj.len() {
            let orig = ssm.b_proj[i];
            ssm.b_proj[i] = orig + eps;
            let lp = eval_loss_f64(&mut ssm, &u_f64);
            ssm.b_proj[i] = orig - eps;
            let lm = eval_loss_f64(&mut ssm, &u_f64);
            ssm.b_proj[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_param_err = max_param_err.max((fd - d_b[i]).abs());
        }
        for i in 0..ssm.c_proj.len() {
            let orig = ssm.c_proj[i];
            ssm.c_proj[i] = orig + eps;
            let lp = eval_loss_f64(&mut ssm, &u_f64);
            ssm.c_proj[i] = orig - eps;
            let lm = eval_loss_f64(&mut ssm, &u_f64);
            ssm.c_proj[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_param_err = max_param_err.max((fd - d_c[i]).abs());
        }
        for i in 0..ssm.d_skip.len() {
            let orig = ssm.d_skip[i];
            ssm.d_skip[i] = orig + eps;
            let lp = eval_loss_f64(&mut ssm, &u_f64);
            ssm.d_skip[i] = orig - eps;
            let lm = eval_loss_f64(&mut ssm, &u_f64);
            ssm.d_skip[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_param_err = max_param_err.max((fd - d_d[i]).abs());
        }
        assert!(
            max_param_err < 1e-7,
            "SSM parameter gradient mismatch vs FD: {max_param_err}"
        );
    }

    #[test]
    fn test_sigreg_etf_gradient_matches_finite_differences() {
        let sigreg = AudioSigRegEtf::new(16);
        let batch = 12;
        let mut rng = SplitMix64::new(0x5167_0001);
        let z: Vec<f32> = (0..batch * 16).map(|_| rng.next_normal_f32() * 0.7).collect();
        let (loss, grad) = sigreg.loss_and_grad(&z, batch);
        assert!(loss >= 0.0 && loss.is_finite());

        let eps = 1e-3_f32;
        let mut max_err = 0.0_f32;
        for idx in (0..z.len()).step_by(7) {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[idx] += eps;
            zm[idx] -= eps;
            let (lp, _) = sigreg.loss_and_grad(&zp, batch);
            let (lm, _) = sigreg.loss_and_grad(&zm, batch);
            let fd = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((fd - grad[idx]).abs());
        }
        assert!(max_err < 2e-3, "SIGReg-ETF grad mismatch: max_err={max_err}");
    }

    #[test]
    fn test_audio_jepa_masked_training_reduces_loss_without_collapse() {
        let cfg = AudioJepaConfig {
            latent_dim: 16,
            d_embed: 16,
            d_state: 8,
            num_heads: 4,
            patch_frames: 1,
            fractional_alpha: 0.5,
            soe_poles: 20,
            birkhoff_tau: 1.0,
            sigreg_weight: 0.25,
            seed: 42,
        };
        let mut model = AudioJepaModel::new(cfg.clone()).unwrap();

        // Build smooth structured acoustic latent sequence [16, 20]
        let t_frames = 20usize;
        let mut latents_ct = vec![0.0_f32; cfg.latent_dim * t_frames];
        for c in 0..cfg.latent_dim {
            let freq = 0.15 + 0.05 * (c as f32);
            let phase = 0.3 * (c as f32);
            for t in 0..t_frames {
                latents_ct[c * t_frames + t] = (freq * (t as f32) + phase).sin()
                    + 0.4 * (2.0 * freq * (t as f32)).cos();
            }
        }

        let tokens = model.encode_frames(&latents_ct, t_frames);
        assert_eq!(tokens.len(), t_frames * cfg.d_embed);

        let mask = vec![12, 13, 14, 15, 16];
        let first = model.train_masked_step(&latents_ct, t_frames, &mask, 8e-3).unwrap();
        assert!(
            (first.birkhoff_max_col_sum - 1.0).abs() < 1e-5,
            "Birkhoff attention must be sink-free (max col sum == 1.0), got {}",
            first.birkhoff_max_col_sum
        );

        let mut last = first;
        for _ in 0..35 {
            last = model.train_masked_step(&latents_ct, t_frames, &mask, 8e-3).unwrap();
        }

        assert!(
            last.pred_loss < first.pred_loss * 0.45,
            "Audio-JEPA pred loss did not drop significantly: first={:.4}, last={:.4}",
            first.pred_loss,
            last.pred_loss
        );
        assert!(
            last.embedding_std > 0.25,
            "SIGReg-ETF should prevent representation collapse: std={:.4}",
            last.embedding_std
        );
        assert!(
            last.masked_cosine > first.masked_cosine,
            "masked cosine should improve: first={:.4}, last={:.4}",
            first.masked_cosine,
            last.masked_cosine
        );
    }
}
