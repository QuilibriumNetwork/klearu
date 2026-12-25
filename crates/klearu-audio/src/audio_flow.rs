//! 1–2 Step Start-Anchored Forward Audio MeanFlow Synthesizer (`AudioMeanFlowSynthesizer`).
//!
//! Learns the start-anchored interval-averaged velocity field over continuous audio
//! codec or log-Mel latents $x \in \mathbb{R}^{C_a \times T_a}$ conditioned on a semantic
//! world-model vector $z_{\text{cond}} \in \mathbb{R}^{d_{\text{cond}}}$:
//!
//! ```text
//! u_fwd(x_r, r, t, z_cond) = (1 / (t - r)) ∫_r^t v(x_τ, τ, z_cond) dτ,   0 <= r <= t <= 1
//! ```
//!
//! satisfying the exact **Start-Anchored Forward MeanFlow PDE**:
//!
//! ```text
//! u_fwd(x_r, r, t) = v + (t - r) * (v · ∇_x u_fwd(x_r, r, t) + ∂_r u_fwd(x_r, r, t))
//! ```
//!
//! where $x_r = (1 - r) x_0 + r x_1$ and $v = x_1 - x_0$ ($x_0 \sim \mathcal{N}(0, I)$,
//! $x_1$ clean continuous audio latent). Computes the directional JVP
//! $(v \cdot \nabla_x u_{\text{fwd}} + \partial_r u_{\text{fwd}})$ **analytically** via
//! exact forward-mode tangent propagation (zero finite-difference truncation error!),
//! trains via exact analytical backpropagation, and synthesizes waveforms in **1–2 NFE**
//! via [`ContinuousAudioCodec`] or [`anderson_griffin_lim`].

use std::f64::consts::PI;

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use serde::{Deserialize, Serialize};

use crate::codec::ContinuousAudioCodec;
use crate::error::{AudioError, Result};
use crate::io::AudioBuffer;
use crate::spectral::{anderson_griffin_lim, MelFilterbank, StftConfig};

// ---------------------------------------------------------------------------
// Deterministic PRNG & Scalar Utilities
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
    fn next_f32_01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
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
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Smooth low-frequency polynomial + fundamental trigonometric features of `(r, t, span = t - r)`
/// (`18` dims) plus exact analytical `∂/∂r`. Keeping maximum derivative magnitude `<= PI` avoids
/// high-frequency ringing in the bootstrapped Start-Anchored Forward MeanFlow PDE target.
const TIME_FEAT_DIM: usize = 18;

fn time_features_and_dr(r: f32, t: f32) -> ([f32; TIME_FEAT_DIM], [f32; TIME_FEAT_DIM]) {
    let span = t - r;
    let r64 = r as f64;
    let t64 = t as f64;
    let s64 = span as f64;

    let mut feat = [0.0_f32; TIME_FEAT_DIM];
    let mut dfeat = [0.0_f32; TIME_FEAT_DIM];

    // Smooth polynomial basis on [0, 1]
    feat[0] = r;
    dfeat[0] = 1.0;
    feat[1] = t;
    dfeat[1] = 0.0;
    feat[2] = span;
    dfeat[2] = -1.0;

    feat[3] = r * r;
    dfeat[3] = 2.0 * r;
    feat[4] = t * t;
    dfeat[4] = 0.0;
    feat[5] = span * span;
    dfeat[5] = -2.0 * span;

    // Low-frequency trig basis (omega = 0.5*pi and pi -> max |df/dr| <= pi)
    let freqs = [0.5 * PI, PI];
    for (k, &w) in freqs.iter().enumerate() {
        let base = 6 + k * 6;
        let (sr, cr) = (w * r64).sin_cos();
        feat[base] = sr as f32;
        feat[base + 1] = cr as f32;
        dfeat[base] = (w * cr) as f32;
        dfeat[base + 1] = (-w * sr) as f32;

        let (st, ct) = (w * t64).sin_cos();
        feat[base + 2] = st as f32;
        feat[base + 3] = ct as f32;

        let (ss, cs) = (w * s64).sin_cos();
        feat[base + 4] = ss as f32;
        feat[base + 5] = cs as f32;
        dfeat[base + 4] = (-w * cs) as f32;
        dfeat[base + 5] = (w * ss) as f32;
    }

    (feat, dfeat)
}

fn temporal_pos_encoding(t_frames: usize, d_hidden: usize) -> Vec<f32> {
    let mut pe = vec![0.0_f32; t_frames * d_hidden];
    let denom_t = (t_frames.max(2) - 1) as f64;
    for t in 0..t_frames {
        let pos = (t as f64) / denom_t;
        for c in (0..d_hidden).step_by(2) {
            let freq = PI * (1.0 + (c as f64) * 0.5);
            let (s, cs) = (freq * pos).sin_cos();
            pe[t * d_hidden + c] = (0.15 * s) as f32;
            if c + 1 < d_hidden {
                pe[t * d_hidden + c + 1] = (0.15 * cs) as f32;
            }
        }
    }
    pe
}

fn transpose_ct_to_tc(x_ct: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * c];
    for ch in 0..c {
        for ti in 0..t {
            out[ti * c + ch] = x_ct[ch * t + ti];
        }
    }
    out
}

fn transpose_tc_to_ct(x_tc: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; c * t];
    for ti in 0..t {
        for ch in 0..c {
            out[ch * t + ti] = x_tc[ti * c + ch];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Dense Linear & Adam Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct FlowLinear {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl FlowLinear {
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

    /// Forward-mode linear tangent: `dy = dx @ W^T` (no bias term).
    fn forward_tangent(&self, dx: &[f32], rows: usize) -> Vec<f32> {
        let mut dy = vec![0.0_f32; rows * self.out_dim];
        sgemm_nt(
            rows,
            self.out_dim,
            self.in_dim,
            1.0,
            dx,
            self.in_dim,
            &self.w,
            self.in_dim,
            0.0,
            &mut dy,
            self.out_dim,
        );
        dy
    }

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
        adam_update(&mut self.w, &mut self.m_w, &mut self.v_w, dw, lr, step, clip_scale);
        adam_update(&mut self.b, &mut self.m_b, &mut self.v_b, db, lr, step, clip_scale);
    }
}

fn adam_update(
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
// Temporal FiLM-Conv Residual Block
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AudioFlowBlock {
    dim: usize,
    w_gamma: FlowLinear,
    w_beta: FlowLinear,
    /// Depthwise 1D temporal convolution `[dim, 3]` (kernel size 3, padding 1).
    dw_conv: Vec<f32>,
    m_dw: Vec<f32>,
    v_dw: Vec<f32>,
    mlp_w1: FlowLinear,
    mlp_w2: FlowLinear,
}

struct BlockCache {
    h_in: Vec<f32>,
    gamma: Vec<f32>,
    u_mod: Vec<f32>,
    m_conv: Vec<f32>,
    pre1: Vec<f32>,
    act1: Vec<f32>,
}

struct BlockGrads {
    dw_gamma: Vec<f32>,
    db_gamma: Vec<f32>,
    dw_beta: Vec<f32>,
    db_beta: Vec<f32>,
    d_dw_conv: Vec<f32>,
    dw_1: Vec<f32>,
    db_1: Vec<f32>,
    dw_2: Vec<f32>,
    db_2: Vec<f32>,
}

impl BlockGrads {
    fn norm_sq(&self) -> f32 {
        norm_sq(&self.dw_gamma)
            + norm_sq(&self.db_gamma)
            + norm_sq(&self.dw_beta)
            + norm_sq(&self.db_beta)
            + norm_sq(&self.d_dw_conv)
            + norm_sq(&self.dw_1)
            + norm_sq(&self.db_1)
            + norm_sq(&self.dw_2)
            + norm_sq(&self.db_2)
    }
}

impl AudioFlowBlock {
    fn new(dim: usize, rng: &mut SplitMix64) -> Self {
        // Initialize depthwise conv at pointwise temporal identity [0.0, 1.0, 0.0]
        // so frame-wise Gaussian noise x_0[t] is never smeared before the MLP learns context.
        let mut dw_conv = vec![0.0_f32; dim * 3];
        for c in 0..dim {
            dw_conv[c * 3] = 0.0;
            dw_conv[c * 3 + 1] = 1.0;
            dw_conv[c * 3 + 2] = 0.0;
        }
        Self {
            dim,
            w_gamma: FlowLinear::new(dim, dim, 0.1, rng),
            w_beta: FlowLinear::new(dim, dim, 0.1, rng),
            m_dw: vec![0.0; dim * 3],
            v_dw: vec![0.0; dim * 3],
            dw_conv,
            mlp_w1: FlowLinear::new(dim, dim * 2, 0.8, rng),
            mlp_w2: FlowLinear::new(dim * 2, dim, 0.3, rng),
        }
    }

    fn depthwise_conv3(&self, u: &[f32], t_frames: usize) -> Vec<f32> {
        let d = self.dim;
        let mut out = vec![0.0_f32; t_frames * d];
        for t in 0..t_frames {
            for c in 0..d {
                let w0 = self.dw_conv[c * 3];
                let w1 = self.dw_conv[c * 3 + 1];
                let w2 = self.dw_conv[c * 3 + 2];
                let v_prev = if t > 0 { u[(t - 1) * d + c] } else { u[t * d + c] };
                let v_cur = u[t * d + c];
                let v_next = if t + 1 < t_frames {
                    u[(t + 1) * d + c]
                } else {
                    u[t * d + c]
                };
                out[t * d + c] = w0 * v_prev + w1 * v_cur + w2 * v_next;
            }
        }
        out
    }

    fn forward_with_jvp(
        &self,
        h: &[f32],
        dh: Option<&[f32]>,
        cond: &[f32],
        dcond: Option<&[f32]>,
        t_frames: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>, BlockCache) {
        let d = self.dim;
        let gamma = self.w_gamma.forward(cond, 1);
        let beta = self.w_beta.forward(cond, 1);

        let mut u_mod = vec![0.0_f32; t_frames * d];
        for t in 0..t_frames {
            for c in 0..d {
                u_mod[t * d + c] = h[t * d + c] * (1.0 + gamma[c]) + beta[c];
            }
        }
        let m_conv = self.depthwise_conv3(&u_mod, t_frames);
        let pre1 = self.mlp_w1.forward(&m_conv, t_frames);
        let act1: Vec<f32> = pre1.iter().map(|&v| silu(v)).collect();
        let delta = self.mlp_w2.forward(&act1, t_frames);

        let mut h_out = vec![0.0_f32; t_frames * d];
        for i in 0..(t_frames * d) {
            h_out[i] = h[i] + delta[i];
        }

        let dh_out = if let (Some(dh_in), Some(dc)) = (dh, dcond) {
            let dgamma = self.w_gamma.forward_tangent(dc, 1);
            let dbeta = self.w_beta.forward_tangent(dc, 1);
            let mut du_mod = vec![0.0_f32; t_frames * d];
            for t in 0..t_frames {
                for c in 0..d {
                    du_mod[t * d + c] =
                        dh_in[t * d + c] * (1.0 + gamma[c]) + h[t * d + c] * dgamma[c] + dbeta[c];
                }
            }
            let dm_conv = self.depthwise_conv3(&du_mod, t_frames);
            let dpre1 = self.mlp_w1.forward_tangent(&dm_conv, t_frames);
            let dact1: Vec<f32> = dpre1
                .iter()
                .zip(pre1.iter())
                .map(|(&dp, &p)| dp * silu_deriv(p))
                .collect();
            let ddelta = self.mlp_w2.forward_tangent(&dact1, t_frames);
            let mut out_t = vec![0.0_f32; t_frames * d];
            for i in 0..(t_frames * d) {
                out_t[i] = dh_in[i] + ddelta[i];
            }
            Some(out_t)
        } else {
            None
        };

        (
            h_out,
            dh_out,
            BlockCache {
                h_in: h.to_vec(),
                gamma,
                u_mod,
                m_conv,
                pre1,
                act1,
            },
        )
    }

    fn backward(
        &self,
        cache: &BlockCache,
        cond: &[f32],
        dh_out: &[f32],
        t_frames: usize,
    ) -> (Vec<f32>, Vec<f32>, BlockGrads) {
        let d = self.dim;
        let (d_act1, dw_2, db_2) = self.mlp_w2.backward(&cache.act1, dh_out, t_frames);
        let d_pre1: Vec<f32> = d_act1
            .iter()
            .zip(cache.pre1.iter())
            .map(|(&g, &p)| g * silu_deriv(p))
            .collect();
        let (d_m_conv, dw_1, db_1) = self.mlp_w1.backward(&cache.m_conv, &d_pre1, t_frames);

        // Exact backward of depthwise replicate-padded conv3
        let mut d_u_mod = vec![0.0_f32; t_frames * d];
        let mut d_dw_conv = vec![0.0_f32; d * 3];
        for t in 0..t_frames {
            let t_prev = t.saturating_sub(1);
            let t_next = (t + 1).min(t_frames - 1);
            for c in 0..d {
                let gm = d_m_conv[t * d + c];
                let w0 = self.dw_conv[c * 3];
                let w1 = self.dw_conv[c * 3 + 1];
                let w2 = self.dw_conv[c * 3 + 2];
                d_dw_conv[c * 3] += gm * cache.u_mod[t_prev * d + c];
                d_dw_conv[c * 3 + 1] += gm * cache.u_mod[t * d + c];
                d_dw_conv[c * 3 + 2] += gm * cache.u_mod[t_next * d + c];
                d_u_mod[t_prev * d + c] += gm * w0;
                d_u_mod[t * d + c] += gm * w1;
                d_u_mod[t_next * d + c] += gm * w2;
            }
        }

        let mut d_gamma = vec![0.0_f32; d];
        let mut d_beta = vec![0.0_f32; d];
        let mut dh_in = vec![0.0_f32; t_frames * d];
        for t in 0..t_frames {
            for c in 0..d {
                let gu = d_u_mod[t * d + c];
                d_gamma[c] += gu * cache.h_in[t * d + c];
                d_beta[c] += gu;
                dh_in[t * d + c] = dh_out[t * d + c] + gu * (1.0 + cache.gamma[c]);
            }
        }

        let (dc_g, dw_gamma, db_gamma) = self.w_gamma.backward(cond, &d_gamma, 1);
        let (dc_b, dw_beta, db_beta) = self.w_beta.backward(cond, &d_beta, 1);
        let d_cond: Vec<f32> = dc_g.iter().zip(dc_b.iter()).map(|(&a, &b)| a + b).collect();

        (
            dh_in,
            d_cond,
            BlockGrads {
                dw_gamma,
                db_gamma,
                dw_beta,
                db_beta,
                d_dw_conv,
                dw_1,
                db_1,
                dw_2,
                db_2,
            },
        )
    }

    fn adam_step(&mut self, g: &BlockGrads, lr: f32, step: usize, clip_scale: f32) {
        self.w_gamma
            .adam_step(&g.dw_gamma, &g.db_gamma, lr, step, clip_scale);
        self.w_beta
            .adam_step(&g.dw_beta, &g.db_beta, lr, step, clip_scale);
        adam_update(
            &mut self.dw_conv,
            &mut self.m_dw,
            &mut self.v_dw,
            &g.d_dw_conv,
            lr,
            step,
            clip_scale,
        );
        self.mlp_w1
            .adam_step(&g.dw_1, &g.db_1, lr, step, clip_scale);
        self.mlp_w2
            .adam_step(&g.dw_2, &g.db_2, lr, step, clip_scale);
    }
}

#[inline]
fn norm_sq(x: &[f32]) -> f32 {
    x.iter().map(|&v| v * v).sum()
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

// ---------------------------------------------------------------------------
// AudioMeanFlowConfig, Metrics, WaveformDecoder & AudioMeanFlowSynthesizer
// ---------------------------------------------------------------------------

/// Configuration for [`AudioMeanFlowSynthesizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioMeanFlowConfig {
    /// Continuous audio latent channel count `C_a` (codec channels or Mel bands).
    pub latent_dim: usize,
    /// Conditioning vector dimension `d_cond` (e.g., Audio-JEPA embedding vector).
    pub cond_dim: usize,
    /// Internal hidden channel width.
    pub hidden_dim: usize,
    /// Number of temporal FiLM-Conv residual blocks.
    pub num_layers: usize,
    /// Probability of sampling boundary `r == t` (standard Rectified Flow).
    pub flow_ratio: f32,
    /// Adaptive L2 loss exponent `p` (`0.0` = unweighted MSE, `0.5`–`1.0` = MeanFlow adaptive).
    pub adaptive_p: f32,
    /// Stability floor `c > 0` for adaptive weighting.
    pub adaptive_c: f32,
    /// Symmetric clip magnitude on the analytical JVP vector (`<= 0` disables clipping).
    pub jvp_clip: f32,
    /// Deterministic PRNG initialization seed.
    pub seed: u64,
}

impl Default for AudioMeanFlowConfig {
    fn default() -> Self {
        Self {
            latent_dim: 32,
            cond_dim: 32,
            hidden_dim: 64,
            num_layers: 2,
            flow_ratio: 0.25,
            adaptive_p: 0.5,
            adaptive_c: 1e-3,
            jvp_clip: 10.0,
            seed: 0xF10B_A0D1,
        }
    }
}

impl AudioMeanFlowConfig {
    pub fn validate(&self) -> Result<()> {
        if self.latent_dim == 0 || self.cond_dim == 0 || self.hidden_dim == 0 {
            return Err(AudioError::InvalidConfig(
                "latent_dim, cond_dim, and hidden_dim must be > 0".to_string(),
            ));
        }
        if self.num_layers == 0 {
            return Err(AudioError::InvalidConfig(
                "num_layers must be >= 1".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.flow_ratio) {
            return Err(AudioError::InvalidConfig(format!(
                "flow_ratio must lie in [0, 1], got {}",
                self.flow_ratio
            )));
        }
        if self.adaptive_c <= 0.0 || !self.adaptive_c.is_finite() {
            return Err(AudioError::InvalidConfig(
                "adaptive_c must be finite and > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Scalar diagnostics returned by [`AudioMeanFlowSynthesizer::train_step`].
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AudioMeanFlowMetrics {
    /// Adaptive stop-gradient MeanFlow PDE loss.
    pub loss: f32,
    /// Unweighted mean squared error `mean((u_pred - u_tgt)^2)`.
    pub raw_mse: f32,
    /// Sampled start time `r in [0, 1]`.
    pub r: f32,
    /// Sampled target time `t in [r, 1]`.
    pub t: f32,
    /// RMS magnitude of the analytical forward-mode JVP `v·∇u + ∂_r u`.
    pub jvp_rms: f32,
    /// Pre-clip Euclidean parameter gradient norm.
    pub grad_norm: f32,
}

/// Waveform actualization backend converting generated continuous audio latents
/// `[C_a, T_a]` into a time-domain waveform.
pub enum WaveformDecoder<'a> {
    /// Direct neural decoding via [`ContinuousAudioCodec::decode`].
    Codec(&'a ContinuousAudioCodec),
    /// Log-Mel inversion followed by Type-II **Anderson-Accelerated Griffin–Lim** phase retrieval.
    MelAndersonGriffinLim {
        mel_bank: &'a MelFilterbank,
        stft_cfg: StftConfig,
        max_iters: usize,
        target_sc: f32,
        history_m: usize,
    },
}

struct FlowForwardCache {
    x_tc: Vec<f32>,
    tau_feat: [f32; TIME_FEAT_DIM],
    cond_pre: Vec<f32>,
    cond_act: Vec<f32>,
    block_caches: Vec<BlockCache>,
    h_final: Vec<f32>,
}

/// 1–2 Step Start-Anchored Forward Audio MeanFlow Synthesizer.
#[derive(Debug, Clone)]
pub struct AudioMeanFlowSynthesizer {
    pub config: AudioMeanFlowConfig,
    cond_proj: FlowLinear,
    time_proj: FlowLinear,
    in_proj: FlowLinear,
    blocks: Vec<AudioFlowBlock>,
    out_proj: FlowLinear,
    step_count: usize,
}

impl AudioMeanFlowSynthesizer {
    /// Construct a new [`AudioMeanFlowSynthesizer`] from `config`.
    pub fn new(config: AudioMeanFlowConfig) -> Result<Self> {
        config.validate()?;
        let mut rng = SplitMix64::new(config.seed);
        let d = config.hidden_dim;
        let cond_proj = FlowLinear::new(config.cond_dim, d, 0.8, &mut rng);
        let time_proj = FlowLinear::new(TIME_FEAT_DIM, d, 0.8, &mut rng);
        let in_proj = FlowLinear::new(config.latent_dim, d, 0.9, &mut rng);
        let mut blocks = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            blocks.push(AudioFlowBlock::new(d, &mut rng));
        }
        let out_proj = FlowLinear::new(d, config.latent_dim, 0.35, &mut rng);
        Ok(Self {
            config,
            cond_proj,
            time_proj,
            in_proj,
            blocks,
            out_proj,
            step_count: 0,
        })
    }

    /// Evaluate the start-anchored forward average velocity `u_fwd(x_r, r, t, z_cond)`
    /// (`[C_a, T_a]`), optionally also returning the **exact analytical forward-mode JVP**
    /// `v · ∇_x u_fwd(x_r, r, t) + ∂_r u_fwd(x_r, r, t)` when `v_ct` is `Some`.
    pub fn forward_velocity_and_jvp(
        &self,
        x_ct: &[f32],
        v_ct: Option<&[f32]>,
        r: f32,
        t: f32,
        z_cond: &[f32],
        t_frames: usize,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (u_ct, jvp_ct, _cache) =
            self.forward_cached(x_ct, v_ct, r, t, z_cond, t_frames)?;
        Ok((u_ct, jvp_ct))
    }

    fn forward_cached(
        &self,
        x_ct: &[f32],
        v_ct: Option<&[f32]>,
        r: f32,
        t: f32,
        z_cond: &[f32],
        t_frames: usize,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>, FlowForwardCache)> {
        let c_a = self.config.latent_dim;
        if x_ct.len() != c_a * t_frames {
            return Err(AudioError::DimensionMismatch {
                expected: c_a * t_frames,
                actual: x_ct.len(),
                context: "AudioMeanFlowSynthesizer x_ct".to_string(),
            });
        }
        if z_cond.len() != self.config.cond_dim {
            return Err(AudioError::DimensionMismatch {
                expected: self.config.cond_dim,
                actual: z_cond.len(),
                context: "AudioMeanFlowSynthesizer z_cond".to_string(),
            });
        }
        if let Some(v) = v_ct {
            if v.len() != c_a * t_frames {
                return Err(AudioError::DimensionMismatch {
                    expected: c_a * t_frames,
                    actual: v.len(),
                    context: "AudioMeanFlowSynthesizer v_ct".to_string(),
                });
            }
        }

        let d = self.config.hidden_dim;
        let x_tc = transpose_ct_to_tc(x_ct, c_a, t_frames);
        let (tau_feat, d_tau_dr) = time_features_and_dr(r, t);

        let c_from_z = self.cond_proj.forward(z_cond, 1);
        let c_from_t = self.time_proj.forward(&tau_feat, 1);
        let mut cond_pre = vec![0.0_f32; d];
        let mut cond_act = vec![0.0_f32; d];
        for i in 0..d {
            let p = c_from_z[i] + c_from_t[i];
            cond_pre[i] = p;
            cond_act[i] = silu(p);
        }

        let d_cond_act = if v_ct.is_some() {
            let dc_pre = self.time_proj.forward_tangent(&d_tau_dr, 1);
            let out: Vec<f32> = dc_pre
                .iter()
                .zip(cond_pre.iter())
                .map(|(&dp, &p)| dp * silu_deriv(p))
                .collect();
            Some(out)
        } else {
            None
        };

        let pe = temporal_pos_encoding(t_frames, d);
        let mut h = self.in_proj.forward(&x_tc, t_frames);
        for i in 0..(t_frames * d) {
            h[i] += pe[i];
        }
        let mut dh = v_ct.map(|v| {
            let v_tc = transpose_ct_to_tc(v, c_a, t_frames);
            self.in_proj.forward_tangent(&v_tc, t_frames)
        });

        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (h_next, dh_next, bcache) = blk.forward_with_jvp(
                &h,
                dh.as_deref(),
                &cond_act,
                d_cond_act.as_deref(),
                t_frames,
            );
            h = h_next;
            dh = dh_next;
            block_caches.push(bcache);
        }

        let u_tc = self.out_proj.forward(&h, t_frames);
        let u_ct = transpose_tc_to_ct(&u_tc, t_frames, c_a);
        let jvp_ct = dh.map(|dh_fin| {
            let du_tc = self.out_proj.forward_tangent(&dh_fin, t_frames);
            transpose_tc_to_ct(&du_tc, t_frames, c_a)
        });

        Ok((
            u_ct,
            jvp_ct,
            FlowForwardCache {
                x_tc,
                tau_feat,
                cond_pre,
                cond_act,
                block_caches,
                h_final: h,
            },
        ))
    }

    /// Sample a start-anchored time pair `(r, t)` with `0 <= r <= t <= 1`.
    fn sample_r_t(&self, rng: &mut SplitMix64) -> (f32, f32) {
        let sample_logit_t = |r_gen: &mut SplitMix64| -> f32 {
            let z = -0.4 + 1.0 * r_gen.next_normal_f32();
            sigmoid_f32(z).clamp(1e-3, 0.95)
        };
        let a = sample_logit_t(rng);
        if rng.next_f32_01() < self.config.flow_ratio {
            return (a, a);
        }
        let b = sample_logit_t(rng);
        if a <= b {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// Execute one exact analytical **Start-Anchored Forward MeanFlow** training step on a
    /// clean continuous audio latent `x1_ct [C_a, T_a]` conditioned on `z_cond [d_cond]`.
    pub fn train_step(
        &mut self,
        x1_ct: &[f32],
        z_cond: &[f32],
        t_frames: usize,
        lr: f32,
        seed: u64,
    ) -> Result<AudioMeanFlowMetrics> {
        self.train_batch_step(&[(x1_ct, z_cond)], t_frames, lr, seed)
    }

    /// Execute one mini-batch **Start-Anchored Forward MeanFlow** training step over a slice of
    /// `(x1_ct, z_cond)` pairs, averaging exact analytical parameter gradients before the Adam update.
    pub fn train_batch_step(
        &mut self,
        batch: &[(&[f32], &[f32])],
        t_frames: usize,
        lr: f32,
        seed: u64,
    ) -> Result<AudioMeanFlowMetrics> {
        if batch.is_empty() {
            return Err(AudioError::InvalidConfig(
                "AudioMeanFlowSynthesizer::train_batch_step requires non-empty batch".to_string(),
            ));
        }
        let c_a = self.config.latent_dim;
        let len = c_a * t_frames;
        let b_size = batch.len();
        let inv_b = 1.0_f32 / (b_size as f32);

        let mut acc_dw_out = vec![0.0_f32; self.out_proj.w.len()];
        let mut acc_db_out = vec![0.0_f32; self.out_proj.b.len()];
        let mut acc_dw_in = vec![0.0_f32; self.in_proj.w.len()];
        let mut acc_db_in = vec![0.0_f32; self.in_proj.b.len()];
        let mut acc_dw_cond = vec![0.0_f32; self.cond_proj.w.len()];
        let mut acc_db_cond = vec![0.0_f32; self.cond_proj.b.len()];
        let mut acc_dw_time = vec![0.0_f32; self.time_proj.w.len()];
        let mut acc_db_time = vec![0.0_f32; self.time_proj.b.len()];
        let mut acc_blks: Vec<BlockGrads> = self
            .blocks
            .iter()
            .map(|b| BlockGrads {
                dw_gamma: vec![0.0; b.w_gamma.w.len()],
                db_gamma: vec![0.0; b.w_gamma.b.len()],
                dw_beta: vec![0.0; b.w_beta.w.len()],
                db_beta: vec![0.0; b.w_beta.b.len()],
                d_dw_conv: vec![0.0; b.dw_conv.len()],
                dw_1: vec![0.0; b.mlp_w1.w.len()],
                db_1: vec![0.0; b.mlp_w1.b.len()],
                dw_2: vec![0.0; b.mlp_w2.w.len()],
                db_2: vec![0.0; b.mlp_w2.b.len()],
            })
            .collect();

        let mut rng = SplitMix64::new(seed ^ ((self.step_count as u64).wrapping_mul(0x9E37_79B9)));
        let mut total_loss = 0.0_f32;
        let mut total_mse = 0.0_f32;
        let mut total_jvp_rms = 0.0_f32;
        let mut last_r = 0.0_f32;
        let mut last_t = 0.0_f32;

        for &(x1_ct, z_cond) in batch {
            if x1_ct.len() != len {
                return Err(AudioError::DimensionMismatch {
                    expected: len,
                    actual: x1_ct.len(),
                    context: "AudioMeanFlowSynthesizer::train_batch_step x1_ct".to_string(),
                });
            }
            let (r, t) = self.sample_r_t(&mut rng);
            let span = t - r;
            last_r = r;
            last_t = t;

            let x0_ct: Vec<f32> = (0..len).map(|_| rng.next_normal_f32()).collect();
            let mut x_r = vec![0.0_f32; len];
            let mut v = vec![0.0_f32; len];
            for i in 0..len {
                x_r[i] = (1.0 - r) * x0_ct[i] + r * x1_ct[i];
                v[i] = x1_ct[i] - x0_ct[i];
            }

            let need_jvp = span > 1e-6;
            let (u_pred, jvp_opt, cache) = self.forward_cached(
                &x_r,
                if need_jvp { Some(&v) } else { None },
                r,
                t,
                z_cond,
                t_frames,
            )?;

            // Start-Anchored Forward MeanFlow PDE target (stop-gradient):
            // u_tgt = v + (t - r) * clip(v · ∇_x u_fwd + ∂_r u_fwd)
            let mut u_tgt = vec![0.0_f32; len];
            let mut jvp_sq = 0.0_f64;
            if let Some(jvp) = jvp_opt.as_ref() {
                let clip = self.config.jvp_clip;
                for i in 0..len {
                    let jv = if clip > 0.0 {
                        jvp[i].clamp(-clip, clip)
                    } else {
                        jvp[i]
                    };
                    jvp_sq += (jv as f64) * (jv as f64);
                    u_tgt[i] = v[i] + span * jv;
                }
            } else {
                u_tgt.copy_from_slice(&v);
            }
            if need_jvp {
                total_jvp_rms += ((jvp_sq / (len.max(1) as f64)).sqrt() as f32) * inv_b;
            }

            let mut err_sq = 0.0_f64;
            for i in 0..len {
                let d = (u_pred[i] - u_tgt[i]) as f64;
                err_sq += d * d;
            }
            let raw_mse = (err_sq / (len.max(1) as f64)) as f32;
            let weight = if self.config.adaptive_p > 0.0 {
                1.0_f32 / (raw_mse + self.config.adaptive_c).powf(self.config.adaptive_p)
            } else {
                1.0_f32
            };
            total_mse += raw_mse * inv_b;
            total_loss += (weight * raw_mse) * inv_b;

            // Exact analytical backward pass w.r.t. u_pred (u_tgt is stop-gradient)
            let grad_scale = (2.0 * weight * inv_b) / (len.max(1) as f32);
            let du_ct: Vec<f32> = (0..len)
                .map(|i| grad_scale * (u_pred[i] - u_tgt[i]))
                .collect();
            let du_tc = transpose_ct_to_tc(&du_ct, c_a, t_frames);

            let (mut dh, dw_out, db_out) = self.out_proj.backward(&cache.h_final, &du_tc, t_frames);
            add_inplace(&mut acc_dw_out, &dw_out);
            add_inplace(&mut acc_db_out, &db_out);

            let d = self.config.hidden_dim;
            let mut d_cond_act = vec![0.0_f32; d];
            for l in (0..self.blocks.len()).rev() {
                let (dh_prev, dc_blk, bg) =
                    self.blocks[l].backward(&cache.block_caches[l], &cache.cond_act, &dh, t_frames);
                dh = dh_prev;
                for c in 0..d {
                    d_cond_act[c] += dc_blk[c];
                }
                add_inplace(&mut acc_blks[l].dw_gamma, &bg.dw_gamma);
                add_inplace(&mut acc_blks[l].db_gamma, &bg.db_gamma);
                add_inplace(&mut acc_blks[l].dw_beta, &bg.dw_beta);
                add_inplace(&mut acc_blks[l].db_beta, &bg.db_beta);
                add_inplace(&mut acc_blks[l].d_dw_conv, &bg.d_dw_conv);
                add_inplace(&mut acc_blks[l].dw_1, &bg.dw_1);
                add_inplace(&mut acc_blks[l].db_1, &bg.db_1);
                add_inplace(&mut acc_blks[l].dw_2, &bg.dw_2);
                add_inplace(&mut acc_blks[l].db_2, &bg.db_2);
            }

            let (_dx_in, dw_in, db_in) = self.in_proj.backward(&cache.x_tc, &dh, t_frames);
            add_inplace(&mut acc_dw_in, &dw_in);
            add_inplace(&mut acc_db_in, &db_in);

            let d_cond_pre: Vec<f32> = d_cond_act
                .iter()
                .zip(cache.cond_pre.iter())
                .map(|(&g, &p)| g * silu_deriv(p))
                .collect();
            let (_dz, dw_cond, db_cond) = self.cond_proj.backward(z_cond, &d_cond_pre, 1);
            let (_dtau, dw_time, db_time) = self.time_proj.backward(&cache.tau_feat, &d_cond_pre, 1);
            add_inplace(&mut acc_dw_cond, &dw_cond);
            add_inplace(&mut acc_db_cond, &db_cond);
            add_inplace(&mut acc_dw_time, &dw_time);
            add_inplace(&mut acc_db_time, &db_time);
        }

        // Global gradient norm clipping + Adam update
        let mut g_sq = norm_sq(&acc_dw_out)
            + norm_sq(&acc_db_out)
            + norm_sq(&acc_dw_in)
            + norm_sq(&acc_db_in)
            + norm_sq(&acc_dw_cond)
            + norm_sq(&acc_db_cond)
            + norm_sq(&acc_dw_time)
            + norm_sq(&acc_db_time);
        for bg in &acc_blks {
            g_sq += bg.norm_sq();
        }
        let grad_norm = g_sq.sqrt();
        let max_norm = 2.0_f32;
        let clip_scale = if grad_norm > max_norm {
            max_norm / grad_norm
        } else {
            1.0
        };

        self.step_count += 1;
        let step = self.step_count;
        self.out_proj
            .adam_step(&acc_dw_out, &acc_db_out, lr, step, clip_scale);
        for (blk, bg) in self.blocks.iter_mut().zip(acc_blks.iter()) {
            blk.adam_step(bg, lr, step, clip_scale);
        }
        self.in_proj
            .adam_step(&acc_dw_in, &acc_db_in, lr, step, clip_scale);
        self.cond_proj
            .adam_step(&acc_dw_cond, &acc_db_cond, lr, step, clip_scale);
        self.time_proj
            .adam_step(&acc_dw_time, &acc_db_time, lr, step, clip_scale);

        Ok(AudioMeanFlowMetrics {
            loss: total_loss,
            raw_mse: total_mse,
            r: last_r,
            t: last_t,
            jvp_rms: total_jvp_rms,
            grad_norm,
        })
    }

    /// Semigroup forward sampling from an explicit Gaussian noise tensor `x0_ct [C_a, T_a]`.
    ///
    /// - `n_steps == 1`: single **1-NFE** jump `x_1 = x_0 + u_fwd(x_0, 0.0, 1.0, z_cond)`.
    /// - `n_steps == 2`: **2-NFE** semigroup composition `0 -> 0.5 -> 1.0`.
    /// - `n_steps > 2`: uniform `N`-step semigroup rollout `t_k = k / N`.
    pub fn sample_latents_from_noise(
        &self,
        x0_ct: &[f32],
        z_cond: &[f32],
        t_frames: usize,
        n_steps: usize,
    ) -> Result<Vec<f32>> {
        if n_steps == 0 {
            return Err(AudioError::InvalidConfig(
                "sample_latents n_steps must be >= 1".to_string(),
            ));
        }
        let expected = self.config.latent_dim * t_frames;
        if x0_ct.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: x0_ct.len(),
                context: "sample_latents_from_noise x0_ct".to_string(),
            });
        }

        let mut x = x0_ct.to_vec();
        let dt = 1.0_f32 / (n_steps as f32);
        for k in 0..n_steps {
            let r = (k as f32) * dt;
            let t = if k + 1 == n_steps {
                1.0_f32
            } else {
                ((k + 1) as f32) * dt
            };
            let (u, _) = self.forward_velocity_and_jvp(&x, None, r, t, z_cond, t_frames)?;
            let span = t - r;
            for i in 0..expected {
                x[i] += span * u[i];
            }
        }
        Ok(x)
    }

    /// Sample continuous audio latents `[C_a, T_a]` in `n_steps` NFE (`1` or `2` typical)
    /// conditioned on `z_cond ∈ R^{d_cond}` using deterministic initial Gaussian noise.
    pub fn sample_latents(
        &self,
        z_cond: &[f32],
        t_frames: usize,
        n_steps: usize,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let len = self.config.latent_dim * t_frames;
        let mut rng = SplitMix64::new(seed);
        let x0: Vec<f32> = (0..len).map(|_| rng.next_normal_f32()).collect();
        self.sample_latents_from_noise(&x0, z_cond, t_frames, n_steps)
    }

    /// Generate continuous audio latents in `n_steps` NFE and actualize them into a
    /// time-domain waveform via either [`ContinuousAudioCodec`] or
    /// **Mel + Anderson-Accelerated Griffin–Lim**.
    pub fn synthesize_waveform(
        &self,
        z_cond: &[f32],
        t_frames: usize,
        n_steps: usize,
        seed: u64,
        decoder: &WaveformDecoder<'_>,
    ) -> Result<Vec<f32>> {
        let latents = self.sample_latents(z_cond, t_frames, n_steps, seed)?;
        match decoder {
            WaveformDecoder::Codec(codec) => codec.decode(&latents, t_frames),
            WaveformDecoder::MelAndersonGriffinLim {
                mel_bank,
                stft_cfg,
                max_iters,
                target_sc,
                history_m,
            } => {
                let mag = mel_bank.invert_log_mel_ct(&latents, t_frames)?;
                let expected_len = t_frames.saturating_sub(1) * stft_cfg.hop_length;
                let gl = anderson_griffin_lim(
                    &mag,
                    t_frames,
                    stft_cfg,
                    Some(expected_len.max(stft_cfg.hop_length)),
                    *max_iters,
                    *target_sc,
                    *history_m,
                    seed ^ 0xA611_F001,
                )?;
                Ok(gl.waveform)
            }
        }
    }

    /// Generate and peak-normalize an [`AudioBuffer`] ready for WAV export.
    pub fn synthesize_audio_buffer(
        &self,
        z_cond: &[f32],
        t_frames: usize,
        n_steps: usize,
        seed: u64,
        sample_rate: u32,
        decoder: &WaveformDecoder<'_>,
    ) -> Result<AudioBuffer> {
        let wav = self.synthesize_waveform(z_cond, t_frames, n_steps, seed, decoder)?;
        Ok(AudioBuffer::mono(sample_rate, wav).peak_normalize(0.85))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ContinuousAudioCodecConfig;

    #[test]
    fn test_meanflow_analytical_jvp_matches_central_finite_differences() {
        let cfg = AudioMeanFlowConfig {
            latent_dim: 8,
            cond_dim: 8,
            hidden_dim: 16,
            num_layers: 2,
            ..AudioMeanFlowConfig::default()
        };
        let model = AudioMeanFlowSynthesizer::new(cfg).unwrap();
        let t_frames = 6;
        let mut rng = SplitMix64::new(0x1234_5678);
        let x: Vec<f32> = (0..8 * t_frames).map(|_| rng.next_normal_f32() * 0.5).collect();
        let v: Vec<f32> = (0..8 * t_frames).map(|_| rng.next_normal_f32() * 0.5).collect();
        let z_cond: Vec<f32> = (0..8).map(|_| rng.next_normal_f32()).collect();
        let r = 0.35_f32;
        let t = 0.85_f32;

        let (_u, jvp_exact) = model
            .forward_velocity_and_jvp(&x, Some(&v), r, t, &z_cond, t_frames)
            .unwrap();
        let jvp_exact = jvp_exact.unwrap();

        let eps = 1e-3_f32;
        let xp: Vec<f32> = x.iter().zip(v.iter()).map(|(&xi, &vi)| xi + eps * vi).collect();
        let xm: Vec<f32> = x.iter().zip(v.iter()).map(|(&xi, &vi)| xi - eps * vi).collect();
        let (up, _) = model
            .forward_velocity_and_jvp(&xp, None, r + eps, t, &z_cond, t_frames)
            .unwrap();
        let (um, _) = model
            .forward_velocity_and_jvp(&xm, None, r - eps, t, &z_cond, t_frames)
            .unwrap();

        let mut max_err = 0.0_f32;
        for i in 0..jvp_exact.len() {
            let fd = (up[i] - um[i]) / (2.0 * eps);
            max_err = max_err.max((fd - jvp_exact[i]).abs());
        }
        assert!(
            max_err < 2e-3,
            "Analytical forward-mode JVP diverged from central FD: max_err={max_err}"
        );
    }

    #[test]
    fn test_meanflow_1nfe_and_2nfe_synthesis_learns_conditioned_audio_latents() {
        let cfg = AudioMeanFlowConfig {
            latent_dim: 12,
            cond_dim: 8,
            hidden_dim: 32,
            num_layers: 2,
            flow_ratio: 0.3,
            adaptive_p: 0.5,
            adaptive_c: 1e-2,
            jvp_clip: 5.0,
            seed: 99,
        };
        let mut synth = AudioMeanFlowSynthesizer::new(cfg.clone()).unwrap();
        let t_frames = 10usize;

        // Two distinct semantic prototypes (e.g., low vowel vs bright harmonic chord)
        let mut cond_a = vec![0.0_f32; cfg.cond_dim];
        cond_a[0] = 1.5;
        cond_a[1] = -1.0;
        let mut cond_b = vec![0.0_f32; cfg.cond_dim];
        cond_b[0] = -1.5;
        cond_b[2] = 1.5;

        let mut target_a = vec![0.0_f32; cfg.latent_dim * t_frames];
        let mut target_b = vec![0.0_f32; cfg.latent_dim * t_frames];
        for c in 0..cfg.latent_dim {
            for t in 0..t_frames {
                target_a[c * t_frames + t] = if c < 6 { 1.0 } else { -0.5 };
                target_b[c * t_frames + t] = if c >= 6 { 1.0 } else { -0.5 };
            }
        }

        let mut loss_start = 0.0_f32;
        let mut loss_end = 0.0_f32;
        let batch = [
            (target_a.as_slice(), cond_a.as_slice()),
            (target_b.as_slice(), cond_b.as_slice()),
            (target_a.as_slice(), cond_a.as_slice()),
            (target_b.as_slice(), cond_b.as_slice()),
        ];
        for step in 0..180usize {
            let m = synth
                .train_batch_step(&batch, t_frames, 5.0e-3, 1000 + step as u64)
                .unwrap();
            if step < 10 {
                loss_start += m.raw_mse / 10.0;
            }
            if step >= 170 {
                loss_end += m.raw_mse / 10.0;
            }
        }
        assert!(
            loss_end < loss_start * 0.35,
            "Audio MeanFlow MSE did not drop sufficiently: start={loss_start:.4}, end={loss_end:.4}"
        );

        let gen_1nfe = synth.sample_latents(&cond_a, t_frames, 1, 777).unwrap();
        let gen_2nfe = synth.sample_latents(&cond_a, t_frames, 2, 777).unwrap();
        let cos = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb).max(1e-12)) as f32
        };
        let cos_1 = cos(&gen_1nfe, &target_a);
        let cos_2 = cos(&gen_2nfe, &target_a);
        assert!(cos_1 > 0.75, "1-NFE cosine to target A too low: {cos_1:.3}");
        assert!(cos_2 > 0.75, "2-NFE cosine to target A too low: {cos_2:.3}");

        // Also smoke-test Codec waveform actualization
        let mut codec_cfg = ContinuousAudioCodecConfig::compact_16khz();
        codec_cfg.latent_dim = cfg.latent_dim;
        let codec = ContinuousAudioCodec::new(codec_cfg).unwrap();
        let wav = synth
            .synthesize_waveform(&cond_a, t_frames, 2, 777, &WaveformDecoder::Codec(&codec))
            .unwrap();
        assert_eq!(wav.len(), t_frames * codec.config.hop_length());
        assert!(wav.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_meanflow_backward_matches_finite_differences() {
        let cfg = AudioMeanFlowConfig {
            latent_dim: 4,
            cond_dim: 4,
            hidden_dim: 8,
            num_layers: 1,
            ..AudioMeanFlowConfig::default()
        };
        let mut model = AudioMeanFlowSynthesizer::new(cfg).unwrap();
        let t_frames = 4;
        let len = 4 * t_frames;
        let mut rng = SplitMix64::new(0xBEEF_0042);
        let x_r: Vec<f32> = (0..len).map(|_| rng.next_normal_f32() * 0.5).collect();
        let u_tgt: Vec<f32> = (0..len).map(|_| rng.next_normal_f32() * 0.5).collect();
        let z_cond: Vec<f32> = (0..4).map(|_| rng.next_normal_f32() * 0.5).collect();
        let r = 0.25_f32;
        let t = 0.75_f32;

        let (u_pred, _, cache) = model
            .forward_cached(&x_r, None, r, t, &z_cond, t_frames)
            .unwrap();
        let du_ct: Vec<f32> = (0..len)
            .map(|i| (2.0 / len as f32) * (u_pred[i] - u_tgt[i]))
            .collect();
        let du_tc = transpose_ct_to_tc(&du_ct, 4, t_frames);
        let (dh, dw_out, _db_out) = model.out_proj.backward(&cache.h_final, &du_tc, t_frames);
        let (dh_in, d_cond_act, bg) =
            model.blocks[0].backward(&cache.block_caches[0], &cache.cond_act, &dh, t_frames);
        let (_, dw_in, _) = model.in_proj.backward(&cache.x_tc, &dh_in, t_frames);
        let d_cond_pre: Vec<f32> = d_cond_act
            .iter()
            .zip(cache.cond_pre.iter())
            .map(|(&g, &p)| g * silu_deriv(p))
            .collect();
        let (_, dw_cond, _) = model.cond_proj.backward(&z_cond, &d_cond_pre, 1);

        let eval_mse = |m: &AudioMeanFlowSynthesizer| -> f64 {
            let (u, _) = m
                .forward_velocity_and_jvp(&x_r, None, r, t, &z_cond, t_frames)
                .unwrap();
            let s: f64 = u
                .iter()
                .zip(u_tgt.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            s / (len as f64)
        };

        let eps = 1e-3_f32;
        let mut max_err = 0.0_f64;
        for i in (0..model.out_proj.w.len()).step_by(3) {
            let orig = model.out_proj.w[i];
            model.out_proj.w[i] = orig + eps;
            let lp = eval_mse(&model);
            model.out_proj.w[i] = orig - eps;
            let lm = eval_mse(&model);
            model.out_proj.w[i] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps as f64) - dw_out[i] as f64).abs());
        }
        for i in (0..model.blocks[0].dw_conv.len()).step_by(2) {
            let orig = model.blocks[0].dw_conv[i];
            model.blocks[0].dw_conv[i] = orig + eps;
            let lp = eval_mse(&model);
            model.blocks[0].dw_conv[i] = orig - eps;
            let lm = eval_mse(&model);
            model.blocks[0].dw_conv[i] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps as f64) - bg.d_dw_conv[i] as f64).abs());
        }
        for i in (0..model.in_proj.w.len()).step_by(3) {
            let orig = model.in_proj.w[i];
            model.in_proj.w[i] = orig + eps;
            let lp = eval_mse(&model);
            model.in_proj.w[i] = orig - eps;
            let lm = eval_mse(&model);
            model.in_proj.w[i] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps as f64) - dw_in[i] as f64).abs());
        }
        for i in (0..model.cond_proj.w.len()).step_by(3) {
            let orig = model.cond_proj.w[i];
            model.cond_proj.w[i] = orig + eps;
            let lp = eval_mse(&model);
            model.cond_proj.w[i] = orig - eps;
            let lm = eval_mse(&model);
            model.cond_proj.w[i] = orig;
            max_err = max_err.max(((lp - lm) / (2.0 * eps as f64) - dw_cond[i] as f64).abs());
        }
        assert!(
            max_err < 2e-3,
            "AudioMeanFlow backward gradient mismatch vs FD: max_err={max_err}"
        );
    }
}
