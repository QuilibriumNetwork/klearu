//! Mixture-of-Experts FFN with K-of-N expert routing.
//!
//! Replaces the dense SwiGLU MLP with N routed experts (of which top-K activate
//! per token), optional DeepSeekMoE-style always-on shared expert, normalized
//! Switch-Transformer load-balancing auxiliary loss (`min = 1.0`), ST-MoE
//! router Z-loss (`mean_i logsumexp(logits_i)^2`), optional training router
//! Gaussian jitter, and optional capacity-factor overflow dropping.
//!
//! Layout per layer:
//!   Router:        Linear(hidden, num_experts)
//!   Experts:       N × SwiGLU(hidden, expert_intermediate)
//!   Shared expert: optional always-on SwiGLU(hidden, expert_intermediate)
//!
//! Per-batch auxiliary losses:
//!   - `mean_p[e] = (1 / n) · Σ_t probs[t, e]`           (`Σ_e mean_p[e] == 1`)
//!   - `frac[e]   = (1 / (n · K)) · #{(t, ki) : pick == e}` (`Σ_e frac[e] == 1`)
//!   - `aux_loss  = N · Σ_e (mean_p[e] · frac[e])`        (uniform minimum `== 1.0`)
//!   - `z_loss    = (1 / n) · Σ_t (logsumexp(logits_t))²`

use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_atrans_b, sgemm_row_major};
use rayon::prelude::*;

use crate::error::{ImageGenError, Result};
use crate::model::{
    apply_rope_pairs_inplace, ImageTransformerConfig, LinearNoBias, RmsNorm, RopeState,
};

/// Run experts sequentially when `n <= PAR_EXPERT_TOKEN_THRESHOLD` (e.g., AR
/// single-token decode `n = 1` and small micro-batches) to avoid Rayon × BLAS
/// thread oversubscription; parallelize across experts with Rayon for `n > 16`.
const PAR_EXPERT_TOKEN_THRESHOLD: usize = 16;

/// Default deterministic seed for training router Gaussian noise when the caller
/// uses [`moe_forward_train`] instead of [`moe_forward_train_seeded`].
const DEFAULT_ROUTER_NOISE_SEED: u64 = 0x517C_C1B7_2722_0A95;

// ============================================================================
// Deterministic PRNG & activation helpers
// ============================================================================

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_gaussian_pair(state: &mut u64) -> (f32, f32) {
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    let u1 = ((splitmix64(state) >> 11) as f64 + 0.5) * INV_2_53;
    let u2 = ((splitmix64(state) >> 11) as f64) * INV_2_53;
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

fn fill_normal(buf: &mut [f32], std: f32, state: &mut u64) {
    let mut i = 0;
    while i + 1 < buf.len() {
        let (g0, g1) = next_gaussian_pair(state);
        buf[i] = g0 * std;
        buf[i + 1] = g1 * std;
        i += 2;
    }
    if i < buf.len() {
        buf[i] = next_gaussian_pair(state).0 * std;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// BLAS linear forward: `y[n, out] = x[n, in] · W^T`.
#[inline]
fn linear_forward(w: &LinearNoBias, x: &[f32], n: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), n * w.in_features);
    debug_assert_eq!(y.len(), n * w.out_features);
    if n == 0 {
        return;
    }
    sgemm_a_btrans(n, w.out_features, w.in_features, x, &w.weight, y);
}

// ============================================================================
// Configuration & parameter structs
// ============================================================================

/// Configuration for the MoE FFN.
#[derive(Debug, Clone)]
pub struct MoeFfnConfig {
    pub hidden_size: usize,
    /// Total routed experts.
    pub num_experts: usize,
    /// Active routed experts per token.
    pub top_k: usize,
    /// Each expert's SwiGLU intermediate width.
    pub expert_intermediate: usize,
    /// Load-balancing aux loss coefficient (Switch Transformer). 0.01 is typical.
    pub aux_loss_coeff: f32,
    /// Router Z-loss coefficient (ST-MoE): `mean_t (logsumexp(logits_t))^2`.
    /// Prevents router logit divergence; 0.001 is typical, 0.0 disables.
    pub z_loss_coeff: f32,
    /// Optional Gaussian exploration noise std added to router logits during
    /// training (`moe_forward_train*`). Never applied in inference (`moe_forward`).
    pub router_noise_std: f32,
    /// Enable an always-on DeepSeekMoE-style shared SwiGLU expert added to the
    /// routed experts' output.
    pub has_shared_expert: bool,
    /// Optional per-expert capacity factor (`cap = ceil(n * top_k / num_experts * cf)`).
    /// When `Some(cf)` with `cf > 0.0`, overflow token-expert slots are cleanly dropped.
    pub capacity_factor: Option<f32>,
}

impl Default for MoeFfnConfig {
    fn default() -> Self {
        Self {
            hidden_size: 512,
            num_experts: 16,
            top_k: 4,
            expert_intermediate: 352,
            aux_loss_coeff: 0.01,
            z_loss_coeff: 0.001,
            router_noise_std: 0.0,
            has_shared_expert: false,
            capacity_factor: None,
        }
    }
}

impl MoeFfnConfig {
    /// Matched to the dense baseline (`mlp_intermediate = 1408`,
    /// `hidden = 512`). 16 experts × intermediate=352, top-4 routing.
    pub fn baseline_for(hidden_size: usize, dense_mlp_intermediate: usize) -> Self {
        Self {
            hidden_size,
            num_experts: 16,
            top_k: 4,
            expert_intermediate: (dense_mlp_intermediate / 4).max(1),
            aux_loss_coeff: 0.01,
            z_loss_coeff: 0.001,
            router_noise_std: 0.0,
            has_shared_expert: false,
            capacity_factor: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.expert_intermediate == 0 {
            return Err(ImageGenError::Config(
                "MoE hidden_size and expert_intermediate must be > 0".into(),
            ));
        }
        if self.num_experts == 0 || self.top_k == 0 || self.top_k > self.num_experts {
            return Err(ImageGenError::Config(format!(
                "invalid MoE routing: top_k={} must be in 1..=num_experts ({})",
                self.top_k, self.num_experts
            )));
        }
        Ok(())
    }
}

/// One SwiGLU expert.
pub struct MoeExpert {
    pub gate: LinearNoBias,
    pub up: LinearNoBias,
    pub down: LinearNoBias,
}

impl MoeExpert {
    pub fn new(hidden: usize, intermediate: usize) -> Self {
        Self {
            gate: LinearNoBias::new(hidden, intermediate),
            up: LinearNoBias::new(hidden, intermediate),
            down: LinearNoBias::new(intermediate, hidden),
        }
    }

    /// Initialize gate, up, and down projections with fan-in scaled Gaussian weights.
    pub fn init_random(&mut self, seed: u64) {
        self.init_random_with_residual_scale(seed, 1.0);
    }

    fn init_random_with_residual_scale(&mut self, seed: u64, residual_scale: f32) {
        let mut st = seed;
        let in_std = 0.5 / (self.gate.in_features as f32).sqrt();
        let down_std = 0.5 / (self.down.in_features as f32).sqrt() * residual_scale;
        fill_normal(&mut self.gate.weight, in_std, &mut st);
        fill_normal(&mut self.up.weight, in_std, &mut st);
        fill_normal(&mut self.down.weight, down_std, &mut st);
    }
}

/// MoE FFN layer: router + N routed experts + optional always-on shared expert.
pub struct MoeFfn {
    pub config: MoeFfnConfig,
    pub router: LinearNoBias,
    pub experts: Vec<MoeExpert>,
    pub shared_expert: Option<MoeExpert>,
}

/// Type alias for [`MoeFfn`] for callers referring to the MoE layer.
pub type MoeLayer = MoeFfn;

impl MoeFfn {
    pub fn from_config(config: MoeFfnConfig) -> Self {
        let router = LinearNoBias::new(config.hidden_size, config.num_experts);
        let experts: Vec<MoeExpert> = (0..config.num_experts)
            .map(|_| MoeExpert::new(config.hidden_size, config.expert_intermediate))
            .collect();
        let shared_expert = if config.has_shared_expert {
            Some(MoeExpert::new(config.hidden_size, config.expert_intermediate))
        } else {
            None
        };
        Self {
            config,
            router,
            experts,
            shared_expert,
        }
    }

    /// Deterministic non-degenerate random initialization for router, all routed
    /// experts, and optional shared expert. Breaks symmetry cleanly so training
    /// never starts in zero-router collapse.
    pub fn init_random(&mut self, seed: u64) {
        self.init_random_with_residual_scale(seed, 1.0);
    }

    fn init_random_with_residual_scale(&mut self, seed: u64, residual_scale: f32) {
        let mut st = seed;
        // Small fan-in scaled router init gives std(logits) ~ 0.1 after RMSNorm:
        // balanced initial routing without saturating softmax.
        let router_std = 0.1 / (self.config.hidden_size.max(1) as f32).sqrt();
        fill_normal(&mut self.router.weight, router_std, &mut st);

        for (ei, exp) in self.experts.iter_mut().enumerate() {
            let exp_seed = splitmix64(&mut st) ^ ((ei as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            exp.init_random_with_residual_scale(exp_seed, residual_scale);
        }
        if let Some(shared) = &mut self.shared_expert {
            let shared_seed = splitmix64(&mut st) ^ 0xD1B5_4A32_D192_ED03;
            shared.init_random_with_residual_scale(shared_seed, residual_scale);
        }
    }

    /// Total parameters in the MoE FFN (router + routed experts + optional shared expert).
    pub fn param_count(&self) -> usize {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let m = cfg.expert_intermediate;
        let router = d * cfg.num_experts;
        let per_expert = 3 * d * m;
        let shared = usize::from(self.shared_expert.is_some()) * per_expert;
        router + cfg.num_experts * per_expert + shared
    }
}

/// Output of inference [`moe_forward`].
pub struct MoeOut {
    /// `[n_tokens, hidden_size]` — combined expert (+ optional shared expert) outputs.
    pub out: Vec<f32>,
    /// Flat `[n_tokens * top_k]` — per-token selected expert indices.
    pub picks: Vec<usize>,
    /// Flat `[n_tokens * top_k]` — per-token renormalised routing weights.
    pub weights: Vec<f32>,
    /// Normalized load-balancing auxiliary loss (minimum 1.0 at uniform routing).
    pub aux_loss: f32,
    /// Router Z-loss: `mean_t (logsumexp(logits_t))^2`.
    pub z_loss: f32,
    /// Count of token-expert assignments dropped due to `capacity_factor` overflow.
    pub dropped_tokens: usize,
}

// ============================================================================
// Routing & expert-batch kernels (shared between inference and training)
// ============================================================================

struct RoutingResult {
    probs: Vec<f32>,
    lse: Vec<f32>,
    picks: Vec<usize>,
    weights: Vec<f32>,
    top_sum: Vec<f32>,
    frac: Vec<f32>,
    aux_loss: f32,
    z_loss: f32,
    expert_indices: Vec<Vec<usize>>,
    expert_slots: Vec<Vec<usize>>,
    expert_weights: Vec<Vec<f32>>,
    dropped_tokens: usize,
}

fn route_tokens(
    ffn: &MoeFfn,
    x: &[f32],
    n: usize,
    noise_seed: Option<u64>,
) -> RoutingResult {
    let cfg = &ffn.config;
    let n_e = cfg.num_experts;
    let k = cfg.top_k;

    // 1. Router logits (+ optional deterministic Gaussian exploration noise in training).
    let mut logits = vec![0.0_f32; n * n_e];
    linear_forward(&ffn.router, x, n, &mut logits);
    if let Some(seed) = noise_seed {
        if cfg.router_noise_std > 0.0 {
            let mut st = seed;
            let std = cfg.router_noise_std;
            let mut i = 0;
            while i + 1 < logits.len() {
                let (g0, g1) = next_gaussian_pair(&mut st);
                logits[i] += g0 * std;
                logits[i + 1] += g1 * std;
                i += 2;
            }
            if i < logits.len() {
                logits[i] += next_gaussian_pair(&mut st).0 * std;
            }
        }
    }

    // 2. Softmax + exact logsumexp per token (for Z-loss).
    let mut probs = vec![0.0_f32; n * n_e];
    let mut lse = vec![0.0_f32; n];
    let mut z_sum = 0.0_f32;
    for t in 0..n {
        let row = &logits[t * n_e..(t + 1) * n_e];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        let dst = &mut probs[t * n_e..(t + 1) * n_e];
        for (i, &v) in row.iter().enumerate() {
            let p = (v - max_v).exp();
            dst[i] = p;
            sum += p;
        }
        let lse_t = if sum > 0.0 {
            let inv = 1.0 / sum;
            for p in dst.iter_mut() {
                *p *= inv;
            }
            max_v + sum.ln()
        } else {
            0.0
        };
        lse[t] = lse_t;
        z_sum += lse_t * lse_t;
    }
    let z_loss = z_sum / n as f32;

    // 3. Flat Top-K selection + renormalization (single reused scratch `idx` Vec).
    let mut picks = vec![0usize; n * k];
    let mut weights = vec![0.0_f32; n * k];
    let mut top_sum = vec![0.0_f32; n];
    let mut idx: Vec<usize> = (0..n_e).collect();
    for t in 0..n {
        let row = &probs[t * n_e..(t + 1) * n_e];
        for (i, slot) in idx.iter_mut().enumerate() {
            *slot = i;
        }
        idx.sort_unstable_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });

        let mut sum = 0.0_f32;
        let base = t * k;
        for ki in 0..k {
            let e = idx[ki];
            picks[base + ki] = e;
            sum += row[e];
        }
        if sum > 0.0 {
            top_sum[t] = sum;
            let inv_s = 1.0 / sum;
            for ki in 0..k {
                weights[base + ki] = row[picks[base + ki]] * inv_s;
            }
        } else {
            // Exact 0.0 signals constant uniform fallback -> zero router weight grad in backward.
            top_sum[t] = 0.0;
            let uniform = 1.0 / k as f32;
            for ki in 0..k {
                weights[base + ki] = uniform;
            }
        }
    }

    // 4. Normalized load-balancing aux loss (computed over pre-drop router picks
    //    so overloaded experts always receive full penalty):
    //      mean_p[e] = (1 / n) · Σ_t probs[t, e]            (sums to 1.0)
    //      frac[e]   = (1 / (n · k)) · #{(t, ki) : pick==e} (sums to 1.0)
    //      aux_loss  = n_e · Σ_e (mean_p[e] · frac[e])      (uniform min == 1.0)
    let mut mean_p = vec![0.0_f32; n_e];
    let mut frac = vec![0.0_f32; n_e];
    for t in 0..n {
        let p_row = &probs[t * n_e..(t + 1) * n_e];
        for e in 0..n_e {
            mean_p[e] += p_row[e];
        }
        let pk_row = &picks[t * k..(t + 1) * k];
        for &e in pk_row {
            frac[e] += 1.0;
        }
    }
    let inv_n = 1.0 / n as f32;
    let inv_nk = 1.0 / (n * k) as f32;
    let mut aux = 0.0_f32;
    for e in 0..n_e {
        mean_p[e] *= inv_n;
        frac[e] *= inv_nk;
        aux += mean_p[e] * frac[e];
    }
    let aux_loss = n_e as f32 * aux;

    // 5. Bucket assignments per expert (with optional capacity_factor overflow dropping).
    //    Iterate primary slots (`ki = 0`) before secondary slots (`ki = 1..k`) so
    //    tokens' top-1 picks get priority under tight capacity factors.
    let cap: Option<usize> = cfg.capacity_factor.and_then(|cf| {
        if cf > 0.0 && cf.is_finite() {
            Some((((n * k) as f32 / n_e as f32) * cf).ceil().max(1.0) as usize)
        } else {
            None
        }
    });
    let mut expert_indices: Vec<Vec<usize>> = vec![Vec::new(); n_e];
    let mut expert_slots: Vec<Vec<usize>> = vec![Vec::new(); n_e];
    let mut expert_weights: Vec<Vec<f32>> = vec![Vec::new(); n_e];
    let mut dropped_tokens = 0usize;

    for ki in 0..k {
        for t in 0..n {
            let e = picks[t * k + ki];
            if let Some(limit) = cap {
                if expert_indices[e].len() >= limit {
                    dropped_tokens += 1;
                    continue;
                }
            }
            expert_indices[e].push(t);
            expert_slots[e].push(ki);
            expert_weights[e].push(weights[t * k + ki]);
        }
    }

    RoutingResult {
        probs,
        lse,
        picks,
        weights,
        top_sum,
        frac,
        aux_loss,
        z_loss,
        expert_indices,
        expert_slots,
        expert_weights,
        dropped_tokens,
    }
}

fn run_expert_infer(exp: &MoeExpert, x: &[f32], indices: &[usize], d: usize, m: usize) -> Vec<f32> {
    let bn = indices.len();
    if bn == 0 {
        return Vec::new();
    }
    let mut x_e = vec![0.0_f32; bn * d];
    for (row, &t) in indices.iter().enumerate() {
        x_e[row * d..(row + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
    }
    let mut gate_e = vec![0.0_f32; bn * m];
    let mut up_e = vec![0.0_f32; bn * m];
    sgemm_a_btrans(bn, m, d, &x_e, &exp.gate.weight, &mut gate_e);
    sgemm_a_btrans(bn, m, d, &x_e, &exp.up.weight, &mut up_e);
    for i in 0..(bn * m) {
        gate_e[i] = silu(gate_e[i]) * up_e[i];
    }
    let mut y_e = vec![0.0_f32; bn * d];
    sgemm_a_btrans(bn, d, m, &gate_e, &exp.down.weight, &mut y_e);
    y_e
}

fn run_expert_train(
    exp: &MoeExpert,
    x: &[f32],
    indices: &[usize],
    d: usize,
    m: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let bn = indices.len();
    if bn == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let mut x_e = vec![0.0_f32; bn * d];
    for (row, &t) in indices.iter().enumerate() {
        x_e[row * d..(row + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
    }
    let mut gate_e = vec![0.0_f32; bn * m];
    let mut up_e = vec![0.0_f32; bn * m];
    sgemm_a_btrans(bn, m, d, &x_e, &exp.gate.weight, &mut gate_e);
    sgemm_a_btrans(bn, m, d, &x_e, &exp.up.weight, &mut up_e);
    let mut combo_e = vec![0.0_f32; bn * m];
    for i in 0..(bn * m) {
        combo_e[i] = silu(gate_e[i]) * up_e[i];
    }
    let mut y_e = vec![0.0_f32; bn * d];
    sgemm_a_btrans(bn, d, m, &combo_e, &exp.down.weight, &mut y_e);
    (x_e, gate_e, up_e, combo_e, y_e)
}

/// Inference MoE forward (deterministic; router exploration noise is never applied).
///
/// `x`: `[n_tokens, hidden_size]`.
pub fn moe_forward(ffn: &MoeFfn, x: &[f32], n: usize) -> Result<MoeOut> {
    let cfg = &ffn.config;
    cfg.validate()?;
    let d = cfg.hidden_size;
    let m = cfg.expert_intermediate;
    if x.len() != n * d {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{} ({} × {})", n * d, n, d),
            got: format!("{}", x.len()),
        });
    }
    if n == 0 {
        return Ok(MoeOut {
            out: Vec::new(),
            picks: Vec::new(),
            weights: Vec::new(),
            aux_loss: 0.0,
            z_loss: 0.0,
            dropped_tokens: 0,
        });
    }

    let r = route_tokens(ffn, x, n, None);

    // Run experts sequentially for small batches (`n <= 16`) to avoid Rayon × BLAS
    // oversubscription, and in parallel via Rayon for larger batches.
    let expert_outputs: Vec<Vec<f32>> = if n <= PAR_EXPERT_TOKEN_THRESHOLD {
        ffn.experts
            .iter()
            .zip(&r.expert_indices)
            .map(|(exp, idx)| run_expert_infer(exp, x, idx, d, m))
            .collect()
    } else {
        ffn.experts
            .par_iter()
            .zip(&r.expert_indices)
            .map(|(exp, idx)| run_expert_infer(exp, x, idx, d, m))
            .collect()
    };

    let mut out = vec![0.0_f32; n * d];
    for (e, y_e) in expert_outputs.iter().enumerate() {
        let indices = &r.expert_indices[e];
        let e_weights = &r.expert_weights[e];
        for (row, (&t, &w)) in indices.iter().zip(e_weights).enumerate() {
            let src = &y_e[row * d..(row + 1) * d];
            let dst = &mut out[t * d..(t + 1) * d];
            for o in 0..d {
                dst[o] += w * src[o];
            }
        }
    }

    // Optional DeepSeekMoE-style always-on shared expert.
    if let Some(shared) = &ffn.shared_expert {
        let mut gate_s = vec![0.0_f32; n * m];
        let mut up_s = vec![0.0_f32; n * m];
        sgemm_a_btrans(n, m, d, x, &shared.gate.weight, &mut gate_s);
        sgemm_a_btrans(n, m, d, x, &shared.up.weight, &mut up_s);
        for i in 0..(n * m) {
            gate_s[i] = silu(gate_s[i]) * up_s[i];
        }
        let mut y_s = vec![0.0_f32; n * d];
        sgemm_a_btrans(n, d, m, &gate_s, &shared.down.weight, &mut y_s);
        for i in 0..(n * d) {
            out[i] += y_s[i];
        }
    }

    Ok(MoeOut {
        out,
        picks: r.picks,
        weights: r.weights,
        aux_loss: r.aux_loss,
        z_loss: r.z_loss,
        dropped_tokens: r.dropped_tokens,
    })
}

// ============================================================================
// Training forward cache & backward pass
// ============================================================================

/// Contiguous per-expert forward cache for one MoE pass — zero per-token-slot
/// fragmented `Vec`s, zero duplicated output buffers, and zero re-gathering
/// during backward.
pub struct MoeFwdCache {
    /// `[n, d]` input activations.
    pub x: Vec<f32>,
    /// `[n, d]` combined MoE output (single copy).
    pub out: Vec<f32>,
    /// `[n * n_e]` post-softmax router probabilities.
    pub probs: Vec<f32>,
    /// `[n]` per-token `logsumexp(logits_t)` for exact Z-loss backward.
    pub lse: Vec<f32>,
    /// Flat `[n * k]` selected expert indices.
    pub picks: Vec<usize>,
    /// Flat `[n * k]` renormalised routing weights.
    pub weights: Vec<f32>,
    /// `[n]` exact sum of chosen raw probs (`0.0` if uniform fallback triggered).
    pub top_sum: Vec<f32>,
    /// `[n_e]` normalized assignment fraction `count[e] / (n * k)` (sums to 1.0).
    pub frac: Vec<f32>,
    /// Contiguous per-expert token indices `[n_e][bn_e]`.
    pub expert_indices: Vec<Vec<usize>>,
    /// Contiguous per-expert routing slot indices `[n_e][bn_e]`.
    pub expert_slots: Vec<Vec<usize>>,
    /// Contiguous per-expert routing weights `[n_e][bn_e]`.
    pub expert_weights: Vec<Vec<f32>>,
    /// Contiguous per-expert gathered inputs `[n_e][bn_e * d]`.
    pub expert_x: Vec<Vec<f32>>,
    /// Contiguous per-expert pre-SiLU gate activations `[n_e][bn_e * m]`.
    pub expert_gate: Vec<Vec<f32>>,
    /// Contiguous per-expert up activations `[n_e][bn_e * m]`.
    pub expert_up: Vec<Vec<f32>>,
    /// Contiguous per-expert `silu(gate) * up` activations `[n_e][bn_e * m]`.
    pub expert_combo: Vec<Vec<f32>>,
    /// Contiguous per-expert outputs `down(combo)` `[n_e][bn_e * d]`.
    pub expert_y: Vec<Vec<f32>>,
    /// Optional shared-expert pre-SiLU gate `[n * m]` (empty when disabled).
    pub shared_gate: Vec<f32>,
    /// Optional shared-expert up `[n * m]` (empty when disabled).
    pub shared_up: Vec<f32>,
    /// Optional shared-expert `silu(gate) * up` `[n * m]` (empty when disabled).
    pub shared_combo: Vec<f32>,
    /// Normalized load-balancing auxiliary loss (minimum 1.0).
    pub aux_loss: f32,
    /// Router Z-loss: `mean_t (logsumexp(logits_t))^2`.
    pub z_loss: f32,
    /// Number of dropped token-expert assignments due to `capacity_factor`.
    pub dropped_tokens: usize,
}

/// Gradient buffer for one expert.
pub struct MoeExpertGrad {
    pub gate_w: Vec<f32>,
    pub up_w: Vec<f32>,
    pub down_w: Vec<f32>,
}

impl MoeExpertGrad {
    pub fn zeros_for(e: &MoeExpert) -> Self {
        Self {
            gate_w: vec![0.0; e.gate.weight.len()],
            up_w: vec![0.0; e.up.weight.len()],
            down_w: vec![0.0; e.down.weight.len()],
        }
    }

    pub fn zero_inplace(&mut self) {
        self.gate_w.fill(0.0);
        self.up_w.fill(0.0);
        self.down_w.fill(0.0);
    }
}

/// Gradient buffer for an MoE FFN (router + N routed experts + optional shared expert).
pub struct MoeFfnGrad {
    pub router_w: Vec<f32>,
    pub experts: Vec<MoeExpertGrad>,
    pub shared_expert: Option<MoeExpertGrad>,
}

impl MoeFfnGrad {
    pub fn zeros_for(ffn: &MoeFfn) -> Self {
        Self {
            router_w: vec![0.0; ffn.router.weight.len()],
            experts: ffn.experts.iter().map(MoeExpertGrad::zeros_for).collect(),
            shared_expert: ffn.shared_expert.as_ref().map(MoeExpertGrad::zeros_for),
        }
    }

    pub fn zero_inplace(&mut self) {
        self.router_w.fill(0.0);
        for e in self.experts.iter_mut() {
            e.zero_inplace();
        }
        if let Some(s) = &mut self.shared_expert {
            s.zero_inplace();
        }
    }
}

/// Training-time MoE forward with default deterministic noise seed.
pub fn moe_forward_train(ffn: &MoeFfn, x: &[f32], n: usize) -> Result<MoeFwdCache> {
    moe_forward_train_seeded(ffn, x, n, DEFAULT_ROUTER_NOISE_SEED)
}

/// Training-time MoE forward with explicit deterministic seed for router jitter.
///
/// When `ffn.config.router_noise_std <= 0.0`, no noise is applied and outputs
/// match [`moe_forward`] identically.
pub fn moe_forward_train_seeded(
    ffn: &MoeFfn,
    x: &[f32],
    n: usize,
    noise_seed: u64,
) -> Result<MoeFwdCache> {
    let cfg = &ffn.config;
    cfg.validate()?;
    let d = cfg.hidden_size;
    let m = cfg.expert_intermediate;
    let n_e = cfg.num_experts;
    if x.len() != n * d {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{} ({} × {})", n * d, n, d),
            got: format!("{}", x.len()),
        });
    }
    if n == 0 {
        return Ok(MoeFwdCache {
            x: Vec::new(),
            out: Vec::new(),
            probs: Vec::new(),
            lse: Vec::new(),
            picks: Vec::new(),
            weights: Vec::new(),
            top_sum: Vec::new(),
            frac: vec![0.0; n_e],
            expert_indices: vec![Vec::new(); n_e],
            expert_slots: vec![Vec::new(); n_e],
            expert_weights: vec![Vec::new(); n_e],
            expert_x: vec![Vec::new(); n_e],
            expert_gate: vec![Vec::new(); n_e],
            expert_up: vec![Vec::new(); n_e],
            expert_combo: vec![Vec::new(); n_e],
            expert_y: vec![Vec::new(); n_e],
            shared_gate: Vec::new(),
            shared_up: Vec::new(),
            shared_combo: Vec::new(),
            aux_loss: 0.0,
            z_loss: 0.0,
            dropped_tokens: 0,
        });
    }

    let r = route_tokens(ffn, x, n, Some(noise_seed));

    // Contiguous per-expert forward (sequential for n <= 16, Rayon for n > 16).
    let expert_results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
        if n <= PAR_EXPERT_TOKEN_THRESHOLD {
            ffn.experts
                .iter()
                .zip(&r.expert_indices)
                .map(|(exp, idx)| run_expert_train(exp, x, idx, d, m))
                .collect()
        } else {
            ffn.experts
                .par_iter()
                .zip(&r.expert_indices)
                .map(|(exp, idx)| run_expert_train(exp, x, idx, d, m))
                .collect()
        };

    let mut expert_x = Vec::with_capacity(n_e);
    let mut expert_gate = Vec::with_capacity(n_e);
    let mut expert_up = Vec::with_capacity(n_e);
    let mut expert_combo = Vec::with_capacity(n_e);
    let mut expert_y = Vec::with_capacity(n_e);
    let mut out = vec![0.0_f32; n * d];

    for (e, (x_e, gate_e, up_e, combo_e, y_e)) in expert_results.into_iter().enumerate() {
        let indices = &r.expert_indices[e];
        let e_weights = &r.expert_weights[e];
        for (row, (&t, &w)) in indices.iter().zip(e_weights).enumerate() {
            let y_slice = &y_e[row * d..(row + 1) * d];
            let dst = &mut out[t * d..(t + 1) * d];
            for o in 0..d {
                dst[o] += w * y_slice[o];
            }
        }
        expert_x.push(x_e);
        expert_gate.push(gate_e);
        expert_up.push(up_e);
        expert_combo.push(combo_e);
        expert_y.push(y_e);
    }

    // Optional always-on shared expert.
    let (shared_gate, shared_up, shared_combo) = if let Some(shared) = &ffn.shared_expert {
        let mut gate_s = vec![0.0_f32; n * m];
        let mut up_s = vec![0.0_f32; n * m];
        sgemm_a_btrans(n, m, d, x, &shared.gate.weight, &mut gate_s);
        sgemm_a_btrans(n, m, d, x, &shared.up.weight, &mut up_s);
        let mut combo_s = vec![0.0_f32; n * m];
        for i in 0..(n * m) {
            combo_s[i] = silu(gate_s[i]) * up_s[i];
        }
        let mut y_s = vec![0.0_f32; n * d];
        sgemm_a_btrans(n, d, m, &combo_s, &shared.down.weight, &mut y_s);
        for i in 0..(n * d) {
            out[i] += y_s[i];
        }
        (gate_s, up_s, combo_s)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    Ok(MoeFwdCache {
        x: x.to_vec(),
        out,
        probs: r.probs,
        lse: r.lse,
        picks: r.picks,
        weights: r.weights,
        top_sum: r.top_sum,
        frac: r.frac,
        expert_indices: r.expert_indices,
        expert_slots: r.expert_slots,
        expert_weights: r.expert_weights,
        expert_x,
        expert_gate,
        expert_up,
        expert_combo,
        expert_y,
        shared_gate,
        shared_up,
        shared_combo,
        aux_loss: r.aux_loss,
        z_loss: r.z_loss,
        dropped_tokens: r.dropped_tokens,
    })
}

fn run_expert_backward(
    exp: &MoeExpert,
    eg: &mut MoeExpertGrad,
    indices: &[usize],
    e_weights: &[f32],
    x_e: &[f32],
    gate_e: &[f32],
    up_e: &[f32],
    combo_e: &[f32],
    grad_out: &[f32],
    d: usize,
    m: usize,
) -> Vec<f32> {
    let bn = indices.len();
    if bn == 0 {
        return Vec::new();
    }

    // Scale incoming grad_out by per-token routing weights directly into contiguous [bn, d].
    let mut grad_y_e = vec![0.0_f32; bn * d];
    for (row, (&t, &w)) in indices.iter().zip(e_weights).enumerate() {
        let dy = &grad_out[t * d..(t + 1) * d];
        let gy = &mut grad_y_e[row * d..(row + 1) * d];
        for o in 0..d {
            gy[o] = w * dy[o];
        }
    }

    // Down backward using cached contiguous `combo_e` directly (no re-gather).
    let mut grad_combo_e = vec![0.0_f32; bn * m];
    sgemm_row_major(
        bn,
        m,
        d,
        1.0,
        &grad_y_e,
        d,
        &exp.down.weight,
        m,
        0.0,
        &mut grad_combo_e,
        m,
    );
    sgemm_atrans_b(d, m, bn, 1.0, &grad_y_e, combo_e, 1.0, &mut eg.down_w);

    // SwiGLU backward over contiguous `gate_e` and `up_e`.
    let mut grad_gate_e = vec![0.0_f32; bn * m];
    let mut grad_up_e = vec![0.0_f32; bn * m];
    for i in 0..(bn * m) {
        let g = gate_e[i];
        let sg = sigmoid(g);
        let silu_g = g * sg;
        let silu_prime = sg + g * sg * (1.0 - sg);
        let gc = grad_combo_e[i];
        grad_gate_e[i] = gc * up_e[i] * silu_prime;
        grad_up_e[i] = gc * silu_g;
    }

    // Gate & up backward using cached contiguous `x_e` directly (no re-gather).
    let mut grad_x_e = vec![0.0_f32; bn * d];
    sgemm_row_major(
        bn,
        d,
        m,
        1.0,
        &grad_gate_e,
        m,
        &exp.gate.weight,
        d,
        0.0,
        &mut grad_x_e,
        d,
    );
    sgemm_row_major(
        bn,
        d,
        m,
        1.0,
        &grad_up_e,
        m,
        &exp.up.weight,
        d,
        1.0,
        &mut grad_x_e,
        d,
    );
    sgemm_atrans_b(m, d, bn, 1.0, &grad_gate_e, x_e, 1.0, &mut eg.gate_w);
    sgemm_atrans_b(m, d, bn, 1.0, &grad_up_e, x_e, 1.0, &mut eg.up_w);

    grad_x_e
}

/// MoE backward pass using `ffn.config.z_loss_coeff` for the Z-loss gradient.
///
/// - `grad_out`: `[n, d]`, gradient w.r.t. `cache.out`.
/// - `grad_aux_scalar`: gradient w.r.t. `cache.aux_loss` (typically `cfg.aux_loss_coeff`;
///   pass `0.0` to disable).
/// - `grad`: accumulator for router + routed experts + optional shared expert weight grads.
/// - `grad_x_out`: `[n, d]` output gradient w.r.t. input `x`.
pub fn moe_backward(
    ffn: &MoeFfn,
    cache: &MoeFwdCache,
    grad_out: &[f32],
    grad_aux_scalar: f32,
    grad: &mut MoeFfnGrad,
    grad_x_out: &mut [f32],
) {
    moe_backward_with_z_loss(
        ffn,
        cache,
        grad_out,
        grad_aux_scalar,
        ffn.config.z_loss_coeff,
        grad,
        grad_x_out,
    );
}

/// MoE backward pass with explicit scalar weights for both `aux_loss` and `z_loss`.
pub fn moe_backward_with_z_loss(
    ffn: &MoeFfn,
    cache: &MoeFwdCache,
    grad_out: &[f32],
    grad_aux_scalar: f32,
    grad_z_scalar: f32,
    grad: &mut MoeFfnGrad,
    grad_x_out: &mut [f32],
) {
    let cfg = &ffn.config;
    let d = cfg.hidden_size;
    let m = cfg.expert_intermediate;
    let n_e = cfg.num_experts;
    let k = cfg.top_k;
    let n = cache.x.len() / d;
    debug_assert_eq!(grad_out.len(), n * d);
    debug_assert_eq!(grad_x_out.len(), n * d);
    grad_x_out.fill(0.0);
    if n == 0 {
        return;
    }

    // 1. Compute flat `grad_w[t * k + ki] = dot(grad_out[t], expert_y[e, row])`
    //    directly from contiguous per-expert outputs (dropped slots stay 0.0).
    let mut grad_w = vec![0.0_f32; n * k];
    for e in 0..n_e {
        let indices = &cache.expert_indices[e];
        let slots = &cache.expert_slots[e];
        let y_e = &cache.expert_y[e];
        for (row, (&t, &ki)) in indices.iter().zip(slots).enumerate() {
            let dy = &grad_out[t * d..(t + 1) * d];
            let yh = &y_e[row * d..(row + 1) * d];
            let mut s = 0.0_f32;
            for o in 0..d {
                s += dy[o] * yh[o];
            }
            grad_w[t * k + ki] = s;
        }
    }

    // 2. Router probability & logit gradients (routing weights + normalized aux loss + Z-loss).
    let mut grad_logits = vec![0.0_f32; n * n_e];
    let mut grad_probs_row = vec![0.0_f32; n_e];
    let aux_scale = if grad_aux_scalar != 0.0 {
        // frac[e] = count[e] / (n * k), so sum_e frac[e] == 1.0 and
        // aux_loss = n_e * sum_e ((1/n) * sum_t p[t,e]) * frac[e].
        // Treating frac as constant (Switch Transformer convention):
        //   d(aux_loss)/d(p[t, e]) = (n_e / n) * frac[e]
        //                          = (n_e / (n * k)) * (count[e] / n).
        grad_aux_scalar * n_e as f32 / n as f32
    } else {
        0.0
    };
    let z_scale = if grad_z_scalar != 0.0 {
        // z_loss = (1 / n) * sum_t lse[t]^2,  d(lse[t])/d(logits[t, e]) = probs[t, e].
        2.0 * grad_z_scalar / n as f32
    } else {
        0.0
    };

    for t in 0..n {
        grad_probs_row.fill(0.0);

        // Renorm backward: w_ki = p_{pick_ki} / top_sum[t].
        // When top_sum[t] == 0.0, forward fell back to constant uniform weights `1/k`,
        // whose derivative w.r.t. router probs is identically zero.
        if cache.top_sum[t] > 0.0 {
            let s_inv = 1.0 / cache.top_sum[t];
            let base = t * k;
            let mut dot_gw_w = 0.0_f32;
            for ki in 0..k {
                dot_gw_w += grad_w[base + ki] * cache.weights[base + ki];
            }
            for ki in 0..k {
                let e = cache.picks[base + ki];
                grad_probs_row[e] += (grad_w[base + ki] - dot_gw_w) * s_inv;
            }
        }

        // Normalized aux-loss contribution to grad_probs.
        if aux_scale != 0.0 {
            for e in 0..n_e {
                grad_probs_row[e] += aux_scale * cache.frac[e];
            }
        }

        // Softmax backward + direct Z-loss logit gradient.
        let p_row = &cache.probs[t * n_e..(t + 1) * n_e];
        let mut p_dot_g = 0.0_f32;
        for e in 0..n_e {
            p_dot_g += p_row[e] * grad_probs_row[e];
        }
        let glog_row = &mut grad_logits[t * n_e..(t + 1) * n_e];
        let z_term = z_scale * cache.lse[t];
        for e in 0..n_e {
            glog_row[e] = p_row[e] * (grad_probs_row[e] - p_dot_g + z_term);
        }
    }

    // 3. Contiguous expert-batched BLAS backward (sequential for n <= 16, Rayon for n > 16).
    let expert_grad_x: Vec<Vec<f32>> = if n <= PAR_EXPERT_TOKEN_THRESHOLD {
        grad.experts
            .iter_mut()
            .enumerate()
            .map(|(e, eg)| {
                run_expert_backward(
                    &ffn.experts[e],
                    eg,
                    &cache.expert_indices[e],
                    &cache.expert_weights[e],
                    &cache.expert_x[e],
                    &cache.expert_gate[e],
                    &cache.expert_up[e],
                    &cache.expert_combo[e],
                    grad_out,
                    d,
                    m,
                )
            })
            .collect()
    } else {
        grad.experts
            .par_iter_mut()
            .enumerate()
            .map(|(e, eg)| {
                run_expert_backward(
                    &ffn.experts[e],
                    eg,
                    &cache.expert_indices[e],
                    &cache.expert_weights[e],
                    &cache.expert_x[e],
                    &cache.expert_gate[e],
                    &cache.expert_up[e],
                    &cache.expert_combo[e],
                    grad_out,
                    d,
                    m,
                )
            })
            .collect()
    };

    for (e, grad_x_e) in expert_grad_x.iter().enumerate() {
        for (row, &t) in cache.expert_indices[e].iter().enumerate() {
            let src = &grad_x_e[row * d..(row + 1) * d];
            let dst = &mut grad_x_out[t * d..(t + 1) * d];
            for i in 0..d {
                dst[i] += src[i];
            }
        }
    }

    // 4. Optional shared expert backward (exact SwiGLU backward added into grad_x_out).
    if let (Some(shared), Some(shared_g)) = (&ffn.shared_expert, &mut grad.shared_expert) {
        let mut grad_combo_s = vec![0.0_f32; n * m];
        sgemm_row_major(
            n,
            m,
            d,
            1.0,
            grad_out,
            d,
            &shared.down.weight,
            m,
            0.0,
            &mut grad_combo_s,
            m,
        );
        sgemm_atrans_b(
            d,
            m,
            n,
            1.0,
            grad_out,
            &cache.shared_combo,
            1.0,
            &mut shared_g.down_w,
        );

        let mut grad_gate_s = vec![0.0_f32; n * m];
        let mut grad_up_s = vec![0.0_f32; n * m];
        for i in 0..(n * m) {
            let g = cache.shared_gate[i];
            let sg = sigmoid(g);
            let silu_g = g * sg;
            let silu_prime = sg + g * sg * (1.0 - sg);
            let gc = grad_combo_s[i];
            grad_gate_s[i] = gc * cache.shared_up[i] * silu_prime;
            grad_up_s[i] = gc * silu_g;
        }

        sgemm_row_major(
            n,
            d,
            m,
            1.0,
            &grad_gate_s,
            m,
            &shared.gate.weight,
            d,
            1.0,
            grad_x_out,
            d,
        );
        sgemm_row_major(
            n,
            d,
            m,
            1.0,
            &grad_up_s,
            m,
            &shared.up.weight,
            d,
            1.0,
            grad_x_out,
            d,
        );
        sgemm_atrans_b(m, d, n, 1.0, &grad_gate_s, &cache.x, 1.0, &mut shared_g.gate_w);
        sgemm_atrans_b(m, d, n, 1.0, &grad_up_s, &cache.x, 1.0, &mut shared_g.up_w);
    }

    // 5. Router backward via BLAS:
    //    grad_router_w += grad_logits^T @ x
    //    grad_x_out    += grad_logits @ router_w
    sgemm_atrans_b(n_e, d, n, 1.0, &grad_logits, &cache.x, 1.0, &mut grad.router_w);
    sgemm_row_major(
        n,
        d,
        n_e,
        1.0,
        &grad_logits,
        n_e,
        &ffn.router.weight,
        d,
        1.0,
        grad_x_out,
        d,
    );
}

// ============================================================================
// MoE-flavored transformer
// ============================================================================

#[inline]
fn linear_fwd(w: &LinearNoBias, x: &[f32], n: usize, y: &mut [f32]) {
    sgemm_a_btrans(n, w.out_features, w.in_features, x, &w.weight, y);
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], norm: &RmsNorm, n: usize) {
    let d = norm.gamma.len();
    for t in 0..n {
        let row = &mut x[t * d..(t + 1) * d];
        let mut s = 0.0_f64;
        for &v in row.iter() {
            s += (v as f64) * (v as f64);
        }
        let inv = ((s / d as f64) + norm.eps as f64).sqrt().recip() as f32;
        for (xi, &g) in row.iter_mut().zip(norm.gamma.iter()) {
            *xi = *xi * inv * g;
        }
    }
}

/// MoE-flavored ImageBlock: dense attention + MoE FFN.
pub struct MoeImageBlock {
    pub norm_attn: RmsNorm,
    pub q_proj: LinearNoBias,
    pub k_proj: LinearNoBias,
    pub v_proj: LinearNoBias,
    pub o_proj: LinearNoBias,
    pub norm_mlp: RmsNorm,
    pub moe: MoeFfn,
}

impl MoeImageBlock {
    pub fn new(model_cfg: &ImageTransformerConfig, moe_cfg: MoeFfnConfig) -> Self {
        let d = model_cfg.hidden_size;
        Self {
            norm_attn: RmsNorm::new(d, model_cfg.rms_norm_eps),
            q_proj: LinearNoBias::new(d, d),
            k_proj: LinearNoBias::new(d, d),
            v_proj: LinearNoBias::new(d, d),
            o_proj: LinearNoBias::new(d, d),
            norm_mlp: RmsNorm::new(d, model_cfg.rms_norm_eps),
            moe: MoeFfn::from_config(moe_cfg),
        }
    }

    /// Initialize attention projections and MoE FFN deterministically.
    pub fn init_random(&mut self, seed: u64) {
        self.init_random_with_residual_scale(seed, 1.0);
    }

    fn init_random_with_residual_scale(&mut self, seed: u64, residual_scale: f32) {
        let mut st = seed;
        let d = self.q_proj.in_features.max(1) as f32;
        let attn_std = 0.5 / d.sqrt();
        let o_std = attn_std * residual_scale;
        self.norm_attn.gamma.fill(1.0);
        self.norm_mlp.gamma.fill(1.0);
        fill_normal(&mut self.q_proj.weight, attn_std, &mut st);
        fill_normal(&mut self.k_proj.weight, attn_std, &mut st);
        fill_normal(&mut self.v_proj.weight, attn_std, &mut st);
        fill_normal(&mut self.o_proj.weight, o_std, &mut st);
        let moe_seed = splitmix64(&mut st);
        self.moe
            .init_random_with_residual_scale(moe_seed, residual_scale);
    }
}

/// MoE-flavored transformer. Same I/O contract as `ImageTransformer`.
pub struct MoeImageTransformer {
    pub config: ImageTransformerConfig,
    pub moe_config: MoeFfnConfig,
    pub embed: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<MoeImageBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: LinearNoBias,
}

impl MoeImageTransformer {
    pub fn from_config(config: ImageTransformerConfig, moe_config: MoeFfnConfig) -> Self {
        let d = config.hidden_size;
        let blocks: Vec<_> = (0..config.num_layers)
            .map(|_| MoeImageBlock::new(&config, moe_config.clone()))
            .collect();
        let pos_embed = if config.use_rope_2d {
            Vec::new()
        } else {
            vec![0.0; config.max_seq_len() * d]
        };
        Self {
            embed: vec![0.0; config.unified_vocab_size() * d],
            pos_embed,
            blocks,
            final_norm: RmsNorm::new(d, config.rms_norm_eps),
            lm_head: LinearNoBias::new(d, config.vocab_image),
            config,
            moe_config,
        }
    }

    /// Deterministically initialize embeddings, attention projections, routers,
    /// experts (and optional shared experts), and LM head with residual depth
    /// scaling so training never starts in zero-router collapse.
    pub fn init_random(&mut self, seed: u64) {
        let mut st = seed;
        fill_normal(&mut self.embed, 0.02, &mut st);
        if !self.pos_embed.is_empty() {
            fill_normal(&mut self.pos_embed, 0.02, &mut st);
        }
        let residual_scale = if self.blocks.is_empty() {
            1.0
        } else {
            1.0 / (2.0 * self.blocks.len() as f32).sqrt()
        };
        for (li, blk) in self.blocks.iter_mut().enumerate() {
            let blk_seed =
                splitmix64(&mut st) ^ ((li as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            blk.init_random_with_residual_scale(blk_seed, residual_scale);
        }
        self.final_norm.gamma.fill(1.0);
        let head_std = 0.5 / (self.config.hidden_size.max(1) as f32).sqrt();
        fill_normal(&mut self.lm_head.weight, head_std, &mut st);
    }

    /// Forward pass returning `(logits, total_aux_loss, total_z_loss)`.
    pub fn forward_with_losses(&self, token_ids: &[u32]) -> Result<(Vec<f32>, f32, f32)> {
        let cfg = &self.config;
        let n = token_ids.len();
        let d = cfg.hidden_size;
        if n == 0 || n > cfg.max_seq_len() {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("1..={} tokens", cfg.max_seq_len()),
                got: format!("{n}"),
            });
        }
        let unified = cfg.unified_vocab_size();
        let (positions, _) = cfg.position_indices(token_ids, 0, None)?;
        let rope_cs = if cfg.use_rope_2d {
            let (coords, _) = cfg.rope_2d_coords(token_ids, 0, RopeState::default())?;
            Some(cfg.rope_2d_cos_sin(&coords)?)
        } else {
            None
        };

        let mut x = vec![0.0_f32; n * d];
        for (i, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= unified {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("token id < {unified}"),
                    got: format!("id={tid}"),
                });
            }
            let eoff = (tid as usize) * d;
            let dst = &mut x[i * d..(i + 1) * d];
            if cfg.use_rope_2d {
                dst.copy_from_slice(&self.embed[eoff..eoff + d]);
            } else {
                let poff = positions[i] * d;
                for k in 0..d {
                    dst[k] = self.embed[eoff + k] + self.pos_embed[poff + k];
                }
            }
        }

        let mut total_aux = 0.0_f32;
        let mut total_z = 0.0_f32;
        for blk in &self.blocks {
            let mut xn1 = x.clone();
            rms_norm_inplace(&mut xn1, &blk.norm_attn, n);
            let mut q = vec![0.0_f32; n * d];
            let mut k = vec![0.0_f32; n * d];
            let mut v = vec![0.0_f32; n * d];
            linear_fwd(&blk.q_proj, &xn1, n, &mut q);
            linear_fwd(&blk.k_proj, &xn1, n, &mut k);
            linear_fwd(&blk.v_proj, &xn1, n, &mut v);
            if let Some((ref cos, ref sin)) = rope_cs {
                apply_rope_pairs_inplace(&mut q, cos, sin, n, cfg.num_heads, cfg.head_dim());
                apply_rope_pairs_inplace(&mut k, cos, sin, n, cfg.num_heads, cfg.head_dim());
            }
            let (_, attn_out) = crate::attention::forward(cfg, &q, &k, &v, n);
            let mut o = vec![0.0_f32; n * d];
            linear_fwd(&blk.o_proj, &attn_out, n, &mut o);
            for i in 0..x.len() {
                x[i] += o[i];
            }

            let mut xn2 = x.clone();
            rms_norm_inplace(&mut xn2, &blk.norm_mlp, n);
            let moe_out = moe_forward(&blk.moe, &xn2, n)?;
            for i in 0..x.len() {
                x[i] += moe_out.out[i];
            }
            total_aux += moe_out.aux_loss;
            total_z += moe_out.z_loss;
        }

        rms_norm_inplace(&mut x, &self.final_norm, n);
        let v = cfg.vocab_image;
        let mut logits = vec![0.0_f32; n * v];
        linear_fwd(&self.lm_head, &x, n, &mut logits);
        Ok((logits, total_aux, total_z))
    }

    /// Forward pass returning `(logits, total_aux_loss)`.
    pub fn forward(&self, token_ids: &[u32]) -> Result<(Vec<f32>, f32)> {
        let (logits, total_aux, _total_z) = self.forward_with_losses(token_ids)?;
        Ok((logits, total_aux))
    }

    /// Exact active + inactive parameter count. Safe for `num_layers == 0`,
    /// skips unused `pos_embed` when `use_rope_2d == true`, and includes
    /// optional shared experts.
    pub fn param_count(&self) -> usize {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let attn_per_block = 4 * d * d + 2 * d; // q,k,v,o + 2 RMSNorms
        let blocks_params: usize = self
            .blocks
            .iter()
            .map(|b| attn_per_block + b.moe.param_count())
            .sum();
        let embed = cfg.unified_vocab_size() * d;
        let pos_embed = if cfg.use_rope_2d {
            0
        } else {
            cfg.max_seq_len() * d
        };
        let lm_head = d * cfg.vocab_image;
        let final_norm = d;
        embed + pos_embed + blocks_params + final_norm + lm_head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_moe_cfg(hidden: usize, num_experts: usize, top_k: usize, inter: usize) -> MoeFfnConfig {
        MoeFfnConfig {
            hidden_size: hidden,
            num_experts,
            top_k,
            expert_intermediate: inter,
            aux_loss_coeff: 0.01,
            z_loss_coeff: 0.0,
            router_noise_std: 0.0,
            has_shared_expert: false,
            capacity_factor: None,
        }
    }

    fn tiny_model_cfg() -> ImageTransformerConfig {
        ImageTransformerConfig {
            vocab_text: 100,
            vocab_image: 16,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_intermediate: 64,
            max_text_len: 4,
            image_grid_h: 2,
            image_grid_w: 2,
            bos_token: 100,
            sep_image_token: 101,
            eos_token: 102,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            stable_image_positions: false,
            use_rope_2d: false,
            ..ImageTransformerConfig::baseline_50m()
        }
    }

    #[test]
    fn param_count_baseline_and_edge_cases() {
        let cfg = MoeFfnConfig::baseline_for(512, 1408);
        let ffn = MoeFfn::from_config(cfg.clone());
        let p = ffn.param_count();
        assert!(p > 5_000_000 && p < 15_000_000, "expected ~8M params, got {p}");
        let dense = 3 * 512 * 1408;
        assert!(p > dense * 3, "MoE total {p} should be >3× dense {dense}");

        // Shared expert adds exactly 3 * d * m params.
        let mut cfg_shared = cfg.clone();
        cfg_shared.has_shared_expert = true;
        let ffn_shared = MoeFfn::from_config(cfg_shared);
        assert_eq!(
            ffn_shared.param_count(),
            p + 3 * cfg.hidden_size * cfg.expert_intermediate
        );

        // Transformer param_count: num_layers == 0 must NOT panic!
        let mut mcfg0 = tiny_model_cfg();
        mcfg0.num_layers = 0;
        let m0 = MoeImageTransformer::from_config(mcfg0.clone(), tiny_moe_cfg(32, 4, 2, 16));
        let expected_no_layers = mcfg0.unified_vocab_size() * 32
            + mcfg0.max_seq_len() * 32
            + 32
            + 32 * mcfg0.vocab_image;
        assert_eq!(m0.param_count(), expected_no_layers);

        // Transformer param_count with use_rope_2d == true skips unused pos_embed.
        let mut mcfg_rope = tiny_model_cfg();
        mcfg_rope.use_rope_2d = true;
        let m_abs =
            MoeImageTransformer::from_config(tiny_model_cfg(), tiny_moe_cfg(32, 4, 2, 16));
        let m_rope = MoeImageTransformer::from_config(mcfg_rope.clone(), tiny_moe_cfg(32, 4, 2, 16));
        assert!(m_rope.pos_embed.is_empty());
        assert_eq!(
            m_abs.param_count() - m_rope.param_count(),
            mcfg_rope.max_seq_len() * mcfg_rope.hidden_size
        );
    }

    #[test]
    fn forward_shapes_and_softmax_sums() {
        let cfg = tiny_moe_cfg(32, 4, 2, 16);
        let mut ffn = MoeFfn::from_config(cfg.clone());
        ffn.init_random(42);

        let n = 6;
        let x: Vec<f32> = (0..n * cfg.hidden_size)
            .map(|i| (i as f32 * 0.13).sin())
            .collect();

        let r = moe_forward(&ffn, &x, n).expect("moe");
        assert_eq!(r.out.len(), n * cfg.hidden_size);
        assert!(r.out.iter().all(|x| x.is_finite()));
        assert_eq!(r.picks.len(), n * cfg.top_k);
        assert_eq!(r.weights.len(), n * cfg.top_k);
        for ti in 0..n {
            let p_slice = &r.picks[ti * cfg.top_k..(ti + 1) * cfg.top_k];
            let w_slice = &r.weights[ti * cfg.top_k..(ti + 1) * cfg.top_k];
            let sum: f32 = w_slice.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "token {ti} top_k weights should sum to 1, got {sum}"
            );
            let mut sorted = p_slice.to_vec();
            sorted.sort();
            for w in sorted.windows(2) {
                assert_ne!(w[0], w[1], "duplicate pick in {:?}", p_slice);
            }
        }
        assert!(
            r.aux_loss.is_finite() && r.aux_loss >= 0.99,
            "aux_loss should be >= 1.0 (normalized), got {}",
            r.aux_loss
        );
        assert!(r.z_loss.is_finite() && r.z_loss >= 0.0);
        assert_eq!(r.dropped_tokens, 0);
    }

    #[test]
    fn moe_transformer_init_random_balanced_and_forward_runs() {
        let model_cfg = tiny_model_cfg();
        let moe_cfg = tiny_moe_cfg(32, 4, 2, 16);
        let mut model = MoeImageTransformer::from_config(model_cfg.clone(), moe_cfg);
        model.init_random(12345);

        // Verify balanced non-collapsed expert routing on diverse inputs.
        let n = 64;
        let d = model_cfg.hidden_size;
        let mut st = 999u64;
        let mut x = vec![0.0_f32; n * d];
        fill_normal(&mut x, 1.0, &mut st);
        let r = moe_forward(&model.blocks[0].moe, &x, n).expect("moe");
        let mut counts = vec![0usize; 4];
        for &e in &r.picks {
            counts[e] += 1;
        }
        assert!(
            counts.iter().all(|&c| c > 0),
            "init_random produced collapsed routing: counts={counts:?}"
        );
        assert!(
            r.aux_loss < 1.3,
            "init_random routing should be close to balanced (aux_loss ≈ 1.0), got {}",
            r.aux_loss
        );

        let seq = vec![
            model_cfg.bos_token,
            5,
            6,
            model_cfg.sep_image_token,
            model_cfg.image_id_offset(),
            model_cfg.image_id_offset() + 1,
            model_cfg.image_id_offset() + 2,
            model_cfg.image_id_offset() + 3,
        ];
        let (logits, aux, z) = model.forward_with_losses(&seq).expect("moe forward");
        assert_eq!(logits.len(), seq.len() * model_cfg.vocab_image);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert!(logits.iter().any(|&x| x.abs() > 1e-5), "logits should be non-zero after init_random");
        assert!(aux.is_finite() && aux > 0.0);
        assert!(z.is_finite() && z >= 0.0);
    }

    #[test]
    fn aux_loss_minimised_at_uniform_routing() {
        // Normalized Switch-Transformer aux_loss:
        //   frac[e]  = count[e] / (n * K)      => sum_e frac[e] == 1.0
        //   mean_p[e]= (1 / n) * sum_t p[t, e] => sum_e mean_p[e] == 1.0
        //   aux_loss = N * sum_e mean_p[e] * frac[e]
        // Minimum is 1.0 at balanced routing; collapsed routing with non-zero
        // router weights concentrating probability onto K experts gives ~N/K > 1.0!
        let cfg = tiny_moe_cfg(4, 4, 2, 8);
        let n = 8; // 2 tokens per basis direction

        // Construct 4 orthogonal basis inputs repeated twice.
        let mut x = vec![0.0_f32; n * 4];
        for t in 0..n {
            x[t * 4 + (t % 4)] = 1.0;
        }

        // Case 1: Balanced non-zero router (each basis vector prefers a rotated pair of experts).
        // Expert e gets logit +0.5 for token type e and (e+1)%4, 0 elsewhere -> exact uniform
        // mean_p[e] = 0.25 and exact uniform frac[e] = 0.25 => aux_loss == 1.0!
        let mut ffn_bal = MoeFfn::from_config(cfg.clone());
        for e in 0..4 {
            let e_prev = (e + 3) % 4;
            ffn_bal.router.weight[e * 4 + e] = 1.0;
            ffn_bal.router.weight[e * 4 + e_prev] = 0.8;
        }
        let r_bal = moe_forward(&ffn_bal, &x, n).expect("balanced");
        assert!(
            (r_bal.aux_loss - 1.0).abs() < 1e-4,
            "balanced routing should achieve normalized minimum aux_loss == 1.0, got {}",
            r_bal.aux_loss
        );

        // Case 2: Collapsed router (every input strongly prefers experts 0 and 1).
        // mean_p ≈ [0.5, 0.5, 0, 0], frac = [0.5, 0.5, 0, 0] => aux_loss ≈ N/K = 4/2 = 2.0.
        let mut ffn_col = MoeFfn::from_config(cfg.clone());
        for col in 0..4 {
            ffn_col.router.weight[0 * 4 + col] = 4.0;
            ffn_col.router.weight[1 * 4 + col] = 4.0;
            ffn_col.router.weight[2 * 4 + col] = -4.0;
            ffn_col.router.weight[3 * 4 + col] = -4.0;
        }
        let r_col = moe_forward(&ffn_col, &x, n).expect("collapsed");
        assert!(
            r_col.aux_loss > 1.9,
            "collapsed routing should have aux_loss ≈ N/K = 2.0, got {}",
            r_col.aux_loss
        );
        assert!(
            r_bal.aux_loss < r_col.aux_loss,
            "balanced aux_loss ({}) must be strictly lower than collapsed ({})",
            r_bal.aux_loss,
            r_col.aux_loss
        );
    }

    #[test]
    fn moe_backward_overfits_single_target() {
        let mut cfg = tiny_moe_cfg(8, 4, 2, 16);
        cfg.aux_loss_coeff = 0.0;
        cfg.z_loss_coeff = 0.0;
        let mut ffn = MoeFfn::from_config(cfg.clone());
        ffn.init_random(0xDEAD_BEEF);
        // Scale expert weights slightly up so initial signal is strong for quick SGD test.
        for e in ffn.experts.iter_mut() {
            for w in e.gate.weight.iter_mut() { *w *= 2.0; }
            for w in e.up.weight.iter_mut() { *w *= 2.0; }
            for w in e.down.weight.iter_mut() { *w *= 2.0; }
        }

        let n = 2;
        let x: Vec<f32> = (0..n * cfg.hidden_size)
            .map(|i| (i as f32 * 0.3).sin() * 0.5)
            .collect();
        let target: Vec<f32> = (0..n * cfg.hidden_size)
            .map(|i| if i % 2 == 0 { 0.7 } else { -0.3 })
            .collect();

        let lr = 0.3_f32;
        let mut loss_first = f32::NAN;
        let mut loss_last = 0.0;
        for step in 0..150 {
            let fc = moe_forward_train(&ffn, &x, n).expect("fwd");
            let mut loss = 0.0_f32;
            let mut grad_out = vec![0.0_f32; n * cfg.hidden_size];
            for i in 0..(n * cfg.hidden_size) {
                let diff = fc.out[i] - target[i];
                loss += diff * diff;
                grad_out[i] = 2.0 * diff / (n * cfg.hidden_size) as f32;
            }
            loss /= (n * cfg.hidden_size) as f32;
            if step == 0 {
                loss_first = loss;
            }
            loss_last = loss;

            let mut g = MoeFfnGrad::zeros_for(&ffn);
            let mut grad_x = vec![0.0_f32; n * cfg.hidden_size];
            moe_backward(&ffn, &fc, &grad_out, 0.0, &mut g, &mut grad_x);
            for (w, gw) in ffn.router.weight.iter_mut().zip(g.router_w.iter()) {
                *w -= lr * gw;
            }
            for (e, eg) in ffn.experts.iter_mut().zip(g.experts.iter()) {
                for (w, gw) in e.gate.weight.iter_mut().zip(eg.gate_w.iter()) { *w -= lr * gw; }
                for (w, gw) in e.up.weight.iter_mut().zip(eg.up_w.iter()) { *w -= lr * gw; }
                for (w, gw) in e.down.weight.iter_mut().zip(eg.down_w.iter()) { *w -= lr * gw; }
            }
        }
        assert!(
            loss_last < loss_first * 0.5,
            "MoE overfit failed: start={loss_first}, end={loss_last}"
        );
    }

    #[test]
    fn moe_backward_matches_finite_difference_full_features() {
        // Tests exact backward gradients across:
        //   - router weights (including normalized aux_loss AND z_loss!)
        //   - routed expert gate/up/down weights
        //   - shared expert gate/up/down weights
        //   - input grad_x
        // Also tests both sequential (n=4 <= 16) and Rayon parallel (n=20 > 16) paths.
        for n in [4usize, 20usize] {
            let cfg = MoeFfnConfig {
                hidden_size: 8,
                num_experts: 4,
                top_k: 2,
                expert_intermediate: 12,
                aux_loss_coeff: 0.25,
                z_loss_coeff: 0.15,
                router_noise_std: 0.0,
                has_shared_expert: true,
                capacity_factor: None,
            };
            let mut ffn = MoeFfn::from_config(cfg.clone());
            ffn.init_random(0x1234_5678 + n as u64);
            // Make router weights well-separated so discrete top-K picks stay
            // strictly constant across ±eps perturbations for all `n` tokens.
            for e in 0..cfg.num_experts {
                for j in 0..cfg.hidden_size {
                    let base = ((e * 11 + j * 7) as f32 * 0.29).sin() * 0.6;
                    ffn.router.weight[e * cfg.hidden_size + j] = base + (e as f32) * 0.15;
                }
            }

            let x: Vec<f32> = (0..n * cfg.hidden_size)
                .map(|i| 0.35 + (i as f32 * 0.27).sin() * 0.25)
                .collect();
            let target: Vec<f32> = (0..n * cfg.hidden_size)
                .map(|i| (i as f32 * 0.41).cos() * 0.4)
                .collect();

            let fc = moe_forward_train(&ffn, &x, n).unwrap();
            let loss_fn = |ffn: &MoeFfn, x_: &[f32]| -> f64 {
                let r = moe_forward(ffn, x_, n).unwrap();
                assert_eq!(
                    r.picks, fc.picks,
                    "n={n}: top-k routing flipped across ±eps (discontinuous FD boundary)"
                );
                let mse: f64 = r
                    .out
                    .iter()
                    .zip(&target)
                    .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                    .sum::<f64>()
                    / (n * cfg.hidden_size) as f64;
                mse + (cfg.aux_loss_coeff as f64) * (r.aux_loss as f64)
                    + (cfg.z_loss_coeff as f64) * (r.z_loss as f64)
            };

            let grad_out: Vec<f32> = fc
                .out
                .iter()
                .zip(&target)
                .map(|(a, b)| 2.0 * (a - b) / (n * cfg.hidden_size) as f32)
                .collect();
            let mut g = MoeFfnGrad::zeros_for(&ffn);
            let mut grad_x = vec![0.0_f32; n * cfg.hidden_size];
            moe_backward(&ffn, &fc, &grad_out, cfg.aux_loss_coeff, &mut g, &mut grad_x);

            let eps = 2e-3_f32;
            // 1. Router weights (receives routing + aux_loss + z_loss gradients).
            for idx in [0, 5, 17, 29] {
                let orig = ffn.router.weight[idx];
                ffn.router.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.router.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.router.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - g.router_w[idx]).abs() < 1e-3,
                    "n={n} router[{idx}]: num={num} analytic={}",
                    g.router_w[idx]
                );
            }

            // 2. Routed expert gate/up/down weights.
            let e0 = fc.picks[0];
            for idx in [0, 7] {
                let orig = ffn.experts[e0].gate.weight[idx];
                ffn.experts[e0].gate.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.experts[e0].gate.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.experts[e0].gate.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - g.experts[e0].gate_w[idx]).abs() < 1e-3,
                    "n={n} expert[{e0}].gate[{idx}]: num={num} analytic={}",
                    g.experts[e0].gate_w[idx]
                );

                let orig = ffn.experts[e0].up.weight[idx];
                ffn.experts[e0].up.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.experts[e0].up.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.experts[e0].up.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - g.experts[e0].up_w[idx]).abs() < 1e-3,
                    "n={n} expert[{e0}].up[{idx}]: num={num} analytic={}",
                    g.experts[e0].up_w[idx]
                );

                let orig = ffn.experts[e0].down.weight[idx];
                ffn.experts[e0].down.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.experts[e0].down.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.experts[e0].down.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - g.experts[e0].down_w[idx]).abs() < 1e-3,
                    "n={n} expert[{e0}].down[{idx}]: num={num} analytic={}",
                    g.experts[e0].down_w[idx]
                );
            }

            // 3. Shared expert gate/up/down weights.
            let sg = g.shared_expert.as_ref().expect("shared_expert grad");
            for idx in [0, 9] {
                let orig = ffn.shared_expert.as_ref().unwrap().gate.weight[idx];
                ffn.shared_expert.as_mut().unwrap().gate.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().gate.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().gate.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - sg.gate_w[idx]).abs() < 1e-3,
                    "n={n} shared.gate[{idx}]: num={num} analytic={}",
                    sg.gate_w[idx]
                );

                let orig = ffn.shared_expert.as_ref().unwrap().up.weight[idx];
                ffn.shared_expert.as_mut().unwrap().up.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().up.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().up.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - sg.up_w[idx]).abs() < 1e-3,
                    "n={n} shared.up[{idx}]: num={num} analytic={}",
                    sg.up_w[idx]
                );

                let orig = ffn.shared_expert.as_ref().unwrap().down.weight[idx];
                ffn.shared_expert.as_mut().unwrap().down.weight[idx] = orig + eps;
                let p = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().down.weight[idx] = orig - eps;
                let m = loss_fn(&ffn, &x);
                ffn.shared_expert.as_mut().unwrap().down.weight[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - sg.down_w[idx]).abs() < 1e-3,
                    "n={n} shared.down[{idx}]: num={num} analytic={}",
                    sg.down_w[idx]
                );
            }

            // 4. Input grad_x.
            let mut xm = x.clone();
            for idx in [0, 3, 11, (n - 1) * cfg.hidden_size + 5] {
                let orig = xm[idx];
                xm[idx] = orig + eps;
                let p = loss_fn(&ffn, &xm);
                xm[idx] = orig - eps;
                let m = loss_fn(&ffn, &xm);
                xm[idx] = orig;
                let num = ((p - m) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num - grad_x[idx]).abs() < 1e-3,
                    "n={n} grad_x[{idx}]: num={num} analytic={}",
                    grad_x[idx]
                );
            }
        }
    }

    #[test]
    fn moe_aux_loss_and_z_loss_isolated_finite_differences() {
        // Isolate aux_loss alone and z_loss alone (grad_out == 0) to prove both
        // analytical router gradients are exact without masking from MSE.
        let cfg = MoeFfnConfig {
            hidden_size: 6,
            num_experts: 4,
            top_k: 2,
            expert_intermediate: 8,
            aux_loss_coeff: 1.0,
            z_loss_coeff: 1.0,
            router_noise_std: 0.0,
            has_shared_expert: false,
            capacity_factor: None,
        };
        let mut ffn = MoeFfn::from_config(cfg.clone());
        for (i, w) in ffn.router.weight.iter_mut().enumerate() {
            *w = ((i as f32 * 0.53).sin()) * 0.8;
        }
        let n = 5;
        let x: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.31).cos() * 0.7).collect();
        let zero_grad_out = vec![0.0_f32; n * 6];
        let fc = moe_forward_train(&ffn, &x, n).unwrap();
        let eps = 1e-3_f32;

        // 1. Pure aux_loss gradient check.
        let mut g_aux = MoeFfnGrad::zeros_for(&ffn);
        let mut gx_aux = vec![0.0_f32; n * 6];
        moe_backward_with_z_loss(&ffn, &fc, &zero_grad_out, 1.0, 0.0, &mut g_aux, &mut gx_aux);
        for idx in [0, 7, 15, 22] {
            let orig = ffn.router.weight[idx];
            ffn.router.weight[idx] = orig + eps;
            let lp = moe_forward(&ffn, &x, n).unwrap().aux_loss;
            ffn.router.weight[idx] = orig - eps;
            let lm = moe_forward(&ffn, &x, n).unwrap().aux_loss;
            ffn.router.weight[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - g_aux.router_w[idx]).abs() < 1e-3,
                "pure aux_loss router[{idx}]: num={num} analytic={}",
                g_aux.router_w[idx]
            );
        }

        // 2. Pure z_loss gradient check.
        let mut g_z = MoeFfnGrad::zeros_for(&ffn);
        let mut gx_z = vec![0.0_f32; n * 6];
        moe_backward_with_z_loss(&ffn, &fc, &zero_grad_out, 0.0, 1.0, &mut g_z, &mut gx_z);
        for idx in [0, 7, 15, 22] {
            let orig = ffn.router.weight[idx];
            ffn.router.weight[idx] = orig + eps;
            let lp = moe_forward(&ffn, &x, n).unwrap().z_loss;
            ffn.router.weight[idx] = orig - eps;
            let lm = moe_forward(&ffn, &x, n).unwrap().z_loss;
            ffn.router.weight[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - g_z.router_w[idx]).abs() < 1e-3,
                "pure z_loss router[{idx}]: num={num} analytic={}",
                g_z.router_w[idx]
            );
        }
    }

    #[test]
    fn moe_zero_top_sum_fallback_emits_zero_router_weight_grad() {
        // Construct a cache representing the degenerate `top_sum == 0.0` uniform
        // fallback edge case and verify router gradient is strictly zero (not NaN
        // and not bogus non-zero gradient from dividing by 1.0!).
        let mut cfg = tiny_moe_cfg(4, 4, 2, 6);
        cfg.aux_loss_coeff = 0.0;
        cfg.z_loss_coeff = 0.0;
        let mut ffn = MoeFfn::from_config(cfg);
        ffn.init_random(7);

        let n = 2;
        let x = vec![0.5_f32; n * 4];
        let mut fc = moe_forward_train(&ffn, &x, n).unwrap();
        // Simulate degenerate underflow where top_sum == 0.0 and uniform weights were used.
        fc.top_sum.fill(0.0);
        fc.weights.fill(0.5);

        let grad_out = vec![1.0_f32; n * 4];
        let mut g = MoeFfnGrad::zeros_for(&ffn);
        let mut grad_x = vec![0.0_f32; n * 4];
        moe_backward_with_z_loss(&ffn, &fc, &grad_out, 0.0, 0.0, &mut g, &mut grad_x);

        assert!(
            g.router_w.iter().all(|&v| v == 0.0),
            "expected exact zero router gradient on top_sum==0.0 fallback, got {:?}",
            g.router_w
        );
        assert!(grad_x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn moe_router_noise_and_capacity_factor() {
        // 1. Router noise applies during training (deterministically per seed) and
        //    NEVER during inference.
        let mut cfg = tiny_moe_cfg(8, 4, 2, 8);
        cfg.router_noise_std = 0.5;
        let mut ffn = MoeFfn::from_config(cfg.clone());
        ffn.init_random(11);
        // Zero router weights so noise alone drives diverse routing in training.
        ffn.router.weight.fill(0.0);

        let n = 8;
        let x: Vec<f32> = (0..n * 8).map(|i| (i as f32 * 0.2).sin()).collect();
        let inf1 = moe_forward(&ffn, &x, n).unwrap();
        let inf2 = moe_forward(&ffn, &x, n).unwrap();
        assert_eq!(inf1.out, inf2.out);
        assert_eq!(inf1.picks, inf2.picks);

        let tr_a1 = moe_forward_train_seeded(&ffn, &x, n, 42).unwrap();
        let tr_a2 = moe_forward_train_seeded(&ffn, &x, n, 42).unwrap();
        let tr_b = moe_forward_train_seeded(&ffn, &x, n, 99).unwrap();
        assert_eq!(tr_a1.out, tr_a2.out, "seeded router noise must be reproducible");
        assert_ne!(tr_a1.picks, inf1.picks, "training router noise should perturb tied zero router");
        assert_ne!(tr_a1.picks, tr_b.picks, "different seeds should produce different jitter");

        // 2. Capacity factor drops overflow tokens cleanly and backward matches FD!
        let cfg_cap = MoeFfnConfig {
            hidden_size: 6,
            num_experts: 4,
            top_k: 2,
            expert_intermediate: 8,
            aux_loss_coeff: 0.05,
            z_loss_coeff: 0.02,
            router_noise_std: 0.0,
            has_shared_expert: false,
            capacity_factor: Some(1.0), // cap = ceil(8*2 / 4 * 1.0) = 4 per expert
        };
        let mut ffn_cap = MoeFfn::from_config(cfg_cap.clone());
        ffn_cap.init_random(77);
        // Force all 8 tokens onto experts 0 & 1 so each gets 8 requests > cap=4 => 8 drops!
        for col in 0..6 {
            ffn_cap.router.weight[0 * 6 + col] = 3.0;
            ffn_cap.router.weight[1 * 6 + col] = 2.5;
            ffn_cap.router.weight[2 * 6 + col] = -3.0;
            ffn_cap.router.weight[3 * 6 + col] = -3.5;
        }
        let x_pos: Vec<f32> = (0..n * 6).map(|i| 0.5 + (i as f32 * 0.1).sin() * 0.2).collect();
        let out_cap = moe_forward(&ffn_cap, &x_pos, n).unwrap();
        assert_eq!(out_cap.dropped_tokens, 8, "expected 8 overflow drops at cap=4");

        // Verify backward matches finite differences even WITH dropped overflow tokens!
        let target: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.3).cos() * 0.3).collect();
        let fc = moe_forward_train(&ffn_cap, &x_pos, n).unwrap();
        assert_eq!(fc.dropped_tokens, 8);
        assert_eq!(fc.expert_indices[0].len(), 4);
        assert_eq!(fc.expert_indices[1].len(), 4);

        let grad_out: Vec<f32> = fc
            .out
            .iter()
            .zip(&target)
            .map(|(a, b)| 2.0 * (a - b) / (n * 6) as f32)
            .collect();
        let mut g = MoeFfnGrad::zeros_for(&ffn_cap);
        let mut grad_x = vec![0.0_f32; n * 6];
        moe_backward(&ffn_cap, &fc, &grad_out, cfg_cap.aux_loss_coeff, &mut g, &mut grad_x);

        let loss_cap = |ffn_: &MoeFfn| -> f32 {
            let r = moe_forward(ffn_, &x_pos, n).unwrap();
            let mse: f32 = r
                .out
                .iter()
                .zip(&target)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / (n * 6) as f32;
            mse + cfg_cap.aux_loss_coeff * r.aux_loss + cfg_cap.z_loss_coeff * r.z_loss
        };
        let eps = 1e-3_f32;
        for idx in [0, 7, 14] {
            let orig = ffn_cap.router.weight[idx];
            ffn_cap.router.weight[idx] = orig + eps;
            let lp = loss_cap(&ffn_cap);
            ffn_cap.router.weight[idx] = orig - eps;
            let lm = loss_cap(&ffn_cap);
            ffn_cap.router.weight[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - g.router_w[idx]).abs() < 2e-3,
                "capacity_factor router[{idx}]: num={num} analytic={}",
                g.router_w[idx]
            );
        }
    }
}
