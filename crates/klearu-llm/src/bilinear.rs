//! SwiGLU → Compact Bilinear MLP distillation engine, `KBL1` checkpoint serialization,
//! and exact 3rd-order interaction tensor spectral analysis.
//!
//! Replacing `down(silu(gate(x)) * up(x))` with a distilled pure bilinear block
//! `down_b((gate_b(x)) * (up_b(x)))` at 50% intermediate width yields:
//! - **2× fewer MLP parameters & 2× faster dense GEMM** on both decode and prefill,
//! - Zero transcendental `exp()`/`silu()` evaluations,
//! - An exact 3rd-order interaction tensor $\mathcal{T}_{ijk} = \sum_r W^{\text{down}}_{ir} W^{\text{gate}}_{rj} W^{\text{up}}_{rk}$
//!   whose symmetric slice $Q_u = \frac{1}{2}(W_g^T \mathrm{diag}(u^T W_d) W_u + \text{sym})$
//!   can be spectrally analyzed directly in weight space.
//!
//! Distillation uses a fast 3-stage CPU pipeline accelerated by Apple Accelerate `SGEMM`:
//! 1. Activation-importance neuron pruning (`rms(silu(g) * u) * ||W_down[:, i]||_2`),
//! 2. Exact dual-ridge Cholesky closed-form `W_down` initialization,
//! 3. Gradient-clipped mini-batch AdamW refinement with cosine LR schedule.

use std::path::Path;

use klearu_accel::bf16::ContiguousBf16WeightStore;
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::memory::ContiguousWeightStore;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::error::{LlmError, Result};
use crate::model::linear::Linear;
use crate::model::mlp::{silu, Mlp};

/// Hyperparameters for SwiGLU → Compact Bilinear MLP distillation.
#[derive(Debug, Clone)]
pub struct BilinearDistillConfig {
    /// Target intermediate width as a fraction of the original SwiGLU width (e.g. `0.50`).
    pub width_ratio: f32,
    /// Number of AdamW mini-batch refinement steps per layer (0 = closed-form ridge only).
    pub steps: usize,
    /// Mini-batch size for AdamW steps.
    pub batch_size: usize,
    /// Peak AdamW learning rate (cosine-decayed to `0.05 * lr`).
    pub lr: f32,
    /// AdamW decoupled weight decay.
    pub weight_decay: f32,
    /// Global L2 gradient norm clipping threshold (critical for quadratic bilinear gradients).
    pub grad_clip: f32,
    /// Dual-ridge regularization ratio `lambda = ratio * trace(K) / N`.
    pub ridge_lambda_ratio: f32,
    /// Store resulting distilled layer weights natively in BF16 (2× smaller RAM).
    pub store_bf16: bool,
    /// Deterministic RNG seed for mini-batch sampling.
    pub seed: u64,
}

impl Default for BilinearDistillConfig {
    fn default() -> Self {
        Self {
            width_ratio: 0.50,
            steps: 100,
            batch_size: 256,
            lr: 1.5e-4,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            ridge_lambda_ratio: 0.05,
            store_bf16: true,
            seed: 0xB111_EAF1,
        }
    }
}

/// Metrics returned for a single distilled Bilinear MLP layer.
#[derive(Debug, Clone)]
pub struct BilinearLayerReport {
    pub layer_idx: usize,
    pub orig_intermediate: usize,
    pub new_intermediate: usize,
    pub closedform_train_rel_err: f32,
    pub final_train_rel_err: f32,
    pub final_val_rel_err: Option<f32>,
    pub elapsed_secs: f32,
}

/// Distilled weights for a single layer (`gate`, `up`, `down` stored compactly in BF16).
#[derive(Debug, Clone)]
pub struct DistilledBilinearLayer {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub gate: ContiguousBf16WeightStore,
    pub up: ContiguousBf16WeightStore,
    pub down: ContiguousBf16WeightStore,
}

impl DistilledBilinearLayer {
    /// Convert into `(gate_proj, up_proj, down_proj)` [`Linear`] projections (BF16 or FP32).
    pub fn to_linears(&self, as_bf16: bool) -> (Linear, Linear, Linear) {
        if as_bf16 {
            (
                Linear::from_bf16(self.gate.clone()),
                Linear::from_bf16(self.up.clone()),
                Linear::from_bf16(self.down.clone()),
            )
        } else {
            let h = self.hidden_size;
            let ib = self.intermediate_size;
            (
                Linear::from_f32(ContiguousWeightStore::from_row_major(
                    ib,
                    h,
                    &self.gate.to_f32_row_major(),
                )),
                Linear::from_f32(ContiguousWeightStore::from_row_major(
                    ib,
                    h,
                    &self.up.to_f32_row_major(),
                )),
                Linear::from_f32(ContiguousWeightStore::from_row_major(
                    h,
                    ib,
                    &self.down.to_f32_row_major(),
                )),
            )
        }
    }
}

/// Collection of distilled Bilinear MLP layers serializable in compact `KBL1` binary format.
#[derive(Debug, Clone)]
pub struct BilinearCheckpoint {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub layers: Vec<DistilledBilinearLayer>,
}

impl BilinearCheckpoint {
    const MAGIC: &'static [u8; 4] = b"KBL1";
    const VERSION: u32 = 1;

    /// Save distilled bilinear layers as compact BF16 binary (`KBL1`).
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(Self::MAGIC);
        buf.extend_from_slice(&Self::VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(self.hidden_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());

        for layer in &self.layers {
            buf.extend_from_slice(&(layer.layer_idx as u32).to_le_bytes());
            buf.extend_from_slice(&(layer.hidden_size as u32).to_le_bytes());
            buf.extend_from_slice(&(layer.intermediate_size as u32).to_le_bytes());
            write_bf16_store(&layer.gate, &mut buf);
            write_bf16_store(&layer.up, &mut buf);
            write_bf16_store(&layer.down, &mut buf);
        }

        std::fs::write(path, buf)?;
        Ok(())
    }

    /// Load a `KBL1` binary checkpoint.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 20 || &bytes[0..4] != Self::MAGIC {
            return Err(LlmError::InvalidConfig(
                "invalid KBL1 bilinear checkpoint header".to_string(),
            ));
        }
        let mut pos = 4usize;
        let version = read_u32(&bytes, &mut pos)?;
        if version != Self::VERSION {
            return Err(LlmError::InvalidConfig(format!(
                "unsupported KBL1 version {version} (expected {})",
                Self::VERSION
            )));
        }
        let num_layers = read_u32(&bytes, &mut pos)? as usize;
        let hidden_size = read_u32(&bytes, &mut pos)? as usize;
        let count = read_u32(&bytes, &mut pos)? as usize;

        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let layer_idx = read_u32(&bytes, &mut pos)? as usize;
            let h = read_u32(&bytes, &mut pos)? as usize;
            let ib = read_u32(&bytes, &mut pos)? as usize;
            let gate = read_bf16_store(&bytes, &mut pos, ib, h)?;
            let up = read_bf16_store(&bytes, &mut pos, ib, h)?;
            let down = read_bf16_store(&bytes, &mut pos, h, ib)?;
            layers.push(DistilledBilinearLayer {
                layer_idx,
                hidden_size: h,
                intermediate_size: ib,
                gate,
                up,
                down,
            });
        }

        Ok(Self {
            num_layers,
            hidden_size,
            layers,
        })
    }
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > bytes.len() {
        return Err(LlmError::InvalidConfig("unexpected EOF in KBL1".to_string()));
    }
    let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn write_bf16_store(store: &ContiguousBf16WeightStore, out: &mut Vec<u8>) {
    for r in 0..store.num_rows() {
        for &v in store.row(r) {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn read_bf16_store(
    bytes: &[u8],
    pos: &mut usize,
    rows: usize,
    cols: usize,
) -> Result<ContiguousBf16WeightStore> {
    let nbytes = rows * cols * 2;
    if *pos + nbytes > bytes.len() {
        return Err(LlmError::InvalidConfig(
            "unexpected EOF reading KBL1 BF16 matrix".to_string(),
        ));
    }
    let store = ContiguousBf16WeightStore::from_bf16_le_bytes(rows, cols, &bytes[*pos..*pos + nbytes]);
    *pos += nbytes;
    Ok(store)
}

/// Solve symmetric positive definite linear system `A X = B` in `f64` via Cholesky `L L^T`,
/// where `A` is `[n, n]` row-major and `B` is `[n, rhs]` row-major. Returns `X` (`[n, rhs]`).
fn solve_spd_cholesky(a_f32: &[f32], b_f32: &[f32], n: usize, rhs: usize, ridge: f64) -> Vec<f32> {
    // Lower-triangular Cholesky factor L in f64
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a_f32[i * n + j] as f64;
            if i == j {
                sum += ridge;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L Y = B
    let mut y = vec![0.0f64; n * rhs];
    for i in 0..n {
        let diag = l[i * n + i];
        for r in 0..rhs {
            y[i * rhs + r] = b_f32[i * rhs + r] as f64;
        }
        for k in 0..i {
            let lik = l[i * n + k];
            let yk = k * rhs;
            let yi = i * rhs;
            for r in 0..rhs {
                y[yi + r] -= lik * y[yk + r];
            }
        }
        let inv = 1.0 / diag;
        let yi = i * rhs;
        for r in 0..rhs {
            y[yi + r] *= inv;
        }
    }

    // Backward substitution: L^T X = Y
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        let yi = i * rhs;
        for k in (i + 1)..n {
            let lki = l[k * n + i];
            let yk = k * rhs;
            for r in 0..rhs {
                y[yi + r] -= lki * y[yk + r];
            }
        }
        let inv = 1.0 / diag;
        for r in 0..rhs {
            y[yi + r] *= inv;
        }
    }

    y.into_iter().map(|v| v as f32).collect()
}

/// Relative Frobenius error `||pred - target||_F / ||target||_F`.
fn bilinear_rel_error(
    x: &[f32],
    y: &[f32],
    n: usize,
    h: usize,
    ib: usize,
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
) -> f32 {
    let mut g = vec![0.0f32; n * ib];
    let mut u = vec![0.0f32; n * ib];
    let mut pred = vec![0.0f32; n * h];
    sgemm_nt(n, ib, h, 1.0, x, h, wg, h, 0.0, &mut g, ib);
    sgemm_nt(n, ib, h, 1.0, x, h, wu, h, 0.0, &mut u, ib);
    for (gi, &ui) in g.iter_mut().zip(u.iter()) {
        *gi *= ui;
    }
    sgemm_nt(n, h, ib, 1.0, &g, ib, wd, ib, 0.0, &mut pred, h);

    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&p, &t) in pred.iter().zip(y.iter()) {
        let d = (p - t) as f64;
        err_sq += d * d;
        ref_sq += (t as f64) * (t as f64);
    }
    if ref_sq <= 1e-18 {
        0.0
    } else {
        (err_sq / ref_sq).sqrt() as f32
    }
}

/// Distill a single SwiGLU [`Mlp`] layer into a compact pure-Bilinear layer on real
/// input/output activation pairs `(x_train, y_train)` (`[n_train, H]`).
pub fn distill_mlp_layer(
    layer_idx: usize,
    mlp: &Mlp,
    x_train: &[f32],
    y_train: &[f32],
    val_pair: Option<(&[f32], &[f32])>,
    cfg: &BilinearDistillConfig,
) -> (DistilledBilinearLayer, BilinearLayerReport) {
    let t0 = std::time::Instant::now();
    let h = mlp.gate_proj.in_features();
    let orig_inter = mlp.intermediate_size();
    assert!(h > 0 && orig_inter > 0);
    assert_eq!(x_train.len() % h, 0);
    assert_eq!(x_train.len(), y_train.len());
    let n_tr = x_train.len() / h;
    assert!(n_tr > 0, "distill_mlp_layer requires at least 1 activation sample");

    let raw_target = ((orig_inter as f32) * cfg.width_ratio.clamp(0.05, 1.0)).round() as usize;
    let ib = if orig_inter >= 64 && raw_target >= 64 {
        ((raw_target + 31) / 64 * 64).clamp(64, orig_inter)
    } else {
        raw_target.clamp(1, orig_inter)
    };

    // Extract FP32 teacher weights
    let w_gate = mlp.gate_proj.to_f32_row_major(); // [orig_inter, h]
    let w_up = mlp.up_proj.to_f32_row_major();     // [orig_inter, h]
    let w_down = mlp.down_proj.to_f32_row_major(); // [h, orig_inter]

    // Stage 1: Activation-weighted neuron importance selection
    let mut keep_idx: Vec<usize> = if ib < orig_inter {
        let mut g_tr = vec![0.0f32; n_tr * orig_inter];
        let mut u_tr = vec![0.0f32; n_tr * orig_inter];
        sgemm_nt(n_tr, orig_inter, h, 1.0, x_train, h, &w_gate, h, 0.0, &mut g_tr, orig_inter);
        sgemm_nt(n_tr, orig_inter, h, 1.0, x_train, h, &w_up, h, 0.0, &mut u_tr, orig_inter);

        let mut act_sq = vec![0.0f64; orig_inter];
        for s in 0..n_tr {
            let off = s * orig_inter;
            for j in 0..orig_inter {
                let a = (silu(g_tr[off + j]) * u_tr[off + j]) as f64;
                act_sq[j] += a * a;
            }
        }
        let down_norms = mlp.down_proj.col_l2_norms();
        let mut scored: Vec<(usize, f64)> = (0..orig_inter)
            .map(|j| {
                let rms = (act_sq[j] / n_tr as f64).sqrt();
                let dn = down_norms[j].max(1e-8) as f64;
                (j, rms * dn)
            })
            .collect();
        scored.select_nth_unstable_by(ib, |a, b| b.1.total_cmp(&a.1));
        scored.truncate(ib);
        let mut idx: Vec<usize> = scored.into_iter().map(|(i, _)| i).collect();
        idx.sort_unstable();
        idx
    } else {
        (0..orig_inter).collect()
    };
    keep_idx.truncate(ib);

    // Build initial bilinear weights: W_g = 0.5 * W_gate[keep], W_u = W_up[keep], W_d = W_down[:, keep]
    let mut wg = vec![0.0f32; ib * h];
    let mut wu = vec![0.0f32; ib * h];
    let mut wd = vec![0.0f32; h * ib];
    for (new_j, &old_j) in keep_idx.iter().enumerate() {
        let src_g = &w_gate[old_j * h..(old_j + 1) * h];
        let src_u = &w_up[old_j * h..(old_j + 1) * h];
        let dst_g = &mut wg[new_j * h..(new_j + 1) * h];
        let dst_u = &mut wu[new_j * h..(new_j + 1) * h];
        for c in 0..h {
            dst_g[c] = 0.5 * src_g[c];
            dst_u[c] = src_u[c];
        }
    }
    for r in 0..h {
        let src_r = &w_down[r * orig_inter..(r + 1) * orig_inter];
        let dst_r = &mut wd[r * ib..(r + 1) * ib];
        for (new_j, &old_j) in keep_idx.iter().enumerate() {
            dst_r[new_j] = src_r[old_j];
        }
    }

    // Stage 2: Exact Dual-Ridge Cholesky Closed-Form Refit of W_down
    //   H_tr = (X W_g^T) * (X W_u^T)  [n_tr, ib]
    //   R = Y_tr - H_tr W_d^T         [n_tr, h]
    //   (H_tr H_tr^T + lam I) alpha = R
    //   W_d += alpha^T H_tr           [h, ib]
    if n_tr <= 2048 {
        let mut hb = vec![0.0f32; n_tr * ib];
        let mut ub = vec![0.0f32; n_tr * ib];
        sgemm_nt(n_tr, ib, h, 1.0, x_train, h, &wg, h, 0.0, &mut hb, ib);
        sgemm_nt(n_tr, ib, h, 1.0, x_train, h, &wu, h, 0.0, &mut ub, ib);
        for (g, &u) in hb.iter_mut().zip(ub.iter()) {
            *g *= u;
        }

        let mut res = y_train.to_vec();
        sgemm_nt(n_tr, h, ib, -1.0, &hb, ib, &wd, ib, 1.0, &mut res, h);

        let mut gram = vec![0.0f32; n_tr * n_tr];
        sgemm_nt(n_tr, n_tr, ib, 1.0, &hb, ib, &hb, ib, 0.0, &mut gram, n_tr);
        let mut trace = 0.0f64;
        for i in 0..n_tr {
            trace += gram[i * n_tr + i] as f64;
        }
        let ridge = (cfg.ridge_lambda_ratio as f64) * (trace / n_tr as f64).max(1e-8);
        let alpha = solve_spd_cholesky(&gram, &res, n_tr, h, ridge); // [n_tr, h]
        // W_d[h, ib] += alpha[n_tr, h]^T * hb[n_tr, ib]
        sgemm_tn(h, ib, n_tr, 1.0, &alpha, h, &hb, ib, 1.0, &mut wd, ib);
    }

    let closedform_train_rel_err = bilinear_rel_error(x_train, y_train, n_tr, h, ib, &wg, &wu, &wd);

    // Stage 3: BLAS-accelerated Gradient-Clipped Mini-Batch AdamW Refinement
    if cfg.steps > 0 {
        let mut rng = StdRng::seed_from_u64(cfg.seed ^ ((layer_idx as u64 + 1) * 0x9E37_79B9));
        let bs = cfg.batch_size.min(n_tr).max(1);

        let mut mg = vec![0.0f32; wg.len()];
        let mut vg = vec![0.0f32; wg.len()];
        let mut mu = vec![0.0f32; wu.len()];
        let mut vu = vec![0.0f32; wu.len()];
        let mut md = vec![0.0f32; wd.len()];
        let mut vd = vec![0.0f32; wd.len()];

        let mut dwg = vec![0.0f32; wg.len()];
        let mut dwu = vec![0.0f32; wu.len()];
        let mut dwd = vec![0.0f32; wd.len()];

        let mut xb = vec![0.0f32; bs * h];
        let mut yb = vec![0.0f32; bs * h];
        let mut gb = vec![0.0f32; bs * ib];
        let mut ub = vec![0.0f32; bs * ib];
        let mut ab = vec![0.0f32; bs * ib];
        let mut dp = vec![0.0f32; bs * h];
        let mut da = vec![0.0f32; bs * ib];
        let mut dg = vec![0.0f32; bs * ib];
        let mut du = vec![0.0f32; bs * ib];

        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let grad_scale = 2.0f32 / (bs * h) as f32;

        for step in 1..=cfg.steps {
            // Build mini-batch (or full batch if bs == n_tr)
            if bs == n_tr {
                xb.copy_from_slice(x_train);
                yb.copy_from_slice(y_train);
            } else {
                for b in 0..bs {
                    let idx = rng.gen_range(0..n_tr);
                    xb[b * h..(b + 1) * h].copy_from_slice(&x_train[idx * h..(idx + 1) * h]);
                    yb[b * h..(b + 1) * h].copy_from_slice(&y_train[idx * h..(idx + 1) * h]);
                }
            }

            // Forward
            sgemm_nt(bs, ib, h, 1.0, &xb, h, &wg, h, 0.0, &mut gb, ib);
            sgemm_nt(bs, ib, h, 1.0, &xb, h, &wu, h, 0.0, &mut ub, ib);
            for i in 0..(bs * ib) {
                ab[i] = gb[i] * ub[i];
            }
            sgemm_nt(bs, h, ib, 1.0, &ab, ib, &wd, ib, 0.0, &mut dp, h);

            // MSE gradient dP = 2/(B*H) * (P - Y)
            for i in 0..(bs * h) {
                dp[i] = (dp[i] - yb[i]) * grad_scale;
            }

            // Backward via Accelerate SGEMM
            sgemm_tn(h, ib, bs, 1.0, &dp, h, &ab, ib, 0.0, &mut dwd, ib);
            sgemm_nn(bs, ib, h, 1.0, &dp, h, &wd, ib, 0.0, &mut da, ib);
            for i in 0..(bs * ib) {
                dg[i] = da[i] * ub[i];
                du[i] = da[i] * gb[i];
            }
            sgemm_tn(ib, h, bs, 1.0, &dg, ib, &xb, h, 0.0, &mut dwg, h);
            sgemm_tn(ib, h, bs, 1.0, &du, ib, &xb, h, 0.0, &mut dwu, h);

            // Global L2 gradient clipping
            let mut norm_sq = 0.0f64;
            for &v in dwg.iter().chain(dwu.iter()).chain(dwd.iter()) {
                norm_sq += (v as f64) * (v as f64);
            }
            let grad_norm = norm_sq.sqrt() as f32;
            let clip_scale = if cfg.grad_clip > 0.0 && grad_norm > cfg.grad_clip {
                cfg.grad_clip / grad_norm
            } else {
                1.0
            };

            // Cosine learning rate schedule
            let progress = (step - 1) as f32 / (cfg.steps.max(1) as f32);
            let lr_t = cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            let step_size = lr_t / bc1;
            let inv_bc2_sqrt = 1.0 / bc2.sqrt();
            let wd_decay = 1.0 - lr_t * cfg.weight_decay;

            let adamw_step = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
                for i in 0..w.len() {
                    let gi = g[i] * clip_scale;
                    let mi = beta1 * m[i] + (1.0 - beta1) * gi;
                    let vi = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                    m[i] = mi;
                    v[i] = vi;
                    let denom = vi.sqrt() * inv_bc2_sqrt + eps;
                    w[i] = w[i] * wd_decay - step_size * (mi / denom);
                }
            };
            adamw_step(&mut wg, &dwg, &mut mg, &mut vg);
            adamw_step(&mut wu, &dwu, &mut mu, &mut vu);
            adamw_step(&mut wd, &dwd, &mut md, &mut vd);
        }
    }

    let final_train_rel_err = bilinear_rel_error(x_train, y_train, n_tr, h, ib, &wg, &wu, &wd);
    let final_val_rel_err = val_pair.map(|(xv, yv)| {
        let nv = xv.len() / h;
        bilinear_rel_error(xv, yv, nv, h, ib, &wg, &wu, &wd)
    });

    let layer = DistilledBilinearLayer {
        layer_idx,
        hidden_size: h,
        intermediate_size: ib,
        gate: ContiguousBf16WeightStore::from_f32_row_major(ib, h, &wg),
        up: ContiguousBf16WeightStore::from_f32_row_major(ib, h, &wu),
        down: ContiguousBf16WeightStore::from_f32_row_major(h, ib, &wd),
    };
    let report = BilinearLayerReport {
        layer_idx,
        orig_intermediate: orig_inter,
        new_intermediate: ib,
        closedform_train_rel_err,
        final_train_rel_err,
        final_val_rel_err,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    };
    (layer, report)
}

/// Spectral summary of the exact 3rd-order interaction tensor slice
/// $Q_u = \frac{1}{2}(W_g^T \mathrm{diag}(u^T W_d) W_u + W_u^T \mathrm{diag}(u^T W_d) W_g)$
/// for a bilinear MLP evaluated along output direction `u`.
#[derive(Debug, Clone)]
pub struct InteractionTensorSpectrum {
    /// Total squared Frobenius energy $\sum_i \lambda_i^2 = \|Q_u\|_F^2$.
    pub total_energy: f32,
    /// Top-$k$ eigenvalues ordered by descending $|\lambda|$.
    pub top_eigenvalues: Vec<f32>,
    /// Fraction of total squared energy captured by the top-$k$ eigenmodes.
    pub top_k_energy_fraction: f32,
}

/// Form the exact symmetric interaction matrix `Q_u` (`[H, H]`) of a pure Bilinear MLP
/// for a given output direction `u` (`len == H`), and extract its top-`k` dominant
/// eigenvalues via deflated power iteration.
pub fn analyze_bilinear_interaction_spectrum(
    mlp: &Mlp,
    output_direction: &[f32],
    top_k: usize,
    power_iters: usize,
) -> InteractionTensorSpectrum {
    let h = mlp.gate_proj.in_features();
    let ib = mlp.intermediate_size();
    assert_eq!(output_direction.len(), h);

    let wg = mlp.gate_proj.to_f32_row_major(); // [ib, h]
    let wu = mlp.up_proj.to_f32_row_major();   // [ib, h]
    let wd = mlp.down_proj.to_f32_row_major(); // [h, ib]

    // w_eff[j] = sum_r u[r] * W_d[r, j]
    let mut w_eff = vec![0.0f32; ib];
    for r in 0..h {
        let ur = output_direction[r];
        if ur == 0.0 {
            continue;
        }
        let row = &wd[r * ib..(r + 1) * ib];
        for j in 0..ib {
            w_eff[j] += ur * row[j];
        }
    }

    // Scale rows of W_g by w_eff: W_gs[j, :] = w_eff[j] * W_g[j, :]
    let mut w_gs = wg;
    for j in 0..ib {
        let s = w_eff[j];
        for v in &mut w_gs[j * h..(j + 1) * h] {
            *v *= s;
        }
    }

    // A = W_gs^T @ W_u  ([h, h]) via Accelerate SGEMM
    let mut q_sym = vec![0.0f32; h * h];
    sgemm_tn(h, h, ib, 1.0, &w_gs, h, &wu, h, 0.0, &mut q_sym, h);
    // Symmetrize Q_u = 0.5 * (A + A^T)
    let mut total_energy = 0.0f64;
    for r in 0..h {
        for c in r..h {
            let v = 0.5 * (q_sym[r * h + c] + q_sym[c * h + r]);
            q_sym[r * h + c] = v;
            q_sym[c * h + r] = v;
            if r == c {
                total_energy += (v as f64) * (v as f64);
            } else {
                total_energy += 2.0 * (v as f64) * (v as f64);
            }
        }
    }

    let k = top_k.min(h);
    let mut top_eigs = Vec::with_capacity(k);
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut rng = StdRng::seed_from_u64(0x7E50_4E16);
    let mut tmp = vec![0.0f32; h];

    for _ in 0..k {
        let mut v: Vec<f32> = (0..h).map(|_| rng.gen::<f32>() - 0.5).collect();
        orthogonalize_and_normalize(&mut v, &basis);

        let mut lambda = 0.0f32;
        for _ in 0..power_iters.max(10) {
            // tmp = Q_u v
            sgemm_nt(1, h, h, 1.0, &v, h, &q_sym, h, 0.0, &mut tmp, h);
            // Deflate previously extracted eigenmodes: tmp -= sum_j lambda_j (b_j · v) b_j
            for (b, &lam_b) in basis.iter().zip(top_eigs.iter()) {
                let dot: f32 = b.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
                let coeff = lam_b * dot;
                for (t, &bi) in tmp.iter_mut().zip(b.iter()) {
                    *t -= coeff * bi;
                }
            }
            lambda = v.iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
            let norm: f32 = tmp.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm < 1e-12 {
                lambda = 0.0;
                break;
            }
            for i in 0..h {
                v[i] = tmp[i] / norm;
            }
            orthogonalize_and_normalize(&mut v, &basis);
        }
        top_eigs.push(lambda);
        basis.push(v);
    }

    let captured: f64 = top_eigs.iter().map(|&l| (l as f64) * (l as f64)).sum();
    let frac = if total_energy > 1e-18 {
        (captured / total_energy).min(1.0) as f32
    } else {
        1.0
    };

    InteractionTensorSpectrum {
        total_energy: total_energy as f32,
        top_eigenvalues: top_eigs,
        top_k_energy_fraction: frac,
    }
}

fn orthogonalize_and_normalize(v: &mut [f32], basis: &[Vec<f32>]) {
    for b in basis {
        let dot: f32 = v.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        for (vi, &bi) in v.iter_mut().zip(b.iter()) {
            *vi -= dot * bi;
        }
    }
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for vi in v.iter_mut() {
            *vi *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::mlp::MlpActivation;

    #[test]
    fn test_distill_swiglu_to_compact_bilinear_reduces_error_and_roundtrips_kbl1() {
        let (h, inter, n_tr, n_val) = (32usize, 64usize, 128usize, 32usize);
        let mut rng = StdRng::seed_from_u64(42);
        let mut mlp = Mlp::new(h, inter);
        for r in 0..inter {
            let row_g: Vec<f32> = (0..h).map(|_| (rng.gen::<f32>() - 0.5) * 0.3).collect();
            let row_u: Vec<f32> = (0..h).map(|_| (rng.gen::<f32>() - 0.5) * 0.3).collect();
            mlp.gate_proj.weights.set_weights(r, &row_g);
            mlp.up_proj.weights.set_weights(r, &row_u);
        }
        for r in 0..h {
            let row_d: Vec<f32> = (0..inter).map(|_| (rng.gen::<f32>() - 0.5) * 0.3).collect();
            mlp.down_proj.weights.set_weights(r, &row_d);
        }

        // Generate structured low-rank-ish input activations (like real LLM residual streams)
        let mut x_tr = vec![0.0f32; n_tr * h];
        let mut x_va = vec![0.0f32; n_val * h];
        for v in x_tr.iter_mut().chain(x_va.iter_mut()) {
            *v = (rng.gen::<f32>() - 0.5) * 1.2;
        }
        let mut y_tr = vec![0.0f32; n_tr * h];
        let mut y_va = vec![0.0f32; n_val * h];
        mlp.forward_batch_into(&x_tr, n_tr, &mut y_tr);
        mlp.forward_batch_into(&x_va, n_val, &mut y_va);

        let cfg = BilinearDistillConfig {
            width_ratio: 0.50,
            steps: 60,
            batch_size: 64,
            lr: 5e-3,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            ridge_lambda_ratio: 0.05,
            store_bf16: true,
            seed: 7,
        };
        let (distilled, report) = distill_mlp_layer(0, &mlp, &x_tr, &y_tr, Some((&x_va, &y_va)), &cfg);
        assert_eq!(report.new_intermediate, 32);
        assert!(
            report.final_train_rel_err < report.closedform_train_rel_err * 0.85,
            "AdamW should substantially improve over closed-form init: {} vs {}",
            report.final_train_rel_err,
            report.closedform_train_rel_err
        );
        assert!(report.final_train_rel_err < 0.40, "train_err={}", report.final_train_rel_err);

        // Apply to Mlp and verify forward_into matches forward_batch_into in Bilinear mode
        let (g, u, d) = distilled.to_linears(true);
        mlp.replace_with_bilinear(g, u, d);
        assert_eq!(mlp.activation, MlpActivation::Bilinear);
        assert_eq!(mlp.intermediate_size(), 32);

        let mut single_out = vec![0.0f32; h];
        let mut gb = vec![0.0f32; 32];
        let mut ub = vec![0.0f32; 32];
        mlp.forward_into(&x_va[..h], &mut single_out, &mut gb, &mut ub);

        let mut batch_out = vec![0.0f32; n_val * h];
        mlp.forward_batch_into(&x_va, n_val, &mut batch_out);
        for i in 0..h {
            assert!((single_out[i] - batch_out[i]).abs() < 1e-3);
        }

        // Test 3rd-order interaction tensor spectral analysis
        let mut u_dir = vec![0.0f32; h];
        u_dir[0] = 1.0;
        let spec = analyze_bilinear_interaction_spectrum(&mlp, &u_dir, 8, 25);
        assert!(spec.total_energy > 0.0);
        assert!(spec.top_k_energy_fraction > 0.2 && spec.top_k_energy_fraction <= 1.001);

        // Test KBL1 save/load roundtrip
        let tmp = std::env::temp_dir().join("klearu_test_bilinear.kbl1");
        let ckpt = BilinearCheckpoint {
            num_layers: 1,
            hidden_size: h,
            layers: vec![distilled],
        };
        ckpt.save(&tmp).unwrap();
        let loaded = BilinearCheckpoint::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.layers.len(), 1);
        assert_eq!(loaded.layers[0].intermediate_size, 32);
    }
}
