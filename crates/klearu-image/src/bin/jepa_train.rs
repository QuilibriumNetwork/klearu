//! jepa_train — Standalone CPU benchmark & training CLI for Klearu's JEPA Systems A–D + N, T, U, V:
//!
//! - **A. Koopman-JEPA World Model & 1-Step Linear Flow** (Zero EMA teacher!)
//! - **B. Cramér–Wold / SIGReg-JEPA with Analytic Kerdock ETF Slicing** + Leech $\Lambda_{24}$ SQNR
//! - **C. JEPA-Prior Schrödinger Bridge & Log-Sinkhorn OT** + Tropical $(\max, +)$ Limit & Trajectory Straightening
//! - **D. Symplectic-Langevin BAOAB Latent Energy Guidance** (Zero 2× CFG doubling)
//! - **E (System N). JL-32 Square-Root Kalman Monitor & DARE-SDA LQR Planner**
//! - **F (System T). Sylvester Cross-Model Koopman Alignment**
//! - **G (System U). Balanced Truncation of Schur-SSM**
//! - **H (System V). Port-Hamiltonian Dissipative JEPA Refiner**
//!
//! Example:
//! ```bash
//! cargo run --release -p klearu-image --bin jepa_train -- \
//!     --dim 64 --steps 200 --sigreg-weight 1.0 --sinkhorn-eps 0.1
//! ```

use std::time::Instant;

use clap::Parser;
use klearu_accel::leech::{LeechBits, LEECH_GROUP_SIZE};
use klearu_accel::schur_ssm::{SchurSsmConfig, SchurSsmLayer};
use klearu_image::jepa::{
    align_jepa_student_to_teacher, compress_jepa_schur_ssm, evaluate_flow_straightness,
    measure_leech_sqnr_db, EnergyConstraint, JepaEnergyGoal, JepaKalmanMonitor, JepaLqrPlanner,
    JepaSymplecticPlanner, KoopmanFlow, KoopmanGenerator, KoopmanJepaConfig, KoopmanJepaModel,
    LogSinkhornBridge, PortHamiltonianJepaRefiner, SigRegEtfConfig, SigRegEtfLoss, SinkhornConfig,
    SymplecticLangevinConfig,
};

#[derive(Parser, Debug)]
#[command(
    name = "jepa_train",
    about = "Train a Koopman-JEPA world model with SIGReg-ETF (zero EMA teacher) and benchmark Systems A-D + N/T/U/V"
)]
struct Cli {
    /// Latent & observation dimension `d` (power of 2 >= 4 activates Analytic Kerdock ETF).
    #[arg(long, default_value_t = 64)]
    dim: usize,

    /// Number of Koopman-JEPA training steps.
    #[arg(long, default_value_t = 200)]
    steps: usize,

    /// Weight on the SIGReg-ETF isotropic Gaussianity regularizer (replaces EMA teacher).
    #[arg(long, default_value_t = 1.0)]
    sigreg_weight: f32,

    /// Entropic regularization temperature `eps` for Log-Sinkhorn OT.
    #[arg(long, default_value_t = 0.1)]
    sinkhorn_eps: f64,

    /// Minibatch size for training and evaluation.
    #[arg(long, default_value_t = 48)]
    batch_size: usize,

    /// Action conditioning dimension `A`.
    #[arg(long, default_value_t = 2)]
    action_dim: usize,

    /// Skew-symmetric generator half-rank `r`.
    #[arg(long, default_value_t = 6)]
    skew_rank: usize,

    /// Adam learning rate for Koopman-JEPA training.
    #[arg(long, default_value_t = 0.015)]
    lr: f32,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 2026)]
    seed: u64,

    /// Skip Systems N, T, U, V stages (run only legacy Systems A-D).
    #[arg(long, default_value_t = false)]
    skip_mv: bool,

    /// Run System N JL-32 Square-Root Kalman Monitor (`true`/`false`).
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    kalman_monitor: bool,

    /// Run System N DARE-SDA LQR Planner (`true`/`false`).
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    lqr_plan: bool,

    /// Run System T Sylvester Cross-Model Koopman Alignment (`true`/`false`).
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    sylvester_align: bool,

    /// Run System U Balanced Truncation of Schur-SSM (`true`/`false`).
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    schur_ssm_compress: bool,

    /// Run System V Port-Hamiltonian Dissipative JEPA Refiner (`true`/`false`).
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        action = clap::ArgAction::Set
    )]
    port_hamiltonian: bool,

    /// Target JL projection dimension for System N Kalman Monitor (clamped to `<= dim`).
    #[arg(long, default_value_t = 32)]
    kalman_dim: usize,

    /// Target compressed state rank for System U Schur-SSM balanced truncation.
    #[arg(long, default_value_t = 12)]
    schur_ssm_rank: usize,

    /// Anchor weight `lambda_anchor` for System T Sylvester alignment.
    #[arg(long, default_value_t = 0.5)]
    sylvester_lambda: f64,

    /// Training steps for System V Port-Hamiltonian JEPA refiner.
    #[arg(long, default_value_t = 60)]
    ph_steps: usize,
}

#[derive(Clone)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn fill_normal_f32(&mut self, len: usize, std_dev: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (self.next_normal() as f32) * std_dev)
            .collect()
    }
}

/// Apply a smooth invertible nonlinear observation warp `x = s + 0.15 * tanh(s)`.
fn warp_obs(s: &[f32]) -> Vec<f32> {
    s.iter().map(|&v| v + 0.15 * v.tanh()).collect()
}

fn mse_and_cosine(pred: &[f32], target: &[f32], batch: usize, dim: usize) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut cos_sum = 0.0_f64;
    for b in 0..batch {
        let p = &pred[b * dim..(b + 1) * dim];
        let t = &target[b * dim..(b + 1) * dim];
        let mut dot = 0.0_f64;
        let mut np = 0.0_f64;
        let mut nt = 0.0_f64;
        for i in 0..dim {
            let pi = p[i] as f64;
            let ti = t[i] as f64;
            sq += (pi - ti).powi(2);
            dot += pi * ti;
            np += pi * pi;
            nt += ti * ti;
        }
        let denom = (np.sqrt() * nt.sqrt()).max(1e-12);
        cos_sum += dot / denom;
    }
    (sq / ((batch * dim) as f64), cos_sum / (batch as f64))
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Build `rows` orthonormal basis vectors in `R^cols` via deterministic Gaussian draws + 2-pass MGS.
fn orthonormal_rows(rows: usize, cols: usize, rng: &mut Rng64) -> Vec<f64> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rows);
    for _ in 0..rows {
        let mut v: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();
        for _ in 0..2 {
            for prev in &basis {
                let dot: f64 = prev.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
                for j in 0..cols {
                    v[j] -= dot * prev[j];
                }
            }
        }
        let nrm = l2_norm(&v).max(1e-12);
        for x in &mut v {
            *x /= nrm;
        }
        basis.push(v);
    }
    let mut out = Vec::with_capacity(rows * cols);
    for row in basis {
        out.extend_from_slice(&row);
    }
    out
}

/// Dense `n x n` row-major matrix multiplication `A * B`.
fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    c
}

/// Partial-pivoted Gaussian elimination solving `A X = B` (`A, B: n x n`).
fn solve_sq_mat(a_in: &[f64], b_in: &[f64], n: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != k {
            for c in 0..n {
                a.swap(k * n + c, piv * n + c);
                b.swap(k * n + c, piv * n + c);
            }
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let f = a[r * n + k] / diag;
            a[r * n + k] = 0.0;
            for c in (k + 1)..n {
                a[r * n + c] -= f * a[k * n + c];
            }
            for c in 0..n {
                b[r * n + c] -= f * b[k * n + c];
            }
        }
    }
    let mut x = vec![0.0_f64; n * n];
    for i in (0..n).rev() {
        let inv_d = 1.0 / a[i * n + i];
        for c in 0..n {
            let mut s = b[i * n + c];
            for j in (i + 1)..n {
                s -= a[i * n + j] * x[j * n + c];
            }
            x[i * n + c] = s * inv_d;
        }
    }
    x
}

fn main() {
    let t_total = Instant::now();
    let cli = Cli::parse();
    let dim = cli.dim;
    let batch = cli.batch_size;
    let mut rng = Rng64::new(cli.seed);

    println!("========================================================================");
    println!(" Klearu JEPA Systems A–D + N/T/U/V: Koopman, Kalman-LQR, Sylvester, SSM, PH");
    println!("========================================================================");
    println!(
        "Config: dim={dim}, steps={}, batch={batch}, action_dim={}, skew_rank={}, sigreg_weight={}, sinkhorn_eps={}",
        cli.steps, cli.action_dim, cli.skew_rank, cli.sigreg_weight, cli.sinkhorn_eps
    );
    println!();

    // ========================================================================
    // System A: Koopman-JEPA World Model (ZERO EMA Teacher) & 1-Step Flow
    // ========================================================================
    println!("--- [System A] Koopman-JEPA World Model (Zero EMA Teacher) & 1-Step Flow ---");
    let mut gt_gen = KoopmanGenerator::new(dim, cli.action_dim, cli.skew_rank, cli.seed ^ 0xA11CE);
    // Gentle damping so 20-step trajectories keep strong signal across persistent oscillatory modes.
    for (i, d_raw) in gt_gen.damping_raw.iter_mut().enumerate() {
        let frac = (i as f32) / (dim.max(2) as f32);
        *d_raw = -5.5 + 1.5 * frac; // softplus(-5.5..-4.0) ~ 0.004..0.018
    }

    let mut cfg = KoopmanJepaConfig::new(dim, cli.action_dim);
    cfg.hidden_dim = dim * 2;
    cfg.skew_rank = cli.skew_rank;
    cfg.sigreg_weight = cli.sigreg_weight;
    cfg.seed = cli.seed;
    let mut model = KoopmanJepaModel::new(cfg);

    println!(
        "SIGReg-ETF backend: {} ({} unit spherical slices, {} Gauss-Hermite nodes)",
        if model.sigreg.uses_analytic_etf() {
            "Analytic Kerdock/Gold ETF (FWHT)"
        } else {
            "Deterministic Orthogonal Fallback"
        },
        model.sigreg.num_slices(),
        model.sigreg.quad_nodes().len()
    );

    let t_train = Instant::now();
    let log_every = (cli.steps / 5).max(1);
    let mut first_metrics = None;
    let mut last_metrics = None;

    for step in 1..=cli.steps {
        let action: Vec<f32> = (0..cli.action_dim)
            .map(|_| (rng.next_f64() * 2.0 - 1.0) as f32)
            .collect();
        let s_t = rng.fill_normal_f32(batch * dim, 1.0);
        let s_next = gt_gen.evolve(&s_t, &action, 1.0, batch);
        let x_t = warp_obs(&s_t);
        let x_next = warp_obs(&s_next);

        // Cosine learning rate decay from cli.lr -> 0.15 * cli.lr.
        let prog = (step as f32) / (cli.steps.max(1) as f32);
        let lr = cli.lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

        let m = model.train_step(&x_t, &action, &x_next, 1.0, batch, lr);
        if first_metrics.is_none() {
            first_metrics = Some(m.clone());
        }
        if step == 1 || step % log_every == 0 || step == cli.steps {
            println!(
                "  step {:4}/{:<4} | total={:.5} | pred={:.5} | sigreg={:.5} | |mu|={:.3} | std={:.3} | |g|={:.3}",
                step,
                cli.steps,
                m.total_loss,
                m.pred_loss,
                m.sigreg_loss,
                m.latent_mean_norm,
                m.latent_std_mean,
                m.grad_norm
            );
        }
        last_metrics = Some(m);
    }
    let train_secs = t_train.elapsed().as_secs_f64();
    if let (Some(m0), Some(m1)) = (first_metrics, last_metrics) {
        println!(
            "Training finished in {:.2}s | pred_loss: {:.5} -> {:.5} ({:.1}x drop) | sigreg: {:.5} -> {:.5}",
            train_secs,
            m0.pred_loss,
            m1.pred_loss,
            m0.pred_loss / m1.pred_loss.max(1e-9),
            m0.sigreg_loss,
            m1.sigreg_loss
        );
    }

    // Held-out O(1) Koopman rollout accuracy: 1-step vs 20-step jump!
    let eval_action: Vec<f32> = (0..cli.action_dim)
        .map(|i| if i % 2 == 0 { 0.6 } else { -0.4 })
        .collect();
    let s_eval0 = rng.fill_normal_f32(batch * dim, 1.0);
    let x_eval0 = warp_obs(&s_eval0);
    let x_eval1 = warp_obs(&gt_gen.evolve(&s_eval0, &eval_action, 1.0, batch));
    let x_eval20 = warp_obs(&gt_gen.evolve(&s_eval0, &eval_action, 20.0, batch));

    let z_pred1 = model.predict_latent(&x_eval0, &eval_action, 1.0, batch);
    let z_true1 = model.encode(&x_eval1, batch);
    let (mse1, cos1) = mse_and_cosine(&z_pred1, &z_true1, batch, dim);

    let z_pred20 = model.predict_latent(&x_eval0, &eval_action, 20.0, batch);
    let z_true20 = model.encode(&x_eval20, batch);
    let (mse20, cos20) = mse_and_cosine(&z_pred20, &z_true20, batch, dim);

    let (decays, freqs) = model.generator.spectrum(&eval_action);
    let min_decay = decays.first().copied().unwrap_or(0.0);
    let max_decay = decays.last().copied().unwrap_or(0.0);
    let max_freq = freqs.iter().copied().fold(0.0_f64, f64::max);

    // 1-step KoopmanFlow vs 1000-step RK4 on learned generator.
    let bias: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37).sin() * 0.25).collect();
    let flow = KoopmanFlow::from_generator(&model.generator, &eval_action, &bias);
    let z0_flow: Vec<f64> = (0..dim).map(|_| rng.next_normal()).collect();
    let t_flow_1 = Instant::now();
    let z_1step = flow.solve_one_step_f64(&z0_flow, 5.0);
    let dt_1step_us = t_flow_1.elapsed().as_secs_f64() * 1e6;
    let t_flow_rk4 = Instant::now();
    let z_rk4 = flow.integrate_rk4_f64(&z0_flow, 5.0, 1000);
    let dt_rk4_us = t_flow_rk4.elapsed().as_secs_f64() * 1e6;
    let flow_rel_err = l2_dist(&z_1step, &z_rk4) / l2_norm(&z_1step).max(1e-12);

    println!("  O(1) Rollout (dt=1 ): MSE={mse1:.5}, Cosine={cos1:.4}");
    println!("  O(1) Rollout (dt=20): MSE={mse20:.5}, Cosine={cos20:.4}");
    println!(
        "  Learned Spectrum: slow_decay={min_decay:.5}, fast_decay={max_decay:.5}, max_osc_freq={max_freq:.4} (Lyapunov stable: min_decay > 0)"
    );
    println!(
        "  1-Step KoopmanFlow vs 1000-Step RK4 (t=5.0): rel_err={flow_rel_err:.3e} ({dt_1step_us:.0} us vs {dt_rk4_us:.0} us)"
    );
    println!();

    // ========================================================================
    // System B: SIGReg-ETF Gaussianization & Leech Lambda_24 VQ SQNR Gain
    // ========================================================================
    println!("--- [System B] SIGReg-ETF Gaussianization & Leech Lambda_24 VQ SQNR ---");
    let sig_batch = (LEECH_GROUP_SIZE * 4).div_ceil(dim).max(32);
    let sigreg = SigRegEtfLoss::new(SigRegEtfConfig::new(dim));
    let mut z_heavy = vec![0.0_f32; sig_batch * dim];
    for v in &mut z_heavy {
        let g = rng.next_normal();
        *v = (0.7 + 0.6 * g + 0.45 * g * g + 0.12 * g * g * g) as f32;
    }

    let sig_loss_before = sigreg.loss(&z_heavy, sig_batch);
    let sqnr15_before = measure_leech_sqnr_db(&z_heavy, LeechBits::Bit1_5);
    let sqnr25_before = measure_leech_sqnr_db(&z_heavy, LeechBits::Bit2_5);

    // Adam optimization directly on latents under SigRegEtfLoss.
    let mut m_buf = vec![0.0_f32; z_heavy.len()];
    let mut v_buf = vec![0.0_f32; z_heavy.len()];
    for step in 1..=260i32 {
        let (_, grad) = sigreg.loss_and_grad(&z_heavy, sig_batch);
        let bc1 = 1.0 - 0.9_f32.powi(step);
        let bc2 = 1.0 - 0.999_f32.powi(step);
        for i in 0..z_heavy.len() {
            m_buf[i] = 0.9 * m_buf[i] + 0.1 * grad[i];
            v_buf[i] = 0.999 * v_buf[i] + 0.001 * grad[i] * grad[i];
            z_heavy[i] -= 0.1 * (m_buf[i] / bc1) / ((v_buf[i] / bc2).sqrt() + 1e-8);
        }
    }

    let sig_loss_after = sigreg.loss(&z_heavy, sig_batch);
    let sqnr15_after = measure_leech_sqnr_db(&z_heavy, LeechBits::Bit1_5);
    let sqnr25_after = measure_leech_sqnr_db(&z_heavy, LeechBits::Bit2_5);

    println!(
        "  SIGReg-ETF Loss: {:.5} -> {:.5} ({:.1}x drop)",
        sig_loss_before,
        sig_loss_after,
        sig_loss_before / sig_loss_after.max(1e-9)
    );
    println!(
        "  Leech Lambda_24 Bit1_5 SQNR: {:.2} dB -> {:.2} dB ({:+.2} dB gain)",
        sqnr15_before,
        sqnr15_after,
        sqnr15_after - sqnr15_before
    );
    println!(
        "  Leech Lambda_24 Bit2_5 SQNR: {:.2} dB -> {:.2} dB ({:+.2} dB gain)",
        sqnr25_before,
        sqnr25_after,
        sqnr25_after - sqnr25_before
    );
    println!();

    // ========================================================================
    // System C: JEPA-Prior Schrödinger Bridge, Log-Sinkhorn OT & Tropical Limit
    // ========================================================================
    println!("--- [System C] Log-Sinkhorn Schrödinger Bridge & Tropical (max, +) Limit ---");
    let ot_batch = 32;
    let ot_dim = 4;
    let x0_ot = rng.fill_normal_f32(ot_batch * ot_dim, 1.0);
    let mut x1_ot = vec![0.0_f32; ot_batch * ot_dim];
    for i in 0..ot_batch {
        let sign0 = if (i & 1) == 0 { 2.8_f32 } else { -2.8_f32 };
        let sign1 = if (i & 2) == 0 { 2.8_f32 } else { -2.8_f32 };
        x1_ot[i * ot_dim] = sign0 + 0.35 * (rng.next_normal() as f32);
        x1_ot[i * ot_dim + 1] = sign1 + 0.35 * (rng.next_normal() as f32);
        for k in 2..ot_dim {
            x1_ot[i * ot_dim + k] = 0.5 * (rng.next_normal() as f32);
        }
    }

    let bridge = LogSinkhornBridge::new(SinkhornConfig {
        eps: cli.sinkhorn_eps,
        max_iters: 5000,
        tol: 1e-8,
        anneal_stages: 5,
    });
    let sol = bridge.solve(&x0_ot, &x1_ot, ot_batch, ot_dim);
    let perm = bridge.permutation_pairing(&sol);
    let x1_paired = LogSinkhornBridge::apply_permutation(&x1_ot, &perm, ot_dim);

    let indep_m = evaluate_flow_straightness(&x0_ot, &x1_ot, ot_batch, ot_dim, 1.5);
    let ot_m = evaluate_flow_straightness(&x0_ot, &x1_paired, ot_batch, ot_dim, 1.5);

    // Tropical (max, +) eps -> 0+ limit table on an 8x8 cost submatrix
    let n_trop = 8;
    let cost_full = LogSinkhornBridge::squared_euclidean_cost(&x0_ot, &x1_ot, ot_batch, ot_dim);
    let mut cost_sub = vec![0.0_f64; n_trop * n_trop];
    for i in 0..n_trop {
        for j in 0..n_trop {
            cost_sub[i * n_trop + j] = cost_full[i * ot_batch + j];
        }
    }
    let c1 = LogSinkhornBridge::tropical_limit_cost(&cost_sub, 1.0);
    let c01 = LogSinkhornBridge::tropical_limit_cost(&cost_sub, 0.1);
    let c001 = LogSinkhornBridge::tropical_limit_cost(&cost_sub, 0.01);
    let c_trop = LogSinkhornBridge::tropical_limit_cost(&cost_sub, 0.0);

    println!(
        "  Sinkhorn (eps={}): iters={}, marginal_err={:.3e}, transport_cost={:.4}",
        cli.sinkhorn_eps, sol.iters, sol.marginal_err, sol.transport_cost
    );
    println!(
        "  Tropical (max, +) Limit: eps=1.0 -> {:.4} | eps=0.1 -> {:.4} | eps=0.01 -> {:.4} | Tropical exact (eps=0) -> {:.4}",
        c1, c01, c001, c_trop
    );
    println!(
        "  Flow Straightening (Indep -> OT): curvature {:.4} -> {:.4} ({:.2}x straighter) | 2-step Euler err {:.4} -> {:.4} ({:.2}x lower)",
        indep_m.mean_curvature,
        ot_m.mean_curvature,
        indep_m.mean_curvature / ot_m.mean_curvature.max(1e-12),
        indep_m.two_step_euler_err,
        ot_m.two_step_euler_err,
        indep_m.two_step_euler_err / ot_m.two_step_euler_err.max(1e-12)
    );
    println!();

    // ========================================================================
    // System D: Symplectic-Langevin BAOAB Latent Energy Guidance
    // ========================================================================
    println!("--- [System D] Symplectic-Langevin BAOAB Multi-Constraint Planning ---");
    let radius = (dim as f64).sqrt();
    let q_star_raw: Vec<f64> = (0..dim).map(|_| rng.next_normal()).collect();
    let r_raw = l2_norm(&q_star_raw).max(1e-8);
    let q_star: Vec<f64> = q_star_raw.iter().map(|&v| v * (radius / r_raw)).collect();

    // Target latent = learned Koopman 1-step rollout of q_star.
    let q_star_f32: Vec<f32> = q_star.iter().map(|&v| v as f32).collect();
    let z_goal_f32 = model.generator.evolve(&q_star_f32, &eval_action, 1.0, 1);
    let z_goal: Vec<f64> = z_goal_f32.iter().map(|&v| v as f64).collect();

    // Place a repulsive obstacle near the antipodal start state.
    let obstacle: Vec<f64> = q_star.iter().map(|&v| -0.6 * v).collect();
    let q0_plan: Vec<f64> = obstacle.iter().map(|&v| v + 0.08).collect();
    let p0_cons: Vec<f64> = (0..dim).map(|_| 0.15 * rng.next_normal()).collect();

    let goal = JepaEnergyGoal::from_koopman_rollout(&model.generator, &eval_action, 1.0, z_goal, 2.0)
        .with_constraint(EnergyConstraint::NormShell {
            radius,
            weight: 0.05,
        })
        .with_constraint(EnergyConstraint::Repulsion {
            center: obstacle.clone(),
            sigma: 1.5,
            weight: 4.0,
        });

    // 1. Conservative Hamiltonian check (gamma = 0, tau = 0).
    let cons_planner = JepaSymplecticPlanner::new(SymplecticLangevinConfig {
        step_size: 0.01,
        friction: 0.0,
        temperature: 0.0,
        final_temperature: None,
        num_steps: 100,
        seed: cli.seed,
    });
    let cons_sum = cons_planner.plan(&goal, &q0_plan, Some(&p0_cons));
    let neg_p: Vec<f64> = cons_sum.p_final.iter().map(|&v| -v).collect();
    let rev_sum = cons_planner.plan(&goal, &cons_sum.q_final, Some(&neg_p));
    let rev_q_err = l2_dist(&rev_sum.q_final, &q0_plan);

    // 2. Damped/Langevin multi-constraint planning (gamma > 0, zero 2x CFG doubling!).
    let lang_planner = JepaSymplecticPlanner::new(SymplecticLangevinConfig {
        step_size: 0.05,
        friction: 1.6,
        temperature: 0.02,
        final_temperature: Some(0.0),
        num_steps: 250,
        seed: cli.seed,
    });
    let plan_sum = lang_planner.plan(&goal, &q0_plan, None);
    let init_pred_e = goal.prediction_energy(&q0_plan);
    let final_pred_e = goal.prediction_energy(&plan_sum.q_final);
    let final_norm = l2_norm(&plan_sum.q_final);
    let init_obs_d = l2_dist(&q0_plan, &obstacle);
    let final_obs_d = l2_dist(&plan_sum.q_final, &obstacle);

    println!(
        "  Conservative BAOAB (gamma=0, 100 steps): H0={:.4}, max_H_drift={:.3e}, time_reversal_err={:.3e}",
        cons_sum.initial_hamiltonian, cons_sum.max_hamiltonian_drift, rev_q_err
    );
    println!(
        "  Multi-Constraint Planning (gamma=1.6, 250 steps): total_V {:.4} -> {:.4} ({:.1}x drop)",
        plan_sum.initial_potential,
        plan_sum.final_potential,
        plan_sum.initial_potential / plan_sum.final_potential.max(1e-12)
    );
    println!(
        "    JEPA pred_V: {:.4} -> {:.4} | norm_shell: {:.3} (target {:.3}) | obstacle clearance: {:.3} -> {:.3}",
        init_pred_e, final_pred_e, final_norm, radius, init_obs_d, final_obs_d
    );
    println!();

    // ========================================================================
    // [E] System N: JL-32 Square-Root Kalman Monitor & DARE-SDA LQR Planner
    // ========================================================================
    if !cli.skip_mv && (cli.kalman_monitor || cli.lqr_plan) {
        println!("--- [E] System N: JL-32 Square-Root Kalman Monitor & DARE-SDA LQR Planner ---");

        if cli.kalman_monitor {
            let t_kf = Instant::now();
            let k_dim = cli.kalman_dim.clamp(1, dim);
            let sub_dim = (dim / 2).clamp(1, 12).min(dim.saturating_sub(1).max(1));
            let n_basis = (sub_dim + 1).min(dim);
            let basis = orthonormal_rows(n_basis, dim, &mut rng);
            let u_sub = &basis[..sub_dim * dim];
            let v_orth = if n_basis > sub_dim {
                &basis[sub_dim * dim..(sub_dim + 1) * dim]
            } else {
                &basis[..dim]
            };

            let project_to_sub = |z: &[f32]| -> Vec<f32> {
                let mut coeffs = vec![0.0_f64; sub_dim];
                for r in 0..sub_dim {
                    let row = &u_sub[r * dim..(r + 1) * dim];
                    let mut dot = 0.0_f64;
                    for j in 0..dim {
                        dot += row[j] * (z[j] as f64);
                    }
                    coeffs[r] = dot;
                }
                let mut out = vec![0.0_f32; dim];
                for r in 0..sub_dim {
                    let c = coeffs[r];
                    let row = &u_sub[r * dim..(r + 1) * dim];
                    for j in 0..dim {
                        out[j] += (c * row[j]) as f32;
                    }
                }
                out
            };

            let num_frames = 48usize;
            let mut z_cur = project_to_sub(&rng.fill_normal_f32(dim, 1.0));
            let mut frames = Vec::with_capacity(num_frames * dim);
            for _ in 0..num_frames {
                frames.extend_from_slice(&z_cur);
                let stepped = model.generator.evolve(&z_cur, &eval_action, 0.25, 1);
                let noise = project_to_sub(&rng.fill_normal_f32(dim, 0.03));
                z_cur = project_to_sub(
                    &stepped
                        .iter()
                        .zip(noise.iter())
                        .map(|(&a, &b)| a + b)
                        .collect::<Vec<f32>>(),
                );
            }

            let mut monitor = JepaKalmanMonitor::fit_from_trajectory(
                &frames,
                num_frames,
                dim,
                Some(k_dim),
                cli.seed ^ 0x4B41_4C4D,
            )
            .expect("JepaKalmanMonitor fit failed");

            let z_norm = z_cur.clone();
            let z_orth_anom: Vec<f32> = z_norm
                .iter()
                .enumerate()
                .map(|(j, &v)| v + (2.0_f64 * v_orth[j]) as f32)
                .collect();
            let z_shift_anom: Vec<f32> = z_norm
                .iter()
                .enumerate()
                .map(|(j, &v)| v + (2.0_f64 * u_sub[j]) as f32)
                .collect();

            let s_orth = monitor.score_surprise(&z_orth_anom);
            let s_shift = monitor.score_surprise(&z_shift_anom);
            let s_norm = monitor.observe(&z_norm);
            let forecast = monitor.forecast_with_uncertainty(8);
            let tr_step1 = forecast.first().map(|x| x.1).unwrap_or(0.0);
            let tr_step8 = forecast.last().map(|x| x.1).unwrap_or(0.0);
            let kf_ms = t_kf.elapsed().as_secs_f64() * 1e3;

            println!(
                "  JL-{} Square-Root Kalman Monitor (subspace={}/{}d, {:.1} ms):",
                monitor.proj_dim, sub_dim, dim, kf_ms
            );
            println!(
                "    Mahalanobis surprise: normal={:.2} | orthogonal_anom={:.2} ({:.1}x) | shift_anom={:.2} ({:.1}x)",
                s_norm.mahalanobis_surprise,
                s_orth.mahalanobis_surprise,
                s_orth.mahalanobis_surprise / s_norm.mahalanobis_surprise.max(1e-9),
                s_shift.mahalanobis_surprise,
                s_shift.mahalanobis_surprise / s_norm.mahalanobis_surprise.max(1e-9),
            );
            println!(
                "    Normal log_lik={:.2} (innov={:.4}) | 8-step uncertainty tr(P): {:.4e} -> {:.4e}",
                s_norm.log_likelihood, s_norm.innovation_norm, tr_step1, tr_step8
            );
        }

        if cli.lqr_plan {
            let t_lqr = Instant::now();
            let planner =
                JepaLqrPlanner::from_koopman_generator(&model.generator, &eval_action, 0.5, 2.0, 0.5)
                    .expect("JepaLqrPlanner construction failed");
            let z_start_lqr: Vec<f32> = q0_plan.iter().map(|&v| v as f32).collect();
            let z_goal_lqr: Vec<f32> = q_star.iter().map(|&v| v as f32).collect();
            let rollout = planner.steer(&z_start_lqr, &z_goal_lqr, 20);
            let u0 = rollout.control_norms.first().copied().unwrap_or(0.0);
            let u_end = rollout.control_norms.last().copied().unwrap_or(0.0);
            let lqr_ms = t_lqr.elapsed().as_secs_f64() * 1e3;

            println!(
                "  DARE-SDA LQR Planner (dim={dim}, {} SDA iters, {:.1} ms):",
                planner.solution.iters, lqr_ms
            );
            println!(
                "    DARE residual={:.3e} | spectral norm: open={:.4} -> closed={:.4} | rho: {:.4} -> {:.4}",
                rollout.dare_residual,
                planner.open_loop_spectral_norm,
                planner.closed_loop_spectral_norm,
                planner.open_loop_spectral_radius,
                planner.closed_loop_spectral_radius
            );
            let shrink = rollout.initial_distance / rollout.final_distance.max(1e-15);
            let shrink_str = if shrink >= 1e4 {
                format!("{shrink:.2e}x")
            } else {
                format!("{shrink:.1}x")
            };
            println!(
                "    20-step steering dist: {:.4} -> {:.4e} ({shrink_str} shrink) | ||u||: {:.3} -> {:.3}",
                rollout.initial_distance,
                rollout.final_distance,
                u0,
                u_end
            );
        }
        println!();
    }

    // ========================================================================
    // [F] System T: Sylvester Cross-Model Koopman Alignment
    // ========================================================================
    if !cli.skip_mv && cli.sylvester_align {
        println!("--- [F] System T: Sylvester Cross-Model Koopman Alignment ---");
        let t_sylv = Instant::now();
        let d_align = dim.min(16);
        let k_full = model.generator.generator_matrix(&eval_action);
        // Leading principal block preserves exact skew + strict Lyapunov damping structure.
        let mut k_src = vec![0.0_f64; d_align * d_align];
        for i in 0..d_align {
            for j in 0..d_align {
                k_src[i * d_align + j] = k_full[i * dim + j];
            }
        }

        // Random invertible student->teacher transform T_true, conjugate K_tgt = T K_src T^{-1}.
        let mut t_true = vec![0.0_f64; d_align * d_align];
        let mut eye = vec![0.0_f64; d_align * d_align];
        for i in 0..d_align {
            eye[i * d_align + i] = 1.0_f64;
            for j in 0..d_align {
                t_true[i * d_align + j] =
                    0.3_f64 * rng.next_normal() + if i == j { 1.3_f64 } else { 0.0_f64 };
            }
        }
        let t_inv = solve_sq_mat(&t_true, &eye, d_align);
        let tk = matmul_sq(&t_true, &k_src, d_align);
        let k_tgt = matmul_sq(&tk, &t_inv, d_align);

        // Underdetermined anchor set: only d_align / 2 anchors (< d_align)!
        let n_anchors = (d_align / 2).max(2).min(d_align);
        let anchor_src: Vec<f64> = (0..n_anchors * d_align).map(|_| rng.next_normal()).collect();
        let mut anchor_tgt = vec![0.0_f64; n_anchors * d_align];
        for a in 0..n_anchors {
            for i in 0..d_align {
                let mut acc = 0.0_f64;
                for j in 0..d_align {
                    acc += t_true[i * d_align + j] * anchor_src[a * d_align + j];
                }
                anchor_tgt[a * d_align + i] = acc;
            }
        }

        let aligned = align_jepa_student_to_teacher(
            &k_src,
            d_align,
            &k_tgt,
            d_align,
            &anchor_src,
            &anchor_tgt,
            n_anchors,
            cli.sylvester_lambda,
        )
        .expect("Sylvester alignment failed");

        // Naive anchor-only ridge baseline for direct comparison.
        let mut g_xx = vec![0.0_f64; d_align * d_align];
        let mut g_yx = vec![0.0_f64; d_align * d_align];
        for a in 0..n_anchors {
            for i in 0..d_align {
                for j in 0..d_align {
                    g_xx[i * d_align + j] +=
                        anchor_src[a * d_align + i] * anchor_src[a * d_align + j];
                    g_yx[i * d_align + j] +=
                        anchor_tgt[a * d_align + i] * anchor_src[a * d_align + j];
                }
            }
        }
        for i in 0..d_align {
            g_xx[i * d_align + i] += 1e-4_f64;
        }
        let mut g_yx_t = vec![0.0_f64; d_align * d_align];
        for i in 0..d_align {
            for j in 0..d_align {
                g_yx_t[j * d_align + i] = g_yx[i * d_align + j];
            }
        }
        let t_naive_t = solve_sq_mat(&g_xx, &g_yx_t, d_align);
        let mut t_naive = vec![0.0_f64; d_align * d_align];
        for i in 0..d_align {
            for j in 0..d_align {
                t_naive[i * d_align + j] = t_naive_t[j * d_align + i];
            }
        }
        let kt_tn = matmul_sq(&k_tgt, &t_naive, d_align);
        let tn_ks = matmul_sq(&t_naive, &k_src, d_align);
        let naive_inter = l2_dist(&kt_tn, &tn_ks) / l2_norm(&kt_tn).max(1e-12);

        // Held-out student->teacher latent transfer accuracy.
        let z_test = rng.fill_normal_f32(d_align, 1.0);
        let z_sylv = aligned.map_student_to_teacher(&z_test);
        let z_sylv_64: Vec<f64> = z_sylv.iter().map(|&v| v as f64).collect();
        let mut z_true = vec![0.0_f64; d_align];
        let mut z_naive = vec![0.0_f64; d_align];
        for i in 0..d_align {
            for j in 0..d_align {
                z_true[i] += t_true[i * d_align + j] * (z_test[j] as f64);
                z_naive[i] += t_naive[i * d_align + j] * (z_test[j] as f64);
            }
        }
        let sylv_test_err = l2_dist(&z_sylv_64, &z_true) / l2_norm(&z_true).max(1e-12);
        let naive_test_err = l2_dist(&z_naive, &z_true) / l2_norm(&z_true).max(1e-12);
        let sylv_ms = t_sylv.elapsed().as_secs_f64() * 1e3;

        println!(
            "  Subspace d={d_align}, anchors={n_anchors} (< d), lambda={}, {:.1} ms:",
            cli.sylvester_lambda, sylv_ms
        );
        println!(
            "    Intertwining rel_err: Sylvester={:.3e} vs Naive={:.3e} | anchor_fit={:.3e}",
            aligned.intertwining_rel_err, naive_inter, aligned.anchor_rel_err
        );
        println!(
            "    Held-out student->teacher map rel_err: Sylvester={:.3e} vs Naive={:.3e}",
            sylv_test_err, naive_test_err
        );
        println!();
    }

    // ========================================================================
    // [G] System U: Balanced Truncation of Schur-SSM
    // ========================================================================
    if !cli.skip_mv && cli.schur_ssm_compress {
        println!("--- [G] System U: Balanced Truncation of Schur-SSM ---");
        let t_ssm = Instant::now();
        let d_model_ssm = dim.min(16);
        let d_state_ssm = (cli.schur_ssm_rank * 2).max(16);
        let target_rank = cli.schur_ssm_rank.clamp(1, d_state_ssm);
        let mut ssm = SchurSsmLayer::new(SchurSsmConfig {
            d_model: d_model_ssm,
            d_state: d_state_ssm,
            band_width: 2,
            seed: cli.seed ^ 0x5353_4D55,
        });
        // Multi-scale mode coupling decay (dominant slow world-model modes + weaker fast modes).
        for s in 0..d_state_ssm {
            let decay = 0.80_f32.powi((s / 2) as i32);
            for m in 0..d_model_ssm {
                ssm.b_proj[s * d_model_ssm + m] *= decay;
                ssm.c_proj[m * d_state_ssm + s] *= decay;
            }
        }
        let report =
            compress_jepa_schur_ssm(&ssm, target_rank).expect("compress_jepa_schur_ssm failed");
        let ssm_ms = t_ssm.elapsed().as_secs_f64() * 1e3;
        let hsv = &report.result.hankel_singular_values;
        let sv_top = hsv.first().copied().unwrap_or(0.0);
        let sv_cut = hsv.get(report.result.truncated_rank).copied().unwrap_or(0.0);

        println!(
            "  SchurSsmLayer (d_model={d_model_ssm}): state {} -> {} ({:.2}x compression, {:.1} ms)",
            report.result.original_rank,
            report.result.truncated_rank,
            report.compression_ratio,
            ssm_ms
        );
        println!(
            "    H_inf sandwich: AAK={:.4e} <= empirical={:.4e} <= Glover-Enns={:.4e}",
            report.result.aak_lower_bound,
            report.empirical_h_inf_err,
            report.result.h_inf_upper_bound
        );
        println!(
            "    Hankel SVs: sigma_1={:.4e}, sigma_cut={:.4e} | suggested_rank(H_inf<=0.1)={}",
            sv_top, sv_cut, report.suggested_rank_tol_01
        );
        println!();
    }

    // ========================================================================
    // [H] System V: Port-Hamiltonian Dissipative JEPA Refiner
    // ========================================================================
    if !cli.skip_mv && cli.port_hamiltonian {
        println!("--- [H] System V: Port-Hamiltonian Dissipative JEPA Refiner ---");
        let t_ph = Instant::now();
        let ph_rank = cli.skew_rank.clamp(1, dim);
        let mut refiner = PortHamiltonianJepaRefiner::new(
            dim,
            2,
            ph_rank,
            ph_rank,
            0.25,
            cli.seed ^ 0x5048_2026,
        )
        .expect("PortHamiltonianJepaRefiner init failed");

        let z_cond = model.encode(&x_eval0, batch);
        let z_target = z_true1.clone();
        let noise = rng.fill_normal_f32(batch * dim, 0.5);
        let z_noisy: Vec<f32> = z_target
            .iter()
            .zip(noise.iter())
            .map(|(&t, &n)| t + n)
            .collect();

        let (raw_mse, _) = mse_and_cosine(&z_noisy, &z_target, batch, dim);
        let pred_init = refiner
            .refine(&z_noisy, &z_cond, batch)
            .expect("initial refine failed");
        let (init_mse, _) = mse_and_cosine(&pred_init, &z_target, batch, dim);

        let mut last_diss = 0.0_f32;
        for _ in 0..cli.ph_steps {
            let (_, diss) = refiner
                .train_step(&z_noisy, &z_cond, &z_target, batch, 0.04)
                .expect("PortHamiltonianJepaRefiner train_step failed");
            last_diss = diss;
        }

        let pred_final = refiner
            .refine(&z_noisy, &z_cond, batch)
            .expect("final refine failed");
        let (final_mse, final_cos) = mse_and_cosine(&pred_final, &z_target, batch, dim);
        let (dh_dt, diss_rate, supply_rate) =
            refiner.passivity_diagnostics(&z_noisy[..dim], &z_cond[..dim]);
        let zeros_u = vec![0.0_f32; dim];
        let (dh_auto, _, _) = refiner.passivity_diagnostics(&z_noisy[..dim], &zeros_u);
        let ph_ms = t_ph.elapsed().as_secs_f64() * 1e3;

        println!(
            "  PortHamiltonianStack (2 layers, dim={dim}, rank={ph_rank}, params={}, steps={}, {:.1} ms):",
            refiner.param_count(),
            cli.ph_steps,
            ph_ms
        );
        println!(
            "    Denoising MSE: noisy={raw_mse:.5} | init={init_mse:.5} -> refined={final_mse:.5} ({:.1}x drop, cos={final_cos:.4})",
            init_mse / final_mse.max(1e-12)
        );
        println!(
            "    Passivity: dH/dt={dh_dt:.4} <= supply={supply_rate:.4} (diss={diss_rate:.4}, batch_mean_diss={last_diss:.4}, auto_dH/dt={dh_auto:.4})"
        );
        println!();
    }

    println!(
        "Total wall-clock time: {:.2}s",
        t_total.elapsed().as_secs_f64()
    );
    println!("========================================================================");
}
