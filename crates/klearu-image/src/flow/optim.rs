//! Gradients, decoupled AdamW / Muon / Zolotarev-Muon optimizer, and EMA shadow
//! weights for [`FlowImageTransformer`].
//!
//! When [`OptimizerKind::Muon`] or [`OptimizerKind::ZolotarevMuon`] is selected,
//! all 2D weight matrices (`patch_in`, `text_in`, `pooled_in`, `t_mlp1`, `t_mlp2`,
//! `shared_adaln`, `qkv_proj`, `o_proj`, `mlp_gu`, `mlp_down`, `final_adaln`,
//! `patch_out`, and symplectic `w_v`/`w_t`) use orthogonalized Nesterov-momentum
//! Muon updates via [`klearu_accel::zolotarev::zolotarev_muon_update_2d`] (reusing
//! `self.m` directly as the momentum buffer with zero extra memory overhead),
//! while 1D biases, RMSNorm gammas, per-block `adaln_bias`, learned embeddings,
//! Cayley rotors, LDR low-rank factors, and ETF scaling parameters use AdamW.

use rayon::prelude::*;

use crate::exotic_arch::SymplecticBlockGrads;
use crate::flow::model::{FlowBlock, FlowImageTransformer, FlowLinear};
use crate::optim::{LrSchedule, OptimizerKind};
use crate::port_hamiltonian::PortHamiltonianGrads;
use klearu_accel::etf::ZeroWeightEtfMlpGrads;
use klearu_accel::zolotarev::{zolotarev_muon_update_2d, ZolotarevMuonConfig};

/// Gradient buffers mirroring [`FlowLinear`].
#[derive(Clone)]
pub struct FlowLinearGrad {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl FlowLinearGrad {
    pub fn zeros_for(lin: &FlowLinear) -> Self {
        Self {
            weight: vec![0.0; lin.weight.len()],
            bias: lin.bias.as_ref().map(|b| vec![0.0; b.len()]),
        }
    }
}

/// Gradient buffers mirroring [`FlowBlock`].
#[derive(Clone)]
pub struct FlowBlockGrad {
    pub adaln_bias: Vec<f32>,
    pub qkv_proj: FlowLinearGrad,
    pub q_norm_gamma: Vec<f32>,
    pub k_norm_gamma: Vec<f32>,
    pub o_proj: FlowLinearGrad,
    pub o_proj_ldr_dg: Option<Vec<f32>>,
    pub o_proj_ldr_dh: Option<Vec<f32>>,
    pub cayley_du: Option<Vec<f32>>,
    pub cayley_dv: Option<Vec<f32>>,
    pub mlp_gu: FlowLinearGrad,
    pub mlp_down: FlowLinearGrad,
    pub etf_mlp: Option<ZeroWeightEtfMlpGrads>,
    pub symplectic: Option<Vec<SymplecticBlockGrads>>,
    pub ph_mlp: Option<Vec<PortHamiltonianGrads>>,
}

impl FlowBlockGrad {
    pub fn zeros_for(blk: &FlowBlock) -> Self {
        Self {
            adaln_bias: vec![0.0; blk.adaln_bias.len()],
            qkv_proj: FlowLinearGrad::zeros_for(&blk.qkv_proj),
            q_norm_gamma: vec![0.0; blk.q_norm.gamma.len()],
            k_norm_gamma: vec![0.0; blk.k_norm.gamma.len()],
            o_proj: FlowLinearGrad::zeros_for(&blk.o_proj),
            o_proj_ldr_dg: blk.o_proj_ldr.as_ref().map(|ldr| vec![0.0; ldr.g().len()]),
            o_proj_ldr_dh: blk.o_proj_ldr.as_ref().map(|ldr| vec![0.0; ldr.h().len()]),
            cayley_du: blk.cayley_rotor.as_ref().map(|r| vec![0.0; r.u.len()]),
            cayley_dv: blk.cayley_rotor.as_ref().map(|r| vec![0.0; r.v.len()]),
            mlp_gu: FlowLinearGrad::zeros_for(&blk.mlp_gu),
            mlp_down: FlowLinearGrad::zeros_for(&blk.mlp_down),
            etf_mlp: blk.etf_mlp.as_ref().map(|e| ZeroWeightEtfMlpGrads::new(e.num_atoms())),
            symplectic: blk.symplectic.as_ref().map(|s| {
                s.blocks.iter().map(SymplecticBlockGrads::zeros_for).collect()
            }),
            ph_mlp: blk.ph_mlp.as_ref().map(|ph| {
                ph.blocks.iter().map(PortHamiltonianGrads::zeros_for).collect()
            }),
        }
    }
}

/// Full parameter-aligned gradient (or AdamW moment) buffers for [`FlowImageTransformer`].
#[derive(Clone)]
pub struct FlowGradients {
    pub patch_in: FlowLinearGrad,
    pub ref_type_embed: Vec<f32>,
    pub text_in: FlowLinearGrad,
    pub text_in_norm_gamma: Vec<f32>,
    pub null_text_embed: Vec<f32>,
    pub pooled_in: FlowLinearGrad,
    pub null_pooled_embed: Vec<f32>,
    pub t_mlp1: FlowLinearGrad,
    pub t_mlp2: FlowLinearGrad,
    pub shared_adaln: FlowLinearGrad,
    pub blocks: Vec<FlowBlockGrad>,
    pub final_adaln: FlowLinearGrad,
    pub patch_out: FlowLinearGrad,
}

impl FlowGradients {
    pub fn zeros_for(model: &FlowImageTransformer) -> Self {
        Self {
            patch_in: FlowLinearGrad::zeros_for(&model.patch_in),
            ref_type_embed: vec![0.0; model.ref_type_embed.len()],
            text_in: FlowLinearGrad::zeros_for(&model.text_in),
            text_in_norm_gamma: vec![0.0; model.text_in_norm.gamma.len()],
            null_text_embed: vec![0.0; model.null_text_embed.len()],
            pooled_in: FlowLinearGrad::zeros_for(&model.pooled_in),
            null_pooled_embed: vec![0.0; model.null_pooled_embed.len()],
            t_mlp1: FlowLinearGrad::zeros_for(&model.t_mlp1),
            t_mlp2: FlowLinearGrad::zeros_for(&model.t_mlp2),
            shared_adaln: FlowLinearGrad::zeros_for(&model.shared_adaln),
            blocks: model.blocks.iter().map(FlowBlockGrad::zeros_for).collect(),
            final_adaln: FlowLinearGrad::zeros_for(&model.final_adaln),
            patch_out: FlowLinearGrad::zeros_for(&model.patch_out),
        }
    }

    pub(crate) fn for_each_slice(&self, mut f: impl FnMut(&[f32])) {
        fn visit_lin(l: &FlowLinearGrad, f: &mut impl FnMut(&[f32])) {
            f(&l.weight);
            if let Some(ref b) = l.bias {
                f(b);
            }
        }
        visit_lin(&self.patch_in, &mut f);
        f(&self.ref_type_embed);
        visit_lin(&self.text_in, &mut f);
        f(&self.text_in_norm_gamma);
        f(&self.null_text_embed);
        visit_lin(&self.pooled_in, &mut f);
        f(&self.null_pooled_embed);
        visit_lin(&self.t_mlp1, &mut f);
        visit_lin(&self.t_mlp2, &mut f);
        visit_lin(&self.shared_adaln, &mut f);
        for blk in &self.blocks {
            f(&blk.adaln_bias);
            visit_lin(&blk.qkv_proj, &mut f);
            f(&blk.q_norm_gamma);
            f(&blk.k_norm_gamma);
            visit_lin(&blk.o_proj, &mut f);
            if let Some(ref dg) = blk.o_proj_ldr_dg { f(dg); }
            if let Some(ref dh) = blk.o_proj_ldr_dh { f(dh); }
            if let Some(ref du) = blk.cayley_du { f(du); }
            if let Some(ref dv) = blk.cayley_dv { f(dv); }
            visit_lin(&blk.mlp_gu, &mut f);
            visit_lin(&blk.mlp_down, &mut f);
            if let Some(ref etf) = blk.etf_mlp {
                f(&etf.d_gate_scale);
                f(&etf.d_gate_bias);
                f(&etf.d_out_scale);
            }
            if let Some(ref symp) = blk.symplectic {
                for sb in symp {
                    f(&sb.dw_v);
                    f(&sb.db_v);
                    f(&sb.dw_t);
                    f(&sb.db_t);
                }
            }
            if let Some(ref ph) = blk.ph_mlp {
                for pb in ph {
                    f(&pb.d_u_j);
                    f(&pb.d_v_j);
                    f(&pb.d_l_r);
                    f(&pb.d_h_raw);
                    f(&pb.d_alpha);
                    f(&pb.d_b);
                }
            }
        }
        visit_lin(&self.final_adaln, &mut f);
        visit_lin(&self.patch_out, &mut f);
    }

    pub(crate) fn for_each_slice_mut(&mut self, mut f: impl FnMut(&mut [f32])) {
        fn visit_lin(l: &mut FlowLinearGrad, f: &mut impl FnMut(&mut [f32])) {
            f(&mut l.weight);
            if let Some(ref mut b) = l.bias {
                f(b);
            }
        }
        visit_lin(&mut self.patch_in, &mut f);
        f(&mut self.ref_type_embed);
        visit_lin(&mut self.text_in, &mut f);
        f(&mut self.text_in_norm_gamma);
        f(&mut self.null_text_embed);
        visit_lin(&mut self.pooled_in, &mut f);
        f(&mut self.null_pooled_embed);
        visit_lin(&mut self.t_mlp1, &mut f);
        visit_lin(&mut self.t_mlp2, &mut f);
        visit_lin(&mut self.shared_adaln, &mut f);
        for blk in &mut self.blocks {
            f(&mut blk.adaln_bias);
            visit_lin(&mut blk.qkv_proj, &mut f);
            f(&mut blk.q_norm_gamma);
            f(&mut blk.k_norm_gamma);
            visit_lin(&mut blk.o_proj, &mut f);
            if let Some(ref mut dg) = blk.o_proj_ldr_dg { f(dg); }
            if let Some(ref mut dh) = blk.o_proj_ldr_dh { f(dh); }
            if let Some(ref mut du) = blk.cayley_du { f(du); }
            if let Some(ref mut dv) = blk.cayley_dv { f(dv); }
            visit_lin(&mut blk.mlp_gu, &mut f);
            visit_lin(&mut blk.mlp_down, &mut f);
            if let Some(ref mut etf) = blk.etf_mlp {
                f(&mut etf.d_gate_scale);
                f(&mut etf.d_gate_bias);
                f(&mut etf.d_out_scale);
            }
            if let Some(ref mut symp) = blk.symplectic {
                for sb in symp.iter_mut() {
                    f(&mut sb.dw_v);
                    f(&mut sb.db_v);
                    f(&mut sb.dw_t);
                    f(&mut sb.db_t);
                }
            }
            if let Some(ref mut ph) = blk.ph_mlp {
                for pb in ph.iter_mut() {
                    f(&mut pb.d_u_j);
                    f(&mut pb.d_v_j);
                    f(&mut pb.d_l_r);
                    f(&mut pb.d_h_raw);
                    f(&mut pb.d_alpha);
                    f(&mut pb.d_b);
                }
            }
        }
        visit_lin(&mut self.final_adaln, &mut f);
        visit_lin(&mut self.patch_out, &mut f);
    }

    /// Zero all gradient buffers in place without reallocating.
    pub fn zero_inplace(&mut self) {
        self.for_each_slice_mut(|s| {
            if s.len() >= 32_768 {
                s.par_chunks_mut(8192).for_each(|c| c.fill(0.0));
            } else {
                s.fill(0.0);
            }
        });
    }

    /// Compute global L2 norm across all gradient buffers in `f64`.
    pub fn global_norm(&self) -> f32 {
        let mut sum_sq = 0.0_f64;
        self.for_each_slice(|s| {
            let partial: f64 = if s.len() >= 32_768 {
                s.par_chunks(8192)
                    .map(|c| c.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>())
                    .sum()
            } else {
                s.iter().map(|&v| (v as f64) * (v as f64)).sum()
            };
            sum_sq += partial;
        });
        sum_sq.sqrt() as f32
    }

    /// Scale all gradients by `1 / divisor`, compute the global L2 norm, and
    /// clip to `max_norm` if `max_norm > 0.0`. Returns the pre-clip L2 norm.
    pub fn average_and_clip(&mut self, divisor: f32, max_norm: f32) -> f32 {
        let inv = if divisor > 0.0 { 1.0 / divisor } else { 1.0 };
        if (inv - 1.0).abs() > 1e-7 {
            self.for_each_slice_mut(|s| scale_slice(s, inv));
        }
        let norm = self.global_norm();
        if max_norm > 0.0 && norm > max_norm && norm.is_finite() {
            let clip = max_norm / (norm + 1e-6);
            self.for_each_slice_mut(|s| scale_slice(s, clip));
        }
        norm
    }
}

fn scale_slice(s: &mut [f32], factor: f32) {
    if s.len() >= 32_768 {
        s.par_chunks_mut(8192).for_each(|c| {
            for v in c {
                *v *= factor;
            }
        });
    } else {
        for v in s {
            *v *= factor;
        }
    }
}

/// Hyperparameters for [`FlowAdamW`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FlowAdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    /// Decoupled weight decay applied ONLY to 2D linear weight matrices.
    pub weight_decay: f32,
    /// Global gradient norm clipping threshold (0.0 disables clipping).
    pub clip_norm: f32,
}

impl Default for FlowAdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            clip_norm: 1.0,
        }
    }
}

/// Decoupled AdamW / Muon / Zolotarev-Muon optimizer for [`FlowImageTransformer`].
///
/// Weight decay is applied strictly to 2D linear `.weight` matrices (and LDR/symplectic
/// weight matrices) — never to biases, RMSNorm gammas, per-block `adaln_bias`, ETF
/// scaling parameters, Cayley rotors, or learned embeddings (`ref_type_embed`,
/// `null_text_embed`, `null_pooled_embed`).
///
/// When `kind` is [`OptimizerKind::Muon`] or [`OptimizerKind::ZolotarevMuon`], all 2D
/// weight matrices dispatch to [`zolotarev_muon_update_2d`] reusing `self.m` as the
/// Nesterov momentum buffer with zero extra memory overhead, while 1D/bias/norm/ETF/
/// embedding/structured parameters use AdamW.
pub struct FlowAdamW {
    pub config: FlowAdamWConfig,
    pub schedule: LrSchedule,
    /// Active optimizer family (`AdamW` by default, or `Muon` / `ZolotarevMuon` for 2D weights).
    pub kind: OptimizerKind,
    /// Zolotarev rational order `r` for `OptimizerKind::ZolotarevMuon` (default `4`).
    pub zolotarev_r: usize,
    /// Zolotarev iteration count for `OptimizerKind::ZolotarevMuon` (default `2`).
    pub zolotarev_iters: usize,
    /// Newton–Schulz step count for `OptimizerKind::Muon` (default `5`).
    pub ns_steps: usize,
    /// Nesterov momentum factor for Muon / Zolotarev-Muon (default `0.95`).
    pub muon_momentum: f32,
    pub m: FlowGradients,
    pub v: FlowGradients,
    pub step: u64,
}

impl FlowAdamW {
    pub fn new(model: &FlowImageTransformer, config: FlowAdamWConfig) -> Self {
        Self::with_schedule_and_kind(model, config, LrSchedule::Constant, OptimizerKind::AdamW)
    }

    pub fn with_kind(
        model: &FlowImageTransformer,
        config: FlowAdamWConfig,
        kind: OptimizerKind,
    ) -> Self {
        Self::with_schedule_and_kind(model, config, LrSchedule::Constant, kind)
    }

    pub fn with_schedule(
        model: &FlowImageTransformer,
        config: FlowAdamWConfig,
        schedule: LrSchedule,
    ) -> Self {
        Self::with_schedule_and_kind(model, config, schedule, OptimizerKind::AdamW)
    }

    pub fn with_schedule_and_kind(
        model: &FlowImageTransformer,
        config: FlowAdamWConfig,
        schedule: LrSchedule,
        kind: OptimizerKind,
    ) -> Self {
        Self {
            config,
            schedule,
            kind,
            zolotarev_r: 4,
            zolotarev_iters: 2,
            ns_steps: 5,
            muon_momentum: 0.95,
            m: FlowGradients::zeros_for(model),
            v: FlowGradients::zeros_for(model),
            step: 0,
        }
    }

    /// Switch the optimizer family (`AdamW`, `Muon`, or `ZolotarevMuon`) without
    /// altering checkpoint-restored moment buffers or step counters.
    pub fn set_kind(&mut self, kind: OptimizerKind) {
        self.kind = kind;
    }

    pub fn step(&mut self, model: &mut FlowImageTransformer, grad: &FlowGradients) {
        self.step += 1;
        if !matches!(self.schedule, LrSchedule::Constant) {
            self.config.lr = self.schedule.lr_at(self.step, self.config.lr);
        }
        let mut cfg = self.config.clone();
        let bc1 = 1.0 - cfg.beta1.powi(self.step.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - cfg.beta2.powi(self.step.min(i32::MAX as u64) as i32);
        let lr_t = cfg.lr * bc2.sqrt() / bc1;
        cfg.eps *= bc2.sqrt();

        let kind = self.kind;
        let muon_cfg = ZolotarevMuonConfig {
            lr: cfg.lr,
            momentum: self.muon_momentum,
            nesterov: true,
            weight_decay: cfg.weight_decay,
            zolotarev_r: self.zolotarev_r,
            zolotarev_iters: self.zolotarev_iters,
            ns_steps: self.ns_steps,
            use_zolotarev: matches!(kind, OptimizerKind::ZolotarevMuon),
        };

        update_linear(
            &mut model.patch_in,
            &grad.patch_in,
            &mut self.m.patch_in,
            &mut self.v.patch_in,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_buf(
            &mut model.ref_type_embed,
            &grad.ref_type_embed,
            &mut self.m.ref_type_embed,
            &mut self.v.ref_type_embed,
            &cfg,
            lr_t,
            false,
        );
        update_linear(
            &mut model.text_in,
            &grad.text_in,
            &mut self.m.text_in,
            &mut self.v.text_in,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_buf(
            &mut model.text_in_norm.gamma,
            &grad.text_in_norm_gamma,
            &mut self.m.text_in_norm_gamma,
            &mut self.v.text_in_norm_gamma,
            &cfg,
            lr_t,
            false,
        );
        update_buf(
            &mut model.null_text_embed,
            &grad.null_text_embed,
            &mut self.m.null_text_embed,
            &mut self.v.null_text_embed,
            &cfg,
            lr_t,
            false,
        );
        update_linear(
            &mut model.pooled_in,
            &grad.pooled_in,
            &mut self.m.pooled_in,
            &mut self.v.pooled_in,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_buf(
            &mut model.null_pooled_embed,
            &grad.null_pooled_embed,
            &mut self.m.null_pooled_embed,
            &mut self.v.null_pooled_embed,
            &cfg,
            lr_t,
            false,
        );
        update_linear(
            &mut model.t_mlp1,
            &grad.t_mlp1,
            &mut self.m.t_mlp1,
            &mut self.v.t_mlp1,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_linear(
            &mut model.t_mlp2,
            &grad.t_mlp2,
            &mut self.m.t_mlp2,
            &mut self.v.t_mlp2,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_linear(
            &mut model.shared_adaln,
            &grad.shared_adaln,
            &mut self.m.shared_adaln,
            &mut self.v.shared_adaln,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );

        for i in 0..model.blocks.len() {
            let b = &mut model.blocks[i];
            let bg = &grad.blocks[i];
            let mb = &mut self.m.blocks[i];
            let vb = &mut self.v.blocks[i];
            update_buf(
                &mut b.adaln_bias,
                &bg.adaln_bias,
                &mut mb.adaln_bias,
                &mut vb.adaln_bias,
                &cfg,
                lr_t,
                false,
            );
            update_linear(
                &mut b.qkv_proj,
                &bg.qkv_proj,
                &mut mb.qkv_proj,
                &mut vb.qkv_proj,
                &cfg,
                lr_t,
                kind,
                &muon_cfg,
            );
            update_buf(
                &mut b.q_norm.gamma,
                &bg.q_norm_gamma,
                &mut mb.q_norm_gamma,
                &mut vb.q_norm_gamma,
                &cfg,
                lr_t,
                false,
            );
            update_buf(
                &mut b.k_norm.gamma,
                &bg.k_norm_gamma,
                &mut mb.k_norm_gamma,
                &mut vb.k_norm_gamma,
                &cfg,
                lr_t,
                false,
            );
            if let Some(ref mut ldr) = b.o_proj_ldr {
                update_buf(
                    ldr.g_mut(),
                    bg.o_proj_ldr_dg.as_ref().expect("missing o_proj_ldr_dg"),
                    mb.o_proj_ldr_dg.as_mut().expect("missing m.o_proj_ldr_dg"),
                    vb.o_proj_ldr_dg.as_mut().expect("missing v.o_proj_ldr_dg"),
                    &cfg, lr_t, true,
                );
                update_buf(
                    ldr.h_mut(),
                    bg.o_proj_ldr_dh.as_ref().expect("missing o_proj_ldr_dh"),
                    mb.o_proj_ldr_dh.as_mut().expect("missing m.o_proj_ldr_dh"),
                    vb.o_proj_ldr_dh.as_mut().expect("missing v.o_proj_ldr_dh"),
                    &cfg, lr_t, true,
                );
            } else {
                update_linear(
                    &mut b.o_proj,
                    &bg.o_proj,
                    &mut mb.o_proj,
                    &mut vb.o_proj,
                    &cfg,
                    lr_t,
                    kind,
                    &muon_cfg,
                );
            }
            if let Some(ref mut rotor) = b.cayley_rotor {
                update_buf(
                    &mut rotor.u,
                    bg.cayley_du.as_ref().expect("missing cayley_du"),
                    mb.cayley_du.as_mut().expect("missing m.cayley_du"),
                    vb.cayley_du.as_mut().expect("missing v.cayley_du"),
                    &cfg, lr_t, false,
                );
                update_buf(
                    &mut rotor.v,
                    bg.cayley_dv.as_ref().expect("missing cayley_dv"),
                    mb.cayley_dv.as_mut().expect("missing m.cayley_dv"),
                    vb.cayley_dv.as_mut().expect("missing v.cayley_dv"),
                    &cfg, lr_t, false,
                );
            }
            if let Some(ref mut etf) = b.etf_mlp {
                let eg = bg.etf_mlp.as_ref().expect("missing etf_mlp grad");
                let em = mb.etf_mlp.as_mut().expect("missing m.etf_mlp");
                let ev = vb.etf_mlp.as_mut().expect("missing v.etf_mlp");
                update_buf(etf.gate_scale_mut(), &eg.d_gate_scale, &mut em.d_gate_scale, &mut ev.d_gate_scale, &cfg, lr_t, false);
                update_buf(etf.gate_bias_mut(), &eg.d_gate_bias, &mut em.d_gate_bias, &mut ev.d_gate_bias, &cfg, lr_t, false);
                update_buf(etf.out_scale_mut(), &eg.d_out_scale, &mut em.d_out_scale, &mut ev.d_out_scale, &cfg, lr_t, false);
            } else if let Some(ref mut symp) = b.symplectic {
                let sg = bg.symplectic.as_ref().expect("missing symplectic grad");
                let sm = mb.symplectic.as_mut().expect("missing m.symplectic");
                let sv = vb.symplectic.as_mut().expect("missing v.symplectic");
                for l in 0..symp.blocks.len() {
                    let rows = symp.blocks[l].hidden_dim;
                    let cols = symp.blocks[l].dim / 2;
                    update_matrix_2d(
                        &mut symp.blocks[l].w_v,
                        &sg[l].dw_v,
                        &mut sm[l].dw_v,
                        &mut sv[l].dw_v,
                        rows,
                        cols,
                        &cfg,
                        lr_t,
                        kind,
                        &muon_cfg,
                    );
                    update_buf(&mut symp.blocks[l].b_v, &sg[l].db_v, &mut sm[l].db_v, &mut sv[l].db_v, &cfg, lr_t, false);
                    update_matrix_2d(
                        &mut symp.blocks[l].w_t,
                        &sg[l].dw_t,
                        &mut sm[l].dw_t,
                        &mut sv[l].dw_t,
                        rows,
                        cols,
                        &cfg,
                        lr_t,
                        kind,
                        &muon_cfg,
                    );
                    update_buf(&mut symp.blocks[l].b_t, &sg[l].db_t, &mut sm[l].db_t, &mut sv[l].db_t, &cfg, lr_t, false);
                }
            } else if let Some(ref mut ph) = b.ph_mlp {
                let pg = bg.ph_mlp.as_ref().expect("missing ph_mlp grad");
                let pm = mb.ph_mlp.as_mut().expect("missing m.ph_mlp");
                let pv = vb.ph_mlp.as_mut().expect("missing v.ph_mlp");
                for l in 0..ph.blocks.len() {
                    let pb = &mut ph.blocks[l];
                    update_buf(&mut pb.u_j, &pg[l].d_u_j, &mut pm[l].d_u_j, &mut pv[l].d_u_j, &cfg, lr_t, true);
                    update_buf(&mut pb.v_j, &pg[l].d_v_j, &mut pm[l].d_v_j, &mut pv[l].d_v_j, &cfg, lr_t, true);
                    update_buf(&mut pb.l_r, &pg[l].d_l_r, &mut pm[l].d_l_r, &mut pv[l].d_l_r, &cfg, lr_t, true);
                    update_buf(&mut pb.h_raw, &pg[l].d_h_raw, &mut pm[l].d_h_raw, &mut pv[l].d_h_raw, &cfg, lr_t, false);
                    update_buf(&mut pb.alpha, &pg[l].d_alpha, &mut pm[l].d_alpha, &mut pv[l].d_alpha, &cfg, lr_t, false);
                    if !pb.b_port.is_empty() {
                        update_buf(&mut pb.b_port, &pg[l].d_b, &mut pm[l].d_b, &mut pv[l].d_b, &cfg, lr_t, true);
                    }
                }
            } else {
                update_linear(
                    &mut b.mlp_gu,
                    &bg.mlp_gu,
                    &mut mb.mlp_gu,
                    &mut vb.mlp_gu,
                    &cfg,
                    lr_t,
                    kind,
                    &muon_cfg,
                );
                update_linear(
                    &mut b.mlp_down,
                    &bg.mlp_down,
                    &mut mb.mlp_down,
                    &mut vb.mlp_down,
                    &cfg,
                    lr_t,
                    kind,
                    &muon_cfg,
                );
            }
        }

        update_linear(
            &mut model.final_adaln,
            &grad.final_adaln,
            &mut self.m.final_adaln,
            &mut self.v.final_adaln,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
        update_linear(
            &mut model.patch_out,
            &grad.patch_out,
            &mut self.m.patch_out,
            &mut self.v.patch_out,
            &cfg,
            lr_t,
            kind,
            &muon_cfg,
        );
    }
}

/// Dispatch a 2D weight matrix update to AdamW, Newton–Schulz Muon, or Zolotarev-Muon.
#[allow(clippy::too_many_arguments)]
fn update_matrix_2d(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    rows: usize,
    cols: usize,
    cfg: &FlowAdamWConfig,
    lr_t: f32,
    kind: OptimizerKind,
    muon_cfg: &ZolotarevMuonConfig,
) {
    match kind {
        OptimizerKind::AdamW => update_buf(param, grad, m, v, cfg, lr_t, true),
        OptimizerKind::Muon | OptimizerKind::ZolotarevMuon => {
            zolotarev_muon_update_2d(param, grad, m, rows, cols, muon_cfg);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_linear(
    lin: &mut FlowLinear,
    grad: &FlowLinearGrad,
    m: &mut FlowLinearGrad,
    v: &mut FlowLinearGrad,
    cfg: &FlowAdamWConfig,
    lr_t: f32,
    kind: OptimizerKind,
    muon_cfg: &ZolotarevMuonConfig,
) {
    update_matrix_2d(
        &mut lin.weight,
        &grad.weight,
        &mut m.weight,
        &mut v.weight,
        lin.out_features,
        lin.in_features,
        cfg,
        lr_t,
        kind,
        muon_cfg,
    );
    if let (Some(pb), Some(gb), Some(mb), Some(vb)) = (
        lin.bias.as_mut(),
        grad.bias.as_ref(),
        m.bias.as_mut(),
        v.bias.as_mut(),
    ) {
        update_buf(pb, gb, mb, vb, cfg, lr_t, false);
    }
}

fn update_buf(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    cfg: &FlowAdamWConfig,
    lr_t: f32,
    decay: bool,
) {
    debug_assert_eq!(param.len(), grad.len());
    debug_assert_eq!(param.len(), m.len());
    debug_assert_eq!(param.len(), v.len());
    let beta1 = cfg.beta1;
    let beta2 = cfg.beta2;
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let eps = cfg.eps;
    let decay_mul = 1.0 - cfg.lr * if decay { cfg.weight_decay } else { 0.0 };

    if param.len() >= 16_384 {
        const CHUNK: usize = 8192;
        param
            .par_chunks_mut(CHUNK)
            .zip(grad.par_chunks(CHUNK))
            .zip(m.par_chunks_mut(CHUNK))
            .zip(v.par_chunks_mut(CHUNK))
            .for_each(|(((pc, gc), mc), vc)| {
                for i in 0..pc.len() {
                    let g = gc[i];
                    let mi = beta1 * mc[i] + one_m_b1 * g;
                    let vi = beta2 * vc[i] + one_m_b2 * g * g;
                    mc[i] = mi;
                    vc[i] = vi;
                    pc[i] = pc[i] * decay_mul - lr_t * mi / (vi.sqrt() + eps);
                }
            });
    } else {
        for i in 0..param.len() {
            let g = grad[i];
            let mi = beta1 * m[i] + one_m_b1 * g;
            let vi = beta2 * v[i] + one_m_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            param[i] = param[i] * decay_mul - lr_t * mi / (vi.sqrt() + eps);
        }
    }
}

/// Exponential Moving Average (EMA) shadow weights for smooth generative sampling.
#[derive(Clone)]
pub struct FlowEma {
    pub shadow: FlowImageTransformer,
    pub decay: f32,
    pub updates: u64,
}

impl FlowEma {
    pub fn new(model: &FlowImageTransformer, decay: f32) -> Self {
        Self {
            shadow: model.clone(),
            decay: decay.clamp(0.0, 0.99999),
            updates: 0,
        }
    }

    /// Update EMA shadow weights with warmup decay `min(decay, (1 + u) / (10 + u))`.
    pub fn update(&mut self, model: &FlowImageTransformer) {
        self.updates += 1;
        let warmup = (1.0 + self.updates as f32) / (10.0 + self.updates as f32);
        let d = self.decay.min(warmup);

        ema_linear(&mut self.shadow.patch_in, &model.patch_in, d);
        ema_slice(&mut self.shadow.ref_type_embed, &model.ref_type_embed, d);
        ema_linear(&mut self.shadow.text_in, &model.text_in, d);
        ema_slice(&mut self.shadow.text_in_norm.gamma, &model.text_in_norm.gamma, d);
        ema_slice(&mut self.shadow.null_text_embed, &model.null_text_embed, d);
        ema_linear(&mut self.shadow.pooled_in, &model.pooled_in, d);
        ema_slice(&mut self.shadow.null_pooled_embed, &model.null_pooled_embed, d);
        ema_linear(&mut self.shadow.t_mlp1, &model.t_mlp1, d);
        ema_linear(&mut self.shadow.t_mlp2, &model.t_mlp2, d);
        ema_linear(&mut self.shadow.shared_adaln, &model.shared_adaln, d);

        for (sb, mb) in self.shadow.blocks.iter_mut().zip(model.blocks.iter()) {
            ema_slice(&mut sb.adaln_bias, &mb.adaln_bias, d);
            ema_linear(&mut sb.qkv_proj, &mb.qkv_proj, d);
            ema_slice(&mut sb.q_norm.gamma, &mb.q_norm.gamma, d);
            ema_slice(&mut sb.k_norm.gamma, &mb.k_norm.gamma, d);
            if let (Some(sl), Some(ml)) = (sb.o_proj_ldr.as_mut(), mb.o_proj_ldr.as_ref()) {
                ema_slice(sl.g_mut(), ml.g(), d);
                ema_slice(sl.h_mut(), ml.h(), d);
            } else {
                ema_linear(&mut sb.o_proj, &mb.o_proj, d);
            }
            if let (Some(sr), Some(mr)) = (sb.cayley_rotor.as_mut(), mb.cayley_rotor.as_ref()) {
                ema_slice(&mut sr.u, &mr.u, d);
                ema_slice(&mut sr.v, &mr.v, d);
            }
            if let (Some(se), Some(me)) = (sb.etf_mlp.as_mut(), mb.etf_mlp.as_ref()) {
                ema_slice(se.gate_scale_mut(), me.gate_scale(), d);
                ema_slice(se.gate_bias_mut(), me.gate_bias(), d);
                ema_slice(se.out_scale_mut(), me.out_scale(), d);
            } else if let (Some(ss), Some(ms)) = (sb.symplectic.as_mut(), mb.symplectic.as_ref()) {
                for (sl, ml) in ss.blocks.iter_mut().zip(ms.blocks.iter()) {
                    ema_slice(&mut sl.w_v, &ml.w_v, d);
                    ema_slice(&mut sl.b_v, &ml.b_v, d);
                    ema_slice(&mut sl.w_t, &ml.w_t, d);
                    ema_slice(&mut sl.b_t, &ml.b_t, d);
                }
            } else if let (Some(sp), Some(mp)) = (sb.ph_mlp.as_mut(), mb.ph_mlp.as_ref()) {
                for (sl, ml) in sp.blocks.iter_mut().zip(mp.blocks.iter()) {
                    ema_slice(&mut sl.u_j, &ml.u_j, d);
                    ema_slice(&mut sl.v_j, &ml.v_j, d);
                    ema_slice(&mut sl.l_r, &ml.l_r, d);
                    ema_slice(&mut sl.h_raw, &ml.h_raw, d);
                    ema_slice(&mut sl.alpha, &ml.alpha, d);
                    ema_slice(&mut sl.b_port, &ml.b_port, d);
                }
            } else {
                ema_linear(&mut sb.mlp_gu, &mb.mlp_gu, d);
                ema_linear(&mut sb.mlp_down, &mb.mlp_down, d);
            }
        }

        ema_linear(&mut self.shadow.final_adaln, &model.final_adaln, d);
        ema_linear(&mut self.shadow.patch_out, &model.patch_out, d);
    }
}

fn ema_linear(shadow: &mut FlowLinear, src: &FlowLinear, decay: f32) {
    ema_slice(&mut shadow.weight, &src.weight, decay);
    if let (Some(sb), Some(mb)) = (shadow.bias.as_mut(), src.bias.as_ref()) {
        ema_slice(sb, mb, decay);
    }
}

fn ema_slice(shadow: &mut [f32], src: &[f32], decay: f32) {
    debug_assert_eq!(shadow.len(), src.len());
    let one_m_d = 1.0 - decay;
    if shadow.len() >= 16_384 {
        shadow
            .par_chunks_mut(8192)
            .zip(src.par_chunks(8192))
            .for_each(|(sc, mc)| {
                for (s, &m) in sc.iter_mut().zip(mc.iter()) {
                    *s = decay * *s + one_m_d * m;
                }
            });
    } else {
        for (s, &m) in shadow.iter_mut().zip(src.iter()) {
            *s = decay * *s + one_m_d * m;
        }
    }
}
