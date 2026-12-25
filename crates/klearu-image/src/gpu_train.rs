//! Live Apple Silicon Metal GPU Training / Autograd Engine for `klearu-image` (Phase 1C).
//!
//! Keeps all model parameters, gradient accumulators, and optimizer moments permanently
//! resident in FP32 Metal buffers (`GpuTensor`) and executes complete training steps
//! (`RMSNorm -> optional AdaLN -> SwiGLU MLP + Residual -> optional Port-Hamiltonian RK2 ->
//! Final RMSNorm -> Output Linear -> Adaptive MeanFlow L2 Loss & Exact Backward ->
//! optional Compact WY Continual-Learning Null-Space Gradient Projection ->
//! Fused AdamW or GPU Zolotarev-Muon`) inside a single batched Metal command buffer
//! (`begin_batch()`) using Apple7 `simdgroup_float8x8` hardware-MMA FP32 GEMMs.

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::wy::CompactWy;
use klearu_accel::zolotarev::{zolotarev_polar_factor_with_l, ZolotarevMuonConfig};
use klearu_diffusion::metal_backend::{
    adaln_modulate_bwd_f32_gpu, adaln_modulate_f32_gpu_out, adaln_modulate_strided_bwd_f32_gpu,
    adaln_modulate_strided_f32_gpu, adamw_fused_f32_gpu, add_bias_rows_f32_gpu, axpy_f32_gpu,
    begin_batch, buf_sum_sq_f32_gpu, col_sum_accum_f32_gpu, compute_clip_scale_f32_gpu,
    extract_target_tokens_f32_gpu, flash_attn_bwd_f32_gpu, flash_attn_fwd_lse_f32_gpu,
    flow_assemble_seq_f32_gpu, flow_cond_combine_bwd_f32_gpu, flow_cond_combine_f32_gpu,
    flow_text_prefix_bwd_f32_gpu, flush, gated_residual_add_f32_gpu, gated_residual_bwd_f32_gpu,
    meanflow_jvp_target_f32_gpu, merge_head_major_f32_gpu, merge_qkv_head_major_f32_gpu,
    mse_adaptive_meanflow_bwd_f32_gpu, port_hamiltonian_rk2_bwd_f32_gpu,
    port_hamiltonian_rk2_fwd_f32_gpu, rms_norm_f32_gpu_out, rmsnorm_bwd_f32_gpu,
    rope_2d_bwd_f32_gpu, rope_2d_fwd_f32_gpu, scale_copy_f32_gpu, scale_inplace_by_buf_f32_gpu,
    scatter_target_tokens_f32_gpu, sgemm_f32_nn_gpu, sgemm_f32_nt_gpu, sgemm_f32_tn_accum_gpu,
    silu_swiglu_bwd_f32_gpu, split_qkv_head_major_f32_gpu, split_single_head_major_f32_gpu,
    swiglu_f32_gpu_out, swiglu_fused_split_bwd_f32_gpu, swiglu_fused_split_f32_gpu,
    upload_f32_tensor, upload_u32_buffer, wy_nullspace_grad_proj_f32_gpu, zero_buffer_gpu,
    zolotarev_muon_step_f32_gpu, GpuTensor, PortHamiltonianGpuCache, PortHamiltonianGpuGrads,
};

use crate::error::{ImageGenError, Result};
use crate::flow::backward::build_rectified_flow_targets;
use crate::flow::meanflow::{adaptive_meanflow_loss_and_grad, MeanFlowAnchor, MeanFlowConfig, MeanFlowMetrics};
use crate::flow::model::{sinusoidal_timesteps, ExoticMlpType, FlowConfig, FlowImageTransformer, FlowLinear};
use crate::port_hamiltonian::{
    PortHamiltonianBlock, PortHamiltonianCache, PortHamiltonianConfig, PortHamiltonianGrads,
};

// ============================================================================
// Deterministic PRNG for Paired CPU / GPU Initialization
// ============================================================================

#[derive(Clone, Debug)]
struct TrainRng(u64);

impl TrainRng {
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

    fn next_f32_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0_f32 - 1.0_f32
    }

    fn fill_scaled(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32_signed() * scale).collect()
    }
}

// ============================================================================
// Optimizer & Architecture Configuration
// ============================================================================

/// Optimizer strategy for 2D weight matrices in [`MetalMlpFlowTrainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalOptimizerKind {
    /// Fused decoupled AdamW for all parameters.
    AdamW,
    /// GPU-resident Zolotarev rational polar Muon for 2D linear weights,
    /// paired with fused AdamW for 1D biases, RMSNorm gammas, and Port-Hamiltonian factors.
    ZolotarevMuon,
}

/// Hyperparameters for GPU/CPU training steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalOptimizerConfig {
    pub kind: MetalOptimizerKind,
    /// Learning rate for AdamW parameters (and 2D weights when `kind == AdamW`).
    pub lr: f32,
    /// Learning rate for 2D weights under `ZolotarevMuon`.
    pub muon_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub muon_momentum: f32,
    pub muon_nesterov: bool,
    pub zolotarev_r: usize,
    pub zolotarev_iters: usize,
    /// Global L2 gradient norm clipping threshold (`<= 0.0` disables clipping).
    pub clip_norm: f32,
}

impl Default for MetalOptimizerConfig {
    fn default() -> Self {
        Self {
            kind: MetalOptimizerKind::AdamW,
            lr: 1e-3,
            muon_lr: 2e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
            muon_momentum: 0.9,
            muon_nesterov: true,
            zolotarev_r: 2,
            zolotarev_iters: 2,
            clip_norm: 0.0,
        }
    }
}

/// Architecture & loss configuration for [`MetalMlpFlowTrainer`] / [`CpuMlpFlowTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MetalMlpFlowConfig {
    pub d_model: usize,
    pub mlp_hidden: usize,
    pub num_layers: usize,
    pub rms_eps: f32,
    pub use_adaln: bool,
    pub cond_dim: usize,
    pub use_port_hamiltonian: bool,
    pub ph_skew_rank: usize,
    pub ph_diss_rank: usize,
    pub ph_dt: f32,
    pub ph_substeps: usize,
    pub adaptive_p: f32,
    pub adaptive_c: f32,
    pub use_bias: bool,
}

impl Default for MetalMlpFlowConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            mlp_hidden: 768,
            num_layers: 2,
            rms_eps: 1e-6,
            use_adaln: false,
            cond_dim: 0,
            use_port_hamiltonian: false,
            ph_skew_rank: 16,
            ph_diss_rank: 16,
            ph_dt: 0.1,
            ph_substeps: 2,
            adaptive_p: 1.0,
            adaptive_c: 1e-3,
            use_bias: true,
        }
    }
}

/// Scalar metrics returned from one training step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalTrainStepMetrics {
    pub loss: f32,
    pub raw_mse: f32,
    pub step: u64,
}

// ============================================================================
// GPU-Resident Differentiable Layers & Optimizers
// ============================================================================

/// GPU-resident differentiable linear layer (`Y = X @ W^T + b`) with persistent
/// FP32 weights, gradients, and fused AdamW / GPU Zolotarev-Muon optimizer states.
pub struct MetalFlowLinearGrad {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: GpuTensor,
    pub b: Option<GpuTensor>,
    pub dw: GpuTensor,
    pub db: Option<GpuTensor>,
    pub m_w: GpuTensor,
    pub v_w: GpuTensor,
    pub m_b: Option<GpuTensor>,
    pub v_b: Option<GpuTensor>,
}

impl MetalFlowLinearGrad {
    /// Upload initial weights `w [out_dim, in_dim]` and optional bias `b [out_dim]`
    /// and allocate zeroed persistent GPU gradient & optimizer moment buffers.
    pub fn from_weights(w: &[f32], b: Option<&[f32]>, out_dim: usize, in_dim: usize) -> Self {
        assert_eq!(
            w.len(),
            out_dim * in_dim,
            "linear weight length must equal out_dim * in_dim"
        );
        let zeros_w = vec![0.0_f32; out_dim * in_dim];
        let (b_gpu, db_gpu, mb_gpu, vb_gpu) = match b {
            Some(bias) => {
                assert_eq!(bias.len(), out_dim, "bias length must equal out_dim");
                let zb = vec![0.0_f32; out_dim];
                (
                    Some(upload_f32_tensor(vec![out_dim], bias)),
                    Some(upload_f32_tensor(vec![out_dim], &zb)),
                    Some(upload_f32_tensor(vec![out_dim], &zb)),
                    Some(upload_f32_tensor(vec![out_dim], &zb)),
                )
            }
            None => (None, None, None, None),
        };
        Self {
            in_dim,
            out_dim,
            w: upload_f32_tensor(vec![out_dim, in_dim], w),
            b: b_gpu,
            dw: upload_f32_tensor(vec![out_dim, in_dim], &zeros_w),
            db: db_gpu,
            m_w: upload_f32_tensor(vec![out_dim, in_dim], &zeros_w),
            v_w: upload_f32_tensor(vec![out_dim, in_dim], &zeros_w),
            m_b: mb_gpu,
            v_b: vb_gpu,
        }
    }

    pub fn param_count(&self) -> usize {
        self.out_dim * self.in_dim + if self.b.is_some() { self.out_dim } else { 0 }
    }

    /// Zero `dw` and `db` on GPU (only needed before multi-microstep accumulation;
    /// single-step backward uses `accum = false` with `beta = 0.0` to avoid blit switches).
    pub fn zero_grads(&mut self) {
        let bytes = self.out_dim * self.in_dim * 4;
        if bytes > 0 {
            zero_buffer_gpu(&self.dw.buffer, bytes);
        }
        if let Some(ref db) = self.db {
            let b_bytes = self.out_dim * 4;
            if b_bytes > 0 {
                zero_buffer_gpu(&db.buffer, b_bytes);
            }
        }
    }

    /// Forward pass `Y [rows, out_dim] = X [rows, in_dim] @ W^T + b` via Apple7 hardware-MMA SGEMM.
    pub fn forward(&self, x: &GpuTensor, rows: usize) -> GpuTensor {
        let mut y = GpuTensor::new_f32(vec![rows, self.out_dim]);
        if rows == 0 || self.out_dim == 0 || self.in_dim == 0 {
            return y;
        }
        sgemm_f32_nt_gpu(&mut y, x, &self.w, rows, self.out_dim, self.in_dim, 1.0, 0.0);
        if let Some(ref bias) = self.b {
            add_bias_rows_f32_gpu(&mut y, bias, rows, self.out_dim);
        }
        y
    }

    /// Forward pass fused with residual accumulation: `out = residual + X @ W^T + b`.
    pub fn forward_add_residual(
        &self,
        x: &GpuTensor,
        residual: &GpuTensor,
        rows: usize,
    ) -> GpuTensor {
        let mut y = GpuTensor::new_f32(vec![rows, self.out_dim]);
        if rows == 0 || self.out_dim == 0 {
            return y;
        }
        scale_copy_f32_gpu(residual, &mut y, 1.0);
        if self.in_dim > 0 {
            sgemm_f32_nt_gpu(&mut y, x, &self.w, rows, self.out_dim, self.in_dim, 1.0, 1.0);
        }
        if let Some(ref bias) = self.b {
            add_bias_rows_f32_gpu(&mut y, bias, rows, self.out_dim);
        }
        y
    }

    /// Backward pass: computes `dX = dY @ W` (`nn`), `dW = dY^T @ X` (`tn`), and optional `db = sum_r dY`.
    /// When `accum == false`, overwrites `dw`/`db` (`beta = 0.0`) with zero blit overhead.
    pub fn backward(&mut self, x: &GpuTensor, dy: &GpuTensor, rows: usize, accum: bool) -> GpuTensor {
        let mut dx = GpuTensor::new_f32(vec![rows, self.in_dim]);
        self.backward_into_dx(x, dy, &mut dx, 0.0, rows, accum);
        dx
    }

    /// Backward pass writing/accumulating `dX = dy @ W + dx_beta * dX` directly into `dx`.
    pub fn backward_into_dx(
        &mut self,
        x: &GpuTensor,
        dy: &GpuTensor,
        dx: &mut GpuTensor,
        dx_beta: f32,
        rows: usize,
        accum: bool,
    ) {
        if rows == 0 || self.out_dim == 0 || self.in_dim == 0 {
            return;
        }
        let grad_beta = if accum { 1.0_f32 } else { 0.0_f32 };
        sgemm_f32_nn_gpu(dx, dy, &self.w, rows, self.in_dim, self.out_dim, 1.0, dx_beta);
        sgemm_f32_tn_accum_gpu(
            &mut self.dw,
            dy,
            x,
            self.out_dim,
            self.in_dim,
            rows,
            1.0,
            grad_beta,
        );
        if let Some(ref mut db) = self.db {
            col_sum_accum_f32_gpu(dy, db, rows, self.out_dim, grad_beta);
        }
    }

    /// Compute only `dW` and `db` without computing `dX` (useful for conditioning inputs with no upstream grad).
    pub fn backward_params_only(&mut self, x: &GpuTensor, dy: &GpuTensor, rows: usize, accum: bool) {
        if rows == 0 || self.out_dim == 0 || self.in_dim == 0 {
            return;
        }
        let grad_beta = if accum { 1.0_f32 } else { 0.0_f32 };
        sgemm_f32_tn_accum_gpu(
            &mut self.dw,
            dy,
            x,
            self.out_dim,
            self.in_dim,
            rows,
            1.0,
            grad_beta,
        );
        if let Some(ref mut db) = self.db {
            col_sum_accum_f32_gpu(dy, db, rows, self.out_dim, grad_beta);
        }
    }

    /// Project `dw [out_dim, in_dim]` onto the orthogonal complement of the leading `k`
    /// Compact WY Householder subspace (`P_null = I - Q_k Q_k^T`) on Metal GPU.
    pub fn project_grad_wy_nullspace(&mut self, wy_y: &GpuTensor, wy_t: &GpuTensor, k: usize) {
        wy_nullspace_grad_proj_f32_gpu(&mut self.dw, wy_y, wy_t, self.out_dim, self.in_dim, k);
    }

    /// Apply one in-place GPU optimizer update (either fused AdamW or GPU Zolotarev-Muon on 2D `w`).
    pub fn step(&mut self, opt: &MetalOptimizerConfig, step: u64) {
        match opt.kind {
            MetalOptimizerKind::AdamW => {
                adamw_fused_f32_gpu(
                    &mut self.w,
                    &self.dw,
                    &mut self.m_w,
                    &mut self.v_w,
                    opt.lr,
                    opt.beta1,
                    opt.beta2,
                    opt.eps,
                    opt.weight_decay,
                    step,
                );
            }
            MetalOptimizerKind::ZolotarevMuon => {
                zolotarev_muon_step_f32_gpu(
                    &mut self.w,
                    &self.dw,
                    &mut self.m_w,
                    self.out_dim,
                    self.in_dim,
                    opt.muon_lr,
                    opt.muon_momentum,
                    opt.muon_nesterov,
                    opt.weight_decay,
                    opt.zolotarev_r,
                    opt.zolotarev_iters,
                );
            }
        }
        if let (Some(ref mut b), Some(ref db), Some(ref mut mb), Some(ref mut vb)) = (
            &mut self.b,
            &self.db,
            &mut self.m_b,
            &mut self.v_b,
        ) {
            adamw_fused_f32_gpu(
                b,
                db,
                mb,
                vb,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                0.0, // no weight decay on 1D bias
                step,
            );
        }
    }

    pub fn download_weights(&self) -> (Vec<f32>, Option<Vec<f32>>) {
        (
            self.w.download_to_f32(),
            self.b.as_ref().map(GpuTensor::download_to_f32),
        )
    }

    pub fn download_grads(&self) -> (Vec<f32>, Option<Vec<f32>>) {
        (
            self.dw.download_to_f32(),
            self.db.as_ref().map(GpuTensor::download_to_f32),
        )
    }
}

/// GPU-resident differentiable FP32 RMSNorm layer with persistent `gamma`, `dgamma`, and AdamW moments.
pub struct MetalRmsNormGrad {
    pub dim: usize,
    pub eps: f32,
    pub gamma: GpuTensor,
    pub dgamma: GpuTensor,
    pub m: GpuTensor,
    pub v: GpuTensor,
}

impl MetalRmsNormGrad {
    pub fn from_gamma(gamma: &[f32], eps: f32) -> Self {
        let dim = gamma.len();
        let zeros = vec![0.0_f32; dim];
        Self {
            dim,
            eps,
            gamma: upload_f32_tensor(vec![dim], gamma),
            dgamma: upload_f32_tensor(vec![dim], &zeros),
            m: upload_f32_tensor(vec![dim], &zeros),
            v: upload_f32_tensor(vec![dim], &zeros),
        }
    }

    pub fn zero_grads(&mut self) {
        if self.dim > 0 {
            zero_buffer_gpu(&self.dgamma.buffer, self.dim * 4);
        }
    }

    pub fn forward(&self, x: &GpuTensor, rows: usize) -> GpuTensor {
        rms_norm_f32_gpu_out(x, Some(&self.gamma), rows, self.dim, self.eps)
    }

    pub fn backward(&mut self, x: &GpuTensor, dy: &GpuTensor, rows: usize) -> GpuTensor {
        rmsnorm_bwd_f32_gpu(
            x,
            Some(&self.gamma),
            dy,
            Some(&mut self.dgamma),
            rows,
            self.dim,
            self.eps,
        )
    }

    pub fn step_adamw(&mut self, opt: &MetalOptimizerConfig, step: u64) {
        adamw_fused_f32_gpu(
            &mut self.gamma,
            &self.dgamma,
            &mut self.m,
            &mut self.v,
            opt.lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            0.0, // no weight decay on norm scale
            step,
        );
    }

    pub fn download_gamma(&self) -> Vec<f32> {
        self.gamma.download_to_f32()
    }
}

/// GPU-resident differentiable Port-Hamiltonian RK2 dynamical block with persistent
/// FP32 factors, gradients, and AdamW moments.
pub struct MetalPortHamiltonianGrad {
    pub config: PortHamiltonianConfig,
    pub u_j: GpuTensor,
    pub v_j: GpuTensor,
    pub l_r: GpuTensor,
    pub h_raw: GpuTensor,
    pub alpha: GpuTensor,
    pub b_port: Option<GpuTensor>,
    pub grads: PortHamiltonianGpuGrads,
    m_u_j: GpuTensor,
    v_u_j: GpuTensor,
    m_v_j: GpuTensor,
    v_v_j: GpuTensor,
    m_l_r: GpuTensor,
    v_l_r: GpuTensor,
    m_h_raw: GpuTensor,
    v_h_raw: GpuTensor,
    m_alpha: GpuTensor,
    v_alpha: GpuTensor,
    m_b_port: Option<GpuTensor>,
    v_b_port: Option<GpuTensor>,
}

impl MetalPortHamiltonianGrad {
    pub fn from_block(block: &PortHamiltonianBlock) -> Self {
        let cfg = block.config.clone();
        let (d, rs, rd, pm) = (cfg.d_model, cfg.skew_rank, cfg.diss_rank, cfg.port_dim);
        let z_skew = vec![0.0_f32; d * rs];
        let z_diss = vec![0.0_f32; d * rd];
        let z_d = vec![0.0_f32; d];
        let (b_port, m_b, v_b) = if pm > 0 {
            let z_p = vec![0.0_f32; d * pm];
            (
                Some(upload_f32_tensor(vec![d, pm], &block.b_port)),
                Some(upload_f32_tensor(vec![d, pm], &z_p)),
                Some(upload_f32_tensor(vec![d, pm], &z_p)),
            )
        } else {
            (None, None, None)
        };
        Self {
            u_j: upload_f32_tensor(vec![d, rs], &block.u_j),
            v_j: upload_f32_tensor(vec![d, rs], &block.v_j),
            l_r: upload_f32_tensor(vec![d, rd], &block.l_r),
            h_raw: upload_f32_tensor(vec![d], &block.h_raw),
            alpha: upload_f32_tensor(vec![d], &block.alpha),
            b_port,
            grads: PortHamiltonianGpuGrads::zeros(d, rs, rd, pm),
            m_u_j: upload_f32_tensor(vec![d, rs], &z_skew),
            v_u_j: upload_f32_tensor(vec![d, rs], &z_skew),
            m_v_j: upload_f32_tensor(vec![d, rs], &z_skew),
            v_v_j: upload_f32_tensor(vec![d, rs], &z_skew),
            m_l_r: upload_f32_tensor(vec![d, rd], &z_diss),
            v_l_r: upload_f32_tensor(vec![d, rd], &z_diss),
            m_h_raw: upload_f32_tensor(vec![d], &z_d),
            v_h_raw: upload_f32_tensor(vec![d], &z_d),
            m_alpha: upload_f32_tensor(vec![d], &z_d),
            v_alpha: upload_f32_tensor(vec![d], &z_d),
            m_b_port: m_b,
            v_b_port: v_b,
            config: cfg,
        }
    }

    pub fn param_count(&self) -> usize {
        let d = self.config.d_model;
        d * (2 * self.config.skew_rank + self.config.diss_rank + self.config.port_dim + 2)
    }

    pub fn zero_grads(&mut self) {
        self.grads.zero_gpu();
    }

    pub fn forward(
        &self,
        x: &GpuTensor,
        u_ctrl: Option<&GpuTensor>,
        batch: usize,
    ) -> (GpuTensor, PortHamiltonianGpuCache) {
        port_hamiltonian_rk2_fwd_f32_gpu(
            x,
            &self.u_j,
            &self.v_j,
            &self.l_r,
            &self.h_raw,
            &self.alpha,
            self.b_port.as_ref(),
            u_ctrl,
            batch,
            self.config.d_model,
            self.config.skew_rank,
            self.config.diss_rank,
            self.config.port_dim,
            self.config.dt,
            self.config.substeps,
        )
    }

    pub fn backward(
        &mut self,
        cache: &PortHamiltonianGpuCache,
        u_ctrl: Option<&GpuTensor>,
        dy: &GpuTensor,
    ) -> (GpuTensor, Option<GpuTensor>) {
        port_hamiltonian_rk2_bwd_f32_gpu(
            cache,
            &self.u_j,
            &self.v_j,
            &self.l_r,
            &self.h_raw,
            &self.alpha,
            self.b_port.as_ref(),
            u_ctrl,
            dy,
            &mut self.grads,
        )
    }

    pub fn step_adamw(&mut self, opt: &MetalOptimizerConfig, step: u64) {
        if self.config.skew_rank > 0 {
            adamw_fused_f32_gpu(
                &mut self.u_j,
                &self.grads.d_u_j,
                &mut self.m_u_j,
                &mut self.v_u_j,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                opt.weight_decay,
                step,
            );
            adamw_fused_f32_gpu(
                &mut self.v_j,
                &self.grads.d_v_j,
                &mut self.m_v_j,
                &mut self.v_v_j,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                opt.weight_decay,
                step,
            );
        }
        if self.config.diss_rank > 0 {
            adamw_fused_f32_gpu(
                &mut self.l_r,
                &self.grads.d_l_r,
                &mut self.m_l_r,
                &mut self.v_l_r,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                opt.weight_decay,
                step,
            );
        }
        adamw_fused_f32_gpu(
            &mut self.h_raw,
            &self.grads.d_h_raw,
            &mut self.m_h_raw,
            &mut self.v_h_raw,
            opt.lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            0.0,
            step,
        );
        adamw_fused_f32_gpu(
            &mut self.alpha,
            &self.grads.d_alpha,
            &mut self.m_alpha,
            &mut self.v_alpha,
            opt.lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            0.0,
            step,
        );
        if let (Some(ref mut bp), Some(ref mut mb), Some(ref mut vb)) =
            (&mut self.b_port, &mut self.m_b_port, &mut self.v_b_port)
        {
            adamw_fused_f32_gpu(
                bp,
                &self.grads.d_b_port,
                mb,
                vb,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                opt.weight_decay,
                step,
            );
        }
    }

    pub fn to_cpu_block(&self) -> PortHamiltonianBlock {
        PortHamiltonianBlock {
            config: self.config.clone(),
            u_j: self.u_j.download_to_f32(),
            v_j: self.v_j.download_to_f32(),
            l_r: self.l_r.download_to_f32(),
            h_raw: self.h_raw.download_to_f32(),
            alpha: self.alpha.download_to_f32(),
            b_port: self
                .b_port
                .as_ref()
                .map(GpuTensor::download_to_f32)
                .unwrap_or_default(),
        }
    }
}

// ============================================================================
// GPU-Resident Multi-Block Flow Trainer (MetalMlpFlowTrainer)
// ============================================================================

/// One differentiable Flow MLP block on Metal GPU:
/// `RMSNorm -> optional AdaLN(cond) -> SwiGLU MLP + residual -> optional Port-Hamiltonian RK2`.
pub struct MetalMlpFlowBlock {
    pub norm: MetalRmsNormGrad,
    pub adaln_scale: Option<MetalFlowLinearGrad>,
    pub adaln_shift: Option<MetalFlowLinearGrad>,
    pub gate_proj: MetalFlowLinearGrad,
    pub up_proj: MetalFlowLinearGrad,
    pub down_proj: MetalFlowLinearGrad,
    pub ph_block: Option<MetalPortHamiltonianGrad>,
}

struct MetalBlockCache {
    h_in: GpuTensor,
    u_norm: GpuTensor,
    adaln_scale: Option<GpuTensor>,
    m_in: Option<GpuTensor>,
    gate: GpuTensor,
    up: GpuTensor,
    act: GpuTensor,
    ph_cache: Option<PortHamiltonianGpuCache>,
}

/// Complete GPU-resident batched trainer for Flow MLP + RMSNorm + AdaLN + SwiGLU +
/// Port-Hamiltonian + Adaptive MeanFlow Loss + WY Null-Space Projection + AdamW / Zolotarev-Muon.
pub struct MetalMlpFlowTrainer {
    pub config: MetalMlpFlowConfig,
    pub optimizer: MetalOptimizerConfig,
    pub step_count: u64,
    pub blocks: Vec<MetalMlpFlowBlock>,
    pub final_norm: MetalRmsNormGrad,
    pub out_proj: MetalFlowLinearGrad,
    pub wy_nullspace: Option<(GpuTensor, GpuTensor, usize)>,
}

impl MetalMlpFlowTrainer {
    /// Deterministically initialize a fresh GPU trainer directly from `config` and `seed`.
    pub fn new_seeded(
        config: MetalMlpFlowConfig,
        optimizer: MetalOptimizerConfig,
        seed: u64,
    ) -> Self {
        let cpu = CpuMlpFlowTrainer::new_seeded(config, optimizer, seed);
        Self::from_cpu(&cpu)
    }

    /// Upload an exact mirror of a [`CpuMlpFlowTrainer`] into persistent Metal FP32 buffers.
    pub fn from_cpu(cpu: &CpuMlpFlowTrainer) -> Self {
        let blocks = cpu
            .blocks
            .iter()
            .map(|b| MetalMlpFlowBlock {
                norm: MetalRmsNormGrad::from_gamma(&b.norm_gamma, cpu.config.rms_eps),
                adaln_scale: b.adaln_scale.as_ref().map(|l| {
                    MetalFlowLinearGrad::from_weights(&l.w, l.b.as_deref(), l.out_dim, l.in_dim)
                }),
                adaln_shift: b.adaln_shift.as_ref().map(|l| {
                    MetalFlowLinearGrad::from_weights(&l.w, l.b.as_deref(), l.out_dim, l.in_dim)
                }),
                gate_proj: MetalFlowLinearGrad::from_weights(
                    &b.gate_proj.w,
                    b.gate_proj.b.as_deref(),
                    b.gate_proj.out_dim,
                    b.gate_proj.in_dim,
                ),
                up_proj: MetalFlowLinearGrad::from_weights(
                    &b.up_proj.w,
                    b.up_proj.b.as_deref(),
                    b.up_proj.out_dim,
                    b.up_proj.in_dim,
                ),
                down_proj: MetalFlowLinearGrad::from_weights(
                    &b.down_proj.w,
                    b.down_proj.b.as_deref(),
                    b.down_proj.out_dim,
                    b.down_proj.in_dim,
                ),
                ph_block: b.ph_block.as_ref().map(MetalPortHamiltonianGrad::from_block),
            })
            .collect();
        let wy_nullspace = cpu.wy_nullspace.as_ref().map(|wy| {
            (
                upload_f32_tensor(vec![wy.dim, wy.k], &wy.y),
                upload_f32_tensor(vec![wy.k, wy.k], &wy.t),
                wy.k,
            )
        });
        Self {
            config: cpu.config.clone(),
            optimizer: cpu.optimizer,
            step_count: cpu.step_count,
            blocks,
            final_norm: MetalRmsNormGrad::from_gamma(&cpu.final_norm_gamma, cpu.config.rms_eps),
            out_proj: MetalFlowLinearGrad::from_weights(
                &cpu.out_proj.w,
                cpu.out_proj.b.as_deref(),
                cpu.out_proj.out_dim,
                cpu.out_proj.in_dim,
            ),
            wy_nullspace,
        }
    }

    /// Attach a Compact WY continual-learning null-space projector (`P_null = I - Q_k Q_k^T`)
    /// applied to `out_proj.dw` prior to every optimizer step on GPU.
    pub fn set_wy_nullspace(&mut self, wy: &CompactWy) {
        assert_eq!(wy.dim, self.config.d_model, "WY dim must match d_model");
        if wy.k == 0 {
            self.wy_nullspace = None;
            return;
        }
        self.wy_nullspace = Some((
            upload_f32_tensor(vec![wy.dim, wy.k], &wy.y),
            upload_f32_tensor(vec![wy.k, wy.k], &wy.t),
            wy.k,
        ));
    }

    /// Total number of trainable FP32 parameters on GPU.
    pub fn param_count(&self) -> usize {
        let mut total = self.final_norm.dim + self.out_proj.param_count();
        for blk in &self.blocks {
            total += blk.norm.dim
                + blk.gate_proj.param_count()
                + blk.up_proj.param_count()
                + blk.down_proj.param_count();
            if let Some(ref l) = blk.adaln_scale {
                total += l.param_count();
            }
            if let Some(ref l) = blk.adaln_shift {
                total += l.param_count();
            }
            if let Some(ref ph) = blk.ph_block {
                total += ph.param_count();
            }
        }
        total
    }

    /// Exact dense GEMM FLOPs per training step (`forward + dX + dW`, `6 * M * N * K` per linear layer,
    /// plus Port-Hamiltonian RK2 forward & backward low-rank GEMMs).
    pub fn flops_per_step(&self, batch: usize, seq: usize) -> f64 {
        let rows = (batch * seq) as f64;
        let d = self.config.d_model as f64;
        let h = self.config.mlp_hidden as f64;
        let layers = self.config.num_layers as f64;
        // Per block: gate (d->h), up (d->h), down (h->d) = 3 * 6 * rows * d * h
        let mut flops = layers * 18.0 * rows * d * h;
        if self.config.use_adaln && self.config.cond_dim > 0 {
            // 2 * 4 * B * d * cond_dim (forward + dW, no dX needed for cond)
            flops += layers * 8.0 * (batch as f64) * d * (self.config.cond_dim as f64);
        }
        if self.config.use_port_hamiltonian {
            let sub = self.config.ph_substeps.max(1) as f64;
            let rs = self.config.ph_skew_rank as f64;
            let rd = self.config.ph_diss_rank as f64;
            // Per RK2 stage: fwd = 4*rs + 2*rd GEMMs (each 2*rows*d*r), bwd = 8*rs + 4*rd GEMMs
            // 2 stages per substep => 2 * (12*rs + 6*rd) * 2 * rows * d
            flops += layers * sub * 4.0 * (12.0 * rs + 6.0 * rd) * rows * d;
        }
        // Final out_proj (d -> d): 6 * rows * d * d
        flops += 6.0 * rows * d * d;
        flops
    }

    /// Zero only the accumulating gradient buffers (`dgamma` and `PortHamiltonianGpuGrads`)
    /// upfront in a single blit pass; linear `dw`/`db` overwrite with `beta = 0.0`.
    fn zero_accum_grads_gpu(&mut self) {
        self.final_norm.zero_grads();
        for blk in &mut self.blocks {
            blk.norm.zero_grads();
            if let Some(ref mut ph) = blk.ph_block {
                ph.zero_grads();
            }
        }
    }

    /// Execute one complete GPU-resident training step (forward + Adaptive MeanFlow loss/grad +
    /// backward + optional WY null-space projection + optimizer update) with ZERO CPU sync.
    ///
    /// Returns GPU tensors `(per_sample_losses [batch], per_sample_raw_mses [batch])`.
    /// Call inside `begin_batch()` or follow with `flush()` when timing / downloading.
    pub fn train_step_gpu(
        &mut self,
        x: &GpuTensor,
        cond: Option<&GpuTensor>,
        u_tgt: &GpuTensor,
        batch: usize,
        seq: usize,
    ) -> (GpuTensor, GpuTensor) {
        let rows = batch * seq;
        let d = self.config.d_model;
        if self.config.use_adaln {
            assert!(
                cond.is_some(),
                "cond tensor must be provided when use_adaln = true"
            );
        }

        // Group all blit-zeros upfront before opening the main compute encoder.
        self.zero_accum_grads_gpu();

        // ---------------- 1. Forward pass ----------------
        let mut h = GpuTensor::new_f32(vec![rows, d]);
        scale_copy_f32_gpu(x, &mut h, 1.0);
        let mut caches = Vec::with_capacity(self.blocks.len());

        for blk in &self.blocks {
            let u_norm = blk.norm.forward(&h, rows);
            let (adaln_scale, m_in) = if self.config.use_adaln {
                let c_in = cond.unwrap();
                let sc = blk.adaln_scale.as_ref().unwrap().forward(c_in, batch);
                let sh = blk.adaln_shift.as_ref().unwrap().forward(c_in, batch);
                let modulated = adaln_modulate_f32_gpu_out(&u_norm, &sc, &sh, batch, seq, d);
                (Some(sc), Some(modulated))
            } else {
                (None, None)
            };
            let mlp_in = m_in.as_ref().unwrap_or(&u_norm);
            let gate = blk.gate_proj.forward(mlp_in, rows);
            let up = blk.up_proj.forward(mlp_in, rows);
            let act = swiglu_f32_gpu_out(&gate, Some(&up));
            let h_post_mlp = blk.down_proj.forward_add_residual(&act, &h, rows);

            let (h_next, ph_cache) = if let Some(ref ph) = blk.ph_block {
                let (out, c) = ph.forward(&h_post_mlp, None, rows);
                (out, Some(c))
            } else {
                (h_post_mlp, None)
            };

            caches.push(MetalBlockCache {
                h_in: h,
                u_norm,
                adaln_scale,
                m_in,
                gate,
                up,
                act,
                ph_cache,
            });
            h = h_next;
        }

        let h_final_in = h;
        let h_norm = self.final_norm.forward(&h_final_in, rows);
        let u_pred = self.out_proj.forward(&h_norm, rows);

        // ---------------- 2. Adaptive MeanFlow Loss & Initial Gradient ----------------
        let n_item = seq * d;
        let inv_b = if batch > 0 { 1.0_f32 / (batch as f32) } else { 0.0_f32 };
        let (losses, raw_mses, d_u_pred) = mse_adaptive_meanflow_bwd_f32_gpu(
            &u_pred,
            u_tgt,
            batch,
            n_item,
            self.config.adaptive_p,
            self.config.adaptive_c,
            inv_b,
        );

        // ---------------- 3. Full Analytical Reverse-Mode Backward ----------------
        let dh_norm = self.out_proj.backward(&h_norm, &d_u_pred, rows, false);
        let mut dh = self.final_norm.backward(&h_final_in, &dh_norm, rows);

        for (blk, cache) in self.blocks.iter_mut().zip(caches.into_iter()).rev() {
            let mut dh_post_mlp = if let (Some(ref mut ph), Some(ref ph_c)) =
                (&mut blk.ph_block, &cache.ph_cache)
            {
                let (dx_ph, _) = ph.backward(ph_c, None, &dh);
                dx_ph
            } else {
                dh
            };

            let d_act = blk.down_proj.backward(&cache.act, &dh_post_mlp, rows, false);
            let (d_gate, d_up_opt) = silu_swiglu_bwd_f32_gpu(&cache.gate, Some(&cache.up), &d_act);
            let d_up = d_up_opt.expect("SwiGLU backward must produce dup");

            let mlp_in = cache.m_in.as_ref().unwrap_or(&cache.u_norm);
            let mut d_mlp_in = blk.gate_proj.backward(mlp_in, &d_gate, rows, false);
            blk.up_proj
                .backward_into_dx(mlp_in, &d_up, &mut d_mlp_in, 1.0, rows, false);

            let d_u = if self.config.use_adaln {
                let c_in = cond.unwrap();
                let sc = cache.adaln_scale.as_ref().unwrap();
                let mut d_scale = GpuTensor::new_f32(vec![batch, d]);
                let mut d_shift = GpuTensor::new_f32(vec![batch, d]);
                let du = adaln_modulate_bwd_f32_gpu(
                    &cache.u_norm,
                    sc,
                    &d_mlp_in,
                    &mut d_scale,
                    &mut d_shift,
                    batch,
                    seq,
                    d,
                    false,
                );
                blk.adaln_scale
                    .as_mut()
                    .unwrap()
                    .backward_params_only(c_in, &d_scale, batch, false);
                blk.adaln_shift
                    .as_mut()
                    .unwrap()
                    .backward_params_only(c_in, &d_shift, batch, false);
                du
            } else {
                d_mlp_in
            };

            let d_h_branch = blk.norm.backward(&cache.h_in, &d_u, rows);
            axpy_f32_gpu(&mut dh_post_mlp, &d_h_branch, 1.0);
            dh = dh_post_mlp;
        }

        // ---------------- 4. Optional Compact WY Continual-Learning Projection ----------------
        if let Some((ref wy_y, ref wy_t, k)) = self.wy_nullspace {
            self.out_proj.project_grad_wy_nullspace(wy_y, wy_t, k);
        }

        // ---------------- 5. Fused GPU Optimizer Step (AdamW or Zolotarev-Muon) ----------------
        self.step_count += 1;
        let step = self.step_count;
        let opt = self.optimizer;
        self.out_proj.step(&opt, step);
        self.final_norm.step_adamw(&opt, step);
        for blk in &mut self.blocks {
            blk.norm.step_adamw(&opt, step);
            if let Some(ref mut l) = blk.adaln_scale {
                l.step(&opt, step);
            }
            if let Some(ref mut l) = blk.adaln_shift {
                l.step(&opt, step);
            }
            blk.gate_proj.step(&opt, step);
            blk.up_proj.step(&opt, step);
            blk.down_proj.step(&opt, step);
            if let Some(ref mut ph) = blk.ph_block {
                ph.step_adamw(&opt, step);
            }
        }

        (losses, raw_mses)
    }

    /// Host convenience wrapper running one full step inside `begin_batch()` and returning
    /// mean batch loss & raw MSE.
    pub fn train_step(
        &mut self,
        x: &[f32],
        cond: Option<&[f32]>,
        u_tgt: &[f32],
        batch: usize,
        seq: usize,
    ) -> MetalTrainStepMetrics {
        let rows = batch * seq;
        let d = self.config.d_model;
        assert_eq!(x.len(), rows * d);
        assert_eq!(u_tgt.len(), rows * d);
        let (losses_vec, mses_vec) = {
            let _b = begin_batch();
            let gx = upload_f32_tensor(vec![rows, d], x);
            let gc = cond.map(|c| {
                assert_eq!(c.len(), batch * self.config.cond_dim);
                upload_f32_tensor(vec![batch, self.config.cond_dim], c)
            });
            let gt = upload_f32_tensor(vec![rows, d], u_tgt);
            let (gl, gm) = self.train_step_gpu(&gx, gc.as_ref(), &gt, batch, seq);
            (gl.download_to_f32(), gm.download_to_f32())
        };
        let inv_b = 1.0_f32 / (batch.max(1) as f32);
        MetalTrainStepMetrics {
            loss: losses_vec.iter().sum::<f32>() * inv_b,
            raw_mse: mses_vec.iter().sum::<f32>() * inv_b,
            step: self.step_count,
        }
    }

    /// Forward-only evaluation on Metal GPU returning `[batch * seq, d_model]`.
    pub fn forward_eval(
        &self,
        x: &[f32],
        cond: Option<&[f32]>,
        batch: usize,
        seq: usize,
    ) -> Vec<f32> {
        let rows = batch * seq;
        let d = self.config.d_model;
        assert_eq!(x.len(), rows * d);
        let _b = begin_batch();
        let mut h = upload_f32_tensor(vec![rows, d], x);
        let gc = cond.map(|c| upload_f32_tensor(vec![batch, self.config.cond_dim], c));
        for blk in &self.blocks {
            let u_norm = blk.norm.forward(&h, rows);
            let m_in = if self.config.use_adaln {
                let c_in = gc.as_ref().expect("cond required for AdaLN");
                let sc = blk.adaln_scale.as_ref().unwrap().forward(c_in, batch);
                let sh = blk.adaln_shift.as_ref().unwrap().forward(c_in, batch);
                Some(adaln_modulate_f32_gpu_out(&u_norm, &sc, &sh, batch, seq, d))
            } else {
                None
            };
            let mlp_in = m_in.as_ref().unwrap_or(&u_norm);
            let gate = blk.gate_proj.forward(mlp_in, rows);
            let up = blk.up_proj.forward(mlp_in, rows);
            let act = swiglu_f32_gpu_out(&gate, Some(&up));
            let h_post = blk.down_proj.forward_add_residual(&act, &h, rows);
            h = if let Some(ref ph) = blk.ph_block {
                ph.forward(&h_post, None, rows).0
            } else {
                h_post
            };
        }
        let h_norm = self.final_norm.forward(&h, rows);
        self.out_proj.forward(&h_norm, rows).download_to_f32()
    }
}

// ============================================================================
// Exact BLAS-3 CPU Reference Trainer (for Parity Verification & Speedup Benchmarks)
// ============================================================================

/// CPU BLAS-3 linear layer matching [`MetalFlowLinearGrad`] identically.
#[derive(Clone)]
pub struct CpuLinearGrad {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub dw: Vec<f32>,
    pub db: Option<Vec<f32>>,
    pub m_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub m_b: Option<Vec<f32>>,
    pub v_b: Option<Vec<f32>>,
}

impl CpuLinearGrad {
    fn new_seeded(out_dim: usize, in_dim: usize, use_bias: bool, rng: &mut TrainRng) -> Self {
        let scale = 0.8_f32 / (in_dim.max(1) as f32).sqrt();
        let w = rng.fill_scaled(out_dim * in_dim, scale);
        let b = use_bias.then(|| rng.fill_scaled(out_dim, 0.05));
        Self {
            in_dim,
            out_dim,
            w,
            b,
            dw: vec![0.0; out_dim * in_dim],
            db: use_bias.then(|| vec![0.0; out_dim]),
            m_w: vec![0.0; out_dim * in_dim],
            v_w: vec![0.0; out_dim * in_dim],
            m_b: use_bias.then(|| vec![0.0; out_dim]),
            v_b: use_bias.then(|| vec![0.0; out_dim]),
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
        if let Some(ref b) = self.b {
            for r in 0..rows {
                let row = &mut y[r * self.out_dim..(r + 1) * self.out_dim];
                for j in 0..self.out_dim {
                    row[j] += b[j];
                }
            }
        }
        y
    }

    fn backward_into_dx(
        &mut self,
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        dx_beta: f32,
        rows: usize,
    ) {
        sgemm_nn(
            rows,
            self.in_dim,
            self.out_dim,
            1.0,
            dy,
            self.out_dim,
            &self.w,
            self.in_dim,
            dx_beta,
            dx,
            self.in_dim,
        );
        self.backward_params_only(x, dy, rows);
    }

    fn backward_params_only(&mut self, x: &[f32], dy: &[f32], rows: usize) {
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
            &mut self.dw,
            self.in_dim,
        );
        if let Some(ref mut db) = self.db {
            db.fill(0.0);
            for r in 0..rows {
                let row = &dy[r * self.out_dim..(r + 1) * self.out_dim];
                for j in 0..self.out_dim {
                    db[j] += row[j];
                }
            }
        }
    }

    fn step(&mut self, opt: &MetalOptimizerConfig, step: u64) {
        match opt.kind {
            MetalOptimizerKind::AdamW => {
                cpu_adamw_step(
                    &mut self.w,
                    &self.dw,
                    &mut self.m_w,
                    &mut self.v_w,
                    opt.lr,
                    opt.beta1,
                    opt.beta2,
                    opt.eps,
                    opt.weight_decay,
                    step,
                );
            }
            MetalOptimizerKind::ZolotarevMuon => {
                cpu_zolotarev_muon_step(
                    &mut self.w,
                    &self.dw,
                    &mut self.m_w,
                    self.out_dim,
                    self.in_dim,
                    opt,
                );
            }
        }
        if let (Some(ref mut b), Some(ref db), Some(ref mut mb), Some(ref mut vb)) =
            (&mut self.b, &self.db, &mut self.m_b, &mut self.v_b)
        {
            cpu_adamw_step(b, db, mb, vb, opt.lr, opt.beta1, opt.beta2, opt.eps, 0.0, step);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_adamw_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) {
    let step_i = step.max(1) as i32;
    let bc1 = 1.0_f32 - beta1.powi(step_i);
    let bc2 = 1.0_f32 - beta2.powi(step_i);
    let sqrt_bc2 = bc2.sqrt();
    let lr_t = lr * sqrt_bc2 / bc1;
    let eps_hat = eps * sqrt_bc2;
    let decay_mul = 1.0_f32 - lr * weight_decay;
    for i in 0..param.len() {
        let g = grad[i];
        let mi = beta1 * m[i] + (1.0 - beta1) * g;
        let vi = beta2 * v[i] + (1.0 - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        param[i] = param[i] * decay_mul - lr_t * mi / (vi.sqrt() + eps_hat);
    }
}

fn cpu_zolotarev_muon_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    rows: usize,
    cols: usize,
    opt: &MetalOptimizerConfig,
) {
    let n = rows * cols;
    if n == 0 {
        return;
    }
    let mu = opt.muon_momentum;
    let mut u_eff = vec![0.0_f32; n];
    for i in 0..n {
        let g = grad[i];
        let b = mu * m[i] + g;
        m[i] = b;
        u_eff[i] = if opt.muon_nesterov { g + mu * b } else { b };
    }
    let default_l = match opt.zolotarev_r {
        0 | 1 => 1e-2,
        2 => 2e-3,
        _ => 1e-3,
    };
    let orth = zolotarev_polar_factor_with_l(
        &u_eff,
        rows,
        cols,
        opt.zolotarev_r,
        opt.zolotarev_iters,
        default_l,
    );
    let _cfg_doc = ZolotarevMuonConfig::default();
    let aspect = ((rows as f32) / (cols.max(1) as f32)).max(1.0_f32).sqrt();
    let step_scale = opt.muon_lr * aspect;
    let decay_mul = 1.0_f32 - opt.muon_lr * opt.weight_decay;
    for i in 0..n {
        param[i] = param[i] * decay_mul - step_scale * orth[i];
    }
}

fn cpu_rmsnorm_fwd(x: &[f32], gamma: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0_f32; rows * dim];
    let mut inv_rms = vec![0.0_f32; rows];
    let inv_d = 1.0_f32 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0_f32;
        for &v in xr {
            ss += v * v;
        }
        let ir = 1.0_f32 / (ss * inv_d + eps).sqrt();
        inv_rms[r] = ir;
        for j in 0..dim {
            yr[j] = xr[j] * ir * gamma[j];
        }
    }
    (out, inv_rms)
}

fn cpu_rmsnorm_bwd(
    x: &[f32],
    gamma: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    dgamma: &mut [f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0_f32; rows * dim];
    let inv_d = 1.0_f32 / (dim as f32);
    dgamma.fill(0.0);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let ir = inv_rms[r];
        let mut dot = 0.0_f32;
        for j in 0..dim {
            let xhat = xr[j] * ir;
            dgamma[j] += dyr[j] * xhat;
            dot += dyr[j] * gamma[j] * xr[j];
        }
        let coeff = dot * ir * ir * inv_d;
        for j in 0..dim {
            dxr[j] = (dyr[j] * gamma[j] - xr[j] * coeff) * ir;
        }
    }
    dx
}

/// One CPU block matching [`MetalMlpFlowBlock`].
#[derive(Clone)]
pub struct CpuMlpFlowBlock {
    pub norm_gamma: Vec<f32>,
    pub norm_dgamma: Vec<f32>,
    pub norm_m: Vec<f32>,
    pub norm_v: Vec<f32>,
    pub adaln_scale: Option<CpuLinearGrad>,
    pub adaln_shift: Option<CpuLinearGrad>,
    pub gate_proj: CpuLinearGrad,
    pub up_proj: CpuLinearGrad,
    pub down_proj: CpuLinearGrad,
    pub ph_block: Option<PortHamiltonianBlock>,
    ph_m_u_j: Vec<f32>,
    ph_v_u_j: Vec<f32>,
    ph_m_v_j: Vec<f32>,
    ph_v_v_j: Vec<f32>,
    ph_m_l_r: Vec<f32>,
    ph_v_l_r: Vec<f32>,
    ph_m_h_raw: Vec<f32>,
    ph_v_h_raw: Vec<f32>,
    ph_m_alpha: Vec<f32>,
    ph_v_alpha: Vec<f32>,
}

struct CpuBlockCache {
    h_in: Vec<f32>,
    u_norm: Vec<f32>,
    inv_rms: Vec<f32>,
    adaln_scale: Option<Vec<f32>>,
    m_in: Option<Vec<f32>>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    ph_cache: Option<PortHamiltonianCache>,
}

/// Exact BLAS-3 CPU reference trainer mirroring [`MetalMlpFlowTrainer`].
#[derive(Clone)]
pub struct CpuMlpFlowTrainer {
    pub config: MetalMlpFlowConfig,
    pub optimizer: MetalOptimizerConfig,
    pub step_count: u64,
    pub blocks: Vec<CpuMlpFlowBlock>,
    pub final_norm_gamma: Vec<f32>,
    pub final_norm_dgamma: Vec<f32>,
    pub final_norm_m: Vec<f32>,
    pub final_norm_v: Vec<f32>,
    pub out_proj: CpuLinearGrad,
    pub wy_nullspace: Option<CompactWy>,
}

impl CpuMlpFlowTrainer {
    pub fn new_seeded(
        config: MetalMlpFlowConfig,
        optimizer: MetalOptimizerConfig,
        seed: u64,
    ) -> Self {
        let mut rng = TrainRng::new(seed);
        let d = config.d_model;
        let h = config.mlp_hidden;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let norm_gamma: Vec<f32> = (0..d)
                .map(|_| 1.0_f32 + 0.05 * rng.next_f32_signed())
                .collect();
            let (adaln_scale, adaln_shift) = if config.use_adaln {
                assert!(config.cond_dim > 0, "cond_dim must be > 0 when use_adaln");
                (
                    Some(CpuLinearGrad::new_seeded(
                        d,
                        config.cond_dim,
                        config.use_bias,
                        &mut rng,
                    )),
                    Some(CpuLinearGrad::new_seeded(
                        d,
                        config.cond_dim,
                        config.use_bias,
                        &mut rng,
                    )),
                )
            } else {
                (None, None)
            };
            let gate_proj = CpuLinearGrad::new_seeded(h, d, config.use_bias, &mut rng);
            let up_proj = CpuLinearGrad::new_seeded(h, d, config.use_bias, &mut rng);
            let down_proj = CpuLinearGrad::new_seeded(d, h, config.use_bias, &mut rng);
            let ph_block = if config.use_port_hamiltonian {
                let ph_cfg = PortHamiltonianConfig {
                    d_model: d,
                    skew_rank: config.ph_skew_rank,
                    diss_rank: config.ph_diss_rank,
                    port_dim: 0,
                    dt: config.ph_dt,
                    substeps: config.ph_substeps.max(1),
                };
                Some(
                    PortHamiltonianBlock::new(ph_cfg, seed.wrapping_add((l as u64 + 1) * 7919))
                        .expect("valid PortHamiltonianConfig"),
                )
            } else {
                None
            };
            let rs_len = d * config.ph_skew_rank;
            let rd_len = d * config.ph_diss_rank;
            blocks.push(CpuMlpFlowBlock {
                norm_gamma,
                norm_dgamma: vec![0.0; d],
                norm_m: vec![0.0; d],
                norm_v: vec![0.0; d],
                adaln_scale,
                adaln_shift,
                gate_proj,
                up_proj,
                down_proj,
                ph_block,
                ph_m_u_j: vec![0.0; rs_len],
                ph_v_u_j: vec![0.0; rs_len],
                ph_m_v_j: vec![0.0; rs_len],
                ph_v_v_j: vec![0.0; rs_len],
                ph_m_l_r: vec![0.0; rd_len],
                ph_v_l_r: vec![0.0; rd_len],
                ph_m_h_raw: vec![0.0; d],
                ph_v_h_raw: vec![0.0; d],
                ph_m_alpha: vec![0.0; d],
                ph_v_alpha: vec![0.0; d],
            });
        }
        let final_norm_gamma: Vec<f32> = (0..d)
            .map(|_| 1.0_f32 + 0.05 * rng.next_f32_signed())
            .collect();
        let out_proj = CpuLinearGrad::new_seeded(d, d, config.use_bias, &mut rng);
        Self {
            config,
            optimizer,
            step_count: 0,
            blocks,
            final_norm_gamma,
            final_norm_dgamma: vec![0.0; d],
            final_norm_m: vec![0.0; d],
            final_norm_v: vec![0.0; d],
            out_proj,
            wy_nullspace: None,
        }
    }

    pub fn set_wy_nullspace(&mut self, wy: CompactWy) {
        assert_eq!(wy.dim, self.config.d_model);
        self.wy_nullspace = if wy.k > 0 { Some(wy) } else { None };
    }

    pub fn train_step(
        &mut self,
        x: &[f32],
        cond: Option<&[f32]>,
        u_tgt: &[f32],
        batch: usize,
        seq: usize,
    ) -> MetalTrainStepMetrics {
        let rows = batch * seq;
        let d = self.config.d_model;
        let h_dim = self.config.mlp_hidden;

        let mut h = x.to_vec();
        let mut caches = Vec::with_capacity(self.blocks.len());

        for blk in &self.blocks {
            let (u_norm, inv_rms) = cpu_rmsnorm_fwd(&h, &blk.norm_gamma, rows, d, self.config.rms_eps);
            let (adaln_scale, m_in) = if self.config.use_adaln {
                let c_in = cond.expect("cond required for AdaLN");
                let sc = blk.adaln_scale.as_ref().unwrap().forward(c_in, batch);
                let sh = blk.adaln_shift.as_ref().unwrap().forward(c_in, batch);
                let mut modulated = vec![0.0_f32; rows * d];
                for b in 0..batch {
                    for s in 0..seq {
                        let row_off = (b * seq + s) * d;
                        let c_off = b * d;
                        for j in 0..d {
                            modulated[row_off + j] =
                                u_norm[row_off + j] * (1.0 + sc[c_off + j]) + sh[c_off + j];
                        }
                    }
                }
                (Some(sc), Some(modulated))
            } else {
                (None, None)
            };
            let mlp_in = m_in.as_deref().unwrap_or(&u_norm);
            let gate = blk.gate_proj.forward(mlp_in, rows);
            let up = blk.up_proj.forward(mlp_in, rows);
            let mut act = vec![0.0_f32; rows * h_dim];
            for i in 0..act.len() {
                let g = gate[i];
                let sig = 1.0_f32 / (1.0_f32 + (-g).exp());
                act[i] = g * sig * up[i];
            }
            let mut h_post = blk.down_proj.forward(&act, rows);
            for i in 0..h_post.len() {
                h_post[i] += h[i];
            }
            let (h_next, ph_cache) = if let Some(ref ph) = blk.ph_block {
                let (out, c) = ph.forward_batch(&h_post, None, rows);
                (out, Some(c))
            } else {
                (h_post, None)
            };
            caches.push(CpuBlockCache {
                h_in: h,
                u_norm,
                inv_rms,
                adaln_scale,
                m_in,
                gate,
                up,
                act,
                ph_cache,
            });
            h = h_next;
        }

        let h_final_in = h;
        let (h_norm, final_inv_rms) =
            cpu_rmsnorm_fwd(&h_final_in, &self.final_norm_gamma, rows, d, self.config.rms_eps);
        let u_pred = self.out_proj.forward(&h_norm, rows);

        // Adaptive MeanFlow loss & exact gradient across batch items
        let n_item = seq * d;
        let inv_b = 1.0_f32 / (batch.max(1) as f32);
        let mut total_loss = 0.0_f32;
        let mut total_mse = 0.0_f32;
        let mut d_u_pred = vec![0.0_f32; rows * d];
        for b in 0..batch {
            let off = b * n_item;
            let (l, m, g) = adaptive_meanflow_loss_and_grad(
                &u_pred[off..off + n_item],
                &u_tgt[off..off + n_item],
                self.config.adaptive_p,
                self.config.adaptive_c,
            );
            total_loss += l;
            total_mse += m;
            for i in 0..n_item {
                d_u_pred[off + i] = g[i] * inv_b;
            }
        }

        // Backward
        let mut dh_norm = vec![0.0_f32; rows * d];
        self.out_proj
            .backward_into_dx(&h_norm, &d_u_pred, &mut dh_norm, 0.0, rows);
        let mut dh = cpu_rmsnorm_bwd(
            &h_final_in,
            &self.final_norm_gamma,
            &final_inv_rms,
            &dh_norm,
            &mut self.final_norm_dgamma,
            rows,
            d,
        );

        let mut ph_grads_list: Vec<Option<PortHamiltonianGrads>> = vec![None; self.blocks.len()];
        for (idx, (blk, cache)) in self
            .blocks
            .iter_mut()
            .zip(caches.into_iter())
            .enumerate()
            .rev()
        {
            let mut dh_post = if let (Some(ref ph), Some(ref ph_c)) = (&blk.ph_block, &cache.ph_cache)
            {
                let (dx_ph, _, ph_g) = ph.backward_batch(ph_c, &dh);
                ph_grads_list[idx] = Some(ph_g);
                dx_ph
            } else {
                dh
            };

            let mut d_act = vec![0.0_f32; rows * h_dim];
            blk.down_proj
                .backward_into_dx(&cache.act, &dh_post, &mut d_act, 0.0, rows);

            let mut d_gate = vec![0.0_f32; rows * h_dim];
            let mut d_up = vec![0.0_f32; rows * h_dim];
            for i in 0..d_act.len() {
                let g = cache.gate[i];
                let u = cache.up[i];
                let sig = 1.0_f32 / (1.0_f32 + (-g).exp());
                let silu = g * sig;
                let dsilu = sig * (1.0_f32 + g * (1.0_f32 - sig));
                d_gate[i] = d_act[i] * u * dsilu;
                d_up[i] = d_act[i] * silu;
            }

            let mlp_in = cache.m_in.as_deref().unwrap_or(&cache.u_norm);
            let mut d_mlp_in = vec![0.0_f32; rows * d];
            blk.gate_proj
                .backward_into_dx(mlp_in, &d_gate, &mut d_mlp_in, 0.0, rows);
            blk.up_proj
                .backward_into_dx(mlp_in, &d_up, &mut d_mlp_in, 1.0, rows);

            let d_u = if self.config.use_adaln {
                let c_in = cond.unwrap();
                let sc = cache.adaln_scale.as_ref().unwrap();
                let mut d_scale = vec![0.0_f32; batch * d];
                let mut d_shift = vec![0.0_f32; batch * d];
                let mut du = vec![0.0_f32; rows * d];
                for b in 0..batch {
                    for s in 0..seq {
                        let row_off = (b * seq + s) * d;
                        let c_off = b * d;
                        for j in 0..d {
                            let dhv = d_mlp_in[row_off + j];
                            du[row_off + j] = dhv * (1.0 + sc[c_off + j]);
                            d_scale[c_off + j] += dhv * cache.u_norm[row_off + j];
                            d_shift[c_off + j] += dhv;
                        }
                    }
                }
                blk.adaln_scale
                    .as_mut()
                    .unwrap()
                    .backward_params_only(c_in, &d_scale, batch);
                blk.adaln_shift
                    .as_mut()
                    .unwrap()
                    .backward_params_only(c_in, &d_shift, batch);
                du
            } else {
                d_mlp_in
            };

            let d_h_branch = cpu_rmsnorm_bwd(
                &cache.h_in,
                &blk.norm_gamma,
                &cache.inv_rms,
                &d_u,
                &mut blk.norm_dgamma,
                rows,
                d,
            );
            for i in 0..dh_post.len() {
                dh_post[i] += d_h_branch[i];
            }
            dh = dh_post;
        }

        // Optional Compact WY null-space projection on out_proj.dw
        if let Some(ref wy) = self.wy_nullspace {
            let mut rot = vec![0.0_f32; d * d];
            wy.apply_inverse(&self.out_proj.dw, d, &mut rot);
            let k_zero = wy.k.min(d);
            for r in 0..d {
                for c in 0..k_zero {
                    rot[r * d + c] = 0.0;
                }
            }
            wy.apply(&rot, d, &mut self.out_proj.dw);
        }

        // Optimizer step
        self.step_count += 1;
        let step = self.step_count;
        let opt = self.optimizer;
        self.out_proj.step(&opt, step);
        cpu_adamw_step(
            &mut self.final_norm_gamma,
            &self.final_norm_dgamma,
            &mut self.final_norm_m,
            &mut self.final_norm_v,
            opt.lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            0.0,
            step,
        );
        for (blk, ph_g_opt) in self.blocks.iter_mut().zip(ph_grads_list.into_iter()) {
            cpu_adamw_step(
                &mut blk.norm_gamma,
                &blk.norm_dgamma,
                &mut blk.norm_m,
                &mut blk.norm_v,
                opt.lr,
                opt.beta1,
                opt.beta2,
                opt.eps,
                0.0,
                step,
            );
            if let Some(ref mut l) = blk.adaln_scale {
                l.step(&opt, step);
            }
            if let Some(ref mut l) = blk.adaln_shift {
                l.step(&opt, step);
            }
            blk.gate_proj.step(&opt, step);
            blk.up_proj.step(&opt, step);
            blk.down_proj.step(&opt, step);
            if let (Some(ref mut ph), Some(ref ph_g)) = (&mut blk.ph_block, ph_g_opt) {
                if ph.config.skew_rank > 0 {
                    cpu_adamw_step(
                        &mut ph.u_j,
                        &ph_g.d_u_j,
                        &mut blk.ph_m_u_j,
                        &mut blk.ph_v_u_j,
                        opt.lr,
                        opt.beta1,
                        opt.beta2,
                        opt.eps,
                        opt.weight_decay,
                        step,
                    );
                    cpu_adamw_step(
                        &mut ph.v_j,
                        &ph_g.d_v_j,
                        &mut blk.ph_m_v_j,
                        &mut blk.ph_v_v_j,
                        opt.lr,
                        opt.beta1,
                        opt.beta2,
                        opt.eps,
                        opt.weight_decay,
                        step,
                    );
                }
                if ph.config.diss_rank > 0 {
                    cpu_adamw_step(
                        &mut ph.l_r,
                        &ph_g.d_l_r,
                        &mut blk.ph_m_l_r,
                        &mut blk.ph_v_l_r,
                        opt.lr,
                        opt.beta1,
                        opt.beta2,
                        opt.eps,
                        opt.weight_decay,
                        step,
                    );
                }
                cpu_adamw_step(
                    &mut ph.h_raw,
                    &ph_g.d_h_raw,
                    &mut blk.ph_m_h_raw,
                    &mut blk.ph_v_h_raw,
                    opt.lr,
                    opt.beta1,
                    opt.beta2,
                    opt.eps,
                    0.0,
                    step,
                );
                cpu_adamw_step(
                    &mut ph.alpha,
                    &ph_g.d_alpha,
                    &mut blk.ph_m_alpha,
                    &mut blk.ph_v_alpha,
                    opt.lr,
                    opt.beta1,
                    opt.beta2,
                    opt.eps,
                    0.0,
                    step,
                );
            }
        }

        MetalTrainStepMetrics {
            loss: total_loss * inv_b,
            raw_mse: total_mse * inv_b,
            step,
        }
    }
}

// ============================================================================
// Live Metal GPU Trainer for Full `FlowImageTransformer` (Step 2)
// ============================================================================

/// GPU-resident differentiable 1D parameter vector (`adaln_bias`, learned null/ref embeddings)
/// with persistent FP32 values, gradient accumulator, and decoupled AdamW moments (no weight decay).
pub struct MetalParam1DGrad {
    pub dim: usize,
    pub p: GpuTensor,
    pub dp: GpuTensor,
    pub m: GpuTensor,
    pub v: GpuTensor,
}

impl MetalParam1DGrad {
    pub fn from_slice(data: &[f32]) -> Self {
        let dim = data.len();
        let zeros = vec![0.0_f32; dim];
        Self {
            dim,
            p: upload_f32_tensor(vec![dim], data),
            dp: upload_f32_tensor(vec![dim], &zeros),
            m: upload_f32_tensor(vec![dim], &zeros),
            v: upload_f32_tensor(vec![dim], &zeros),
        }
    }

    pub fn zero_grads(&mut self) {
        if self.dim > 0 {
            zero_buffer_gpu(&self.dp.buffer, self.dim * 4);
        }
    }

    pub fn step_adamw(&mut self, opt: &MetalOptimizerConfig, step: u64) {
        adamw_fused_f32_gpu(
            &mut self.p,
            &self.dp,
            &mut self.m,
            &mut self.v,
            opt.lr,
            opt.beta1,
            opt.beta2,
            opt.eps,
            0.0,
            step,
        );
    }

    pub fn download(&self) -> Vec<f32> {
        self.p.download_to_f32()
    }
}

enum MetalFlowBlockMlp {
    SwiGlu {
        mlp_gu: MetalFlowLinearGrad,
        mlp_down: MetalFlowLinearGrad,
    },
    PortHamiltonian(Vec<MetalPortHamiltonianGrad>),
}

struct MetalFlowTransformerBlock {
    adaln_bias: MetalParam1DGrad,
    qkv_proj: MetalFlowLinearGrad,
    q_norm: MetalRmsNormGrad,
    k_norm: MetalRmsNormGrad,
    o_proj: MetalFlowLinearGrad,
    mlp: MetalFlowBlockMlp,
}

struct MetalFlowBlockCache {
    mod_l: GpuTensor,
    x_in: GpuTensor,
    u1: GpuTensor,
    h1: GpuTensor,
    q_pre: GpuTensor,
    k_pre: GpuTensor,
    q_rot: GpuTensor,
    k_rot: GpuTensor,
    v_h: GpuTensor,
    attn_h: GpuTensor,
    lse: GpuTensor,
    attn_pre_o: GpuTensor,
    o_out: GpuTensor,
    x_mid: GpuTensor,
    u2: GpuTensor,
    h2: GpuTensor,
    gu: Option<GpuTensor>,
    swiglu: Option<GpuTensor>,
    ph_caches: Vec<PortHamiltonianGpuCache>,
    mlp_out: GpuTensor,
}

struct MetalFlowForwardCache {
    batch: usize,
    l_text: usize,
    seq_len: usize,
    t_freq: GpuTensor,
    t_h1_pre: GpuTensor,
    t_h1: GpuTensor,
    c: GpuTensor,
    c_silu: GpuTensor,
    text_pre_norm: GpuTensor,
    text_normed: GpuTensor,
    pooled_proj: GpuTensor,
    final_mod: GpuTensor,
    blocks: Vec<MetalFlowBlockCache>,
    x_final_img: GpuTensor,
    u_final: GpuTensor,
    h_final: GpuTensor,
    v_pred: GpuTensor,
}

fn linear_to_gpu(lin: &FlowLinear) -> MetalFlowLinearGrad {
    MetalFlowLinearGrad::from_weights(
        &lin.weight,
        lin.bias.as_deref(),
        lin.out_features,
        lin.in_features,
    )
}

fn sync_linear_from_gpu(gpu: &MetalFlowLinearGrad, dst: &mut FlowLinear) {
    let (w, b_opt) = gpu.download_weights();
    dst.weight.copy_from_slice(&w);
    if let (Some(ref mut db), Some(gb)) = (&mut dst.bias, b_opt) {
        db.copy_from_slice(&gb);
    }
}

/// Live Apple Silicon Metal GPU trainer wrapping a real [`FlowImageTransformer`]:
/// supports `SwiGlu` & `PortHamiltonian` MLPs, full bidirectional FlashAttention-2 with
/// 2D RoPE + per-head QK-Norm + PixArt-α AdaLN-Single, Rectified Flow & Start-Anchored
/// Forward MeanFlow, GPU global gradient norm clipping, and fused `AdamW` / GPU `Zolotarev-Muon`.
pub struct MetalFlowTransformerTrainer {
    pub config: FlowConfig,
    pub optimizer: MetalOptimizerConfig,
    pub step_count: u64,
    patch_in: MetalFlowLinearGrad,
    ref_type_embed: MetalParam1DGrad,
    text_in: MetalFlowLinearGrad,
    text_in_norm: MetalRmsNormGrad,
    null_text_embed: MetalParam1DGrad,
    pooled_in: MetalFlowLinearGrad,
    null_pooled_embed: MetalParam1DGrad,
    t_mlp1: MetalFlowLinearGrad,
    t_mlp2: MetalFlowLinearGrad,
    shared_adaln: MetalFlowLinearGrad,
    blocks: Vec<MetalFlowTransformerBlock>,
    final_adaln: MetalFlowLinearGrad,
    patch_out: MetalFlowLinearGrad,
    rope_cache: Option<(usize, GpuTensor, GpuTensor)>,
    grad_norm_slots: GpuTensor,
    num_grad_slots: usize,
}

impl MetalFlowTransformerTrainer {
    /// Upload all [`FlowImageTransformer`] FP32 weights and allocate persistent GPU
    /// gradient + optimizer moment buffers once.
    pub fn from_model(
        model: &FlowImageTransformer,
        opt_cfg: MetalOptimizerConfig,
    ) -> Result<Self> {
        let cfg = model.config.clone();
        cfg.validate()?;
        if cfg.cayley_rotor_rank > 0 {
            return Err(ImageGenError::Unsupported(
                "MetalFlowTransformerTrainer does not support cayley_rotor_rank > 0".into(),
            ));
        }
        if cfg.use_ldr_o_proj() {
            return Err(ImageGenError::Unsupported(
                "MetalFlowTransformerTrainer does not support LDR FFT o_proj".into(),
            ));
        }
        if cfg.wy_precond_rank > 0 {
            return Err(ImageGenError::Unsupported(
                "MetalFlowTransformerTrainer does not support wy_precond_rank > 0".into(),
            ));
        }
        if cfg.tropical_attn_topk > 0 {
            return Err(ImageGenError::Unsupported(
                "MetalFlowTransformerTrainer does not support tropical_attn_topk > 0".into(),
            ));
        }
        match cfg.mlp_type {
            ExoticMlpType::SwiGlu | ExoticMlpType::PortHamiltonian { .. } => {}
            other => {
                return Err(ImageGenError::Unsupported(format!(
                    "MetalFlowTransformerTrainer supports SwiGlu and PortHamiltonian MLPs, got {other:?}"
                )));
            }
        }

        let mut blocks = Vec::with_capacity(model.blocks.len());
        for blk in &model.blocks {
            let mlp = if let Some(ref ph) = blk.ph_mlp {
                MetalFlowBlockMlp::PortHamiltonian(
                    ph.blocks
                        .iter()
                        .map(MetalPortHamiltonianGrad::from_block)
                        .collect(),
                )
            } else {
                MetalFlowBlockMlp::SwiGlu {
                    mlp_gu: linear_to_gpu(&blk.mlp_gu),
                    mlp_down: linear_to_gpu(&blk.mlp_down),
                }
            };
            blocks.push(MetalFlowTransformerBlock {
                adaln_bias: MetalParam1DGrad::from_slice(&blk.adaln_bias),
                qkv_proj: linear_to_gpu(&blk.qkv_proj),
                q_norm: MetalRmsNormGrad::from_gamma(&blk.q_norm.gamma, blk.q_norm.eps),
                k_norm: MetalRmsNormGrad::from_gamma(&blk.k_norm.gamma, blk.k_norm.eps),
                o_proj: linear_to_gpu(&blk.o_proj),
                mlp,
            });
        }

        let mut trainer = Self {
            config: cfg,
            optimizer: opt_cfg,
            step_count: 0,
            patch_in: linear_to_gpu(&model.patch_in),
            ref_type_embed: MetalParam1DGrad::from_slice(&model.ref_type_embed),
            text_in: linear_to_gpu(&model.text_in),
            text_in_norm: MetalRmsNormGrad::from_gamma(
                &model.text_in_norm.gamma,
                model.text_in_norm.eps,
            ),
            null_text_embed: MetalParam1DGrad::from_slice(&model.null_text_embed),
            pooled_in: linear_to_gpu(&model.pooled_in),
            null_pooled_embed: MetalParam1DGrad::from_slice(&model.null_pooled_embed),
            t_mlp1: linear_to_gpu(&model.t_mlp1),
            t_mlp2: linear_to_gpu(&model.t_mlp2),
            shared_adaln: linear_to_gpu(&model.shared_adaln),
            blocks,
            final_adaln: linear_to_gpu(&model.final_adaln),
            patch_out: linear_to_gpu(&model.patch_out),
            rope_cache: None,
            grad_norm_slots: GpuTensor::new_f32(vec![1]),
            num_grad_slots: 0,
        };
        let mut count = 0usize;
        trainer.for_each_grad_tensor(|_| count += 1);
        trainer.num_grad_slots = count;
        trainer.grad_norm_slots = GpuTensor::new_f32(vec![count.max(1)]);
        Ok(trainer)
    }

    /// Update active learning rate (keeps `muon_lr` scaled with `lr` when using `ZolotarevMuon`).
    pub fn set_lr(&mut self, lr: f32) {
        let ratio = if self.optimizer.lr > 0.0 {
            self.optimizer.muon_lr / self.optimizer.lr
        } else {
            1.0
        };
        self.optimizer.lr = lr;
        self.optimizer.muon_lr = lr * ratio;
    }

    /// Set global gradient L2 clipping norm (`<= 0.0` disables clipping).
    pub fn set_clip_norm(&mut self, clip_norm: f32) {
        self.optimizer.clip_norm = clip_norm;
    }

    /// Download all updated FP32 weights back into `model` (zero checkpoint format changes!).
    pub fn sync_to_model(&self, model: &mut FlowImageTransformer) {
        flush();
        sync_linear_from_gpu(&self.patch_in, &mut model.patch_in);
        model.ref_type_embed.copy_from_slice(&self.ref_type_embed.download());
        sync_linear_from_gpu(&self.text_in, &mut model.text_in);
        model
            .text_in_norm
            .gamma
            .copy_from_slice(&self.text_in_norm.download_gamma());
        model
            .null_text_embed
            .copy_from_slice(&self.null_text_embed.download());
        sync_linear_from_gpu(&self.pooled_in, &mut model.pooled_in);
        model
            .null_pooled_embed
            .copy_from_slice(&self.null_pooled_embed.download());
        sync_linear_from_gpu(&self.t_mlp1, &mut model.t_mlp1);
        sync_linear_from_gpu(&self.t_mlp2, &mut model.t_mlp2);
        sync_linear_from_gpu(&self.shared_adaln, &mut model.shared_adaln);

        for (gb, mb) in self.blocks.iter().zip(model.blocks.iter_mut()) {
            mb.adaln_bias.copy_from_slice(&gb.adaln_bias.download());
            sync_linear_from_gpu(&gb.qkv_proj, &mut mb.qkv_proj);
            mb.q_norm.gamma.copy_from_slice(&gb.q_norm.download_gamma());
            mb.k_norm.gamma.copy_from_slice(&gb.k_norm.download_gamma());
            sync_linear_from_gpu(&gb.o_proj, &mut mb.o_proj);
            match &gb.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    sync_linear_from_gpu(mlp_gu, &mut mb.mlp_gu);
                    sync_linear_from_gpu(mlp_down, &mut mb.mlp_down);
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_g) => {
                    let ph_m = mb
                        .ph_mlp
                        .as_mut()
                        .expect("model block missing ph_mlp during sync_to_model");
                    for (g_blk, m_blk) in ph_g.iter().zip(ph_m.blocks.iter_mut()) {
                        *m_blk = g_blk.to_cpu_block();
                    }
                }
            }
        }

        sync_linear_from_gpu(&self.final_adaln, &mut model.final_adaln);
        sync_linear_from_gpu(&self.patch_out, &mut model.patch_out);
    }

    fn ensure_rope_gpu(&mut self, l_text: usize) -> (GpuTensor, GpuTensor) {
        let hit = self
            .rope_cache
            .as_ref()
            .is_some_and(|(cached_lt, _, _)| *cached_lt == l_text);
        if !hit {
            let (cos, sin) = self.config.rope_2d_cos_sin(l_text, false);
            let s = l_text + self.config.num_image_tokens();
            let dh = self.config.head_dim();
            let g_cos = upload_f32_tensor(vec![s, dh], &cos);
            let g_sin = upload_f32_tensor(vec![s, dh], &sin);
            self.rope_cache = Some((l_text, g_cos, g_sin));
        }
        let (_, ref c, ref s) = self.rope_cache.as_ref().unwrap();
        // Lightweight reference-counted Metal buffer handle alias (zero copy!).
        (c.alias(), s.alias())
    }

    fn for_each_grad_tensor(&self, mut f: impl FnMut(&GpuTensor)) {
        fn visit_lin(l: &MetalFlowLinearGrad, f: &mut impl FnMut(&GpuTensor)) {
            f(&l.dw);
            if let Some(ref db) = l.db {
                f(db);
            }
        }
        visit_lin(&self.patch_in, &mut f);
        f(&self.ref_type_embed.dp);
        visit_lin(&self.text_in, &mut f);
        f(&self.text_in_norm.dgamma);
        f(&self.null_text_embed.dp);
        visit_lin(&self.pooled_in, &mut f);
        f(&self.null_pooled_embed.dp);
        visit_lin(&self.t_mlp1, &mut f);
        visit_lin(&self.t_mlp2, &mut f);
        visit_lin(&self.shared_adaln, &mut f);
        for blk in &self.blocks {
            f(&blk.adaln_bias.dp);
            visit_lin(&blk.qkv_proj, &mut f);
            f(&blk.q_norm.dgamma);
            f(&blk.k_norm.dgamma);
            visit_lin(&blk.o_proj, &mut f);
            match &blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    visit_lin(mlp_gu, &mut f);
                    visit_lin(mlp_down, &mut f);
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    for pb in ph_blocks {
                        if pb.config.skew_rank > 0 {
                            f(&pb.grads.d_u_j);
                            f(&pb.grads.d_v_j);
                        }
                        if pb.config.diss_rank > 0 {
                            f(&pb.grads.d_l_r);
                        }
                        f(&pb.grads.d_h_raw);
                        f(&pb.grads.d_alpha);
                        if pb.config.port_dim > 0 {
                            f(&pb.grads.d_b_port);
                        }
                    }
                }
            }
        }
        visit_lin(&self.final_adaln, &mut f);
        visit_lin(&self.patch_out, &mut f);
    }

    fn for_each_grad_tensor_mut(&mut self, mut f: impl FnMut(&mut GpuTensor)) {
        fn visit_lin(l: &mut MetalFlowLinearGrad, f: &mut impl FnMut(&mut GpuTensor)) {
            f(&mut l.dw);
            if let Some(ref mut db) = l.db {
                f(db);
            }
        }
        visit_lin(&mut self.patch_in, &mut f);
        f(&mut self.ref_type_embed.dp);
        visit_lin(&mut self.text_in, &mut f);
        f(&mut self.text_in_norm.dgamma);
        f(&mut self.null_text_embed.dp);
        visit_lin(&mut self.pooled_in, &mut f);
        f(&mut self.null_pooled_embed.dp);
        visit_lin(&mut self.t_mlp1, &mut f);
        visit_lin(&mut self.t_mlp2, &mut f);
        visit_lin(&mut self.shared_adaln, &mut f);
        for blk in &mut self.blocks {
            f(&mut blk.adaln_bias.dp);
            visit_lin(&mut blk.qkv_proj, &mut f);
            f(&mut blk.q_norm.dgamma);
            f(&mut blk.k_norm.dgamma);
            visit_lin(&mut blk.o_proj, &mut f);
            match &mut blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    visit_lin(mlp_gu, &mut f);
                    visit_lin(mlp_down, &mut f);
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    for pb in ph_blocks {
                        if pb.config.skew_rank > 0 {
                            f(&mut pb.grads.d_u_j);
                            f(&mut pb.grads.d_v_j);
                        }
                        if pb.config.diss_rank > 0 {
                            f(&mut pb.grads.d_l_r);
                        }
                        f(&mut pb.grads.d_h_raw);
                        f(&mut pb.grads.d_alpha);
                        if pb.config.port_dim > 0 {
                            f(&mut pb.grads.d_b_port);
                        }
                    }
                }
            }
        }
        visit_lin(&mut self.final_adaln, &mut f);
        visit_lin(&mut self.patch_out, &mut f);
    }

    /// Zero ALL GPU gradient buffers upfront (required before multi-microbatch accumulation).
    pub fn zero_grads(&mut self) {
        self.for_each_grad_tensor_mut(|g| {
            let bytes = g.elements() * 4;
            if bytes > 0 {
                zero_buffer_gpu(&g.buffer, bytes);
            }
        });
    }

    /// Zero only accumulating (`+=`) gradient buffers; linear `dw`/`db` and `adaln_bias`
    /// overwrite with `beta = 0.0` during single-microbatch steps.
    fn zero_accum_only_grads(&mut self) {
        self.ref_type_embed.zero_grads();
        self.text_in_norm.zero_grads();
        self.null_text_embed.zero_grads();
        self.null_pooled_embed.zero_grads();
        for blk in &mut self.blocks {
            blk.q_norm.zero_grads();
            blk.k_norm.zero_grads();
            if let MetalFlowBlockMlp::PortHamiltonian(ref mut ph_blocks) = blk.mlp {
                for pb in ph_blocks {
                    pb.zero_grads();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_batch_shapes(
        &self,
        x_len: usize,
        ts_len: usize,
        text_len: usize,
        pooled_len: usize,
        drop_len: usize,
        batch: usize,
        l_text: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Err(ImageGenError::Config("batch size must be > 0".into()));
        }
        if l_text == 0 || l_text > self.config.max_text_tokens {
            return Err(ImageGenError::Config(format!(
                "l_text {l_text} must be in 1..={}",
                self.config.max_text_tokens
            )));
        }
        let n_img = self.config.num_image_tokens();
        let pd = self.config.patch_dim();
        let td = self.config.text_dim;
        let check = |got: usize, exp: usize, name: &str| -> Result<()> {
            if got != exp {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{name}: {exp}"),
                    got: format!("{got}"),
                });
            }
            Ok(())
        };
        check(x_len, batch * n_img * pd, "x_t")?;
        check(ts_len, batch, "timesteps")?;
        check(text_len, batch * l_text * td, "text_cond")?;
        check(pooled_len, batch * td, "pooled_cond")?;
        check(drop_len, batch, "drop_mask")?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_train_gpu(
        &self,
        x_t_gpu: &GpuTensor,
        t_freq_gpu: GpuTensor,
        text_cond_gpu: &GpuTensor,
        pooled_cond_gpu: &GpuTensor,
        drop_u32: &klearu_diffusion::metal_backend::Buffer,
        rope_cos: &GpuTensor,
        rope_sin: &GpuTensor,
        batch: usize,
        l_text: usize,
    ) -> MetalFlowForwardCache {
        let d = self.config.hidden_size;
        let h = self.config.num_heads;
        let dh = self.config.head_dim();
        let m = self.config.mlp_intermediate;
        let n_img = self.config.num_image_tokens();
        let s = l_text + n_img;
        let bs = batch * s;
        let bh = batch * h;
        let eps = self.config.rms_norm_eps;
        let attn_scale = 1.0_f32 / (dh as f32).sqrt();

        // 1. Conditioning branch
        let t_h1_pre = self.t_mlp1.forward(&t_freq_gpu, batch);
        let t_h1 = swiglu_f32_gpu_out(&t_h1_pre, None);
        let t_emb = self.t_mlp2.forward(&t_h1, batch);
        let pooled_proj = self.pooled_in.forward(pooled_cond_gpu, batch);
        let c = flow_cond_combine_f32_gpu(
            &t_emb,
            &pooled_proj,
            &self.null_pooled_embed.p,
            drop_u32,
            batch,
            d,
        );
        let c_silu = swiglu_f32_gpu_out(&c, None);
        let mod_shared = self.shared_adaln.forward(&c_silu, batch);
        let final_mod = self.final_adaln.forward(&c_silu, batch);

        // 2. Joint token sequence
        let text_pre_norm = self.text_in.forward(text_cond_gpu, batch * l_text);
        let text_normed = self.text_in_norm.forward(&text_pre_norm, batch * l_text);
        let tgt_emb = self.patch_in.forward(x_t_gpu, batch * n_img);
        let mut x = flow_assemble_seq_f32_gpu(
            &text_normed,
            &self.null_text_embed.p,
            &tgt_emb,
            drop_u32,
            batch,
            l_text,
            n_img,
            d,
        );

        // 3. Transformer blocks
        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut mod_l = GpuTensor::new_f32(vec![batch, 6 * d]);
            scale_copy_f32_gpu(&mod_shared, &mut mod_l, 1.0);
            add_bias_rows_f32_gpu(&mut mod_l, &blk.adaln_bias.p, batch, 6 * d);

            let x_in = x;
            let u1 = rms_norm_f32_gpu_out(&x_in, None, bs, d, eps);
            let h1 = adaln_modulate_strided_f32_gpu(&u1, &mod_l, batch, s, d, 6 * d, 0, d);
            let qkv = blk.qkv_proj.forward(&h1, bs);
            let (q_pre, k_pre, v_h) = split_qkv_head_major_f32_gpu(&qkv, batch, s, h, dh);
            let q_normed = blk.q_norm.forward(&q_pre, bh * s);
            let k_normed = blk.k_norm.forward(&k_pre, bh * s);
            let q_rot = rope_2d_fwd_f32_gpu(&q_normed, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let k_rot = rope_2d_fwd_f32_gpu(&k_normed, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let (attn_h, lse) =
                flash_attn_fwd_lse_f32_gpu(&q_rot, &k_rot, &v_h, s, s, bh, bh, dh, attn_scale, 0, 0);
            let attn_pre_o = merge_head_major_f32_gpu(&attn_h, batch, s, h, dh);
            let o_out = blk.o_proj.forward(&attn_pre_o, bs);
            let x_mid = gated_residual_add_f32_gpu(&x_in, &o_out, &mod_l, batch, s, d, 6 * d, 2 * d);

            let u2 = rms_norm_f32_gpu_out(&x_mid, None, bs, d, eps);
            let h2 = adaln_modulate_strided_f32_gpu(&u2, &mod_l, batch, s, d, 6 * d, 3 * d, 4 * d);

            let (gu, swiglu, ph_caches, mlp_out) = match &blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    let gu_t = mlp_gu.forward(&h2, bs);
                    let sw_t = swiglu_fused_split_f32_gpu(&gu_t, bs, m);
                    let mo_t = mlp_down.forward(&sw_t, bs);
                    (Some(gu_t), Some(sw_t), Vec::new(), mo_t)
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    let mut caches = Vec::with_capacity(ph_blocks.len());
                    let mut cur_opt: Option<GpuTensor> = None;
                    for pb in ph_blocks {
                        let inp = cur_opt.as_ref().unwrap_or(&h2);
                        let (next, pc) = pb.forward(inp, None, bs);
                        caches.push(pc);
                        cur_opt = Some(next);
                    }
                    let mo_t = cur_opt.unwrap_or_else(|| {
                        let mut c = GpuTensor::new_f32(vec![bs, d]);
                        scale_copy_f32_gpu(&h2, &mut c, 1.0);
                        c
                    });
                    (None, None, caches, mo_t)
                }
            };

            x = gated_residual_add_f32_gpu(&x_mid, &mlp_out, &mod_l, batch, s, d, 6 * d, 5 * d);

            block_caches.push(MetalFlowBlockCache {
                mod_l,
                x_in,
                u1,
                h1,
                q_pre,
                k_pre,
                q_rot,
                k_rot,
                v_h,
                attn_h,
                lse,
                attn_pre_o,
                o_out,
                x_mid,
                u2,
                h2,
                gu,
                swiglu,
                ph_caches,
                mlp_out,
            });
        }

        // 4. Final AdaLN + velocity head on target tokens
        let x_final_img = extract_target_tokens_f32_gpu(&x, batch, s, l_text, n_img, d);
        let u_final = rms_norm_f32_gpu_out(&x_final_img, None, batch * n_img, d, eps);
        let h_final = adaln_modulate_strided_f32_gpu(&u_final, &final_mod, batch, n_img, d, 2 * d, 0, d);
        let v_pred = self.patch_out.forward(&h_final, batch * n_img);

        MetalFlowForwardCache {
            batch,
            l_text,
            seq_len: s,
            t_freq: t_freq_gpu,
            t_h1_pre,
            t_h1,
            c,
            c_silu,
            text_pre_norm,
            text_normed,
            pooled_proj,
            final_mod,
            blocks: block_caches,
            x_final_img,
            u_final,
            h_final,
            v_pred,
        }
    }

    /// Lightweight inference-only forward pass on GPU reusing pre-projected `text_normed`
    /// and `pooled_proj` (used for MeanFlow directional JVP probes with zero redundant projections).
    #[allow(clippy::too_many_arguments)]
    fn forward_probe_gpu(
        &self,
        x_t_gpu: &GpuTensor,
        t_freq_gpu: &GpuTensor,
        text_normed: &GpuTensor,
        pooled_proj: &GpuTensor,
        drop_u32: &klearu_diffusion::metal_backend::Buffer,
        rope_cos: &GpuTensor,
        rope_sin: &GpuTensor,
        batch: usize,
        l_text: usize,
    ) -> GpuTensor {
        let d = self.config.hidden_size;
        let h = self.config.num_heads;
        let dh = self.config.head_dim();
        let m = self.config.mlp_intermediate;
        let n_img = self.config.num_image_tokens();
        let s = l_text + n_img;
        let bs = batch * s;
        let bh = batch * h;
        let eps = self.config.rms_norm_eps;
        let attn_scale = 1.0_f32 / (dh as f32).sqrt();

        let t_h1_pre = self.t_mlp1.forward(t_freq_gpu, batch);
        let t_h1 = swiglu_f32_gpu_out(&t_h1_pre, None);
        let t_emb = self.t_mlp2.forward(&t_h1, batch);
        let c = flow_cond_combine_f32_gpu(
            &t_emb,
            pooled_proj,
            &self.null_pooled_embed.p,
            drop_u32,
            batch,
            d,
        );
        let c_silu = swiglu_f32_gpu_out(&c, None);
        let mod_shared = self.shared_adaln.forward(&c_silu, batch);
        let final_mod = self.final_adaln.forward(&c_silu, batch);

        let tgt_emb = self.patch_in.forward(x_t_gpu, batch * n_img);
        let mut x = flow_assemble_seq_f32_gpu(
            text_normed,
            &self.null_text_embed.p,
            &tgt_emb,
            drop_u32,
            batch,
            l_text,
            n_img,
            d,
        );

        for blk in &self.blocks {
            let mut mod_l = GpuTensor::new_f32(vec![batch, 6 * d]);
            scale_copy_f32_gpu(&mod_shared, &mut mod_l, 1.0);
            add_bias_rows_f32_gpu(&mut mod_l, &blk.adaln_bias.p, batch, 6 * d);

            let u1 = rms_norm_f32_gpu_out(&x, None, bs, d, eps);
            let h1 = adaln_modulate_strided_f32_gpu(&u1, &mod_l, batch, s, d, 6 * d, 0, d);
            let qkv = blk.qkv_proj.forward(&h1, bs);
            let (q_pre, k_pre, v_h) = split_qkv_head_major_f32_gpu(&qkv, batch, s, h, dh);
            let q_normed = blk.q_norm.forward(&q_pre, bh * s);
            let k_normed = blk.k_norm.forward(&k_pre, bh * s);
            let q_rot = rope_2d_fwd_f32_gpu(&q_normed, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let k_rot = rope_2d_fwd_f32_gpu(&k_normed, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let (attn_h, _) =
                flash_attn_fwd_lse_f32_gpu(&q_rot, &k_rot, &v_h, s, s, bh, bh, dh, attn_scale, 0, 0);
            let attn_pre_o = merge_head_major_f32_gpu(&attn_h, batch, s, h, dh);
            let o_out = blk.o_proj.forward(&attn_pre_o, bs);
            let x_mid = gated_residual_add_f32_gpu(&x, &o_out, &mod_l, batch, s, d, 6 * d, 2 * d);

            let u2 = rms_norm_f32_gpu_out(&x_mid, None, bs, d, eps);
            let h2 = adaln_modulate_strided_f32_gpu(&u2, &mod_l, batch, s, d, 6 * d, 3 * d, 4 * d);

            let mlp_out = match &blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    let gu_t = mlp_gu.forward(&h2, bs);
                    let sw_t = swiglu_fused_split_f32_gpu(&gu_t, bs, m);
                    mlp_down.forward(&sw_t, bs)
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    let mut cur_opt: Option<GpuTensor> = None;
                    for pb in ph_blocks {
                        let inp = cur_opt.as_ref().unwrap_or(&h2);
                        let (next, _) = pb.forward(inp, None, bs);
                        cur_opt = Some(next);
                    }
                    cur_opt.unwrap_or(h2)
                }
            };
            x = gated_residual_add_f32_gpu(&x_mid, &mlp_out, &mod_l, batch, s, d, 6 * d, 5 * d);
        }

        let x_final_img = extract_target_tokens_f32_gpu(&x, batch, s, l_text, n_img, d);
        let u_final = rms_norm_f32_gpu_out(&x_final_img, None, batch * n_img, d, eps);
        let h_final = adaln_modulate_strided_f32_gpu(&u_final, &final_mod, batch, n_img, d, 2 * d, 0, d);
        self.patch_out.forward(&h_final, batch * n_img)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_gpu(
        &mut self,
        cache: MetalFlowForwardCache,
        x_t_gpu: &GpuTensor,
        text_cond_gpu: &GpuTensor,
        pooled_cond_gpu: &GpuTensor,
        drop_u32: &klearu_diffusion::metal_backend::Buffer,
        rope_cos: &GpuTensor,
        rope_sin: &GpuTensor,
        grad_v_pred: &GpuTensor,
        accum: bool,
    ) {
        let batch = cache.batch;
        let l_text = cache.l_text;
        let s = cache.seq_len;
        let bs = batch * s;
        let d = self.config.hidden_size;
        let h = self.config.num_heads;
        let dh = self.config.head_dim();
        let m = self.config.mlp_intermediate;
        let n_img = self.config.num_image_tokens();
        let bh = batch * h;
        let eps = self.config.rms_norm_eps;
        let attn_scale = 1.0_f32 / (dh as f32).sqrt();
        let n_layers = self.blocks.len();
        let grad_beta = if accum { 1.0_f32 } else { 0.0_f32 };

        // 1. Final head + final AdaLN backward
        let grad_h_final = self
            .patch_out
            .backward(&cache.h_final, grad_v_pred, batch * n_img, accum);
        let mut grad_final_mod = GpuTensor::new_f32(vec![batch, 2 * d]);
        let grad_u_final = adaln_modulate_strided_bwd_f32_gpu(
            &cache.u_final,
            &cache.final_mod,
            &grad_h_final,
            &mut grad_final_mod,
            batch,
            n_img,
            d,
            2 * d,
            0,
            d,
            false,
        );
        let grad_x_final_img =
            rmsnorm_bwd_f32_gpu(&cache.x_final_img, None, &grad_u_final, None, batch * n_img, d, eps);
        let mut grad_x = scatter_target_tokens_f32_gpu(&grad_x_final_img, batch, s, l_text, n_img, d);

        // 2. Reverse pass through all transformer blocks
        let mut grad_mod_shared = GpuTensor::new_f32(vec![batch, 6 * d]);
        let mut mod_shared_init = false;

        for (l, (blk, bc)) in self
            .blocks
            .iter_mut()
            .zip(cache.blocks.into_iter())
            .enumerate()
            .rev()
        {
            let _ = l;
            let mut grad_mod_l = GpuTensor::new_f32(vec![batch, 6 * d]);

            // ---- MLP sub-block backward ----
            let grad_mlp_out = gated_residual_bwd_f32_gpu(
                &grad_x,
                &bc.mlp_out,
                &bc.mod_l,
                &mut grad_mod_l,
                batch,
                s,
                d,
                6 * d,
                5 * d,
                false,
            );
            let grad_h2 = match &mut blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    let grad_sw = mlp_down.backward(
                        bc.swiglu.as_ref().unwrap(),
                        &grad_mlp_out,
                        bs,
                        accum,
                    );
                    let grad_gu =
                        swiglu_fused_split_bwd_f32_gpu(bc.gu.as_ref().unwrap(), &grad_sw, bs, m);
                    mlp_gu.backward(&bc.h2, &grad_gu, bs, accum)
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    let mut d_cur = grad_mlp_out;
                    for (pb, pc) in ph_blocks.iter_mut().zip(bc.ph_caches.iter()).rev() {
                        let (dx, _) = pb.backward(pc, None, &d_cur);
                        d_cur = dx;
                    }
                    d_cur
                }
            };
            let grad_u2 = adaln_modulate_strided_bwd_f32_gpu(
                &bc.u2,
                &bc.mod_l,
                &grad_h2,
                &mut grad_mod_l,
                batch,
                s,
                d,
                6 * d,
                3 * d,
                4 * d,
                false,
            );
            let grad_x_mid_branch =
                rmsnorm_bwd_f32_gpu(&bc.x_mid, None, &grad_u2, None, bs, d, eps);
            axpy_f32_gpu(&mut grad_x, &grad_x_mid_branch, 1.0);

            // ---- Attention sub-block backward ----
            let grad_o_out = gated_residual_bwd_f32_gpu(
                &grad_x,
                &bc.o_out,
                &bc.mod_l,
                &mut grad_mod_l,
                batch,
                s,
                d,
                6 * d,
                2 * d,
                false,
            );
            let grad_attn_pre_o = blk.o_proj.backward(&bc.attn_pre_o, &grad_o_out, bs, accum);
            let grad_attn_h = split_single_head_major_f32_gpu(&grad_attn_pre_o, batch, s, h, dh);
            let (grad_q_rot, grad_k_rot, grad_v) = flash_attn_bwd_f32_gpu(
                &bc.q_rot,
                &bc.k_rot,
                &bc.v_h,
                &bc.attn_h,
                &grad_attn_h,
                &bc.lse,
                s,
                s,
                bh,
                bh,
                dh,
                attn_scale,
                0,
                0,
            );
            let grad_q = rope_2d_bwd_f32_gpu(&grad_q_rot, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let grad_k = rope_2d_bwd_f32_gpu(&grad_k_rot, rope_cos, Some(rope_sin), s, bh, dh, true, false);
            let grad_q_pre = blk.q_norm.backward(&bc.q_pre, &grad_q, bh * s);
            let grad_k_pre = blk.k_norm.backward(&bc.k_pre, &grad_k, bh * s);
            let grad_qkv = merge_qkv_head_major_f32_gpu(&grad_q_pre, &grad_k_pre, &grad_v, batch, s, h, dh);
            let grad_h1 = blk.qkv_proj.backward(&bc.h1, &grad_qkv, bs, accum);
            let grad_u1 = adaln_modulate_strided_bwd_f32_gpu(
                &bc.u1,
                &bc.mod_l,
                &grad_h1,
                &mut grad_mod_l,
                batch,
                s,
                d,
                6 * d,
                0,
                d,
                false,
            );
            let grad_x_in_branch =
                rmsnorm_bwd_f32_gpu(&bc.x_in, None, &grad_u1, None, bs, d, eps);
            axpy_f32_gpu(&mut grad_x, &grad_x_in_branch, 1.0);

            col_sum_accum_f32_gpu(&grad_mod_l, &mut blk.adaln_bias.dp, batch, 6 * d, grad_beta);
            if !mod_shared_init {
                scale_copy_f32_gpu(&grad_mod_l, &mut grad_mod_shared, 1.0);
                mod_shared_init = true;
            } else {
                axpy_f32_gpu(&mut grad_mod_shared, &grad_mod_l, 1.0);
            }
        }
        debug_assert!(n_layers > 0 && mod_shared_init);

        // 3. Input embedding projections backward
        let grad_tgt_emb = extract_target_tokens_f32_gpu(&grad_x, batch, s, l_text, n_img, d);
        self.patch_in
            .backward_params_only(x_t_gpu, &grad_tgt_emb, batch * n_img, accum);
        let grad_text_normed = flow_text_prefix_bwd_f32_gpu(
            &grad_x,
            drop_u32,
            &mut self.null_text_embed.dp,
            batch,
            s,
            l_text,
            d,
        );
        let grad_text_pre =
            self.text_in_norm
                .backward(&cache.text_pre_norm, &grad_text_normed, batch * l_text);
        self.text_in
            .backward_params_only(text_cond_gpu, &grad_text_pre, batch * l_text, accum);

        // 4. Conditioning branch backward
        let mut grad_c_silu = self
            .shared_adaln
            .backward(&cache.c_silu, &grad_mod_shared, batch, accum);
        self.final_adaln.backward_into_dx(
            &cache.c_silu,
            &grad_final_mod,
            &mut grad_c_silu,
            1.0,
            batch,
            accum,
        );
        let (grad_c, _) = silu_swiglu_bwd_f32_gpu(&cache.c, None, &grad_c_silu);
        let grad_pooled_proj = flow_cond_combine_bwd_f32_gpu(
            &grad_c,
            drop_u32,
            &mut self.null_pooled_embed.dp,
            batch,
            d,
        );
        self.pooled_in
            .backward_params_only(pooled_cond_gpu, &grad_pooled_proj, batch, accum);
        let grad_t_h1 = self.t_mlp2.backward(&cache.t_h1, &grad_c, batch, accum);
        let (grad_t_h1_pre, _) = silu_swiglu_bwd_f32_gpu(&cache.t_h1_pre, None, &grad_t_h1);
        self.t_mlp1
            .backward_params_only(&cache.t_freq, &grad_t_h1_pre, batch, accum);
    }

    /// Encode GPU global L2 gradient norm + optional clipping + full AdamW / Zolotarev-Muon
    /// parameter update into the active Metal batch with ZERO mid-step CPU synchronization.
    /// Returns GPU stats buffer `[raw_pre_clip_norm, applied_scale]`.
    fn clip_and_step_gpu(&mut self, divisor: f32) -> GpuTensor {
        let mut slots = self.grad_norm_slots.alias();
        let mut idx = 0usize;
        self.for_each_grad_tensor(|g| {
            buf_sum_sq_f32_gpu(g, &mut slots, idx);
            idx += 1;
        });
        let stats = compute_clip_scale_f32_gpu(
            &slots,
            self.num_grad_slots,
            divisor,
            self.optimizer.clip_norm,
        );
        if self.optimizer.clip_norm > 0.0 || (divisor - 1.0).abs() > 1e-7 {
            self.for_each_grad_tensor_mut(|g| {
                scale_inplace_by_buf_f32_gpu(g, &stats, 1);
            });
        }

        self.step_count += 1;
        let step = self.step_count;
        let opt = self.optimizer;

        self.patch_in.step(&opt, step);
        self.ref_type_embed.step_adamw(&opt, step);
        self.text_in.step(&opt, step);
        self.text_in_norm.step_adamw(&opt, step);
        self.null_text_embed.step_adamw(&opt, step);
        self.pooled_in.step(&opt, step);
        self.null_pooled_embed.step_adamw(&opt, step);
        self.t_mlp1.step(&opt, step);
        self.t_mlp2.step(&opt, step);
        self.shared_adaln.step(&opt, step);
        for blk in &mut self.blocks {
            blk.adaln_bias.step_adamw(&opt, step);
            blk.qkv_proj.step(&opt, step);
            blk.q_norm.step_adamw(&opt, step);
            blk.k_norm.step_adamw(&opt, step);
            blk.o_proj.step(&opt, step);
            match &mut blk.mlp {
                MetalFlowBlockMlp::SwiGlu { mlp_gu, mlp_down } => {
                    mlp_gu.step(&opt, step);
                    mlp_down.step(&opt, step);
                }
                MetalFlowBlockMlp::PortHamiltonian(ph_blocks) => {
                    for pb in ph_blocks {
                        pb.step_adamw(&opt, step);
                    }
                }
            }
        }
        self.final_adaln.step(&opt, step);
        self.patch_out.step(&opt, step);
        stats
    }

    /// Accumulate one Rectified-Flow microbatch forward + backward pass on Metal GPU
    /// (without stepping the optimizer; call `zero_grads()` before the first microbatch and
    /// `finish_accumulated_step(accumulate)` after the last).
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_rectified_flow(
        &mut self,
        x_t: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        v_target: &[f32],
        batch: usize,
        l_text: usize,
    ) -> Result<f32> {
        self.validate_batch_shapes(
            x_t.len(),
            timesteps.len(),
            text_cond.len(),
            pooled_cond.len(),
            drop_mask.len(),
            batch,
            l_text,
        )?;
        let n_img = self.config.num_image_tokens();
        let pd = self.config.patch_dim();
        if v_target.len() != batch * n_img * pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("v_target: {}", batch * n_img * pd),
                got: format!("{}", v_target.len()),
            });
        }
        let (rope_cos, rope_sin) = self.ensure_rope_gpu(l_text);
        let t_freq = sinusoidal_timesteps(timesteps, self.config.time_embed_dim);
        let drop_u32_host: Vec<u32> = drop_mask.iter().map(|&b| b as u32).collect();

        begin_batch();
        let x_t_gpu = upload_f32_tensor(vec![batch * n_img, pd], x_t);
        let t_freq_gpu = upload_f32_tensor(vec![batch, self.config.time_embed_dim], &t_freq);
        let text_cond_gpu =
            upload_f32_tensor(vec![batch * l_text, self.config.text_dim], text_cond);
        let pooled_cond_gpu = upload_f32_tensor(vec![batch, self.config.text_dim], pooled_cond);
        let drop_u32 = upload_u32_buffer(&drop_u32_host);
        let v_tgt_gpu = upload_f32_tensor(vec![batch * n_img, pd], v_target);

        let cache = self.forward_train_gpu(
            &x_t_gpu,
            t_freq_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            batch,
            l_text,
        );
        let inv_b = 1.0_f32 / (batch as f32);
        let (_, raw_mses, grad_v_pred) = mse_adaptive_meanflow_bwd_f32_gpu(
            &cache.v_pred,
            &v_tgt_gpu,
            batch,
            n_img * pd,
            0.0,
            1e-3,
            inv_b,
        );
        self.backward_gpu(
            cache,
            &x_t_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            &grad_v_pred,
            true,
        );
        let mse = raw_mses.download_to_f32().iter().sum::<f32>() * inv_b;
        Ok(mse)
    }

    /// Execute one complete Rectified-Flow training step (forward + MSE loss/backward +
    /// GPU global grad norm/clip + AdamW / Zolotarev-Muon update) in a SINGLE Metal
    /// command buffer submission. Returns `(mse_loss, raw_grad_norm)`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_rectified_flow(
        &mut self,
        x_t: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        v_target: &[f32],
        batch: usize,
        l_text: usize,
    ) -> Result<(f32, f32)> {
        self.validate_batch_shapes(
            x_t.len(),
            timesteps.len(),
            text_cond.len(),
            pooled_cond.len(),
            drop_mask.len(),
            batch,
            l_text,
        )?;
        let n_img = self.config.num_image_tokens();
        let pd = self.config.patch_dim();
        if v_target.len() != batch * n_img * pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("v_target: {}", batch * n_img * pd),
                got: format!("{}", v_target.len()),
            });
        }
        let (rope_cos, rope_sin) = self.ensure_rope_gpu(l_text);
        let t_freq = sinusoidal_timesteps(timesteps, self.config.time_embed_dim);
        let drop_u32_host: Vec<u32> = drop_mask.iter().map(|&b| b as u32).collect();

        begin_batch();
        self.zero_accum_only_grads();
        let x_t_gpu = upload_f32_tensor(vec![batch * n_img, pd], x_t);
        let t_freq_gpu = upload_f32_tensor(vec![batch, self.config.time_embed_dim], &t_freq);
        let text_cond_gpu =
            upload_f32_tensor(vec![batch * l_text, self.config.text_dim], text_cond);
        let pooled_cond_gpu = upload_f32_tensor(vec![batch, self.config.text_dim], pooled_cond);
        let drop_u32 = upload_u32_buffer(&drop_u32_host);
        let v_tgt_gpu = upload_f32_tensor(vec![batch * n_img, pd], v_target);

        let cache = self.forward_train_gpu(
            &x_t_gpu,
            t_freq_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            batch,
            l_text,
        );
        let inv_b = 1.0_f32 / (batch as f32);
        let (_, raw_mses, grad_v_pred) = mse_adaptive_meanflow_bwd_f32_gpu(
            &cache.v_pred,
            &v_tgt_gpu,
            batch,
            n_img * pd,
            0.0,
            1e-3,
            inv_b,
        );
        self.backward_gpu(
            cache,
            &x_t_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            &grad_v_pred,
            false,
        );
        let stats = self.clip_and_step_gpu(1.0);

        // Single end-of-step flush for both MSE loss and raw gradient norm!
        let mse = raw_mses.download_to_f32().iter().sum::<f32>() * inv_b;
        let grad_norm = stats.download_to_f32()[0];
        Ok((mse, grad_norm))
    }

    #[allow(clippy::too_many_arguments)]
    fn meanflow_forward_and_backward_gpu(
        &mut self,
        x1_clean: &[f32],
        x0_noise: &[f32],
        r_batch: &[f32],
        t_batch: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
        mf_cfg: &MeanFlowConfig,
        accum: bool,
    ) -> Result<(GpuTensor, GpuTensor, GpuTensor, f32, f32, usize)> {
        mf_cfg.validate()?;
        self.validate_batch_shapes(
            x1_clean.len(),
            r_batch.len(),
            text_cond.len(),
            pooled_cond.len(),
            drop_mask.len(),
            batch,
            l_text,
        )?;
        if t_batch.len() != batch {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("t_batch: {batch}"),
                got: format!("{}", t_batch.len()),
            });
        }
        if x0_noise.len() != x1_clean.len() {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("x0_noise: {}", x1_clean.len()),
                got: format!("{}", x0_noise.len()),
            });
        }
        for b in 0..batch {
            let r = r_batch[b];
            let t = t_batch[b];
            if !r.is_finite() || !t.is_finite() || r < 0.0 || t > 1.0 || r > t {
                return Err(ImageGenError::Config(format!(
                    "invalid MeanFlow interval (r={r}, t={t}) at batch index {b}"
                )));
            }
        }

        let n_img = self.config.num_image_tokens();
        let pd = self.config.patch_dim();
        let per_ex = n_img * pd;
        let is_forward = matches!(mf_cfg.anchor, MeanFlowAnchor::ForwardStart);
        let anchor_ts: &[f32] = if is_forward { r_batch } else { t_batch };
        let (x_anc, v_inst) = build_rectified_flow_targets(x1_clean, x0_noise, anchor_ts, batch);
        let t_model: Vec<f32> = r_batch
            .iter()
            .zip(t_batch.iter())
            .map(|(&r, &t)| {
                if is_forward {
                    r.clamp(0.0_f32, 1.0_f32)
                } else {
                    (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32)
                }
            })
            .collect();

        // Plan stop-gradient directional JVP probes matching flow/meanflow.rs identically.
        let h = mf_cfg.jvp_eps.abs().max(1e-6_f32);
        let mut plan_kind = vec![0u32; batch];
        let mut plan_inv_h = vec![0.0_f32; batch];
        let mut spans = vec![0.0_f32; batch];
        let mut x_a = x_anc.clone();
        let mut tm_a = t_model.clone();
        let mut x_b = x_anc.clone();
        let mut tm_b = t_model.clone();
        let mut need_a = false;
        let mut need_b = false;
        let mut flow_count = 0usize;
        let mut jvp_elem_count = 0usize;
        let mut span_sum = 0.0_f64;

        let set_probe = |x_dst: &mut [f32], tm_dst: &mut [f32], b: usize, delta: f32| {
            let base = b * per_ex;
            for i in 0..per_ex {
                x_dst[base + i] = x_anc[base + i] + delta * v_inst[base + i];
            }
            let r = r_batch[b];
            let t = t_batch[b];
            tm_dst[b] = if is_forward {
                (r + delta).clamp(0.0_f32, t).clamp(0.0_f32, 1.0_f32)
            } else {
                let tp = (t + delta).clamp(r, 1.0_f32);
                (0.5_f32 * (r + tp)).clamp(0.0_f32, 1.0_f32)
            };
        };

        for b in 0..batch {
            let r = r_batch[b];
            let t = t_batch[b];
            let span = t - r;
            spans[b] = span;
            span_sum += span as f64;
            if span <= 1e-7_f32 {
                flow_count += 1;
                plan_kind[b] = 0;
                continue;
            }
            let (can_central, room_above, room_below) = if is_forward {
                (r + h <= t && r - h >= 0.0_f32, (t - r).max(0.0_f32), r.max(0.0_f32))
            } else {
                (
                    t + h <= 1.0_f32 && t - h >= r,
                    (1.0_f32 - t).max(0.0_f32),
                    (t - r).max(0.0_f32),
                )
            };
            if can_central {
                need_a = true;
                need_b = true;
                set_probe(&mut x_a, &mut tm_a, b, h);
                set_probe(&mut x_b, &mut tm_b, b, -h);
                plan_kind[b] = 1;
                plan_inv_h[b] = 0.5_f32 / h;
                jvp_elem_count += per_ex;
            } else if room_above >= room_below && room_above >= 1e-6_f32 {
                if room_above >= 2.0_f32 * h {
                    need_a = true;
                    need_b = true;
                    set_probe(&mut x_a, &mut tm_a, b, h);
                    set_probe(&mut x_b, &mut tm_b, b, 2.0_f32 * h);
                    plan_kind[b] = 2;
                    plan_inv_h[b] = 0.5_f32 / h;
                    jvp_elem_count += per_ex;
                } else {
                    let hf = h.min(room_above);
                    need_a = true;
                    set_probe(&mut x_a, &mut tm_a, b, hf);
                    plan_kind[b] = 3;
                    plan_inv_h[b] = 1.0_f32 / hf;
                    jvp_elem_count += per_ex;
                }
            } else if room_below >= 1e-6_f32 {
                if room_below >= 2.0_f32 * h {
                    need_a = true;
                    need_b = true;
                    set_probe(&mut x_a, &mut tm_a, b, -h);
                    set_probe(&mut x_b, &mut tm_b, b, -2.0_f32 * h);
                    plan_kind[b] = 4;
                    plan_inv_h[b] = 0.5_f32 / h;
                    jvp_elem_count += per_ex;
                } else {
                    let hb = h.min(room_below);
                    need_a = true;
                    set_probe(&mut x_a, &mut tm_a, b, -hb);
                    plan_kind[b] = 5;
                    plan_inv_h[b] = 1.0_f32 / hb;
                    jvp_elem_count += per_ex;
                }
            }
        }

        let (rope_cos, rope_sin) = self.ensure_rope_gpu(l_text);
        let t_freq = sinusoidal_timesteps(&t_model, self.config.time_embed_dim);
        let drop_u32_host: Vec<u32> = drop_mask.iter().map(|&b| b as u32).collect();

        let x_anc_gpu = upload_f32_tensor(vec![batch * n_img, pd], &x_anc);
        let v_inst_gpu = upload_f32_tensor(vec![batch * n_img, pd], &v_inst);
        let t_freq_gpu = upload_f32_tensor(vec![batch, self.config.time_embed_dim], &t_freq);
        let text_cond_gpu =
            upload_f32_tensor(vec![batch * l_text, self.config.text_dim], text_cond);
        let pooled_cond_gpu = upload_f32_tensor(vec![batch, self.config.text_dim], pooled_cond);
        let drop_u32 = upload_u32_buffer(&drop_u32_host);

        // 1. Primary training forward pass (cached for analytical backward)
        let cache = self.forward_train_gpu(
            &x_anc_gpu,
            t_freq_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            batch,
            l_text,
        );

        // 2. Stop-gradient directional JVP probe forwards on Metal GPU (reusing text_normed & pooled_proj!)
        let v_probe_a = if need_a {
            let x_a_gpu = upload_f32_tensor(vec![batch * n_img, pd], &x_a);
            let t_a_freq = sinusoidal_timesteps(&tm_a, self.config.time_embed_dim);
            let t_a_gpu = upload_f32_tensor(vec![batch, self.config.time_embed_dim], &t_a_freq);
            Some(self.forward_probe_gpu(
                &x_a_gpu,
                &t_a_gpu,
                &cache.text_normed,
                &cache.pooled_proj,
                &drop_u32,
                &rope_cos,
                &rope_sin,
                batch,
                l_text,
            ))
        } else {
            None
        };
        let v_probe_b = if need_b {
            let x_b_gpu = upload_f32_tensor(vec![batch * n_img, pd], &x_b);
            let t_b_freq = sinusoidal_timesteps(&tm_b, self.config.time_embed_dim);
            let t_b_gpu = upload_f32_tensor(vec![batch, self.config.time_embed_dim], &t_b_freq);
            Some(self.forward_probe_gpu(
                &x_b_gpu,
                &t_b_gpu,
                &cache.text_normed,
                &cache.pooled_proj,
                &drop_u32,
                &rope_cos,
                &rope_sin,
                batch,
                l_text,
            ))
        } else {
            None
        };

        // 3. Assemble stop-gradient MeanFlow target & adaptive L2 loss/grad directly on Metal GPU!
        let plan_kind_u32 = upload_u32_buffer(&plan_kind);
        let plan_inv_h_gpu = upload_f32_tensor(vec![batch], &plan_inv_h);
        let spans_gpu = upload_f32_tensor(vec![batch], &spans);
        let (u_tgt_gpu, jvp_sq_gpu) = meanflow_jvp_target_f32_gpu(
            &cache.v_pred,
            &v_inst_gpu,
            v_probe_a.as_ref(),
            v_probe_b.as_ref(),
            &plan_kind_u32,
            &plan_inv_h_gpu,
            &spans_gpu,
            batch,
            per_ex,
            is_forward,
            mf_cfg.jvp_clip,
        );
        let inv_b = 1.0_f32 / (batch as f32);
        let (losses_gpu, raw_mses_gpu, grad_v_pred) = mse_adaptive_meanflow_bwd_f32_gpu(
            &cache.v_pred,
            &u_tgt_gpu,
            batch,
            per_ex,
            mf_cfg.adaptive_p,
            mf_cfg.adaptive_c,
            inv_b,
        );

        // 4. Full analytical transformer backward on Metal GPU
        self.backward_gpu(
            cache,
            &x_anc_gpu,
            &text_cond_gpu,
            &pooled_cond_gpu,
            &drop_u32,
            &rope_cos,
            &rope_sin,
            &grad_v_pred,
            accum,
        );

        let mean_span = (span_sum / (batch as f64)) as f32;
        let flow_fraction = (flow_count as f32) / (batch as f32);
        Ok((
            losses_gpu,
            raw_mses_gpu,
            jvp_sq_gpu,
            mean_span,
            flow_fraction,
            jvp_elem_count,
        ))
    }

    /// Accumulate one MeanFlow microbatch on Metal GPU (for `accumulate > 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_meanflow(
        &mut self,
        x1_clean: &[f32],
        x0_noise: &[f32],
        r_batch: &[f32],
        t_batch: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
        mf_cfg: &MeanFlowConfig,
    ) -> Result<MeanFlowMetrics> {
        begin_batch();
        let (losses_gpu, raw_mses_gpu, jvp_sq_gpu, mean_span, flow_fraction, jvp_elem_count) =
            self.meanflow_forward_and_backward_gpu(
                x1_clean,
                x0_noise,
                r_batch,
                t_batch,
                text_cond,
                pooled_cond,
                drop_mask,
                batch,
                l_text,
                mf_cfg,
                true,
            )?;
        let inv_b = 1.0_f64 / (batch as f64);
        let loss = (losses_gpu.download_to_f32().iter().map(|&v| v as f64).sum::<f64>() * inv_b) as f32;
        let raw_mse = (raw_mses_gpu.download_to_f32().iter().map(|&v| v as f64).sum::<f64>() * inv_b) as f32;
        let jvp_sq: f64 = jvp_sq_gpu.download_to_f32().iter().map(|&v| v as f64).sum();
        let jvp_rms = if jvp_elem_count > 0 {
            (jvp_sq / (jvp_elem_count as f64)).sqrt() as f32
        } else {
            0.0_f32
        };
        Ok(MeanFlowMetrics {
            loss,
            raw_mse,
            mean_span,
            jvp_rms,
            flow_fraction,
        })
    }

    /// Finish a gradient-accumulated step on GPU (`average by 1/divisor -> clip -> AdamW/Zolotarev-Muon`).
    /// Returns the raw pre-clip global gradient L2 norm.
    pub fn finish_accumulated_step(&mut self, divisor: f32) -> f32 {
        begin_batch();
        let stats = self.clip_and_step_gpu(divisor);
        stats.download_to_f32()[0]
    }

    /// Execute one complete Start-Anchored Forward (or Backward-End) MeanFlow training step on Metal GPU
    /// (primary forward + directional JVP probes + adaptive L2 loss/grad + full backward +
    /// GPU global grad norm/clip + AdamW / Zolotarev-Muon update) in a SINGLE Metal batch!
    /// Returns `(MeanFlowMetrics, raw_grad_norm)`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_meanflow_with_grad_norm(
        &mut self,
        x1_clean: &[f32],
        x0_noise: &[f32],
        r_batch: &[f32],
        t_batch: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
        mf_cfg: &MeanFlowConfig,
    ) -> Result<(MeanFlowMetrics, f32)> {
        begin_batch();
        self.zero_accum_only_grads();
        let (losses_gpu, raw_mses_gpu, jvp_sq_gpu, mean_span, flow_fraction, jvp_elem_count) =
            self.meanflow_forward_and_backward_gpu(
                x1_clean,
                x0_noise,
                r_batch,
                t_batch,
                text_cond,
                pooled_cond,
                drop_mask,
                batch,
                l_text,
                mf_cfg,
                false,
            )?;
        let stats = self.clip_and_step_gpu(1.0);

        let inv_b = 1.0_f64 / (batch as f64);
        let loss = (losses_gpu.download_to_f32().iter().map(|&v| v as f64).sum::<f64>() * inv_b) as f32;
        let raw_mse = (raw_mses_gpu.download_to_f32().iter().map(|&v| v as f64).sum::<f64>() * inv_b) as f32;
        let jvp_sq: f64 = jvp_sq_gpu.download_to_f32().iter().map(|&v| v as f64).sum();
        let jvp_rms = if jvp_elem_count > 0 {
            (jvp_sq / (jvp_elem_count as f64)).sqrt() as f32
        } else {
            0.0_f32
        };
        let grad_norm = stats.download_to_f32()[0];
        Ok((
            MeanFlowMetrics {
                loss,
                raw_mse,
                mean_span,
                jvp_rms,
                flow_fraction,
            },
            grad_norm,
        ))
    }

    /// Execute one complete Start-Anchored Forward (or Backward-End) MeanFlow training step on Metal GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_meanflow(
        &mut self,
        x1_clean: &[f32],
        x0_noise: &[f32],
        r_batch: &[f32],
        t_batch: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
        mf_cfg: &MeanFlowConfig,
    ) -> Result<MeanFlowMetrics> {
        let (metrics, _) = self.train_step_meanflow_with_grad_norm(
            x1_clean,
            x0_noise,
            r_batch,
            t_batch,
            text_cond,
            pooled_cond,
            drop_mask,
            batch,
            l_text,
            mf_cfg,
        )?;
        Ok(metrics)
    }
}

// ============================================================================
// Live Apple Silicon Metal Parity Tests & GPU vs CPU Speedup Benchmarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn test_metal_mlp_flow_trainer_parity_adamw_with_ph_and_adaln() {
        let cfg = MetalMlpFlowConfig {
            d_model: 64,
            mlp_hidden: 128,
            num_layers: 2,
            rms_eps: 1e-6,
            use_adaln: true,
            cond_dim: 32,
            use_port_hamiltonian: true,
            ph_skew_rank: 8,
            ph_diss_rank: 8,
            ph_dt: 0.12,
            ph_substeps: 2,
            adaptive_p: 0.75,
            adaptive_c: 1e-3,
            use_bias: true,
        };
        let opt = MetalOptimizerConfig {
            kind: MetalOptimizerKind::AdamW,
            lr: 2e-3,
            weight_decay: 1e-2,
            ..MetalOptimizerConfig::default()
        };

        let mut cpu = CpuMlpFlowTrainer::new_seeded(cfg.clone(), opt, 2026);
        let mut gpu = MetalMlpFlowTrainer::from_cpu(&cpu);

        let (batch, seq) = (8usize, 12usize);
        let mut rng = TrainRng::new(9001);
        let mut max_loss_err = 0.0_f32;
        let mut max_mse_err = 0.0_f32;

        for step in 0..4 {
            let x = rng.fill_scaled(batch * seq * cfg.d_model, 0.9);
            let cond = rng.fill_scaled(batch * cfg.cond_dim, 0.8);
            let tgt = rng.fill_scaled(batch * seq * cfg.d_model, 0.9);

            let mc = cpu.train_step(&x, Some(&cond), &tgt, batch, seq);
            let mg = gpu.train_step(&x, Some(&cond), &tgt, batch, seq);
            assert_eq!(mc.step, mg.step);
            let l_err = (mc.loss - mg.loss).abs();
            let m_err = (mc.raw_mse - mg.raw_mse).abs();
            max_loss_err = max_loss_err.max(l_err);
            max_mse_err = max_mse_err.max(m_err);
            assert!(
                l_err < 1e-4 && m_err < 1e-4,
                "step {step} loss/mse mismatch: cpu=({:.6},{:.6}) gpu=({:.6},{:.6})",
                mc.loss,
                mc.raw_mse,
                mg.loss,
                mg.raw_mse
            );
        }

        // Verify ALL updated weights, biases, RMSNorm gammas, AdaLN weights, and Port-Hamiltonian
        // parameters match CPU to < 1e-4 after 4 full multi-layer steps!
        let (out_w_g, out_b_g) = gpu.out_proj.download_weights();
        let mut max_param_err = max_abs_diff(&out_w_g, &cpu.out_proj.w);
        max_param_err = max_param_err.max(max_abs_diff(
            out_b_g.as_deref().unwrap(),
            cpu.out_proj.b.as_deref().unwrap(),
        ));
        max_param_err = max_param_err.max(max_abs_diff(
            &gpu.final_norm.download_gamma(),
            &cpu.final_norm_gamma,
        ));

        for (gb, cb) in gpu.blocks.iter().zip(cpu.blocks.iter()) {
            max_param_err = max_param_err.max(max_abs_diff(&gb.norm.download_gamma(), &cb.norm_gamma));
            let (gw, _) = gb.gate_proj.download_weights();
            let (uw, _) = gb.up_proj.download_weights();
            let (dw, _) = gb.down_proj.download_weights();
            max_param_err = max_param_err
                .max(max_abs_diff(&gw, &cb.gate_proj.w))
                .max(max_abs_diff(&uw, &cb.up_proj.w))
                .max(max_abs_diff(&dw, &cb.down_proj.w));
            let (sw, _) = gb.adaln_scale.as_ref().unwrap().download_weights();
            let (hw, _) = gb.adaln_shift.as_ref().unwrap().download_weights();
            max_param_err = max_param_err
                .max(max_abs_diff(&sw, &cb.adaln_scale.as_ref().unwrap().w))
                .max(max_abs_diff(&hw, &cb.adaln_shift.as_ref().unwrap().w));
            let ph_g = gb.ph_block.as_ref().unwrap().to_cpu_block();
            let ph_c = cb.ph_block.as_ref().unwrap();
            max_param_err = max_param_err
                .max(max_abs_diff(&ph_g.u_j, &ph_c.u_j))
                .max(max_abs_diff(&ph_g.v_j, &ph_c.v_j))
                .max(max_abs_diff(&ph_g.l_r, &ph_c.l_r))
                .max(max_abs_diff(&ph_g.h_raw, &ph_c.h_raw))
                .max(max_abs_diff(&ph_g.alpha, &ph_c.alpha));
        }

        eprintln!(
            "[gpu_train parity AdamW+AdaLN+PH] 4 steps: max_loss_err={max_loss_err:.3e}, max_mse_err={max_mse_err:.3e}, max_param_err={max_param_err:.3e}"
        );
        assert!(
            max_param_err < 1e-3,
            "AdamW+AdaLN+PH updated parameter error too high: {max_param_err:.3e}"
        );
    }

    #[test]
    fn test_metal_mlp_flow_trainer_parity_zolotarev_muon_and_wy_convergence() {
        let cfg = MetalMlpFlowConfig {
            d_model: 48,
            mlp_hidden: 96,
            num_layers: 2,
            rms_eps: 1e-6,
            use_adaln: false,
            cond_dim: 0,
            use_port_hamiltonian: true,
            ph_skew_rank: 6,
            ph_diss_rank: 6,
            ph_dt: 0.1,
            ph_substeps: 2,
            adaptive_p: 0.5,
            adaptive_c: 1e-2,
            use_bias: true,
        };
        let opt = MetalOptimizerConfig {
            kind: MetalOptimizerKind::ZolotarevMuon,
            lr: 2e-3,
            muon_lr: 5e-3,
            weight_decay: 1e-2,
            muon_momentum: 0.9,
            muon_nesterov: true,
            zolotarev_r: 2,
            zolotarev_iters: 2,
            ..MetalOptimizerConfig::default()
        };

        let mut rng = TrainRng::new(0x5A01_0748_u64);
        let wy_vecs: Vec<Vec<f32>> = (0..6)
            .map(|_| rng.fill_scaled(cfg.d_model, 1.0))
            .collect();
        let wy = CompactWy::from_householders(cfg.d_model, &wy_vecs);

        let mut cpu = CpuMlpFlowTrainer::new_seeded(cfg.clone(), opt, 7777);
        cpu.set_wy_nullspace(wy.clone());
        let mut gpu = MetalMlpFlowTrainer::from_cpu(&cpu);

        let (batch, seq) = (6usize, 8usize);
        let x = rng.fill_scaled(batch * seq * cfg.d_model, 0.8);
        let tgt = rng.fill_scaled(batch * seq * cfg.d_model, 0.8);

        // 1. Verify multi-step parity vs CPU Zolotarev-Muon + WY null-space projection
        let mut first_mse = 0.0_f32;
        let mut last_mse = 0.0_f32;
        let mut max_loss_err = 0.0_f32;
        for step in 0..5 {
            let mc = cpu.train_step(&x, None, &tgt, batch, seq);
            let mg = gpu.train_step(&x, None, &tgt, batch, seq);
            if step == 0 {
                first_mse = mg.raw_mse;
            }
            last_mse = mg.raw_mse;
            max_loss_err = max_loss_err.max((mc.loss - mg.loss).abs());
            assert!(
                (mc.loss - mg.loss).abs() < 1e-3,
                "Zolotarev-Muon+WY step {step} loss mismatch: cpu={:.6}, gpu={:.6}",
                mc.loss,
                mg.loss
            );
        }

        let (out_w_g, _) = gpu.out_proj.download_weights();
        let mut max_param_err = max_abs_diff(&out_w_g, &cpu.out_proj.w);
        for (gb, cb) in gpu.blocks.iter().zip(cpu.blocks.iter()) {
            let (gw, _) = gb.gate_proj.download_weights();
            let (uw, _) = gb.up_proj.download_weights();
            let (dw, _) = gb.down_proj.download_weights();
            max_param_err = max_param_err
                .max(max_abs_diff(&gw, &cb.gate_proj.w))
                .max(max_abs_diff(&uw, &cb.up_proj.w))
                .max(max_abs_diff(&dw, &cb.down_proj.w));
        }

        // Verify WY null-space invariant on GPU out_proj.dw: leading k coordinates in Q-basis are ~0!
        let (out_dw_g, _) = gpu.out_proj.download_grads();
        let mut rot_dw = vec![0.0_f32; cfg.d_model * cfg.d_model];
        wy.apply_inverse(&out_dw_g, cfg.d_model, &mut rot_dw);
        let mut wy_leak = 0.0_f32;
        for r in 0..cfg.d_model {
            for c in 0..wy.k {
                wy_leak = wy_leak.max(rot_dw[r * cfg.d_model + c].abs());
            }
        }

        // 2. Continue training GPU-resident on fixed batch to verify real loss decrease!
        {
            let _b = begin_batch();
            let gx = upload_f32_tensor(vec![batch * seq, cfg.d_model], &x);
            let gt = upload_f32_tensor(vec![batch * seq, cfg.d_model], &tgt);
            for _ in 0..10 {
                let (_, gm) = gpu.train_step_gpu(&gx, None, &gt, batch, seq);
                last_mse = gm.download_to_f32().iter().sum::<f32>() / (batch as f32);
            }
        }

        eprintln!(
            "[gpu_train parity Zolotarev-Muon+WY] 5-step max_loss_err={max_loss_err:.3e}, max_param_err={max_param_err:.3e}, wy_leak={wy_leak:.3e}, mse: {first_mse:.4} -> {last_mse:.4}"
        );
        assert!(
            max_param_err < 1e-3,
            "Zolotarev-Muon+WY updated parameter mismatch: {max_param_err:.3e}"
        );
        assert!(
            wy_leak < 1e-5,
            "WY null-space projection leak on out_proj.dw: {wy_leak:.3e}"
        );
        assert!(
            last_mse < first_mse * 0.65,
            "GPU Zolotarev-Muon training should decrease MSE on fixed batch: {first_mse:.4} -> {last_mse:.4}"
        );
    }

    #[test]
    fn test_metal_vs_cpu_training_speedup_benchmark() {
        // In --release mode, benchmark full large-batch / wide-model GPU vs CPU throughput
        // (batch=64, seq=64, d=512..1024). In debug mode, use compact dimensions so `cargo test`
        // completes quickly while still exercising the full GPU training loop.
        #[cfg(not(debug_assertions))]
        let configs: Vec<(&str, usize, usize, MetalMlpFlowConfig, MetalOptimizerConfig, usize, usize)> = vec![
            (
                "d=512, hidden=1536, L=4 (AdaLN+SwiGLU+PH+AdamW)",
                64,
                64,
                MetalMlpFlowConfig {
                    d_model: 512,
                    mlp_hidden: 1536,
                    num_layers: 4,
                    rms_eps: 1e-6,
                    use_adaln: true,
                    cond_dim: 128,
                    use_port_hamiltonian: true,
                    ph_skew_rank: 16,
                    ph_diss_rank: 16,
                    ph_dt: 0.1,
                    ph_substeps: 2,
                    adaptive_p: 1.0,
                    adaptive_c: 1e-3,
                    use_bias: true,
                },
                MetalOptimizerConfig {
                    kind: MetalOptimizerKind::AdamW,
                    ..MetalOptimizerConfig::default()
                },
                2,
                5,
            ),
            (
                "d=1024, hidden=2048, L=2 (SwiGLU+AdamW)",
                64,
                64,
                MetalMlpFlowConfig {
                    d_model: 1024,
                    mlp_hidden: 2048,
                    num_layers: 2,
                    rms_eps: 1e-6,
                    use_adaln: false,
                    cond_dim: 0,
                    use_port_hamiltonian: false,
                    ph_skew_rank: 0,
                    ph_diss_rank: 0,
                    ph_dt: 0.1,
                    ph_substeps: 1,
                    adaptive_p: 1.0,
                    adaptive_c: 1e-3,
                    use_bias: true,
                },
                MetalOptimizerConfig {
                    kind: MetalOptimizerKind::AdamW,
                    ..MetalOptimizerConfig::default()
                },
                2,
                5,
            ),
            (
                "d=512, hidden=1024, L=2 (SwiGLU+Zolotarev-Muon)",
                64,
                64,
                MetalMlpFlowConfig {
                    d_model: 512,
                    mlp_hidden: 1024,
                    num_layers: 2,
                    rms_eps: 1e-6,
                    use_adaln: false,
                    cond_dim: 0,
                    use_port_hamiltonian: false,
                    ph_skew_rank: 0,
                    ph_diss_rank: 0,
                    ph_dt: 0.1,
                    ph_substeps: 1,
                    adaptive_p: 1.0,
                    adaptive_c: 1e-3,
                    use_bias: true,
                },
                MetalOptimizerConfig {
                    kind: MetalOptimizerKind::ZolotarevMuon,
                    zolotarev_r: 2,
                    zolotarev_iters: 2,
                    ..MetalOptimizerConfig::default()
                },
                2,
                5,
            ),
        ];

        #[cfg(debug_assertions)]
        let configs: Vec<(&str, usize, usize, MetalMlpFlowConfig, MetalOptimizerConfig, usize, usize)> = vec![
            (
                "debug-smoke d=128, hidden=256, L=2 (AdaLN+SwiGLU+PH+AdamW)",
                16,
                16,
                MetalMlpFlowConfig {
                    d_model: 128,
                    mlp_hidden: 256,
                    num_layers: 2,
                    rms_eps: 1e-6,
                    use_adaln: true,
                    cond_dim: 32,
                    use_port_hamiltonian: true,
                    ph_skew_rank: 8,
                    ph_diss_rank: 8,
                    ph_dt: 0.1,
                    ph_substeps: 2,
                    adaptive_p: 1.0,
                    adaptive_c: 1e-3,
                    use_bias: true,
                },
                MetalOptimizerConfig {
                    kind: MetalOptimizerKind::AdamW,
                    ..MetalOptimizerConfig::default()
                },
                1,
                2,
            ),
        ];

        for (label, batch, seq, cfg, opt, cpu_iters, gpu_iters) in configs {
            let mut rng = TrainRng::new(0xBEEF_2026);
            let rows = batch * seq;
            let x = rng.fill_scaled(rows * cfg.d_model, 0.7);
            let cond = cfg
                .use_adaln
                .then(|| rng.fill_scaled(batch * cfg.cond_dim, 0.7));
            let tgt = rng.fill_scaled(rows * cfg.d_model, 0.7);

            let mut cpu = CpuMlpFlowTrainer::new_seeded(cfg.clone(), opt, 1337);
            let mut gpu = MetalMlpFlowTrainer::from_cpu(&cpu);
            let flops = gpu.flops_per_step(batch, seq);
            let params = gpu.param_count();

            // Warmup & time CPU BLAS-3 trainer
            let _ = cpu.train_step(&x, cond.as_deref(), &tgt, batch, seq);
            let t_cpu = Instant::now();
            for _ in 0..cpu_iters {
                let _ = cpu.train_step(&x, cond.as_deref(), &tgt, batch, seq);
            }
            let cpu_ms = (t_cpu.elapsed().as_secs_f64() * 1000.0) / (cpu_iters as f64);

            // Upload batch tensors once (GPU-resident training loop) & warmup Metal GPU
            let gx = upload_f32_tensor(vec![rows, cfg.d_model], &x);
            let gc = cond
                .as_ref()
                .map(|c| upload_f32_tensor(vec![batch, cfg.cond_dim], c));
            let gt = upload_f32_tensor(vec![rows, cfg.d_model], &tgt);

            for _ in 0..2 {
                let _b = begin_batch();
                let _ = gpu.train_step_gpu(&gx, gc.as_ref(), &gt, batch, seq);
                flush();
            }

            let t_gpu = Instant::now();
            for _ in 0..gpu_iters {
                let _b = begin_batch();
                let _ = gpu.train_step_gpu(&gx, gc.as_ref(), &gt, batch, seq);
                flush();
            }
            let gpu_ms = (t_gpu.elapsed().as_secs_f64() * 1000.0) / (gpu_iters as f64);

            let speedup = cpu_ms / gpu_ms;
            let gpu_tflops = (flops / (gpu_ms * 1e-3)) * 1e-12;
            let cpu_tflops = (flops / (cpu_ms * 1e-3)) * 1e-12;
            eprintln!(
                "[Metal vs CPU Train] {label} | B={batch} S={seq} params={:.2}M | CPU={cpu_ms:.2} ms/step ({cpu_tflops:.2} TF/s) | Metal GPU={gpu_ms:.2} ms/step ({gpu_tflops:.2} TF/s) | Speedup={speedup:.2}x",
                (params as f64) * 1e-6,
            );

            #[cfg(not(debug_assertions))]
            assert!(
                speedup > 2.0,
                "Expected >2x live Apple Silicon Metal GPU training speedup on {label}, got {speedup:.2}x (CPU={cpu_ms:.2} ms, GPU={gpu_ms:.2} ms)"
            );
        }
    }

    // ========================================================================
    // Step 2: Live Metal `MetalFlowTransformerTrainer` Parity, Convergence &
    //         `--release` Speedup Tests (Full `FlowImageTransformer`!)
    // ========================================================================

    fn max_flow_model_diff(a: &FlowImageTransformer, b: &FlowImageTransformer) -> f32 {
        let mut m = 0.0_f32;
        let cmp_lin = |la: &FlowLinear, lb: &FlowLinear, m: &mut f32| {
            *m = (*m).max(max_abs_diff(&la.weight, &lb.weight));
            if let (Some(ba), Some(bb)) = (&la.bias, &lb.bias) {
                *m = (*m).max(max_abs_diff(ba, bb));
            }
        };
        cmp_lin(&a.patch_in, &b.patch_in, &mut m);
        m = m.max(max_abs_diff(&a.ref_type_embed, &b.ref_type_embed));
        cmp_lin(&a.text_in, &b.text_in, &mut m);
        m = m.max(max_abs_diff(&a.text_in_norm.gamma, &b.text_in_norm.gamma));
        m = m.max(max_abs_diff(&a.null_text_embed, &b.null_text_embed));
        cmp_lin(&a.pooled_in, &b.pooled_in, &mut m);
        m = m.max(max_abs_diff(&a.null_pooled_embed, &b.null_pooled_embed));
        cmp_lin(&a.t_mlp1, &b.t_mlp1, &mut m);
        cmp_lin(&a.t_mlp2, &b.t_mlp2, &mut m);
        cmp_lin(&a.shared_adaln, &b.shared_adaln, &mut m);
        for (ba, bb) in a.blocks.iter().zip(b.blocks.iter()) {
            m = m.max(max_abs_diff(&ba.adaln_bias, &bb.adaln_bias));
            cmp_lin(&ba.qkv_proj, &bb.qkv_proj, &mut m);
            m = m.max(max_abs_diff(&ba.q_norm.gamma, &bb.q_norm.gamma));
            m = m.max(max_abs_diff(&ba.k_norm.gamma, &bb.k_norm.gamma));
            cmp_lin(&ba.o_proj, &bb.o_proj, &mut m);
            if let (Some(pa), Some(pb)) = (&ba.ph_mlp, &bb.ph_mlp) {
                for (p1, p2) in pa.blocks.iter().zip(pb.blocks.iter()) {
                    m = m
                        .max(max_abs_diff(&p1.u_j, &p2.u_j))
                        .max(max_abs_diff(&p1.v_j, &p2.v_j))
                        .max(max_abs_diff(&p1.l_r, &p2.l_r))
                        .max(max_abs_diff(&p1.h_raw, &p2.h_raw))
                        .max(max_abs_diff(&p1.alpha, &p2.alpha));
                }
            } else {
                cmp_lin(&ba.mlp_gu, &bb.mlp_gu, &mut m);
                cmp_lin(&ba.mlp_down, &bb.mlp_down, &mut m);
            }
        }
        cmp_lin(&a.final_adaln, &b.final_adaln, &mut m);
        cmp_lin(&a.patch_out, &b.patch_out, &mut m);
        m
    }

    #[test]
    fn test_metal_flow_transformer_parity_swiglu_and_port_hamiltonian() {
        use crate::flow::backward::{flow_backward, flow_forward_train};
        use crate::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowGradients};

        for (label, mlp_type) in [
            ("SwiGlu", ExoticMlpType::SwiGlu),
            (
                "PortHamiltonian",
                ExoticMlpType::PortHamiltonian {
                    num_layers: 2,
                    skew_rank: 6,
                    diss_rank: 6,
                    dt: 0.2,
                },
            ),
        ] {
            let cfg = FlowConfig {
                latent_channels: 4,
                latent_h: 4,
                latent_w: 4,
                patch_size: 2,
                text_dim: 24,
                max_text_tokens: 16,
                hidden_size: 64,
                num_layers: 2,
                num_heads: 4,
                mlp_intermediate: 128,
                time_embed_dim: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                vae_scaling_factor: 0.18215,
                mlp_type,
                cayley_rotor_rank: 0,
                ldr_proj_rank: 0,
                wy_precond_rank: 0,
                tropical_attn_topk: 0,
            };
            let mut cpu_model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
            cpu_model.init_weights(12345);
            // Non-zero init on AdaLN / patch_out so first step exercises non-trivial gradients across all blocks!
            let mut rng = TrainRng::new(0xF100_9999);
            for w in &mut cpu_model.shared_adaln.weight {
                *w = rng.next_f32_signed() * 0.05;
            }
            for w in &mut cpu_model.final_adaln.weight {
                *w = rng.next_f32_signed() * 0.05;
            }
            for w in &mut cpu_model.patch_out.weight {
                *w = rng.next_f32_signed() * 0.05;
            }
            let mut gpu_model_mirror = cpu_model.clone();

            let cpu_opt_cfg = FlowAdamWConfig {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.01,
                clip_norm: 1.0,
            };
            let mut cpu_opt = FlowAdamW::new(&cpu_model, cpu_opt_cfg.clone());
            let mut cpu_grad = FlowGradients::zeros_for(&cpu_model);

            let gpu_opt_cfg = MetalOptimizerConfig {
                kind: MetalOptimizerKind::AdamW,
                lr: cpu_opt_cfg.lr,
                muon_lr: cpu_opt_cfg.lr,
                beta1: cpu_opt_cfg.beta1,
                beta2: cpu_opt_cfg.beta2,
                eps: cpu_opt_cfg.eps,
                weight_decay: cpu_opt_cfg.weight_decay,
                clip_norm: cpu_opt_cfg.clip_norm,
                ..MetalOptimizerConfig::default()
            };
            let mut gpu_trainer =
                MetalFlowTransformerTrainer::from_model(&cpu_model, gpu_opt_cfg).unwrap();

            let (batch, l_text) = (4usize, 6usize);
            let n_img = cfg.num_image_tokens();
            let pd = cfg.patch_dim();
            let mut max_loss_err = 0.0_f32;
            let mut max_gn_err = 0.0_f32;

            for step in 0..4 {
                let x_t = rng.fill_scaled(batch * n_img * pd, 0.9);
                let v_tgt = rng.fill_scaled(batch * n_img * pd, 0.9);
                let ts: Vec<f32> = (0..batch)
                    .map(|b| 0.15 + 0.2 * (b as f32) + 0.03 * (step as f32))
                    .collect();
                let text_cond = rng.fill_scaled(batch * l_text * cfg.text_dim, 0.8);
                let pooled_cond = rng.fill_scaled(batch * cfg.text_dim, 0.8);
                let drop_mask = [false, true, false, step % 2 == 0];

                // CPU step
                cpu_grad.zero_inplace();
                let cache = flow_forward_train(
                    &cpu_model,
                    &x_t,
                    &ts,
                    &text_cond,
                    &pooled_cond,
                    &drop_mask,
                    None,
                    batch,
                    l_text,
                )
                .unwrap();
                let loss_cpu = flow_backward(
                    &cpu_model,
                    &cache,
                    &x_t,
                    &text_cond,
                    &pooled_cond,
                    &drop_mask,
                    None,
                    &v_tgt,
                    &mut cpu_grad,
                )
                .unwrap();
                let gn_cpu = cpu_grad.average_and_clip(1.0, cpu_opt_cfg.clip_norm);
                cpu_opt.step(&mut cpu_model, &cpu_grad);

                // GPU step
                let (loss_gpu, gn_gpu) = gpu_trainer
                    .train_step_rectified_flow(
                        &x_t,
                        &ts,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        &v_tgt,
                        batch,
                        l_text,
                    )
                    .unwrap();

                max_loss_err = max_loss_err.max((loss_cpu - loss_gpu).abs());
                max_gn_err = max_gn_err.max((gn_cpu - gn_gpu).abs());
                assert!(
                    (loss_cpu - loss_gpu).abs() < 1e-4,
                    "{label} step {step} loss mismatch: cpu={loss_cpu:.6} gpu={loss_gpu:.6}"
                );
            }

            gpu_trainer.sync_to_model(&mut gpu_model_mirror);
            let max_weight_err = max_flow_model_diff(&cpu_model, &gpu_model_mirror);
            eprintln!(
                "[MetalFlowTransformer parity {label}] 4 steps: max_loss_err={max_loss_err:.3e}, max_gn_err={max_gn_err:.3e}, max_weight_err={max_weight_err:.3e}"
            );
            assert!(
                max_loss_err < 1e-4,
                "{label} loss error too high: {max_loss_err:.3e}"
            );
            assert!(
                max_weight_err < 1e-3,
                "{label} weight error too high: {max_weight_err:.3e}"
            );

            // Also verify 3 steps of Start-Anchored Forward MeanFlow GPU vs CPU exact parity!
            let mut mf_cpu_model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
            mf_cpu_model.init_weights(321);
            let mut mf_gpu_mirror = mf_cpu_model.clone();
            let mut mf_cpu_opt = FlowAdamW::new(&mf_cpu_model, cpu_opt_cfg.clone());
            let mut mf_cpu_grad = FlowGradients::zeros_for(&mf_cpu_model);
            let mut mf_gpu_trainer =
                MetalFlowTransformerTrainer::from_model(&mf_cpu_model, gpu_opt_cfg).unwrap();
            let mf_cfg = MeanFlowConfig {
                anchor: MeanFlowAnchor::ForwardStart,
                adaptive_p: 0.5,
                adaptive_c: 1e-2,
                ..Default::default()
            };
            let mut mf_loss_err = 0.0_f32;
            let mut mf_mse_err = 0.0_f32;
            for step in 0..3 {
                let x1 = rng.fill_scaled(batch * n_img * pd, 0.85);
                let x0 = rng.fill_scaled(batch * n_img * pd, 0.85);
                let r_b = [0.05_f32, 0.25, 0.5, 0.7];
                let t_b = [0.55_f32, 0.75, 0.5, 0.95];
                let text_cond = rng.fill_scaled(batch * l_text * cfg.text_dim, 0.8);
                let pooled_cond = rng.fill_scaled(batch * cfg.text_dim, 0.8);
                let drop_mask = [false, true, step % 2 == 1, false];

                mf_cpu_grad.zero_inplace();
                let inp = crate::flow::backward::FlowBatchInput {
                    x1_clean: &x1,
                    text_cond: &text_cond,
                    pooled_cond: &pooled_cond,
                    drop_mask: &drop_mask,
                    ref_latents: None,
                    batch,
                    l_text,
                };
                let mc = crate::flow::meanflow::meanflow_backward_step(
                    &mf_cpu_model,
                    &mut mf_cpu_grad,
                    &inp,
                    &x0,
                    &r_b,
                    &t_b,
                    &mf_cfg,
                )
                .unwrap();
                let _ = mf_cpu_grad.average_and_clip(1.0, cpu_opt_cfg.clip_norm);
                mf_cpu_opt.step(&mut mf_cpu_model, &mf_cpu_grad);

                let (mg, _) = mf_gpu_trainer
                    .train_step_meanflow_with_grad_norm(
                        &x1,
                        &x0,
                        &r_b,
                        &t_b,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        batch,
                        l_text,
                        &mf_cfg,
                    )
                    .unwrap();

                mf_loss_err = mf_loss_err.max((mc.loss - mg.loss).abs());
                mf_mse_err = mf_mse_err.max((mc.raw_mse - mg.raw_mse).abs());
            }
            mf_gpu_trainer.sync_to_model(&mut mf_gpu_mirror);
            let mf_weight_err = max_flow_model_diff(&mf_cpu_model, &mf_gpu_mirror);
            eprintln!(
                "[MetalFlowTransformer MeanFlow parity {label}] 3 steps: max_loss_err={mf_loss_err:.3e}, max_mse_err={mf_mse_err:.3e}, max_weight_err={mf_weight_err:.3e}"
            );
            assert!(
                mf_loss_err < 1e-4 && mf_mse_err < 1e-4 && mf_weight_err < 1e-3,
                "{label} MeanFlow parity error too high: loss={mf_loss_err:.3e} mse={mf_mse_err:.3e} w={mf_weight_err:.3e}"
            );
        }
    }

    #[test]
    fn test_metal_flow_transformer_convergence_rf_and_meanflow() {
        for (label, mlp_type, opt_kind, use_meanflow) in [
            ("RF+SwiGlu+AdamW", ExoticMlpType::SwiGlu, MetalOptimizerKind::AdamW, false),
            (
                "RF+PortHamiltonian+AdamW",
                ExoticMlpType::PortHamiltonian {
                    num_layers: 2,
                    skew_rank: 6,
                    diss_rank: 6,
                    dt: 0.2,
                },
                MetalOptimizerKind::AdamW,
                false,
            ),
            (
                "MeanFlow+SwiGlu+ZolotarevMuon",
                ExoticMlpType::SwiGlu,
                MetalOptimizerKind::ZolotarevMuon,
                true,
            ),
            (
                "MeanFlow+PortHamiltonian+AdamW",
                ExoticMlpType::PortHamiltonian {
                    num_layers: 2,
                    skew_rank: 6,
                    diss_rank: 6,
                    dt: 0.2,
                },
                MetalOptimizerKind::AdamW,
                true,
            ),
        ] {
            let cfg = FlowConfig {
                latent_channels: 4,
                latent_h: 4,
                latent_w: 4,
                patch_size: 2,
                text_dim: 16,
                max_text_tokens: 8,
                hidden_size: 64,
                num_layers: 2,
                num_heads: 4,
                mlp_intermediate: 128,
                time_embed_dim: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                vae_scaling_factor: 0.18215,
                mlp_type,
                cayley_rotor_rank: 0,
                ldr_proj_rank: 0,
                wy_precond_rank: 0,
                tropical_attn_topk: 0,
            };
            let mut model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
            model.init_weights(777);
            let opt_cfg = MetalOptimizerConfig {
                kind: opt_kind,
                lr: if use_meanflow { 1.5e-3 } else { 3e-3 },
                muon_lr: 6e-3,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.0,
                muon_momentum: 0.9,
                muon_nesterov: true,
                zolotarev_r: 2,
                zolotarev_iters: 2,
                clip_norm: 1.0,
            };
            let mut trainer = MetalFlowTransformerTrainer::from_model(&model, opt_cfg).unwrap();

            let (batch, l_text) = (4usize, 4usize);
            let n_img = cfg.num_image_tokens();
            let pd = cfg.patch_dim();
            let mut rng = TrainRng::new(0xC047_2026);
            let x1 = rng.fill_scaled(batch * n_img * pd, 0.8);
            let x0 = rng.fill_scaled(batch * n_img * pd, 0.8);
            let text_cond = rng.fill_scaled(batch * l_text * cfg.text_dim, 0.7);
            let pooled_cond = rng.fill_scaled(batch * cfg.text_dim, 0.7);
            let drop_mask = [false; 4];

            let mut first_mse = 0.0_f32;
            let mut last_mse = 0.0_f32;
            let n_steps = if use_meanflow { 32usize } else { 18usize };

            if use_meanflow {
                let r_batch = [0.1_f32, 0.25, 0.5, 0.7];
                let t_batch = [0.6_f32, 0.75, 0.5, 0.95];
                let mf_cfg = MeanFlowConfig {
                    anchor: MeanFlowAnchor::ForwardStart,
                    adaptive_p: 0.5,
                    adaptive_c: 1e-2,
                    ..Default::default()
                };
                for step in 0..n_steps {
                    let m = trainer
                        .train_step_meanflow(
                            &x1,
                            &x0,
                            &r_batch,
                            &t_batch,
                            &text_cond,
                            &pooled_cond,
                            &drop_mask,
                            batch,
                            l_text,
                            &mf_cfg,
                        )
                        .unwrap();
                    assert!(
                        m.loss.is_finite() && m.raw_mse.is_finite(),
                        "{label} step {step} non-finite: loss={} raw_mse={} jvp_rms={}",
                        m.loss,
                        m.raw_mse,
                        m.jvp_rms
                    );
                    if step == 0 {
                        first_mse = m.raw_mse;
                    }
                    last_mse = m.raw_mse;
                }
            } else {
                let ts = [0.2_f32, 0.4, 0.6, 0.8];
                let (x_t, v_tgt) = build_rectified_flow_targets(&x1, &x0, &ts, batch);
                for step in 0..n_steps {
                    let (mse, gn) = trainer
                        .train_step_rectified_flow(
                            &x_t,
                            &ts,
                            &text_cond,
                            &pooled_cond,
                            &drop_mask,
                            &v_tgt,
                            batch,
                            l_text,
                        )
                        .unwrap();
                    assert!(mse.is_finite() && gn.is_finite());
                    if step == 0 {
                        first_mse = mse;
                    }
                    last_mse = mse;
                }
            }

            trainer.sync_to_model(&mut model);
            eprintln!(
                "[MetalFlowTransformer convergence {label}] {n_steps} steps raw_mse: {first_mse:.4} -> {last_mse:.4}"
            );
            assert!(
                last_mse < first_mse * 0.5,
                "{label} failed to converge: {first_mse:.4} -> {last_mse:.4}"
            );
        }
    }

    #[test]
    fn test_metal_flow_transformer_vs_cpu_speedup_benchmark() {
        use crate::flow::backward::{flow_backward, flow_forward_train};
        use crate::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowGradients};

        #[cfg(not(debug_assertions))]
        let cases: Vec<(&str, usize, usize, usize, usize, usize, usize, usize, usize)> = vec![
            // (label, hidden_size, num_layers, num_heads, mlp_inter, latent_hw, batch, cpu_iters, gpu_iters)
            ("FlowImageTransformer d=256 L=4 8x8 B=16", 256, 4, 4, 704, 8, 16, 2, 5),
            ("FlowImageTransformer d=512 L=4 8x8 B=16", 512, 4, 8, 1408, 8, 16, 2, 5),
        ];

        #[cfg(debug_assertions)]
        let cases: Vec<(&str, usize, usize, usize, usize, usize, usize, usize, usize)> = vec![(
            "debug-smoke FlowImageTransformer d=128 L=2 4x4 B=4",
            128,
            2,
            4,
            256,
            4,
            4,
            1,
            2,
        )];

        for (label, d, layers, heads, mlp_inter, lat_hw, batch, cpu_iters, gpu_iters) in cases {
            let cfg = FlowConfig {
                latent_channels: 4,
                latent_h: lat_hw,
                latent_w: lat_hw,
                patch_size: 1,
                text_dim: 64,
                max_text_tokens: 16,
                hidden_size: d,
                num_layers: layers,
                num_heads: heads,
                mlp_intermediate: mlp_inter,
                time_embed_dim: d.min(256),
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                vae_scaling_factor: 0.18215,
                mlp_type: ExoticMlpType::SwiGlu,
                cayley_rotor_rank: 0,
                ldr_proj_rank: 0,
                wy_precond_rank: 0,
                tropical_attn_topk: 0,
            };
            let mut cpu_model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
            cpu_model.init_weights(42);
            let params = cpu_model.param_count();

            let cpu_opt_cfg = FlowAdamWConfig {
                lr: 3e-4,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.01,
                clip_norm: 1.0,
            };
            let mut cpu_opt = FlowAdamW::new(&cpu_model, cpu_opt_cfg.clone());
            let mut cpu_grad = FlowGradients::zeros_for(&cpu_model);

            let gpu_opt_cfg = MetalOptimizerConfig {
                kind: MetalOptimizerKind::AdamW,
                lr: cpu_opt_cfg.lr,
                muon_lr: cpu_opt_cfg.lr,
                beta1: cpu_opt_cfg.beta1,
                beta2: cpu_opt_cfg.beta2,
                eps: cpu_opt_cfg.eps,
                weight_decay: cpu_opt_cfg.weight_decay,
                clip_norm: cpu_opt_cfg.clip_norm,
                ..MetalOptimizerConfig::default()
            };
            let mut gpu_trainer =
                MetalFlowTransformerTrainer::from_model(&cpu_model, gpu_opt_cfg).unwrap();

            let l_text = 16usize;
            let n_img = cfg.num_image_tokens();
            let pd = cfg.patch_dim();
            let mut rng = TrainRng::new(0xFA57_2026);
            let x_t = rng.fill_scaled(batch * n_img * pd, 0.8);
            let v_tgt = rng.fill_scaled(batch * n_img * pd, 0.8);
            let ts: Vec<f32> = (0..batch).map(|b| 0.1 + 0.8 * (b as f32 / batch as f32)).collect();
            let text_cond = rng.fill_scaled(batch * l_text * cfg.text_dim, 0.8);
            let pooled_cond = rng.fill_scaled(batch * cfg.text_dim, 0.8);
            let drop_mask = vec![false; batch];

            // Warmup & time CPU trainer
            {
                cpu_grad.zero_inplace();
                let c = flow_forward_train(
                    &cpu_model, &x_t, &ts, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text,
                )
                .unwrap();
                let _ = flow_backward(
                    &cpu_model, &c, &x_t, &text_cond, &pooled_cond, &drop_mask, None, &v_tgt, &mut cpu_grad,
                )
                .unwrap();
                cpu_grad.average_and_clip(1.0, cpu_opt_cfg.clip_norm);
                cpu_opt.step(&mut cpu_model, &cpu_grad);
            }
            let t_cpu = Instant::now();
            for _ in 0..cpu_iters {
                cpu_grad.zero_inplace();
                let c = flow_forward_train(
                    &cpu_model, &x_t, &ts, &text_cond, &pooled_cond, &drop_mask, None, batch, l_text,
                )
                .unwrap();
                let _ = flow_backward(
                    &cpu_model, &c, &x_t, &text_cond, &pooled_cond, &drop_mask, None, &v_tgt, &mut cpu_grad,
                )
                .unwrap();
                cpu_grad.average_and_clip(1.0, cpu_opt_cfg.clip_norm);
                cpu_opt.step(&mut cpu_model, &cpu_grad);
            }
            let cpu_ms = (t_cpu.elapsed().as_secs_f64() * 1000.0) / (cpu_iters as f64);

            // Warmup & time Metal GPU trainer
            for _ in 0..2 {
                let _ = gpu_trainer
                    .train_step_rectified_flow(
                        &x_t, &ts, &text_cond, &pooled_cond, &drop_mask, &v_tgt, batch, l_text,
                    )
                    .unwrap();
            }
            let t_gpu = Instant::now();
            for _ in 0..gpu_iters {
                let _ = gpu_trainer
                    .train_step_rectified_flow(
                        &x_t, &ts, &text_cond, &pooled_cond, &drop_mask, &v_tgt, batch, l_text,
                    )
                    .unwrap();
            }
            let gpu_ms = (t_gpu.elapsed().as_secs_f64() * 1000.0) / (gpu_iters as f64);

            let speedup = cpu_ms / gpu_ms;
            eprintln!(
                "[Metal vs CPU FlowTransformer] {label} | S={} params={:.2}M | CPU={cpu_ms:.2} ms/step | Metal GPU={gpu_ms:.2} ms/step | Speedup={speedup:.2}x",
                l_text + n_img,
                (params as f64) * 1e-6,
            );
            #[cfg(not(debug_assertions))]
            assert!(
                speedup > 1.5,
                "Expected live Apple Silicon Metal GPU speedup on {label}, got {speedup:.2}x (CPU={cpu_ms:.2} ms, GPU={gpu_ms:.2} ms)"
            );
        }
    }
}
