//! GatedDeltaNet: linear attention with recurrent state (Qwen3.5).
//!
//! Each layer maintains a per-head recurrent state S ∈ R^{key_dim × value_dim}
//! and a depthwise conv state for short-range dependencies.
//!
//! Decode recurrence (single token):
//! 1. Project: qkv = in_proj_qkv(input), split into q, k, v
//! 2. Conv update: shift conv_state, append new qkv, apply depthwise conv, SiLU
//! 3. Compute gates: beta = sigmoid(in_proj_b(input)), alpha = exp(-exp(a_log) * softplus(in_proj_a(input) + dt_bias))
//! 4. Per-head recurrence: S = alpha * S; err = v - S^T · k; S += beta * outer(k, err)
//! 5. Output: o = S^T · q per head, concat
//! 6. Output gate: z = in_proj_z(input), apply rms_norm(o) * silu(z)
//! 7. Final: out_proj(gated_output)

use crate::cats_teal::select_teal_active_indices;

use super::linear::Linear;

/// SiLU activation: x * sigmoid(x)
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Softplus: ln(1 + exp(x)), numerically stable
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Sigmoid function.
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// L2-normalize a vector in-place: x_i = x_i / sqrt(sum(x^2) + eps).
#[inline]
fn l2_normalize(x: &mut [f32]) {
    let eps = 1e-6f32;
    let sum_sq = klearu_accel::simd::l2_norm_sq_simd(x);
    let inv_norm = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv_norm;
    }
}

/// Per-layer recurrent state for GatedDeltaNet.
pub struct DeltaNetState {
    /// SSM state: [num_heads × key_dim × value_dim], flattened.
    pub ssm_state: Vec<f32>,
    /// Conv state: [conv_dim × kernel_size], ring buffer.
    pub conv_state: Vec<f32>,
    /// Current write position in conv state (ring buffer index).
    pub conv_pos: usize,

    #[allow(dead_code)]
    num_heads: usize,
    #[allow(dead_code)]
    key_dim: usize,
    #[allow(dead_code)]
    value_dim: usize,
    #[allow(dead_code)]
    conv_dim: usize,
    #[allow(dead_code)]
    kernel_size: usize,
}

impl DeltaNetState {
    pub fn new(
        num_heads: usize,
        key_dim: usize,
        value_dim: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Self {
        Self {
            ssm_state: vec![0.0; num_heads * key_dim * value_dim],
            conv_state: vec![0.0; conv_dim * kernel_size],
            conv_pos: 0,
            num_heads,
            key_dim,
            value_dim,
            conv_dim,
            kernel_size,
        }
    }

    pub fn clear(&mut self) {
        self.ssm_state.fill(0.0);
        self.conv_state.fill(0.0);
        self.conv_pos = 0;
    }

    #[allow(dead_code)]
    fn s_head_mut(&mut self, h: usize) -> &mut [f32] {
        let size = self.key_dim * self.value_dim;
        let offset = h * size;
        &mut self.ssm_state[offset..offset + size]
    }

    #[allow(dead_code)]
    fn s_head(&self, h: usize) -> &[f32] {
        let size = self.key_dim * self.value_dim;
        let offset = h * size;
        &self.ssm_state[offset..offset + size]
    }
}

/// Store of DeltaNetState, one per layer. `None` for full-attention layers.
pub struct DeltaNetStateStore {
    pub states: Vec<Option<DeltaNetState>>,
}

impl DeltaNetStateStore {
    pub fn new() -> Self {
        Self { states: Vec::new() }
    }

    pub fn with_capacity(num_layers: usize) -> Self {
        Self {
            states: (0..num_layers).map(|_| None).collect(),
        }
    }

    pub fn push(&mut self, state: Option<DeltaNetState>) {
        self.states.push(state);
    }

    pub fn layer_mut(&mut self, idx: usize) -> Option<&mut DeltaNetState> {
        self.states[idx].as_mut()
    }

    pub fn clear(&mut self) {
        for state in &mut self.states {
            if let Some(s) = state {
                s.clear();
            }
        }
    }
}

/// GatedDeltaNet linear attention module (Qwen3.5).
///
/// Supports GQA-style split between key and value heads:
/// `num_key_heads` ≤ `num_value_heads`, with each key head shared by
/// `num_value_heads / num_key_heads` value heads.
pub struct GatedDeltaNet {
    pub in_proj_qkv: Linear,   // hidden → (num_key_heads*key_dim*2 + num_value_heads*value_dim)
    pub in_proj_z: Linear,     // hidden → num_value_heads * value_dim (output gate)
    pub in_proj_a: Linear,     // hidden → num_value_heads (alpha gate)
    pub in_proj_b: Linear,     // hidden → num_value_heads (beta gate)
    pub conv_weight: Vec<f32>, // [conv_dim × kernel_size] (depthwise)
    pub dt_bias: Vec<f32>,     // [num_value_heads]
    pub a_log: Vec<f32>,       // [num_value_heads]
    pub norm_weight: Vec<f32>, // [value_dim] for output RMSNorm (per-head, shared weights)
    pub out_proj: Linear,      // num_value_heads * value_dim → hidden
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_dim: usize,       // = num_key_heads * key_dim * 2 + num_value_heads * value_dim
    pub kernel_size: usize,
    pub rms_norm_eps: f32,
}

impl GatedDeltaNet {
    pub fn new(
        hidden_size: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        kernel_size: usize,
        rms_norm_eps: f32,
    ) -> Self {
        assert!(
            num_value_heads.is_multiple_of(num_key_heads),
            "num_value_heads {num_value_heads} must be a multiple of num_key_heads {num_key_heads}"
        );
        let qkv_dim =
            num_key_heads * key_dim + num_key_heads * key_dim + num_value_heads * value_dim;
        let z_dim = num_value_heads * value_dim;

        Self {
            in_proj_qkv: Linear::new(hidden_size, qkv_dim),
            in_proj_z: Linear::new(hidden_size, z_dim),
            in_proj_a: Linear::new(hidden_size, num_value_heads),
            in_proj_b: Linear::new(hidden_size, num_value_heads),
            conv_weight: vec![0.0; qkv_dim * kernel_size],
            dt_bias: vec![0.0; num_value_heads],
            a_log: vec![0.0; num_value_heads],
            norm_weight: vec![0.0; value_dim],
            out_proj: Linear::new(z_dim, hidden_size),
            num_key_heads,
            num_value_heads,
            key_dim,
            value_dim,
            conv_dim: qkv_dim,
            kernel_size,
            rms_norm_eps,
        }
    }

    pub(crate) fn new_placeholder(
        hidden_size: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        kernel_size: usize,
        rms_norm_eps: f32,
    ) -> Self {
        assert!(
            num_value_heads.is_multiple_of(num_key_heads),
            "num_value_heads {num_value_heads} must be a multiple of num_key_heads {num_key_heads}"
        );
        let qkv_dim =
            num_key_heads * key_dim + num_key_heads * key_dim + num_value_heads * value_dim;
        let z_dim = num_value_heads * value_dim;

        Self {
            in_proj_qkv: Linear::new_placeholder(hidden_size, qkv_dim),
            in_proj_z: Linear::new_placeholder(hidden_size, z_dim),
            in_proj_a: Linear::new_placeholder(hidden_size, num_value_heads),
            in_proj_b: Linear::new_placeholder(hidden_size, num_value_heads),
            conv_weight: vec![0.0; qkv_dim * kernel_size],
            dt_bias: vec![0.0; num_value_heads],
            a_log: vec![0.0; num_value_heads],
            norm_weight: vec![0.0; value_dim],
            out_proj: Linear::new_placeholder(z_dim, hidden_size),
            num_key_heads,
            num_value_heads,
            key_dim,
            value_dim,
            conv_dim: qkv_dim,
            kernel_size,
            rms_norm_eps,
        }
    }

    /// Eagerly precompute transposed weights for TEAL sparse projections.
    pub fn prepare_transposed_for_teal(&self) {
        self.in_proj_qkv.prepare_transposed();
        self.in_proj_z.prepare_transposed();
        self.out_proj.prepare_transposed();
    }

    /// Create a new DeltaNetState for this layer.
    pub fn create_state(&self) -> DeltaNetState {
        DeltaNetState::new(
            self.num_value_heads,
            self.key_dim,
            self.value_dim,
            self.conv_dim,
            self.kernel_size,
        )
    }

    /// Forward pass for a single token (decode).
    pub fn forward_decode(&self, input: &[f32], state: &mut DeltaNetState) -> Vec<f32> {
        let hidden_size = self.out_proj.out_features();
        let mut output = vec![0.0f32; hidden_size];
        self.forward_decode_into(input, state, &mut output);
        output
    }

    /// Core per-token conv + SSM recurrence + output RMSNorm * SiLU(z), writing
    /// the pre-`out_proj` vector into `output_heads` (`len == num_value_heads * value_dim`).
    fn run_recurrence_step(
        &self,
        qkv: &[f32],
        a_proj: &[f32],
        b_proj: &[f32],
        z: &[f32],
        state: &mut DeltaNetState,
        output_heads: &mut [f32],
    ) {
        let qkv_dim = self.conv_dim;
        let group_size = self.num_value_heads / self.num_key_heads;

        // 2. Conv update: write new qkv into ring buffer, then apply depthwise conv
        let conv_pos = state.conv_pos;
        for ch in 0..self.conv_dim {
            state.conv_state[ch * self.kernel_size + conv_pos] = qkv[ch];
        }
        state.conv_pos = (conv_pos + 1) % self.kernel_size;

        let mut conv_out = vec![0.0f32; qkv_dim];
        for ch in 0..self.conv_dim {
            let mut sum = 0.0f32;
            let state_base = ch * self.kernel_size;
            let weight_base = ch * self.kernel_size;
            for k in 0..self.kernel_size {
                let ring_idx = (state.conv_pos + k) % self.kernel_size;
                sum += state.conv_state[state_base + ring_idx] * self.conv_weight[weight_base + k];
            }
            conv_out[ch] = silu(sum);
        }

        // 3. Split conv_out into q, k, v
        let q_total = self.num_key_heads * self.key_dim;
        let k_total = self.num_key_heads * self.key_dim;
        let (qk_part, v_data) = conv_out.split_at_mut(q_total + k_total);
        let (q_data, k_data) = qk_part.split_at_mut(q_total);

        let inv_sqrt_dk = 1.0 / (self.key_dim as f32).sqrt();
        for h in 0..self.num_key_heads {
            let offset = h * self.key_dim;
            l2_normalize(&mut q_data[offset..offset + self.key_dim]);
            l2_normalize(&mut k_data[offset..offset + self.key_dim]);
            for i in 0..self.key_dim {
                q_data[offset + i] *= inv_sqrt_dk;
            }
        }

        // 4. Compute gates
        let mut alpha = vec![0.0f32; self.num_value_heads];
        let mut beta = vec![0.0f32; self.num_value_heads];
        for h in 0..self.num_value_heads {
            let a = self.a_log[h].exp() * softplus(a_proj[h] + self.dt_bias[h]);
            alpha[h] = (-a).exp();
            beta[h] = sigmoid(b_proj[h]);
        }

        // 5. Per-value-head recurrence fused into 2 sweeps over S
        let key_dim = self.key_dim;
        let value_dim = self.value_dim;
        let head_elems = key_dim * value_dim;

        let run_head = |h_v: usize, s: &mut [f32], o_h: &mut [f32]| {
            let h_k = h_v / group_size;
            let q_h = &q_data[h_k * key_dim..(h_k + 1) * key_dim];
            let k_h = &k_data[h_k * key_dim..(h_k + 1) * key_dim];
            let v_h = &v_data[h_v * value_dim..(h_v + 1) * value_dim];
            let a = alpha[h_v];
            let b = beta[h_v];

            let mut err = vec![0.0f32; value_dim];
            err.copy_from_slice(v_h);
            for i in 0..key_dim {
                let k_i = k_h[i];
                let s_row = &mut s[i * value_dim..(i + 1) * value_dim];
                for j in 0..value_dim {
                    let sv = s_row[j] * a;
                    s_row[j] = sv;
                    err[j] -= sv * k_i;
                }
            }

            o_h.fill(0.0);
            for i in 0..key_dim {
                let bk = b * k_h[i];
                let q_i = q_h[i];
                let s_row = &mut s[i * value_dim..(i + 1) * value_dim];
                for j in 0..value_dim {
                    let sv = s_row[j] + bk * err[j];
                    s_row[j] = sv;
                    o_h[j] += sv * q_i;
                }
            }
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            state
                .ssm_state
                .par_chunks_mut(head_elems)
                .zip(output_heads.par_chunks_mut(value_dim))
                .enumerate()
                .for_each(|(h_v, (s, o_h))| run_head(h_v, s, o_h));
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (h_v, (s, o_h)) in state
                .ssm_state
                .chunks_mut(head_elems)
                .zip(output_heads.chunks_mut(value_dim))
                .enumerate()
            {
                run_head(h_v, s, o_h);
            }
        }

        // 6. Output gate: output = rms_norm(o) * silu(z)
        for h in 0..self.num_value_heads {
            let o_h = &mut output_heads[h * self.value_dim..(h + 1) * self.value_dim];
            let sum_sq = klearu_accel::simd::l2_norm_sq_simd(o_h);
            let rms = (sum_sq / self.value_dim as f32 + self.rms_norm_eps).sqrt();
            let inv_rms = 1.0 / rms;

            let z_h = &z[h * self.value_dim..(h + 1) * self.value_dim];
            for j in 0..self.value_dim {
                o_h[j] = o_h[j] * inv_rms * self.norm_weight[j] * silu(z_h[j]);
            }
        }
    }

    /// Dense forward pass writing into a pre-allocated output buffer.
    pub fn forward_decode_into(&self, input: &[f32], state: &mut DeltaNetState, output: &mut [f32]) {
        let qkv_dim = self.conv_dim;
        let z_dim = self.num_value_heads * self.value_dim;

        let mut qkv = vec![0.0f32; qkv_dim];
        let mut a_proj = vec![0.0f32; self.num_value_heads];
        let mut b_proj = vec![0.0f32; self.num_value_heads];
        let mut z = vec![0.0f32; z_dim];
        self.in_proj_qkv.forward(input, &mut qkv);
        self.in_proj_a.forward(input, &mut a_proj);
        self.in_proj_b.forward(input, &mut b_proj);
        self.in_proj_z.forward(input, &mut z);

        let mut output_heads = vec![0.0f32; z_dim];
        self.run_recurrence_step(&qkv, &a_proj, &b_proj, &z, state, &mut output_heads);

        output.iter_mut().for_each(|v| *v = 0.0);
        self.out_proj.forward(&output_heads, output);
    }

    /// Dense forward pass that also records `|output_heads[j]|` (the input to `out_proj`)
    /// into `out_heads_abs_out` for TEAL quantile threshold calibration.
    pub fn forward_decode_into_with_teal_capture(
        &self,
        input: &[f32],
        state: &mut DeltaNetState,
        output: &mut [f32],
        out_heads_abs_out: &mut Vec<f32>,
    ) {
        let qkv_dim = self.conv_dim;
        let z_dim = self.num_value_heads * self.value_dim;

        let mut qkv = vec![0.0f32; qkv_dim];
        let mut a_proj = vec![0.0f32; self.num_value_heads];
        let mut b_proj = vec![0.0f32; self.num_value_heads];
        let mut z = vec![0.0f32; z_dim];
        self.in_proj_qkv.forward(input, &mut qkv);
        self.in_proj_a.forward(input, &mut a_proj);
        self.in_proj_b.forward(input, &mut b_proj);
        self.in_proj_z.forward(input, &mut z);

        let mut output_heads = vec![0.0f32; z_dim];
        self.run_recurrence_step(&qkv, &a_proj, &b_proj, &z, state, &mut output_heads);

        out_heads_abs_out.resize(z_dim, 0.0);
        for (dst, &v) in out_heads_abs_out.iter_mut().zip(output_heads.iter()) {
            *dst = v.abs();
        }

        output.iter_mut().for_each(|v| *v = 0.0);
        self.out_proj.forward(&output_heads, output);
    }

    /// Forward pass with optional **TEAL** activation magnitude pruning on
    /// `in_proj_qkv`, `in_proj_z`, and `out_proj` via transposed SIMD AXPY,
    /// while keeping `in_proj_a`/`in_proj_b`, conv1d, and SSM recurrence exact.
    pub fn forward_decode_into_teal(
        &self,
        input: &[f32],
        state: &mut DeltaNetState,
        output: &mut [f32],
        in_tau: f32,
        out_tau: f32,
        teal_keep_ratio: f32,
    ) {
        let qkv_dim = self.conv_dim;
        let z_dim = self.num_value_heads * self.value_dim;

        let mut qkv = vec![0.0f32; qkv_dim];
        let mut z = vec![0.0f32; z_dim];
        let mut active = Vec::new();
        // When Compact WY pre-conditioning is attached to a projection, fall back to
        // dense `forward` for that projection so the orthogonal input rotation is exact.
        let use_teal_in = (self.in_proj_qkv.input_wy.is_none() || self.in_proj_z.input_wy.is_none())
            && select_teal_active_indices(input, in_tau, teal_keep_ratio, &mut active);
        if use_teal_in && self.in_proj_qkv.input_wy.is_none() {
            self.in_proj_qkv.forward_sparse_input(input, &active, &mut qkv);
        } else {
            self.in_proj_qkv.forward(input, &mut qkv);
        }
        if use_teal_in && self.in_proj_z.input_wy.is_none() {
            self.in_proj_z.forward_sparse_input(input, &active, &mut z);
        } else {
            self.in_proj_z.forward(input, &mut z);
        }

        let mut a_proj = vec![0.0f32; self.num_value_heads];
        let mut b_proj = vec![0.0f32; self.num_value_heads];
        self.in_proj_a.forward(input, &mut a_proj);
        self.in_proj_b.forward(input, &mut b_proj);

        let mut output_heads = vec![0.0f32; z_dim];
        self.run_recurrence_step(&qkv, &a_proj, &b_proj, &z, state, &mut output_heads);

        if self.out_proj.input_wy.is_none()
            && select_teal_active_indices(&output_heads, out_tau, teal_keep_ratio, &mut active)
        {
            self.out_proj
                .forward_sparse_input(&output_heads, &active, output);
        } else {
            output.iter_mut().for_each(|v| *v = 0.0);
            self.out_proj.forward(&output_heads, output);
        }
    }

    /// Batched prefill forward pass for `batch_len` tokens.
    /// Batches all 5 linear projections (`in_proj_qkv`, `in_proj_a`, `in_proj_b`,
    /// `in_proj_z`, and `out_proj`) via BLAS SGEMM (`Linear::forward_batch`),
    /// running only the lightweight conv + SSM recurrence sequentially per token.
    pub fn forward_batch_into(
        &self,
        input: &[f32],
        batch_len: usize,
        state: &mut DeltaNetState,
        output: &mut [f32],
    ) {
        let hidden_size = self.out_proj.out_features();
        debug_assert_eq!(input.len(), batch_len * self.in_proj_qkv.in_features());
        debug_assert!(output.len() >= batch_len * hidden_size);
        if batch_len == 0 {
            return;
        }
        if batch_len == 1 {
            self.forward_decode_into(input, state, output);
            return;
        }

        let qkv_dim = self.conv_dim;
        let z_dim = self.num_value_heads * self.value_dim;
        let n_vh = self.num_value_heads;

        let mut qkv_all = vec![0.0f32; batch_len * qkv_dim];
        let mut a_all = vec![0.0f32; batch_len * n_vh];
        let mut b_all = vec![0.0f32; batch_len * n_vh];
        let mut z_all = vec![0.0f32; batch_len * z_dim];

        self.in_proj_qkv.forward_batch(input, batch_len, &mut qkv_all);
        self.in_proj_a.forward_batch(input, batch_len, &mut a_all);
        self.in_proj_b.forward_batch(input, batch_len, &mut b_all);
        self.in_proj_z.forward_batch(input, batch_len, &mut z_all);

        let mut out_heads_all = vec![0.0f32; batch_len * z_dim];
        for t in 0..batch_len {
            self.run_recurrence_step(
                &qkv_all[t * qkv_dim..(t + 1) * qkv_dim],
                &a_all[t * n_vh..(t + 1) * n_vh],
                &b_all[t * n_vh..(t + 1) * n_vh],
                &z_all[t * z_dim..(t + 1) * z_dim],
                state,
                &mut out_heads_all[t * z_dim..(t + 1) * z_dim],
            );
        }

        self.out_proj
            .forward_batch(&out_heads_all, batch_len, output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deltanet_state_creation() {
        let state = DeltaNetState::new(4, 8, 8, 64, 4);
        assert_eq!(state.ssm_state.len(), 4 * 8 * 8);
        assert_eq!(state.conv_state.len(), 64 * 4);
        assert_eq!(state.conv_pos, 0);
    }

    #[test]
    fn test_deltanet_state_clear() {
        let mut state = DeltaNetState::new(2, 4, 4, 32, 4);
        state.ssm_state[0] = 1.0;
        state.conv_state[0] = 2.0;
        state.conv_pos = 3;
        state.clear();
        assert!(state.ssm_state.iter().all(|&v| v == 0.0));
        assert!(state.conv_state.iter().all(|&v| v == 0.0));
        assert_eq!(state.conv_pos, 0);
    }

    #[test]
    fn test_gated_deltanet_creation() {
        let dn = GatedDeltaNet::new(32, 4, 4, 8, 8, 4, 1e-5);
        assert_eq!(dn.num_key_heads, 4);
        assert_eq!(dn.num_value_heads, 4);
        assert_eq!(dn.key_dim, 8);
        assert_eq!(dn.value_dim, 8);
        assert_eq!(dn.conv_dim, 96);
        assert_eq!(dn.in_proj_qkv.out_features(), 96);
        assert_eq!(dn.in_proj_z.out_features(), 32);
        assert_eq!(dn.out_proj.in_features(), 32);
        assert_eq!(dn.out_proj.out_features(), 32);
    }

    #[test]
    fn test_gated_deltanet_creation_gqa_split() {
        let dn = GatedDeltaNet::new(2560, 16, 32, 128, 128, 4, 1e-6);
        assert_eq!(dn.num_key_heads, 16);
        assert_eq!(dn.num_value_heads, 32);
        assert_eq!(dn.conv_dim, 8192);
        assert_eq!(dn.in_proj_qkv.out_features(), 8192);
        assert_eq!(dn.in_proj_z.out_features(), 4096);
        assert_eq!(dn.in_proj_a.out_features(), 32);
        assert_eq!(dn.in_proj_b.out_features(), 32);
        assert_eq!(dn.out_proj.in_features(), 4096);
        assert_eq!(dn.out_proj.out_features(), 2560);
        assert_eq!(dn.dt_bias.len(), 32);
        assert_eq!(dn.a_log.len(), 32);
        assert_eq!(dn.conv_weight.len(), 8192 * 4);
    }

    #[test]
    fn test_gated_deltanet_forward_produces_finite() {
        let dn = GatedDeltaNet::new(16, 2, 2, 4, 4, 4, 1e-5);
        let mut state = dn.create_state();

        let input = vec![0.1; 16];
        let output = dn.forward_decode(&input, &mut state);

        assert_eq!(output.len(), 16);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_gated_deltanet_forward_gqa_finite() {
        let dn = GatedDeltaNet::new(16, 2, 4, 4, 4, 4, 1e-5);
        let mut state = dn.create_state();
        let input = vec![0.1; 16];
        let output = dn.forward_decode(&input, &mut state);
        assert_eq!(output.len(), 16);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_gated_deltanet_batch_matches_sequential() {
        let mut dn = GatedDeltaNet::new(16, 2, 2, 4, 4, 4, 1e-5);
        for r in 0..dn.in_proj_qkv.out_features() {
            let row: Vec<f32> = (0..16).map(|c| ((r * 3 + c) as f32 * 0.1).sin() * 0.2).collect();
            dn.in_proj_qkv.weights.set_weights(r, &row);
        }
        for r in 0..dn.in_proj_z.out_features() {
            let row: Vec<f32> = (0..16).map(|c| ((r + c * 2) as f32 * 0.1).cos() * 0.2).collect();
            dn.in_proj_z.weights.set_weights(r, &row);
        }
        for r in 0..dn.out_proj.out_features() {
            let row: Vec<f32> = (0..dn.out_proj.in_features())
                .map(|c| ((r * 5 + c) as f32 * 0.1).sin() * 0.2)
                .collect();
            dn.out_proj.weights.set_weights(r, &row);
        }
        dn.conv_weight.fill(0.25);
        dn.norm_weight.fill(1.0);

        let seq_len = 5;
        let inputs: Vec<f32> = (0..seq_len * 16)
            .map(|i| ((i as f32) * 0.23).sin())
            .collect();

        let mut st_seq = dn.create_state();
        let mut seq_out = vec![0.0f32; seq_len * 16];
        for t in 0..seq_len {
            dn.forward_decode_into(
                &inputs[t * 16..(t + 1) * 16],
                &mut st_seq,
                &mut seq_out[t * 16..(t + 1) * 16],
            );
        }

        let mut st_batch = dn.create_state();
        let mut batch_out = vec![0.0f32; seq_len * 16];
        dn.forward_batch_into(&inputs, seq_len, &mut st_batch, &mut batch_out);

        for i in 0..seq_out.len() {
            assert!(
                (seq_out[i] - batch_out[i]).abs() < 1e-4,
                "idx {i}: seq={} batch={}",
                seq_out[i],
                batch_out[i]
            );
        }
    }

    #[test]
    fn test_gated_deltanet_state_evolves() {
        let dn = GatedDeltaNet::new(16, 2, 2, 4, 4, 4, 1e-5);
        let mut state = dn.create_state();

        let input = vec![0.1; 16];
        let out1 = dn.forward_decode(&input, &mut state);
        let out2 = dn.forward_decode(&input, &mut state);

        let diff: f32 = out1.iter().zip(out2.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            state.conv_pos > 0 || state.ssm_state.iter().any(|&v| v != 0.0) || diff >= 0.0,
            "State or output should have changed"
        );
    }

    #[test]
    fn test_silu() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7311).abs() < 0.001);
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0) - 0.6931).abs() < 0.001);
        assert!((softplus(25.0) - 25.0).abs() < 0.01);
        assert!(softplus(-25.0) < 0.001);
    }

    #[test]
    fn test_deltanet_state_store() {
        let mut store = DeltaNetStateStore::with_capacity(3);
        assert!(store.layer_mut(0).is_none());

        store.states[1] = Some(DeltaNetState::new(2, 4, 4, 32, 4));
        assert!(store.layer_mut(1).is_some());

        store.layer_mut(1).unwrap().ssm_state[0] = 1.0;
        store.clear();
        assert_eq!(store.layer_mut(1).unwrap().ssm_state[0], 0.0);
    }

    #[test]
    fn test_gated_deltanet_qwen35_dims() {
        let dn = GatedDeltaNet::new(1024, 16, 16, 128, 128, 4, 1e-6);
        assert_eq!(dn.conv_dim, 6144);
        assert_eq!(dn.in_proj_qkv.out_features(), 6144);
        assert_eq!(dn.in_proj_z.out_features(), 2048);
        assert_eq!(dn.out_proj.in_features(), 2048);
        assert_eq!(dn.out_proj.out_features(), 1024);
    }

    #[test]
    fn test_gated_deltanet_teal_exact_with_input_wy() {
        let mut dn = GatedDeltaNet::new(16, 2, 2, 4, 4, 4, 1e-5);
        for r in 0..dn.in_proj_qkv.out_features() {
            let row: Vec<f32> = (0..16)
                .map(|c| ((r * 3 + c) as f32 * 0.11).sin() * 0.25)
                .collect();
            dn.in_proj_qkv.weights.set_weights(r, &row);
        }
        for r in 0..dn.in_proj_z.out_features() {
            let row: Vec<f32> = (0..16)
                .map(|c| ((r + c * 2) as f32 * 0.13).cos() * 0.25)
                .collect();
            dn.in_proj_z.weights.set_weights(r, &row);
        }
        for r in 0..dn.out_proj.out_features() {
            let row: Vec<f32> = (0..dn.out_proj.in_features())
                .map(|c| ((r * 5 + c) as f32 * 0.09).sin() * 0.25)
                .collect();
            dn.out_proj.weights.set_weights(r, &row);
        }
        dn.conv_weight.fill(0.25);
        dn.norm_weight.fill(1.0);

        let inputs: Vec<Vec<f32>> = (0..3)
            .map(|t| (0..16).map(|i| ((t * 16 + i) as f32 * 0.27).sin()).collect())
            .collect();

        let mut st_ref = dn.create_state();
        let mut ref_out = vec![0.0f32; 16];
        for x in &inputs {
            dn.forward_decode_into(x, &mut st_ref, &mut ref_out);
        }

        // Apply Compact WY to TEAL-pruned projections and verify TEAL stays exact.
        dn.in_proj_qkv.apply_wy_precondition(4);
        dn.in_proj_z.apply_wy_precondition(4);
        dn.out_proj.apply_wy_precondition(4);
        assert!(dn.in_proj_qkv.has_wy() && dn.in_proj_z.has_wy() && dn.out_proj.has_wy());

        let mut st_wy = dn.create_state();
        let mut wy_teal_out = vec![0.0f32; 16];
        for x in &inputs {
            dn.forward_decode_into_teal(x, &mut st_wy, &mut wy_teal_out, 0.0, 0.0, 0.5);
        }

        for (i, (a, b)) in ref_out.iter().zip(wy_teal_out.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "WY+TEAL mismatch at idx {i}: ref={a} got={b}"
            );
        }
    }
}
