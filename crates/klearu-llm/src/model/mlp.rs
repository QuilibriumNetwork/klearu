use klearu_accel::e8::{E8Bits, HadamardMode};

use super::linear::Linear;

/// Gate activation family used by [`Mlp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlpActivation {
    /// Standard SwiGLU: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    #[default]
    SwiGlu,
    /// Pure distilled Bilinear MLP: `down_proj(gate_proj(x) * up_proj(x))` (zero SiLU,
    /// supports exact 3rd-order interaction tensor eigendecomposition and compact width).
    Bilinear,
}

/// Gated MLP supporting standard SwiGLU and distilled Bilinear modes.
pub struct Mlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub activation: MlpActivation,
    intermediate_size: usize,
}

impl Mlp {
    pub fn new(hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            gate_proj: Linear::new(hidden_size, intermediate_size),
            up_proj: Linear::new(hidden_size, intermediate_size),
            down_proj: Linear::new(intermediate_size, hidden_size),
            activation: MlpActivation::SwiGlu,
            intermediate_size,
        }
    }

    pub(crate) fn new_placeholder(hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            gate_proj: Linear::new_placeholder(hidden_size, intermediate_size),
            up_proj: Linear::new_placeholder(hidden_size, intermediate_size),
            down_proj: Linear::new_placeholder(intermediate_size, hidden_size),
            activation: MlpActivation::SwiGlu,
            intermediate_size,
        }
    }

    #[inline]
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    #[inline]
    pub fn is_bilinear(&self) -> bool {
        self.activation == MlpActivation::Bilinear
    }

    #[inline]
    fn gate_act(&self, g: f32) -> f32 {
        match self.activation {
            MlpActivation::SwiGlu => silu(g),
            MlpActivation::Bilinear => g,
        }
    }

    /// Replace this MLP's projections with a distilled compact Bilinear MLP
    /// (`gate_proj [I_b, H]`, `up_proj [I_b, H]`, `down_proj [H, I_b]`),
    /// switching activation to [`MlpActivation::Bilinear`] and updating `intermediate_size`.
    pub fn replace_with_bilinear(&mut self, gate_proj: Linear, up_proj: Linear, down_proj: Linear) {
        let new_inter = gate_proj.out_features();
        assert_eq!(up_proj.out_features(), new_inter);
        assert_eq!(down_proj.in_features(), new_inter);
        assert_eq!(gate_proj.in_features(), up_proj.in_features());
        assert_eq!(gate_proj.in_features(), down_proj.out_features());
        self.gate_proj = gate_proj;
        self.up_proj = up_proj;
        self.down_proj = down_proj;
        self.intermediate_size = new_inter;
        self.activation = MlpActivation::Bilinear;
    }

    /// Apply Compact WY orthogonal outlier pre-conditioning (`W' = W Q`) in-place
    /// to all three MLP projections (`gate_proj`, `up_proj`, `down_proj`).
    pub fn apply_wy_precondition(&mut self, rank: usize) {
        if rank == 0 {
            return;
        }
        self.gate_proj.apply_wy_precondition(rank);
        self.up_proj.apply_wy_precondition(rank);
        self.down_proj.apply_wy_precondition(rank);
    }

    /// Quantize all three MLP projections in-place to Hadamard + $E_8$ lattice storage,
    /// optionally applying rank-`wy_rank` Compact WY outlier pre-conditioning first.
    ///
    /// Uses `HadamardMode::Right` for `gate_proj`/`up_proj` (leaving output rows unmixed
    /// for CATS `up_proj.forward_sparse`) and `HadamardMode::Left` for `down_proj` (leaving
    /// input columns unmixed for CATS `down_proj.forward_axpy_sparse`).
    pub fn quantize_to_e8_with_wy(&mut self, bits: E8Bits, wy_rank: usize) {
        self.gate_proj
            .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
        self.up_proj
            .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
        self.down_proj
            .quantize_to_e8_with_wy(bits, HadamardMode::Left, wy_rank);
    }

    /// Quantize all three MLP projections in-place to Hadamard + $E_8$ lattice storage.
    ///
    /// Uses `HadamardMode::Right` for `gate_proj`/`up_proj` (leaving output rows unmixed
    /// for CATS `up_proj.forward_sparse`) and `HadamardMode::Left` for `down_proj` (leaving
    /// input columns unmixed for CATS `down_proj.forward_axpy_sparse`).
    pub fn quantize_to_e8(&mut self, bits: E8Bits) {
        self.quantize_to_e8_with_wy(bits, 0);
    }

    /// Quantize all three MLP projections in-place to Hadamard + zero-LUT Leech $\Lambda_{24}$
    /// lattice storage, optionally applying rank-`wy_rank` Compact WY outlier pre-conditioning first.
    pub fn quantize_to_leech_with_wy(
        &mut self,
        bits: klearu_accel::leech::LeechBits,
        wy_rank: usize,
    ) {
        self.gate_proj
            .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
        self.up_proj
            .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
        self.down_proj
            .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
    }

    /// Quantize all three MLP projections in-place to Hadamard + zero-LUT Leech $\Lambda_{24}$
    /// lattice storage (`1.667 bpw` / `9.6×` smaller than BF16, or `2.667 bpw` / `6.0×` smaller).
    pub fn quantize_to_leech(&mut self, bits: klearu_accel::leech::LeechBits) {
        self.quantize_to_leech_with_wy(bits, 0);
    }

    /// Eagerly precompute transposed `down_proj` and column L2 norms for CATS / sparse MLP.
    pub fn prepare_transposed(&self) {
        self.down_proj.prepare_transposed();
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let hidden_size = self.down_proj.out_features();
        let mut output = vec![0.0f32; hidden_size];
        let mut gate = vec![0.0f32; self.intermediate_size];
        let mut up = vec![0.0f32; self.intermediate_size];
        self.forward_into(input, &mut output, &mut gate, &mut up);
        output
    }

    /// Forward pass writing into pre-allocated buffers.
    /// `gate_buf` and `up_buf` must each be >= `intermediate_size`.
    pub fn forward_into(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
    ) {
        self.gate_proj.forward(input, gate_buf);
        self.up_proj.forward(input, up_buf);

        // Gate activation * up
        match self.activation {
            MlpActivation::SwiGlu => {
                for (g, u) in gate_buf
                    .iter_mut()
                    .zip(up_buf.iter())
                    .take(self.intermediate_size)
                {
                    *g = silu(*g) * u;
                }
            }
            MlpActivation::Bilinear => {
                for (g, u) in gate_buf
                    .iter_mut()
                    .zip(up_buf.iter())
                    .take(self.intermediate_size)
                {
                    *g *= u;
                }
            }
        }

        // Down projection
        output.iter_mut().for_each(|v| *v = 0.0);
        self.down_proj
            .forward(&gate_buf[..self.intermediate_size], output);
    }

    /// Batched prefill forward pass for `batch_len` tokens using BLAS SGEMM.
    /// `input` and `output` have shape `[batch_len, hidden_size]`.
    pub fn forward_batch_into(&self, input: &[f32], batch_len: usize, output: &mut [f32]) {
        if batch_len == 0 {
            return;
        }
        let inter = self.intermediate_size;
        if batch_len == 1 {
            let mut gate = vec![0.0f32; inter];
            let mut up = vec![0.0f32; inter];
            self.forward_into(input, output, &mut gate, &mut up);
            return;
        }

        let mut gate_all = vec![0.0f32; batch_len * inter];
        let mut up_all = vec![0.0f32; batch_len * inter];
        self.gate_proj.forward_batch(input, batch_len, &mut gate_all);
        self.up_proj.forward_batch(input, batch_len, &mut up_all);

        match self.activation {
            MlpActivation::SwiGlu => {
                for (g, &u) in gate_all.iter_mut().zip(up_all.iter()) {
                    *g = silu(*g) * u;
                }
            }
            MlpActivation::Bilinear => {
                for (g, &u) in gate_all.iter_mut().zip(up_all.iter()) {
                    *g *= u;
                }
            }
        }

        self.down_proj.forward_batch(&gate_all, batch_len, output);
    }

    /// Predictor-free **CATS** (Contextually Aware Thresholding for Sparsity) forward pass
    /// with a static per-layer threshold `tau`:
    ///
    /// 1. Compute `gate = gate_proj(x)` densely (1/3 of MLP).
    /// 2. Select active neurons where `|silu(gate_i)| * ||W_down[:, i]||_2 > tau`
    ///    (at `tau <= 0.0`, keeps all neurons with zero error vs dense).
    /// 3. Execute ONLY `up_proj[active]` and `down_proj_T[active]` via contiguous SIMD AXPY!
    ///
    /// Returns the number of active neurons executed.
    pub fn forward_cats_threshold_into(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        active_buf: &mut Vec<usize>,
        vals_buf: &mut Vec<f32>,
        threshold: f32,
    ) -> usize {
        let inter = self.intermediate_size;
        let hidden_size = self.down_proj.out_features();
        debug_assert!(gate_buf.len() >= inter);
        debug_assert!(output.len() >= hidden_size);

        self.gate_proj.forward(input, gate_buf);
        let down_norms = self.down_proj.col_l2_norms();

        active_buf.clear();
        if threshold <= 0.0 {
            for i in 0..inter {
                gate_buf[i] = self.gate_act(gate_buf[i]);
                active_buf.push(i);
            }
        } else {
            for i in 0..inter {
                let sg = self.gate_act(gate_buf[i]);
                gate_buf[i] = sg;
                if sg.abs() * down_norms[i] > threshold {
                    active_buf.push(i);
                }
            }
        }

        let k = active_buf.len();
        if k == 0 {
            output[..hidden_size].fill(0.0);
            return 0;
        }

        vals_buf.resize(k, 0.0);
        self.up_proj.forward_sparse(input, active_buf, vals_buf);
        for (v, &idx) in vals_buf.iter_mut().zip(active_buf.iter()) {
            *v *= gate_buf[idx];
        }

        self.down_proj
            .forward_axpy_sparse(active_buf, vals_buf, output);
        k
    }

    /// Predictor-free **CATS** dynamic top-`k` forward pass (used when no calibrated
    /// threshold `tau_l` is loaded). Ranks neurons by `|silu(gate_i)| * ||W_down[:, i]||_2`
    /// and executes only the top `ceil(keep_ratio * intermediate_size)` neurons through
    /// `up_proj` and transposed SIMD-AXPY `down_proj`.
    ///
    /// Returns the number of active neurons executed.
    pub fn forward_cats_top_k_into(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        active_buf: &mut Vec<usize>,
        vals_buf: &mut Vec<f32>,
        keep_ratio: f32,
    ) -> usize {
        let inter = self.intermediate_size;
        let hidden_size = self.down_proj.out_features();
        let keep_ratio = keep_ratio.clamp(0.0, 1.0);

        if keep_ratio >= 1.0 {
            return self.forward_cats_threshold_into(
                input, output, gate_buf, active_buf, vals_buf, 0.0,
            );
        }

        let k = ((inter as f32) * keep_ratio).ceil() as usize;
        if k == 0 {
            output[..hidden_size].fill(0.0);
            return 0;
        }
        if k >= inter {
            return self.forward_cats_threshold_into(
                input, output, gate_buf, active_buf, vals_buf, 0.0,
            );
        }

        self.gate_proj.forward(input, gate_buf);
        let down_norms = self.down_proj.col_l2_norms();
        let has_norms = down_norms.iter().any(|&v| v > 0.0);

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(inter);
        for i in 0..inter {
            let sg = self.gate_act(gate_buf[i]);
            gate_buf[i] = sg;
            let s = if has_norms {
                sg.abs() * down_norms[i]
            } else {
                sg.abs()
            };
            scored.push((i, s));
        }

        scored.select_nth_unstable_by(k, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(k);

        active_buf.clear();
        active_buf.extend(scored.into_iter().map(|(i, _)| i));
        active_buf.sort_unstable();

        vals_buf.resize(k, 0.0);
        self.up_proj.forward_sparse(input, active_buf, vals_buf);
        for (v, &idx) in vals_buf.iter_mut().zip(active_buf.iter()) {
            *v *= gate_buf[idx];
        }

        self.down_proj
            .forward_axpy_sparse(active_buf, vals_buf, output);
        k
    }

    /// Forward pass that also records the per-neuron importance score:
    /// `|silu(gate[i]) * up[i]| * ||W_down[:, i]||_2` (falling back to unweighted
    /// `|silu(gate[i]) * up[i]|` if `down_proj` is all-zero in a synthetic test).
    /// Used by DejaVu sparsity calibration to measure true residual-stream contribution.
    pub fn forward_into_with_neuron_acts(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        neuron_acts_out: &mut [f32],
    ) {
        self.gate_proj.forward(input, gate_buf);
        self.up_proj.forward(input, up_buf);

        let down_norms = self.down_proj.col_l2_norms();
        let has_norms = down_norms.iter().any(|&v| v > 0.0);

        for i in 0..self.intermediate_size {
            let act = self.gate_act(gate_buf[i]) * up_buf[i];
            gate_buf[i] = act;
            neuron_acts_out[i] = if has_norms {
                act.abs() * down_norms[i]
            } else {
                act.abs()
            };
        }

        output.iter_mut().for_each(|v| *v = 0.0);
        self.down_proj
            .forward(&gate_buf[..self.intermediate_size], output);
    }

    /// Dense forward pass that also records CATS gate-importance scores
    /// `|silu(gate[i])| * ||W_down[:, i]||_2` for fast quantile threshold calibration.
    pub fn forward_into_with_cats_scores(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        cats_scores_out: &mut [f32],
    ) {
        self.gate_proj.forward(input, gate_buf);
        self.up_proj.forward(input, up_buf);

        let down_norms = self.down_proj.col_l2_norms();
        for i in 0..self.intermediate_size {
            let sg = self.gate_act(gate_buf[i]);
            cats_scores_out[i] = sg.abs() * down_norms[i];
            gate_buf[i] = sg * up_buf[i];
        }

        output.iter_mut().for_each(|v| *v = 0.0);
        self.down_proj
            .forward(&gate_buf[..self.intermediate_size], output);
    }

    /// Forward pass that additionally copies the pre-SiLU gate projection
    /// (i.e. `gate_proj(input)`) into `gate_preact_out` before the in-place
    /// SiLU multiply overwrites it.
    pub fn forward_into_capture_gate(
        &self,
        input: &[f32],
        output: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        gate_preact_out: &mut [f32],
    ) {
        self.gate_proj.forward(input, gate_buf);
        self.up_proj.forward(input, up_buf);

        gate_preact_out[..self.intermediate_size]
            .copy_from_slice(&gate_buf[..self.intermediate_size]);

        for (g, u) in gate_buf
            .iter_mut()
            .zip(up_buf.iter())
            .take(self.intermediate_size)
        {
            *g = silu(*g) * u;
        }

        output.iter_mut().for_each(|v| *v = 0.0);
        self.down_proj
            .forward(&gate_buf[..self.intermediate_size], output);
    }
}

/// SiLU (Sigmoid Linear Unit): `x * sigmoid(x)`
#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_silu_known_values() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7311).abs() < 0.001);
        assert!((silu(-1.0) - (-0.2689)).abs() < 0.001);
    }

    #[test]
    fn test_mlp_output_shape() {
        let mlp = Mlp::new(8, 16);
        let input = vec![0.1; 8];
        let output = mlp.forward(&input);
        assert_eq!(output.len(), 8);
    }

    #[test]
    fn test_mlp_output_finite() {
        let mlp = Mlp::new(8, 16);
        let input = vec![1.0; 8];
        let output = mlp.forward(&input);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_cats_threshold_zero_exact_and_weighted_cosine() {
        let (hidden, inter) = (16, 64);
        let mut mlp = Mlp::new(hidden, inter);

        // Give neurons varying gate projections and down_proj column norms:
        // neurons 0..16 have large gate AND large down_proj norm; rest are tiny.
        for i in 0..inter {
            let scale = if i < 16 { 1.0 } else { 0.02 };
            let g_row: Vec<f32> = (0..hidden)
                .map(|j| ((i * 7 + j * 3) as f32 * 0.13).sin() * scale)
                .collect();
            let u_row: Vec<f32> = (0..hidden)
                .map(|j| ((i * 5 + j * 11) as f32 * 0.17).cos() * 0.5)
                .collect();
            mlp.gate_proj.weights.set_weights(i, &g_row);
            mlp.up_proj.weights.set_weights(i, &u_row);
        }
        for r in 0..hidden {
            let d_row: Vec<f32> = (0..inter)
                .map(|c| {
                    let col_scale = if c < 16 { 1.0 } else { 0.05 };
                    ((r * 13 + c * 7) as f32 * 0.11).sin() * col_scale
                })
                .collect();
            mlp.down_proj.weights.set_weights(r, &d_row);
        }

        let input: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.31).cos()).collect();
        let dense = mlp.forward(&input);

        let mut gate_buf = vec![0.0f32; inter];
        let mut active_buf = Vec::new();
        let mut vals_buf = Vec::new();

        // tau = 0.0 must match dense with ~0 error
        let mut out_zero = vec![0.0f32; hidden];
        let kept0 = mlp.forward_cats_threshold_into(
            &input,
            &mut out_zero,
            &mut gate_buf,
            &mut active_buf,
            &mut vals_buf,
            0.0,
        );
        assert_eq!(kept0, inter);
        for (a, b) in dense.iter().zip(out_zero.iter()) {
            assert!((a - b).abs() < 1e-4, "tau=0 mismatch: dense={a} cats={b}");
        }

        // Dynamic top-k at 30% keep ratio should achieve > 0.999 cosine similarity
        let mut out_sparse = vec![0.0f32; hidden];
        let kept = mlp.forward_cats_top_k_into(
            &input,
            &mut out_sparse,
            &mut gate_buf,
            &mut active_buf,
            &mut vals_buf,
            0.30,
        );
        assert!(kept < inter / 2);
        let cos = crate::similarity::cosine_similarity(&dense, &out_sparse).unwrap();
        assert!(cos > 0.999, "CATS cosine similarity too low: {cos}");
    }

    #[test]
    fn test_mlp_batch_matches_single() {
        let (hidden, inter, seq) = (12, 24, 9);
        let mut mlp = Mlp::new(hidden, inter);
        for i in 0..inter {
            let g: Vec<f32> = (0..hidden).map(|j| ((i + j * 3) as f32 * 0.1).sin()).collect();
            let u: Vec<f32> = (0..hidden).map(|j| ((i * 2 + j) as f32 * 0.1).cos()).collect();
            mlp.gate_proj.weights.set_weights(i, &g);
            mlp.up_proj.weights.set_weights(i, &u);
        }
        for r in 0..hidden {
            let d: Vec<f32> = (0..inter).map(|c| ((r * 3 + c) as f32 * 0.1).sin()).collect();
            mlp.down_proj.weights.set_weights(r, &d);
        }

        let x: Vec<f32> = (0..seq * hidden).map(|i| ((i as f32) * 0.19).sin()).collect();
        let mut batch_out = vec![0.0f32; seq * hidden];
        mlp.forward_batch_into(&x, seq, &mut batch_out);

        for s in 0..seq {
            let single = mlp.forward(&x[s * hidden..(s + 1) * hidden]);
            for h in 0..hidden {
                assert!(
                    (batch_out[s * hidden + h] - single[h]).abs() < 1e-4,
                    "s={s} h={h}: batch={} single={}",
                    batch_out[s * hidden + h],
                    single[h]
                );
            }
        }
    }
}
