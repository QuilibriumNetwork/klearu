//! Non-normal Real-Schur triangular State-Space Models (SSMs) & pseudospectra.
//!
//! Following Trefethen & Embree (2005), *Spectra and Pseudospectra*, standard
//! diagonal/normal SSMs (S4D, Mamba) obey `||A^k||_2 = rho(A)^k <= 1` monotonically
//! and cannot amplify or delay working-memory signals across a programmable horizon.
//!
//! This module parameterizes a strictly stable (`max_i |lambda_i| < 1`) **non-normal
//! banded Real-Schur transition matrix** `A ∈ R^{d × d}`:
//! - Block-diagonal `2 × 2` damped rotation blocks
//!   `R_k = r_k [[cos θ_k, -sin θ_k], [sin θ_k, cos θ_k]]` with `r_k = sigmoid(α_k) ∈ (0, 1)`,
//! - Strictly block-upper-triangular banded couplings `U_{i, i+b}` for `b ∈ 1..=B`
//!   (connecting strictly later Schur blocks `floor(j / 2) > floor(i / 2)` so the
//!   eigenvalues of `A` are identically `{r_k e^{±i θ_k}}` for ALL coupling weights `U`!).
//!
//! Provides fast `O(T d B)` forward recurrence, exact analytical BPTT backward pass,
//! transient amplification peak `max_{k >= 0} ||A^k||_2`, and the discrete-time
//! Kreiss resolvent lower bound `sup_{|z| > 1} (|z| - 1) ||(z I - A)^{-1}||_2`.

use crate::blas::{sgemm_nn, sgemm_nt, sgemm_tn};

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
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// True iff entry `(i, j)` lies strictly above the `2 × 2` Real-Schur diagonal blocks.
///
/// Enforcing this sparsity pattern guarantees `A` is block upper triangular, so its
/// spectrum is **identically** `{r_k e^{±i θ_k}}` regardless of the magnitude of `U`.
#[inline]
pub fn is_strictly_block_upper(i: usize, j: usize, d_state: usize) -> bool {
    j < d_state && (j / 2) > (i / 2)
}

/// Deterministic SplitMix64 PRNG (zero external runtime dependencies).
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0)`.
    fn next_sym(&mut self) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        (2.0 * u - 1.0) as f32
    }
}

/// Hyperparameters for [`SchurSsmLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchurSsmConfig {
    /// Input / output feature dimension.
    pub d_model: usize,
    /// Latent recurrent state dimension `d`.
    pub d_state: usize,
    /// Upper-triangular coupling band width `B` (`b ∈ 1..=B`).
    pub band_width: usize,
    /// Deterministic initialization seed.
    pub seed: u64,
}

/// Parameter gradients returned by [`SchurSsmLayer::backward`].
#[derive(Debug, Clone)]
pub struct SchurSsmGrads {
    pub d_alpha: Vec<f32>,
    pub d_theta: Vec<f32>,
    pub d_u_band: Vec<f32>,
    pub d_b_proj: Vec<f32>,
    pub d_c_proj: Vec<f32>,
    pub d_d_skip: Vec<f32>,
}

/// Non-normal banded Real-Schur State-Space Model layer:
///
/// ```text
/// h_t = A h_{t-1} + B_proj x_t,   h_{-1} = 0
/// y_t = C_proj h_t + D_skip ⊙ x_t
/// ```
///
/// where `A = diag(R_0, R_1, ...) + U` is strictly block-upper-triangular Real-Schur.
#[derive(Debug, Clone)]
pub struct SchurSsmLayer {
    pub config: SchurSsmConfig,
    /// Radial logits `alpha_k` (`len = (d_state + 1) / 2`), with `r_k = sigmoid(alpha_k) ∈ (0, 1)`.
    pub alpha: Vec<f32>,
    /// Rotation angles `theta_k` (`len = d_state / 2`) for each `2 × 2` Schur block `R_k`.
    pub theta: Vec<f32>,
    /// Banded strictly upper-triangular couplings `[d_state, band_width]` where
    /// `u_band[i * band_width + (b - 1)]` is `U_{i, i + b}` (zero unless `is_strictly_block_upper`).
    pub u_band: Vec<f32>,
    /// Input-to-state projection `[d_state, d_model]`.
    pub b_proj: Vec<f32>,
    /// State-to-output projection `[d_model, d_state]`.
    pub c_proj: Vec<f32>,
    /// Direct residual skip connection `[d_model]`.
    pub d_skip: Vec<f32>,
}

impl SchurSsmLayer {
    /// Construct a deterministically initialized strictly stable non-normal Schur SSM layer.
    pub fn new(config: SchurSsmConfig) -> Self {
        assert!(config.d_model > 0, "d_model must be > 0");
        assert!(config.d_state > 0, "d_state must be > 0");
        let mut rng = SplitMix64::new(config.seed);

        let n_blocks = config.d_state.div_ceil(2);
        let n_rot = config.d_state / 2;

        // Initialize radii in ~(0.73, 0.90) so alpha ∈ [1.0, 2.2].
        let alpha: Vec<f32> = (0..n_blocks)
            .map(|k| 1.2 + 0.8 * (k as f32 / n_blocks.max(1) as f32))
            .collect();
        // Spread eigen-frequencies evenly over (0, pi).
        let theta: Vec<f32> = (0..n_rot)
            .map(|k| {
                let frac = (k as f32 + 0.5) / (n_rot.max(1) as f32);
                frac * std::f32::consts::PI * 0.85
            })
            .collect();

        let bw = config.band_width;
        let mut u_band = vec![0.0_f32; config.d_state * bw];
        let u_scale = 0.35 / (bw.max(1) as f32).sqrt();
        for i in 0..config.d_state {
            for b in 1..=bw {
                let j = i + b;
                if is_strictly_block_upper(i, j, config.d_state) {
                    u_band[i * bw + (b - 1)] = rng.next_sym() * u_scale;
                }
            }
        }

        let b_scale = (1.0 / config.d_model as f32).sqrt();
        let c_scale = (1.0 / config.d_state as f32).sqrt();
        let b_proj: Vec<f32> = (0..config.d_state * config.d_model)
            .map(|_| rng.next_sym() * b_scale)
            .collect();
        let c_proj: Vec<f32> = (0..config.d_model * config.d_state)
            .map(|_| rng.next_sym() * c_scale)
            .collect();
        let d_skip = vec![1.0_f32; config.d_model];

        Self {
            config,
            alpha,
            theta,
            u_band,
            b_proj,
            c_proj,
            d_skip,
        }
    }

    /// Exact spectral radius `rho(A) = max_k |lambda_k| = max_k sigmoid(alpha_k) < 1`.
    pub fn spectral_radius(&self) -> f64 {
        self.alpha
            .iter()
            .map(|&a| sigmoid_f64(a as f64))
            .fold(0.0_f64, f64::max)
    }

    /// Materialize the dense Real-Schur transition matrix `A ∈ R^{d_state × d_state}` in `f64`.
    pub fn dense_transition_matrix(&self) -> Vec<f64> {
        let d = self.config.d_state;
        let bw = self.config.band_width;
        let mut a = vec![0.0_f64; d * d];
        let n_rot = d / 2;

        for k in 0..n_rot {
            let r = sigmoid_f64(self.alpha[k] as f64);
            let (s, c) = (self.theta[k] as f64).sin_cos();
            let i0 = 2 * k;
            let i1 = i0 + 1;
            a[i0 * d + i0] = r * c;
            a[i0 * d + i1] = -r * s;
            a[i1 * d + i0] = r * s;
            a[i1 * d + i1] = r * c;
        }
        if d % 2 == 1 {
            let last = d - 1;
            a[last * d + last] = sigmoid_f64(self.alpha[n_rot] as f64);
        }

        for i in 0..d {
            for b in 1..=bw {
                let j = i + b;
                if is_strictly_block_upper(i, j, d) {
                    a[i * d + j] = self.u_band[i * bw + (b - 1)] as f64;
                }
            }
        }
        a
    }

    /// Internal recurrence computing all latent states `H[seq_len, d_state]` in `O(T d B)`.
    fn run_recurrence(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let dm = self.config.d_model;
        let ds = self.config.d_state;
        let bw = self.config.band_width;
        assert_eq!(x.len(), seq_len * dm, "x must have length seq_len * d_model");
        if seq_len == 0 {
            return Vec::new();
        }

        // Precompute input drive U_in[t, :] = B_proj @ x_t via BLAS SGEMM.
        let mut h = vec![0.0_f32; seq_len * ds];
        sgemm_nt(seq_len, ds, dm, 1.0, x, dm, &self.b_proj, dm, 0.0, &mut h, ds);

        // Precompute block rotation entries once across the sequence.
        let n_rot = ds / 2;
        let mut rc = Vec::with_capacity(n_rot);
        let mut rs = Vec::with_capacity(n_rot);
        for k in 0..n_rot {
            let r = sigmoid_f32(self.alpha[k]);
            let (s, c) = self.theta[k].sin_cos();
            rc.push(r * c);
            rs.push(r * s);
        }
        let r_odd = if ds % 2 == 1 {
            sigmoid_f32(self.alpha[n_rot])
        } else {
            0.0
        };

        for t in 1..seq_len {
            let (prev_all, curr_all) = h.split_at_mut(t * ds);
            let h_prev = &prev_all[(t - 1) * ds..t * ds];
            let h_curr = &mut curr_all[..ds];

            // 2x2 Schur rotation blocks
            for k in 0..n_rot {
                let i0 = 2 * k;
                let i1 = i0 + 1;
                let p0 = h_prev[i0];
                let p1 = h_prev[i1];
                h_curr[i0] += rc[k] * p0 - rs[k] * p1;
                h_curr[i1] += rs[k] * p0 + rc[k] * p1;
            }
            if ds % 2 == 1 {
                let last = ds - 1;
                h_curr[last] += r_odd * h_prev[last];
            }

            // Strictly block-upper-triangular banded couplings O(d * B)
            if bw > 0 {
                for i in 0..ds {
                    let u_row = &self.u_band[i * bw..(i + 1) * bw];
                    let mut acc = 0.0_f32;
                    let max_b = bw.min(ds - 1 - i);
                    for b in 1..=max_b {
                        let j = i + b;
                        if is_strictly_block_upper(i, j, ds) {
                            acc += u_row[b - 1] * h_prev[j];
                        }
                    }
                    h_curr[i] += acc;
                }
            }
        }
        h
    }

    /// Fast `O(T d B)` forward pass mapping `x[seq_len, d_model]` to `y[seq_len, d_model]`.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let dm = self.config.d_model;
        let ds = self.config.d_state;
        assert_eq!(x.len(), seq_len * dm, "x must have length seq_len * d_model");
        if seq_len == 0 {
            return Vec::new();
        }
        let h = self.run_recurrence(x, seq_len);

        // y = H @ C_proj^T + x ⊙ d_skip
        let mut y = vec![0.0_f32; seq_len * dm];
        sgemm_nt(seq_len, dm, ds, 1.0, &h, ds, &self.c_proj, ds, 0.0, &mut y, dm);
        for t in 0..seq_len {
            let y_row = &mut y[t * dm..(t + 1) * dm];
            let x_row = &x[t * dm..(t + 1) * dm];
            for m in 0..dm {
                y_row[m] += self.d_skip[m] * x_row[m];
            }
        }
        y
    }

    /// Exact analytical Backpropagation Through Time (BPTT) returning `(dx, grads)`.
    pub fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        seq_len: usize,
    ) -> (Vec<f32>, SchurSsmGrads) {
        let dm = self.config.d_model;
        let ds = self.config.d_state;
        let bw = self.config.band_width;
        assert_eq!(x.len(), seq_len * dm, "x must have length seq_len * d_model");
        assert_eq!(dy.len(), seq_len * dm, "dy must have length seq_len * d_model");

        let mut d_alpha = vec![0.0_f32; self.alpha.len()];
        let mut d_theta = vec![0.0_f32; self.theta.len()];
        let mut d_u_band = vec![0.0_f32; self.u_band.len()];
        let mut d_b_proj = vec![0.0_f32; self.b_proj.len()];
        let mut d_c_proj = vec![0.0_f32; self.c_proj.len()];
        let mut d_d_skip = vec![0.0_f32; self.d_skip.len()];
        let mut dx = vec![0.0_f32; seq_len * dm];

        if seq_len == 0 {
            return (
                dx,
                SchurSsmGrads {
                    d_alpha,
                    d_theta,
                    d_u_band,
                    d_b_proj,
                    d_c_proj,
                    d_d_skip,
                },
            );
        }

        let h = self.run_recurrence(x, seq_len);

        // Output skip & C_proj gradients (batched):
        // d_c_proj[dm, ds] = dy^T @ h
        sgemm_tn(dm, ds, seq_len, 1.0, dy, dm, &h, ds, 0.0, &mut d_c_proj, ds);
        for t in 0..seq_len {
            let dy_t = &dy[t * dm..(t + 1) * dm];
            let x_t = &x[t * dm..(t + 1) * dm];
            let dx_t = &mut dx[t * dm..(t + 1) * dm];
            for m in 0..dm {
                d_d_skip[m] += dy_t[m] * x_t[m];
                dx_t[m] = self.d_skip[m] * dy_t[m];
            }
        }

        // Direct output adjoint to states: dh_out[seq_len, ds] = dy @ C_proj
        let mut dh_all = vec![0.0_f32; seq_len * ds];
        sgemm_nn(seq_len, ds, dm, 1.0, dy, dm, &self.c_proj, ds, 0.0, &mut dh_all, ds);

        let n_rot = ds / 2;
        let mut r_vals = Vec::with_capacity(self.alpha.len());
        for &a in &self.alpha {
            r_vals.push(sigmoid_f32(a));
        }
        let mut cos_vals = Vec::with_capacity(n_rot);
        let mut sin_vals = Vec::with_capacity(n_rot);
        for &th in &self.theta {
            let (s, c) = th.sin_cos();
            cos_vals.push(c);
            sin_vals.push(s);
        }

        // Reverse-time recurrence for dh_t and transition parameter gradients.
        for t in (1..seq_len).rev() {
            let h_prev = &h[(t - 1) * ds..t * ds];
            let (prev_dh_slice, curr_dh_slice) = dh_all.split_at_mut(t * ds);
            let dh_prev = &mut prev_dh_slice[(t - 1) * ds..t * ds];
            let dh_t = &curr_dh_slice[..ds];

            // 2x2 Schur blocks
            for k in 0..n_rot {
                let i0 = 2 * k;
                let i1 = i0 + 1;
                let r = r_vals[k];
                let c = cos_vals[k];
                let s = sin_vals[k];
                let g0 = dh_t[i0];
                let g1 = dh_t[i1];
                let p0 = h_prev[i0];
                let p1 = h_prev[i1];

                // Rotated p: q = Rot(theta) p
                let q0 = c * p0 - s * p1;
                let q1 = s * p0 + c * p1;

                // dL / d(alpha_k) = (g · q) * r * (1 - r)
                d_alpha[k] += (g0 * q0 + g1 * q1) * r * (1.0 - r);
                // dL / d(theta_k) = r * (-g0 * q1 + g1 * q0)
                d_theta[k] += r * (-g0 * q1 + g1 * q0);
                // dh_prev += R_k^T dh_t
                dh_prev[i0] += r * (c * g0 + s * g1);
                dh_prev[i1] += r * (-s * g0 + c * g1);
            }
            if ds % 2 == 1 {
                let last = ds - 1;
                let r = r_vals[n_rot];
                d_alpha[n_rot] += dh_t[last] * h_prev[last] * r * (1.0 - r);
                dh_prev[last] += r * dh_t[last];
            }

            // Strictly block-upper-triangular band couplings
            if bw > 0 {
                for i in 0..ds {
                    let g_i = dh_t[i];
                    let u_row = &self.u_band[i * bw..(i + 1) * bw];
                    let du_row = &mut d_u_band[i * bw..(i + 1) * bw];
                    let max_b = bw.min(ds - 1 - i);
                    for b in 1..=max_b {
                        let j = i + b;
                        if is_strictly_block_upper(i, j, ds) {
                            du_row[b - 1] += g_i * h_prev[j];
                            dh_prev[j] += u_row[b - 1] * g_i;
                        }
                    }
                }
            }
        }

        // Batched gradients through B_proj:
        // d_b_proj[ds, dm] = dh_all^T @ x
        sgemm_tn(ds, dm, seq_len, 1.0, &dh_all, ds, x, dm, 0.0, &mut d_b_proj, dm);
        // dx[seq_len, dm] += dh_all @ B_proj
        sgemm_nn(seq_len, dm, ds, 1.0, &dh_all, ds, &self.b_proj, dm, 1.0, &mut dx, dm);

        (
            dx,
            SchurSsmGrads {
                d_alpha,
                d_theta,
                d_u_band,
                d_b_proj,
                d_c_proj,
                d_d_skip,
            },
        )
    }

    /// Compute the peak finite-horizon transient amplification `(k_star, max_{0 <= k <= horizon} ||A^k||_2)`
    /// in `f64`, demonstrating non-normal transient growth even when `rho(A) < 1`.
    pub fn max_transient_amplification(&self, horizon: usize) -> (usize, f64) {
        let d = self.config.d_state;
        let a = self.dense_transition_matrix();

        // Start at k = 0: A^0 = I, ||I||_2 = 1.0.
        let mut best_k = 0usize;
        let mut best_norm = 1.0_f64;

        let mut ak = vec![0.0_f64; d * d];
        for i in 0..d {
            ak[i * d + i] = 1.0;
        }
        let mut next = vec![0.0_f64; d * d];

        for k in 1..=horizon {
            // next = ak * a
            next.fill(0.0);
            for i in 0..d {
                let ak_row = &ak[i * d..(i + 1) * d];
                let dst = &mut next[i * d..(i + 1) * d];
                for t in 0..d {
                    let v = ak_row[t];
                    if v == 0.0 {
                        continue;
                    }
                    let a_row = &a[t * d..(t + 1) * d];
                    for j in 0..d {
                        dst[j] += v * a_row[j];
                    }
                }
            }
            std::mem::swap(&mut ak, &mut next);
            let nrm = spectral_norm_real_f64(&ak, d);
            if nrm > best_norm {
                best_norm = nrm;
                best_k = k;
            }
        }
        (best_k, best_norm)
    }

    /// Compute a rigorous discrete-time **Kreiss constant lower bound**
    /// `K_lb(A) = max_{z ∈ grid, |z| > 1} (|z| - 1) ||(z I - A)^{-1}||_2 <= sup_{k >= 0} ||A^k||_2`.
    ///
    /// Evaluates the exact complex resolvent `(z I - A)^{-1}` via block-upper-triangular
    /// backward substitution across a log-spaced radial grid outside the unit circle,
    /// centered around the exact eigen-angles `±theta_k` plus uniform angular coverage.
    pub fn kreiss_lower_bound(&self) -> f64 {
        let d = self.config.d_state;
        let a = self.dense_transition_matrix();

        // Collect candidate angles: exact eigen-angles ±theta_k + uniform angular samples.
        let mut angles = Vec::with_capacity(self.theta.len() * 2 + 24);
        angles.push(0.0_f64);
        angles.push(std::f64::consts::PI);
        for &th in &self.theta {
            angles.push(th as f64);
            angles.push(-(th as f64));
        }
        for m in 0..24 {
            angles.push(2.0 * std::f64::consts::PI * (m as f64) / 24.0);
        }

        let deltas = [1e-3, 3e-3, 1e-2, 3e-2, 0.08, 0.2, 0.5, 1.0];
        let mut best = 1.0_f64;

        for &delta in &deltas {
            let rad = 1.0 + delta;
            for &phi in &angles {
                let z = Complex::new(rad * phi.cos(), rad * phi.sin());
                let res = invert_block_schur_resolvent(&a, d, z);
                let res_norm = spectral_norm_complex_f64(&res, d);
                let val = delta * res_norm;
                if val > best {
                    best = val;
                }
            }
        }
        best
    }
}

/// Spectral norm `||M||_2 = sqrt(lambda_max(M^T M))` of real `M[d, d]` in `f64`.
fn spectral_norm_real_f64(m: &[f64], d: usize) -> f64 {
    if d == 0 {
        return 0.0;
    }
    // Form S = M^T M
    let mut s = vec![0.0_f64; d * d];
    for r in 0..d {
        let mr = &m[r * d..(r + 1) * d];
        for i in 0..d {
            let mri = mr[i];
            if mri == 0.0 {
                continue;
            }
            let si = &mut s[i * d..(i + 1) * d];
            for j in i..d {
                si[j] += mri * mr[j];
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            s[i * d + j] = s[j * d + i];
        }
    }

    // Initialize from max-L2-norm row of S (guaranteed non-orthogonal to dominant eigenspace).
    let mut best_row = 0usize;
    let mut best_sq = 0.0_f64;
    for i in 0..d {
        let sq: f64 = s[i * d..(i + 1) * d].iter().map(|v| v * v).sum();
        if sq > best_sq {
            best_sq = sq;
            best_row = i;
        }
    }
    if best_sq <= 1e-30 {
        return 0.0;
    }

    let mut v = vec![0.0_f64; d];
    let inv = best_sq.sqrt().recip();
    for j in 0..d {
        v[j] = s[best_row * d + j] * inv;
    }
    let mut w = vec![0.0_f64; d];
    let mut lam = 0.0_f64;
    for _ in 0..64 {
        for i in 0..d {
            let row = &s[i * d..(i + 1) * d];
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += row[j] * v[j];
            }
            w[i] = acc;
        }
        let nrm: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            return 0.0;
        }
        lam = nrm;
        let inv_n = 1.0 / nrm;
        for i in 0..d {
            v[i] = w[i] * inv_n;
        }
    }
    lam.sqrt()
}

/// Minimal `f64` complex number for exact complex resolvent computation.
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let den = o.norm_sq().max(1e-30);
        Self::new(
            (self.re * o.re + self.im * o.im) / den,
            (self.im * o.re - self.re * o.im) / den,
        )
    }
}

/// Exact inverse `(z I - A)^{-1}` for block-upper-triangular Real-Schur `A` with `|z| > rho(A)`.
fn invert_block_schur_resolvent(a: &[f64], d: usize, z: Complex) -> Vec<Complex> {
    let mut inv = vec![Complex::default(); d * d];
    let n_blocks = d.div_ceil(2);

    // Solve (z I - A) X = I column by column via block backward substitution.
    for col in 0..d {
        for blk in (0..n_blocks).rev() {
            let i0 = 2 * blk;
            let is_two = i0 + 1 < d;
            if !is_two {
                // 1x1 trailing block
                let mut rhs = if col == i0 {
                    Complex::new(1.0, 0.0)
                } else {
                    Complex::default()
                };
                // Upper columns are empty for the last block, but keep general loop.
                for j in (i0 + 1)..d {
                    let a_ij = a[i0 * d + j];
                    if a_ij != 0.0 {
                        let x_jc = inv[j * d + col];
                        rhs = rhs.add(Complex::new(a_ij * x_jc.re, a_ij * x_jc.im));
                    }
                }
                let diag = Complex::new(z.re - a[i0 * d + i0], z.im);
                inv[i0 * d + col] = rhs.div(diag);
            } else {
                let i1 = i0 + 1;
                let mut rhs0 = if col == i0 {
                    Complex::new(1.0, 0.0)
                } else {
                    Complex::default()
                };
                let mut rhs1 = if col == i1 {
                    Complex::new(1.0, 0.0)
                } else {
                    Complex::default()
                };
                // Move strictly upper blocks to RHS: (z I - R_k) x_k = e_k + sum_{j > i1} U_{k, j} x_j
                for j in (i1 + 1)..d {
                    let a0j = a[i0 * d + j];
                    let a1j = a[i1 * d + j];
                    let x_jc = inv[j * d + col];
                    if a0j != 0.0 {
                        rhs0 = rhs0.add(Complex::new(a0j * x_jc.re, a0j * x_jc.im));
                    }
                    if a1j != 0.0 {
                        rhs1 = rhs1.add(Complex::new(a1j * x_jc.re, a1j * x_jc.im));
                    }
                }
                // Solve 2x2 complex system [[m00, m01], [m10, m11]] [x0, x1]^T = [rhs0, rhs1]^T
                let m00 = Complex::new(z.re - a[i0 * d + i0], z.im);
                let m01 = Complex::new(-a[i0 * d + i1], 0.0);
                let m10 = Complex::new(-a[i1 * d + i0], 0.0);
                let m11 = Complex::new(z.re - a[i1 * d + i1], z.im);
                let det = m00.mul(m11).sub(m01.mul(m10));
                inv[i0 * d + col] = m11.mul(rhs0).sub(m01.mul(rhs1)).div(det);
                inv[i1 * d + col] = m00.mul(rhs1).sub(m10.mul(rhs0)).div(det);
            }
        }
    }
    inv
}

/// Complex spectral norm `||M||_2 = sqrt(lambda_max(M^H M))` via Hermitian power iteration.
fn spectral_norm_complex_f64(m: &[Complex], d: usize) -> f64 {
    if d == 0 {
        return 0.0;
    }
    // Form Hermitian Gram matrix H = M^H M
    let mut h = vec![Complex::default(); d * d];
    for r in 0..d {
        let mr = &m[r * d..(r + 1) * d];
        for i in 0..d {
            let mri_c = mr[i].conj();
            for j in i..d {
                let prod = mri_c.mul(mr[j]);
                h[i * d + j] = h[i * d + j].add(prod);
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            h[i * d + j] = h[j * d + i].conj();
        }
    }

    // Start from max-norm row of H.
    let mut best_row = 0usize;
    let mut best_sq = 0.0_f64;
    for i in 0..d {
        let sq: f64 = h[i * d..(i + 1) * d].iter().map(|c| c.norm_sq()).sum();
        if sq > best_sq {
            best_sq = sq;
            best_row = i;
        }
    }
    if best_sq <= 1e-30 {
        return 0.0;
    }

    let mut v = vec![Complex::default(); d];
    let inv = best_sq.sqrt().recip();
    for j in 0..d {
        let c = h[best_row * d + j];
        v[j] = Complex::new(c.re * inv, c.im * inv);
    }
    let mut w = vec![Complex::default(); d];
    let mut lam = 0.0_f64;
    for _ in 0..48 {
        for i in 0..d {
            let row = &h[i * d..(i + 1) * d];
            let mut acc = Complex::default();
            for j in 0..d {
                acc = acc.add(row[j].mul(v[j]));
            }
            w[i] = acc;
        }
        let nrm: f64 = w.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            return 0.0;
        }
        lam = nrm;
        let inv_n = 1.0 / nrm;
        for i in 0..d {
            v[i] = Complex::new(w[i].re * inv_n, w[i].im * inv_n);
        }
    }
    lam.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_non_normal_transient_amplification_and_kreiss_bound() {
        let d_state = 16usize;
        let band_width = 2usize;
        let mut layer = SchurSsmLayer::new(SchurSsmConfig {
            d_model: 8,
            d_state,
            band_width,
            seed: 42,
        });

        // Set exact spectral radius rho(A) = 0.85 < 1 for every 2x2 Schur block.
        let alpha_085 = (0.85_f32 / (1.0 - 0.85_f32)).ln();
        for a in &mut layer.alpha {
            *a = alpha_085;
        }
        for (k, th) in layer.theta.iter_mut().enumerate() {
            *th = 0.15 + 0.05 * (k as f32);
        }

        // First verify normal baseline (U = 0): ||A^k||_2 = 0.85^k <= 1 monotonically!
        layer.u_band.fill(0.0);
        let (norm_k, norm_peak) = layer.max_transient_amplification(30);
        let norm_kreiss = layer.kreiss_lower_bound();
        assert_eq!(norm_k, 0, "Normal Schur SSM cannot amplify transients");
        assert!((norm_peak - 1.0).abs() < 1e-6);
        assert!(norm_kreiss <= 1.0 + 1e-4, "normal kreiss={norm_kreiss}");

        // Now enable strictly block-upper-triangular couplings U_{i, i+2} = 0.75 (same rho = 0.85!).
        for i in 0..d_state {
            for b in 1..=band_width {
                let j = i + b;
                if is_strictly_block_upper(i, j, d_state) {
                    layer.u_band[i * band_width + (b - 1)] = if b == 2 { 0.75 } else { 0.15 };
                }
            }
        }

        let rho = layer.spectral_radius();
        assert!((rho - 0.85).abs() < 1e-6, "rho={rho}");

        let (k_star, peak) = layer.max_transient_amplification(60);
        let kreiss_lb = layer.kreiss_lower_bound();

        // Check eventual asymptotic decay (strictly stable since rho(A) = 0.85 < 1).
        let a_mat = layer.dense_transition_matrix();
        let mut ak = vec![0.0_f64; d_state * d_state];
        for i in 0..d_state {
            ak[i * d_state + i] = 1.0;
        }
        let mut tmp = vec![0.0_f64; d_state * d_state];
        for _ in 0..200 {
            tmp.fill(0.0);
            for i in 0..d_state {
                for t in 0..d_state {
                    let v = ak[i * d_state + t];
                    if v == 0.0 {
                        continue;
                    }
                    for j in 0..d_state {
                        tmp[i * d_state + j] += v * a_mat[t * d_state + j];
                    }
                }
            }
            std::mem::swap(&mut ak, &mut tmp);
        }
        let tail_norm = spectral_norm_real_f64(&ak, d_state);

        eprintln!(
            "[Schur SSM] rho(A)={rho:.4}, peak ||A^k||_2={peak:.3} at delay k*={k_star}, Kreiss lower bound={kreiss_lb:.3}, ||A^200||_2={tail_norm:.3e}"
        );

        assert!(k_star > 0, "Transient peak must occur at non-zero delay k*");
        assert!(
            peak > 5.0,
            "Non-normal Schur SSM should exhibit > 5x transient amplification at rho=0.85, got {peak}"
        );
        assert!(
            kreiss_lb > 1.5 && kreiss_lb <= peak + 1e-5,
            "Kreiss theorem requires 1.5 < K_lb <= sup ||A^k||_2: K_lb={kreiss_lb}, peak={peak}"
        );
        assert!(
            tail_norm < 1e-3,
            "Strictly stable rho=0.85 matrix must decay asymptotically: ||A^200||_2={tail_norm}"
        );
    }

    #[test]
    fn test_schur_ssm_bptt_matches_central_finite_differences() {
        for d_state in [6usize, 7usize] {
            let cfg = SchurSsmConfig {
                d_model: 4,
                d_state,
                band_width: 3,
                seed: 123 + d_state as u64,
            };
            let seq_len = 7usize;
            let mut layer = SchurSsmLayer::new(cfg);

            let mut rng = SplitMix64::new(999 + d_state as u64);
            let x: Vec<f32> = (0..seq_len * cfg.d_model).map(|_| rng.next_sym()).collect();
            let dy: Vec<f32> = (0..seq_len * cfg.d_model).map(|_| rng.next_sym()).collect();

            let (dx, grads) = layer.backward(&x, &dy, seq_len);

            let loss = |l: &SchurSsmLayer, inp: &[f32]| -> f64 {
                let y = l.forward(inp, seq_len);
                y.iter()
                    .zip(dy.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum()
            };

            let eps = 1e-3_f32;
            let mut max_err = 0.0_f64;

            // Check dx
            let mut x_pert = x.clone();
            for i in 0..x.len() {
                x_pert[i] = x[i] + eps;
                let lp = loss(&layer, &x_pert);
                x_pert[i] = x[i] - eps;
                let lm = loss(&layer, &x_pert);
                x_pert[i] = x[i];
                let num = (lp - lm) / (2.0 * eps as f64);
                let err = (num - dx[i] as f64).abs();
                max_err = max_err.max(err);
            }

            // Check alpha
            for i in 0..layer.alpha.len() {
                let orig = layer.alpha[i];
                layer.alpha[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.alpha[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.alpha[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_alpha[i] as f64).abs());
            }

            // Check theta
            for i in 0..layer.theta.len() {
                let orig = layer.theta[i];
                layer.theta[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.theta[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.theta[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_theta[i] as f64).abs());
            }

            // Check u_band
            for i in 0..layer.u_band.len() {
                let orig = layer.u_band[i];
                layer.u_band[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.u_band[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.u_band[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_u_band[i] as f64).abs());
            }

            // Check b_proj
            for i in 0..layer.b_proj.len() {
                let orig = layer.b_proj[i];
                layer.b_proj[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.b_proj[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.b_proj[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_b_proj[i] as f64).abs());
            }

            // Check c_proj
            for i in 0..layer.c_proj.len() {
                let orig = layer.c_proj[i];
                layer.c_proj[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.c_proj[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.c_proj[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_c_proj[i] as f64).abs());
            }

            // Check d_skip
            for i in 0..layer.d_skip.len() {
                let orig = layer.d_skip[i];
                layer.d_skip[i] = orig + eps;
                let lp = loss(&layer, &x);
                layer.d_skip[i] = orig - eps;
                let lm = loss(&layer, &x);
                layer.d_skip[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_err = max_err.max((num - grads.d_d_skip[i] as f64).abs());
            }

            assert!(
                max_err < 1e-3,
                "SchurSsm BPTT max finite-diff error for d_state={d_state}: {max_err}"
            );
        }
    }
}
