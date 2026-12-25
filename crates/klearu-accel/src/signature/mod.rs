//! System O: Rough Path Signatures & Chen's Multiplicative Identity (Lyons 1998 / Chen 1954).
//!
//! Represents continuous/discrete latent trajectories `X: [0, T] -> R^d` as elements of the
//! truncated tensor algebra `T^{(M)}(R^d)` (`M ∈ {1, 2, 3}`):
//!
//! ```text
//! S(X) = (1, S^1(X), S^2(X), S^3(X))
//! ```
//!
//! Key algebraic and geometric properties implemented here:
//! - **Chen's Multiplicative Identity** ([`PathSignature::chen_multiply`]):
//!   `S(X * Y) = S(X) ⊗ S(Y)` is an exact associative (non-commutative) group law in the
//!   truncated tensor algebra.
//! - **Work-Efficient Associative Parallel Prefix Scan** ([`PathSignature::parallel_prefix_scan`]):
//!   Blelloch divide-and-conquer tree scan computing all prefix signatures `S(X[0..=t])` in
//!   `O(log T)` parallel depth while strictly respecting non-commutative left-to-right order.
//! - **Time-Reparameterization Invariance**: Evaluating a curve under any strictly increasing
//!   time warp leaves `S(X)` invariant (up to piecewise-linear discretization).
//! - **Depth-2 Log-Signature & Lévy Signed Areas** ([`LogSignatureDepth2`]):
//!   Compresses the `d + d^2` level-1/2 signature into the minimal `d + d(d-1)/2` free Lie
//!   algebra coordinates `(drift, A_{ij})` where `A_{ij} = 0.5 * (S^2_{ij} - S^2_{ji})` is the
//!   exact signed Lévy area enclosed in the `(i, j)` coordinate plane.
//! - **Signature-JEPA World Model Predictor** ([`SignatureJepaPredictor`]):
//!   Ridge-regressed linear readout on depth-2 log-signatures of context trajectory windows
//!   `[z_{t-L+1}..=z_t]` predicting future state `z_{t+h}`, capturing non-linear order-of-events
//!   and rotational/oscillatory phase where stateless or Markov linear maps fail.

/// Maximum ambient dimension allowed for depth-3 signatures (`32^3 = 32,768` entries = 256 KB).
pub const MAX_DEPTH3_DIM: usize = 32;

/// Validate `(dim, depth)` bounds for [`PathSignature`].
fn validate_dim_depth(dim: usize, depth: usize) -> Result<(), String> {
    if !(1..=3).contains(&depth) {
        return Err(format!("signature depth must be in 1..=3, got {depth}"));
    }
    if depth == 3 && dim > MAX_DEPTH3_DIM {
        return Err(format!(
            "dimension {dim} exceeds maximum {MAX_DEPTH3_DIM} for depth-3 path signatures"
        ));
    }
    Ok(())
}

/// Truncated rough-path signature `S(X) ∈ T^{(depth)}(R^dim)` up to depth `3`.
#[derive(Debug, Clone, PartialEq)]
pub struct PathSignature {
    /// Ambient path dimension `d`.
    pub dim: usize,
    /// Truncation depth `M ∈ {1, 2, 3}`.
    pub depth: usize,
    /// Level-1 iterated integral `S^1(X) = X_T - X_0` (`len = dim`).
    pub level1: Vec<f64>,
    /// Level-2 iterated integral `S^2(X)` (`len = dim^2` row-major if `depth >= 2`, else empty).
    pub level2: Vec<f64>,
    /// Level-3 iterated integral `S^3(X)` (`len = dim^3` row-major `[i*d*d + j*d + k]` if `depth == 3`, else empty).
    pub level3: Vec<f64>,
}

/// Depth-2 log-signature in the step-2 free nilpotent Lie algebra `g^{(2)}(R^d)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LogSignatureDepth2 {
    /// Ambient path dimension `d`.
    pub dim: usize,
    /// Level-1 total displacement `S^1(X) = X_T - X_0` (`len = dim`).
    pub drift: Vec<f64>,
    /// Strictly upper-triangular Lévy signed areas `A_{ij} = 0.5 * (S^2_{ij} - S^2_{ji})`
    /// for `0 <= i < j < dim` in lexicographic order (`len = dim * (dim - 1) / 2`).
    pub levy_area: Vec<f64>,
}

impl LogSignatureDepth2 {
    /// Query the antisymmetric Lévy signed area `A_{i, j}` (`A_{j, i} = -A_{i, j}`, `A_{i, i} = 0`).
    pub fn area(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.dim && j < self.dim, "coordinate index out of bounds");
        if i == j {
            return 0.0_f64;
        }
        let d = self.dim;
        if i < j {
            let idx = i * (2 * d - i - 1) / 2 + (j - i - 1);
            self.levy_area[idx]
        } else {
            let idx = j * (2 * d - j - 1) / 2 + (i - j - 1);
            -self.levy_area[idx]
        }
    }

    /// Pack `(drift, levy_area)` into a single flat feature vector of length `d + d*(d-1)/2`.
    pub fn to_feature_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.drift.len() + self.levy_area.len());
        out.extend_from_slice(&self.drift);
        out.extend_from_slice(&self.levy_area);
        out
    }
}

impl PathSignature {
    /// Multiplicative identity element `(1, 0, 0, 0)` of the truncated tensor algebra `T^{(depth)}(R^dim)`.
    ///
    /// Panics if `depth` is outside `1..=3` or `depth == 3 && dim > MAX_DEPTH3_DIM`.
    pub fn identity(dim: usize, depth: usize) -> Self {
        validate_dim_depth(dim, depth).expect("invalid (dim, depth) for PathSignature::identity");
        Self {
            dim,
            depth,
            level1: vec![0.0_f64; dim],
            level2: if depth >= 2 {
                vec![0.0_f64; dim * dim]
            } else {
                Vec::new()
            },
            level3: if depth >= 3 {
                vec![0.0_f64; dim * dim * dim]
            } else {
                Vec::new()
            },
        }
    }

    /// Exact signature of a single linear displacement segment `delta_x ∈ R^d`:
    /// `exp(delta_x) = (1, delta_x, delta_x^{\otimes 2} / 2!, delta_x^{\otimes 3} / 3!)`.
    pub fn from_segment(delta_x: &[f64], depth: usize) -> Result<Self, String> {
        let d = delta_x.len();
        validate_dim_depth(d, depth)?;

        let level1 = delta_x.to_vec();
        let level2 = if depth >= 2 {
            let mut l2 = vec![0.0_f64; d * d];
            for i in 0..d {
                let xi = delta_x[i];
                let row = i * d;
                for j in 0..d {
                    l2[row + j] = 0.5_f64 * xi * delta_x[j];
                }
            }
            l2
        } else {
            Vec::new()
        };

        let level3 = if depth >= 3 {
            let inv6 = 1.0_f64 / 6.0_f64;
            let mut l3 = vec![0.0_f64; d * d * d];
            for i in 0..d {
                let xi = inv6 * delta_x[i];
                for j in 0..d {
                    let xij = xi * delta_x[j];
                    let base = (i * d + j) * d;
                    for k in 0..d {
                        l3[base + k] = xij * delta_x[k];
                    }
                }
            }
            l3
        } else {
            Vec::new()
        };

        Ok(Self {
            dim: d,
            depth,
            level1,
            level2,
            level3,
        })
    }

    /// Exact truncated tensor-algebra product (Chen's identity `S(A ++ B) = S(A) ⊗ S(B)`):
    /// - `L1 = a1 + b1`
    /// - `L2 = a2 + b2 + a1 ⊗ b1`
    /// - `L3 = a3 + b3 + a2 ⊗ b1 + a1 ⊗ b2`
    pub fn chen_multiply(&self, rhs: &Self) -> Result<Self, String> {
        if self.dim != rhs.dim {
            return Err(format!(
                "signature dimension mismatch: {} vs {}",
                self.dim, rhs.dim
            ));
        }
        if self.depth != rhs.depth {
            return Err(format!(
                "signature depth mismatch: {} vs {}",
                self.depth, rhs.depth
            ));
        }
        let d = self.dim;
        let depth = self.depth;

        let mut level1 = vec![0.0_f64; d];
        for i in 0..d {
            level1[i] = self.level1[i] + rhs.level1[i];
        }

        let level2 = if depth >= 2 {
            let mut l2 = vec![0.0_f64; d * d];
            for i in 0..d {
                let a1_i = self.level1[i];
                let row = i * d;
                for j in 0..d {
                    l2[row + j] =
                        self.level2[row + j] + rhs.level2[row + j] + a1_i * rhs.level1[j];
                }
            }
            l2
        } else {
            Vec::new()
        };

        let level3 = if depth >= 3 {
            let mut l3 = vec![0.0_f64; d * d * d];
            for i in 0..d {
                let a1_i = self.level1[i];
                for j in 0..d {
                    let a2_ij = self.level2[i * d + j];
                    let base = (i * d + j) * d;
                    let b2_row = j * d;
                    for k in 0..d {
                        l3[base + k] = self.level3[base + k]
                            + rhs.level3[base + k]
                            + a2_ij * rhs.level1[k]
                            + a1_i * rhs.level2[b2_row + k];
                    }
                }
            }
            l3
        } else {
            Vec::new()
        };

        Ok(Self {
            dim: d,
            depth,
            level1,
            level2,
            level3,
        })
    }

    /// Compute the signature of a piecewise-linear path `points = [X_0, X_1, ..., X_{T-1}]`
    /// sequentially via Chen's identity.
    pub fn from_path(points: &[&[f64]], depth: usize) -> Result<Self, String> {
        if points.is_empty() {
            return Err("path must contain at least one point".to_string());
        }
        let d = points[0].len();
        validate_dim_depth(d, depth)?;
        for (idx, pt) in points.iter().enumerate() {
            if pt.len() != d {
                return Err(format!(
                    "point {idx} has dimension {}, expected {d}",
                    pt.len()
                ));
            }
        }

        let mut acc = Self::identity(d, depth);
        if points.len() == 1 {
            return Ok(acc);
        }

        let mut delta = vec![0.0_f64; d];
        for t in 0..(points.len() - 1) {
            let p0 = points[t];
            let p1 = points[t + 1];
            for i in 0..d {
                delta[i] = p1[i] - p0[i];
            }
            let seg = Self::from_segment(&delta, depth)?;
            acc = acc.chen_multiply(&seg)?;
        }
        Ok(acc)
    }

    /// Compute all prefix signatures `[S(X[0..=0]), S(X[0..=1]), ..., S(X[0..=T-1])]` using a
    /// work-efficient associative **Blelloch tree-scan** (`O(log T)` parallel depth), strictly
    /// preserving non-commutative left-to-right Chen multiplication order.
    pub fn parallel_prefix_scan(points: &[&[f64]], depth: usize) -> Result<Vec<Self>, String> {
        if points.is_empty() {
            return Err("path must contain at least one point".to_string());
        }
        let d = points[0].len();
        validate_dim_depth(d, depth)?;
        for (idx, pt) in points.iter().enumerate() {
            if pt.len() != d {
                return Err(format!(
                    "point {idx} has dimension {}, expected {d}",
                    pt.len()
                ));
            }
        }

        let id = Self::identity(d, depth);
        if points.len() == 1 {
            return Ok(vec![id]);
        }

        let num_segs = points.len() - 1;
        let tree_len = num_segs.next_power_of_two();
        let mut arr = Vec::with_capacity(tree_len);
        let mut delta = vec![0.0_f64; d];
        for t in 0..num_segs {
            let p0 = points[t];
            let p1 = points[t + 1];
            for i in 0..d {
                delta[i] = p1[i] - p0[i];
            }
            arr.push(Self::from_segment(&delta, depth)?);
        }
        while arr.len() < tree_len {
            arr.push(id.clone());
        }

        // Up-sweep (parallel reduction): arr[right] = arr[left] ⊗ arr[right]
        let mut stride = 1usize;
        while stride < tree_len {
            let step = stride * 2;
            let mut i = 0usize;
            while i < tree_len {
                let left = i + stride - 1;
                let right = i + step - 1;
                let prod = arr[left].chen_multiply(&arr[right])?;
                arr[right] = prod;
                i += step;
            }
            stride = step;
        }

        let total = arr[tree_len - 1].clone();
        arr[tree_len - 1] = id;

        // Down-sweep (exclusive prefix propagation):
        // left_child <- prefix_above; right_child <- prefix_above ⊗ saved_left_child
        let mut stride_down = tree_len / 2;
        while stride_down >= 1 {
            let step = stride_down * 2;
            let mut i = 0usize;
            while i < tree_len {
                let left = i + stride_down - 1;
                let right = i + step - 1;
                let saved_left = arr[left].clone();
                let prefix_above = arr[right].clone();
                arr[left] = prefix_above.clone();
                arr[right] = prefix_above.chen_multiply(&saved_left)?;
                i += step;
            }
            stride_down /= 2;
        }

        // arr[0..num_segs] holds [I, s_0, s_0⊗s_1, ..., s_0⊗...⊗s_{num_segs-2}],
        // and `total` is s_0⊗...⊗s_{num_segs-1}.
        let mut prefixes = Vec::with_capacity(points.len());
        prefixes.extend(arr.into_iter().take(num_segs));
        prefixes.push(total);
        Ok(prefixes)
    }

    /// Extract the depth-2 log-signature `(drift, levy_area)` where
    /// `A_{ij} = 0.5 * (S^2_{ij} - S^2_{ji})` for `0 <= i < j < dim`.
    pub fn log_signature_depth2(&self) -> Result<LogSignatureDepth2, String> {
        if self.depth < 2 {
            return Err(format!(
                "log_signature_depth2 requires signature depth >= 2, got {}",
                self.depth
            ));
        }
        let d = self.dim;
        let mut levy_area = Vec::with_capacity(d * d.saturating_sub(1) / 2);
        for i in 0..d {
            for j in (i + 1)..d {
                let area = 0.5_f64 * (self.level2[i * d + j] - self.level2[j * d + i]);
                levy_area.push(area);
            }
        }
        Ok(LogSignatureDepth2 {
            dim: d,
            drift: self.level1.clone(),
            levy_area,
        })
    }
}

// ---------------------------------------------------------------------------
// Signature-JEPA Predictor (Ridge Readout over Depth-2 Log-Signatures)
// ---------------------------------------------------------------------------

/// Solve symmetric positive-definite linear system `G X = B` (`G: p × p`, `B: p × d`) via
/// lower-triangular Cholesky factorization `G = L L^T`.
fn solve_spd_cholesky_multi(g: &[f64], b: &[f64], p: usize, d: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0_f64; p * p];
    for i in 0..p {
        let row_i = i * p;
        for j in 0..=i {
            let row_j = j * p;
            let mut sum = g[row_i + j];
            for k in 0..j {
                sum -= l[row_i + k] * l[row_j + k];
            }
            if i == j {
                if sum <= 0.0_f64 || !sum.is_finite() {
                    return Err(format!(
                        "ridge normal matrix not positive definite at pivot {i} (val={sum:.3e})"
                    ));
                }
                l[row_i + i] = sum.sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }

    let mut x = vec![0.0_f64; p * d];
    let mut y = vec![0.0_f64; p];
    let mut col_x = vec![0.0_f64; p];

    for col in 0..d {
        // Forward solve L y = b[:, col]
        for i in 0..p {
            let row = i * p;
            let mut s = b[i * d + col];
            for j in 0..i {
                s -= l[row + j] * y[j];
            }
            y[i] = s / l[row + i];
        }
        // Backward solve L^T x = y
        for i in (0..p).rev() {
            let mut s = y[i];
            for j in (i + 1)..p {
                s -= l[j * p + i] * col_x[j];
            }
            col_x[i] = s / l[i * p + i];
            x[i * d + col] = col_x[i];
        }
    }
    Ok(x)
}

/// Build the `[1.0, z_last, log_sig_depth2(window)]` feature vector for a context window.
fn extract_window_features<P: AsRef<[f64]>>(
    context_window: &[P],
    state_dim: usize,
    time_augment: bool,
) -> Result<Vec<f64>, String> {
    let win_len = context_window.len();
    if win_len < 2 {
        return Err("context_window must contain at least 2 points".to_string());
    }
    for (idx, pt) in context_window.iter().enumerate() {
        if pt.as_ref().len() != state_dim {
            return Err(format!(
                "context point {idx} has dimension {}, expected {state_dim}",
                pt.as_ref().len()
            ));
        }
    }

    let log_sig = if time_augment {
        let d_aug = state_dim + 1;
        let denom = (win_len - 1) as f64;
        let mut storage = vec![0.0_f64; win_len * d_aug];
        for (t, pt) in context_window.iter().enumerate() {
            let base = t * d_aug;
            storage[base] = (t as f64) / denom;
            storage[base + 1..base + d_aug].copy_from_slice(pt.as_ref());
        }
        let slices: Vec<&[f64]> = (0..win_len)
            .map(|t| &storage[t * d_aug..(t + 1) * d_aug])
            .collect();
        PathSignature::from_path(&slices, 2)?.log_signature_depth2()?
    } else {
        let slices: Vec<&[f64]> = context_window.iter().map(|p| p.as_ref()).collect();
        PathSignature::from_path(&slices, 2)?.log_signature_depth2()?
    };

    let sig_feats = log_sig.to_feature_vec();
    let mut feats = Vec::with_capacity(1 + state_dim + sig_feats.len());
    feats.push(1.0_f64);
    feats.extend_from_slice(context_window[win_len - 1].as_ref());
    feats.extend_from_slice(&sig_feats);
    Ok(feats)
}

/// Signature-JEPA latent trajectory predictor training a ridge-regressed linear readout `W`
/// on depth-2 log-signatures (time-augmented by default) of context windows `[z_{t-L+1}..=z_t]`
/// to predict future latent states `z_{t+h}`.
#[derive(Debug, Clone)]
pub struct SignatureJepaPredictor {
    /// Latent state dimension `d`.
    pub state_dim: usize,
    /// Context window length `L >= 2`.
    pub window: usize,
    /// Forecast horizon `h >= 1`.
    pub horizon: usize,
    /// Total feature dimension `1 + d + d_aug + d_aug*(d_aug - 1)/2`.
    pub feature_dim: usize,
    /// Whether windows are augmented with normalized time `t / (L - 1) ∈ [0, 1]`.
    pub time_augment: bool,
    /// Linear readout weight matrix `W` (`state_dim × feature_dim`, row-major).
    pub weights: Vec<f64>,
}

impl SignatureJepaPredictor {
    /// Fit a time-augmented depth-2 log-signature JEPA predictor from latent trajectories via
    /// ridge regression.
    pub fn fit(
        trajectories: &[Vec<Vec<f64>>],
        window: usize,
        horizon: usize,
        ridge_lambda: f64,
    ) -> Result<Self, String> {
        Self::fit_with_options(trajectories, window, horizon, ridge_lambda, true)
    }

    /// Fit a depth-2 log-signature JEPA predictor with configurable time augmentation.
    pub fn fit_with_options(
        trajectories: &[Vec<Vec<f64>>],
        window: usize,
        horizon: usize,
        ridge_lambda: f64,
        time_augment: bool,
    ) -> Result<Self, String> {
        if window < 2 {
            return Err(format!("window must be >= 2, got {window}"));
        }
        if horizon < 1 {
            return Err(format!("horizon must be >= 1, got {horizon}"));
        }
        if !ridge_lambda.is_finite() || ridge_lambda < 0.0_f64 {
            return Err("ridge_lambda must be finite and non-negative".to_string());
        }

        let state_dim = trajectories
            .iter()
            .find_map(|traj| traj.first().map(|pt| pt.len()))
            .ok_or_else(|| "trajectories must contain at least one non-empty point".to_string())?;
        if state_dim == 0 {
            return Err("latent state dimension must be > 0".to_string());
        }

        let d_aug = if time_augment {
            state_dim + 1
        } else {
            state_dim
        };
        let feature_dim = 1 + state_dim + d_aug + d_aug * (d_aug - 1) / 2;

        // Accumulate normal equations G = Phi^T Phi [p × p] and RHS = Phi^T Y [p × d].
        let mut gram = vec![0.0_f64; feature_dim * feature_dim];
        let mut rhs = vec![0.0_f64; feature_dim * state_dim];
        let mut n_samples = 0usize;

        for traj in trajectories {
            if traj.len() < window + horizon {
                continue;
            }
            for start in 0..=(traj.len() - window - horizon) {
                let win = &traj[start..start + window];
                let target = &traj[start + window - 1 + horizon];
                if target.len() != state_dim {
                    return Err(format!(
                        "target point has dimension {}, expected {state_dim}",
                        target.len()
                    ));
                }
                let phi = extract_window_features(win, state_dim, time_augment)?;
                for i in 0..feature_dim {
                    let pi = phi[i];
                    let g_row = &mut gram[i * feature_dim..(i + 1) * feature_dim];
                    for j in i..feature_dim {
                        g_row[j] += pi * phi[j];
                    }
                    let r_row = &mut rhs[i * state_dim..(i + 1) * state_dim];
                    for c in 0..state_dim {
                        r_row[c] += pi * target[c];
                    }
                }
                n_samples += 1;
            }
        }

        if n_samples == 0 {
            return Err(format!(
                "no training windows found (need trajectories of length >= {})",
                window + horizon
            ));
        }

        for i in 0..feature_dim {
            for j in 0..i {
                gram[i * feature_dim + j] = gram[j * feature_dim + i];
            }
        }
        // Keep bias essentially unpenalized (tiny numerical jitter); regularize all feature weights.
        gram[0] += 1e-12_f64;
        let eff_lambda = ridge_lambda.max(1e-12_f64);
        for i in 1..feature_dim {
            gram[i * feature_dim + i] += eff_lambda;
        }

        // Solve G * W^T = RHS  =>  W_t [feature_dim × state_dim], then transpose to [state_dim × feature_dim].
        let w_t = solve_spd_cholesky_multi(&gram, &rhs, feature_dim, state_dim)?;
        let mut weights = vec![0.0_f64; state_dim * feature_dim];
        for i in 0..feature_dim {
            for c in 0..state_dim {
                weights[c * feature_dim + i] = w_t[i * state_dim + c];
            }
        }

        Ok(Self {
            state_dim,
            window,
            horizon,
            feature_dim,
            time_augment,
            weights,
        })
    }

    /// Predict the future latent state `z_{t+h}` given a context trajectory window of length `window`.
    pub fn predict_next<P: AsRef<[f64]>>(&self, context_window: &[P]) -> Result<Vec<f64>, String> {
        if context_window.len() != self.window {
            return Err(format!(
                "expected context_window of length {}, got {}",
                self.window,
                context_window.len()
            ));
        }
        let phi = extract_window_features(context_window, self.state_dim, self.time_augment)?;
        let mut pred = vec![0.0_f64; self.state_dim];
        for c in 0..self.state_dim {
            let w_row = &self.weights[c * self.feature_dim..(c + 1) * self.feature_dim];
            let mut acc = 0.0_f64;
            for i in 0..self.feature_dim {
                acc += w_row[i] * phi[i];
            }
            pred[c] = acc;
        }
        Ok(pred)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn max_sig_diff(a: &PathSignature, b: &PathSignature) -> f64 {
        assert_eq!(a.dim, b.dim);
        assert_eq!(a.depth, b.depth);
        let d1 = a
            .level1
            .iter()
            .zip(b.level1.iter())
            .map(|(&u, &v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        let d2 = a
            .level2
            .iter()
            .zip(b.level2.iter())
            .map(|(&u, &v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        let d3 = a
            .level3
            .iter()
            .zip(b.level3.iter())
            .map(|(&u, &v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        d1.max(d2).max(d3)
    }

    #[test]
    fn test_chen_identity_exact_at_depth3() {
        let pts: Vec<Vec<f64>> = (0..13)
            .map(|t| {
                let s = t as f64 * 0.35_f64;
                vec![s.cos(), (1.5_f64 * s).sin(), 0.2_f64 * s * s - 0.3_f64 * s]
            })
            .collect();
        let refs: Vec<&[f64]> = pts.iter().map(|v| v.as_slice()).collect();

        let full = PathSignature::from_path(&refs, 3).expect("full depth-3 signature failed");
        for split in 1..(refs.len() - 1) {
            // Left path ends at refs[split], right path begins at refs[split].
            let left = PathSignature::from_path(&refs[..=split], 3).expect("left sig failed");
            let right = PathSignature::from_path(&refs[split..], 3).expect("right sig failed");
            let prod = left.chen_multiply(&right).expect("chen_multiply failed");
            let err = max_sig_diff(&full, &prod);
            assert!(
                err < 1e-12_f64,
                "Chen identity failed at split {split}: max_err={err:.3e}"
            );
        }

        // Guard memory explosion when dim > 32 at depth 3.
        let big = vec![0.0_f64; 33];
        assert!(PathSignature::from_segment(&big, 3).is_err());
    }

    #[test]
    fn test_parallel_prefix_scan_matches_sequential_exact() {
        // Test both power-of-two and non-power-of-two segment counts.
        for n_points in [2usize, 5, 8, 11, 17] {
            let pts: Vec<Vec<f64>> = (0..n_points)
                .map(|t| {
                    let s = t as f64 * 0.4_f64;
                    vec![
                        (0.7_f64 * s).sin(),
                        (1.1_f64 * s).cos(),
                        0.15_f64 * s,
                        (-0.3_f64 * s).exp(),
                    ]
                })
                .collect();
            let refs: Vec<&[f64]> = pts.iter().map(|v| v.as_slice()).collect();

            let par_prefixes =
                PathSignature::parallel_prefix_scan(&refs, 3).expect("parallel_prefix_scan failed");
            assert_eq!(par_prefixes.len(), n_points);

            for t in 0..n_points {
                let seq = PathSignature::from_path(&refs[..=t], 3)
                    .expect("sequential prefix sig failed");
                let err = max_sig_diff(&par_prefixes[t], &seq);
                assert!(
                    err < 1e-12_f64,
                    "prefix mismatch at n_points={n_points}, t={t}: max_err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn test_time_reparameterization_invariance() {
        let curve = |u: f64| -> Vec<f64> {
            vec![
                (2.0_f64 * PI * u).sin() + 0.3_f64 * u,
                (1.5_f64 * PI * u).cos(),
                u * u - 0.5_f64 * u,
            ]
        };
        let n = 400usize;
        // Uniform parameterization u = s
        let pts_unif: Vec<Vec<f64>> = (0..=n)
            .map(|k| curve((k as f64) / (n as f64)))
            .collect();
        // Smooth nonlinear cubic time warp u = 0.2 s + 0.8 s^3 (strictly increasing [0,1]->[0,1])
        let pts_warp: Vec<Vec<f64>> = (0..=n)
            .map(|k| {
                let s = (k as f64) / (n as f64);
                let u = 0.2_f64 * s + 0.8_f64 * s * s * s;
                curve(u)
            })
            .collect();

        let refs_unif: Vec<&[f64]> = pts_unif.iter().map(|v| v.as_slice()).collect();
        let refs_warp: Vec<&[f64]> = pts_warp.iter().map(|v| v.as_slice()).collect();

        let sig_u = PathSignature::from_path(&refs_unif, 3).expect("uniform sig failed");
        let sig_w = PathSignature::from_path(&refs_warp, 3).expect("warped sig failed");

        let diff = max_sig_diff(&sig_u, &sig_w);
        assert!(
            diff < 5e-4_f64,
            "signature not invariant under nonlinear time reparameterization: diff={diff:.3e}"
        );

        let log_u = sig_u.log_signature_depth2().expect("log sig u failed");
        let log_w = sig_w.log_signature_depth2().expect("log sig w failed");
        for (a, b) in log_u.levy_area.iter().zip(log_w.levy_area.iter()) {
            assert!(
                (a - b).abs() < 5e-4_f64,
                "Levy area drifted under time warp: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_analytic_levy_area_of_unit_circle() {
        let n = 2000usize;
        // Counter-clockwise unit circle: enclosed signed area = +pi.
        let ccw: Vec<Vec<f64>> = (0..=n)
            .map(|k| {
                let th = 2.0_f64 * PI * (k as f64) / (n as f64);
                vec![th.cos(), th.sin()]
            })
            .collect();
        let ccw_refs: Vec<&[f64]> = ccw.iter().map(|v| v.as_slice()).collect();
        let log_ccw = PathSignature::from_path(&ccw_refs, 2)
            .expect("CCW circle sig failed")
            .log_signature_depth2()
            .expect("CCW log sig failed");
        assert!(
            (log_ccw.area(0, 1) - PI).abs() < 1e-4_f64,
            "CCW unit circle Levy area expected +pi ({PI:.6}), got {:.6}",
            log_ccw.area(0, 1)
        );
        assert!((log_ccw.area(1, 0) + PI).abs() < 1e-4_f64);
        assert!(log_ccw.drift[0].abs() < 1e-12_f64);
        assert!(log_ccw.drift[1].abs() < 1e-12_f64);

        // Clockwise unit circle: enclosed signed area = -pi.
        let cw: Vec<Vec<f64>> = (0..=n)
            .map(|k| {
                let th = -2.0_f64 * PI * (k as f64) / (n as f64);
                vec![th.cos(), th.sin()]
            })
            .collect();
        let cw_refs: Vec<&[f64]> = cw.iter().map(|v| v.as_slice()).collect();
        let log_cw = PathSignature::from_path(&cw_refs, 2)
            .expect("CW circle sig failed")
            .log_signature_depth2()
            .expect("CW log sig failed");
        assert!(
            (log_cw.area(0, 1) + PI).abs() < 1e-4_f64,
            "CW unit circle Levy area expected -pi ({:.6}), got {:.6}",
            -PI,
            log_cw.area(0, 1)
        );
    }

    #[test]
    fn test_signature_jepa_predictor_order_of_events_trajectory() {
        // Construct two families of 2D trajectories whose 5-point context windows ALL start and
        // end at (0, 0) with identical unordered waypoints, differing ONLY in traversal order
        // (CCW loop -> future target (+1.5, +0.5) vs CW loop -> future target (-1.5, -0.5)),
        // scaled by varying loop radii so the future state depends linearly on the signed Levy area!
        let mut train_trajs: Vec<Vec<Vec<f64>>> = Vec::new();
        for &radius in &[0.6_f64, 0.85_f64, 1.0_f64, 1.25_f64, 1.5_f64] {
            // CCW square loop: area = +radius^2
            let area = radius * radius;
            let ccw = vec![
                vec![0.0_f64, 0.0_f64],
                vec![radius, 0.0_f64],
                vec![radius, radius],
                vec![0.0_f64, radius],
                vec![0.0_f64, 0.0_f64],
                vec![1.5_f64 * area, 0.5_f64 * area],
            ];
            // CW square loop: area = -radius^2
            let cw = vec![
                vec![0.0_f64, 0.0_f64],
                vec![0.0_f64, radius],
                vec![radius, radius],
                vec![radius, 0.0_f64],
                vec![0.0_f64, 0.0_f64],
                vec![-1.5_f64 * area, -0.5_f64 * area],
            ];
            train_trajs.push(ccw);
            train_trajs.push(cw);
        }

        let predictor = SignatureJepaPredictor::fit(&train_trajs, 5, 1, 1e-8_f64)
            .expect("SignatureJepaPredictor fit failed");

        // Evaluate on unseen radius r = 1.1 (both CCW and CW loops ending at identical (0, 0)!).
        let r_test = 1.1_f64;
        let area_test = r_test * r_test;
        let test_ccw = vec![
            vec![0.0_f64, 0.0_f64],
            vec![r_test, 0.0_f64],
            vec![r_test, r_test],
            vec![0.0_f64, r_test],
            vec![0.0_f64, 0.0_f64],
        ];
        let test_cw = vec![
            vec![0.0_f64, 0.0_f64],
            vec![0.0_f64, r_test],
            vec![r_test, r_test],
            vec![r_test, 0.0_f64],
            vec![0.0_f64, 0.0_f64],
        ];

        let pred_ccw = predictor
            .predict_next(&test_ccw)
            .expect("predict_next CCW failed");
        let pred_cw = predictor
            .predict_next(&test_cw)
            .expect("predict_next CW failed");

        assert!(
            (pred_ccw[0] - 1.5_f64 * area_test).abs() < 1e-4_f64
                && (pred_ccw[1] - 0.5_f64 * area_test).abs() < 1e-4_f64,
            "CCW order-of-events prediction inaccurate: {pred_ccw:?}"
        );
        assert!(
            (pred_cw[0] + 1.5_f64 * area_test).abs() < 1e-4_f64
                && (pred_cw[1] + 0.5_f64 * area_test).abs() < 1e-4_f64,
            "CW order-of-events prediction inaccurate: {pred_cw:?}"
        );
    }
}
