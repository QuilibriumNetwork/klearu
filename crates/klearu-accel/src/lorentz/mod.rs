//! System Q: Hyperbolic / Lorentz Manifold Linear Algebra $\mathbb{H}^d_k \subset \mathbb{R}^{d+1}$
//! for `Lorentz-JEPA` / `H-JEPA`.
//!
//! Uses the upper sheet of the two-sheeted hyperboloid of constant negative sectional curvature
//! $-k$ ($k > 0$, radius $1/\sqrt{k}$):
//!
//! $$\mathbb{H}^d_k = \left\{ x = (x_0, x_1, \dots, x_d) \in \mathbb{R}^{d+1} :
//! \langle x, x \rangle_{\mathcal{L}} = -x_0^2 + \sum_{i=1}^{d} x_i^2 = -\frac{1}{k},\;
//! x_0 > 0 \right\}.$$
//!
//! Provides `f64` exact Riemannian geometric primitives:
//! - [`minkowski_dot`], [`project_hyperboloid`], [`origin`], [`project_tangent`], [`riemannian_grad`]
//! - Cancellation-free [`lorentz_distance`], [`exp_map`], [`log_map`], and exact closed-form
//!   [`parallel_transport`]
//! - Exact $SO^+(d, 1)$ relativistic [`lorentz_boost`]
//! - Closed-form [`einstein_midpoint`] (weighted Lorentzian / Klein-Einstein centroid)
//! - Exact horospherical [`busemann_horosphere_projection`]
//! - Fully hyperbolic neural layers [`LorentzLinear`] (Chen et al. 2022) and [`LorentzAttention`]
//!   that stay strictly on $\mathbb{H}^d_k$ without exponential/logarithmic tangent-space drift,
//!   along with `f32` conversion helpers for vision / JEPA crates.

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG for reproducible layer initialization without external crates.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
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
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
    }
}

/// Minkowski bilinear form $\langle x, y \rangle_{\mathcal{L}} = -x_0 y_0 + \sum_{i \ge 1} x_i y_i$.
///
/// # Panics
/// Panics if `x.len() != y.len()` or `x.is_empty()`.
#[inline]
pub fn minkowski_dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "minkowski_dot length mismatch");
    assert!(!x.is_empty(), "minkowski_dot requires non-empty vectors");
    let mut acc = -x[0] * y[0];
    for i in 1..x.len() {
        acc += x[i] * y[i];
    }
    acc
}

/// Project an ambient point `x ∈ R^{d+1}` onto the upper hyperboloid $\mathbb{H}^d_k$ by keeping
/// its spatial coordinates `x[1..]` and setting $x_0 = \sqrt{1/k + \|x_{\text{space}}\|_2^2}$.
///
/// # Panics
/// Panics if `x.is_empty()` or `k <= 0.0` or `!k.is_finite()`.
pub fn project_hyperboloid(x: &[f64], k: f64) -> Vec<f64> {
    assert!(!x.is_empty(), "project_hyperboloid requires non-empty vector");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let mut out = x.to_vec();
    let mut space_sq = 0.0_f64;
    for &xi in &x[1..] {
        space_sq += xi * xi;
    }
    out[0] = (1.0_f64 / k + space_sq).sqrt();
    out
}

/// Hyperboloid origin $o = (1/\sqrt{k}, 0, \dots, 0) \in \mathbb{H}^{\text{space\_dim}}_k$.
///
/// # Panics
/// Panics if `k <= 0.0` or `!k.is_finite()`.
pub fn origin(space_dim: usize, k: f64) -> Vec<f64> {
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");
    let mut out = vec![0.0_f64; space_dim + 1];
    out[0] = (1.0_f64 / k).sqrt();
    out
}

/// Orthogonal projection of an ambient vector `v ∈ R^{d+1}` onto the tangent space
/// $T_x \mathbb{H}^d_k = \{ u : \langle x, u \rangle_{\mathcal{L}} = 0 \}$:
/// $\operatorname{proj}_x(v) = v + k \langle x, v \rangle_{\mathcal{L}} x$.
///
/// # Panics
/// Panics if `x.len() != v.len()`, `x.is_empty()`, or `k <= 0.0`.
pub fn project_tangent(x: &[f64], v: &[f64], k: f64) -> Vec<f64> {
    assert_eq!(x.len(), v.len(), "project_tangent length mismatch");
    assert!(!x.is_empty(), "project_tangent requires non-empty vectors");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let scale = k * minkowski_dot(x, v);
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(v[i] + scale * x[i]);
    }
    out
}

/// Convert an ambient Euclidean gradient `euc_grad` at $x \in \mathbb{H}^d_k$ into the intrinsic
/// Riemannian gradient in $T_x \mathbb{H}^d_k$ by applying the inverse Minkowski metric
/// $\operatorname{diag}(-1, 1, \dots, 1)$ followed by [`project_tangent`].
pub fn riemannian_grad(x: &[f64], euc_grad: &[f64], k: f64) -> Vec<f64> {
    assert_eq!(x.len(), euc_grad.len(), "riemannian_grad length mismatch");
    assert!(!x.is_empty(), "riemannian_grad requires non-empty vectors");

    let mut mink_grad = euc_grad.to_vec();
    mink_grad[0] = -mink_grad[0];
    project_tangent(x, &mink_grad, k)
}

/// Exact geodesic distance $d_k(x, y) = \frac{1}{\sqrt{k}} \operatorname{acosh}(-k \langle x, y \rangle_{\mathcal{L}})$
/// on $\mathbb{H}^d_k$, using a cancellation-free `asinh` branch for closely spaced points.
///
/// # Panics
/// Panics if `x.len() != y.len()`, `x.is_empty()`, or `k <= 0.0`.
pub fn lorentz_distance(x: &[f64], y: &[f64], k: f64) -> f64 {
    assert_eq!(x.len(), y.len(), "lorentz_distance length mismatch");
    assert!(!x.is_empty(), "lorentz_distance requires non-empty vectors");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let alpha = -k * minkowski_dot(x, y);
    let inv_sqrt_k = 1.0_f64 / k.sqrt();

    if alpha < 1.0_f64 + 1e-6_f64 {
        // Cancellation-free exact identity:
        // -k <x, y>_L - 1 = (k / 2) * <x - y, x - y>_L, and acosh(1 + u) = 2 asinh(sqrt(u / 2)).
        let dt = x[0] - y[0];
        let mut diff_mink = -dt * dt;
        for i in 1..x.len() {
            let ds = x[i] - y[i];
            diff_mink += ds * ds;
        }
        let arg = (0.25_f64 * k * diff_mink.max(0.0_f64)).sqrt();
        2.0_f64 * arg.asinh() * inv_sqrt_k
    } else {
        alpha.max(1.0_f64).acosh() * inv_sqrt_k
    }
}

/// Exponential map $\exp_x(v) \in \mathbb{H}^d_k$ moving along the geodesic from `x` with initial
/// tangent velocity `v ∈ T_x H^d_k`.
///
/// Uses a 4th-order Taylor expansion when $\sqrt{k}\|v\|_{\mathcal{L}} < 10^{-7}$ and re-projects
/// $x_0$ onto the hyperboloid to prevent floating-point drift at large step norms.
pub fn exp_map(x: &[f64], v: &[f64], k: f64) -> Vec<f64> {
    assert_eq!(x.len(), v.len(), "exp_map length mismatch");
    assert!(!x.is_empty(), "exp_map requires non-empty vectors");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let v_norm_sq = minkowski_dot(v, v).max(0.0_f64);
    let sqrt_k = k.sqrt();
    let theta = sqrt_k * v_norm_sq.sqrt();

    let (c_x, c_v) = if theta < 1e-7_f64 {
        let t2 = theta * theta;
        let t4 = t2 * t2;
        (
            1.0_f64 + 0.5_f64 * t2 + t4 / 24.0_f64,
            1.0_f64 + t2 / 6.0_f64 + t4 / 120.0_f64,
        )
    } else {
        (theta.cosh(), theta.sinh() / theta)
    };

    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(c_x * x[i] + c_v * v[i]);
    }
    project_hyperboloid(&out, k)
}

/// Logarithmic map $\log_x(y) \in T_x \mathbb{H}^d_k$, the exact inverse of [`exp_map`].
///
/// Satisfies $\exp_x(\log_x(y)) = y$, $\langle x, \log_x(y) \rangle_{\mathcal{L}} = 0$, and
/// $\|\log_x(y)\|_{\mathcal{L}} = d_k(x, y)$.
pub fn log_map(x: &[f64], y: &[f64], k: f64) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "log_map length mismatch");
    assert!(!x.is_empty(), "log_map requires non-empty vectors");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let alpha = -k * minkowski_dot(x, y);
    let sqrt_k = k.sqrt();
    let d = lorentz_distance(x, y, k);
    let theta = sqrt_k * d;

    if theta < 1e-7_f64 {
        // Cancellation-free small-distance branch:
        // y - alpha * x = (y - x) - (alpha - 1) * x, with alpha - 1 = 0.5 * k * <x - y, x - y>_L.
        let dt = x[0] - y[0];
        let mut diff_mink = -dt * dt;
        for i in 1..x.len() {
            let ds = x[i] - y[i];
            diff_mink += ds * ds;
        }
        let alpha_minus_1 = 0.5_f64 * k * diff_mink.max(0.0_f64);
        let t2 = theta * theta;
        let coeff = 1.0_f64 - t2 / 6.0_f64 + (7.0_f64 / 360.0_f64) * t2 * t2;
        let mut out = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            out.push(coeff * ((y[i] - x[i]) - alpha_minus_1 * x[i]));
        }
        out
    } else {
        let coeff = theta / theta.sinh();
        let mut out = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            out.push(coeff * (y[i] - alpha * x[i]));
        }
        out
    }
}

/// Exact closed-form parallel transport $\operatorname{PT}_{x \to y}(v) \in T_y \mathbb{H}^d_k$
/// along the unique geodesic from `x` to `y`:
///
/// $$\operatorname{PT}_{x \to y}(v) = v + \frac{k \langle y, v \rangle_{\mathcal{L}}}{1 - k \langle x, y \rangle_{\mathcal{L}}} (x + y).$$
///
/// Preserves both tangency ($\langle y, \operatorname{PT}(v) \rangle_{\mathcal{L}} = 0$) and the
/// Minkowski inner product ($\langle \operatorname{PT}(u), \operatorname{PT}(v) \rangle_{\mathcal{L}} = \langle u, v \rangle_{\mathcal{L}}$).
pub fn parallel_transport(x: &[f64], y: &[f64], v: &[f64], k: f64) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "parallel_transport x/y length mismatch");
    assert_eq!(x.len(), v.len(), "parallel_transport x/v length mismatch");
    assert!(!x.is_empty(), "parallel_transport requires non-empty vectors");
    assert!(k.is_finite() && k > 0.0_f64, "curvature k must be > 0, got {k}");

    let denom = 1.0_f64 - k * minkowski_dot(x, y);
    let coeff = (k * minkowski_dot(y, v)) / denom;

    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(v[i] + coeff * (x[i] + y[i]));
    }
    out
}

/// Exact $SO^+(d, 1)$ relativistic Lorentz boost by spatial velocity `velocity ∈ R^d` (`||v||_2 < 1`).
///
/// Preserves the hyperboloid $\mathbb{H}^d_k$ (`<Bx, Bx>_L == -1/k`) and acts as an exact global
/// isometry (`d_k(Bx, By) == d_k(x, y)`).
pub fn lorentz_boost(x: &[f64], velocity: &[f64], k: f64) -> Result<Vec<f64>, String> {
    if !k.is_finite() || k <= 0.0_f64 {
        return Err(format!("curvature k must be finite and > 0, got {k}"));
    }
    if x.len() != velocity.len() + 1 {
        return Err(format!(
            "lorentz_boost expects x.len() == velocity.len() + 1, got {} vs {}",
            x.len(),
            velocity.len()
        ));
    }

    let v_sq: f64 = velocity.iter().map(|&vi| vi * vi).sum();
    if !v_sq.is_finite() || v_sq >= 1.0_f64 {
        return Err(format!(
            "lorentz_boost requires ||velocity||_2 < 1, got ||v||^2 = {v_sq}"
        ));
    }

    let gamma = 1.0_f64 / (1.0_f64 - v_sq).sqrt();
    // Exact cancellation-free identity: (gamma - 1) / v^2 = gamma^2 / (gamma + 1).
    let alpha = (gamma * gamma) / (gamma + 1.0_f64);

    let mut v_dot_xs = 0.0_f64;
    for i in 0..velocity.len() {
        v_dot_xs += velocity[i] * x[i + 1];
    }

    let mut out = Vec::with_capacity(x.len());
    out.push(gamma * (x[0] + v_dot_xs));
    let spatial_coeff = alpha * v_dot_xs + gamma * x[0];
    for i in 0..velocity.len() {
        out.push(x[i + 1] + spatial_coeff * velocity[i]);
    }
    Ok(out)
}

/// Closed-form weighted hyperbolic centroid (Lorentzian / Einstein midpoint) on $\mathbb{H}^d_k$:
///
/// $$\mu = \frac{\sum_i w_i x_i}{\sqrt{-k \left\langle \sum_i w_i x_i, \sum_i w_i x_i \right\rangle_{\mathcal{L}}}}.$$
///
/// Requires `points.len() == weights.len() >= 1`, non-negative weights with strictly positive sum,
/// and matching dimensions across all points.
pub fn einstein_midpoint(points: &[&[f64]], weights: &[f64], k: f64) -> Result<Vec<f64>, String> {
    if !k.is_finite() || k <= 0.0_f64 {
        return Err(format!("curvature k must be finite and > 0, got {k}"));
    }
    if points.is_empty() {
        return Err("einstein_midpoint requires at least one point".to_string());
    }
    if points.len() != weights.len() {
        return Err(format!(
            "points length ({}) must match weights length ({})",
            points.len(),
            weights.len()
        ));
    }
    let dim = points[0].len();
    if dim == 0 {
        return Err("points must be non-empty".to_string());
    }

    let mut sum = vec![0.0_f64; dim];
    let mut weight_sum = 0.0_f64;
    for (idx, (&pt, &w)) in points.iter().zip(weights.iter()).enumerate() {
        if pt.len() != dim {
            return Err(format!(
                "point {idx} has dimension {}, expected {dim}",
                pt.len()
            ));
        }
        if !w.is_finite() || w < 0.0_f64 {
            return Err(format!("weight {idx} must be finite and >= 0, got {w}"));
        }
        weight_sum += w;
        for c in 0..dim {
            sum[c] += w * pt[c];
        }
    }

    if weight_sum <= 0.0_f64 {
        return Err("einstein_midpoint requires positive total weight".to_string());
    }

    let neg_k_norm_sq = -k * minkowski_dot(&sum, &sum);
    if !neg_k_norm_sq.is_finite() || neg_k_norm_sq <= 0.0_f64 {
        return Err(format!(
            "weighted sum is not time-like on H^d_k (-k <s, s>_L = {neg_k_norm_sq})"
        ));
    }

    let inv_scale = 1.0_f64 / neg_k_norm_sq.sqrt();
    for v in &mut sum {
        *v *= inv_scale;
    }
    Ok(sum)
}

/// Signed Busemann horosphere projection for point $x \in \mathbb{H}^d_k$ along ideal boundary
/// direction `unit_dir ∈ S^{d-1}`:
///
/// $$b_{\hat{u}}(x) = \frac{1}{\sqrt{k}} \ln\left(-\sqrt{k}\langle x, (1, \hat{u}) \rangle_{\mathcal{L}}\right).$$
///
/// Normalized so $b_{\hat{u}}(\text{origin}) = 0$ and changes at exact unit speed along geodesics
/// asymptotic to $\hat{u}$. Uses a cancellation-free identity for $x_0 - \langle x_s, \hat{u} \rangle$.
pub fn busemann_horosphere_projection(
    x: &[f64],
    unit_dir: &[f64],
    k: f64,
) -> Result<f64, String> {
    if !k.is_finite() || k <= 0.0_f64 {
        return Err(format!("curvature k must be finite and > 0, got {k}"));
    }
    if x.len() != unit_dir.len() + 1 {
        return Err(format!(
            "busemann_horosphere_projection expects x.len() == unit_dir.len() + 1, got {} vs {}",
            x.len(),
            unit_dir.len()
        ));
    }
    if !x[0].is_finite() || x[0] <= 0.0_f64 {
        return Err(format!(
            "point x must lie on the upper sheet (x_0 > 0), got x_0 = {}",
            x[0]
        ));
    }

    let dir_norm_sq: f64 = unit_dir.iter().map(|&u| u * u).sum();
    if !dir_norm_sq.is_finite() || dir_norm_sq <= 0.0_f64 {
        return Err("unit_dir must have positive finite norm".to_string());
    }
    let inv_dir_norm = 1.0_f64 / dir_norm_sq.sqrt();

    let mut proj = 0.0_f64;
    let mut xs_sq = 0.0_f64;
    for i in 0..unit_dir.len() {
        let u_hat = unit_dir[i] * inv_dir_norm;
        let xsi = x[i + 1];
        proj += xsi * u_hat;
        xs_sq += xsi * xsi;
    }

    // Cancellation-free evaluation of `x_0 - <x_s, u_hat>`:
    // When `proj > 0`, x_0 - proj = (1/k + ||x_s||^2 - proj^2) / (x_0 + proj).
    let neg_inner = if proj > 0.0_f64 {
        let perp_sq = (xs_sq - proj * proj).max(0.0_f64);
        (1.0_f64 / k + perp_sq) / (x[0] + proj)
    } else {
        x[0] - proj
    };

    if neg_inner <= 0.0_f64 || !neg_inner.is_finite() {
        return Err(format!(
            "point x is not inside the upper light cone (-<x, (1, u)>_L = {neg_inner})"
        ));
    }

    let sqrt_k = k.sqrt();
    Ok((sqrt_k * neg_inner).ln() / sqrt_k)
}

/// Convert an `f32` vector into a validated `f64` point on $\mathbb{H}^d_k$.
pub fn f32_to_hyperboloid_f64(x: &[f32], k: f64) -> Vec<f64> {
    let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    project_hyperboloid(&x64, k)
}

/// Convert an `f64` hyperboloid point back to `f32` for downstream vision / JEPA crates.
pub fn hyperboloid_f64_to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Fully Hyperbolic Linear Layer (Chen et al. 2022) mapping $\mathbb{H}^{d_{\text{in}}}_k \to \mathbb{H}^{d_{\text{out}}}_k$
/// directly on the hyperboloid without exponential/logarithmic tangent-space drift.
///
/// Computes spatial coordinates $z_s = W x + b \in \mathbb{R}^{d_{\text{out}}}$ (acting on all
/// $d_{\text{in}} + 1$ coordinates including $x_0$, thereby subsuming Lorentz boosts and rotations)
/// and sets $y_0 = \sqrt{1/k + \|z_s\|_2^2}$ so $y = (y_0, z_s) \in \mathbb{H}^{d_{\text{out}}}_k$
/// identically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LorentzLinear {
    pub in_space_dim: usize,
    pub out_space_dim: usize,
    pub k: f64,
    /// Row-major weight matrix `[out_space_dim, in_space_dim + 1]`.
    pub weight: Vec<f64>,
    /// Bias vector `[out_space_dim]`.
    pub bias: Vec<f64>,
}

impl LorentzLinear {
    /// Construct a `LorentzLinear` layer from explicit weight and bias buffers.
    pub fn from_weights(
        in_space_dim: usize,
        out_space_dim: usize,
        k: f64,
        weight: Vec<f64>,
        bias: Vec<f64>,
    ) -> Result<Self, String> {
        if in_space_dim == 0 || out_space_dim == 0 {
            return Err("LorentzLinear dimensions must be >= 1".to_string());
        }
        if !k.is_finite() || k <= 0.0_f64 {
            return Err(format!("curvature k must be finite and > 0, got {k}"));
        }
        let expected_w = out_space_dim * (in_space_dim + 1);
        if weight.len() != expected_w {
            return Err(format!(
                "weight length {} does not match out_space_dim * (in_space_dim + 1) = {expected_w}",
                weight.len()
            ));
        }
        if bias.len() != out_space_dim {
            return Err(format!(
                "bias length {} does not match out_space_dim = {out_space_dim}",
                bias.len()
            ));
        }
        Ok(Self {
            in_space_dim,
            out_space_dim,
            k,
            weight,
            bias,
        })
    }

    /// Deterministically initialize a `LorentzLinear` layer with small Xavier-scaled Gaussian
    /// weights (SplitMix64 + Box-Muller) and zero bias.
    pub fn new_random(
        in_space_dim: usize,
        out_space_dim: usize,
        k: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if in_space_dim == 0 || out_space_dim == 0 {
            return Err("LorentzLinear dimensions must be >= 1".to_string());
        }
        if !k.is_finite() || k <= 0.0_f64 {
            return Err(format!("curvature k must be finite and > 0, got {k}"));
        }

        let in_amb = in_space_dim + 1;
        let std_dev = 0.5_f64 / (in_amb as f64).sqrt();
        let mut rng = SplitMix64::new(seed);
        let mut weight = Vec::with_capacity(out_space_dim * in_amb);
        for _ in 0..(out_space_dim * in_amb) {
            weight.push(rng.next_normal_f64() * std_dev);
        }
        let bias = vec![0.0_f64; out_space_dim];
        Ok(Self {
            in_space_dim,
            out_space_dim,
            k,
            weight,
            bias,
        })
    }

    /// Forward map $x \in \mathbb{H}^{d_{\text{in}}}_k \mapsto y \in \mathbb{H}^{d_{\text{out}}}_k$.
    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        let in_amb = self.in_space_dim + 1;
        if x.len() != in_amb {
            return Err(format!(
                "LorentzLinear input length {} does not match in_space_dim + 1 = {in_amb}",
                x.len()
            ));
        }

        let mut out = vec![0.0_f64; self.out_space_dim + 1];
        let mut space_sq = 0.0_f64;
        for o in 0..self.out_space_dim {
            let row_off = o * in_amb;
            let mut acc = self.bias[o];
            for i in 0..in_amb {
                acc += self.weight[row_off + i] * x[i];
            }
            out[o + 1] = acc;
            space_sq += acc * acc;
        }
        out[0] = (1.0_f64 / self.k + space_sq).sqrt();
        Ok(out)
    }

    /// Convenience `f32` wrapper that projects `x` to `f64` on $\mathbb{H}^{d_{\text{in}}}_k$,
    /// applies [`LorentzLinear::forward`], and returns `f32`.
    pub fn forward_f32(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let in_amb = self.in_space_dim + 1;
        if x.len() != in_amb {
            return Err(format!(
                "LorentzLinear input length {} does not match in_space_dim + 1 = {in_amb}",
                x.len()
            ));
        }
        let x64 = f32_to_hyperboloid_f64(x, self.k);
        let y64 = self.forward(&x64)?;
        Ok(hyperboloid_f64_to_f32(&y64))
    }
}

/// Hyperbolic Multi-Token Attention layer for `Lorentz-JEPA` / `H-JEPA`.
///
/// Computes pairwise attention logits $s_{ij} = -\beta \, d_k(q_i, k_j)^2 + \text{bias}$ using
/// exact geodesic distances on $\mathbb{H}^d_k$, normalizes with softmax over keys $j$, and
/// aggregates values $v_j \in \mathbb{H}^d_k$ via [`einstein_midpoint`], guaranteeing outputs
/// remain strictly on $\mathbb{H}^d_k$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LorentzAttention {
    pub q_proj: LorentzLinear,
    pub k_proj: LorentzLinear,
    pub v_proj: LorentzLinear,
    pub k: f64,
    /// Inverse temperature $\beta > 0$ scaling squared Lorentzian distance.
    pub beta: f64,
    /// Optional additive logit bias.
    pub bias: f64,
}

impl LorentzAttention {
    /// Deterministically initialize a `LorentzAttention` block mapping sequences in
    /// $\mathbb{H}^{\text{in\_space\_dim}}_k$ to $\mathbb{H}^{\text{out\_space\_dim}}_k$.
    pub fn new_random(
        in_space_dim: usize,
        out_space_dim: usize,
        k: f64,
        beta: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if !beta.is_finite() || beta <= 0.0_f64 {
            return Err(format!("beta must be finite and > 0, got {beta}"));
        }
        let q_proj = LorentzLinear::new_random(in_space_dim, out_space_dim, k, seed)?;
        let k_proj = LorentzLinear::new_random(
            in_space_dim,
            out_space_dim,
            k,
            seed.wrapping_add(0x1000_0001),
        )?;
        let v_proj = LorentzLinear::new_random(
            in_space_dim,
            out_space_dim,
            k,
            seed.wrapping_add(0x2000_0002),
        )?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            k,
            beta,
            bias: 0.0_f64,
        })
    }

    /// Pure geometric hyperbolic attention directly on pre-projected points `(queries, keys, values)`
    /// lying on $\mathbb{H}^d_k$.
    pub fn attend_points(
        &self,
        queries: &[&[f64]],
        keys: &[&[f64]],
        values: &[&[f64]],
    ) -> Result<Vec<Vec<f64>>, String> {
        if keys.is_empty() || values.is_empty() {
            return Err("LorentzAttention requires non-empty keys and values".to_string());
        }
        if keys.len() != values.len() {
            return Err(format!(
                "keys length ({}) must match values length ({})",
                keys.len(),
                values.len()
            ));
        }

        let num_kv = keys.len();
        let mut outputs = Vec::with_capacity(queries.len());
        let mut logits = vec![0.0_f64; num_kv];
        let mut weights = vec![0.0_f64; num_kv];

        for (qi, &q) in queries.iter().enumerate() {
            if q.is_empty() {
                return Err(format!("query {qi} must be non-empty"));
            }
            let mut max_logit = f64::NEG_INFINITY;
            for (kj, &key) in keys.iter().enumerate() {
                if q.len() != key.len() {
                    return Err(format!(
                        "query {qi} dim {} does not match key {kj} dim {}",
                        q.len(),
                        key.len()
                    ));
                }
                let dist = lorentz_distance(q, key, self.k);
                let s = -self.beta * dist * dist + self.bias;
                logits[kj] = s;
                if s > max_logit {
                    max_logit = s;
                }
            }

            let mut exp_sum = 0.0_f64;
            for j in 0..num_kv {
                let w = (logits[j] - max_logit).exp();
                weights[j] = w;
                exp_sum += w;
            }
            let inv_sum = 1.0_f64 / exp_sum;
            for w in &mut weights {
                *w *= inv_sum;
            }

            outputs.push(einstein_midpoint(values, &weights, self.k)?);
        }

        Ok(outputs)
    }

    /// Full self-attention forward pass: projects `tokens` through `q_proj`, `k_proj`, `v_proj`
    /// and aggregates via [`LorentzAttention::attend_points`].
    pub fn forward(&self, tokens: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut qs = Vec::with_capacity(tokens.len());
        let mut ks = Vec::with_capacity(tokens.len());
        let mut vs = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            qs.push(self.q_proj.forward(tok)?);
            ks.push(self.k_proj.forward(tok)?);
            vs.push(self.v_proj.forward(tok)?);
        }
        let q_refs: Vec<&[f64]> = qs.iter().map(Vec::as_slice).collect();
        let k_refs: Vec<&[f64]> = ks.iter().map(Vec::as_slice).collect();
        let v_refs: Vec<&[f64]> = vs.iter().map(Vec::as_slice).collect();
        self.attend_points(&q_refs, &k_refs, &v_refs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_hyperboloid_point(space_dim: usize, k: f64, scale: f64, rng: &mut SplitMix64) -> Vec<f64> {
        let mut x = vec![0.0_f64; space_dim + 1];
        for xi in &mut x[1..] {
            *xi = rng.next_normal_f64() * scale;
        }
        project_hyperboloid(&x, k)
    }

    fn assert_on_hyperboloid(x: &[f64], k: f64, tol: f64) {
        let constraint = (minkowski_dot(x, x) + 1.0_f64 / k).abs();
        assert!(
            constraint < tol && x[0] > 0.0_f64,
            "point not on H^d_{k}: <x, x>_L + 1/k = {constraint}, x_0 = {}",
            x[0]
        );
    }

    #[test]
    fn test_hyperboloid_constraint_and_exp_log_roundtrip() {
        let mut rng = SplitMix64::new(101);
        for &k in &[1.0_f64, 2.5_f64] {
            let o = origin(6, k);
            assert_on_hyperboloid(&o, k, 1e-12_f64);

            for _ in 0..8 {
                let x = random_hyperboloid_point(6, k, 0.8_f64, &mut rng);
                let y = random_hyperboloid_point(6, k, 0.8_f64, &mut rng);
                assert_on_hyperboloid(&x, k, 1e-12_f64);
                assert_on_hyperboloid(&y, k, 1e-12_f64);

                let v = log_map(&x, &y, k);
                // Check tangency: <x, log_x(y)>_L == 0.
                assert!(minkowski_dot(&x, &v).abs() < 1e-11_f64);

                // Check ||log_x(y)||_L == d_k(x, y).
                let v_norm = minkowski_dot(&v, &v).max(0.0_f64).sqrt();
                let dist = lorentz_distance(&x, &y, k);
                assert!((v_norm - dist).abs() < 1e-10_f64);

                // Check exp_x(log_x(y)) == y.
                let y_rec = exp_map(&x, &v, k);
                assert_on_hyperboloid(&y_rec, k, 1e-12_f64);
                let max_err = y
                    .iter()
                    .zip(y_rec.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-10_f64,
                    "exp(log(y)) mismatch {max_err} for k={k}"
                );
            }

            // Near-zero distance Taylor branch.
            let x = random_hyperboloid_point(6, k, 0.5_f64, &mut rng);
            let mut raw = vec![0.0_f64; 7];
            for r in &mut raw {
                *r = rng.next_normal_f64() * 1e-9_f64;
            }
            let tiny_v = project_tangent(&x, &raw, k);
            let y_near = exp_map(&x, &tiny_v, k);
            let v_rec = log_map(&x, &y_near, k);
            let tiny_err = tiny_v
                .iter()
                .zip(v_rec.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(tiny_err < 1e-12_f64, "tiny exp/log mismatch {tiny_err}");
        }
    }

    #[test]
    fn test_lorentz_boost_is_exact_isometry() {
        let mut rng = SplitMix64::new(202);
        for &k in &[1.0_f64, 2.5_f64] {
            let x = random_hyperboloid_point(5, k, 1.0_f64, &mut rng);
            let y = random_hyperboloid_point(5, k, 1.0_f64, &mut rng);
            let vel = [0.3_f64, -0.4_f64, 0.2_f64, 0.1_f64, -0.25_f64];

            let bx = lorentz_boost(&x, &vel, k).expect("boost x");
            let by = lorentz_boost(&y, &vel, k).expect("boost y");
            assert_on_hyperboloid(&bx, k, 1e-11_f64);
            assert_on_hyperboloid(&by, k, 1e-11_f64);

            let d_before = lorentz_distance(&x, &y, k);
            let d_after = lorentz_distance(&bx, &by, k);
            assert!(
                (d_before - d_after).abs() < 1e-10_f64,
                "boost distance drift: before={d_before}, after={d_after}"
            );
        }
    }

    #[test]
    fn test_parallel_transport_preserves_inner_product_and_tangency() {
        let mut rng = SplitMix64::new(303);
        for &k in &[1.0_f64, 2.5_f64] {
            let x = random_hyperboloid_point(5, k, 0.9_f64, &mut rng);
            let y = random_hyperboloid_point(5, k, 0.9_f64, &mut rng);

            let raw_u: Vec<f64> = (0..6).map(|_| rng.next_normal_f64()).collect();
            let raw_v: Vec<f64> = (0..6).map(|_| rng.next_normal_f64()).collect();
            let u = project_tangent(&x, &raw_u, k);
            let v = project_tangent(&x, &raw_v, k);

            let pt_u = parallel_transport(&x, &y, &u, k);
            let pt_v = parallel_transport(&x, &y, &v, k);

            // Tangency at y: <y, PT(u)>_L == 0 and <y, PT(v)>_L == 0.
            assert!(minkowski_dot(&y, &pt_u).abs() < 1e-11_f64);
            assert!(minkowski_dot(&y, &pt_v).abs() < 1e-11_f64);

            // Exact preservation of Minkowski inner product and norms.
            let uv_before = minkowski_dot(&u, &v);
            let uv_after = minkowski_dot(&pt_u, &pt_v);
            assert!(
                (uv_before - uv_after).abs() < 1e-11_f64,
                "PT inner product mismatch: before={uv_before}, after={uv_after}"
            );
            assert!((minkowski_dot(&u, &u) - minkowski_dot(&pt_u, &pt_u)).abs() < 1e-11_f64);

            // Riemannian gradient satisfies tangency and metric duality <grad_R, w>_L == <euc, w>.
            let euc: Vec<f64> = (0..6).map(|_| rng.next_normal_f64()).collect();
            let rgrad = riemannian_grad(&x, &euc, k);
            assert!(minkowski_dot(&x, &rgrad).abs() < 1e-11_f64);
            let lhs = minkowski_dot(&rgrad, &u);
            let rhs: f64 = euc.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
            assert!((lhs - rhs).abs() < 1e-11_f64);
        }
    }

    #[test]
    fn test_einstein_midpoint_and_busemann_projection() {
        let mut rng = SplitMix64::new(404);
        for &k in &[1.0_f64, 2.5_f64] {
            let x = random_hyperboloid_point(4, k, 0.9_f64, &mut rng);
            let y = random_hyperboloid_point(4, k, 0.9_f64, &mut rng);

            let mid = einstein_midpoint(&[x.as_slice(), y.as_slice()], &[0.5_f64, 0.5_f64], k)
                .expect("midpoint");
            assert_on_hyperboloid(&mid, k, 1e-12_f64);

            let d_xy = lorentz_distance(&x, &y, k);
            let d_xm = lorentz_distance(&x, &mid, k);
            let d_my = lorentz_distance(&mid, &y, k);
            assert!(
                (d_xm - 0.5_f64 * d_xy).abs() < 1e-10_f64,
                "d(x, mid)={d_xm} != 0.5*d(x, y)={}",
                0.5_f64 * d_xy
            );
            assert!(
                (d_my - 0.5_f64 * d_xy).abs() < 1e-10_f64,
                "d(mid, y)={d_my} != 0.5*d(x, y)={}",
                0.5_f64 * d_xy
            );

            // Busemann horosphere projection: 0 at origin, unit speed along geodesic to u_hat.
            let o = origin(4, k);
            let u_dir = [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64];
            let b_origin =
                busemann_horosphere_projection(&o, &u_dir, k).expect("busemann at origin");
            assert!(b_origin.abs() < 1e-12_f64);

            let t = 1.7_f64;
            let sqrt_k = k.sqrt();
            let gamma_t = vec![
                (sqrt_k * t).cosh() / sqrt_k,
                (sqrt_k * t).sinh() / sqrt_k,
                0.0_f64,
                0.0_f64,
                0.0_f64,
            ];
            let b_t = busemann_horosphere_projection(&gamma_t, &u_dir, k).expect("busemann at t");
            assert!((b_t + t).abs() < 1e-11_f64, "expected -{t}, got {b_t}");
        }
    }

    #[test]
    fn test_lorentz_linear_and_attention_stay_on_hyperboloid() {
        let mut rng = SplitMix64::new(505);
        for &k in &[1.0_f64, 2.5_f64] {
            let linear = LorentzLinear::new_random(6, 4, k, 11).expect("LorentzLinear");
            let x = random_hyperboloid_point(6, k, 1.0_f64, &mut rng);
            let y = linear.forward(&x).expect("linear forward");
            assert_eq!(y.len(), 5);
            assert_on_hyperboloid(&y, k, 1e-12_f64);

            // Check f32 helper roundtrip stays on hyperboloid within f32 precision.
            let x32 = hyperboloid_f64_to_f32(&x);
            let y32 = linear.forward_f32(&x32).expect("forward_f32");
            let y32_as_f64: Vec<f64> = y32.iter().map(|&v| v as f64).collect();
            assert_on_hyperboloid(&y32_as_f64, k, 1e-5_f64);

            // LorentzAttention over 5 tokens stays strictly on H^4_k.
            let attn = LorentzAttention::new_random(6, 4, k, 0.5_f64, 22).expect("LorentzAttention");
            let tokens: Vec<Vec<f64>> = (0..5)
                .map(|_| random_hyperboloid_point(6, k, 0.7_f64, &mut rng))
                .collect();
            let tok_refs: Vec<&[f64]> = tokens.iter().map(Vec::as_slice).collect();
            let out = attn.forward(&tok_refs).expect("attention forward");
            assert_eq!(out.len(), 5);
            for o in &out {
                assert_eq!(o.len(), 5);
                assert_on_hyperboloid(o, k, 1e-11_f64);
            }
        }
    }
}
