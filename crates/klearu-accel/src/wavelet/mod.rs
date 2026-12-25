//! System S: Chebyshev Spectral Wavelet Scattering & Band-Selective Diffusion Smoother.
//!
//! Operates matrix-free on 2D grids (`[H, W]` and `[C, H, W]` diffusion latents / images) using
//! the symmetric normalized 4-neighbor graph Laplacian:
//!
//! $$L = I - D^{-1/2} A D^{-1/2}, \qquad \operatorname{spec}(L) \subseteq [0, 2],$$
//!
//! and its rescaled Chebyshev operator $\tilde{L} = L - I$ with spectrum strictly in $[-1, 1]$.
//!
//! Provides:
//! - Matrix-free [`apply_normalized_grid_laplacian_2d`] and $O(K H W)$ three-term recurrence
//!   [`chebyshev_poly_apply_2d`].
//! - [`ChebyshevFilterBank`]: Jackson-damped Chebyshev polynomial approximation (via exact
//!   Gauss-Chebyshev cosine quadrature) of a smooth Meyer-like tight-frame dyadic filter bank
//!   $\{g_0(\lambda), \dots, g_J(\lambda)\}$ satisfying the exact partition of unity
//!   $\sum_{j=0}^{J} g_j(\lambda)^2 = 1$ across $\lambda \in [0, 2]$, enabling Parseval-stable
//!   analysis and adjoint frame synthesis on both 2D channels and `[C, H, W]` tensors.
//! - [`WaveletScattering2d`]: Zero-weight 2-layer **Mallat (2012) Spectral Scattering Transform**
//!   ($S_0, S_1, S_2$) with deformation- and translation-stable pooled descriptors.
//! - [`BandSelectiveDenoiser`]: Band-selective diffusion latent smoother that damps low/mid-band
//!   spectral error while strictly preserving high-frequency texture bands (solving the empirical
//!   SD 1.5 AMG smoothing blur failure mode), plus diagnostic [`laplacian_rms_2d`].

use serde::{Deserialize, Serialize};

/// Exact lookup table for $1 / \sqrt{\text{deg}}$ on a 4-neighbor 2D grid (`deg ∈ {0, 1, 2, 3, 4}`).
const INV_SQRT_DEG: [f64; 5] = [
    0.0_f64,
    1.0_f64,
    std::f64::consts::FRAC_1_SQRT_2,
    0.577_350_269_189_625_8_f64, // 1 / sqrt(3)
    0.5_f64,
];

/// Degree of pixel `(r, c)` in the undirected 4-neighbor `h × w` grid graph.
#[inline]
fn grid_degree(r: usize, c: usize, h: usize, w: usize) -> usize {
    usize::from(r > 0)
        + usize::from(r + 1 < h)
        + usize::from(c > 0)
        + usize::from(c + 1 < w)
}

/// Apply the matrix-free symmetric normalized 4-neighbor 2D grid Laplacian
/// $L = I - D^{-1/2} A D^{-1/2}$ to `src`, writing the result into `dst`.
///
/// The operator is symmetric ($\langle x, L y \rangle = \langle L x, y \rangle$) with spectrum
/// guaranteed inside $[0, 2]$ for every grid size `h >= 1, w >= 1`.
///
/// # Panics
/// Panics if `h == 0`, `w == 0`, `src.len() != h * w`, or `dst.len() != h * w`.
pub fn apply_normalized_grid_laplacian_2d(src: &[f32], dst: &mut [f32], h: usize, w: usize) {
    assert!(h >= 1 && w >= 1, "grid dimensions must be >= 1, got {h}x{w}");
    assert_eq!(src.len(), h * w, "src length must equal h * w");
    assert_eq!(dst.len(), h * w, "dst length must equal h * w");

    for r in 0..h {
        let row_off = r * w;
        for c in 0..w {
            let idx = row_off + c;
            let deg = grid_degree(r, c, h, w);
            if deg == 0 {
                dst[idx] = 0.0_f32;
                continue;
            }
            let mut nb_sum = 0.0_f64;
            if r > 0 {
                let d_nb = grid_degree(r - 1, c, h, w);
                nb_sum += (src[idx - w] as f64) * INV_SQRT_DEG[d_nb];
            }
            if r + 1 < h {
                let d_nb = grid_degree(r + 1, c, h, w);
                nb_sum += (src[idx + w] as f64) * INV_SQRT_DEG[d_nb];
            }
            if c > 0 {
                let d_nb = grid_degree(r, c - 1, h, w);
                nb_sum += (src[idx - 1] as f64) * INV_SQRT_DEG[d_nb];
            }
            if c + 1 < w {
                let d_nb = grid_degree(r, c + 1, h, w);
                nb_sum += (src[idx + 1] as f64) * INV_SQRT_DEG[d_nb];
            }
            dst[idx] = ((src[idx] as f64) - INV_SQRT_DEG[deg] * nb_sum) as f32;
        }
    }
}

/// Apply the rescaled operator $\tilde{L} = L - I = -D^{-1/2} A D^{-1/2}$ (spectrum in $[-1, 1]$)
/// in `f64` precision for stable high-order Chebyshev recurrence.
fn apply_rescaled_laplacian_2d_f64(src: &[f64], dst: &mut [f64], h: usize, w: usize) {
    debug_assert_eq!(src.len(), h * w);
    debug_assert_eq!(dst.len(), h * w);

    for r in 0..h {
        let row_off = r * w;
        for c in 0..w {
            let idx = row_off + c;
            let deg = grid_degree(r, c, h, w);
            if deg == 0 {
                // Isolated 1x1 pixel has L x = 0 => (L - I) x = -x (eigenvalue -1 in [-1, 1]).
                dst[idx] = -src[idx];
                continue;
            }
            let mut nb_sum = 0.0_f64;
            if r > 0 {
                let d_nb = grid_degree(r - 1, c, h, w);
                nb_sum += src[idx - w] * INV_SQRT_DEG[d_nb];
            }
            if r + 1 < h {
                let d_nb = grid_degree(r + 1, c, h, w);
                nb_sum += src[idx + w] * INV_SQRT_DEG[d_nb];
            }
            if c > 0 {
                let d_nb = grid_degree(r, c - 1, h, w);
                nb_sum += src[idx - 1] * INV_SQRT_DEG[d_nb];
            }
            if c + 1 < w {
                let d_nb = grid_degree(r, c + 1, h, w);
                nb_sum += src[idx + 1] * INV_SQRT_DEG[d_nb];
            }
            dst[idx] = -INV_SQRT_DEG[deg] * nb_sum;
        }
    }
}

/// Evaluate $p(\tilde{L}) x = \sum_{k=0}^{K} c_k T_k(\tilde{L}) x$ on a 2D `h × w` channel
/// using the exact three-term Chebyshev recurrence:
/// $T_0 = x$, $T_1 = \tilde{L} x$, $T_{k+1} = 2 \tilde{L} T_k - T_{k-1}$.
///
/// Runs in $O(K H W)$ time and $O(H W)$ memory using `f64` internal accumulation.
///
/// # Panics
/// Panics if `h == 0`, `w == 0`, or `src.len() != h * w`.
pub fn chebyshev_poly_apply_2d(src: &[f32], coeffs: &[f64], h: usize, w: usize) -> Vec<f32> {
    assert!(h >= 1 && w >= 1, "grid dimensions must be >= 1, got {h}x{w}");
    assert_eq!(src.len(), h * w, "src length must equal h * w");

    let n = h * w;
    if coeffs.is_empty() {
        return vec![0.0_f32; n];
    }

    let mut t_prev: Vec<f64> = src.iter().map(|&v| v as f64).collect();
    let c0 = coeffs[0];
    let mut acc: Vec<f64> = t_prev.iter().map(|&v| c0 * v).collect();

    if coeffs.len() == 1 {
        return acc.into_iter().map(|v| v as f32).collect();
    }

    let mut t_curr = vec![0.0_f64; n];
    apply_rescaled_laplacian_2d_f64(&t_prev, &mut t_curr, h, w);
    let c1 = coeffs[1];
    for i in 0..n {
        acc[i] += c1 * t_curr[i];
    }

    let mut t_next = vec![0.0_f64; n];
    for &ck in &coeffs[2..] {
        apply_rescaled_laplacian_2d_f64(&t_curr, &mut t_next, h, w);
        for i in 0..n {
            let val = 2.0_f64 * t_next[i] - t_prev[i];
            t_next[i] = val;
            acc[i] += ck * val;
        }
        std::mem::swap(&mut t_prev, &mut t_curr);
        std::mem::swap(&mut t_curr, &mut t_next);
    }

    acc.into_iter().map(|v| v as f32).collect()
}

/// Diagnostic helper computing the root-mean-square of the normalized 2D grid Laplacian
/// $\sqrt{\frac{1}{H W} \|L x\|_2^2}$, measuring high-frequency spatial texture energy.
///
/// # Panics
/// Panics if `h == 0`, `w == 0`, or `img.len() != h * w`.
pub fn laplacian_rms_2d(img: &[f32], h: usize, w: usize) -> f32 {
    let mut lap = vec![0.0_f32; h * w];
    apply_normalized_grid_laplacian_2d(img, &mut lap, h, w);
    let sum_sq: f64 = lap.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum_sq / ((h * w) as f64)).sqrt() as f32
}

/// Evaluate the ideal Meyer-like tight-frame spectral filter `g_band(lambda)` for `lambda ∈ [0, 2]`.
///
/// Defined in the uniform Chebyshev angular frequency coordinate $\phi = \arccos(1 - \lambda) \in [0, \pi]$
/// over monotonically increasing knots `phi_knots[0..=num_scales]`, satisfying
/// $\sum_{\text{band}=0}^{J} g_{\text{band}}(\lambda)^2 = 1$ identically everywhere on $[0, 2]$.
fn ideal_meyer_response(band: usize, lambda: f64, phi_knots: &[f64]) -> f64 {
    let num_scales = phi_knots.len() - 1;
    let phi = (1.0_f64 - lambda).clamp(-1.0_f64, 1.0_f64).acos();
    let half_pi = std::f64::consts::FRAC_PI_2;

    if band == 0 {
        if phi <= phi_knots[0] {
            1.0_f64
        } else if phi >= phi_knots[1] {
            0.0_f64
        } else {
            let u = (phi - phi_knots[0]) / (phi_knots[1] - phi_knots[0]);
            (half_pi * u).cos()
        }
    } else if band == num_scales {
        let a = phi_knots[num_scales - 1];
        let b = phi_knots[num_scales];
        if phi <= a {
            0.0_f64
        } else if phi >= b {
            1.0_f64
        } else {
            let u = (phi - a) / (b - a);
            (half_pi * u).sin()
        }
    } else {
        let a = phi_knots[band - 1];
        let mid = phi_knots[band];
        let b = phi_knots[band + 1];
        if phi <= a || phi >= b {
            0.0_f64
        } else if phi <= mid {
            let u = (phi - a) / (mid - a);
            (half_pi * u).sin()
        } else {
            let u = (phi - mid) / (b - mid);
            (half_pi * u).cos()
        }
    }
}

/// Kernel Polynomial Method (Weiße et al. 2006) Jackson damping factor $g_k^J$ for degree `poly_order`
/// ($M = \text{poly\_order} + 2$, strictly positive for all $0 \le k \le \text{poly\_order}$ and
/// eliminating Gibbs overshoot).
fn jackson_damping_factor(k: usize, poly_order: usize) -> f64 {
    let m = (poly_order + 2) as f64;
    let kf = k as f64;
    let alpha = std::f64::consts::PI / m;
    let angle = alpha * kf;
    ((m - kf) * angle.cos() + angle.sin() * (alpha.cos() / alpha.sin())) / m
}

/// Jackson-damped Chebyshev polynomial approximation of a Meyer-like tight-frame dyadic spectral
/// filter bank $\{g_0(\lambda), g_1(\lambda), \dots, g_J(\lambda)\}$ on $\lambda \in [0, 2]$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChebyshevFilterBank {
    num_scales: usize,
    poly_order: usize,
    /// Chebyshev coefficients `coeffs[band][k]` for `band = 0..=num_scales`, `k = 0..=poly_order`.
    coeffs: Vec<Vec<f64>>,
    /// Angular frequency knots $\phi_0 < \phi_1 < \dots < \phi_J$ in $(0, \pi)$.
    phi_knots: Vec<f64>,
}

impl ChebyshevFilterBank {
    /// Construct a tight-frame Chebyshev filter bank with `num_scales` detail bands (`J >= 1`,
    /// yielding `J + 1` total bands from lowest frequency `0` to highest texture frequency `J`)
    /// and Chebyshev polynomial degree `poly_order` (`K >= 2`).
    pub fn new(num_scales: usize, poly_order: usize) -> Result<Self, String> {
        if num_scales == 0 {
            return Err("ChebyshevFilterBank requires num_scales >= 1".to_string());
        }
        if poly_order < 2 {
            return Err(format!(
                "ChebyshevFilterBank requires poly_order >= 2, got {poly_order}"
            ));
        }

        // Quasi-dyadic knots in angular coordinate phi = acos(1 - lambda) ∈ (0, pi).
        let denom = (num_scales + 1) as f64;
        let phi_knots: Vec<f64> = (0..=num_scales)
            .map(|m| std::f64::consts::PI * (((m as f64) + 0.5_f64) / denom).powf(1.35_f64))
            .collect();

        // Exact Gauss-Chebyshev cosine quadrature on M_quad nodes.
        let m_quad = (2 * poly_order + 1).max(256);
        let inv_m = 1.0_f64 / (m_quad as f64);
        let two_inv_m = 2.0_f64 * inv_m;

        let thetas: Vec<f64> = (0..m_quad)
            .map(|m| std::f64::consts::PI * ((m as f64) + 0.5_f64) * inv_m)
            .collect();
        let lambdas: Vec<f64> = thetas.iter().map(|&th| 1.0_f64 + th.cos()).collect();
        let jackson: Vec<f64> = (0..=poly_order)
            .map(|k| jackson_damping_factor(k, poly_order))
            .collect();

        let num_bands = num_scales + 1;
        let mut coeffs = Vec::with_capacity(num_bands);

        for band in 0..num_bands {
            let vals: Vec<f64> = lambdas
                .iter()
                .map(|&lam| ideal_meyer_response(band, lam, &phi_knots))
                .collect();

            let mut band_c = vec![0.0_f64; poly_order + 1];
            let c0: f64 = vals.iter().sum::<f64>() * inv_m;
            band_c[0] = c0 * jackson[0];

            for k in 1..=poly_order {
                let kf = k as f64;
                let mut sum = 0.0_f64;
                for m in 0..m_quad {
                    sum += vals[m] * (kf * thetas[m]).cos();
                }
                band_c[k] = (sum * two_inv_m) * jackson[k];
            }

            coeffs.push(band_c);
        }

        Ok(Self {
            num_scales,
            poly_order,
            coeffs,
            phi_knots,
        })
    }

    /// Number of detail wavelet scales `J`.
    pub fn num_scales(&self) -> usize {
        self.num_scales
    }

    /// Total number of spectral bands `J + 1` (lowpass `0` plus detail bands `1..=J`).
    pub fn num_bands(&self) -> usize {
        self.coeffs.len()
    }

    /// Chebyshev polynomial degree `K`.
    pub fn poly_order(&self) -> usize {
        self.poly_order
    }

    /// Angular transition knots $\phi_0 < \dots < \phi_J$ in $(0, \pi)$.
    pub fn phi_knots(&self) -> &[f64] {
        &self.phi_knots
    }

    /// Chebyshev polynomial coefficients for `band ∈ 0..num_bands()`.
    pub fn band_coeffs(&self, band: usize) -> &[f64] {
        &self.coeffs[band]
    }

    /// Evaluate the polynomial spectral response $\tilde{g}_{\text{band}}(\lambda)$ at scalar
    /// $\lambda \in [0, 2]$.
    pub fn eval_band_response(&self, band: usize, lambda: f64) -> f64 {
        let c = &self.coeffs[band];
        if c.is_empty() {
            return 0.0_f64;
        }
        let t = (lambda - 1.0_f64).clamp(-1.0_f64, 1.0_f64);
        let mut t_prev = 1.0_f64;
        let mut acc = c[0];
        if c.len() == 1 {
            return acc;
        }
        let mut t_curr = t;
        acc += c[1] * t_curr;
        for &ck in &c[2..] {
            let t_next = 2.0_f64 * t * t_curr - t_prev;
            acc += ck * t_next;
            t_prev = t_curr;
            t_curr = t_next;
        }
        acc
    }

    /// Decompose a 2D channel `img` (`h × w`) into `J + 1` spectral bands from lowest frequency
    /// (`band 0`) to highest texture frequency (`band J`).
    pub fn analyze_channel_2d(
        &self,
        img: &[f32],
        h: usize,
        w: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        if h == 0 || w == 0 {
            return Err(format!("grid dimensions must be >= 1, got {h}x{w}"));
        }
        if img.len() != h * w {
            return Err(format!(
                "img length {} does not match h * w = {}",
                img.len(),
                h * w
            ));
        }

        let mut bands = Vec::with_capacity(self.coeffs.len());
        for c in &self.coeffs {
            bands.push(chebyshev_poly_apply_2d(img, c, h, w));
        }
        Ok(bands)
    }

    /// Reconstruct a 2D channel from its `J + 1` spectral bands via adjoint tight-frame synthesis
    /// $\hat{x} = \sum_{j=0}^{J} g_j(L) b_j \approx x$ (exact up to Chebyshev approximation since
    /// $\sum_j g_j^2 = 1$).
    pub fn synthesize_channel_2d(
        &self,
        bands: &[Vec<f32>],
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>, String> {
        if h == 0 || w == 0 {
            return Err(format!("grid dimensions must be >= 1, got {h}x{w}"));
        }
        if bands.len() != self.coeffs.len() {
            return Err(format!(
                "expected {} bands, got {}",
                self.coeffs.len(),
                bands.len()
            ));
        }
        let n = h * w;
        let mut out = vec![0.0_f64; n];
        for (j, (band, c)) in bands.iter().zip(self.coeffs.iter()).enumerate() {
            if band.len() != n {
                return Err(format!(
                    "band {j} length {} does not match h * w = {n}",
                    band.len()
                ));
            }
            let filtered = chebyshev_poly_apply_2d(band, c, h, w);
            for i in 0..n {
                out[i] += filtered[i] as f64;
            }
        }
        Ok(out.into_iter().map(|v| v as f32).collect())
    }

    /// Analyze a `[C, H, W]` latent or image tensor into `J + 1` bands, each stored as a `[C, H, W]`
    /// tensor of length `c * h * w`.
    pub fn analyze_chw(
        &self,
        tensor: &[f32],
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        if c == 0 || h == 0 || w == 0 {
            return Err(format!("CHW dimensions must be >= 1, got [{c}, {h}, {w}]"));
        }
        let hw = h * w;
        if tensor.len() != c * hw {
            return Err(format!(
                "tensor length {} does not match C * H * W = {}",
                tensor.len(),
                c * hw
            ));
        }

        let num_bands = self.num_bands();
        let mut out_bands: Vec<Vec<f32>> = (0..num_bands)
            .map(|_| Vec::with_capacity(c * hw))
            .collect();

        for ch in 0..c {
            let slice = &tensor[(ch * hw)..((ch + 1) * hw)];
            let ch_bands = self.analyze_channel_2d(slice, h, w)?;
            for (j, b) in ch_bands.into_iter().enumerate() {
                out_bands[j].extend_from_slice(&b);
            }
        }

        Ok(out_bands)
    }

    /// Synthesize a `[C, H, W]` tensor from `J + 1` spectral band tensors of shape `[C, H, W]`.
    pub fn synthesize_chw(
        &self,
        bands: &[Vec<f32>],
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>, String> {
        if c == 0 || h == 0 || w == 0 {
            return Err(format!("CHW dimensions must be >= 1, got [{c}, {h}, {w}]"));
        }
        if bands.len() != self.num_bands() {
            return Err(format!(
                "expected {} bands, got {}",
                self.num_bands(),
                bands.len()
            ));
        }
        let hw = h * w;
        let chw = c * hw;
        for (j, band) in bands.iter().enumerate() {
            if band.len() != chw {
                return Err(format!(
                    "band {j} length {} does not match C * H * W = {chw}",
                    band.len()
                ));
            }
        }

        let mut out = vec![0.0_f32; chw];
        for ch in 0..c {
            let start = ch * hw;
            let end = start + hw;
            let ch_bands: Vec<Vec<f32>> = bands.iter().map(|b| b[start..end].to_vec()).collect();
            let rec = self.synthesize_channel_2d(&ch_bands, h, w)?;
            out[start..end].copy_from_slice(&rec);
        }
        Ok(out)
    }
}

/// Output feature maps of the 2-layer Mallat (2012) spectral scattering transform on a 2D channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScatteringFeatures2d {
    /// Layer 0: low-pass $S_0 = g_0(L) x$, length `h * w`.
    pub s0: Vec<f32>,
    /// Layer 1: $S_1[j_1 - 1] = g_0(L) |g_{j_1}(L) x|$ for $j_1 = 1, \dots, J$ (`J` maps).
    pub s1: Vec<Vec<f32>>,
    /// Layer 2: $S_2[p] = g_0(L) |g_{j_2}(L) |g_{j_1}(L) x||$ for $1 \le j_1 < j_2 \le J$
    /// (`J * (J - 1) / 2` maps in lexicographic `(j1, j2)` order).
    pub s2: Vec<Vec<f32>>,
}

impl ScatteringFeatures2d {
    /// Flatten all scattering maps (`s0`, `s1`, `s2`) into a single contiguous vector.
    pub fn flatten(&self) -> Vec<f32> {
        let map_len = self.s0.len();
        let total = (1 + self.s1.len() + self.s2.len()) * map_len;
        let mut flat = Vec::with_capacity(total);
        flat.extend_from_slice(&self.s0);
        for m in &self.s1 {
            flat.extend_from_slice(m);
        }
        for m in &self.s2 {
            flat.extend_from_slice(m);
        }
        flat
    }
}

/// Zero-weight 2-layer **Mallat (2012) Spectral Wavelet Scattering Transform** built directly on
/// [`ChebyshevFilterBank`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveletScattering2d {
    filter_bank: ChebyshevFilterBank,
}

impl WaveletScattering2d {
    /// Create a 2-layer spectral scattering transform with `num_scales` wavelet scales (`J >= 1`)
    /// and Chebyshev polynomial degree `poly_order` (`K >= 2`).
    pub fn new(num_scales: usize, poly_order: usize) -> Result<Self, String> {
        let filter_bank = ChebyshevFilterBank::new(num_scales, poly_order)?;
        Ok(Self { filter_bank })
    }

    /// Borrow the underlying [`ChebyshevFilterBank`].
    pub fn filter_bank(&self) -> &ChebyshevFilterBank {
        &self.filter_bank
    }

    /// Number of pooled descriptor entries produced per channel: `1 + J + J * (J - 1) / 2`.
    pub fn descriptor_dim(&self) -> usize {
        let j = self.filter_bank.num_scales();
        1 + j + (j * j.saturating_sub(1)) / 2
    }

    /// Compute full spatial 2-layer scattering maps (`S_0`, `S_1`, `S_2`) on a 2D `h × w` channel.
    pub fn transform_channel_2d(
        &self,
        img: &[f32],
        h: usize,
        w: usize,
    ) -> Result<ScatteringFeatures2d, String> {
        if h == 0 || w == 0 {
            return Err(format!("grid dimensions must be >= 1, got {h}x{w}"));
        }
        if img.len() != h * w {
            return Err(format!(
                "img length {} does not match h * w = {}",
                img.len(),
                h * w
            ));
        }

        let j_max = self.filter_bank.num_scales();
        let c0 = self.filter_bank.band_coeffs(0);

        // Layer 0: S_0 = g_0(L) x.
        let s0 = chebyshev_poly_apply_2d(img, c0, h, w);

        // Layer 1 intermediate envelopes u_{j1} = |g_{j1}(L) x| and outputs S_1[j1] = g_0(L) u_{j1}.
        let mut u1_list: Vec<Vec<f32>> = Vec::with_capacity(j_max);
        let mut s1: Vec<Vec<f32>> = Vec::with_capacity(j_max);

        for j1 in 1..=j_max {
            let band = chebyshev_poly_apply_2d(img, self.filter_bank.band_coeffs(j1), h, w);
            let env: Vec<f32> = band.into_iter().map(f32::abs).collect();
            let s1_map = chebyshev_poly_apply_2d(&env, c0, h, w);
            u1_list.push(env);
            s1.push(s1_map);
        }

        // Layer 2: S_2[j1, j2] = g_0(L) |g_{j2}(L) |g_{j1}(L) x|| for 1 <= j1 < j2 <= J.
        let num_s2 = (j_max * j_max.saturating_sub(1)) / 2;
        let mut s2: Vec<Vec<f32>> = Vec::with_capacity(num_s2);

        for j1 in 1..=j_max {
            let u1 = &u1_list[j1 - 1];
            for j2 in (j1 + 1)..=j_max {
                let band2 = chebyshev_poly_apply_2d(u1, self.filter_bank.band_coeffs(j2), h, w);
                let env2: Vec<f32> = band2.into_iter().map(f32::abs).collect();
                let s2_map = chebyshev_poly_apply_2d(&env2, c0, h, w);
                s2.push(s2_map);
            }
        }

        Ok(ScatteringFeatures2d { s0, s1, s2 })
    }

    /// Compute a compact deformation- and translation-stable pooled scattering descriptor of
    /// length `1 + J + J * (J - 1) / 2` for a single 2D channel.
    ///
    /// - Entry `0`: spatial mean of `S_0` (preserves signed DC content).
    /// - Entries `1..=J`: spatial L2 RMS energy of each `S_1[j1]` (strictly `>= 0.0`).
    /// - Remaining entries: spatial L2 RMS energy of each `S_2[j1, j2]` (strictly `>= 0.0`).
    pub fn pooled_descriptor(&self, img: &[f32], h: usize, w: usize) -> Result<Vec<f32>, String> {
        let feats = self.transform_channel_2d(img, h, w)?;
        let n = (h * w) as f64;
        let mut desc = Vec::with_capacity(self.descriptor_dim());

        let s0_mean = feats.s0.iter().map(|&v| v as f64).sum::<f64>() / n;
        desc.push(s0_mean as f32);

        for map in &feats.s1 {
            let rms = (map.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n).sqrt();
            desc.push(rms as f32);
        }
        for map in &feats.s2 {
            let rms = (map.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n).sqrt();
            desc.push(rms as f32);
        }

        Ok(desc)
    }
}

/// Configuration for [`BandSelectiveDenoiser`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandSelectiveDenoiserConfig {
    /// Number of detail wavelet scales `J >= 1` (total bands = `J + 1`).
    pub num_scales: usize,
    /// Chebyshev polynomial degree `K >= 2`.
    pub poly_order: usize,
    /// Inclusive cutoff index: bands `0..=low_band_cutoff` are scaled by `low_band_gain`;
    /// high-frequency texture bands `j > low_band_cutoff` are preserved (with optional gentle
    /// soft-thresholding).
    pub low_band_cutoff: usize,
    /// Multiplicative gain applied to low/mid bands `j <= low_band_cutoff`.
    pub low_band_gain: f32,
    /// Non-negative soft-threshold $\tau \ge 0$ applied to high bands `j > low_band_cutoff`
    /// (`sign(v) * max(|v| - tau, 0.0)`). Set `0.0` for lossless texture preservation.
    pub high_band_soft_threshold: f32,
}

/// Band-selective spectral smoother for `[C, H, W]` diffusion latents and 2D images.
///
/// Decomposes inputs via [`ChebyshevFilterBank`], damps only the low/mid spectral bands
/// (`j <= low_band_cutoff`), and strictly preserves high-frequency texture bands
/// (`j > low_band_cutoff`), avoiding the high-frequency texture collapse observed with naive
/// full-spectrum spatial smoothing on noisy diffusion latents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandSelectiveDenoiser {
    config: BandSelectiveDenoiserConfig,
    filter_bank: ChebyshevFilterBank,
}

impl BandSelectiveDenoiser {
    /// Construct and validate a [`BandSelectiveDenoiser`].
    pub fn new(config: BandSelectiveDenoiserConfig) -> Result<Self, String> {
        if config.low_band_cutoff > config.num_scales {
            return Err(format!(
                "low_band_cutoff ({}) must be <= num_scales ({})",
                config.low_band_cutoff, config.num_scales
            ));
        }
        if !config.low_band_gain.is_finite() {
            return Err(format!(
                "low_band_gain must be finite, got {}",
                config.low_band_gain
            ));
        }
        if !config.high_band_soft_threshold.is_finite() || config.high_band_soft_threshold < 0.0_f32
        {
            return Err(format!(
                "high_band_soft_threshold must be finite and >= 0, got {}",
                config.high_band_soft_threshold
            ));
        }
        let filter_bank = ChebyshevFilterBank::new(config.num_scales, config.poly_order)?;
        Ok(Self {
            config,
            filter_bank,
        })
    }

    /// Borrow the denoiser configuration.
    pub fn config(&self) -> &BandSelectiveDenoiserConfig {
        &self.config
    }

    /// Borrow the underlying [`ChebyshevFilterBank`].
    pub fn filter_bank(&self) -> &ChebyshevFilterBank {
        &self.filter_bank
    }

    /// Apply band-selective denoising to a single 2D `h × w` channel via exact
    /// residual tight-frame synthesis:
    ///
    /// $$y = x + \sum_{j \le c} (\gamma - 1)\,\tilde{g}_j(L)^2 x
    ///         + \sum_{j > c} \tilde{g}_j(L)\big(\mathcal{S}_\tau(\tilde{g}_j(L) x) - \tilde{g}_j(L) x\big).$$
    ///
    /// Mathematically equivalent to full frame re-synthesis for an exact tight frame
    /// ($\sum_j g_j^2 = 1$), while eliminating compounding Jackson-damping shrinkage
    /// across multi-step diffusion loops (`gain == 1.0 && tau == 0.0` is an exact
    /// identity at any polynomial degree `K`, high-frequency bands stay 100% lossless
    /// when `tau == 0.0`, and untouched bands are skipped for ~4× faster execution).
    pub fn denoise_channel_2d(&self, img: &[f32], h: usize, w: usize) -> Result<Vec<f32>, String> {
        if h == 0 || w == 0 {
            return Err(format!("grid dimensions must be >= 1, got {h}x{w}"));
        }
        let n = h * w;
        if img.len() != n {
            return Err(format!(
                "img length {} does not match h * w = {n}",
                img.len()
            ));
        }

        let mut out: Vec<f64> = img.iter().map(|&v| v as f64).collect();
        let low_delta = (self.config.low_band_gain - 1.0_f32) as f64;
        let tau = self.config.high_band_soft_threshold;

        if low_delta != 0.0_f64 {
            for j in 0..=self.config.low_band_cutoff {
                let c = self.filter_bank.band_coeffs(j);
                let b = chebyshev_poly_apply_2d(img, c, h, w);
                let g2 = chebyshev_poly_apply_2d(&b, c, h, w);
                for i in 0..n {
                    out[i] += low_delta * (g2[i] as f64);
                }
            }
        }

        if tau > 0.0_f32 {
            let num_bands = self.filter_bank.num_bands();
            for j in (self.config.low_band_cutoff + 1)..num_bands {
                let c = self.filter_bank.band_coeffs(j);
                let mut delta = chebyshev_poly_apply_2d(img, c, h, w);
                for v in &mut delta {
                    let orig = *v;
                    let mag = orig.abs();
                    let shrunk = if mag <= tau {
                        0.0_f32
                    } else {
                        orig.signum() * (mag - tau)
                    };
                    *v = shrunk - orig;
                }
                let proj = chebyshev_poly_apply_2d(&delta, c, h, w);
                for i in 0..n {
                    out[i] += proj[i] as f64;
                }
            }
        }

        Ok(out.into_iter().map(|v| v as f32).collect())
    }

    /// Apply band-selective denoising to a `[C, H, W]` latent or image tensor.
    pub fn denoise_chw(
        &self,
        tensor: &[f32],
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>, String> {
        if c == 0 || h == 0 || w == 0 {
            return Err(format!("CHW dimensions must be >= 1, got [{c}, {h}, {w}]"));
        }
        let hw = h * w;
        if tensor.len() != c * hw {
            return Err(format!(
                "tensor length {} does not match C * H * W = {}",
                tensor.len(),
                c * hw
            ));
        }

        let mut out = vec![0.0_f32; c * hw];
        for ch in 0..c {
            let start = ch * hw;
            let end = start + hw;
            let rec = self.denoise_channel_2d(&tensor[start..end], h, w)?;
            out[start..end].copy_from_slice(&rec);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 helper for reproducible test signals.
    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_f32_signed(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let bits = (z ^ (z >> 31)) >> 40;
            let u = (bits as f32) / ((1u32 << 24) as f32);
            2.0_f32 * u - 1.0_f32
        }
    }

    #[test]
    fn test_normalized_laplacian_symmetry_and_spectrum_bounds() {
        let h = 13usize;
        let w = 17usize;
        let n = h * w;
        let mut rng = TestRng::new(7);

        let x: Vec<f32> = (0..n).map(|_| rng.next_f32_signed()).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.next_f32_signed()).collect();
        let mut lx = vec![0.0_f32; n];
        let mut ly = vec![0.0_f32; n];

        apply_normalized_grid_laplacian_2d(&x, &mut lx, h, w);
        apply_normalized_grid_laplacian_2d(&y, &mut ly, h, w);

        // Symmetry: <x, L y> == <L x, y>.
        let x_ly: f64 = x
            .iter()
            .zip(ly.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let lx_y: f64 = lx
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(
            (x_ly - lx_y).abs() < 1e-5_f64,
            "Laplacian symmetry violation: <x, Ly>={x_ly}, <Lx, y>={lx_y}"
        );

        // Rayleigh quotient bounds: 0 <= <x, L x> / ||x||^2 <= 2 across random vectors,
        // plus exact extrema sqrt(deg) (lambda = 0) and (-1)^(r+c) * sqrt(deg) (lambda = 2).
        let x_lx: f64 = x
            .iter()
            .zip(lx.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let x_norm_sq: f64 = x.iter().map(|&a| (a as f64) * (a as f64)).sum();
        let rq = x_lx / x_norm_sq;
        assert!(
            (-1e-6_f64..=2.0_f64 + 1e-6_f64).contains(&rq),
            "Rayleigh quotient {rq} outside [0, 2]"
        );

        let mut eig_zero = vec![0.0_f32; n];
        let mut eig_two = vec![0.0_f32; n];
        for r in 0..h {
            for c in 0..w {
                let d_sqrt = (grid_degree(r, c, h, w) as f64).sqrt() as f32;
                eig_zero[r * w + c] = d_sqrt;
                let sign = if (r + c) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                eig_two[r * w + c] = sign * d_sqrt;
            }
        }
        let mut l0 = vec![0.0_f32; n];
        let mut l2 = vec![0.0_f32; n];
        apply_normalized_grid_laplacian_2d(&eig_zero, &mut l0, h, w);
        apply_normalized_grid_laplacian_2d(&eig_two, &mut l2, h, w);

        let max_l0 = l0.iter().map(|&v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max_l0 < 1e-6_f32, "zero eigenvector residual {max_l0}");

        let max_l2_err = l2
            .iter()
            .zip(eig_two.iter())
            .map(|(&lv, &ev)| (lv - 2.0_f32 * ev).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_l2_err < 1e-5_f32, "lambda=2 eigenvector residual {max_l2_err}");
    }

    #[test]
    fn test_tight_frame_parseval_energy_and_reconstruction() {
        let fb = ChebyshevFilterBank::new(3, 64).expect("filter bank");
        assert_eq!(fb.num_bands(), 4);

        // Verify scalar partition of unity sum_j g_j(lambda)^2 ≈ 1 across [0, 2].
        for s in 0..=100 {
            let lam = 2.0_f64 * (s as f64) / 100.0_f64;
            let mut sum_sq = 0.0_f64;
            for b in 0..fb.num_bands() {
                let g = fb.eval_band_response(b, lam);
                sum_sq += g * g;
            }
            assert!(
                (sum_sq - 1.0_f64).abs() < 0.025_f64,
                "partition of unity violated at lambda={lam}: sum g_j^2 = {sum_sq}"
            );
        }

        // Test Parseval energy conservation and adjoint frame synthesis on a 24x24 rich signal.
        let h = 24usize;
        let w = 24usize;
        let mut rng = TestRng::new(42);
        let img: Vec<f32> = (0..(h * w))
            .map(|idx| {
                let r = (idx / w) as f64;
                let c = (idx % w) as f64;
                let smooth = (2.0_f64 * std::f64::consts::PI * r / (h as f64)).sin()
                    + (2.0_f64 * std::f64::consts::PI * c / (w as f64)).cos();
                (smooth as f32) + 0.5_f32 * rng.next_f32_signed()
            })
            .collect();

        let bands = fb.analyze_channel_2d(&img, h, w).expect("analyze");
        let x_energy: f64 = img.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let band_energy: f64 = bands
            .iter()
            .flat_map(|b| b.iter())
            .map(|&v| (v as f64) * (v as f64))
            .sum();

        let energy_rel_err = (band_energy - x_energy).abs() / x_energy;
        assert!(
            energy_rel_err < 0.02_f64,
            "Parseval energy relative error {energy_rel_err:.4} >= 0.02"
        );

        let recon = fb.synthesize_channel_2d(&bands, h, w).expect("synthesize");
        let rec_err_sq: f64 = img
            .iter()
            .zip(recon.iter())
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        let rel_recon_err = (rec_err_sq / x_energy).sqrt();
        assert!(
            rel_recon_err < 0.03_f64,
            "frame reconstruction relative error {rel_recon_err:.4} >= 0.03"
        );

        // Verify CHW wrapper on 2 channels matches single-channel analysis/synthesis.
        let mut chw = Vec::with_capacity(2 * h * w);
        chw.extend_from_slice(&img);
        chw.extend(img.iter().map(|&v| -0.5_f32 * v));
        let chw_bands = fb.analyze_chw(&chw, 2, h, w).expect("analyze_chw");
        let chw_rec = fb.synthesize_chw(&chw_bands, 2, h, w).expect("synth_chw");
        let chw_err_sq: f64 = chw
            .iter()
            .zip(chw_rec.iter())
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        let chw_energy: f64 = chw.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((chw_err_sq / chw_energy).sqrt() < 0.03_f64);
    }

    #[test]
    fn test_band_selective_denoiser_damps_low_freq_and_preserves_high_freq_texture() {
        // Composite 32x32 signal: smooth low-frequency wave + high-frequency checkerboard texture.
        let h = 32usize;
        let w = 32usize;
        let n = h * w;
        let mut low_wave = vec![0.0_f32; n];
        let mut high_tex = vec![0.0_f32; n];
        let mut composite = vec![0.0_f32; n];

        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                let lw = (2.0_f64 * std::f64::consts::PI * (r as f64) / (h as f64)).sin()
                    + (2.0_f64 * std::f64::consts::PI * (c as f64) / (w as f64)).cos();
                let ht = if (r + c) % 2 == 0 { 0.5_f32 } else { -0.5_f32 };
                low_wave[idx] = (2.0_f64 * lw) as f32;
                high_tex[idx] = ht;
                composite[idx] = low_wave[idx] + high_tex[idx];
            }
        }

        let denoiser = BandSelectiveDenoiser::new(BandSelectiveDenoiserConfig {
            num_scales: 3,
            poly_order: 64,
            low_band_cutoff: 0,
            low_band_gain: 0.1_f32,
            high_band_soft_threshold: 0.0_f32,
        })
        .expect("denoiser");

        let denoised = denoiser
            .denoise_channel_2d(&composite, h, w)
            .expect("denoise_channel_2d");

        // 1. High-frequency Laplacian RMS must be > 90% preserved (unlike full-spectrum AMG blur!).
        let rms_before = laplacian_rms_2d(&composite, h, w);
        let rms_after = laplacian_rms_2d(&denoised, h, w);
        let rms_ratio = rms_after / rms_before;
        assert!(
            rms_ratio > 0.90_f32,
            "high-frequency Laplacian RMS ratio {rms_ratio:.4} <= 0.90 (before={rms_before}, after={rms_after})"
        );

        // 2. Low-frequency projection energy must be substantially damped.
        let low_norm_sq: f64 = low_wave.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let proj_before: f64 = composite
            .iter()
            .zip(low_wave.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum::<f64>()
            / low_norm_sq;
        let proj_after: f64 = denoised
            .iter()
            .zip(low_wave.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum::<f64>()
            / low_norm_sq;
        assert!(
            proj_after.abs() < 0.25_f64 * proj_before.abs(),
            "low-frequency amplitude was not sufficiently damped: before={proj_before:.4}, after={proj_after:.4}"
        );

        // 3. Multi-step (11-step) stability at low Chebyshev order K=16:
        //    residual synthesis must be exact identity at gain=1.0 and preserve >98%
        //    high-frequency Laplacian RMS across 11 iterations at gain=0.85!
        let id_denoiser = BandSelectiveDenoiser::new(BandSelectiveDenoiserConfig {
            num_scales: 3,
            poly_order: 16,
            low_band_cutoff: 0,
            low_band_gain: 1.0_f32,
            high_band_soft_threshold: 0.0_f32,
        })
        .expect("id denoiser");
        let id_out = id_denoiser.denoise_channel_2d(&composite, h, w).unwrap();
        assert_eq!(id_out, composite, "gain=1.0, tau=0.0 must be bit-exact identity");

        let iter_denoiser = BandSelectiveDenoiser::new(BandSelectiveDenoiserConfig {
            num_scales: 3,
            poly_order: 16,
            low_band_cutoff: 0,
            low_band_gain: 0.85_f32,
            high_band_soft_threshold: 0.0_f32,
        })
        .expect("iter denoiser");
        let mut x = composite.clone();
        for _ in 0..11 {
            x = iter_denoiser.denoise_channel_2d(&x, h, w).unwrap();
        }
        let rms_iter = laplacian_rms_2d(&x, h, w);
        assert!(
            rms_iter / rms_before > 0.98_f32,
            "11-step residual denoiser leaked high-frequency texture at K=16: ratio={:.4}",
            rms_iter / rms_before
        );
    }

    #[test]
    fn test_wavelet_scattering_dimensions_nonnegativity_and_translation_stability() {
        let j = 3usize;
        let scat = WaveletScattering2d::new(j, 48).expect("scattering");
        assert_eq!(scat.descriptor_dim(), 1 + j + j * (j - 1) / 2);

        let h = 32usize;
        let w = 32usize;
        let n = h * w;

        // Localized Gaussian-windowed high-frequency texture patch (high sensitivity to 1px pixel
        // shift in raw pixel space, but smooth in scattering space!).
        let mut img = vec![0.0_f32; n];
        let mut shifted = vec![0.0_f32; n];
        for r in 0..h {
            for c in 0..w {
                let dr = (r as f64) - 16.0_f64;
                let dc = (c as f64) - 16.0_f64;
                let env = (-(dr * dr + dc * dc) / 36.0_f64).exp();
                let carrier = (std::f64::consts::PI * 0.75_f64 * (r as f64)).cos()
                    * (std::f64::consts::PI * 0.75_f64 * (c as f64)).cos();
                let val = (env * (0.4_f64 + carrier)) as f32;
                img[r * w + c] = val;
                if c + 1 < w {
                    shifted[r * w + (c + 1)] = val;
                }
            }
        }

        let feats = scat.transform_channel_2d(&img, h, w).expect("scat img");
        let feats_shift = scat
            .transform_channel_2d(&shifted, h, w)
            .expect("scat shifted");

        assert_eq!(feats.s0.len(), n);
        assert_eq!(feats.s1.len(), j);
        assert_eq!(feats.s2.len(), j * (j - 1) / 2);
        for m in feats.s1.iter().chain(feats.s2.iter()) {
            assert_eq!(m.len(), n);
        }

        // Pooled descriptor dimensions & strict non-negativity of S_1 / S_2 pooled energies.
        let desc = scat.pooled_descriptor(&img, h, w).expect("desc img");
        let desc_shift = scat
            .pooled_descriptor(&shifted, h, w)
            .expect("desc shifted");
        assert_eq!(desc.len(), 1 + j + j * (j - 1) / 2);
        for &e in &desc[1..] {
            assert!(e >= 0.0_f32 && e.is_finite(), "negative or NaN energy {e}");
        }

        let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
            let num: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = (x - y) as f64;
                    d * d
                })
                .sum();
            let den: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum();
            (num / den).sqrt()
        };

        let raw_shift_rel = rel_l2(&img, &shifted);
        let spatial_scat_rel = rel_l2(&feats.flatten(), &feats_shift.flatten());
        let pooled_scat_rel = rel_l2(&desc, &desc_shift);

        assert!(
            spatial_scat_rel < raw_shift_rel,
            "spatial scattering not more shift-stable than raw image: scat={spatial_scat_rel:.4} >= raw={raw_shift_rel:.4}"
        );
        assert!(
            pooled_scat_rel < raw_shift_rel,
            "pooled scattering not more shift-stable than raw image: pooled={pooled_scat_rel:.4} >= raw={raw_shift_rel:.4}"
        );
    }
}
