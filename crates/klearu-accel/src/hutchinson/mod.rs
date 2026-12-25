//! Hutchinson++ (2021) variance-reduced matrix-free trace/spectrum estimation and
//! curvature-guided Auto-Mixed-Precision Leech $\Lambda_{24}$ quantization.
//!
//! ## Mathematical Foundation — Meyer–Musco–Musco–Woodruff (SOSA 2021)
//!
//! Given implicit matrix-vector access $v \mapsto A v$ to a symmetric (typically PSD) matrix
//! $A \in \mathbb{R}^{d \times d}$ and a query budget of $m$ matrix-vector products:
//!
//! 1. **Sketch ($s = \min(d, \lfloor m/3 \rfloor)$ matvecs):** Draw $S \in \{-1, +1\}^{d \times s}$
//!    (Rademacher or scaled Kerdock ETF probes) and compute $Y = A S$.
//! 2. **Orthonormalize:** Compute an orthonormal basis $Q \in \mathbb{R}^{d \times r}$ ($r \le s$)
//!    for $\operatorname{col}(Y)$ via two-pass reorthogonalized Modified Gram–Schmidt (MGS2).
//! 3. **Exact Deflated Trace ($r$ matvecs):** Form $W = A Q$ and the Rayleigh quotient
//!    $B = Q^T A Q \in \mathbb{R}^{r \times r}$. Its trace $\operatorname{Tr}(B) = \sum_{j=0}^{r-1} q_j^T (A q_j)$
//!    captures the dominant spectral energy **exactly**, and its symmetric eigendecomposition
//!    yields accurate Ritz approximations to the top-$r$ eigenvalues of $A$.
//! 4. **Deflated Stochastic Residual ($m_g = m - s - r$ matvecs):** Estimate
//!    $\operatorname{Tr}((I - Q Q^T) A (I - Q Q^T))$ using $m_g$ independent probe vectors
//!    $g_k$ projected onto $Q^\perp$: $p_k = (I - Q Q^T) g_k$,
//!    $\widehat{\operatorname{Tr}}_{\perp} = \frac{1}{m_g} \sum_{k=1}^{m_g} p_k^T A p_k$.
//!
//! For any PSD matrix $A$, deflating the top-$O(m)$ subspace reduces the Frobenius norm of
//! the residual by $\|(I - QQ^T) A (I - QQ^T)\|_F \le \frac{1}{\sqrt{s}} \operatorname{Tr}(A)$,
//! cutting the trace estimation error from standard Hutchinson's $O(1/\sqrt{m})$ to
//! **$O(1/m)$** — a quadratic reduction in matvecs for a target accuracy.
//!
//! ## Auto-Mixed-Precision Leech $\Lambda_{24}$
//!
//! [`estimate_layer_sensitivity`] applies Hutchinson++ to each linear layer's curvature operator
//! $W^T W$ (or activation-covariance-weighted $W H_x W^T$) to extract Frobenius energy,
//! spectral norm $\|W\|_2$, effective rank $\operatorname{Tr}(A)/\lambda_{\max}(A)$, and a
//! curvature-weighted sensitivity score. [`auto_assign_leech_precision`] then solves the
//! concave multi-choice bit-budget knapsack across `{Leech1_5 (1.667 bpw), Leech2_5 (2.667 bpw),
//! Bf16 (16.0 bpw)}` to maximize total preserved sensitivity while meeting `target_bpw`.

use serde::{Deserialize, Serialize};

use crate::etf::AnalyticEtf;
use crate::leech::LeechBits;
use crate::simd::{axpy_simd, dense_dot_dense_simd};

/// Probe distribution used for sketching and deflated residual estimation in Hutchinson++.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ProbeKind {
    /// I.i.d. Rademacher entries in `{-1.0, +1.0}` (minimum variance among sub-Gaussian probes).
    #[default]
    Rademacher,
    /// Randomly signed columns drawn from an analytic Kerdock/Gold MUB tight frame
    /// (requires power-of-two `dim >= 4`; transparently falls back to Rademacher otherwise).
    KerdockEtf,
}

/// Output of [`hutchinson_pp_trace`], splitting the total trace into its exact deflated
/// subspace contribution and unbiased stochastic remainder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceEstimate {
    /// Total trace estimate: `deflated_trace + residual_trace`.
    pub trace: f32,
    /// Exact trace on the sketched dominant subspace: $\operatorname{Tr}(Q^T A Q)$.
    pub deflated_trace: f32,
    /// Unbiased stochastic estimate of $\operatorname{Tr}((I - Q Q^T) A (I - Q Q^T))$.
    pub residual_trace: f32,
    /// Ritz eigenvalues of the symmetrized Rayleigh quotient $\frac{1}{2}(Q^T A Q + Q^T A^T Q)$,
    /// sorted in descending order.
    pub top_eigenvalues: Vec<f32>,
}

/// Spectral & curvature diagnostics for a single linear layer weight matrix $W \in \mathbb{R}^{m \times n}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCurvature {
    /// Exact Frobenius energy $\|W\|_F^2 = \sum_{i,j} W_{ij}^2$.
    pub frobenius_energy: f32,
    /// Hutchinson++ trace estimate of the curvature operator ($W^T W$ or $W H_x W^T$).
    pub curvature_trace: f32,
    /// Estimated spectral norm $\sqrt{\lambda_{\max}(A)}$ (`||W||_2` when `act_cov` is `None`).
    pub spectral_norm: f32,
    /// Effective (stable) rank $\operatorname{Tr}(A) / \lambda_{\max}(A) \in [1, \min(m, n)]$
    /// (`0.0` for an all-zero matrix).
    pub effective_rank: f32,
    /// Curvature-weighted quantization sensitivity score (higher = more sensitive to low-bit quant).
    pub sensitivity: f32,
    /// Top eigenvalues from the Hutchinson++ Rayleigh quotient (descending).
    pub top_eigenvalues: Vec<f32>,
    /// Underlying Hutchinson++ trace decomposition.
    pub trace_estimate: TraceEstimate,
}

/// Per-layer precision choice for Auto-Mixed-Precision Leech quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrecisionChoice {
    /// Hadamard + Leech $\Lambda_{24}$ 1.5-bit codebook (`1.667` effective bpw, `9.60×` vs BF16).
    Leech1_5,
    /// Hadamard + Leech $\Lambda_{24}$ 2.5-bit codebook (`2.667` effective bpw, `6.00×` vs BF16).
    Leech2_5,
    /// Native Brain Float 16 (`16.0` bpw, full reference precision).
    Bf16,
}

impl PrecisionChoice {
    /// Effective storage cost in bits per weight.
    #[inline]
    pub const fn bpw(self) -> f32 {
        match self {
            PrecisionChoice::Leech1_5 => LeechBits::Bit1_5.effective_bpw(), // 1.666_666_6
            PrecisionChoice::Leech2_5 => LeechBits::Bit2_5.effective_bpw(), // 2.666_666_7
            PrecisionChoice::Bf16 => 16.0,
        }
    }

    /// Relative energy/fidelity retention factor in `[0, 1]` used by the sensitivity-per-bit
    /// knapsack allocator (reflecting Leech 1.5b ≈ 10 dB SQNR, Leech 2.5b ≈ 16 dB SQNR, BF16 ≈ 48 dB).
    #[inline]
    pub const fn fidelity_weight(self) -> f32 {
        match self {
            PrecisionChoice::Leech1_5 => 0.90,
            PrecisionChoice::Leech2_5 => 0.975,
            PrecisionChoice::Bf16 => 1.0,
        }
    }
}

/// Budget & sensitivity descriptor for one layer passed to [`auto_assign_leech_precision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerBudgetSpec {
    /// Human-readable layer name (e.g. `"layers.0.mlp.down_proj"`).
    pub name: String,
    /// Number of scalar weight parameters (`out_features * in_features`).
    pub num_params: usize,
    /// Curvature-weighted sensitivity score from [`estimate_layer_sensitivity`].
    pub sensitivity: f32,
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG & Probe Generators (Zero External Dependencies)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        // Avoid the fixed-point zero bias by mixing with golden ratio constant.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Fill `dst` with i.i.d. Rademacher `{-1.0, +1.0}` entries using 64 bits per RNG draw.
    fn fill_rademacher(&mut self, dst: &mut [f32]) {
        let mut i = 0usize;
        while i < dst.len() {
            let mut bits = self.next_u64();
            let chunk = (dst.len() - i).min(64);
            for j in 0..chunk {
                dst[i + j] = if (bits & 1) == 0 { 1.0f32 } else { -1.0f32 };
                bits >>= 1;
            }
            i += chunk;
        }
    }
}

/// Generator for either Rademacher or Kerdock/Gold ETF probe vectors with $\mathbb{E}[g g^T] = I_d$.
struct ProbeGenerator {
    dim: usize,
    rng: SplitMix64,
    etf: Option<(AnalyticEtf, Vec<f32>, Vec<f32>, usize)>,
}

impl ProbeGenerator {
    fn new(dim: usize, seed: u64, kind: ProbeKind) -> Self {
        let mut rng = SplitMix64::new(seed);
        let etf = if kind == ProbeKind::KerdockEtf && dim >= 4 && dim.is_power_of_two() {
            // Choose up to 4 MUB bases (or sqrt(dim) when small) so we have rich low-coherence atoms.
            let num_bases = if dim >= 16 { 4 } else { 2 };
            let frame = AnalyticEtf::new(dim, num_bases);
            let n_atoms = frame.num_atoms();
            let start = (rng.next_u64() as usize) % n_atoms;
            Some((frame, vec![0.0f32; n_atoms], vec![0.0f32; dim], start))
        } else {
            None
        };
        Self { dim, rng, etf }
    }

    /// Populate `dst` (length `dim`) with a zero-mean isotropic probe vector ($\mathbb{E}[g g^T] = I_d$).
    fn next_probe(&mut self, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.dim);
        if let Some((ref frame, ref mut coeffs, ref mut scratch, ref mut cursor)) = self.etf {
            let n_atoms = frame.num_atoms();
            // Step through the Kerdock frame with a coprime stride and random global sign + random
            // coordinate sign flip (ensuring exact E[g g^T] = I_d while keeping minimal mutual
            // coherence across consecutive probes drawn from the same frame).
            let atom_idx = *cursor % n_atoms;
            *cursor = cursor.wrapping_add(1);

            coeffs.fill(0.0);
            // Each atom f_k of AnalyticEtf has ||f_k||_2 = 1 / sqrt(num_bases).
            // Scaling by sqrt(num_bases * dim) gives ||g||_2 = sqrt(dim), matching Rademacher norm
            // so E[g g^T] = I_d when averaged over the Parseval tight frame!
            let sign = if (self.rng.next_u64() & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            let scale = ((frame.num_bases() * self.dim) as f32).sqrt() * sign;
            coeffs[atom_idx] = scale;
            frame.synthesis_with_scratch(coeffs, dst, scratch);
        } else {
            self.rng.fill_rademacher(dst);
        }
    }
}

// ---------------------------------------------------------------------------
// Two-Pass Modified Gram-Schmidt (MGS2) & Cyclic Jacobi Symmetric Eigensolver
// ---------------------------------------------------------------------------

/// Orthonormalize columns of `y_cols` (`k` vectors of length `dim`) in `f64` using
/// two-pass reorthogonalized Modified Gram–Schmidt (MGS2).
///
/// Drops numerically rank-deficient columns (relative residual norm `< 1e-10`).
/// Returns the retained orthonormal columns `q_cols` (`r <= k` vectors of length `dim`).
fn mgs2_orthonormalize(y_cols: &[Vec<f32>], dim: usize) -> Vec<Vec<f64>> {
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(y_cols.len().min(dim));
    let mut v = vec![0.0f64; dim];

    for col in y_cols {
        if q_cols.len() >= dim {
            break;
        }
        let mut init_norm_sq = 0.0f64;
        for i in 0..dim {
            let x = col[i] as f64;
            v[i] = x;
            init_norm_sq += x * x;
        }
        let init_norm = init_norm_sq.sqrt();
        if !init_norm.is_finite() || init_norm <= 1e-30 {
            continue;
        }

        // Two passes of Modified Gram-Schmidt maintain ||Q^T Q - I||_F < 1e-13.
        for _pass in 0..2 {
            for q in &q_cols {
                let mut dot = 0.0f64;
                for i in 0..dim {
                    dot += q[i] * v[i];
                }
                for i in 0..dim {
                    v[i] -= dot * q[i];
                }
            }
        }

        let mut res_norm_sq = 0.0f64;
        for &x in &v {
            res_norm_sq += x * x;
        }
        let res_norm = res_norm_sq.sqrt();
        if res_norm > 1e-10 * init_norm && res_norm > 1e-30 {
            let inv = 1.0 / res_norm;
            let mut q = vec![0.0f64; dim];
            for i in 0..dim {
                q[i] = v[i] * inv;
            }
            q_cols.push(q);
        }
    }

    q_cols
}

/// Compute all eigenvalues of a small `r × r` symmetric matrix (row-major) via cyclic
/// Jacobi rotations in `f64`, sorted in descending order.
fn symmetric_jacobi_eigenvalues(sym: &[f64], r: usize) -> Vec<f32> {
    if r == 0 {
        return Vec::new();
    }
    if r == 1 {
        return vec![sym[0] as f32];
    }

    let mut a = sym.to_vec();
    let max_sweeps = 60usize;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..r {
            for q in (p + 1)..r {
                let v = a[p * r + q].abs();
                if v > max_off {
                    max_off = v;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }

        for p in 0..r {
            for q in (p + 1)..r {
                let apq = a[p * r + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * r + p];
                let aqq = a[q * r + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * r + p] = app - t * apq;
                a[q * r + q] = aqq + t * apq;
                a[p * r + q] = 0.0;
                a[q * r + p] = 0.0;

                for k in 0..r {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * r + p];
                    let akq = a[k * r + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * r + p] = new_kp;
                    a[p * r + k] = new_kp;
                    a[k * r + q] = new_kq;
                    a[q * r + k] = new_kq;
                }
            }
        }
    }

    let mut evals: Vec<f32> = (0..r).map(|i| a[i * r + i] as f32).collect();
    evals.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    evals
}

// ---------------------------------------------------------------------------
// Standard Hutchinson (Baseline) & Hutchinson++ (2021) Matrix-Free Estimators
// ---------------------------------------------------------------------------

/// Standard Hutchinson (1990) stochastic trace estimator ($O(1/\sqrt{m})$ error).
///
/// Provided as a baseline reference and for tiny query budgets ($m < 3$).
pub fn hutchinson_trace<F>(mut matvec: F, dim: usize, num_queries: usize, seed: u64) -> f32
where
    F: FnMut(&[f32], &mut [f32]),
{
    if dim == 0 || num_queries == 0 {
        return 0.0;
    }
    let mut rng = SplitMix64::new(seed);
    let mut g = vec![0.0f32; dim];
    let mut ag = vec![0.0f32; dim];
    let mut acc = 0.0f64;

    for _ in 0..num_queries {
        rng.fill_rademacher(&mut g);
        matvec(&g, &mut ag);
        let mut dot = 0.0f64;
        for i in 0..dim {
            dot += (g[i] as f64) * (ag[i] as f64);
        }
        acc += dot;
    }
    (acc / (num_queries as f64)) as f32
}

/// Exact **Meyer–Musco–Musco–Woodruff (2021) Hutchinson++** matrix-free trace and
/// top-spectrum estimator using Rademacher probe vectors ($O(1/m)$ error for PSD matrices).
///
/// Splits the query budget `num_queries` ($m$) into:
/// - $s = \min(\text{dim}, \lfloor m / 3 \rfloor)$ sketching matvecs $Y = A S$,
/// - $r \le s$ exact deflated matvecs $W = A Q$ where $Q = \operatorname{QR}(Y)$ via MGS2,
/// - $m_g = m - s - r$ residual Hutchinson probes on $(I - Q Q^T) A (I - Q Q^T)$.
///
/// Total invocations of `matvec` never exceed `num_queries`.
pub fn hutchinson_pp_trace<F>(
    matvec: F,
    dim: usize,
    num_queries: usize,
    seed: u64,
) -> TraceEstimate
where
    F: FnMut(&[f32], &mut [f32]),
{
    hutchinson_pp_trace_with_probes(matvec, dim, num_queries, seed, ProbeKind::Rademacher)
}

/// Hutchinson++ matrix-free trace & spectrum estimator with configurable [`ProbeKind`]
/// (`ProbeKind::Rademacher` or `ProbeKind::KerdockEtf`).
pub fn hutchinson_pp_trace_with_probes<F>(
    mut matvec: F,
    dim: usize,
    num_queries: usize,
    seed: u64,
    probe_kind: ProbeKind,
) -> TraceEstimate
where
    F: FnMut(&[f32], &mut [f32]),
{
    if dim == 0 || num_queries == 0 {
        return TraceEstimate {
            trace: 0.0,
            deflated_trace: 0.0,
            residual_trace: 0.0,
            top_eigenvalues: Vec::new(),
        };
    }

    // Budget too small for the 3-way split: fall back cleanly to unbiased Hutchinson.
    if num_queries < 3 {
        let mut gen = ProbeGenerator::new(dim, seed, probe_kind);
        let mut g = vec![0.0f32; dim];
        let mut ag = vec![0.0f32; dim];
        let mut acc = 0.0f64;
        for _ in 0..num_queries {
            gen.next_probe(&mut g);
            matvec(&g, &mut ag);
            let mut dot = 0.0f64;
            for i in 0..dim {
                dot += (g[i] as f64) * (ag[i] as f64);
            }
            acc += dot;
        }
        let est = (acc / (num_queries as f64)) as f32;
        return TraceEstimate {
            trace: est,
            deflated_trace: 0.0,
            residual_trace: est,
            top_eigenvalues: Vec::new(),
        };
    }

    // 1. Sketching stage: s = min(dim, m / 3) matrix-vector products Y = A S.
    let s = (num_queries / 3).min(dim);
    let mut sketch_gen = ProbeGenerator::new(dim, seed, probe_kind);
    let mut probe_f32 = vec![0.0f32; dim];
    let mut y_cols: Vec<Vec<f32>> = Vec::with_capacity(s);

    for _ in 0..s {
        sketch_gen.next_probe(&mut probe_f32);
        let mut y = vec![0.0f32; dim];
        matvec(&probe_f32, &mut y);
        y_cols.push(y);
    }

    // 2. Orthonormalize Q = QR(Y) via two-pass Modified Gram-Schmidt in f64.
    let q_cols = mgs2_orthonormalize(&y_cols, dim);
    let r = q_cols.len();

    // 3. Exact deflated trace: Tr(Q^T A Q) and Rayleigh quotient B = Q^T A Q (r matvecs).
    let mut aq_cols: Vec<Vec<f32>> = Vec::with_capacity(r);
    let mut q_f32 = vec![0.0f32; dim];
    let mut deflated_trace_f64 = 0.0f64;

    for q in &q_cols {
        for i in 0..dim {
            q_f32[i] = q[i] as f32;
        }
        let mut aq = vec![0.0f32; dim];
        matvec(&q_f32, &mut aq);
        let mut diag = 0.0f64;
        for i in 0..dim {
            diag += q[i] * (aq[i] as f64);
        }
        deflated_trace_f64 += diag;
        aq_cols.push(aq);
    }

    // Build symmetrized Rayleigh quotient B_sym = 0.5 * (Q^T A Q + (Q^T A Q)^T) for Ritz eigenvalues.
    let mut b_sym = vec![0.0f64; r * r];
    for i in 0..r {
        b_sym[i * r + i] = {
            let mut d = 0.0f64;
            for k in 0..dim {
                d += q_cols[i][k] * (aq_cols[i][k] as f64);
            }
            d
        };
        for j in (i + 1)..r {
            let mut bij = 0.0f64;
            let mut bji = 0.0f64;
            for k in 0..dim {
                bij += q_cols[i][k] * (aq_cols[j][k] as f64);
                bji += q_cols[j][k] * (aq_cols[i][k] as f64);
            }
            let sym_val = 0.5 * (bij + bji);
            b_sym[i * r + j] = sym_val;
            b_sym[j * r + i] = sym_val;
        }
    }
    let top_eigenvalues = symmetric_jacobi_eigenvalues(&b_sym, r);

    // 4. Deflated stochastic remainder: Tr((I - Q Q^T) A (I - Q Q^T)) using m_g = m - s - r probes.
    //    If r == dim, Q spans R^dim so (I - Q Q^T) = 0 and the trace is already exact!
    let m_g = num_queries.saturating_sub(s + r);
    let residual_trace_f64 = if r >= dim || m_g == 0 {
        0.0
    } else {
        // Independent RNG stream for residual probes (decorrelated from sketch S).
        let residual_seed = seed.wrapping_add(0xA076_1D64_78BD_642F);
        let mut res_gen = ProbeGenerator::new(dim, residual_seed, probe_kind);
        let mut g_f32 = vec![0.0f32; dim];
        let mut p_f64 = vec![0.0f64; dim];
        let mut p_f32 = vec![0.0f32; dim];
        let mut ap_f32 = vec![0.0f32; dim];
        let mut sum = 0.0f64;

        for _ in 0..m_g {
            res_gen.next_probe(&mut g_f32);
            for i in 0..dim {
                p_f64[i] = g_f32[i] as f64;
            }
            // Project p = (I - Q Q^T) g (two passes for orthogonality precision).
            for _pass in 0..2 {
                for q in &q_cols {
                    let mut dot = 0.0f64;
                    for i in 0..dim {
                        dot += q[i] * p_f64[i];
                    }
                    for i in 0..dim {
                        p_f64[i] -= dot * q[i];
                    }
                }
            }
            for i in 0..dim {
                p_f32[i] = p_f64[i] as f32;
            }
            matvec(&p_f32, &mut ap_f32);
            let mut quad = 0.0f64;
            for i in 0..dim {
                quad += p_f64[i] * (ap_f32[i] as f64);
            }
            sum += quad;
        }
        sum / (m_g as f64)
    };

    let deflated_trace = deflated_trace_f64 as f32;
    let residual_trace = residual_trace_f64 as f32;
    let trace = (deflated_trace_f64 + residual_trace_f64) as f32;

    TraceEstimate {
        trace,
        deflated_trace,
        residual_trace,
        top_eigenvalues,
    }
}

// ---------------------------------------------------------------------------
// Layer Curvature & Quantization Sensitivity Estimation
// ---------------------------------------------------------------------------

/// Compute `y = W * x` where `W` is row-major `[out_f, in_f]`.
#[inline]
fn matvec_w(w: &[f32], out_f: usize, in_f: usize, x: &[f32], y: &mut [f32]) {
    for r in 0..out_f {
        let row = &w[r * in_f..(r + 1) * in_f];
        y[r] = dense_dot_dense_simd(row, x);
    }
}

/// Compute `y = W^T * u` where `W` is row-major `[out_f, in_f]`.
#[inline]
fn matvec_wt(w: &[f32], out_f: usize, in_f: usize, u: &[f32], y: &mut [f32]) {
    y.fill(0.0);
    for r in 0..out_f {
        let ur = u[r];
        if ur != 0.0 {
            let row = &w[r * in_f..(r + 1) * in_f];
            axpy_simd(y, row, ur);
        }
    }
}

/// Estimate a linear layer's Frobenius energy, spectral norm, effective rank, and
/// curvature-weighted quantization sensitivity via Hutchinson++.
///
/// - `w`: row-major weight matrix `[out_f, in_f]` (`w.len() == out_f * in_f`).
/// - `act_cov_matvec_opt`: optional input activation covariance / Hessian matvec
///   $v \mapsto H_x v$ on $\mathbb{R}^{\text{in\_f}}$.
///   - When `None`, runs Hutchinson++ on the smaller Gram operator ($W^T W$ if `in_f <= out_f`,
///     else $W W^T$ — identical nonzero eigenvalues and trace $\|W\|_F^2$).
///   - When `Some(cov)`, runs Hutchinson++ on the symmetric PSD output curvature operator
///     $A = W H_x W^T \in \mathbb{R}^{\text{out\_f} \times \text{out\_f}}$, whose trace equals
///     $\operatorname{Tr}(W^T W H_x) = \mathbb{E}[\|W x\|_2^2]$.
pub fn estimate_layer_sensitivity<'a>(
    w: &[f32],
    out_f: usize,
    in_f: usize,
    act_cov_matvec_opt: Option<&'a mut dyn FnMut(&[f32], &mut [f32])>,
    num_queries: usize,
    seed: u64,
) -> LayerCurvature {
    assert_eq!(
        w.len(),
        out_f * in_f,
        "weight slice length {} != out_f ({out_f}) * in_f ({in_f})",
        w.len()
    );

    if out_f == 0 || in_f == 0 {
        return LayerCurvature {
            frobenius_energy: 0.0,
            curvature_trace: 0.0,
            spectral_norm: 0.0,
            effective_rank: 0.0,
            sensitivity: 0.0,
            top_eigenvalues: Vec::new(),
            trace_estimate: TraceEstimate {
                trace: 0.0,
                deflated_trace: 0.0,
                residual_trace: 0.0,
                top_eigenvalues: Vec::new(),
            },
        };
    }

    // Exact Frobenius energy ||W||_F^2 in f64.
    let mut frob_sq = 0.0f64;
    for &v in w {
        let vf = v as f64;
        frob_sq += vf * vf;
    }
    let frobenius_energy = frob_sq as f32;

    if frob_sq <= 1e-30 {
        return LayerCurvature {
            frobenius_energy: 0.0,
            curvature_trace: 0.0,
            spectral_norm: 0.0,
            effective_rank: 0.0,
            sensitivity: 0.0,
            top_eigenvalues: Vec::new(),
            trace_estimate: TraceEstimate {
                trace: 0.0,
                deflated_trace: 0.0,
                residual_trace: 0.0,
                top_eigenvalues: Vec::new(),
            },
        };
    }

    let queries = num_queries.max(3);
    let min_dim = out_f.min(in_f);

    let (trace_estimate, use_exact_frob) = match act_cov_matvec_opt {
        Some(cov_mv) => {
            // Symmetric PSD curvature operator A = W H_x W^T on R^{out_f}.
            let mut tmp_in = vec![0.0f32; in_f];
            let mut cov_in = vec![0.0f32; in_f];
            let est = hutchinson_pp_trace(
                |u: &[f32], y: &mut [f32]| {
                    matvec_wt(w, out_f, in_f, u, &mut tmp_in);
                    cov_mv(&tmp_in, &mut cov_in);
                    matvec_w(w, out_f, in_f, &cov_in, y);
                },
                out_f,
                queries,
                seed,
            );
            (est, false)
        }
        None => {
            // Run on smaller of W^T W (dim = in_f) or W W^T (dim = out_f).
            let est = if in_f <= out_f {
                let mut tmp_out = vec![0.0f32; out_f];
                hutchinson_pp_trace(
                    |v: &[f32], y: &mut [f32]| {
                        matvec_w(w, out_f, in_f, v, &mut tmp_out);
                        matvec_wt(w, out_f, in_f, &tmp_out, y);
                    },
                    in_f,
                    queries,
                    seed,
                )
            } else {
                let mut tmp_in = vec![0.0f32; in_f];
                hutchinson_pp_trace(
                    |u: &[f32], y: &mut [f32]| {
                        matvec_wt(w, out_f, in_f, u, &mut tmp_in);
                        matvec_w(w, out_f, in_f, &tmp_in, y);
                    },
                    out_f,
                    queries,
                    seed,
                )
            };
            (est, true)
        }
    };

    // Total curvature trace: when unweighted we also know Tr(W^T W) == ||W||_F^2, while
    // keeping Hutchinson++'s estimate exposed in `trace_estimate`.
    let curvature_trace = if use_exact_frob {
        // Use Hutchinson++ trace if finite & positive, or fallback to exact Frobenius energy.
        if trace_estimate.trace.is_finite() && trace_estimate.trace > 0.0 {
            trace_estimate.trace
        } else {
            frobenius_energy
        }
    } else {
        trace_estimate.trace.max(0.0)
    };

    // Largest Ritz eigenvalue approximates ||W||_2^2 (or lambda_max(W H_x W^T)).
    let lambda_max = trace_estimate
        .top_eigenvalues
        .first()
        .copied()
        .unwrap_or(0.0)
        .max(0.0);

    let spectral_norm = lambda_max.sqrt();

    // Effective (stable) rank: Tr(A) / lambda_max(A) in [1.0, min(out_f, in_f)].
    let numer_trace = if use_exact_frob {
        frobenius_energy
    } else {
        curvature_trace
    };
    let effective_rank = if lambda_max > 1e-30 && numer_trace > 0.0 {
        (numer_trace / lambda_max).clamp(1.0, min_dim as f32)
    } else {
        0.0
    };

    // Curvature-weighted sensitivity score:
    //   S(W) = Tr(A) * sqrt(min_dim / r_eff) = sqrt(Tr(A) * lambda_max * min_dim)
    // - Scales linearly with curvature energy Tr(A) (quadratic in W, linear in H_x).
    // - Amplifies spectrally concentrated / outlier-heavy layers (low effective rank r_eff)
    //   that suffer disproportionately under aggressive 1.5-bit lattice quantization.
    let sensitivity = if effective_rank > 0.0 && curvature_trace > 0.0 {
        let concentration = ((min_dim as f64) / (effective_rank as f64)).max(1.0);
        ((curvature_trace as f64) * concentration.sqrt()) as f32
    } else {
        0.0
    };

    let top_eigenvalues = trace_estimate.top_eigenvalues.clone();

    LayerCurvature {
        frobenius_energy,
        curvature_trace,
        spectral_norm,
        effective_rank,
        sensitivity,
        top_eigenvalues,
        trace_estimate,
    }
}

// ---------------------------------------------------------------------------
// Auto-Mixed-Precision Leech Budget Allocator (Greedy + Knapsack Refinement)
// ---------------------------------------------------------------------------

/// Compute the parameter-weighted average bits per weight realized by `choices`.
pub fn realized_bpw(layers: &[LayerBudgetSpec], choices: &[PrecisionChoice]) -> f32 {
    assert_eq!(layers.len(), choices.len());
    let mut total_bits = 0.0f64;
    let mut total_params = 0.0f64;
    for (layer, &choice) in layers.iter().zip(choices.iter()) {
        let p = layer.num_params as f64;
        total_params += p;
        total_bits += p * (choice.bpw() as f64);
    }
    if total_params <= 0.0 {
        0.0
    } else {
        (total_bits / total_params) as f32
    }
}

/// Compute total preserved sensitivity score $\sum_i s_i \cdot \text{fidelity}(c_i)$.
pub fn total_preserved_sensitivity(layers: &[LayerBudgetSpec], choices: &[PrecisionChoice]) -> f64 {
    assert_eq!(layers.len(), choices.len());
    layers
        .iter()
        .zip(choices.iter())
        .map(|(l, &c)| (l.sensitivity.max(0.0) as f64) * (c.fidelity_weight() as f64))
        .sum()
}

/// Automatically assign per-layer precision (`Leech1_5` / `Leech2_5` / `Bf16`) to maximize
/// total curvature sensitivity preserved while staying within `target_bpw`.
///
/// Uses a concave multiple-choice knapsack solver:
/// 1. Starts all layers at `Leech1_5` (`1.667 bpw`).
/// 2. Greedily applies the feasible upgrade (`Leech1_5 -> Leech2_5` or `Leech2_5 -> Bf16`)
///    with maximum marginal sensitivity gain per additional bit ($\Delta g / \Delta b$).
/// 3. Runs a knapsack swap-refinement pass checking whether promoting a high-sensitivity
///    layer to `Bf16` by downgrading lower-efficiency upgrades strictly increases total
///    preserved sensitivity within the bit budget.
pub fn auto_assign_leech_precision(
    layers: &[LayerBudgetSpec],
    target_bpw: f32,
) -> Vec<PrecisionChoice> {
    let n = layers.len();
    if n == 0 {
        return Vec::new();
    }

    let bpw_15 = PrecisionChoice::Leech1_5.bpw() as f64;
    let bpw_25 = PrecisionChoice::Leech2_5.bpw() as f64;
    let bpw_16 = PrecisionChoice::Bf16.bpw() as f64;

    let fid_15 = PrecisionChoice::Leech1_5.fidelity_weight() as f64;
    let fid_25 = PrecisionChoice::Leech2_5.fidelity_weight() as f64;
    let fid_16 = PrecisionChoice::Bf16.fidelity_weight() as f64;

    if !target_bpw.is_finite() || (target_bpw as f64) <= bpw_15 + 1e-7 {
        return vec![PrecisionChoice::Leech1_5; n];
    }
    if (target_bpw as f64) >= bpw_16 - 1e-7 {
        return vec![PrecisionChoice::Bf16; n];
    }

    let total_params: f64 = layers.iter().map(|l| l.num_params as f64).sum();
    if total_params <= 0.0 {
        return vec![PrecisionChoice::Leech1_5; n];
    }

    let budget_bits = (target_bpw as f64) * total_params;
    let mut used_bits = bpw_15 * total_params;
    let eps_bits = 1e-6 * total_params;
    let mut choices = vec![PrecisionChoice::Leech1_5; n];

    // Normalized positive sensitivity (keep tiny floor so zero-sensitivity layers still break
    // ties cleanly and deterministically when budget permits).
    let sens: Vec<f64> = layers
        .iter()
        .map(|l| {
            if l.sensitivity.is_finite() && l.sensitivity > 0.0 {
                l.sensitivity as f64
            } else {
                1e-12
            }
        })
        .collect();

    let next_upgrade = |idx: usize, cur: PrecisionChoice| -> Option<(PrecisionChoice, f64, f64)> {
        let p = layers[idx].num_params as f64;
        if p <= 0.0 {
            return None;
        }
        match cur {
            PrecisionChoice::Leech1_5 => {
                let d_bits = (bpw_25 - bpw_15) * p;
                let d_gain = sens[idx] * (fid_25 - fid_15);
                Some((PrecisionChoice::Leech2_5, d_bits, d_gain))
            }
            PrecisionChoice::Leech2_5 => {
                let d_bits = (bpw_16 - bpw_25) * p;
                let d_gain = sens[idx] * (fid_16 - fid_25);
                Some((PrecisionChoice::Bf16, d_bits, d_gain))
            }
            PrecisionChoice::Bf16 => None,
        }
    };

    // Phase 1: Concave marginal sensitivity-per-bit greedy allocator.
    loop {
        let rem_bits = budget_bits - used_bits + eps_bits;
        let mut best: Option<(usize, PrecisionChoice, f64, f64, f64)> = None;

        for idx in 0..n {
            if let Some((next_choice, d_bits, d_gain)) = next_upgrade(idx, choices[idx]) {
                if d_bits <= rem_bits {
                    let ratio = d_gain / d_bits;
                    let is_better = match best {
                        None => true,
                        Some((best_idx, _, _, best_gain, best_ratio)) => {
                            ratio > best_ratio + 1e-15
                                || ((ratio - best_ratio).abs() <= 1e-15
                                    && (d_gain > best_gain + 1e-15
                                        || ((d_gain - best_gain).abs() <= 1e-15 && idx < best_idx)))
                        }
                    };
                    if is_better {
                        best = Some((idx, next_choice, d_bits, d_gain, ratio));
                    }
                }
            }
        }

        match best {
            Some((idx, next_choice, d_bits, _, _)) => {
                choices[idx] = next_choice;
                used_bits += d_bits;
            }
            None => break,
        }
    }

    // Phase 2: Discrete knapsack refinement — check if promoting a high-sensitivity layer
    // directly to Bf16 (or Leech2_5) by reclaiming lower-efficiency upgrades strictly improves
    // total preserved sensitivity while staying within `budget_bits`.
    let current_gain = |ch: &[PrecisionChoice]| -> f64 {
        (0..n)
            .map(|i| sens[i] * (ch[i].fidelity_weight() as f64))
            .sum()
    };

    // Candidate order: highest sensitivity layers not yet at Bf16.
    let mut candidates: Vec<usize> = (0..n)
        .filter(|&i| choices[i] != PrecisionChoice::Bf16 && layers[i].num_params > 0)
        .collect();
    candidates.sort_by(|&a, &b| {
        sens[b]
            .partial_cmp(&sens[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    for &cand in candidates.iter().take(16) {
        let p_cand = layers[cand].num_params as f64;
        let cur = choices[cand];
        let target_state = PrecisionChoice::Bf16;
        let need_bits = (target_state.bpw() as f64 - cur.bpw() as f64) * p_cand;
        if need_bits > budget_bits - bpw_15 * total_params + eps_bits {
            continue;
        }
        if used_bits + need_bits <= budget_bits + eps_bits {
            choices[cand] = target_state;
            used_bits += need_bits;
            continue;
        }

        // Try reclaiming the lowest-efficiency upgrades from other layers until `cand` fits.
        let mut trial = choices.clone();
        let mut trial_bits = used_bits + need_bits;
        trial[cand] = target_state;

        // Build list of reversible downgrade steps sorted by lowest gain-per-bit lost.
        let mut feasible = true;
        while trial_bits > budget_bits + eps_bits {
            let mut worst: Option<(usize, PrecisionChoice, f64, f64)> = None;
            for j in 0..n {
                if j == cand || layers[j].num_params == 0 {
                    continue;
                }
                let pj = layers[j].num_params as f64;
                let step = match trial[j] {
                    PrecisionChoice::Bf16 => Some((
                        PrecisionChoice::Leech2_5,
                        (bpw_16 - bpw_25) * pj,
                        sens[j] * (fid_16 - fid_25),
                    )),
                    PrecisionChoice::Leech2_5 => Some((
                        PrecisionChoice::Leech1_5,
                        (bpw_25 - bpw_15) * pj,
                        sens[j] * (fid_25 - fid_15),
                    )),
                    PrecisionChoice::Leech1_5 => None,
                };
                if let Some((prev_choice, freed_bits, lost_gain)) = step {
                    let loss_ratio = lost_gain / freed_bits;
                    let is_worse = match worst {
                        None => true,
                        Some((_, _, _, best_loss_ratio)) => loss_ratio < best_loss_ratio,
                    };
                    if is_worse {
                        worst = Some((j, prev_choice, freed_bits, loss_ratio));
                    }
                }
            }
            match worst {
                Some((j, prev_choice, freed_bits, _)) => {
                    trial[j] = prev_choice;
                    trial_bits -= freed_bits;
                }
                None => {
                    feasible = false;
                    break;
                }
            }
        }

        if feasible {
            // Re-fill any leftover slack greedily before comparing total gain.
            loop {
                let rem = budget_bits - trial_bits + eps_bits;
                let mut best_fill: Option<(usize, PrecisionChoice, f64, f64)> = None;
                for j in 0..n {
                    if let Some((nc, db, dg)) = next_upgrade(j, trial[j]) {
                        if db <= rem {
                            let r = dg / db;
                            if best_fill.is_none_or(|(_, _, _, br)| r > br) {
                                best_fill = Some((j, nc, db, r));
                            }
                        }
                    }
                }
                match best_fill {
                    Some((j, nc, db, _)) => {
                        trial[j] = nc;
                        trial_bits += db;
                    }
                    None => break,
                }
            }

            if current_gain(&trial) > current_gain(&choices) + 1e-12 {
                choices = trial;
                used_bits = trial_bits;
            }
        }
    }

    choices
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e8::HadamardMode;
    use crate::leech::ContiguousLeechWeightStore;

    /// Build a dense symmetric PSD matrix $A = Q \operatorname{diag}(\lambda) Q^T$ via
    /// orthogonal Householder/Givens mixing so eigenvectors are non-axis-aligned.
    fn make_rotated_psd(eigs: &[f32], seed: u64) -> Vec<f32> {
        let d = eigs.len();
        // Start with diagonal matrix in f64 and apply 3*d deterministic Givens rotations.
        let mut a = vec![0.0f64; d * d];
        for i in 0..d {
            a[i * d + i] = eigs[i] as f64;
        }
        let mut rng = SplitMix64::new(seed);
        for _ in 0..(3 * d) {
            let p = (rng.next_u64() as usize) % d;
            let mut q = (rng.next_u64() as usize) % d;
            if p == q {
                q = (p + 1) % d;
            }
            let theta = ((rng.next_u64() & 0xFFFF) as f64 / 65536.0) * std::f64::consts::TAU;
            let c = theta.cos();
            let s = theta.sin();
            // Left multiply: rows p, q
            for j in 0..d {
                let apj = a[p * d + j];
                let aqj = a[q * d + j];
                a[p * d + j] = c * apj - s * aqj;
                a[q * d + j] = s * apj + c * aqj;
            }
            // Right multiply: cols p, q
            for i in 0..d {
                let aip = a[i * d + p];
                let aiq = a[i * d + q];
                a[i * d + p] = c * aip - s * aiq;
                a[i * d + q] = s * aip + c * aiq;
            }
        }
        a.into_iter().map(|x| x as f32).collect()
    }

    fn dense_mv(a: &[f32], d: usize) -> impl FnMut(&[f32], &mut [f32]) + '_ {
        move |x: &[f32], y: &mut [f32]| {
            for r in 0..d {
                let row = &a[r * d..(r + 1) * d];
                y[r] = dense_dot_dense_simd(row, x);
            }
        }
    }

    #[test]
    fn hutchinson_pp_exact_on_low_rank_psd() {
        let d = 64usize;
        let rank = 6usize;
        let mut eigs = vec![0.0f32; d];
        for i in 0..rank {
            eigs[i] = (rank - i) as f32 * 3.5;
        }
        let true_trace: f32 = eigs.iter().sum();
        let a = make_rotated_psd(&eigs, 0x1111_2222);

        // Budget m = 30 => s = 10 >= rank = 6, so Q captures the entire column space!
        let est = hutchinson_pp_trace(dense_mv(&a, d), d, 30, 42);
        let rel_err = (est.trace - true_trace).abs() / true_trace;
        assert!(
            rel_err < 1e-4,
            "Hutchinson++ should recover exact rank-{rank} trace: got {}, want {true_trace} (rel_err={rel_err:.2e})",
            est.trace
        );
        assert!(
            est.residual_trace.abs() < 1e-3,
            "residual trace on rank-{rank} matrix should vanish, got {}",
            est.residual_trace
        );
        // Top eigenvalue should match eigs[0] = 21.0
        assert!(
            (est.top_eigenvalues[0] - eigs[0]).abs() < 1e-2,
            "top eigenvalue mismatch: got {}, want {}",
            est.top_eigenvalues[0],
            eigs[0]
        );
    }

    #[test]
    fn hutchinson_pp_beats_standard_hutchinson_variance_reduction() {
        // Classic Meyer-Musco-Musco-Woodruff (2021) benchmark: power-law decaying PSD spectrum
        // lambda_i = (i + 1)^(-1.5) in d = 128 across 16 independent seeds.
        let d = 128usize;
        let eigs: Vec<f32> = (0..d)
            .map(|i| ((i + 1) as f32).powf(-1.5) * 10.0)
            .collect();
        let true_trace: f32 = eigs.iter().sum();
        let a = make_rotated_psd(&eigs, 0xCAFE_BABE);

        let num_queries = 48usize; // s = 16 sketch + 16 exact + 16 residual probes
        let trials = 16usize;
        let mut sq_err_hutch = 0.0f64;
        let mut sq_err_hpp = 0.0f64;

        for t in 0..trials {
            let seed = 0x5EED_0000 + t as u64 * 997;
            let h_est = hutchinson_trace(dense_mv(&a, d), d, num_queries, seed);
            let hpp_est = hutchinson_pp_trace(dense_mv(&a, d), d, num_queries, seed);
            sq_err_hutch += ((h_est - true_trace) as f64).powi(2);
            sq_err_hpp += ((hpp_est.trace - true_trace) as f64).powi(2);
        }

        let rmse_hutch = (sq_err_hutch / trials as f64).sqrt() / (true_trace as f64);
        let rmse_hpp = (sq_err_hpp / trials as f64).sqrt() / (true_trace as f64);
        println!(
            "[hutchinson++] m={num_queries} d={d} (power-law -1.5, 16 seeds): \
             Hutchinson rel_RMSE={:.4}%, Hutchinson++ rel_RMSE={:.4}% ({:.2}x lower error)",
            rmse_hutch * 100.0,
            rmse_hpp * 100.0,
            rmse_hutch / rmse_hpp.max(1e-12),
        );

        assert!(
            rmse_hpp < rmse_hutch * 0.25,
            "Hutchinson++ must achieve >>4x lower relative RMSE than standard Hutchinson at m={num_queries}: \
             hpp_rmse={rmse_hpp:.5}, hutch_rmse={rmse_hutch:.5} (ratio={:.2}x)",
            rmse_hutch / rmse_hpp.max(1e-12)
        );
        assert!(
            rmse_hpp < 0.02,
            "Hutchinson++ relative RMSE at m={num_queries} should be < 2%, got {:.4}%",
            rmse_hpp * 100.0
        );

        // Also check O(1/m) scaling: doubling m from 24 -> 72 reduces Hutchinson++ error > 2.5x!
        let mut sq_err_m24 = 0.0f64;
        let mut sq_err_m72 = 0.0f64;
        for t in 0..trials {
            let seed = 0xBEEF_0000 + t as u64 * 131;
            let e24 = hutchinson_pp_trace(dense_mv(&a, d), d, 24, seed);
            let e72 = hutchinson_pp_trace(dense_mv(&a, d), d, 72, seed);
            sq_err_m24 += ((e24.trace - true_trace) as f64).powi(2);
            sq_err_m72 += ((e72.trace - true_trace) as f64).powi(2);
        }
        let r24 = (sq_err_m24 / trials as f64).sqrt();
        let r72 = (sq_err_m72 / trials as f64).sqrt();
        println!(
            "[hutchinson++] O(1/m) scaling: m=24 RMSE={:.5}, m=72 RMSE={:.5} ({:.2}x reduction for 3x queries)",
            r24 / (true_trace as f64),
            r72 / (true_trace as f64),
            r24 / r72.max(1e-12),
        );
        assert!(
            r72 < r24 * 0.45,
            "Hutchinson++ should scale faster than O(1/sqrt(m)): r24={r24:.5}, r72={r72:.5}"
        );
    }

    #[test]
    fn hutchinson_pp_kerdock_etf_probes_accurate() {
        let d = 64usize;
        let eigs: Vec<f32> = (0..d)
            .map(|i| 5.0 / ((i + 1) as f32).powf(1.3))
            .collect();
        let true_trace: f32 = eigs.iter().sum();
        let a = make_rotated_psd(&eigs, 0xE7F0_1234);

        let est = hutchinson_pp_trace_with_probes(
            dense_mv(&a, d),
            d,
            36,
            12345,
            ProbeKind::KerdockEtf,
        );
        let rel_err = (est.trace - true_trace).abs() / true_trace;
        assert!(
            rel_err < 0.05,
            "Kerdock ETF Hutchinson++ trace mismatch: got {}, want {true_trace} (rel_err={rel_err:.4})",
            est.trace
        );
    }

    #[test]
    fn estimate_layer_sensitivity_ranks_outliers_and_covariance() {
        let (out_f, in_f) = (48usize, 48usize);

        // 1. Flat isotropic layer: W_flat = I_48 * 0.5 -> ||W||_F^2 = 12.0, ||W||_2 = 0.5, r_eff = 48
        let mut w_flat = vec![0.0f32; out_f * in_f];
        for i in 0..out_f {
            w_flat[i * in_f + i] = 0.5;
        }

        // 2. Concentrated low-rank spike with the EXACT SAME Frobenius energy ||W||_F^2 = 12.0
        //    (rank 2: sigma_1 = sigma_2 = sqrt(6) => r_eff = 2.0)
        let mut w_spike = vec![0.0f32; out_f * in_f];
        let s = (6.0f32).sqrt();
        w_spike[0] = s;
        w_spike[in_f + 1] = s;

        let curv_flat = estimate_layer_sensitivity(&w_flat, out_f, in_f, None, 36, 7);
        let curv_spike = estimate_layer_sensitivity(&w_spike, out_f, in_f, None, 36, 7);

        assert!((curv_flat.frobenius_energy - 12.0).abs() < 1e-4);
        assert!((curv_spike.frobenius_energy - 12.0).abs() < 1e-4);
        assert!(
            (curv_flat.effective_rank - 48.0).abs() < 4.0,
            "isotropic layer r_eff should be ~48, got {}",
            curv_flat.effective_rank
        );
        assert!(
            (curv_spike.effective_rank - 2.0).abs() < 0.2,
            "rank-2 layer r_eff should be ~2, got {}",
            curv_spike.effective_rank
        );
        assert!(
            curv_spike.sensitivity > curv_flat.sensitivity * 3.0,
            "concentrated outlier layer must have much higher sensitivity: spike={} vs flat={}",
            curv_spike.sensitivity,
            curv_flat.sensitivity
        );

        // 3. Activation covariance weighting: scaling H_x by 5.0 multiplies curvature & sensitivity by 5.0
        let mut cov_1x = |x: &[f32], y: &mut [f32]| {
            for i in 0..x.len() {
                y[i] = x[i] * (if i < 4 { 4.0 } else { 1.0 });
            }
        };
        let mut cov_5x = |x: &[f32], y: &mut [f32]| {
            for i in 0..x.len() {
                y[i] = x[i] * (if i < 4 { 20.0 } else { 5.0 });
            }
        };
        let c1 = estimate_layer_sensitivity(&w_flat, out_f, in_f, Some(&mut cov_1x), 36, 99);
        let c5 = estimate_layer_sensitivity(&w_flat, out_f, in_f, Some(&mut cov_5x), 36, 99);
        let ratio = c5.sensitivity / c1.sensitivity;
        assert!(
            (ratio - 5.0).abs() < 0.05,
            "activation-covariance sensitivity should scale linearly with H_x: ratio={ratio:.4}"
        );
    }

    #[test]
    fn auto_assign_leech_precision_respects_budget_and_beats_uniform_sqnr() {
        // Construct 6 layers (96 x 96 each so Leech Lambda_24 has exact 96-element groups)
        // with strongly varying spectral curvature / sensitivity.
        let (out_f, in_f) = (96usize, 96usize);
        let mut rng = SplitMix64::new(0x2424_5678);
        let scales = [0.08f32, 0.10, 0.25, 0.35, 0.90, 1.80];

        let mut weights: Vec<Vec<f32>> = Vec::new();
        let mut specs: Vec<LayerBudgetSpec> = Vec::new();

        for (li, &sc) in scales.iter().enumerate() {
            let mut w = vec![0.0f32; out_f * in_f];
            for v in &mut w {
                let u1 = ((rng.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0;
                let u2 = ((rng.next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0;
                *v = (u1 + u2) * 0.5 * sc;
            }
            // Add a dominant low-rank spike on the top-2 sensitive layers.
            if li >= 4 {
                for r in 0..out_f {
                    for c in 0..in_f {
                        let u = ((r as f32) * 0.13).sin();
                        let v = ((c as f32) * 0.17).cos();
                        w[r * in_f + c] += sc * 2.2 * u * v;
                    }
                }
            }
            let curv = estimate_layer_sensitivity(&w, out_f, in_f, None, 24, 1000 + li as u64);
            specs.push(LayerBudgetSpec {
                name: format!("layer_{li}"),
                num_params: out_f * in_f,
                sensitivity: curv.sensitivity,
            });
            weights.push(w);
        }

        // Sweep target budgets from 1.667 up to 16.0 bpw and assert strict budget compliance.
        for &target in &[1.667f32, 2.0, 2.2, 2.667, 4.5, 8.0, 16.0] {
            let choices = auto_assign_leech_precision(&specs, target);
            let r_bpw = realized_bpw(&specs, &choices);
            assert!(
                r_bpw <= target + 1e-4,
                "realized_bpw {r_bpw:.4} exceeded target_bpw {target:.4}: {choices:?}"
            );
        }

        // At target_bpw = 2.20 bpw (halfway between 1.667 and 2.667), the top-3 highest-sensitivity
        // layers should get Leech2_5 and bottom-3 get Leech1_5.
        let target = 2.20f32;
        let auto_choices = auto_assign_leech_precision(&specs, target);
        let realized = realized_bpw(&specs, &auto_choices);
        assert!(realized <= target + 1e-4 && realized >= 2.0);
        assert_eq!(auto_choices[5], PrecisionChoice::Leech2_5);
        assert_eq!(auto_choices[4], PrecisionChoice::Leech2_5);
        assert_eq!(auto_choices[0], PrecisionChoice::Leech1_5);

        // Compare total quantization SQNR across all 6 layers against an inverted (anti-sensitivity)
        // allocation with the EXACT SAME average bpw!
        let eval_sqnr_db = |choices: &[PrecisionChoice]| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (w, &ch) in weights.iter().zip(choices.iter()) {
                let recon: Vec<f32> = match ch {
                    PrecisionChoice::Bf16 => w
                        .iter()
                        .map(|&x| half::bf16::from_f32(x).to_f32())
                        .collect(),
                    PrecisionChoice::Leech2_5 => ContiguousLeechWeightStore::from_f32_row_major(
                        out_f,
                        in_f,
                        w,
                        LeechBits::Bit2_5,
                        HadamardMode::Right,
                    )
                    .to_f32_row_major(),
                    PrecisionChoice::Leech1_5 => ContiguousLeechWeightStore::from_f32_row_major(
                        out_f,
                        in_f,
                        w,
                        LeechBits::Bit1_5,
                        HadamardMode::Right,
                    )
                    .to_f32_row_major(),
                };
                for (&a, &b) in w.iter().zip(recon.iter()) {
                    let af = a as f64;
                    let df = af - (b as f64);
                    sig += af * af;
                    err += df * df;
                }
            }
            10.0 * (sig / err.max(1e-30)).log10()
        };

        let mut reversed = auto_choices.clone();
        reversed.reverse();
        assert!(
            (realized_bpw(&specs, &reversed) - realized).abs() < 1e-5,
            "comparison allocation must have identical bpw"
        );

        let sqnr_auto = eval_sqnr_db(&auto_choices);
        let sqnr_rev = eval_sqnr_db(&reversed);
        let sqnr_uniform_15 = eval_sqnr_db(&vec![PrecisionChoice::Leech1_5; specs.len()]);
        println!(
            "[auto_mixed_leech] target={target:.2} realized={realized:.2} bpw: \
             auto SQNR={sqnr_auto:.2} dB vs inverted(same bpw)={sqnr_rev:.2} dB vs uniform_1.5b={sqnr_uniform_15:.2} dB"
        );

        assert!(
            sqnr_auto > sqnr_rev + 3.0,
            "Hutchinson++ auto-mixed Leech must beat inverted allocation at identical bpw ({realized:.2}): \
             auto={sqnr_auto:.2} dB vs inverted={sqnr_rev:.2} dB"
        );
        assert!(
            sqnr_auto > sqnr_uniform_15 + 3.0,
            "Hutchinson++ auto-mixed Leech ({realized:.2} bpw) must strongly beat uniform 1.5b: \
             auto={sqnr_auto:.2} dB vs uniform_1.5b={sqnr_uniform_15:.2} dB"
        );

        // At target_bpw = 4.5 bpw (above 2.667), the single highest-sensitivity layer gets BF16!
        let choices_45 = auto_assign_leech_precision(&specs, 4.5);
        assert!(
            choices_45.contains(&PrecisionChoice::Bf16),
            "at 4.5 bpw at least one high-sensitivity layer should be kept in BF16: {choices_45:?}"
        );
        assert_eq!(choices_45[5], PrecisionChoice::Bf16);
    }
}
