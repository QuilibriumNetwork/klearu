//! Analytic Equiangular Tight Frames (Kerdock / Bent-Function Mutually Unbiased Bases)
//! with **zero stored dense weight matrices**, [`ZeroWeightEtfMlp`], and an iterative
//! Welch-bound alternating-projection ETF builder for arbitrary dimensions.
//!
//! ## Analytic Kerdock / Finite-Field MUB Construction ($d = 2^{2r}$)
//!
//! For any even power of two $d = 2^{2r}$ (`4, 16, 64, 256, 1024, 4096, ...`), split each
//! coordinate index $i \in \{0,\dots,d-1\}$ into $(a, b) \in \mathbb{F}_2^r \times \mathbb{F}_2^r$
//! and identify $\mathbb{F}_2^r \cong \mathbb{F}_{2^r}$ via a primitive polynomial $p(x)$.
//! For each field element $\alpha_m \in \mathbb{F}_{2^r}$ ($m = 0,\dots,2^r - 1$, with $\alpha_0 = 0$),
//! define the sign mask
//!
//! $$\sigma_m(a, b) = (-1)^{\langle a,\, \alpha_m \odot b \rangle_{\mathbb{F}_2}}$$
//!
//! and the orthonormal basis $B_m = H_d \operatorname{diag}(\sigma_m)$, where $H_d$ is the
//! normalized Walsh–Hadamard matrix. For any two distinct bases $m \ne n$, $\Delta = \alpha_m \oplus \alpha_n \ne 0$
//! is invertible in $\mathbb{F}_{2^r}$, so $\sigma_m \odot \sigma_n$ is a **perfect bent function**
//! and **every** inter-base inner product has magnitude **exactly** $1/\sqrt{d}$:
//!
//! - Exact Parseval tight frame: $F = \frac{1}{\sqrt{M}}[B_0;\dots;B_{M-1}]$ satisfies $F^T F = I_d$.
//! - Exact MUB coherence: $\max_{i \ne j} \frac{|\langle f_i, f_j \rangle|}{\|f_i\|\|f_j\|} = \frac{1}{\sqrt{d}}$
//!   for up to $M = \sqrt{d}$ bases ($d\sqrt{d}$ atoms, e.g. 4,096 atoms at $d=256$, 32,768 at $d=1024$).
//! - $O(N \log d)$ analysis/synthesis via [`crate::e8::fwht_block_inplace`] with only 1 bit per mask entry.
//!
//! ## Odd Power-of-Two Dimensions ($d = 2^{2r+1}$)
//!
//! For odd $n = 2r+1$ (`8, 32, 128, 512, 2048, ...`), uses exact **Gold quadratic-phase** masks
//! $\sigma_m(x) = (-1)^{(\alpha_m \odot x^3) \& 1}$ over $\mathbb{F}_{2^n}$. Because
//! $\gcd(3, 2^n - 1) = 1$ for all odd $n$, every pairwise difference is a semi-bent quadratic form
//! with 1-dimensional radical, achieving exact 3-valued coherence $\{0, \pm\sqrt{2/d}\}$ across
//! up to $d$ bases while preserving $F^T F = I_d$.

use crate::blas::{sgemm_nn, sgemm_nt};
use crate::e8::fwht_block_inplace;

/// Primitive polynomials over $\mathbb{F}_2$ for field degrees `r = 1..=16`.
/// Bit `k` is the coefficient of $x^k$ (including the leading $x^r$ term).
#[inline]
fn gf2_primitive_poly(deg: u32) -> u32 {
    match deg {
        1 => 0x3,     // x + 1
        2 => 0x7,     // x^2 + x + 1
        3 => 0xB,     // x^3 + x + 1
        4 => 0x13,    // x^4 + x + 1
        5 => 0x25,    // x^5 + x^2 + 1
        6 => 0x43,    // x^6 + x + 1
        7 => 0x83,    // x^7 + x + 1
        8 => 0x11D,   // x^8 + x^4 + x^3 + x^2 + 1
        9 => 0x211,   // x^9 + x^4 + 1
        10 => 0x409,  // x^10 + x^3 + 1
        11 => 0x805,  // x^11 + x^2 + 1
        12 => 0x1053, // x^12 + x^6 + x^4 + x + 1
        13 => 0x201B, // x^13 + x^4 + x^3 + x + 1
        14 => 0x402B, // x^14 + x^5 + x^3 + x + 1
        15 => 0x8003, // x^15 + x + 1
        16 => 0x1002D, // x^16 + x^5 + x^3 + x^2 + 1
        _ => panic!("unsupported GF(2^r) degree {deg}; supported range is 1..=16"),
    }
}

/// Multiplication $a \odot b$ in $\mathbb{F}_{2^r} \cong \mathbb{F}_2[x]/(p(x))$.
#[inline]
fn gf2r_mul(mut a: u32, mut b: u32, r: u32, poly: u32) -> u32 {
    let high_bit = 1u32 << r;
    let mut res = 0u32;
    for _ in 0..r {
        if (b & 1) != 0 {
            res ^= a;
        }
        a <<= 1;
        if (a & high_bit) != 0 {
            a ^= poly;
        }
        b >>= 1;
    }
    res
}

/// Analytic Kerdock / Bent-Function / Gold Mutually Unbiased Bases Parseval Tight Frame.
///
/// Stores **no dense weight matrix** — only bit-packed sign masks (`1` bit per coordinate
/// per base) — and executes exact $O(N \log d)$ analysis ($y = F x$) and synthesis ($x = F^T y$)
/// via the fast Walsh–Hadamard transform.
#[derive(Debug, Clone)]
pub struct AnalyticEtf {
    dim: usize,
    num_bases: usize,
    words_per_base: usize,
    /// Bit-packed sign masks: `[num_bases * words_per_base]`.
    /// Bit `i` of base `m` is `1` for `-1.0` and `0` for `+1.0`.
    masks: Vec<u64>,
}

impl AnalyticEtf {
    /// Construct an analytic Parseval tight frame of `num_bases * dim` atoms in $\mathbb{R}^{\text{dim}}$.
    ///
    /// - `dim` must be a power of 2 with `dim >= 4` (and `dim <= 65536` for odd powers,
    ///   or `dim <= 1 << 32` for even powers).
    /// - `num_bases` must be `>= 1`.
    pub fn new(dim: usize, num_bases: usize) -> Self {
        assert!(
            dim >= 4 && dim.is_power_of_two(),
            "AnalyticEtf requires dim >= 4 to be a power of 2, got {dim}"
        );
        assert!(num_bases >= 1, "num_bases must be >= 1");

        let n = dim.trailing_zeros();
        let words_per_base = dim.div_ceil(64);
        let mut masks = vec![0u64; num_bases * words_per_base];

        if n % 2 == 0 {
            // Even power of 2: d = 2^{2r} -> exact Kerdock / finite-field bent MUBs!
            let r = n / 2;
            let field_size = 1usize << r;
            let poly_r = gf2_primitive_poly(r);
            let mut mul_b = vec![0u32; field_size];

            // Base m = 0 has sigma_0 = +1 (all zero bits, pure Walsh–Hadamard).
            for m in 1..num_bases {
                let base_off = m * words_per_base;
                if m < field_size {
                    let alpha = m as u32;
                    for b in 0..field_size {
                        mul_b[b] = gf2r_mul(alpha, b as u32, r, poly_r);
                    }
                    for a in 0..field_size {
                        let a_u32 = a as u32;
                        let a_shift = a << r;
                        for b in 0..field_size {
                            let parity = (a_u32 & mul_b[b]).count_ones() & 1;
                            if parity != 0 {
                                let idx = a_shift | b;
                                masks[base_off + (idx >> 6)] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                } else {
                    // Extension beyond sqrt(dim) bases: combine bent bilinear form with
                    // quadratic diagonal phase over GF(2^r) (still an exact orthogonal base!).
                    let alpha = ((m % (field_size - 1)) + 1) as u32;
                    let quad_a = ((m / (field_size - 1)) as u32).wrapping_mul(0x9E37_79B9)
                        & ((field_size as u32) - 1);
                    let quad_b = (((m as u32) ^ (m as u32 >> 2)).wrapping_mul(0x517C_C1B7))
                        & ((field_size as u32) - 1);
                    for b in 0..field_size {
                        mul_b[b] = gf2r_mul(alpha, b as u32, r, poly_r);
                    }
                    for a in 0..field_size {
                        let a_u32 = a as u32;
                        let a_shift = a << r;
                        let qa = if quad_a != 0 {
                            let a2 = gf2r_mul(a_u32, a_u32, r, poly_r);
                            (a_u32 & gf2r_mul(quad_a, a2, r, poly_r)).count_ones() & 1
                        } else {
                            0
                        };
                        for b in 0..field_size {
                            let b_u32 = b as u32;
                            let qb = if quad_b != 0 {
                                let b2 = gf2r_mul(b_u32, b_u32, r, poly_r);
                                (b_u32 & gf2r_mul(quad_b, b2, r, poly_r)).count_ones() & 1
                            } else {
                                0
                            };
                            let bil = (a_u32 & mul_b[b]).count_ones() & 1;
                            if (bil ^ qa ^ qb) != 0 {
                                let idx = a_shift | b;
                                masks[base_off + (idx >> 6)] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                }
            }
        } else {
            // Odd power of 2: d = 2^{2r+1} -> exact Gold semi-bent quadratic masks over GF(2^n)!
            let poly_n = gf2_primitive_poly(n);
            let mut x_cubed = vec![0u32; dim];
            for x in 0..dim {
                let xu = x as u32;
                let x2 = gf2r_mul(xu, xu, n, poly_n);
                x_cubed[x] = gf2r_mul(x2, xu, n, poly_n);
            }

            // Base m = 0 has sigma_0 = +1 (pure Walsh–Hadamard).
            for m in 1..num_bases {
                let base_off = m * words_per_base;
                if m < dim {
                    let alpha = m as u32;
                    for x in 0..dim {
                        let bit = gf2r_mul(alpha, x_cubed[x], n, poly_n) & 1;
                        if bit != 0 {
                            masks[base_off + (x >> 6)] |= 1u64 << (x & 63);
                        }
                    }
                } else {
                    // Extension beyond dim bases: second Gold exponent x^5 (gcd(2, n) == 1 for odd n)
                    // combined with linear-rotated cubic term.
                    let alpha = ((m % (dim - 1)) + 1) as u32;
                    let beta = (((m / (dim - 1)) % (dim - 1)) + 1) as u32;
                    for x in 0..dim {
                        let xu = x as u32;
                        let x2 = gf2r_mul(xu, xu, n, poly_n);
                        let x4 = gf2r_mul(x2, x2, n, poly_n);
                        let x5 = gf2r_mul(x4, xu, n, poly_n);
                        let bit = (gf2r_mul(alpha, x_cubed[x], n, poly_n)
                            ^ gf2r_mul(beta, x5, n, poly_n))
                            & 1;
                        if bit != 0 {
                            masks[base_off + (x >> 6)] |= 1u64 << (x & 63);
                        }
                    }
                }
            }
        }

        Self {
            dim,
            num_bases,
            words_per_base,
            masks,
        }
    }

    /// Ambient input/output dimension `d`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of orthonormal bases `M` stacked in the frame.
    #[inline]
    pub fn num_bases(&self) -> usize {
        self.num_bases
    }

    /// Total number of frame atoms `N = num_bases * dim`.
    #[inline]
    pub fn num_atoms(&self) -> usize {
        self.num_bases * self.dim
    }

    /// Whether this configuration attains exact Kerdock/bent MUB coherence $1/\sqrt{d}$
    /// (`dim = 2^{2r}` and `num_bases <= sqrt(dim)`).
    #[inline]
    pub fn is_exact_mub(&self) -> bool {
        let n = self.dim.trailing_zeros();
        n % 2 == 0 && self.num_bases <= (1usize << (n / 2))
    }

    /// Total memory footprint of the frame masks in bytes (zero dense weights!).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.masks.len() * std::mem::size_of::<u64>()
    }

    /// Analysis operator $y = F x \in \mathbb{R}^{\text{atoms}}$ in $O(N \log d)$ time with
    /// zero heap allocations.
    ///
    /// For each base $m$, writes $\frac{1}{\sqrt{M}} H_d \operatorname{diag}(\sigma_m) x$ into
    /// `out[m * dim..(m + 1) * dim]`.
    pub fn analysis(&self, x: &[f32], out: &mut [f32]) {
        let d = self.dim;
        let atoms = self.num_atoms();
        assert_eq!(x.len(), d, "analysis input length must equal dim ({d})");
        assert_eq!(
            out.len(),
            atoms,
            "analysis output length must equal num_atoms ({atoms})"
        );

        let scale = 1.0f32 / (self.num_bases as f32).sqrt();
        for m in 0..self.num_bases {
            let dst = &mut out[m * d..(m + 1) * d];
            if m == 0 {
                for i in 0..d {
                    dst[i] = x[i] * scale;
                }
            } else {
                let mask_words = &self.masks[m * self.words_per_base..(m + 1) * self.words_per_base];
                apply_bitmask_scaled(x, mask_words, scale, dst);
            }
            fwht_block_inplace(dst, d);
        }
    }

    /// Synthesis operator $x = F^T y \in \mathbb{R}^{\text{dim}}$ in $O(N \log d)$ time.
    ///
    /// Computes $\frac{1}{\sqrt{M}} \sum_{m=0}^{M-1} \operatorname{diag}(\sigma_m) H_d y_m$,
    /// satisfying `synthesis(analysis(x)) == x` to floating-point precision ($F^T F = I_d$).
    pub fn synthesis(&self, coeffs: &[f32], out: &mut [f32]) {
        let mut buf = vec![0.0f32; self.dim];
        self.synthesis_with_scratch(coeffs, out, &mut buf);
    }

    /// Synthesis operator $x = F^T y \in \mathbb{R}^{\text{dim}}$ using caller-provided
    /// scratch buffer `buf` of length `dim` (zero heap allocations).
    pub fn synthesis_with_scratch(&self, coeffs: &[f32], out: &mut [f32], buf: &mut [f32]) {
        let d = self.dim;
        let atoms = self.num_atoms();
        assert_eq!(
            coeffs.len(),
            atoms,
            "synthesis coeffs length must equal num_atoms ({atoms})"
        );
        assert_eq!(out.len(), d, "synthesis output length must equal dim ({d})");
        assert_eq!(
            buf.len(),
            d,
            "synthesis scratch length must equal dim ({d})"
        );

        let scale = 1.0f32 / (self.num_bases as f32).sqrt();
        out.fill(0.0);

        for m in 0..self.num_bases {
            buf.copy_from_slice(&coeffs[m * d..(m + 1) * d]);
            fwht_block_inplace(buf, d);
            if m == 0 {
                for i in 0..d {
                    out[i] += buf[i] * scale;
                }
            } else {
                let mask_words = &self.masks[m * self.words_per_base..(m + 1) * self.words_per_base];
                accum_bitmask_scaled(buf, mask_words, scale, out);
            }
        }
    }

    /// Compute the exact normalized mutual coherence
    /// $\mu(F) = \max_{i \ne j} \frac{|\langle f_i, f_j \rangle|}{\|f_i\|_2 \|f_j\|_2}$
    /// by materializing the frame's unit atoms via [`AnalyticEtf::analysis`] and forming $G = \hat{F}\hat{F}^T$.
    ///
    /// Intended for small-to-medium dimensions (verification & diagnostics; $O(N^2 d)$).
    pub fn gram_coherence(&self) -> f32 {
        let d = self.dim;
        let atoms = self.num_atoms();
        if atoms <= 1 {
            return 0.0;
        }

        // Materialize unit-norm atoms F_hat[atoms, d] by feeding scaled basis vectors e_c
        // through `analysis` (since ||f_i||_2 = 1 / sqrt(num_bases), scaling by sqrt(num_bases)
        // yields unit-norm rows).
        let inv_atom_norm = (self.num_bases as f32).sqrt();
        let mut f_hat = vec![0.0f32; atoms * d];
        let mut basis = vec![0.0f32; d];
        let mut col = vec![0.0f32; atoms];

        for c in 0..d {
            basis[c] = inv_atom_norm;
            self.analysis(&basis, &mut col);
            basis[c] = 0.0;
            for r in 0..atoms {
                f_hat[r * d + c] = col[r];
            }
        }

        frame_coherence(&f_hat, atoms, d)
    }
}

#[inline]
fn apply_bitmask_scaled(src: &[f32], mask_words: &[u64], scale: f32, dst: &mut [f32]) {
    let d = src.len();
    let full_words = d / 64;
    for w in 0..full_words {
        let mut bits = mask_words[w];
        let base = w * 64;
        for j in 0..64 {
            let s = if (bits & 1) != 0 { -scale } else { scale };
            dst[base + j] = src[base + j] * s;
            bits >>= 1;
        }
    }
    let rem_start = full_words * 64;
    if rem_start < d {
        let mut bits = mask_words[full_words];
        for i in rem_start..d {
            let s = if (bits & 1) != 0 { -scale } else { scale };
            dst[i] = src[i] * s;
            bits >>= 1;
        }
    }
}

#[inline]
fn accum_bitmask_scaled(src: &[f32], mask_words: &[u64], scale: f32, dst: &mut [f32]) {
    let d = src.len();
    let full_words = d / 64;
    for w in 0..full_words {
        let mut bits = mask_words[w];
        let base = w * 64;
        for j in 0..64 {
            let s = if (bits & 1) != 0 { -scale } else { scale };
            dst[base + j] += src[base + j] * s;
            bits >>= 1;
        }
    }
    let rem_start = full_words * 64;
    if rem_start < d {
        let mut bits = mask_words[full_words];
        for i in rem_start..d {
            let s = if (bits & 1) != 0 { -scale } else { scale };
            dst[i] += src[i] * s;
            bits >>= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Part B: Zero-Weight-Matrix Overcomplete Sparse-Superposition ETF MLP
// ---------------------------------------------------------------------------

/// Minimum `batch * num_atoms` work threshold before spawning scoped CPU worker threads.
const ETF_PAR_MIN_WORK: usize = 32_768;

/// Accumulated parameter gradients for [`ZeroWeightEtfMlp`].
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroWeightEtfMlpGrads {
    /// Gradient with respect to `gate_scale` (`[atoms]`).
    pub d_gate_scale: Vec<f32>,
    /// Gradient with respect to `gate_bias` (`[atoms]`).
    pub d_gate_bias: Vec<f32>,
    /// Gradient with respect to `out_scale` (`[atoms]`).
    pub d_out_scale: Vec<f32>,
}

impl ZeroWeightEtfMlpGrads {
    /// Allocate zero-initialized gradient buffers for `atoms` frame atoms.
    pub fn new(atoms: usize) -> Self {
        Self {
            d_gate_scale: vec![0.0f32; atoms],
            d_gate_bias: vec![0.0f32; atoms],
            d_out_scale: vec![0.0f32; atoms],
        }
    }

    /// Zero all accumulated parameter gradients in place.
    pub fn zero(&mut self) {
        self.d_gate_scale.fill(0.0);
        self.d_gate_bias.fill(0.0);
        self.d_out_scale.fill(0.0);
    }

    /// Accumulate `other` elementwise into `self` (`self += other`).
    pub fn add_assign(&mut self, other: &Self) {
        assert_eq!(
            self.d_gate_scale.len(),
            other.d_gate_scale.len(),
            "d_gate_scale length mismatch"
        );
        assert_eq!(
            self.d_gate_bias.len(),
            other.d_gate_bias.len(),
            "d_gate_bias length mismatch"
        );
        assert_eq!(
            self.d_out_scale.len(),
            other.d_out_scale.len(),
            "d_out_scale length mismatch"
        );
        for (dst, &src) in self.d_gate_scale.iter_mut().zip(other.d_gate_scale.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.d_gate_bias.iter_mut().zip(other.d_gate_bias.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.d_out_scale.iter_mut().zip(other.d_out_scale.iter()) {
            *dst += src;
        }
    }
}

/// Overcomplete sparse-superposition MLP with **ZERO dense weight matrices**.
///
/// Replaces the 3 dense `[H, d]` / `[d, H]` SwiGLU weight matrices (`3 H d` parameters)
/// with an analytic [`AnalyticEtf`] projection ($F, F^T$) and per-atom affine modulation
/// (`3 H` parameters — a `d×` parameter compression, e.g., `512×`–`4096×`!):
///
/// $$y = F^T \Big(\operatorname{top\_k\_silu}\big(\text{gate\_scale} \odot (F x) + \text{gate\_bias}\big) \odot \text{out\_scale}\Big).$$
#[derive(Debug, Clone)]
pub struct ZeroWeightEtfMlp {
    /// Analytic tight-frame projection operator (`dim <-> atoms`).
    pub etf: AnalyticEtf,
    /// Learned per-atom input gate scale (`[atoms]`).
    pub gate_scale: Vec<f32>,
    /// Learned per-atom input gate bias (`[atoms]`).
    pub gate_bias: Vec<f32>,
    /// Learned per-atom output modulation scale (`[atoms]`).
    pub out_scale: Vec<f32>,
    /// Optional hard top-`k` sparsity cap (`0` or `>= atoms` disables hard pruning).
    pub top_k: usize,
}

impl ZeroWeightEtfMlp {
    /// Initialize a [`ZeroWeightEtfMlp`] with unit scales and zero biases.
    pub fn new(dim: usize, num_bases: usize, top_k: usize) -> Self {
        let etf = AnalyticEtf::new(dim, num_bases);
        let atoms = etf.num_atoms();
        Self {
            etf,
            gate_scale: vec![1.0f32; atoms],
            gate_bias: vec![0.0f32; atoms],
            out_scale: vec![1.0f32; atoms],
            top_k,
        }
    }

    /// Construct a [`ZeroWeightEtfMlp`] from explicit per-atom parameters.
    pub fn from_params(
        etf: AnalyticEtf,
        gate_scale: Vec<f32>,
        gate_bias: Vec<f32>,
        out_scale: Vec<f32>,
        top_k: usize,
    ) -> Self {
        let atoms = etf.num_atoms();
        assert_eq!(gate_scale.len(), atoms, "gate_scale length mismatch");
        assert_eq!(gate_bias.len(), atoms, "gate_bias length mismatch");
        assert_eq!(out_scale.len(), atoms, "out_scale length mismatch");
        Self {
            etf,
            gate_scale,
            gate_bias,
            out_scale,
            top_k,
        }
    }

    /// Ambient input/output dimension `d`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.etf.dim()
    }

    /// Number of orthonormal bases `M` stacked in the underlying frame.
    #[inline]
    pub fn num_bases(&self) -> usize {
        self.etf.num_bases()
    }

    /// Total number of frame atoms `N = num_bases * dim`.
    #[inline]
    pub fn num_atoms(&self) -> usize {
        self.etf.num_atoms()
    }

    /// Hard top-`k` sparsity cap (`0` or `>= num_atoms` disables hard pruning).
    #[inline]
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Immutable slice of per-atom input gate scales (`[num_atoms]`).
    #[inline]
    pub fn gate_scale(&self) -> &[f32] {
        &self.gate_scale
    }

    /// Mutable slice of per-atom input gate scales (`[num_atoms]`).
    #[inline]
    pub fn gate_scale_mut(&mut self) -> &mut [f32] {
        &mut self.gate_scale
    }

    /// Immutable slice of per-atom input gate biases (`[num_atoms]`).
    #[inline]
    pub fn gate_bias(&self) -> &[f32] {
        &self.gate_bias
    }

    /// Mutable slice of per-atom input gate biases (`[num_atoms]`).
    #[inline]
    pub fn gate_bias_mut(&mut self) -> &mut [f32] {
        &mut self.gate_bias
    }

    /// Immutable slice of per-atom output modulation scales (`[num_atoms]`).
    #[inline]
    pub fn out_scale(&self) -> &[f32] {
        &self.out_scale
    }

    /// Mutable slice of per-atom output modulation scales (`[num_atoms]`).
    #[inline]
    pub fn out_scale_mut(&mut self) -> &mut [f32] {
        &mut self.out_scale
    }

    /// Number of learned scalar parameters (`3 * atoms`, zero dense matrices).
    #[inline]
    pub fn num_parameters(&self) -> usize {
        3 * self.etf.num_atoms()
    }

    /// Total storage footprint in bytes (learned FP32 vectors + bit-packed ETF masks).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.num_parameters() * std::mem::size_of::<f32>() + self.etf.weight_bytes()
    }

    /// Parameter compression ratio compared to a dense SwiGLU MLP of identical hidden width
    /// `H = atoms` (`3 * H * dim` dense weights vs `3 * H` per-atom parameters = `dim×`).
    #[inline]
    pub fn parameter_compression_vs_swiglu(&self) -> f32 {
        let atoms = self.etf.num_atoms() as f64;
        let dim = self.etf.dim() as f64;
        let dense_params = 3.0 * atoms * dim;
        let etf_params = self.num_parameters() as f64;
        (dense_params / etf_params) as f32
    }

    /// Byte-level storage compression ratio compared to an FP32 dense SwiGLU MLP of identical
    /// hidden width `H = atoms` (including the bit-packed ETF sign masks).
    #[inline]
    pub fn byte_compression_vs_swiglu(&self) -> f32 {
        let dense_bytes = (3 * self.etf.num_atoms() * self.etf.dim() * std::mem::size_of::<f32>())
            as f64;
        (dense_bytes / (self.weight_bytes() as f64)) as f32
    }

    /// Forward pass: `z = F x` -> `h = topk_silu(gate_scale * z + gate_bias) * out_scale` -> `out = F^T h`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let _ = self.forward_with_active_count(x, out);
    }

    /// Forward pass returning the exact number of nonzero active hidden atoms after top-`k` pruning.
    pub fn forward_with_active_count(&self, x: &[f32], out: &mut [f32]) -> usize {
        let d = self.etf.dim();
        let atoms = self.etf.num_atoms();
        assert_eq!(x.len(), d, "input length must equal dim");
        assert_eq!(out.len(), d, "output length must equal dim");

        let mut h = vec![0.0f32; atoms];
        let mut order = if self.top_k > 0 && self.top_k < atoms {
            vec![0usize; atoms]
        } else {
            Vec::new()
        };
        let mut synth_buf = vec![0.0f32; d];
        self.forward_row_with_scratch(x, out, &mut h, &mut order, &mut synth_buf)
    }

    /// Batched forward pass over `batch` contiguous rows of length `dim` (`x`, `out` have shape `[batch, dim]`).
    ///
    /// Bit-exact with calling [`Self::forward`] on each row independently; reuses per-worker
    /// scratch buffers and parallelizes across row chunks with `std::thread::scope` for large batches.
    pub fn forward_batch(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        let d = self.etf.dim();
        let atoms = self.etf.num_atoms();
        assert_eq!(x.len(), batch * d, "forward_batch x length must equal batch * dim");
        assert_eq!(
            out.len(),
            batch * d,
            "forward_batch out length must equal batch * dim"
        );
        if batch == 0 {
            return;
        }

        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(batch);

        if batch >= 4 && batch.saturating_mul(atoms) >= ETF_PAR_MIN_WORK && max_threads > 1 {
            let rows_per_chunk = batch.div_ceil(max_threads);
            let chunk_elems = rows_per_chunk * d;
            std::thread::scope(|scope| {
                let mut x_chunks = x.chunks(chunk_elems);
                let mut out_chunks = out.chunks_mut(chunk_elems);
                while let (Some(xc), Some(oc)) = (x_chunks.next(), out_chunks.next()) {
                    scope.spawn(move || {
                        self.forward_chunk(xc, oc);
                    });
                }
            });
        } else {
            self.forward_chunk(x, out);
        }
    }

    /// Exact analytical backward pass over `batch` rows (`x`, `dy`, `dx` have shape `[batch, dim]`).
    ///
    /// Propagates gradients through
    /// $y = F^T \big(\operatorname{out\_scale} \odot \operatorname{top\_k}(\operatorname{silu}(\text{gate\_scale} \odot (F x) + \text{gate\_bias}))\big)$
    /// using the exact tight-frame adjoints (`analysis` = $F$, `synthesis` = $F^T$).
    ///
    /// Overwrites `dx` and **accumulates (`+=`)** parameter gradients into `grads`
    /// (call [`ZeroWeightEtfMlpGrads::zero`] before a fresh optimizer step).
    pub fn backward_batch(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        dx: &mut [f32],
        grads: &mut ZeroWeightEtfMlpGrads,
    ) {
        let d = self.etf.dim();
        let atoms = self.etf.num_atoms();
        assert_eq!(x.len(), batch * d, "backward_batch x length must equal batch * dim");
        assert_eq!(dy.len(), batch * d, "backward_batch dy length must equal batch * dim");
        assert_eq!(dx.len(), batch * d, "backward_batch dx length must equal batch * dim");
        assert_eq!(
            grads.d_gate_scale.len(),
            atoms,
            "grads.d_gate_scale length must equal num_atoms ({atoms})"
        );
        assert_eq!(
            grads.d_gate_bias.len(),
            atoms,
            "grads.d_gate_bias length must equal num_atoms ({atoms})"
        );
        assert_eq!(
            grads.d_out_scale.len(),
            atoms,
            "grads.d_out_scale length must equal num_atoms ({atoms})"
        );
        if batch == 0 {
            return;
        }

        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(batch);

        if batch >= 4 && batch.saturating_mul(atoms) >= ETF_PAR_MIN_WORK && max_threads > 1 {
            let rows_per_chunk = batch.div_ceil(max_threads);
            let num_chunks = batch.div_ceil(rows_per_chunk);
            let chunk_elems = rows_per_chunk * d;
            let mut partial_grads: Vec<ZeroWeightEtfMlpGrads> = (0..num_chunks)
                .map(|_| ZeroWeightEtfMlpGrads::new(atoms))
                .collect();

            std::thread::scope(|scope| {
                let mut x_chunks = x.chunks(chunk_elems);
                let mut dy_chunks = dy.chunks(chunk_elems);
                let mut dx_chunks = dx.chunks_mut(chunk_elems);
                let mut g_iter = partial_grads.iter_mut();
                while let (Some(xc), Some(dyc), Some(dxc), Some(pg)) = (
                    x_chunks.next(),
                    dy_chunks.next(),
                    dx_chunks.next(),
                    g_iter.next(),
                ) {
                    scope.spawn(move || {
                        self.backward_chunk(xc, dyc, dxc, pg);
                    });
                }
            });

            for pg in &partial_grads {
                grads.add_assign(pg);
            }
        } else {
            self.backward_chunk(x, dy, dx, grads);
        }
    }

    fn forward_chunk(&self, x: &[f32], out: &mut [f32]) {
        let d = self.etf.dim();
        let atoms = self.etf.num_atoms();
        let rows = x.len() / d;
        let mut h = vec![0.0f32; atoms];
        let mut order = if self.top_k > 0 && self.top_k < atoms {
            vec![0usize; atoms]
        } else {
            Vec::new()
        };
        let mut synth_buf = vec![0.0f32; d];

        for r in 0..rows {
            let x_row = &x[r * d..(r + 1) * d];
            let out_row = &mut out[r * d..(r + 1) * d];
            let _ = self.forward_row_with_scratch(x_row, out_row, &mut h, &mut order, &mut synth_buf);
        }
    }

    fn forward_row_with_scratch(
        &self,
        x: &[f32],
        out: &mut [f32],
        h: &mut [f32],
        order: &mut [usize],
        synth_buf: &mut [f32],
    ) -> usize {
        let atoms = self.etf.num_atoms();
        self.etf.analysis(x, h);

        for i in 0..atoms {
            let u = self.gate_scale[i] * h[i] + self.gate_bias[i];
            h[i] = silu(u);
        }

        let active = if self.top_k > 0 && self.top_k < atoms {
            // O(atoms) selection of the top-k largest-magnitude activations.
            for (i, slot) in order.iter_mut().enumerate() {
                *slot = i;
            }
            let k = self.top_k;
            order.select_nth_unstable_by(k - 1, |&a, &b| h[b].abs().total_cmp(&h[a].abs()));
            for &idx in &order[k..] {
                h[idx] = 0.0;
            }
            let mut nz = 0usize;
            for &idx in &order[..k] {
                let v = h[idx] * self.out_scale[idx];
                h[idx] = v;
                if v != 0.0 {
                    nz += 1;
                }
            }
            nz
        } else {
            let mut nz = 0usize;
            for i in 0..atoms {
                let v = h[i] * self.out_scale[i];
                h[i] = v;
                if v != 0.0 {
                    nz += 1;
                }
            }
            nz
        };

        self.etf.synthesis_with_scratch(h, out, synth_buf);
        active
    }

    fn backward_chunk(
        &self,
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        grads: &mut ZeroWeightEtfMlpGrads,
    ) {
        let d = self.etf.dim();
        let atoms = self.etf.num_atoms();
        let rows = x.len() / d;
        let use_topk = self.top_k > 0 && self.top_k < atoms;

        let mut h = vec![0.0f32; atoms];
        let mut act = vec![0.0f32; atoms];
        let mut d_post = vec![0.0f32; atoms];
        let mut dh = vec![0.0f32; atoms];
        let mut order = if use_topk {
            vec![0usize; atoms]
        } else {
            Vec::new()
        };
        let mut synth_buf = vec![0.0f32; d];

        for r in 0..rows {
            let x_row = &x[r * d..(r + 1) * d];
            let dy_row = &dy[r * d..(r + 1) * d];
            let dx_row = &mut dx[r * d..(r + 1) * d];

            // 1. Forward analysis h = F x and activations act = silu(gate_scale * h + gate_bias).
            self.etf.analysis(x_row, &mut h);
            for i in 0..atoms {
                let u = self.gate_scale[i] * h[i] + self.gate_bias[i];
                act[i] = silu(u);
            }

            // 2. Backprop through synthesis y = F^T z => d_post = F dy.
            self.etf.analysis(dy_row, &mut d_post);

            // 3. Backprop through out_scale, top-k gating, silu, and gate affine modulation.
            if use_topk {
                for (i, slot) in order.iter_mut().enumerate() {
                    *slot = i;
                }
                let k = self.top_k;
                order.select_nth_unstable_by(k - 1, |&a, &b| {
                    act[b].abs().total_cmp(&act[a].abs())
                });
                for &j in &order[..k] {
                    let dp = d_post[j];
                    let hj = h[j];
                    let gs = self.gate_scale[j];
                    let u = gs * hj + self.gate_bias[j];
                    grads.d_out_scale[j] += dp * act[j];
                    let d_act = dp * self.out_scale[j];
                    let d_pre = d_act * silu_deriv(u);
                    grads.d_gate_scale[j] += d_pre * hj;
                    grads.d_gate_bias[j] += d_pre;
                    dh[j] = d_pre * gs;
                }
                // 4. Backprop through analysis h = F x => dx = F^T dh.
                self.etf.synthesis_with_scratch(&dh, dx_row, &mut synth_buf);
                // Reset only the k active entries so dh remains zeroed for the next row.
                for &j in &order[..k] {
                    dh[j] = 0.0;
                }
            } else {
                for j in 0..atoms {
                    let dp = d_post[j];
                    let hj = h[j];
                    let gs = self.gate_scale[j];
                    let u = gs * hj + self.gate_bias[j];
                    grads.d_out_scale[j] += dp * act[j];
                    let d_act = dp * self.out_scale[j];
                    let d_pre = d_act * silu_deriv(u);
                    grads.d_gate_scale[j] += d_pre * hj;
                    grads.d_gate_bias[j] += d_pre;
                    dh[j] = d_pre * gs;
                }
                self.etf.synthesis_with_scratch(&dh, dx_row, &mut synth_buf);
            }
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        let sig = 1.0 / (1.0 + e);
        sig * (1.0 + x * (e * sig))
    } else {
        let e = x.exp();
        let inv = 1.0 / (1.0 + e);
        let sig = e * inv;
        sig * (1.0 + x * inv)
    }
}

// ---------------------------------------------------------------------------
// Part C: Iterative Welch-Bound Alternating-Projection ETF Builder
// ---------------------------------------------------------------------------

/// Theoretical Welch lower bound on mutual coherence for `n_atoms` unit vectors in $\mathbb{R}^{\text{dim}}$:
/// $\mu_W = \sqrt{\frac{n - d}{d (n - 1)}}$ (or `0.0` when `n_atoms <= dim`).
#[inline]
pub fn welch_bound(n_atoms: usize, dim: usize) -> f32 {
    if n_atoms <= dim || dim == 0 || n_atoms <= 1 {
        return 0.0;
    }
    let num = (n_atoms - dim) as f64;
    let den = (dim as f64) * ((n_atoms - 1) as f64);
    (num / den).sqrt() as f32
}

/// Exact mutual coherence $\max_{i \ne j} \frac{|\langle f_i, f_j \rangle|}{\|f_i\|_2 \|f_j\|_2}$
/// of a row-major `[n_atoms, dim]` frame matrix.
pub fn frame_coherence(atoms: &[f32], n_atoms: usize, dim: usize) -> f32 {
    assert_eq!(atoms.len(), n_atoms * dim, "atoms length mismatch");
    if n_atoms <= 1 || dim == 0 {
        return 0.0;
    }

    // Row-normalize copy so coherence is always well-defined even for unnormalized inputs.
    let mut unit = vec![0.0f32; n_atoms * dim];
    for r in 0..n_atoms {
        let src = &atoms[r * dim..(r + 1) * dim];
        let dst = &mut unit[r * dim..(r + 1) * dim];
        let norm = src
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for c in 0..dim {
                dst[c] = src[c] * inv;
            }
        }
    }

    let mut gram = vec![0.0f32; n_atoms * n_atoms];
    sgemm_nt(n_atoms, n_atoms, dim, 1.0, &unit, dim, &unit, dim, 0.0, &mut gram, n_atoms);

    let mut max_coh = 0.0f32;
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let c = gram[i * n_atoms + j].abs();
            if c > max_coh {
                max_coh = c;
            }
        }
    }
    max_coh
}

/// Construct a unit-norm near-equiangular tight frame `[n_atoms, dim]` (row-major) for
/// **arbitrary** (including non-power-of-2) `(n_atoms, dim)` via Tropp–Dhillon–Heath–Strohmer
/// alternating projections onto the Welch-bounded Gram set and rank-`dim` tight-frame manifold.
pub fn build_welch_etf(n_atoms: usize, dim: usize, iters: usize) -> Vec<f32> {
    if n_atoms == 0 || dim == 0 {
        return Vec::new();
    }

    // Deterministic quasi-random initialization.
    let mut f = vec![0.0f32; n_atoms * dim];
    let mut state = 0x9E37_79B9_7F4A_7C15u64
        ^ ((n_atoms as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ ((dim as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    for v in f.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *v = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
    }

    // If undercomplete (n_atoms <= dim), orthonormalize rows directly (coherence = 0).
    if n_atoms <= dim {
        orthonormalize_rows(&mut f, n_atoms, dim);
        return f;
    }

    // Initial tight-frame projection: orthonormalize columns, scale by sqrt(n/d), normalize rows.
    let tight_scale = ((n_atoms as f64) / (dim as f64)).sqrt() as f32;
    orthonormalize_cols(&mut f, n_atoms, dim);
    for v in f.iter_mut() {
        *v *= tight_scale;
    }
    normalize_rows(&mut f, n_atoms, dim);

    let mu_w = welch_bound(n_atoms, dim);
    let shift = 0.5 * (n_atoms as f32) / (dim as f32);
    let mut gram = vec![0.0f32; n_atoms * n_atoms];
    let mut next_f = vec![0.0f32; n_atoms * dim];

    let mut best_f = f.clone();
    let mut best_coh = frame_coherence(&f, n_atoms, dim);

    for _ in 0..iters {
        // 1. Gram matrix G = F F^T [n_atoms, n_atoms]
        sgemm_nt(n_atoms, n_atoms, dim, 1.0, &f, dim, &f, dim, 0.0, &mut gram, n_atoms);

        // 2. Structural projection: unit diagonal + clamp off-diagonal entries to [-mu_w, +mu_w],
        //    plus spectral shift `shift * I` so the top-dim eigenvalues strictly dominate in magnitude.
        for i in 0..n_atoms {
            gram[i * n_atoms + i] = 1.0 + shift;
            for j in (i + 1)..n_atoms {
                let g = gram[i * n_atoms + j].clamp(-mu_w, mu_w);
                gram[i * n_atoms + j] = g;
                gram[j * n_atoms + i] = g;
            }
        }

        // 3. Spectral projection onto the rank-dim tight-frame Gram manifold via 3 shifted
        //    subspace-iteration steps + column QR (F = sqrt(n/d) * Q).
        for _sub in 0..3 {
            sgemm_nn(n_atoms, dim, n_atoms, 1.0, &gram, n_atoms, &f, dim, 0.0, &mut next_f, dim);
            f.copy_from_slice(&next_f);
            orthonormalize_cols(&mut f, n_atoms, dim);
        }
        for v in f.iter_mut() {
            *v *= tight_scale;
        }

        // 4. Project back onto unit-norm atoms.
        normalize_rows(&mut f, n_atoms, dim);

        let coh = frame_coherence(&f, n_atoms, dim);
        if coh < best_coh {
            best_coh = coh;
            best_f.copy_from_slice(&f);
            if best_coh <= mu_w + 1e-5 {
                break;
            }
        }
    }

    best_f
}

fn normalize_rows(mat: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut mat[r * cols..(r + 1) * cols];
        let norm = row
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

fn orthonormalize_cols(mat: &mut [f32], rows: usize, cols: usize) {
    for j in 0..cols {
        for _pass in 0..2 {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += (mat[r * cols + prev] as f64) * (mat[r * cols + j] as f64);
                }
                let d = dot as f32;
                if d != 0.0 {
                    for r in 0..rows {
                        mat[r * cols + j] -= d * mat[r * cols + prev];
                    }
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + j] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
        }
    }
}

fn orthonormalize_rows(mat: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        for _pass in 0..2 {
            for prev in 0..i {
                let mut dot = 0.0f64;
                for c in 0..cols {
                    dot += (mat[prev * cols + c] as f64) * (mat[i * cols + c] as f64);
                }
                let d = dot as f32;
                if d != 0.0 {
                    for c in 0..cols {
                        mat[i * cols + c] -= d * mat[prev * cols + c];
                    }
                }
            }
        }
        let norm = mat[i * cols..(i + 1) * cols]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for c in 0..cols {
                mat[i * cols + c] *= inv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gf2_polynomials_are_fields() {
        // 1. Brute-force verify r = 1..=8 have no zero divisors and every nonzero element has an inverse.
        for r in 1..=8u32 {
            let poly = gf2_primitive_poly(r);
            let n = 1u32 << r;
            for a in 1..n {
                let mut found_inv = false;
                for b in 1..n {
                    let prod = gf2r_mul(a, b, r, poly);
                    assert_ne!(
                        prod, 0,
                        "zero divisor found for r={r}, poly=0x{poly:X}: {a} * {b} == 0"
                    );
                    if prod == 1 {
                        found_inv = true;
                    }
                }
                assert!(found_inv, "no inverse for {a} in GF(2^{r})");
            }
        }

        // 2. Rabin irreducibility test for ALL degrees r = 1..=16:
        //    p(x) of degree r over GF(2) is irreducible iff x^{2^r} == x (mod p)
        //    and gcd(x^{2^{r/q}} + x, p) == 1 for every prime divisor q of r.
        fn poly_gcd(mut a: u32, mut b: u32) -> u32 {
            while b != 0 {
                let deg_b = 31 - b.leading_zeros();
                while a != 0 && (31 - a.leading_zeros()) >= deg_b {
                    let shift = (31 - a.leading_zeros()) - deg_b;
                    a ^= b << shift;
                }
                std::mem::swap(&mut a, &mut b);
            }
            a
        }

        for r in 1..=16u32 {
            let poly = gf2_primitive_poly(r);
            // Compute x^{2^r} mod poly via r squarings starting from x (= 2, or 0 for r=1 mod x+1 -> 1).
            let mut x_pow = if r == 1 { 1u32 } else { 2u32 };
            let mut pows = vec![0u32; (r + 1) as usize];
            pows[0] = x_pow;
            for step in 1..=r {
                x_pow = gf2r_mul(x_pow, x_pow, r, poly);
                pows[step as usize] = x_pow;
            }
            assert_eq!(
                pows[r as usize], pows[0],
                "x^(2^{r}) != x mod 0x{poly:X}"
            );

            // Check prime divisors q of r.
            let mut rem = r;
            let mut q = 2u32;
            while q * q <= rem {
                if rem % q == 0 {
                    let h = pows[(r / q) as usize] ^ pows[0];
                    assert_eq!(
                        poly_gcd(h, poly),
                        1,
                        "poly 0x{poly:X} of degree {r} is reducible (divisor degree divides {})",
                        r / q
                    );
                    while rem % q == 0 {
                        rem /= q;
                    }
                }
                q += 1;
            }
            if rem > 1 && rem < r {
                let h = pows[(r / rem) as usize] ^ pows[0];
                assert_eq!(
                    poly_gcd(h, poly),
                    1,
                    "poly 0x{poly:X} of degree {r} is reducible (divisor degree divides {})",
                    r / rem
                );
            }
        }
    }

    #[test]
    fn test_analytic_etf_exact_tight_frame_reconstruction() {
        for &(dim, num_bases) in &[(16, 4), (32, 6), (64, 8), (128, 8), (256, 16)] {
            let etf = AnalyticEtf::new(dim, num_bases);
            let x: Vec<f32> = (0..dim)
                .map(|i| ((i as f32 * 0.37).sin() * 2.1) + ((i as f32 * 0.11).cos() * 0.7))
                .collect();
            let mut coeffs = vec![0.0f32; etf.num_atoms()];
            let mut x_rec = vec![0.0f32; dim];

            etf.analysis(&x, &mut coeffs);
            etf.synthesis(&coeffs, &mut x_rec);

            let max_err = x
                .iter()
                .zip(x_rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "tight frame reconstruction failed for dim={dim}, bases={num_bases}: max_err={max_err}"
            );

            // Parseval identity: ||F x||_2 == ||x||_2
            let nx: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let ny: f32 = coeffs.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (nx - ny).abs() < 1e-5,
                "Parseval norm failed for dim={dim}, bases={num_bases}: ||x||={nx}, ||Fx||={ny}"
            );
        }
    }

    #[test]
    fn test_analytic_etf_exact_mub_coherence_dim16_and_dim64() {
        // dim = 16, 4 bases = 64 atoms -> exact MUB coherence = 1 / sqrt(16) = 0.25
        let etf16 = AnalyticEtf::new(16, 4);
        assert!(etf16.is_exact_mub());
        let coh16 = etf16.gram_coherence();
        assert!(
            (coh16 - 0.25).abs() < 1e-5,
            "dim=16, 4 bases coherence={coh16}, expected exact 0.25"
        );

        // dim = 64, 8 bases = 512 atoms -> exact MUB coherence = 1 / sqrt(64) = 0.125
        let etf64 = AnalyticEtf::new(64, 8);
        assert!(etf64.is_exact_mub());
        let coh64 = etf64.gram_coherence();
        assert!(
            (coh64 - 0.125).abs() < 1e-5,
            "dim=64, 8 bases coherence={coh64}, expected exact 0.125"
        );

        // Verify tiny mask storage vs dense matrix (512 * 64 * 4 = 131,072 bytes vs 64 bytes!)
        assert_eq!(etf64.weight_bytes(), 64);

        // dim = 256, 4 bases = 1024 atoms -> exact MUB coherence = 1 / sqrt(256) = 0.0625
        let etf256 = AnalyticEtf::new(256, 4);
        assert!(etf256.is_exact_mub());
        let coh256 = etf256.gram_coherence();
        assert!(
            (coh256 - 0.0625).abs() < 1e-5,
            "dim=256, 4 bases coherence={coh256}, expected exact 0.0625"
        );

        // Extension beyond sqrt(dim) bases still preserves exact Parseval tight frame.
        let etf_ext = AnalyticEtf::new(16, 6);
        assert!(!etf_ext.is_exact_mub());
        let x: Vec<f32> = (0..16).map(|i| (i as f32 * 0.43).cos()).collect();
        let mut c = vec![0.0f32; etf_ext.num_atoms()];
        let mut r = vec![0.0f32; 16];
        etf_ext.analysis(&x, &mut c);
        etf_ext.synthesis(&c, &mut r);
        let err = x
            .iter()
            .zip(r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "extended frame reconstruction err={err}");
    }

    #[test]
    fn test_analytic_etf_odd_power_of_two_gold_semi_bent_coherence() {
        // dim = 8, 8 bases = 64 atoms -> exact Gold semi-bent coherence = sqrt(2/8) = 0.5
        let etf8 = AnalyticEtf::new(8, 8);
        let coh8 = etf8.gram_coherence();
        let expected8 = (2.0f32 / 8.0f32).sqrt();
        assert!(
            (coh8 - expected8).abs() < 1e-5,
            "dim=8 Gold coherence={coh8}, expected {expected8}"
        );

        // dim = 32, 8 bases = 256 atoms -> exact Gold semi-bent coherence = sqrt(2/32) = 0.25
        let etf32 = AnalyticEtf::new(32, 8);
        let coh32 = etf32.gram_coherence();
        let expected32 = (2.0f32 / 32.0f32).sqrt();
        assert!(
            (coh32 - expected32).abs() < 1e-5,
            "dim=32 Gold coherence={coh32}, expected {expected32}"
        );
    }

    #[test]
    fn test_zero_weight_etf_mlp_finite_sparse_and_compressed() {
        // dim = 256, 16 bases = 4096 atoms, top_k = 64 (98.4% sparse!)
        let mlp = ZeroWeightEtfMlp::new(256, 16, 64);
        assert!(
            mlp.parameter_compression_vs_swiglu() > 100.0,
            "expected >100x compression, got {}",
            mlp.parameter_compression_vs_swiglu()
        );
        assert!(
            mlp.byte_compression_vs_swiglu() > 100.0,
            "expected >100x byte compression, got {}",
            mlp.byte_compression_vs_swiglu()
        );

        // dim = 1024, 16 bases = 16384 atoms -> >500x compression vs dense SwiGLU!
        let mlp_large = ZeroWeightEtfMlp::new(1024, 16, 256);
        assert!(
            mlp_large.parameter_compression_vs_swiglu() > 500.0,
            "expected >500x compression at dim=1024, got {}",
            mlp_large.parameter_compression_vs_swiglu()
        );

        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.19).sin() * 1.5).collect();
        let mut out = vec![0.0f32; 256];
        let active = mlp.forward_with_active_count(&x, &mut out);

        assert!(active <= 64 && active > 0, "expected 1..=64 active atoms, got {active}");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "ZeroWeightEtfMlp produced non-finite output"
        );
        let energy: f32 = out.iter().map(|v| v * v).sum();
        assert!(energy > 1e-6, "output unexpectedly near zero: energy={energy}");
    }

    #[test]
    fn test_build_welch_etf_arbitrary_dimensions() {
        // Classic icosahedron ETF: 6 atoms in R^3, Welch bound = 1/sqrt(5) ≈ 0.44721
        let f6 = build_welch_etf(6, 3, 150);
        let mu6 = welch_bound(6, 3);
        let coh6 = frame_coherence(&f6, 6, 3);
        assert!(
            coh6 <= mu6 + 0.03,
            "6x3 ETF coherence={coh6:.4}, Welch bound={mu6:.4}"
        );

        // Non-power-of-2: 10 atoms in R^5, Welch bound = 1/3 ≈ 0.3333
        let f10 = build_welch_etf(10, 5, 200);
        let mu10 = welch_bound(10, 5);
        let coh10 = frame_coherence(&f10, 10, 5);
        assert!(
            coh10 <= mu10 + 0.08,
            "10x5 ETF coherence={coh10:.4}, Welch bound={mu10:.4}"
        );
    }

    fn det_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
                u * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_analytic_etf_analysis_synthesis_exact_adjoint() {
        // Verify exact dot-product adjoint: <y, F x> == <F^T y, x>
        // across even powers of 2, odd powers of 2, and extended bases.
        for &(dim, num_bases) in &[(8, 4), (8, 10), (16, 4), (16, 6), (32, 6), (64, 8)] {
            let etf = AnalyticEtf::new(dim, num_bases);
            let atoms = etf.num_atoms();
            let x = det_vec(dim, (dim * 31 + num_bases) as u64);
            let y = det_vec(atoms, (dim * 97 + num_bases + 7) as u64);

            let mut fx = vec![0.0f32; atoms];
            let mut fty = vec![0.0f32; dim];
            etf.analysis(&x, &mut fx);
            etf.synthesis(&y, &mut fty);

            let lhs: f64 = y
                .iter()
                .zip(fx.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let rhs: f64 = fty
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            assert!(
                (lhs - rhs).abs() < 1e-5,
                "adjoint mismatch for dim={dim}, bases={num_bases}: <y, Fx>={lhs}, <F^T y, x>={rhs}"
            );
        }
    }

    #[test]
    fn test_zero_weight_etf_mlp_forward_batch_bit_exact_parity() {
        // Test small batches, large batches exercising scoped multithreading,
        // both top_k > 0 and top_k == 0, plus parameter/metadata accessors.
        for &(dim, num_bases, top_k, batch) in &[
            (16, 4, 12, 0),
            (16, 4, 12, 5),
            (16, 4, 0, 5),
            (32, 6, 48, 7),
            (256, 16, 64, 16), // 16 * 4096 = 65536 >= ETF_PAR_MIN_WORK (parallel path)
            (256, 16, 0, 16),
        ] {
            let mut mlp = ZeroWeightEtfMlp::new(dim, num_bases, top_k);
            let atoms = dim * num_bases;
            assert_eq!(mlp.dim(), dim);
            assert_eq!(mlp.num_bases(), num_bases);
            assert_eq!(mlp.num_atoms(), atoms);
            assert_eq!(mlp.top_k(), top_k);

            let gs = det_vec(atoms, 101 + dim as u64);
            let gb = det_vec(atoms, 202 + dim as u64);
            let os = det_vec(atoms, 303 + dim as u64);
            mlp.gate_scale_mut().copy_from_slice(&gs);
            mlp.gate_bias_mut().copy_from_slice(&gb);
            mlp.out_scale_mut().copy_from_slice(&os);
            assert_eq!(mlp.gate_scale(), gs.as_slice());
            assert_eq!(mlp.gate_bias(), gb.as_slice());
            assert_eq!(mlp.out_scale(), os.as_slice());

            let x = det_vec(batch * dim, 404 + (batch * dim) as u64);
            let mut out_batch = vec![f32::NAN; batch * dim];
            mlp.forward_batch(&x, batch, &mut out_batch);

            let mut out_single = vec![0.0f32; dim];
            for b in 0..batch {
                mlp.forward(&x[b * dim..(b + 1) * dim], &mut out_single);
                for i in 0..dim {
                    assert_eq!(
                        out_batch[b * dim + i].to_bits(),
                        out_single[i].to_bits(),
                        "bit-exact parity failed for dim={dim}, bases={num_bases}, top_k={top_k}, batch={batch}, row={b}, col={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_zero_weight_etf_mlp_backward_batch_matches_finite_differences() {
        for &(dim, num_bases, top_k, batch, seed) in &[
            (16, 4, 16, 4, 700u64), // even dim, sparse top-k
            (16, 4, 0, 4, 710u64),  // even dim, dense (no top-k pruning)
            (8, 4, 10, 3, 720u64),  // odd dim (Gold masks), sparse top-k
            (8, 4, 0, 3, 730u64),   // odd dim (Gold masks), dense
        ] {
            let mut mlp = ZeroWeightEtfMlp::new(dim, num_bases, top_k);
            let atoms = mlp.num_atoms();

            // Non-trivial signed parameters away from degeneracies.
            let gs: Vec<f32> = det_vec(atoms, seed + 1)
                .into_iter()
                .map(|v| v * 0.9 + if v >= 0.0 { 0.4 } else { -0.4 })
                .collect();
            let gb: Vec<f32> = det_vec(atoms, seed + 2)
                .into_iter()
                .map(|v| v * 0.6)
                .collect();
            let os: Vec<f32> = det_vec(atoms, seed + 3)
                .into_iter()
                .map(|v| v * 0.8 + if v >= 0.0 { 0.3 } else { -0.3 })
                .collect();
            mlp.gate_scale_mut().copy_from_slice(&gs);
            mlp.gate_bias_mut().copy_from_slice(&gb);
            mlp.out_scale_mut().copy_from_slice(&os);

            let dy = det_vec(batch * dim, seed + 5);

            // Generate deterministic input rows lying strictly in the smooth interior
            // away from top-k tie boundaries (gap > 0.015 between k-th and (k+1)-th |silu(u)|).
            let mut x = vec![0.0f32; batch * dim];
            let mut h_check = vec![0.0f32; atoms];
            for b in 0..batch {
                let mut chosen = None;
                for attempt in 0..1000u64 {
                    let cand = det_vec(dim, seed * 1009 + (b as u64) * 97 + attempt + 4);
                    if top_k > 0 && top_k < atoms {
                        mlp.etf.analysis(&cand, &mut h_check);
                        let mut mags: Vec<f32> = (0..atoms)
                            .map(|i| silu(mlp.gate_scale[i] * h_check[i] + mlp.gate_bias[i]).abs())
                            .collect();
                        mags.sort_by(|a, b| b.total_cmp(a));
                        if mags[top_k - 1] - mags[top_k] > 0.015 {
                            chosen = Some(cand);
                            break;
                        }
                    } else {
                        chosen = Some(cand);
                        break;
                    }
                }
                let row = chosen.expect("failed to find interior point away from top-k boundary");
                x[b * dim..(b + 1) * dim].copy_from_slice(&row);
            }

            let mut dx = vec![0.0f32; batch * dim];
            let mut grads = ZeroWeightEtfMlpGrads::new(atoms);
            mlp.backward_batch(&x, &dy, batch, &mut dx, &mut grads);

            let eval_loss = |m: &ZeroWeightEtfMlp, x_cur: &[f32]| -> f64 {
                let mut out = vec![0.0f32; batch * dim];
                m.forward_batch(x_cur, batch, &mut out);
                out.iter()
                    .zip(dy.iter())
                    .map(|(&o, &d)| (o as f64) * (d as f64))
                    .sum()
            };

            let eps = 1e-3f32;
            let inv_2eps = 1.0 / (2.0 * eps as f64);

            // Verify dx.
            for idx in 0..(batch * dim) {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += eps;
                xm[idx] -= eps;
                let fd = (eval_loss(&mlp, &xp) - eval_loss(&mlp, &xm)) * inv_2eps;
                assert!(
                    (dx[idx] as f64 - fd).abs() < 1e-3,
                    "dx[{idx}] mismatch (dim={dim}, top_k={top_k}): analytical={} fd={fd}",
                    dx[idx]
                );
            }

            // Verify d_gate_scale.
            for j in 0..atoms {
                let mut mp = mlp.clone();
                let mut mm = mlp.clone();
                mp.gate_scale[j] += eps;
                mm.gate_scale[j] -= eps;
                let fd = (eval_loss(&mp, &x) - eval_loss(&mm, &x)) * inv_2eps;
                assert!(
                    (grads.d_gate_scale[j] as f64 - fd).abs() < 1e-3,
                    "d_gate_scale[{j}] mismatch (dim={dim}, top_k={top_k}): analytical={} fd={fd}",
                    grads.d_gate_scale[j]
                );
            }

            // Verify d_gate_bias.
            for j in 0..atoms {
                let mut mp = mlp.clone();
                let mut mm = mlp.clone();
                mp.gate_bias[j] += eps;
                mm.gate_bias[j] -= eps;
                let fd = (eval_loss(&mp, &x) - eval_loss(&mm, &x)) * inv_2eps;
                assert!(
                    (grads.d_gate_bias[j] as f64 - fd).abs() < 1e-3,
                    "d_gate_bias[{j}] mismatch (dim={dim}, top_k={top_k}): analytical={} fd={fd}",
                    grads.d_gate_bias[j]
                );
            }

            // Verify d_out_scale.
            for j in 0..atoms {
                let mut mp = mlp.clone();
                let mut mm = mlp.clone();
                mp.out_scale[j] += eps;
                mm.out_scale[j] -= eps;
                let fd = (eval_loss(&mp, &x) - eval_loss(&mm, &x)) * inv_2eps;
                assert!(
                    (grads.d_out_scale[j] as f64 - fd).abs() < 1e-3,
                    "d_out_scale[{j}] mismatch (dim={dim}, top_k={top_k}): analytical={} fd={fd}",
                    grads.d_out_scale[j]
                );
            }
        }
    }

    #[test]
    fn test_zero_weight_etf_mlp_backward_accumulation_and_parallel_parity() {
        // 1. Test ZeroWeightEtfMlpGrads::{zero, add_assign} and micro-batch accumulation.
        let mut mlp = ZeroWeightEtfMlp::new(16, 4, 12);
        let atoms = mlp.num_atoms();
        mlp.gate_scale_mut().copy_from_slice(&det_vec(atoms, 801));
        mlp.gate_bias_mut().copy_from_slice(&det_vec(atoms, 802));
        mlp.out_scale_mut().copy_from_slice(&det_vec(atoms, 803));

        let batch = 6;
        let dim = mlp.dim();
        let x = det_vec(batch * dim, 804);
        let dy = det_vec(batch * dim, 805);

        let mut dx_full = vec![0.0f32; batch * dim];
        let mut grads_full = ZeroWeightEtfMlpGrads::new(atoms);
        mlp.backward_batch(&x, &dy, batch, &mut dx_full, &mut grads_full);

        // Two micro-batches of size 3 accumulated into the same grads struct.
        let mut dx_split = vec![0.0f32; batch * dim];
        let mut grads_acc = ZeroWeightEtfMlpGrads::new(atoms);
        mlp.backward_batch(
            &x[..3 * dim],
            &dy[..3 * dim],
            3,
            &mut dx_split[..3 * dim],
            &mut grads_acc,
        );
        mlp.backward_batch(
            &x[3 * dim..],
            &dy[3 * dim..],
            3,
            &mut dx_split[3 * dim..],
            &mut grads_acc,
        );

        assert_eq!(dx_full, dx_split);
        for j in 0..atoms {
            assert!((grads_full.d_gate_scale[j] - grads_acc.d_gate_scale[j]).abs() < 1e-6);
            assert!((grads_full.d_gate_bias[j] - grads_acc.d_gate_bias[j]).abs() < 1e-6);
            assert!((grads_full.d_out_scale[j] - grads_acc.d_out_scale[j]).abs() < 1e-6);
        }

        // Test add_assign and zero.
        let mut grads_sum = grads_full.clone();
        grads_sum.add_assign(&grads_full);
        for j in 0..atoms {
            assert!((grads_sum.d_gate_scale[j] - 2.0 * grads_full.d_gate_scale[j]).abs() < 1e-6);
            assert!((grads_sum.d_gate_bias[j] - 2.0 * grads_full.d_gate_bias[j]).abs() < 1e-6);
            assert!((grads_sum.d_out_scale[j] - 2.0 * grads_full.d_out_scale[j]).abs() < 1e-6);
        }
        grads_sum.zero();
        assert!(grads_sum.d_gate_scale.iter().all(|&v| v == 0.0));
        assert!(grads_sum.d_gate_bias.iter().all(|&v| v == 0.0));
        assert!(grads_sum.d_out_scale.iter().all(|&v| v == 0.0));

        // 2. Test parallel backward_batch path (batch * atoms >= ETF_PAR_MIN_WORK) vs row-by-row.
        for &top_k in &[64usize, 0usize] {
            let mut mlp_big = ZeroWeightEtfMlp::new(256, 16, top_k);
            let big_atoms = mlp_big.num_atoms();
            mlp_big.gate_scale_mut().copy_from_slice(&det_vec(big_atoms, 901));
            mlp_big.gate_bias_mut().copy_from_slice(&det_vec(big_atoms, 902));
            mlp_big.out_scale_mut().copy_from_slice(&det_vec(big_atoms, 903));

            let big_batch = 16; // 16 * 4096 = 65536 >= ETF_PAR_MIN_WORK
            let big_dim = mlp_big.dim();
            let xb = det_vec(big_batch * big_dim, 904);
            let dyb = det_vec(big_batch * big_dim, 905);

            let mut dx_par = vec![0.0f32; big_batch * big_dim];
            let mut grads_par = ZeroWeightEtfMlpGrads::new(big_atoms);
            mlp_big.backward_batch(&xb, &dyb, big_batch, &mut dx_par, &mut grads_par);

            let mut dx_seq = vec![0.0f32; big_batch * big_dim];
            let mut grads_seq = ZeroWeightEtfMlpGrads::new(big_atoms);
            for b in 0..big_batch {
                mlp_big.backward_batch(
                    &xb[b * big_dim..(b + 1) * big_dim],
                    &dyb[b * big_dim..(b + 1) * big_dim],
                    1,
                    &mut dx_seq[b * big_dim..(b + 1) * big_dim],
                    &mut grads_seq,
                );
            }

            // dx is strictly per-row -> bit-exact!
            for i in 0..dx_par.len() {
                assert_eq!(dx_par[i].to_bits(), dx_seq[i].to_bits());
            }
            for j in 0..big_atoms {
                assert!(
                    (grads_par.d_gate_scale[j] - grads_seq.d_gate_scale[j]).abs() < 1e-5,
                    "parallel d_gate_scale[{j}] mismatch"
                );
                assert!(
                    (grads_par.d_gate_bias[j] - grads_seq.d_gate_bias[j]).abs() < 1e-5,
                    "parallel d_gate_bias[{j}] mismatch"
                );
                assert!(
                    (grads_par.d_out_scale[j] - grads_seq.d_out_scale[j]).abs() < 1e-5,
                    "parallel d_out_scale[{j}] mismatch"
                );
            }
        }
    }
}
