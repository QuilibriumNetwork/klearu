//! Low-Displacement-Rank (`LDR`) structured linear operators via exact radix-2 FFT,
//! exact `O(n log n)` Gohberg-Semencul Toeplitz inversion, and Cauchy rational operators.
//!
//! All routines are pure CPU with zero external crate dependencies.
//!
//! # Mathematical Overview
//!
//! - **FFT / IFFT**: Exact radix-2 Cooley-Tukey decimation-in-time transform in `f64`
//!   precision with `f32` convenience wrappers.
//! - **Circulant & Skew-Circulant Operators (`O(n log n)`)**:
//!   - Cyclic down-shift `Z_1` defines circulant matrices `Z_1(g)` diagonalized by the DFT:
//!     `Z_1(g) x = IDFT(DFT(g) * DFT(x))`.
//!   - Skew-cyclic down-shift `Z_{-1}` defines skew-circulant matrices `Z_{-1}(h)`
//!     diagonalized by the twisted DFT (`D_w = diag(1, w, w^2, ...)`, `w = exp(i * pi / n)`):
//!     `Z_{-1}(h) x = D_w^* IDFT(DFT(D_w h) * DFT(D_w x))`.
//! - **Low-Displacement-Rank (`LdrOperator`)**:
//!   Represents an `n x n` matrix (`n` power of 2) of exact displacement rank `<= alpha`
//!   under `(Z_1, Z_{-1})` via `2 * alpha * n` parameters:
//!   `M = sum_{j=0}^{alpha-1} Z_1(g_j) Z_{-1}(h_j)`.
//!   Because `Z_1 - Z_{-1} = 2 e_0 e_{n-1}^T` has exact rank 1 and commutes with the
//!   respective shift algebras, `Z_1 M - M Z_{-1} = 2 sum_j g_j (J h_j)^T` has exact
//!   rank `<= alpha`, while forward, transpose, and full `(dx, dg, dh)` backward passes
//!   all execute in exact `O(alpha * n log n)` time.
//! - **Gohberg-Semencul Toeplitz Inversion (`SymmetricToeplitzInverse`)**:
//!   For any symmetric positive-definite Toeplitz matrix `T`, solves `T u = e_0` once via
//!   `O(n^2)` Levinson-Durbin recursion and applies `T^{-1} b` in exact `O(n log n)` via:
//!   `T^{-1} = (1 / u_0) (L(u) L(u)^T - L(v) L(v)^T)`, `v = [0, u_{n-1}, ..., u_1]^T`.
//! - **Cauchy Rational Operator (`CauchyOperator`)**:
//!   `C_{ij} = (sum_{k=0}^{alpha-1} g[k, i] h[k, j]) / (x[i] - y[j])`, satisfying the
//!   exact Sylvester displacement identity `diag(x) C - C diag(y) = G^T H`.

use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Double-precision complex number used for numerically exact radix-2 FFT arithmetic.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    /// Construct `re + i * im`.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Additive identity `0 + 0i`.
    #[inline]
    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    /// Construct `r * (cos(theta) + i * sin(theta))`.
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    /// Complex conjugate `re - i * im`.
    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus `|z|^2 = re^2 + im^2`.
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus `|z| = sqrt(re^2 + im^2)`.
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// Scale by a real scalar.
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for Complex {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl MulAssign for Complex {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Neg for Complex {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// Core iterative radix-2 Cooley-Tukey FFT/IFFT with exact stage twiddle tables.
fn fft_core(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    assert!(
        n.is_power_of_two(),
        "FFT length must be a power of two (got {n})"
    );
    if n <= 1 {
        return;
    }

    // Exact bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 2usize;
    let mut twiddles = Vec::with_capacity(n >> 1);
    while len <= n {
        let half = len >> 1;
        let angle_step = sign * 2.0 * PI / (len as f64);
        twiddles.clear();
        for k in 0..half {
            twiddles.push(Complex::from_polar(1.0, angle_step * (k as f64)));
        }

        for chunk_start in (0..n).step_by(len) {
            for k in 0..half {
                let u = buf[chunk_start + k];
                let t = buf[chunk_start + k + half] * twiddles[k];
                buf[chunk_start + k] = u + t;
                buf[chunk_start + k + half] = u - t;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0_f64 / (n as f64);
        for z in buf.iter_mut() {
            z.re *= inv_n;
            z.im *= inv_n;
        }
    }
}

/// Exact in-place radix-2 forward FFT (`X[k] = sum_{j=0}^{n-1} x[j] exp(-2*pi*i*j*k / n)`).
///
/// Panics if `buf.len()` is not a power of two.
pub fn fft_inplace(buf: &mut [Complex]) {
    fft_core(buf, false);
}

/// Exact in-place radix-2 inverse FFT (`x[j] = (1/n) sum_{k=0}^{n-1} X[k] exp(+2*pi*i*j*k / n)`).
///
/// Panics if `buf.len()` is not a power of two.
pub fn ifft_inplace(buf: &mut [Complex]) {
    fft_core(buf, true);
}

/// Convenience `f32` wrapper: compute the exact `f64` complex FFT of a real `f32` vector.
pub fn fft_f32_real(x: &[f32]) -> Vec<Complex> {
    let mut buf: Vec<Complex> = x.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
    fft_inplace(&mut buf);
    buf
}

/// Convenience `f32` wrapper: compute the inverse FFT and write the real parts into `out`.
pub fn ifft_f32_real(spec: &[Complex], out: &mut [f32]) {
    assert_eq!(spec.len(), out.len(), "spec/out length mismatch");
    let mut buf = spec.to_vec();
    ifft_inplace(&mut buf);
    for (dst, z) in out.iter_mut().zip(buf.iter()) {
        *dst = z.re as f32;
    }
}

/// Convenience `f32` wrapper: in-place complex FFT on separate `(re, im)` `f32` buffers.
pub fn fft_f32_inplace(re: &mut [f32], im: &mut [f32]) {
    assert_eq!(re.len(), im.len(), "re/im length mismatch");
    let mut buf: Vec<Complex> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r as f64, i as f64))
        .collect();
    fft_inplace(&mut buf);
    for ((r, i), z) in re.iter_mut().zip(im.iter_mut()).zip(buf.iter()) {
        *r = z.re as f32;
        *i = z.im as f32;
    }
}

/// Convenience `f32` wrapper: in-place complex IFFT on separate `(re, im)` `f32` buffers.
pub fn ifft_f32_inplace(re: &mut [f32], im: &mut [f32]) {
    assert_eq!(re.len(), im.len(), "re/im length mismatch");
    let mut buf: Vec<Complex> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r as f64, i as f64))
        .collect();
    ifft_inplace(&mut buf);
    for ((r, i), z) in re.iter_mut().zip(im.iter_mut()).zip(buf.iter()) {
        *r = z.re as f32;
        *i = z.im as f32;
    }
}

/// Build the skew-circulant twist vector `D_w[k] = exp(i * pi * k / n)` for `k in 0..n`.
#[inline]
fn build_skew_twist(n: usize) -> Vec<Complex> {
    let step = PI / (n as f64);
    (0..n)
        .map(|k| Complex::from_polar(1.0, step * (k as f64)))
        .collect()
}

/// Precomputed radix-2 Cooley-Tukey FFT/IFFT plan for a fixed power-of-two length `n`.
///
/// Reuses bit-reversal swaps and stage twiddle tables across batched transforms with
/// zero per-transform heap allocations and zero trigonometric calls inside the batch loop.
struct FftPlan {
    n: usize,
    inv_n: f64,
    bitrev_swaps: Vec<(usize, usize)>,
    fwd_twiddles: Vec<Complex>,
    inv_twiddles: Vec<Complex>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two(),
            "FFT length must be a power of two (got {n})"
        );
        if n <= 1 {
            return Self {
                n,
                inv_n: 1.0,
                bitrev_swaps: Vec::new(),
                fwd_twiddles: Vec::new(),
                inv_twiddles: Vec::new(),
            };
        }

        let mut bitrev_swaps = Vec::new();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bitrev_swaps.push((i, j));
            }
        }

        let mut fwd_twiddles = Vec::with_capacity(n - 1);
        let mut inv_twiddles = Vec::with_capacity(n - 1);
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let fwd_step = -2.0 * PI / (len as f64);
            let inv_step = 2.0 * PI / (len as f64);
            for k in 0..half {
                fwd_twiddles.push(Complex::from_polar(1.0, fwd_step * (k as f64)));
                inv_twiddles.push(Complex::from_polar(1.0, inv_step * (k as f64)));
            }
            len <<= 1;
        }

        Self {
            n,
            inv_n: 1.0 / (n as f64),
            bitrev_swaps,
            fwd_twiddles,
            inv_twiddles,
        }
    }

    #[inline]
    fn fft_inplace(&self, buf: &mut [Complex]) {
        self.execute(buf, &self.fwd_twiddles, false);
    }

    #[inline]
    fn ifft_inplace(&self, buf: &mut [Complex]) {
        self.execute(buf, &self.inv_twiddles, true);
    }

    fn execute(&self, buf: &mut [Complex], twiddles: &[Complex], inverse: bool) {
        assert_eq!(buf.len(), self.n, "FFT buffer length mismatch");
        if self.n <= 1 {
            return;
        }
        for &(i, j) in &self.bitrev_swaps {
            buf.swap(i, j);
        }

        let mut len = 2usize;
        let mut tw_off = 0usize;
        while len <= self.n {
            let half = len >> 1;
            let stage_tw = &twiddles[tw_off..tw_off + half];
            for chunk_start in (0..self.n).step_by(len) {
                for k in 0..half {
                    let u = buf[chunk_start + k];
                    let t = buf[chunk_start + k + half] * stage_tw[k];
                    buf[chunk_start + k] = u + t;
                    buf[chunk_start + k + half] = u - t;
                }
            }
            tw_off += half;
            len <<= 1;
        }

        if inverse {
            let inv_n = self.inv_n;
            for z in buf.iter_mut() {
                z.re *= inv_n;
                z.im *= inv_n;
            }
        }
    }
}

/// Minimum `batch * alpha * n` work threshold before spawning scoped CPU worker threads.
const LDR_PAR_MIN_WORK: usize = 32_768;

/// Exact `O(n log n)` circulant matrix-vector product `out = Z_1(first_col) * x`.
///
/// Here `(Z_1(g))_{i, j} = g[(i - j) mod n]` has first column `first_col`,
/// and `n` must be a power of two.
pub fn circulant_matvec(first_col: &[f32], x: &[f32], out: &mut [f32]) {
    let n = first_col.len();
    assert_eq!(x.len(), n, "x length mismatch");
    assert_eq!(out.len(), n, "out length mismatch");
    assert!(n.is_power_of_two(), "circulant length must be power of two");

    let mut fg = fft_f32_real(first_col);
    let fx = fft_f32_real(x);
    for (a, &b) in fg.iter_mut().zip(fx.iter()) {
        *a *= b;
    }
    ifft_inplace(&mut fg);
    for (dst, z) in out.iter_mut().zip(fg.iter()) {
        *dst = z.re as f32;
    }
}

/// Exact `O(n log n)` transpose circulant matrix-vector product `out = Z_1(first_col)^T * y`.
///
/// Since `first_col` is real, `DFT(Z_1(g)^T) = conj(DFT(g))`.
pub fn circulant_transpose_matvec(first_col: &[f32], y: &[f32], out: &mut [f32]) {
    let n = first_col.len();
    assert_eq!(y.len(), n, "y length mismatch");
    assert_eq!(out.len(), n, "out length mismatch");
    assert!(n.is_power_of_two(), "circulant length must be power of two");

    let mut fg = fft_f32_real(first_col);
    let fy = fft_f32_real(y);
    for (a, &b) in fg.iter_mut().zip(fy.iter()) {
        *a = a.conj() * b;
    }
    ifft_inplace(&mut fg);
    for (dst, z) in out.iter_mut().zip(fg.iter()) {
        *dst = z.re as f32;
    }
}

/// Exact `O(n log n)` skew-circulant matrix-vector product `out = Z_{-1}(first_col) * x`.
///
/// Here `(Z_{-1}(h))_{i, j} = h[i - j]` for `i >= j`, and `-h[n + i - j]` for `i < j`.
/// Uses the diagonal twist `D_w = diag(1, w, w^2, ...)` with `w = exp(i * pi / n)`:
/// `Z_{-1}(h) x = D_w^* IDFT(DFT(D_w h) * DFT(D_w x))`.
pub fn skew_circulant_matvec(first_col: &[f32], x: &[f32], out: &mut [f32]) {
    let n = first_col.len();
    assert_eq!(x.len(), n, "x length mismatch");
    assert_eq!(out.len(), n, "out length mismatch");
    assert!(
        n.is_power_of_two(),
        "skew-circulant length must be power of two"
    );

    let twist = build_skew_twist(n);
    let mut fh: Vec<Complex> = first_col
        .iter()
        .zip(twist.iter())
        .map(|(&v, &w)| w.scale(v as f64))
        .collect();
    let mut fx: Vec<Complex> = x
        .iter()
        .zip(twist.iter())
        .map(|(&v, &w)| w.scale(v as f64))
        .collect();

    fft_inplace(&mut fh);
    fft_inplace(&mut fx);
    for (a, &b) in fh.iter_mut().zip(fx.iter()) {
        *a *= b;
    }
    ifft_inplace(&mut fh);

    for ((dst, &z), &w) in out.iter_mut().zip(fh.iter()).zip(twist.iter()) {
        *dst = (z * w.conj()).re as f32;
    }
}

/// Exact `O(n log n)` transpose skew-circulant matvec `out = Z_{-1}(first_col)^T * y`.
///
/// For any real `h`, `Z_{-1}(h)^T = Z_{-1}([h_0, -h_{n-1}, ..., -h_1])`, which in the
/// twisted frequency domain satisfies `DFT(D_w h_hat) = conj(DFT(D_w h))`.
pub fn skew_circulant_transpose_matvec(first_col: &[f32], y: &[f32], out: &mut [f32]) {
    let n = first_col.len();
    assert_eq!(y.len(), n, "y length mismatch");
    assert_eq!(out.len(), n, "out length mismatch");
    assert!(
        n.is_power_of_two(),
        "skew-circulant length must be power of two"
    );

    let twist = build_skew_twist(n);
    let mut fh: Vec<Complex> = first_col
        .iter()
        .zip(twist.iter())
        .map(|(&v, &w)| w.scale(v as f64))
        .collect();
    let mut fy: Vec<Complex> = y
        .iter()
        .zip(twist.iter())
        .map(|(&v, &w)| w.scale(v as f64))
        .collect();

    fft_inplace(&mut fh);
    fft_inplace(&mut fy);
    for (a, &b) in fh.iter_mut().zip(fy.iter()) {
        *a = a.conj() * b;
    }
    ifft_inplace(&mut fh);

    for ((dst, &z), &w) in out.iter_mut().zip(fh.iter()).zip(twist.iter()) {
        *dst = (z * w.conj()).re as f32;
    }
}

/// Low-Displacement-Rank (`LDR`) operator under `(Z_1, Z_{-1})` in Krylov-Toeplitz form:
///
/// ```text
/// M = sum_{j=0}^{alpha - 1} Z_1(g_j) Z_{-1}(h_j)
/// ```
///
/// Stores only `2 * alpha * n` parameters (`g` and `h`, each `[alpha, n]` row-major),
/// satisfies `rank(Z_1 M - M Z_{-1}) <= alpha` identically, and executes `forward`,
/// `forward_transpose`, and `backward` in exact `O(alpha * n log n)` time via FFT.
#[derive(Debug, Clone)]
pub struct LdrOperator {
    /// Matrix dimension (must be a power of two).
    pub n: usize,
    /// Displacement rank upper bound (`alpha`).
    pub alpha: usize,
    /// Circulant generator vectors `g` with row-major shape `[alpha, n]`.
    pub g: Vec<f32>,
    /// Skew-circulant generator vectors `h` with row-major shape `[alpha, n]`.
    pub h: Vec<f32>,
}

impl LdrOperator {
    /// Construct a new `n x n` LDR operator with displacement rank `alpha`.
    pub fn new(n: usize, alpha: usize, g: Vec<f32>, h: Vec<f32>) -> Self {
        assert!(n.is_power_of_two(), "LDR dimension n must be power of two");
        assert_eq!(g.len(), alpha * n, "g length must equal alpha * n");
        assert_eq!(h.len(), alpha * n, "h length must equal alpha * n");
        Self { n, alpha, g, h }
    }

    /// Total scalar parameter count (`2 * alpha * n`).
    #[inline]
    pub fn param_count(&self) -> usize {
        2 * self.alpha * self.n
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Displacement rank upper bound `alpha`.
    #[inline]
    pub fn alpha(&self) -> usize {
        self.alpha
    }

    /// Immutable slice of circulant generator vectors `g` (row-major `[alpha, n]`).
    #[inline]
    pub fn g(&self) -> &[f32] {
        &self.g
    }

    /// Mutable slice of circulant generator vectors `g` (row-major `[alpha, n]`).
    #[inline]
    pub fn g_mut(&mut self) -> &mut [f32] {
        &mut self.g
    }

    /// Immutable slice of skew-circulant generator vectors `h` (row-major `[alpha, n]`).
    #[inline]
    pub fn h(&self) -> &[f32] {
        &self.h
    }

    /// Mutable slice of skew-circulant generator vectors `h` (row-major `[alpha, n]`).
    #[inline]
    pub fn h_mut(&mut self) -> &mut [f32] {
        &mut self.h
    }

    /// Precompute `DFT(g_j)` and `DFT(D_w h_j)` for all `j in 0..alpha` once using `plan`.
    fn precompute_generator_spectra(
        &self,
        plan: &FftPlan,
        twist: &[Complex],
    ) -> (Vec<Complex>, Vec<Complex>) {
        let n = self.n;
        let alpha = self.alpha;
        let mut fg_specs = vec![Complex::zero(); alpha * n];
        let mut fh_specs = vec![Complex::zero(); alpha * n];

        for j in 0..alpha {
            let off = j * n;
            let g_j = &self.g[off..off + n];
            let h_j = &self.h[off..off + n];
            let fg = &mut fg_specs[off..off + n];
            let fh = &mut fh_specs[off..off + n];
            for i in 0..n {
                fg[i] = Complex::new(g_j[i] as f64, 0.0);
                fh[i] = twist[i].scale(h_j[i] as f64);
            }
            plan.fft_inplace(fg);
            plan.fft_inplace(fh);
        }

        (fg_specs, fh_specs)
    }

    /// Batched `O(batch * alpha * n log n)` forward pass over `batch` contiguous rows of
    /// length `n` (`x`, `out` have shape `[batch, n]`).
    ///
    /// Precomputes the FFT plan, skew twist factors, `DFT(g_j)`, and `DFT(D_w h_j)` **once**
    /// for the entire batch instead of per vector.
    pub fn forward_batch(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        let n = self.n;
        let alpha = self.alpha;
        assert_eq!(x.len(), batch * n, "forward_batch x length mismatch");
        assert_eq!(out.len(), batch * n, "forward_batch out length mismatch");
        if batch == 0 {
            return;
        }
        if alpha == 0 {
            out.fill(0.0);
            return;
        }

        let plan = FftPlan::new(n);
        let twist = build_skew_twist(n);
        let twist_conj: Vec<Complex> = twist.iter().map(|w| w.conj()).collect();
        let (fg_specs, fh_specs) = self.precompute_generator_spectra(&plan, &twist);

        let max_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(batch);

        if batch >= 4
            && batch.saturating_mul(alpha).saturating_mul(n) >= LDR_PAR_MIN_WORK
            && max_threads > 1
        {
            let rows_per_chunk = batch.div_ceil(max_threads);
            let chunk_elems = rows_per_chunk * n;
            let plan_ref = &plan;
            let twist_ref = &twist;
            let twist_conj_ref = &twist_conj;
            let fg_ref = &fg_specs;
            let fh_ref = &fh_specs;

            std::thread::scope(|scope| {
                let mut x_chunks = x.chunks(chunk_elems);
                let mut out_chunks = out.chunks_mut(chunk_elems);
                while let (Some(xc), Some(oc)) = (x_chunks.next(), out_chunks.next()) {
                    scope.spawn(move || {
                        Self::forward_chunk(
                            n,
                            alpha,
                            plan_ref,
                            twist_ref,
                            twist_conj_ref,
                            fg_ref,
                            fh_ref,
                            xc,
                            oc,
                        );
                    });
                }
            });
        } else {
            Self::forward_chunk(
                n,
                alpha,
                &plan,
                &twist,
                &twist_conj,
                &fg_specs,
                &fh_specs,
                x,
                out,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        n: usize,
        alpha: usize,
        plan: &FftPlan,
        twist: &[Complex],
        twist_conj: &[Complex],
        fg_specs: &[Complex],
        fh_specs: &[Complex],
        x: &[f32],
        out: &mut [f32],
    ) {
        let rows = x.len() / n;
        let mut fx_twist = vec![Complex::zero(); n];
        let mut acc_spec = vec![Complex::zero(); n];
        let mut buf = vec![Complex::zero(); n];
        let mut fu = vec![Complex::zero(); n];

        for r in 0..rows {
            let x_row = &x[r * n..(r + 1) * n];
            let out_row = &mut out[r * n..(r + 1) * n];

            for i in 0..n {
                fx_twist[i] = twist[i].scale(x_row[i] as f64);
            }
            plan.fft_inplace(&mut fx_twist);

            acc_spec.fill(Complex::zero());

            for j in 0..alpha {
                let off = j * n;
                let fg = &fg_specs[off..off + n];
                let fh = &fh_specs[off..off + n];

                // u_j = Z_{-1}(h_j) x_row
                for i in 0..n {
                    buf[i] = fh[i] * fx_twist[i];
                }
                plan.ifft_inplace(&mut buf);
                for i in 0..n {
                    fu[i] = Complex::new((buf[i] * twist_conj[i]).re, 0.0);
                }

                // Accumulate DFT(g_j) * DFT(u_j) into the shared output spectrum.
                plan.fft_inplace(&mut fu);
                for i in 0..n {
                    acc_spec[i] += fg[i] * fu[i];
                }
            }

            plan.ifft_inplace(&mut acc_spec);
            for i in 0..n {
                out_row[i] = acc_spec[i].re as f32;
            }
        }
    }

    /// Batched `O(batch * alpha * n log n)` reverse-mode differentiation over `batch` rows
    /// (`x`, `dy`, `dx` have shape `[batch, n]`; `dg`, `dh` have shape `[alpha, n]`).
    ///
    /// Precomputes the FFT plan, skew twist factors, `DFT(g_j)`, and `DFT(D_w h_j)` **once**,
    /// accumulates `dg` and `dh` in the frequency domain across all rows (performing only
    /// `2 * alpha` final inverse FFTs for the entire batch), overwrites `dx`, and
    /// **accumulates (`+=`)** parameter gradients into `dg` and `dh`.
    pub fn backward_batch(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        dx: &mut [f32],
        dg: &mut [f32],
        dh: &mut [f32],
    ) {
        let n = self.n;
        let alpha = self.alpha;
        assert_eq!(x.len(), batch * n, "backward_batch x length mismatch");
        assert_eq!(dy.len(), batch * n, "backward_batch dy length mismatch");
        assert_eq!(dx.len(), batch * n, "backward_batch dx length mismatch");
        assert_eq!(dg.len(), alpha * n, "backward_batch dg length mismatch");
        assert_eq!(dh.len(), alpha * n, "backward_batch dh length mismatch");
        if batch == 0 {
            return;
        }
        if alpha == 0 {
            dx.fill(0.0);
            return;
        }

        let plan = FftPlan::new(n);
        let twist = build_skew_twist(n);
        let twist_conj: Vec<Complex> = twist.iter().map(|w| w.conj()).collect();
        let (fg_specs, fh_specs) = self.precompute_generator_spectra(&plan, &twist);

        let max_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(batch);

        let (mut total_dg_specs, mut total_dh_specs) = if batch >= 4
            && batch.saturating_mul(alpha).saturating_mul(n) >= LDR_PAR_MIN_WORK
            && max_threads > 1
        {
            let rows_per_chunk = batch.div_ceil(max_threads);
            let num_chunks = batch.div_ceil(rows_per_chunk);
            let chunk_elems = rows_per_chunk * n;

            let mut partial_dg: Vec<Vec<Complex>> = (0..num_chunks)
                .map(|_| vec![Complex::zero(); alpha * n])
                .collect();
            let mut partial_dh: Vec<Vec<Complex>> = (0..num_chunks)
                .map(|_| vec![Complex::zero(); alpha * n])
                .collect();

            let plan_ref = &plan;
            let twist_ref = &twist;
            let twist_conj_ref = &twist_conj;
            let fg_ref = &fg_specs;
            let fh_ref = &fh_specs;

            std::thread::scope(|scope| {
                let mut x_chunks = x.chunks(chunk_elems);
                let mut dy_chunks = dy.chunks(chunk_elems);
                let mut dx_chunks = dx.chunks_mut(chunk_elems);
                let mut dg_iter = partial_dg.iter_mut();
                let mut dh_iter = partial_dh.iter_mut();

                while let (Some(xc), Some(dyc), Some(dxc), Some(dgs), Some(dhs)) = (
                    x_chunks.next(),
                    dy_chunks.next(),
                    dx_chunks.next(),
                    dg_iter.next(),
                    dh_iter.next(),
                ) {
                    scope.spawn(move || {
                        Self::backward_chunk(
                            n,
                            alpha,
                            plan_ref,
                            twist_ref,
                            twist_conj_ref,
                            fg_ref,
                            fh_ref,
                            xc,
                            dyc,
                            dxc,
                            dgs,
                            dhs,
                        );
                    });
                }
            });

            let mut total_dg = vec![Complex::zero(); alpha * n];
            let mut total_dh = vec![Complex::zero(); alpha * n];
            for (dgs, dhs) in partial_dg.iter().zip(partial_dh.iter()) {
                for i in 0..(alpha * n) {
                    total_dg[i] += dgs[i];
                    total_dh[i] += dhs[i];
                }
            }
            (total_dg, total_dh)
        } else {
            let mut total_dg = vec![Complex::zero(); alpha * n];
            let mut total_dh = vec![Complex::zero(); alpha * n];
            Self::backward_chunk(
                n,
                alpha,
                &plan,
                &twist,
                &twist_conj,
                &fg_specs,
                &fh_specs,
                x,
                dy,
                dx,
                &mut total_dg,
                &mut total_dh,
            );
            (total_dg, total_dh)
        };

        // Transform the batch-accumulated generator gradient spectra back to spatial domain ONCE.
        for j in 0..alpha {
            let off = j * n;
            let dg_spec = &mut total_dg_specs[off..off + n];
            plan.ifft_inplace(dg_spec);
            let dg_j = &mut dg[off..off + n];
            for i in 0..n {
                dg_j[i] += dg_spec[i].re as f32;
            }

            let dh_spec = &mut total_dh_specs[off..off + n];
            plan.ifft_inplace(dh_spec);
            let dh_j = &mut dh[off..off + n];
            for i in 0..n {
                dh_j[i] += (dh_spec[i] * twist_conj[i]).re as f32;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_chunk(
        n: usize,
        alpha: usize,
        plan: &FftPlan,
        twist: &[Complex],
        twist_conj: &[Complex],
        fg_specs: &[Complex],
        fh_specs: &[Complex],
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        dg_specs: &mut [Complex],
        dh_specs: &mut [Complex],
    ) {
        let rows = x.len() / n;
        let mut fx_twist = vec![Complex::zero(); n];
        let mut fdy = vec![Complex::zero(); n];
        let mut dx_spec = vec![Complex::zero(); n];
        let mut fu = vec![Complex::zero(); n];
        let mut fw_twist = vec![Complex::zero(); n];
        let mut tmp = vec![Complex::zero(); n];

        for r in 0..rows {
            let x_row = &x[r * n..(r + 1) * n];
            let dy_row = &dy[r * n..(r + 1) * n];
            let dx_row = &mut dx[r * n..(r + 1) * n];

            for i in 0..n {
                fx_twist[i] = twist[i].scale(x_row[i] as f64);
                fdy[i] = Complex::new(dy_row[i] as f64, 0.0);
            }
            plan.fft_inplace(&mut fx_twist);
            plan.fft_inplace(&mut fdy);

            dx_spec.fill(Complex::zero());

            for j in 0..alpha {
                let off = j * n;
                let fg_s = &fg_specs[off..off + n];
                let fh_s = &fh_specs[off..off + n];
                let dg_s = &mut dg_specs[off..off + n];
                let dh_s = &mut dh_specs[off..off + n];

                // 1. u_j = Z_{-1}(h_j) x_row, then fu = DFT(u_j).
                for i in 0..n {
                    tmp[i] = fh_s[i] * fx_twist[i];
                }
                plan.ifft_inplace(&mut tmp);
                for i in 0..n {
                    fu[i] = Complex::new((tmp[i] * twist_conj[i]).re, 0.0);
                }
                plan.fft_inplace(&mut fu);

                // 2. Accumulate dg_j spectrum: conj(DFT(u_j)) * DFT(dy_row).
                for i in 0..n {
                    dg_s[i] += fu[i].conj() * fdy[i];
                }

                // 3. w_j = Z_1(g_j)^T dy_row, then fw_twist = DFT(D_w w_j).
                for i in 0..n {
                    tmp[i] = fg_s[i].conj() * fdy[i];
                }
                plan.ifft_inplace(&mut tmp);
                for i in 0..n {
                    fw_twist[i] = twist[i].scale(tmp[i].re);
                }
                plan.fft_inplace(&mut fw_twist);

                // 4. Accumulate dx += Z_{-1}(h_j)^T w_j in twisted frequency domain.
                for i in 0..n {
                    dx_spec[i] += fh_s[i].conj() * fw_twist[i];
                }

                // 5. Accumulate dh_j twisted spectrum: conj(DFT(D_w x_row)) * DFT(D_w w_j).
                for i in 0..n {
                    dh_s[i] += fx_twist[i].conj() * fw_twist[i];
                }
            }

            plan.ifft_inplace(&mut dx_spec);
            for i in 0..n {
                dx_row[i] = (dx_spec[i] * twist_conj[i]).re as f32;
            }
        }
    }

    /// Exact `O(alpha * n log n)` forward pass: `out = M x = sum_j Z_1(g_j) Z_{-1}(h_j) x`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let n = self.n;
        assert_eq!(x.len(), n, "x length mismatch");
        assert_eq!(out.len(), n, "out length mismatch");
        if self.alpha == 0 {
            out.fill(0.0);
            return;
        }

        let twist = build_skew_twist(n);
        let mut fx_twist: Vec<Complex> = x
            .iter()
            .zip(twist.iter())
            .map(|(&v, &w)| w.scale(v as f64))
            .collect();
        fft_inplace(&mut fx_twist);

        let mut acc_spec = vec![Complex::zero(); n];
        let mut fh = vec![Complex::zero(); n];
        let mut fg = vec![Complex::zero(); n];
        let mut fu = vec![Complex::zero(); n];

        for j in 0..self.alpha {
            let g_j = &self.g[j * n..(j + 1) * n];
            let h_j = &self.h[j * n..(j + 1) * n];

            // u_j = Z_{-1}(h_j) x
            for i in 0..n {
                fh[i] = twist[i].scale(h_j[i] as f64);
            }
            fft_inplace(&mut fh);
            for i in 0..n {
                fh[i] *= fx_twist[i];
            }
            ifft_inplace(&mut fh);
            for i in 0..n {
                let u_val = (fh[i] * twist[i].conj()).re;
                fu[i] = Complex::new(u_val, 0.0);
                fg[i] = Complex::new(g_j[i] as f64, 0.0);
            }

            // Accumulate DFT(g_j) * DFT(u_j) into a single shared output spectrum.
            fft_inplace(&mut fu);
            fft_inplace(&mut fg);
            for i in 0..n {
                acc_spec[i] += fg[i] * fu[i];
            }
        }

        ifft_inplace(&mut acc_spec);
        for (dst, z) in out.iter_mut().zip(acc_spec.iter()) {
            *dst = z.re as f32;
        }
    }

    /// Exact `O(alpha * n log n)` transpose forward pass:
    /// `out = M^T y = sum_j Z_{-1}(h_j)^T Z_1(g_j)^T y`.
    pub fn forward_transpose(&self, y: &[f32], out: &mut [f32]) {
        let n = self.n;
        assert_eq!(y.len(), n, "y length mismatch");
        assert_eq!(out.len(), n, "out length mismatch");
        if self.alpha == 0 {
            out.fill(0.0);
            return;
        }

        let twist = build_skew_twist(n);
        let fy = fft_f32_real(y);

        let mut acc_spec = vec![Complex::zero(); n];
        let mut fg = vec![Complex::zero(); n];
        let mut fh = vec![Complex::zero(); n];
        let mut fw_twist = vec![Complex::zero(); n];

        for j in 0..self.alpha {
            let g_j = &self.g[j * n..(j + 1) * n];
            let h_j = &self.h[j * n..(j + 1) * n];

            // w_j = Z_1(g_j)^T y
            for i in 0..n {
                fg[i] = Complex::new(g_j[i] as f64, 0.0);
            }
            fft_inplace(&mut fg);
            for i in 0..n {
                fg[i] = fg[i].conj() * fy[i];
            }
            ifft_inplace(&mut fg);

            // Accumulate conj(DFT(D_w h_j)) * DFT(D_w w_j)
            for i in 0..n {
                fw_twist[i] = twist[i].scale(fg[i].re);
                fh[i] = twist[i].scale(h_j[i] as f64);
            }
            fft_inplace(&mut fw_twist);
            fft_inplace(&mut fh);
            for i in 0..n {
                acc_spec[i] += fh[i].conj() * fw_twist[i];
            }
        }

        ifft_inplace(&mut acc_spec);
        for ((dst, &z), &w) in out.iter_mut().zip(acc_spec.iter()).zip(twist.iter()) {
            *dst = (z * w.conj()).re as f32;
        }
    }

    /// Exact `O(alpha * n log n)` reverse-mode differentiation returning `(dx, dg, dh)`
    /// for loss gradient `dy = dL/dy` where `y = M x`:
    ///
    /// - `dx = M^T dy = sum_j Z_{-1}(h_j)^T w_j`, where `w_j = Z_1(g_j)^T dy`
    /// - `dg_j = Z_1(u_j)^T dy`, where `u_j = Z_{-1}(h_j) x` (using `Z_1(g) u = Z_1(u) g`)
    /// - `dh_j = Z_{-1}(x)^T w_j` (using `Z_{-1}(h) x = Z_{-1}(x) h`)
    pub fn backward(&self, x: &[f32], dy: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.n;
        assert_eq!(x.len(), n, "x length mismatch");
        assert_eq!(dy.len(), n, "dy length mismatch");

        let mut dx = vec![0.0_f32; n];
        let mut dg = vec![0.0_f32; self.alpha * n];
        let mut dh = vec![0.0_f32; self.alpha * n];
        if self.alpha == 0 {
            return (dx, dg, dh);
        }

        let twist = build_skew_twist(n);
        let mut fx_twist: Vec<Complex> = x
            .iter()
            .zip(twist.iter())
            .map(|(&v, &w)| w.scale(v as f64))
            .collect();
        fft_inplace(&mut fx_twist);
        let fdy = fft_f32_real(dy);

        let mut dx_spec = vec![Complex::zero(); n];
        let mut fh_spec = vec![Complex::zero(); n];
        let mut fu = vec![Complex::zero(); n];
        let mut fg_spec = vec![Complex::zero(); n];
        let mut fw_twist = vec![Complex::zero(); n];
        let mut tmp = vec![Complex::zero(); n];

        for j in 0..self.alpha {
            let g_j = &self.g[j * n..(j + 1) * n];
            let h_j = &self.h[j * n..(j + 1) * n];

            // 1. fh_spec = DFT(D_w h_j) and u_j = Z_{-1}(h_j) x.
            for i in 0..n {
                fh_spec[i] = twist[i].scale(h_j[i] as f64);
            }
            fft_inplace(&mut fh_spec);
            for i in 0..n {
                tmp[i] = fh_spec[i] * fx_twist[i];
            }
            ifft_inplace(&mut tmp);
            for i in 0..n {
                fu[i] = Complex::new((tmp[i] * twist[i].conj()).re, 0.0);
            }

            // 2. dg_j = Z_1(u_j)^T dy.
            fft_inplace(&mut fu);
            for i in 0..n {
                tmp[i] = fu[i].conj() * fdy[i];
            }
            ifft_inplace(&mut tmp);
            let dg_j = &mut dg[j * n..(j + 1) * n];
            for i in 0..n {
                dg_j[i] = tmp[i].re as f32;
            }

            // 3. w_j = Z_1(g_j)^T dy.
            for i in 0..n {
                fg_spec[i] = Complex::new(g_j[i] as f64, 0.0);
            }
            fft_inplace(&mut fg_spec);
            for i in 0..n {
                tmp[i] = fg_spec[i].conj() * fdy[i];
            }
            ifft_inplace(&mut tmp);
            for i in 0..n {
                fw_twist[i] = twist[i].scale(tmp[i].re);
            }
            fft_inplace(&mut fw_twist);

            // 4. Accumulate dx += Z_{-1}(h_j)^T w_j in twisted frequency domain.
            for i in 0..n {
                dx_spec[i] += fh_spec[i].conj() * fw_twist[i];
            }

            // 5. dh_j = Z_{-1}(x)^T w_j.
            for i in 0..n {
                tmp[i] = fx_twist[i].conj() * fw_twist[i];
            }
            ifft_inplace(&mut tmp);
            let dh_j = &mut dh[j * n..(j + 1) * n];
            for i in 0..n {
                dh_j[i] = (tmp[i] * twist[i].conj()).re as f32;
            }
        }

        ifft_inplace(&mut dx_spec);
        for ((dst, &z), &w) in dx.iter_mut().zip(dx_spec.iter()).zip(twist.iter()) {
            *dst = (z * w.conj()).re as f32;
        }

        (dx, dg, dh)
    }

    /// Materialize the exact dense `[n, n]` row-major matrix directly from the
    /// algebraic definition `sum_j Z_1(g_j) Z_{-1}(h_j)` (independent of FFT).
    pub fn to_dense(&self) -> Vec<f32> {
        let n = self.n;
        let mut dense = vec![0.0_f64; n * n];
        for chan in 0..self.alpha {
            let g_c = &self.g[chan * n..(chan + 1) * n];
            let h_c = &self.h[chan * n..(chan + 1) * n];
            for i in 0..n {
                for j in 0..n {
                    let mut sum = 0.0_f64;
                    for k in 0..n {
                        let g_ik = g_c[(i + n - k) % n] as f64;
                        let h_kj = if k >= j {
                            h_c[k - j] as f64
                        } else {
                            -(h_c[n + k - j] as f64)
                        };
                        sum += g_ik * h_kj;
                    }
                    dense[i * n + j] += sum;
                }
            }
        }
        dense.into_iter().map(|v| v as f32).collect()
    }
}

/// Apply the Sylvester displacement operator `nabla(M) = Z_1 M - M Z_{-1}` to a
/// dense `[n, n]` row-major matrix `M`.
///
/// For any [`LdrOperator`], `rank(Z_1 M - M Z_{-1}) <= alpha` identically.
pub fn apply_displacement(dense: &[f32], n: usize) -> Vec<f32> {
    assert_eq!(dense.len(), n * n, "dense matrix length mismatch");
    let mut out = vec![0.0_f32; n * n];
    for i in 0..n {
        let prev_i = if i == 0 { n - 1 } else { i - 1 };
        for j in 0..n {
            // (Z_1 M)_{i, j} = M_{prev_i, j}
            let left = dense[prev_i * n + j];
            // (M Z_{-1})_{i, j}: col j of Z_{-1} is e_{j+1} for j < n-1, and -e_0 for j == n-1.
            let right = if j + 1 < n {
                dense[i * n + (j + 1)]
            } else {
                -dense[i * n]
            };
            out[i * n + j] = left - right;
        }
    }
    out
}

/// Exact `O(n log n)` forward matrix-vector product `out = T x` for a symmetric
/// Toeplitz matrix `T` defined by its first row `first_row[0..n]` (`T_{ij} = r_{|i-j|}`).
///
/// Works for any `n >= 1` (need not be a power of two) by circulant embedding of length
/// `(2 * n).next_power_of_two()`.
pub fn symmetric_toeplitz_matvec(first_row: &[f32], x: &[f32], out: &mut [f32]) {
    let n = first_row.len();
    assert_eq!(x.len(), n, "x length mismatch");
    assert_eq!(out.len(), n, "out length mismatch");
    if n == 0 {
        return;
    }

    let m = (2 * n).next_power_of_two();
    let mut c = vec![Complex::zero(); m];
    c[0] = Complex::new(first_row[0] as f64, 0.0);
    for k in 1..n {
        let v = Complex::new(first_row[k] as f64, 0.0);
        c[k] = v;
        c[m - k] = v;
    }

    let mut xp = vec![Complex::zero(); m];
    for i in 0..n {
        xp[i] = Complex::new(x[i] as f64, 0.0);
    }

    fft_inplace(&mut c);
    fft_inplace(&mut xp);
    for (a, &b) in c.iter_mut().zip(xp.iter()) {
        *a *= b;
    }
    ifft_inplace(&mut c);

    for i in 0..n {
        out[i] = c[i].re as f32;
    }
}

/// Exact `O(n log n)` Gohberg-Semencul inverse of a symmetric positive-definite
/// Toeplitz matrix `T` (`T_{ij} = r_{|i-j|}`).
///
/// Setup solves the Yule-Walker / Levinson-Durbin system `T u = e_0` once in `O(n^2)`
/// (`f64` precision), then represents `T^{-1}` with exact displacement rank 2:
///
/// ```text
/// T^{-1} = (1 / u_0) * (L(u) L(u)^T - L(v) L(v)^T),
/// v = [0, u_{n-1}, u_{n-2}, ..., u_1]^T
/// ```
///
/// where `L(a)` is the lower-triangular Toeplitz matrix with first column `a`.
/// Subsequent solves [`Self::apply_inverse`] execute in exact `O(n log n)` via FFT.
#[derive(Debug, Clone)]
pub struct SymmetricToeplitzInverse {
    n: usize,
    fft_len: usize,
    u0: f64,
    u: Vec<f64>,
    v: Vec<f64>,
    fft_u: Vec<Complex>,
    fft_v: Vec<Complex>,
}

impl SymmetricToeplitzInverse {
    /// Factorize an SPD symmetric Toeplitz matrix given its first row `r[0..n]`.
    ///
    /// Returns `Err` if `r` is empty or fails the Levinson-Durbin positive-definiteness
    /// check (`r[0] <= 0` or any prediction error `E_k <= 0`).
    pub fn from_first_row(r: &[f32]) -> Result<Self, &'static str> {
        let n = r.len();
        if n == 0 {
            return Err("Toeplitz first row must be non-empty");
        }
        let r0 = r[0] as f64;
        if !(r0 > 0.0 && r0.is_finite()) {
            return Err("Symmetric Toeplitz matrix is not positive definite (r[0] <= 0)");
        }

        // Levinson-Durbin recursion: maintain a^{(k)} with a_0 = 1 such that
        // T_{k+1} a^{(k)} = E_k e_0.
        let mut a = vec![0.0_f64; n];
        let mut a_prev = vec![0.0_f64; n];
        a[0] = 1.0;
        let mut err = r0;

        for k in 1..n {
            let mut beta = 0.0_f64;
            for j in 0..k {
                beta += (r[k - j] as f64) * a[j];
            }
            let kappa = -beta / err;
            a_prev[..k].copy_from_slice(&a[..k]);
            for j in 1..k {
                a[j] = a_prev[j] + kappa * a_prev[k - j];
            }
            a[k] = kappa;
            err *= 1.0 - kappa * kappa;
            if !(err > 0.0 && err.is_finite()) {
                return Err("Symmetric Toeplitz matrix is singular or not positive definite");
            }
        }

        let inv_err = 1.0 / err;
        let u: Vec<f64> = a.iter().map(|&val| val * inv_err).collect();
        let u0 = u[0];
        let mut v = vec![0.0_f64; n];
        for i in 1..n {
            v[i] = u[n - i];
        }

        let fft_len = (2 * n).next_power_of_two();
        let mut fft_u = vec![Complex::zero(); fft_len];
        let mut fft_v = vec![Complex::zero(); fft_len];
        for i in 0..n {
            fft_u[i] = Complex::new(u[i], 0.0);
            fft_v[i] = Complex::new(v[i], 0.0);
        }
        fft_inplace(&mut fft_u);
        fft_inplace(&mut fft_v);

        Ok(Self {
            n,
            fft_len,
            u0,
            u,
            v,
            fft_u,
            fft_v,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// First column `u = T^{-1} e_0` in `f64` precision.
    #[inline]
    pub fn first_col_inverse(&self) -> &[f64] {
        &self.u
    }

    /// Secondary Gohberg-Semencul generator `v = [0, u_{n-1}, ..., u_1]`.
    #[inline]
    pub fn secondary_generator(&self) -> &[f64] {
        &self.v
    }

    /// Apply exact `out = T^{-1} b` in `O(n log n)` via the Gohberg-Semencul formula.
    pub fn apply_inverse(&self, b: &[f32], out: &mut [f32]) {
        let n = self.n;
        let m = self.fft_len;
        assert_eq!(b.len(), n, "b length mismatch");
        assert_eq!(out.len(), n, "out length mismatch");

        // Zero-pad b to length m >= 2n and transform once.
        let mut fb = vec![Complex::zero(); m];
        for i in 0..n {
            fb[i] = Complex::new(b[i] as f64, 0.0);
        }
        fft_inplace(&mut fb);

        // tmp_u = L(u)^T b (first n elements of IDFT(conj(fft_u) * fb)), then re-pad to m.
        let mut buf_u = vec![Complex::zero(); m];
        for i in 0..m {
            buf_u[i] = self.fft_u[i].conj() * fb[i];
        }
        ifft_inplace(&mut buf_u);
        for i in 0..n {
            buf_u[i] = Complex::new(buf_u[i].re, 0.0);
        }
        for z in &mut buf_u[n..m] {
            *z = Complex::zero();
        }
        fft_inplace(&mut buf_u);

        // tmp_v = L(v)^T b, re-padded to m.
        let mut buf_v = vec![Complex::zero(); m];
        for i in 0..m {
            buf_v[i] = self.fft_v[i].conj() * fb[i];
        }
        ifft_inplace(&mut buf_v);
        for i in 0..n {
            buf_v[i] = Complex::new(buf_v[i].re, 0.0);
        }
        for z in &mut buf_v[n..m] {
            *z = Complex::zero();
        }
        fft_inplace(&mut buf_v);

        // Combine L(u) tmp_u - L(v) tmp_v in frequency domain before a single final IFFT.
        for i in 0..m {
            buf_u[i] = self.fft_u[i] * buf_u[i] - self.fft_v[i] * buf_v[i];
        }
        ifft_inplace(&mut buf_u);

        let inv_u0 = 1.0 / self.u0;
        for i in 0..n {
            out[i] = (buf_u[i].re * inv_u0) as f32;
        }
    }

    /// Materialize the exact dense `[n, n]` inverse matrix `T^{-1}` directly from
    /// the Gohberg-Semencul generators `(u, v)`.
    pub fn to_dense_inverse(&self) -> Vec<f32> {
        let n = self.n;
        let inv_u0 = 1.0 / self.u0;
        let mut out = vec![0.0_f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let lim = i.min(j);
                let mut sum = 0.0_f64;
                for k in 0..=lim {
                    sum += self.u[i - k] * self.u[j - k] - self.v[i - k] * self.v[j - k];
                }
                out[i * n + j] = (sum * inv_u0) as f32;
            }
        }
        out
    }
}

/// Cauchy rational operator with displacement rank `alpha`:
///
/// ```text
/// C_{ij} = (sum_{k=0}^{alpha - 1} g[k, i] * h[k, j]) / (x[i] - y[j])
/// ```
///
/// Satisfies the exact Sylvester displacement equation:
/// `diag(x) * C - C * diag(y) = G^T H`.
#[derive(Debug, Clone)]
pub struct CauchyOperator {
    /// Number of rows (`x.len()`).
    pub m: usize,
    /// Number of columns (`y.len()`).
    pub n: usize,
    /// Displacement rank (`alpha`).
    pub alpha: usize,
    /// Row nodes `x[0..m]`.
    pub x: Vec<f32>,
    /// Column nodes `y[0..n]`.
    pub y: Vec<f32>,
    /// Row generators `G` with row-major shape `[alpha, m]`.
    pub g: Vec<f32>,
    /// Column generators `H` with row-major shape `[alpha, n]`.
    pub h: Vec<f32>,
}

impl CauchyOperator {
    /// Create a Cauchy rational operator, checking shape consistency and non-overlapping poles.
    pub fn new(
        x: Vec<f32>,
        y: Vec<f32>,
        alpha: usize,
        g: Vec<f32>,
        h: Vec<f32>,
    ) -> Result<Self, &'static str> {
        let m = x.len();
        let n = y.len();
        if g.len() != alpha * m {
            return Err("g length must equal alpha * x.len()");
        }
        if h.len() != alpha * n {
            return Err("h length must equal alpha * y.len()");
        }
        for &xi in &x {
            for &yj in &y {
                if (xi as f64 - yj as f64).abs() == 0.0 {
                    return Err("Cauchy nodes x and y must be disjoint (x[i] == y[j])");
                }
            }
        }
        Ok(Self {
            m,
            n,
            alpha,
            x,
            y,
            g,
            h,
        })
    }

    /// Exact forward application `out = C v` (`v.len() == n`, `out.len() == m`).
    pub fn forward(&self, v: &[f32], out: &mut [f32]) {
        assert_eq!(v.len(), self.n, "v length mismatch");
        assert_eq!(out.len(), self.m, "out length mismatch");

        let mut acc = vec![0.0_f64; self.m];
        let mut weighted = vec![0.0_f64; self.n];
        for k in 0..self.alpha {
            let g_k = &self.g[k * self.m..(k + 1) * self.m];
            let h_k = &self.h[k * self.n..(k + 1) * self.n];
            for j in 0..self.n {
                weighted[j] = (h_k[j] as f64) * (v[j] as f64);
            }
            for i in 0..self.m {
                let xi = self.x[i] as f64;
                let gi = g_k[i] as f64;
                let mut s = 0.0_f64;
                for j in 0..self.n {
                    s += weighted[j] / (xi - self.y[j] as f64);
                }
                acc[i] += gi * s;
            }
        }
        for i in 0..self.m {
            out[i] = acc[i] as f32;
        }
    }

    /// Exact transpose application `out = C^T u` (`u.len() == m`, `out.len() == n`).
    pub fn forward_transpose(&self, u: &[f32], out: &mut [f32]) {
        assert_eq!(u.len(), self.m, "u length mismatch");
        assert_eq!(out.len(), self.n, "out length mismatch");

        let mut acc = vec![0.0_f64; self.n];
        let mut weighted = vec![0.0_f64; self.m];
        for k in 0..self.alpha {
            let g_k = &self.g[k * self.m..(k + 1) * self.m];
            let h_k = &self.h[k * self.n..(k + 1) * self.n];
            for i in 0..self.m {
                weighted[i] = (g_k[i] as f64) * (u[i] as f64);
            }
            for j in 0..self.n {
                let yj = self.y[j] as f64;
                let hj = h_k[j] as f64;
                let mut s = 0.0_f64;
                for i in 0..self.m {
                    s += weighted[i] / (self.x[i] as f64 - yj);
                }
                acc[j] += hj * s;
            }
        }
        for j in 0..self.n {
            out[j] = acc[j] as f32;
        }
    }

    /// Materialize the exact dense `[m, n]` Cauchy matrix `C`.
    pub fn to_dense(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.m * self.n];
        for i in 0..self.m {
            let xi = self.x[i] as f64;
            for j in 0..self.n {
                let denom = xi - self.y[j] as f64;
                let mut num = 0.0_f64;
                for k in 0..self.alpha {
                    num += (self.g[k * self.m + i] as f64) * (self.h[k * self.n + j] as f64);
                }
                out[i * self.n + j] = (num / denom) as f32;
            }
        }
        out
    }

    /// Compute the exact displacement right-hand side `G^T H` of shape `[m, n]`.
    pub fn displacement_rhs(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.m * self.n];
        for i in 0..self.m {
            for j in 0..self.n {
                let mut num = 0.0_f64;
                for k in 0..self.alpha {
                    num += (self.g[k * self.m + i] as f64) * (self.h[k * self.n + j] as f64);
                }
                out[i * self.n + j] = num as f32;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn dense_matvec(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows];
        for i in 0..rows {
            let mut sum = 0.0_f64;
            for j in 0..cols {
                sum += (mat[i * cols + j] as f64) * (x[j] as f64);
            }
            out[i] = sum as f32;
        }
        out
    }

    fn dense_transpose_matvec(mat: &[f32], rows: usize, cols: usize, y: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; cols];
        for j in 0..cols {
            let mut sum = 0.0_f64;
            for i in 0..rows {
                sum += (mat[i * cols + j] as f64) * (y[i] as f64);
            }
            out[j] = sum as f32;
        }
        out
    }

    /// Compute numerical matrix rank via modified Gram-Schmidt with column pivoting in `f64`.
    fn numerical_rank(mat: &[f32], rows: usize, cols: usize, tol: f64) -> usize {
        let mut basis: Vec<Vec<f64>> = (0..cols)
            .map(|j| (0..rows).map(|i| mat[i * cols + j] as f64).collect())
            .collect();
        let mut rank = 0usize;
        for step in 0..cols.min(rows) {
            let mut best_idx = step;
            let mut best_norm_sq = 0.0_f64;
            for c in step..cols {
                let nsq: f64 = basis[c].iter().map(|&v| v * v).sum();
                if nsq > best_norm_sq {
                    best_norm_sq = nsq;
                    best_idx = c;
                }
            }
            if best_norm_sq.sqrt() <= tol {
                break;
            }
            basis.swap(step, best_idx);
            let inv_norm = 1.0 / best_norm_sq.sqrt();
            for v in &mut basis[step] {
                *v *= inv_norm;
            }
            rank += 1;
            let q = basis[step].clone();
            for c in (step + 1)..cols {
                let dot: f64 = basis[c].iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for i in 0..rows {
                    basis[c][i] -= dot * q[i];
                }
            }
        }
        rank
    }

    #[test]
    fn test_fft_ifft_exact_and_matches_dft() {
        for &n in &[1usize, 2, 4, 8, 16, 64] {
            let input: Vec<Complex> = (0..n)
                .map(|i| Complex::new(((i * 7 + 3) as f64 * 0.37).sin(), ((i * 5 + 1) as f64 * 0.29).cos()))
                .collect();

            // Naive O(n^2) DFT reference.
            let mut dft_ref = vec![Complex::zero(); n];
            for k in 0..n {
                let mut sum = Complex::zero();
                for j in 0..n {
                    let w = Complex::from_polar(1.0, -2.0 * PI * ((j * k) as f64) / (n as f64));
                    sum += input[j] * w;
                }
                dft_ref[k] = sum;
            }

            let mut buf = input.clone();
            fft_inplace(&mut buf);
            for k in 0..n {
                let diff = (buf[k] - dft_ref[k]).norm();
                assert!(diff < 1e-11, "n={n} k={k} fft diff={diff}");
            }

            ifft_inplace(&mut buf);
            for j in 0..n {
                let diff = (buf[j] - input[j]).norm();
                assert!(diff < 1e-12, "n={n} j={j} ifft roundtrip diff={diff}");
            }
        }

        // Verify f32 convenience wrappers too.
        let mut re = det_vec(32, 101);
        let mut im = det_vec(32, 202);
        let re_orig = re.clone();
        let im_orig = im.clone();
        fft_f32_inplace(&mut re, &mut im);
        ifft_f32_inplace(&mut re, &mut im);
        for i in 0..32 {
            assert!((re[i] - re_orig[i]).abs() < 1e-5);
            assert!((im[i] - im_orig[i]).abs() < 1e-5);
        }

        let mut rt = vec![0.0_f32; 32];
        let spec = fft_f32_real(&re_orig);
        ifft_f32_real(&spec, &mut rt);
        for i in 0..32 {
            assert!((rt[i] - re_orig[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_circulant_and_skew_circulant_exact() {
        let n = 32;
        let g = det_vec(n, 11);
        let x = det_vec(n, 22);

        // Explicit dense Z_1(g) and Z_{-1}(g).
        let mut dense_c = vec![0.0_f32; n * n];
        let mut dense_s = vec![0.0_f32; n * n];
        for i in 0..n {
            for j in 0..n {
                dense_c[i * n + j] = g[(i + n - j) % n];
                dense_s[i * n + j] = if i >= j { g[i - j] } else { -g[n + i - j] };
            }
        }

        let mut y_c = vec![0.0_f32; n];
        let mut y_ct = vec![0.0_f32; n];
        let mut y_s = vec![0.0_f32; n];
        let mut y_st = vec![0.0_f32; n];
        circulant_matvec(&g, &x, &mut y_c);
        circulant_transpose_matvec(&g, &x, &mut y_ct);
        skew_circulant_matvec(&g, &x, &mut y_s);
        skew_circulant_transpose_matvec(&g, &x, &mut y_st);

        let ref_c = dense_matvec(&dense_c, n, n, &x);
        let ref_ct = dense_transpose_matvec(&dense_c, n, n, &x);
        let ref_s = dense_matvec(&dense_s, n, n, &x);
        let ref_st = dense_transpose_matvec(&dense_s, n, n, &x);

        for i in 0..n {
            assert!((y_c[i] - ref_c[i]).abs() < 1e-5, "circulant mismatch at {i}");
            assert!((y_ct[i] - ref_ct[i]).abs() < 1e-5, "circulant^T mismatch at {i}");
            assert!((y_s[i] - ref_s[i]).abs() < 1e-5, "skew-circulant mismatch at {i}");
            assert!((y_st[i] - ref_st[i]).abs() < 1e-5, "skew-circulant^T mismatch at {i}");
        }
    }

    #[test]
    fn test_ldr_forward_transpose_dense_and_displacement_rank() {
        let n = 32;
        let alpha = 3;
        let g = det_vec(alpha * n, 303);
        let h = det_vec(alpha * n, 404);
        let op = LdrOperator::new(n, alpha, g.clone(), h.clone());
        assert_eq!(op.param_count(), 2 * alpha * n);

        let dense = op.to_dense();
        let x = det_vec(n, 505);
        let y = det_vec(n, 606);

        let mut out_fwd = vec![0.0_f32; n];
        let mut out_tr = vec![0.0_f32; n];
        op.forward(&x, &mut out_fwd);
        op.forward_transpose(&y, &mut out_tr);

        let ref_fwd = dense_matvec(&dense, n, n, &x);
        let ref_tr = dense_transpose_matvec(&dense, n, n, &y);

        for i in 0..n {
            assert!(
                (out_fwd[i] - ref_fwd[i]).abs() < 1e-5,
                "LDR forward mismatch at {i}: {} vs {}",
                out_fwd[i],
                ref_fwd[i]
            );
            assert!(
                (out_tr[i] - ref_tr[i]).abs() < 1e-5,
                "LDR transpose mismatch at {i}: {} vs {}",
                out_tr[i],
                ref_tr[i]
            );
        }

        // Verify exact displacement identity: Z_1 M - M Z_{-1} = 2 * sum_j g_j (J h_j)^T.
        let disp = apply_displacement(&dense, n);
        for i in 0..n {
            for j in 0..n {
                let mut expected = 0.0_f64;
                for c in 0..alpha {
                    expected += 2.0 * (g[c * n + i] as f64) * (h[c * n + (n - 1 - j)] as f64);
                }
                let diff = (disp[i * n + j] as f64 - expected).abs();
                assert!(diff < 1e-4, "displacement mismatch at ({i},{j}): diff={diff}");
            }
        }

        let rank = numerical_rank(&disp, n, n, 1e-4);
        assert!(
            rank <= alpha,
            "displacement rank {rank} exceeded alpha={alpha}"
        );
        assert_eq!(rank, alpha, "expected full rank {alpha} for generic generators");
    }

    #[test]
    fn test_ldr_backward_matches_finite_differences() {
        let n = 16;
        let alpha = 3;
        let g = det_vec(alpha * n, 701);
        let h = det_vec(alpha * n, 702);
        let x = det_vec(n, 703);
        let dy = det_vec(n, 704);

        let op = LdrOperator::new(n, alpha, g.clone(), h.clone());
        let (dx, dg, dh) = op.backward(&x, &dy);

        let eval_loss = |g_cur: &[f32], h_cur: &[f32], x_cur: &[f32]| -> f64 {
            let cur = LdrOperator::new(n, alpha, g_cur.to_vec(), h_cur.to_vec());
            let mut out = vec![0.0_f32; n];
            cur.forward(x_cur, &mut out);
            out.iter()
                .zip(dy.iter())
                .map(|(&o, &d)| (o as f64) * (d as f64))
                .sum()
        };

        let eps = 2e-3_f32;
        let inv_2eps = 1.0 / (2.0 * eps as f64);

        // Verify dx.
        for i in 0..n {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_loss(&g, &h, &xp) - eval_loss(&g, &h, &xm)) * inv_2eps;
            assert!(
                (dx[i] as f64 - fd).abs() < 1e-3,
                "dx[{i}] mismatch: analytical={} fd={fd}",
                dx[i]
            );
        }

        // Verify dg.
        for idx in 0..(alpha * n) {
            let mut gp = g.clone();
            let mut gm = g.clone();
            gp[idx] += eps;
            gm[idx] -= eps;
            let fd = (eval_loss(&gp, &h, &x) - eval_loss(&gm, &h, &x)) * inv_2eps;
            assert!(
                (dg[idx] as f64 - fd).abs() < 1e-3,
                "dg[{idx}] mismatch: analytical={} fd={fd}",
                dg[idx]
            );
        }

        // Verify dh.
        for idx in 0..(alpha * n) {
            let mut hp = h.clone();
            let mut hm = h.clone();
            hp[idx] += eps;
            hm[idx] -= eps;
            let fd = (eval_loss(&g, &hp, &x) - eval_loss(&g, &hm, &x)) * inv_2eps;
            assert!(
                (dh[idx] as f64 - fd).abs() < 1e-3,
                "dh[{idx}] mismatch: analytical={} fd={fd}",
                dh[idx]
            );
        }
    }

    #[test]
    fn test_gohberg_semencul_toeplitz_inverse_exact() {
        // Test both power-of-two (n = 64) and non-power-of-two (n = 37) SPD Toeplitz systems.
        for &(n, rho) in &[(16usize, 0.75_f32), (37, 0.65), (64, 0.7)] {
            let r: Vec<f32> = (0..n)
                .map(|k| {
                    let base = rho.powi(k as i32) * (0.35 * k as f32).cos();
                    if k == 0 { base + 0.25 } else { base }
                })
                .collect();
            let inv = SymmetricToeplitzInverse::from_first_row(&r).expect("SPD Toeplitz");
            assert_eq!(inv.dim(), n);
            assert!(inv.first_col_inverse()[0] > 0.0);

            let b = det_vec(n, 800 + n as u64);
            let mut x = vec![0.0_f32; n];
            let mut tb = vec![0.0_f32; n];
            inv.apply_inverse(&b, &mut x);
            symmetric_toeplitz_matvec(&r, &x, &mut tb);

            let mut max_err = 0.0_f32;
            for i in 0..n {
                max_err = max_err.max((tb[i] - b[i]).abs());
            }
            assert!(
                max_err < 1e-5,
                "n={n}: T @ apply_inverse(b) != b, max_err={max_err}"
            );

            // Verify reverse direction: apply_inverse(T @ b) == b.
            let mut t_of_b = vec![0.0_f32; n];
            let mut rec = vec![0.0_f32; n];
            symmetric_toeplitz_matvec(&r, &b, &mut t_of_b);
            inv.apply_inverse(&t_of_b, &mut rec);
            for i in 0..n {
                assert!(
                    (rec[i] - b[i]).abs() < 1e-5,
                    "n={n}: apply_inverse(T b) mismatch at {i}"
                );
            }

            // Cross-check dense Gohberg-Semencul matrix against fast O(n log n) apply_inverse.
            if n <= 37 {
                let dense_inv = inv.to_dense_inverse();
                let dense_x = dense_matvec(&dense_inv, n, n, &b);
                for i in 0..n {
                    assert!(
                        (dense_x[i] - x[i]).abs() < 1e-5,
                        "n={n}: dense vs FFT inverse mismatch at {i}"
                    );
                }
            }
        }

        // Non-SPD matrix must cleanly return Err.
        assert!(SymmetricToeplitzInverse::from_first_row(&[1.0, 2.0, 0.5]).is_err());
        assert!(SymmetricToeplitzInverse::from_first_row(&[]).is_err());
    }

    #[test]
    fn test_cauchy_operator_forward_and_displacement_identity() {
        let m = 12;
        let n = 16;
        let alpha = 3;
        let x: Vec<f32> = (0..m).map(|i| -2.0 + 0.31 * i as f32).collect();
        let y: Vec<f32> = (0..n).map(|j| 2.5 + 0.27 * j as f32).collect();
        let g = det_vec(alpha * m, 901);
        let h = det_vec(alpha * n, 902);

        let op = CauchyOperator::new(x.clone(), y.clone(), alpha, g, h).expect("valid Cauchy");
        let dense = op.to_dense();

        // Verify exact forward and transpose against dense matrix.
        let v = det_vec(n, 903);
        let u = det_vec(m, 904);
        let mut out_f = vec![0.0_f32; m];
        let mut out_t = vec![0.0_f32; n];
        op.forward(&v, &mut out_f);
        op.forward_transpose(&u, &mut out_t);

        let ref_f = dense_matvec(&dense, m, n, &v);
        let ref_t = dense_transpose_matvec(&dense, m, n, &u);
        for i in 0..m {
            assert!((out_f[i] - ref_f[i]).abs() < 1e-5, "Cauchy forward mismatch at {i}");
        }
        for j in 0..n {
            assert!((out_t[j] - ref_t[j]).abs() < 1e-5, "Cauchy transpose mismatch at {j}");
        }

        // Verify exact Sylvester displacement identity: diag(x) C - C diag(y) == G^T H.
        let rhs = op.displacement_rhs();
        let mut max_err = 0.0_f32;
        for i in 0..m {
            for j in 0..n {
                let lhs = x[i] * dense[i * n + j] - dense[i * n + j] * y[j];
                max_err = max_err.max((lhs - rhs[i * n + j]).abs());
            }
        }
        assert!(
            max_err < 1e-5,
            "Cauchy displacement identity error too large: {max_err}"
        );

        // Pole collision must return Err.
        assert!(CauchyOperator::new(vec![1.0, 2.0], vec![2.0, 3.0], 1, vec![1.0, 1.0], vec![1.0, 1.0]).is_err());
    }

    #[test]
    fn test_ldr_forward_batch_matches_single_vector_and_accessors() {
        for &(n, alpha, batch) in &[
            (16usize, 3usize, 0usize),
            (16, 0, 4),
            (1, 2, 5),
            (16, 3, 7),
            (32, 4, 9),
            (64, 4, 160), // 160 * 4 * 64 = 40960 >= LDR_PAR_MIN_WORK (parallel path)
        ] {
            let g0 = det_vec(alpha * n, 1100 + (n * 17 + alpha) as u64);
            let h0 = det_vec(alpha * n, 1200 + (n * 19 + alpha) as u64);
            let mut op = LdrOperator::new(n, alpha, vec![0.0; alpha * n], vec![0.0; alpha * n]);
            assert_eq!(op.dim(), n);
            assert_eq!(op.alpha(), alpha);

            op.g_mut().copy_from_slice(&g0);
            op.h_mut().copy_from_slice(&h0);
            assert_eq!(op.g(), g0.as_slice());
            assert_eq!(op.h(), h0.as_slice());

            let x = det_vec(batch * n, 1300 + (batch * n) as u64);
            let mut out_batch = vec![f32::NAN; batch * n];
            op.forward_batch(&x, batch, &mut out_batch);

            let mut out_single = vec![0.0_f32; n];
            for b in 0..batch {
                op.forward(&x[b * n..(b + 1) * n], &mut out_single);
                for i in 0..n {
                    let diff = (out_batch[b * n + i] - out_single[i]).abs();
                    assert!(
                        diff < 1e-6,
                        "forward_batch mismatch (n={n}, alpha={alpha}, batch={batch}, row={b}, col={i}): batch={} single={} diff={diff}",
                        out_batch[b * n + i],
                        out_single[i]
                    );
                }
            }
        }
    }

    #[test]
    fn test_ldr_backward_batch_matches_finite_differences() {
        let n = 16;
        let alpha = 3;
        let batch = 5;
        let g = det_vec(alpha * n, 1401);
        let h = det_vec(alpha * n, 1402);
        let x = det_vec(batch * n, 1403);
        let dy = det_vec(batch * n, 1404);

        let op = LdrOperator::new(n, alpha, g.clone(), h.clone());
        let mut dx = vec![0.0_f32; batch * n];
        let mut dg = vec![0.0_f32; alpha * n];
        let mut dh = vec![0.0_f32; alpha * n];
        op.backward_batch(&x, &dy, batch, &mut dx, &mut dg, &mut dh);

        let eval_loss = |g_cur: &[f32], h_cur: &[f32], x_cur: &[f32]| -> f64 {
            let cur = LdrOperator::new(n, alpha, g_cur.to_vec(), h_cur.to_vec());
            let mut out = vec![0.0_f32; batch * n];
            cur.forward_batch(x_cur, batch, &mut out);
            out.iter()
                .zip(dy.iter())
                .map(|(&o, &d)| (o as f64) * (d as f64))
                .sum()
        };

        let eps = 2e-3_f32;
        let inv_2eps = 1.0 / (2.0 * eps as f64);

        // Verify dx across all batch rows.
        for idx in 0..(batch * n) {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (eval_loss(&g, &h, &xp) - eval_loss(&g, &h, &xm)) * inv_2eps;
            assert!(
                (dx[idx] as f64 - fd).abs() < 1e-3,
                "dx[{idx}] mismatch: analytical={} fd={fd}",
                dx[idx]
            );
        }

        // Verify dg.
        for idx in 0..(alpha * n) {
            let mut gp = g.clone();
            let mut gm = g.clone();
            gp[idx] += eps;
            gm[idx] -= eps;
            let fd = (eval_loss(&gp, &h, &x) - eval_loss(&gm, &h, &x)) * inv_2eps;
            assert!(
                (dg[idx] as f64 - fd).abs() < 1e-3,
                "dg[{idx}] mismatch: analytical={} fd={fd}",
                dg[idx]
            );
        }

        // Verify dh.
        for idx in 0..(alpha * n) {
            let mut hp = h.clone();
            let mut hm = h.clone();
            hp[idx] += eps;
            hm[idx] -= eps;
            let fd = (eval_loss(&g, &hp, &x) - eval_loss(&g, &hm, &x)) * inv_2eps;
            assert!(
                (dh[idx] as f64 - fd).abs() < 1e-3,
                "dh[{idx}] mismatch: analytical={} fd={fd}",
                dh[idx]
            );
        }
    }

    #[test]
    fn test_ldr_backward_batch_accumulation_and_parallel_parity() {
        // 1. Edge cases: batch == 0 and alpha == 0.
        let op_zero = LdrOperator::new(16, 0, vec![], vec![]);
        let x_z = det_vec(3 * 16, 1501);
        let dy_z = det_vec(3 * 16, 1502);
        let mut dx_z = vec![1.0_f32; 3 * 16];
        let mut dg_z = vec![];
        let mut dh_z = vec![];
        op_zero.backward_batch(&x_z, &dy_z, 3, &mut dx_z, &mut dg_z, &mut dh_z);
        assert!(dx_z.iter().all(|&v| v == 0.0));

        // 2. Accumulation across two micro-batches matches single full batch and single-vector backward.
        let n = 32;
        let alpha = 3;
        let batch = 6;
        let op = LdrOperator::new(n, alpha, det_vec(alpha * n, 1511), det_vec(alpha * n, 1512));
        let x = det_vec(batch * n, 1513);
        let dy = det_vec(batch * n, 1514);

        let mut dx_full = vec![0.0_f32; batch * n];
        let mut dg_full = vec![0.0_f32; alpha * n];
        let mut dh_full = vec![0.0_f32; alpha * n];
        op.backward_batch(&x, &dy, batch, &mut dx_full, &mut dg_full, &mut dh_full);

        let mut dx_split = vec![0.0_f32; batch * n];
        let mut dg_split = vec![0.0_f32; alpha * n];
        let mut dh_split = vec![0.0_f32; alpha * n];
        op.backward_batch(
            &x[..3 * n],
            &dy[..3 * n],
            3,
            &mut dx_split[..3 * n],
            &mut dg_split,
            &mut dh_split,
        );
        op.backward_batch(
            &x[3 * n..],
            &dy[3 * n..],
            3,
            &mut dx_split[3 * n..],
            &mut dg_split,
            &mut dh_split,
        );

        for i in 0..(batch * n) {
            assert!((dx_full[i] - dx_split[i]).abs() < 1e-6);
        }
        for i in 0..(alpha * n) {
            assert!((dg_full[i] - dg_split[i]).abs() < 1e-5);
            assert!((dh_full[i] - dh_split[i]).abs() < 1e-5);
        }

        // 3. Large parallel batch parity vs single-vector backward.
        let pn = 64;
        let palpha = 4;
        let pbatch = 160; // 160 * 4 * 64 = 40960 >= LDR_PAR_MIN_WORK
        let pop = LdrOperator::new(
            pn,
            palpha,
            det_vec(palpha * pn, 1601),
            det_vec(palpha * pn, 1602),
        );
        let px = det_vec(pbatch * pn, 1603);
        let pdy = det_vec(pbatch * pn, 1604);

        let mut dx_par = vec![0.0_f32; pbatch * pn];
        let mut dg_par = vec![0.0_f32; palpha * pn];
        let mut dh_par = vec![0.0_f32; palpha * pn];
        pop.backward_batch(&px, &pdy, pbatch, &mut dx_par, &mut dg_par, &mut dh_par);

        let mut dg_ref = vec![0.0_f64; palpha * pn];
        let mut dh_ref = vec![0.0_f64; palpha * pn];
        for b in 0..pbatch {
            let (dx_b, dg_b, dh_b) =
                pop.backward(&px[b * pn..(b + 1) * pn], &pdy[b * pn..(b + 1) * pn]);
            for i in 0..pn {
                assert!(
                    (dx_par[b * pn + i] - dx_b[i]).abs() < 1e-5,
                    "parallel dx mismatch at row={b}, col={i}"
                );
            }
            for i in 0..(palpha * pn) {
                dg_ref[i] += dg_b[i] as f64;
                dh_ref[i] += dh_b[i] as f64;
            }
        }
        for i in 0..(palpha * pn) {
            assert!(
                (dg_par[i] as f64 - dg_ref[i]).abs() < 1e-3,
                "parallel dg mismatch at {i}: {} vs {}",
                dg_par[i],
                dg_ref[i]
            );
            assert!(
                (dh_par[i] as f64 - dh_ref[i]).abs() < 1e-3,
                "parallel dh mismatch at {i}: {} vs {}",
                dh_par[i],
                dh_ref[i]
            );
        }
    }
}
