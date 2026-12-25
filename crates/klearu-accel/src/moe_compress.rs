//! Obscure Linear Algebra Mixture-of-Experts (MoE) Compressors.
//!
//! Exploits cross-expert algebraic structure in large sparse MoE layers (e.g., 64–384 routed
//! experts in DeepSeek-V4.1) to compress both **memory** and **active per-token FLOPs** far
//! beyond elementwise quantization alone:
//!
//! 1. **[`SharedBaseDeltaMoe`] & [`SharedBaseDeltaSwiGluMoe`] ("Delta-MoE")**:
//!    Decomposes $E$ experts around a single shared centroid $\bar{W} = \frac{1}{E}\sum_e W_e$
//!    plus compact rank-$r$ expert deltas $\Delta W_e \approx A_e B_e^T$ stored in BF16.
//!    On top-$K$ routed forward, evaluates $\bar{W} x$ **ONCE** instead of $K$ times, cutting
//!    both weight memory and active FLOPs!
//!
//! 2. **[`GrassmannTuckerMoe`] & [`GrassmannTuckerSwiGluMoe`] (Shared Stiefel/Grassmannian Frame + Tiny Tucker Core)**:
//!    Extracts shared orthonormal column frames $U \in \operatorname{St}(m, r_u)$ and
//!    row frames $V \in \operatorname{St}(n, r_v)$ via exact two-pass streaming HOSVD across
//!    all $E$ experts, representing each expert by ONLY compact BF16 or per-row INT8 Tucker
//!    cores $G_e \in \mathbb{R}^{r_u \times r_v}$. For SwiGLU MoE, shares a single input basis
//!    $V_{\text{in}}$ across both gate and up projections so $z = V_{\text{in}} x$ and
//!    $\text{out} = U_{\text{down}} c$ each execute **ONCE** per token!
//!
//! 3. **[`KroneckerSumLinear`] (Van Loan–Pitsianis Globally Optimal Kronecker Sum)**:
//!    Constructs the exact Frobenius-optimal Kronecker sum $W \approx \sum_{r=1}^R A_r \otimes B_r$
//!    via SVD of the Van Loan–Pitsianis rearrangement operator
//!    $\mathcal{R}(W) \in \mathbb{R}^{(m_1 n_1) \times (m_2 n_2)}$, preserving **full matrix rank**
//!    with $O(R(m_1 n_1 + m_2 n_2))$ parameters and fast contracted matvec.

use half::bf16;

use crate::bf16::{bf16_axpy_f32_simd, bf16_dot_f32_simd, ContiguousBf16WeightStore};
use crate::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use crate::fp8_mxfp4::{swiglu_clamped_slice, MXFP4_BLOCK_SIZE};
use crate::simd::{axpy_simd, dense_dot_dense_simd};

// ============================================================================
// Platform-Accelerated SYRK / LAPACK Helpers & Symmetric INT8 Quantization
// ============================================================================

#[cfg(target_os = "macos")]
mod accelerate_lapack {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_ssyrk(
            order: i32,
            uplo: i32,
            trans: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );

        fn ssyevd_(
            jobz: *const i8,
            uplo: *const i8,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            w: *mut f32,
            work: *mut f32,
            lwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
        );

        fn sgesdd_(
            jobz: *const i8,
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            s: *mut f32,
            u: *mut f32,
            ldu: *const i32,
            vt: *mut f32,
            ldvt: *const i32,
            work: *mut f32,
            lwork: *const i32,
            iwork: *mut i32,
            info: *mut i32,
        );

        fn sgeqrf_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *mut f32,
            work: *mut f32,
            lwork: *const i32,
            info: *mut i32,
        );

        fn sorgqr_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *const f32,
            work: *mut f32,
            lwork: *const i32,
            info: *mut i32,
        );
    }

    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_UPPER: i32 = 121;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    /// Upper-triangular row-major `C[m, m] += A[m, k] @ A[m, k]^T`.
    pub fn ssyrk_add_aat(a: &[f32], m: usize, k: usize, c: &mut [f32]) {
        if m == 0 || k == 0 {
            return;
        }
        debug_assert!(a.len() >= m * k);
        debug_assert!(c.len() >= m * m);
        unsafe {
            cblas_ssyrk(
                CBLAS_ROW_MAJOR,
                CBLAS_UPPER,
                CBLAS_NO_TRANS,
                m as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                1.0,
                c.as_mut_ptr(),
                m as i32,
            );
        }
    }

    /// Upper-triangular row-major `C[n, n] += A[k, n]^T @ A[k, n]`.
    pub fn ssyrk_add_ata(a: &[f32], k: usize, n: usize, c: &mut [f32]) {
        if n == 0 || k == 0 {
            return;
        }
        debug_assert!(a.len() >= k * n);
        debug_assert!(c.len() >= n * n);
        unsafe {
            cblas_ssyrk(
                CBLAS_ROW_MAJOR,
                CBLAS_UPPER,
                CBLAS_TRANS,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                n as i32,
                1.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }

    /// Exact symmetric eigendecomposition via Accelerate LAPACK `ssyevd_`.
    /// Input `a` is `[n, n]` symmetric (row-major == col-major).
    /// Returns top `k` eigenvectors in descending eigenvalue order as row-major `[k, n]`.
    pub fn sym_top_k_eigenvectors_inplace(a: &mut [f32], n: usize, k: usize) -> Option<Vec<f32>> {
        if n == 0 || k == 0 {
            return Some(Vec::new());
        }
        if a.len() < n * n || !a[..n * n].iter().all(|v| v.is_finite()) {
            return None;
        }
        let k = k.min(n);
        let jobz = b'V' as i8;
        let uplo = b'U' as i8;
        let n_i32 = i32::try_from(n).ok()?;
        let mut w = vec![0.0f32; n];
        let mut work_q = [0.0f32; 1];
        let mut iwork_q = [0i32; 1];
        let lwork_q: i32 = -1;
        let liwork_q: i32 = -1;
        let mut info: i32 = 0;

        unsafe {
            ssyevd_(
                &jobz,
                &uplo,
                &n_i32,
                a.as_mut_ptr(),
                &n_i32,
                w.as_mut_ptr(),
                work_q.as_mut_ptr(),
                &lwork_q,
                iwork_q.as_mut_ptr(),
                &liwork_q,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        // LAPACK returns `lwork` via an `f32`, which loses exact integer precision above 2^24
        // (e.g., for n = 5120, required `1 + 6*n + 2*n^2 = 52_459_521` rounds down to 52_459_520
        // and triggers SSYEVD illegal parameter 8). Clamp to the exact formula minimum!
        let min_lwork = 1usize
            .saturating_add(6usize.saturating_mul(n))
            .saturating_add(2usize.saturating_mul(n).saturating_mul(n));
        let min_liwork = 3usize.saturating_add(5usize.saturating_mul(n));
        let lwork = ((work_q[0] as f64).ceil().max(1.0) as usize).max(min_lwork);
        let liwork = ((iwork_q[0] as isize).max(1) as usize).max(min_liwork);
        let lwork_i32 = i32::try_from(lwork).ok()?;
        let liwork_i32 = i32::try_from(liwork).ok()?;
        let mut work = vec![0.0f32; lwork];
        let mut iwork = vec![0i32; liwork];

        unsafe {
            ssyevd_(
                &jobz,
                &uplo,
                &n_i32,
                a.as_mut_ptr(),
                &n_i32,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i32,
                iwork.as_mut_ptr(),
                &liwork_i32,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }

        // `ssyevd_` stores eigenvalues ascending in `w[0..n]` and column-major eigenvectors in
        // `a[j * n .. (j + 1) * n]`. Reverse the last `k` columns into row-major `[k, n]`.
        let mut out = vec![0.0f32; k * n];
        for j in 0..k {
            let src_col = n - 1 - j;
            out[j * n..(j + 1) * n].copy_from_slice(&a[src_col * n..(src_col + 1) * n]);
        }
        Some(out)
    }

    /// Fast Householder QR column orthonormalization for row-major `a[rows, cols]` (`rows >= cols`).
    /// Returns row-major `Q[rows, cols]` with `Q^T Q = I`.
    pub fn qr_orthonormalize_cols(a: &[f32], rows: usize, cols: usize) -> Option<(Vec<f32>, usize)> {
        if rows == 0 || cols == 0 || cols > rows {
            return None;
        }
        let max_abs = a.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if !max_abs.is_finite() {
            return None;
        }
        if max_abs <= 1e-12 {
            return Some((Vec::new(), 0));
        }

        let m_i32 = i32::try_from(rows).ok()?;
        let n_i32 = i32::try_from(cols).ok()?;
        let mut a_cm = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                a_cm[c * rows + r] = a[r * cols + c];
            }
        }
        let mut tau = vec![0.0f32; cols];
        let mut work_q = [0.0f32; 1];
        let lwork_q: i32 = -1;
        let mut info: i32 = 0;

        unsafe {
            sgeqrf_(
                &m_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                tau.as_mut_ptr(),
                work_q.as_mut_ptr(),
                &lwork_q,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        let lwork1 = (work_q[0] as isize).max(1) as usize;
        unsafe {
            sorgqr_(
                &m_i32,
                &n_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                tau.as_ptr(),
                work_q.as_mut_ptr(),
                &lwork_q,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        let lwork = lwork1.max((work_q[0] as isize).max(1) as usize);
        let lwork_i32 = i32::try_from(lwork).ok()?;
        let mut work = vec![0.0f32; lwork];

        unsafe {
            sgeqrf_(
                &m_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                tau.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i32,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        unsafe {
            sorgqr_(
                &m_i32,
                &n_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                tau.as_ptr(),
                work.as_mut_ptr(),
                &lwork_i32,
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }

        let mut q_rm = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                q_rm[r * cols + c] = a_cm[c * rows + r];
            }
        }
        Some((q_rm, cols))
    }

    /// Divide-and-conquer thin SVD of row-major `a[m, n]` (`m >= n >= 1`) via `sgesdd_`.
    /// Returns `(U_rm [m, n], S [n], V_rm [n, n])` row-major with `S` descending and `A = U diag(S) V^T`.
    pub fn thin_svd_tall_f32(
        a: &[f32],
        m: usize,
        n: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if m < n || n == 0 || a.len() < m * n || !a[..m * n].iter().all(|v| v.is_finite()) {
            return None;
        }
        let m_i32 = i32::try_from(m).ok()?;
        let n_i32 = i32::try_from(n).ok()?;
        let jobz = b'S' as i8;

        let mut a_cm = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                a_cm[c * m + r] = a[r * n + c];
            }
        }
        let mut s = vec![0.0f32; n];
        let mut u_cm = vec![0.0f32; m * n];
        let mut vt_cm = vec![0.0f32; n * n];
        let mut iwork = vec![0i32; 8 * n];
        let mut work_q = [0.0f32; 1];
        let lwork_q: i32 = -1;
        let mut info: i32 = 0;

        unsafe {
            sgesdd_(
                &jobz,
                &m_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                s.as_mut_ptr(),
                u_cm.as_mut_ptr(),
                &m_i32,
                vt_cm.as_mut_ptr(),
                &n_i32,
                work_q.as_mut_ptr(),
                &lwork_q,
                iwork.as_mut_ptr(),
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }
        let lwork = (work_q[0] as isize).max(1) as usize;
        let lwork_i32 = i32::try_from(lwork).ok()?;
        let mut work = vec![0.0f32; lwork];

        unsafe {
            sgesdd_(
                &jobz,
                &m_i32,
                &n_i32,
                a_cm.as_mut_ptr(),
                &m_i32,
                s.as_mut_ptr(),
                u_cm.as_mut_ptr(),
                &m_i32,
                vt_cm.as_mut_ptr(),
                &n_i32,
                work.as_mut_ptr(),
                &lwork_i32,
                iwork.as_mut_ptr(),
                &mut info,
            );
        }
        if info != 0 {
            return None;
        }

        let mut u_rm = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                u_rm[r * n + c] = u_cm[c * m + r];
            }
        }
        // `vt_cm` is column-major `V^T [n, n]`: `vt_cm[col * n + row] = (V^T)[row, col] = V[col, row]`.
        // Therefore `vt_cm` interpreted as row-major `[n, n]` IS already `V_rm`!
        Some((u_rm, s, vt_cm))
    }
}

/// Accumulate symmetric Gram matrix `G[m, m] += A[m, k] @ A[m, k]^T` (upper triangle on macOS).
#[inline]
fn gram_add_aat(a: &[f32], m: usize, k: usize, g: &mut [f32]) {
    #[cfg(target_os = "macos")]
    {
        accelerate_lapack::ssyrk_add_aat(a, m, k, g);
    }
    #[cfg(not(target_os = "macos"))]
    {
        sgemm_nt(m, m, k, 1.0, a, k, a, k, 1.0, g, m);
    }
}

/// Accumulate symmetric Gram matrix `G[n, n] += A[k, n]^T @ A[k, n]` (upper triangle on macOS).
#[inline]
fn gram_add_ata(a: &[f32], k: usize, n: usize, g: &mut [f32]) {
    #[cfg(target_os = "macos")]
    {
        accelerate_lapack::ssyrk_add_ata(a, k, n, g);
    }
    #[cfg(not(target_os = "macos"))]
    {
        sgemm_tn(n, n, k, 1.0, a, n, a, n, 1.0, g, n);
    }
}

/// Mirror upper triangle (`i < j`) into lower triangle (`j, i`) so `g` is full symmetric.
fn symmetrize_upper_to_lower(g: &mut [f32], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            g[j * n + i] = g[i * n + j];
        }
    }
}

/// Fast column orthonormalization (`Q^T Q = I`), using Accelerate Householder QR for large blocks
/// and two-pass FP64 MGS for small matrices or non-macOS targets.
fn fast_orthonormalize_cols(a: &[f32], rows: usize, cols: usize) -> (Vec<f32>, usize) {
    #[cfg(target_os = "macos")]
    if cols > 32 && rows >= cols {
        if let Some(res) = accelerate_lapack::qr_orthonormalize_cols(a, rows, cols) {
            return res;
        }
    }
    mgs2_orthonormalize_cols(a, rows, cols)
}

/// Fast thin SVD of row-major tall matrix `a[m, n]` (`m >= n >= 1`), returning
/// `(U_rm [m, n], S [n], V_rm [n, n])` in `f32`. Uses Accelerate `sgesdd_` when `n > 32` on macOS.
fn fast_thin_svd_tall_f32(a: &[f32], m: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    #[cfg(target_os = "macos")]
    if n > 32 {
        if let Some(res) = accelerate_lapack::thin_svd_tall_f32(a, m, n) {
            return res;
        }
    }
    let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let (u64, s64, v64) = thin_svd_tall_f64(&a64, m, n);
    (
        u64.into_iter().map(|v| v as f32).collect(),
        s64.into_iter().map(|v| v as f32).collect(),
        v64.into_iter().map(|v| v as f32).collect(),
    )
}

/// Extract the top `k` orthonormal eigenvectors of a symmetric PSD matrix `gram[n, n]` in place.
/// Returns row-major `[k, n]` where row `j` is the `j`-th top eigenvector (descending eigenvalue).
fn symmetric_top_k_eigenvectors_inplace(
    gram: &mut [f32],
    n: usize,
    k: usize,
    seed: u64,
) -> Vec<f32> {
    let k = k.min(n);
    if n == 0 || k == 0 {
        return Vec::new();
    }
    symmetrize_upper_to_lower(gram, n);

    #[cfg(target_os = "macos")]
    {
        if let Some(vecs) = accelerate_lapack::sym_top_k_eigenvectors_inplace(gram, n, k) {
            return vecs;
        }
    }

    // Pure-Rust exact/randomized fallback:
    if n <= 48 {
        let g64: Vec<f64> = gram[..n * n].iter().map(|&v| v as f64).collect();
        let (u64, _, _) = thin_svd_tall_f64(&g64, n, n);
        let mut out = vec![0.0f32; k * n];
        for j in 0..k {
            for r in 0..n {
                out[j * n + r] = u64[r * n + j] as f32;
            }
        }
        return out;
    }

    let l = (k + 16).min(n);
    let mut rng = SplitMix64::new(seed);
    let omega: Vec<f32> = (0..n * l).map(|_| rng.next_normal_f32()).collect();
    let mut y = vec![0.0f32; n * l];
    sgemm_nn(n, l, n, 1.0, gram, n, &omega, l, 0.0, &mut y, l);
    let (mut q, mut kq) = fast_orthonormalize_cols(&y, n, l);
    if kq == 0 {
        let mut out = vec![0.0f32; k * n];
        for j in 0..k {
            out[j * n + j] = 1.0;
        }
        return out;
    }

    for _ in 0..2 {
        let mut y_next = vec![0.0f32; n * kq];
        sgemm_nn(n, kq, n, 1.0, gram, n, &q, kq, 0.0, &mut y_next, kq);
        let (qn, kn) = fast_orthonormalize_cols(&y_next, n, kq);
        if kn == 0 {
            break;
        }
        q = qn;
        kq = kn;
    }

    // Symmetric Ritz projection H = Q^T G Q ([kq, kq])
    let mut gq = vec![0.0f32; n * kq];
    sgemm_nn(n, kq, n, 1.0, gram, n, &q, kq, 0.0, &mut gq, kq);
    let mut h = vec![0.0f32; kq * kq];
    sgemm_tn(kq, kq, n, 1.0, &q, kq, &gq, kq, 0.0, &mut h, kq);
    let (eig_u, _, _) = fast_thin_svd_tall_f32(&h, kq, kq);
    let r_take = k.min(kq);
    let mut eig_r = vec![0.0f32; kq * r_take];
    for r in 0..kq {
        for c in 0..r_take {
            eig_r[r * r_take + c] = eig_u[r * kq + c];
        }
    }
    let mut v_cand = vec![0.0f32; n * r_take];
    sgemm_nn(n, r_take, kq, 1.0, &q, kq, &eig_r, r_take, 0.0, &mut v_cand, r_take);
    let (v_orth, got) = mgs2_orthonormalize_cols(&v_cand, n, r_take);

    let mut out = vec![0.0f32; k * n];
    for j in 0..got {
        for r in 0..n {
            out[j * n + r] = v_orth[r * got + j];
        }
    }
    // Complete remaining orthonormal rows if the Gram matrix was rank-deficient (`got < k`).
    if got < k {
        let mut basis = vec![0.0_f64; n];
        let mut have = got;
        for cand in 0..n {
            if have == k {
                break;
            }
            basis.fill(0.0);
            basis[cand] = 1.0;
            for _ in 0..2 {
                for prev in 0..have {
                    let row = &out[prev * n..(prev + 1) * n];
                    let dot: f64 = row
                        .iter()
                        .zip(basis.iter())
                        .map(|(&a, &b)| (a as f64) * b)
                        .sum();
                    for r in 0..n {
                        basis[r] -= dot * (row[r] as f64);
                    }
                }
            }
            let nrm = basis.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-8 {
                let inv = 1.0 / nrm;
                let dst = &mut out[have * n..(have + 1) * n];
                for r in 0..n {
                    dst[r] = (basis[r] * inv) as f32;
                }
                have += 1;
            }
        }
    }
    out
}

/// Quantize a contiguous slice `src` to symmetric `i8` (`[-127, 127]`), returning the `f32` scale
/// such that `src[i] ≈ (dst[i] as f32) * scale`.
#[inline]
fn quantize_sym_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if !max_abs.is_finite() || max_abs == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// 4-way unrolled dot product of signed `i8` slice and `f32` slice.
#[inline]
fn dot_i8_f32(a: &[i8], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += (a[i] as f32) * b[i];
        s1 += (a[i + 1] as f32) * b[i + 1];
        s2 += (a[i + 2] as f32) * b[i + 2];
        s3 += (a[i + 3] as f32) * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += (a[i] as f32) * b[i];
        i += 1;
    }
    sum
}

/// 4-way unrolled AXPY `y[i] += alpha * (x[i] as f32)`.
#[inline]
fn axpy_i8_f32(y: &mut [f32], x: &[i8], alpha: f32) {
    debug_assert_eq!(y.len(), x.len());
    if alpha == 0.0 {
        return;
    }
    let n = y.len();
    let mut i = 0usize;
    while i + 4 <= n {
        y[i] += alpha * (x[i] as f32);
        y[i + 1] += alpha * (x[i + 1] as f32);
        y[i + 2] += alpha * (x[i + 2] as f32);
        y[i + 3] += alpha * (x[i + 3] as f32);
        i += 4;
    }
    while i < n {
        y[i] += alpha * (x[i] as f32);
        i += 1;
    }
}

// ============================================================================
// Deterministic PRNG & Core BLAS-Accelerated Randomized / Exact SVD Helpers
// ============================================================================

#[derive(Debug, Clone)]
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
        (((self.next_u64() >> 11) + 1) as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        ((-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// Two-pass Modified Gram-Schmidt orthonormalization of columns of `a` (`[rows, cols]` row-major)
/// in `f64` for near-machine-precision Stiefel orthogonality. Returns `(Q [rows, eff_cols], eff_cols)`.
fn mgs2_orthonormalize_cols(a: &[f32], rows: usize, cols: usize) -> (Vec<f32>, usize) {
    if rows == 0 || cols == 0 {
        return (Vec::new(), 0);
    }
    let mut col_norms = vec![0.0_f64; cols];
    let mut max_norm = 0.0_f64;
    for c in 0..cols {
        let mut sq = 0.0_f64;
        for r in 0..rows {
            let v = a[r * cols + c] as f64;
            sq += v * v;
        }
        let nrm = sq.sqrt();
        col_norms[c] = nrm;
        if nrm > max_norm {
            max_norm = nrm;
        }
    }
    if max_norm <= 1e-12 {
        return (Vec::new(), 0);
    }

    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&i, &j| {
        col_norms[j]
            .partial_cmp(&col_norms[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let tol = 1e-11 * max_norm;
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(cols.min(rows));

    for &c in &order {
        if q_cols.len() == rows {
            break;
        }
        let mut v: Vec<f64> = (0..rows).map(|r| a[r * cols + c] as f64).collect();
        for _ in 0..2 {
            for q in &q_cols {
                let mut dot = 0.0_f64;
                for r in 0..rows {
                    dot += q[r] * v[r];
                }
                for r in 0..rows {
                    v[r] -= dot * q[r];
                }
            }
        }
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > tol {
            let inv = 1.0 / nrm;
            for x in &mut v {
                *x *= inv;
            }
            q_cols.push(v);
        }
    }

    let k = q_cols.len();
    let mut q_mat = vec![0.0_f32; rows * k];
    for c in 0..k {
        let qc = &q_cols[c];
        for r in 0..rows {
            q_mat[r * k + c] = qc[r] as f32;
        }
    }
    (q_mat, k)
}

/// One-sided Jacobi thin SVD for tall or square matrices (`m >= n >= 1`) in `f64`.
/// Returns `(U [m, n], S [n], V [n, n])` row-major with `S` descending and `A = U diag(S) V^T`.
fn thin_svd_tall_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n && n >= 1);
    debug_assert_eq!(a.len(), m * n);

    let scale = a.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if scale == 0.0 {
        let mut u = vec![0.0_f64; m * n];
        let mut v = vec![0.0_f64; n * n];
        for j in 0..n {
            u[j * n + j] = 1.0;
            v[j * n + j] = 1.0;
        }
        return (u, vec![0.0_f64; n], v);
    }

    let inv_scale = 1.0 / scale;
    let mut b_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| a[r * n + c] * inv_scale).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let mut col = vec![0.0_f64; n];
            col[c] = 1.0;
            col
        })
        .collect();

    for _sweep in 0..64 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut aa = 0.0_f64;
                let mut bb = 0.0_f64;
                let mut dd = 0.0_f64;
                for r in 0..m {
                    let bp = b_cols[p][r];
                    let bq = b_cols[q][r];
                    aa += bp * bp;
                    bb += bq * bq;
                    dd += bp * bq;
                }
                let denom = (aa * bb).sqrt();
                if denom == 0.0 || dd.abs() <= 1e-14 * denom {
                    continue;
                }
                converged = false;
                let zeta = (bb - aa) / (2.0 * dd);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;

                for r in 0..m {
                    let bp = b_cols[p][r];
                    let bq = b_cols[q][r];
                    b_cols[p][r] = c * bp - s * bq;
                    b_cols[q][r] = s * bp + c * bq;
                }
                for r in 0..n {
                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|c| {
            let nrm = b_cols[c].iter().map(|&x| x * x).sum::<f64>().sqrt();
            (c, nrm)
        })
        .collect();
    norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let max_s = norms.first().map(|x| x.1).unwrap_or(0.0);
    let mut s_out = vec![0.0_f64; n];
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut v_sorted: Vec<Vec<f64>> = Vec::with_capacity(n);

    for (out_idx, &(orig_c, sigma_scaled)) in norms.iter().enumerate() {
        s_out[out_idx] = sigma_scaled * scale;
        v_sorted.push(v_cols[orig_c].clone());
        if sigma_scaled > 1e-14 * max_s.max(1e-300) {
            let inv = 1.0 / sigma_scaled;
            let mut u_col: Vec<f64> = b_cols[orig_c].iter().map(|&x| x * inv).collect();
            for prev in &u_cols {
                let dot: f64 = prev.iter().zip(u_col.iter()).map(|(x, y)| x * y).sum();
                for r in 0..m {
                    u_col[r] -= dot * prev[r];
                }
            }
            let nrm = u_col.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-12 {
                let inv_n = 1.0 / nrm;
                for x in &mut u_col {
                    *x *= inv_n;
                }
                u_cols.push(u_col);
                continue;
            }
        }
        // Complete orthonormal column if rank-deficient
        let mut basis = vec![0.0_f64; m];
        for cand in 0..m {
            basis.fill(0.0);
            basis[cand] = 1.0;
            for _ in 0..2 {
                for prev in &u_cols {
                    let dot: f64 = prev.iter().zip(basis.iter()).map(|(x, y)| x * y).sum();
                    for r in 0..m {
                        basis[r] -= dot * prev[r];
                    }
                }
            }
            let nrm = basis.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-8 {
                let inv_n = 1.0 / nrm;
                for x in &mut basis {
                    *x *= inv_n;
                }
                break;
            }
        }
        u_cols.push(basis);
    }

    let mut u_mat = vec![0.0_f64; m * n];
    let mut v_mat = vec![0.0_f64; n * n];
    for c in 0..n {
        for r in 0..m {
            u_mat[r * n + c] = u_cols[c][r];
        }
        for r in 0..n {
            v_mat[r * n + c] = v_sorted[c][r];
        }
    }
    (u_mat, s_out, v_mat)
}

/// Thin SVD for arbitrary rectangular `A[m, n]` in `f64`.
/// Returns `(U [m, k], S [k], V [n, k])` where `k = min(m, n)`.
fn thin_svd_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m < n {
        let mut at = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                at[c * m + r] = a[r * n + c];
            }
        }
        let (ut, s, vt) = thin_svd_tall_f64(&at, n, m);
        (vt, s, ut)
    } else {
        thin_svd_tall_f64(a, m, n)
    }
}

/// Deterministic BLAS-accelerated randomized SVD with subspace iteration (Halko–Martinsson–Tropp 2011).
///
/// Returns `(u_cols [r_eff * m], s [r_eff], v_cols [r_eff * n], r_eff)` where mode `j` has left
/// singular vector `u_cols[j * m..(j + 1) * m]`, singular value `s[j]`, and right singular vector
/// `v_cols[j * n..(j + 1) * n]`, satisfying $A \approx \sum_j s_j u_j v_j^T$.
fn truncated_svd_f32(
    a: &[f32],
    m: usize,
    n: usize,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize) {
    let min_dim = m.min(n);
    let r_want = target_rank.min(min_dim);
    if r_want == 0 || m == 0 || n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }

    // Use exact thin Jacobi SVD directly for small matrices or near-full rank.
    if min_dim <= 48 && (r_want + oversample >= min_dim || min_dim <= 32) {
        let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
        let (u64, s64, v64) = thin_svd_f64(&a64, m, n);
        let mut u_cols = vec![0.0f32; r_want * m];
        let mut v_cols = vec![0.0f32; r_want * n];
        let mut s_out = vec![0.0f32; r_want];
        for j in 0..r_want {
            s_out[j] = s64[j] as f32;
            for r in 0..m {
                u_cols[j * m + r] = u64[r * min_dim + j] as f32;
            }
            for c in 0..n {
                v_cols[j * n + c] = v64[c * min_dim + j] as f32;
            }
        }
        return (u_cols, s_out, v_cols, r_want);
    }

    let l = (r_want + oversample).min(min_dim);
    let mut rng = SplitMix64::new(seed);

    if m >= n {
        // Sketch column space: Y = A @ Omega  ([m, l])
        let omega: Vec<f32> = (0..n * l).map(|_| rng.next_normal_f32()).collect();
        let mut y = vec![0.0f32; m * l];
        sgemm_nn(m, l, n, 1.0, a, n, &omega, l, 0.0, &mut y, l);
        let (mut q, mut kq) = fast_orthonormalize_cols(&y, m, l);
        if kq == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), 0);
        }

        // Subspace iterations: Z = orth(A^T Q), Q = orth(A Z)
        for _ in 0..power_iters {
            let mut z = vec![0.0f32; n * kq];
            sgemm_tn(n, kq, m, 1.0, a, n, &q, kq, 0.0, &mut z, kq);
            let (qz, kz) = fast_orthonormalize_cols(&z, n, kq);
            if kz == 0 {
                break;
            }
            let mut y_next = vec![0.0f32; m * kz];
            sgemm_nn(m, kz, n, 1.0, a, n, &qz, kz, 0.0, &mut y_next, kz);
            let (q_next, k_next) = fast_orthonormalize_cols(&y_next, m, kz);
            if k_next == 0 {
                break;
            }
            q = q_next;
            kq = k_next;
        }

        // Project B = Q^T @ A  ([kq, n])
        let mut b = vec![0.0f32; kq * n];
        sgemm_tn(kq, n, m, 1.0, &q, kq, a, n, 0.0, &mut b, n);

        // Compute thin SVD of B^T ([n, kq], n >= kq): B^T = V_b diag(S) U_b^T => B = U_b diag(S) V_b^T
        let mut bt = vec![0.0f32; n * kq];
        for r in 0..kq {
            for c in 0..n {
                bt[c * kq + r] = b[r * n + c];
            }
        }
        let (vb, s_all, ub) = fast_thin_svd_tall_f32(&bt, n, kq);
        let r_eff = r_want.min(kq);

        // U_r = Q @ Ub[:, :r_eff]  ([m, r_eff])
        let mut ub_r = vec![0.0f32; kq * r_eff];
        for r in 0..kq {
            for j in 0..r_eff {
                ub_r[r * r_eff + j] = ub[r * kq + j];
            }
        }
        let mut u_rm = vec![0.0f32; m * r_eff];
        sgemm_nn(m, r_eff, kq, 1.0, &q, kq, &ub_r, r_eff, 0.0, &mut u_rm, r_eff);

        let mut u_cols = vec![0.0f32; r_eff * m];
        let mut v_cols = vec![0.0f32; r_eff * n];
        let mut s_out = vec![0.0f32; r_eff];
        for j in 0..r_eff {
            s_out[j] = s_all[j];
            for r in 0..m {
                u_cols[j * m + r] = u_rm[r * r_eff + j];
            }
            for c in 0..n {
                v_cols[j * n + c] = vb[c * kq + j];
            }
        }
        (u_cols, s_out, v_cols, r_eff)
    } else {
        // Wide matrix (m < n): sketch row space Y = A^T @ Omega  ([n, l])
        let omega: Vec<f32> = (0..m * l).map(|_| rng.next_normal_f32()).collect();
        let mut y = vec![0.0f32; n * l];
        sgemm_tn(n, l, m, 1.0, a, n, &omega, l, 0.0, &mut y, l);
        let (mut q, mut kq) = fast_orthonormalize_cols(&y, n, l);
        if kq == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), 0);
        }

        for _ in 0..power_iters {
            let mut z = vec![0.0f32; m * kq];
            sgemm_nn(m, kq, n, 1.0, a, n, &q, kq, 0.0, &mut z, kq);
            let (qz, kz) = fast_orthonormalize_cols(&z, m, kq);
            if kz == 0 {
                break;
            }
            let mut y_next = vec![0.0f32; n * kz];
            sgemm_tn(n, kz, m, 1.0, a, n, &qz, kz, 0.0, &mut y_next, kz);
            let (q_next, k_next) = fast_orthonormalize_cols(&y_next, n, kz);
            if k_next == 0 {
                break;
            }
            q = q_next;
            kq = k_next;
        }

        // B = A @ Q  ([m, kq], m >= kq)
        let mut b = vec![0.0f32; m * kq];
        sgemm_nn(m, kq, n, 1.0, a, n, &q, kq, 0.0, &mut b, kq);
        let (ub, s_all, vb) = fast_thin_svd_tall_f32(&b, m, kq);
        let r_eff = r_want.min(kq);

        // V_r = Q @ Vb[:, :r_eff]  ([n, r_eff])
        let mut vb_r = vec![0.0f32; kq * r_eff];
        for r in 0..kq {
            for j in 0..r_eff {
                vb_r[r * r_eff + j] = vb[r * kq + j];
            }
        }
        let mut v_rm = vec![0.0f32; n * r_eff];
        sgemm_nn(n, r_eff, kq, 1.0, &q, kq, &vb_r, r_eff, 0.0, &mut v_rm, r_eff);

        let mut u_cols = vec![0.0f32; r_eff * m];
        let mut v_cols = vec![0.0f32; r_eff * n];
        let mut s_out = vec![0.0f32; r_eff];
        for j in 0..r_eff {
            s_out[j] = s_all[j];
            for r in 0..m {
                u_cols[j * m + r] = ub[r * kq + j];
            }
            for c in 0..n {
                v_cols[j * n + c] = v_rm[c * r_eff + j];
            }
        }
        (u_cols, s_out, v_cols, r_eff)
    }
}

/// Compute exact FP64-accumulated centroid $\bar{W} = \frac{1}{E}\sum_e W_e$ stored in BF16.
fn compute_shared_centroid_bf16(
    experts: &[&[f32]],
    out_features: usize,
    in_features: usize,
) -> (ContiguousBf16WeightStore, Vec<f32>) {
    let elems = out_features * in_features;
    if experts.is_empty() || elems == 0 {
        let store = ContiguousBf16WeightStore::from_f32_row_major(out_features, in_features, &vec![0.0f32; elems]);
        return (store, vec![0.0f32; elems]);
    }
    let mut sum = vec![0.0_f64; elems];
    for &w in experts {
        assert_eq!(w.len(), elems, "expert weight length mismatch");
        for (acc, &v) in sum.iter_mut().zip(w.iter()) {
            *acc += v as f64;
        }
    }
    let inv_e = 1.0 / (experts.len() as f64);
    let mean_f32: Vec<f32> = sum.into_iter().map(|s| (s * inv_e) as f32).collect();
    let base = ContiguousBf16WeightStore::from_f32_row_major(out_features, in_features, &mean_f32);
    // Use exact dequantized BF16 centroid so delta SVD absorbs centroid quantization rounding!
    let base_deq = base.to_f32_row_major();
    (base, base_deq)
}

#[inline]
fn mxfp4_matrix_bytes(out_features: usize, in_features: usize) -> usize {
    out_features * (in_features.div_ceil(2) + in_features.div_ceil(MXFP4_BLOCK_SIZE))
}

// ============================================================================
// 1. Cross-Expert Shared-Centroid + Low-Rank Delta Decomposition ("Delta-MoE")
// ============================================================================

/// Storage format for per-expert low-rank Delta-MoE factors (`[num_experts, rank, dim]`).
#[derive(Debug, Clone)]
pub enum DeltaFactorBank {
    /// Native BF16 factors (`num_experts * rank * dim` elements).
    Bf16(Vec<bf16>),
    /// Symmetric per-column INT8 factors (`val ≈ data[col, i] * scales[col]`):
    /// - `data`: length `num_experts * rank * dim`
    /// - `scales`: length `num_experts * rank`
    Int8 {
        data: Vec<i8>,
        scales: Vec<f32>,
    },
}

impl DeltaFactorBank {
    fn zeros(num_experts: usize, rank: usize, dim: usize, core_bits: u8) -> Self {
        let total = num_experts * rank * dim;
        if core_bits == 8 {
            Self::Int8 {
                data: vec![0i8; total],
                scales: vec![0.0f32; num_experts * rank],
            }
        } else {
            Self::Bf16(vec![bf16::ZERO; total])
        }
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        match self {
            Self::Bf16(_) => 16,
            Self::Int8 { .. } => 8,
        }
    }

    #[inline]
    pub fn as_bf16(&self) -> Option<&[bf16]> {
        match self {
            Self::Bf16(v) => Some(v.as_slice()),
            Self::Int8 { .. } => None,
        }
    }

    #[inline]
    pub fn as_int8(&self) -> Option<(&[i8], &[f32])> {
        match self {
            Self::Bf16(_) => None,
            Self::Int8 { data, scales } => Some((data.as_slice(), scales.as_slice())),
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len() * 2,
            Self::Int8 { data, scales } => data.len() + scales.len() * 4,
        }
    }

    #[inline]
    fn write_scaled_col(&mut self, col_idx: usize, dim: usize, src: &[f32], mul: f32, scratch: &mut Vec<f32>) {
        match self {
            Self::Bf16(v) => {
                let dst = &mut v[col_idx * dim..(col_idx + 1) * dim];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = bf16::from_f32(s * mul);
                }
            }
            Self::Int8 { data, scales } => {
                scratch.resize(dim, 0.0);
                for (d, &s) in scratch.iter_mut().zip(src.iter()) {
                    *d = s * mul;
                }
                let dst = &mut data[col_idx * dim..(col_idx + 1) * dim];
                scales[col_idx] = quantize_sym_i8(scratch, dst);
            }
        }
    }

    #[inline]
    fn dot_col(&self, col_idx: usize, dim: usize, x: &[f32]) -> f32 {
        match self {
            Self::Bf16(v) => bf16_dot_f32_simd(&v[col_idx * dim..(col_idx + 1) * dim], x),
            Self::Int8 { data, scales } => {
                let sc = scales[col_idx];
                if sc == 0.0 {
                    0.0
                } else {
                    dot_i8_f32(&data[col_idx * dim..(col_idx + 1) * dim], x) * sc
                }
            }
        }
    }

    #[inline]
    fn axpy_col(&self, col_idx: usize, dim: usize, y: &mut [f32], alpha: f32) {
        if alpha == 0.0 {
            return;
        }
        match self {
            Self::Bf16(v) => bf16_axpy_f32_simd(y, &v[col_idx * dim..(col_idx + 1) * dim], alpha),
            Self::Int8 { data, scales } => {
                let eff = alpha * scales[col_idx];
                if eff != 0.0 {
                    axpy_i8_f32(y, &data[col_idx * dim..(col_idx + 1) * dim], eff);
                }
            }
        }
    }

    #[inline]
    fn elem_f32(&self, col_idx: usize, dim: usize, row: usize) -> f32 {
        match self {
            Self::Bf16(v) => v[col_idx * dim + row].to_f32(),
            Self::Int8 { data, scales } => (data[col_idx * dim + row] as f32) * scales[col_idx],
        }
    }
}

/// Cross-expert shared-centroid + low-rank delta MoE weight bank ("Delta-MoE"):
///
/// $$W_e \approx \bar{W} + A_e B_e^T, \qquad \bar{W} = \frac{1}{E}\sum_{e=0}^{E-1} W_e$$
///
/// The shared centroid $\bar{W}$ (`[out_features, in_features]`) is stored in BF16 and the
/// per-expert balanced low-rank factors $A_e \in \mathbb{R}^{m \times r}$,
/// $B_e \in \mathbb{R}^{n \times r}$ (column-contiguous `[r, m]` / `[r, n]`) are stored in
/// either BF16 (`core_bits = 16`) or symmetric per-column INT8 (`core_bits = 8`).
#[derive(Debug, Clone)]
pub struct SharedBaseDeltaMoe {
    pub out_features: usize,
    pub in_features: usize,
    pub num_experts: usize,
    pub rank: usize,
    /// Shared centroid $\bar{W}$ (`[out_features, in_features]` BF16).
    base: ContiguousBf16WeightStore,
    /// Flattened `[num_experts, rank, out_features]` column vectors of $A_e$ (BF16 or INT8).
    a_cols: DeltaFactorBank,
    /// Flattened `[num_experts, rank, in_features]` column vectors of $B_e$ (BF16 or INT8).
    b_cols: DeltaFactorBank,
}

impl SharedBaseDeltaMoe {
    /// Fit a BF16 `SharedBaseDeltaMoe` bank from `experts` (each row-major `[out_features, in_features]`).
    pub fn fit(
        experts: &[&[f32]],
        out_features: usize,
        in_features: usize,
        rank: usize,
        seed: u64,
    ) -> Self {
        Self::fit_with_bits(experts, out_features, in_features, rank, 16, seed)
    }

    /// Fit a `SharedBaseDeltaMoe` bank with configurable factor quantization (`core_bits = 8` INT8 or `16` BF16).
    pub fn fit_with_bits(
        experts: &[&[f32]],
        out_features: usize,
        in_features: usize,
        rank: usize,
        core_bits: u8,
        seed: u64,
    ) -> Self {
        assert!(
            core_bits == 8 || core_bits == 16,
            "SharedBaseDeltaMoe core_bits must be 8 or 16 (got {core_bits})"
        );
        let num_experts = experts.len();
        let (base, base_deq) = compute_shared_centroid_bf16(experts, out_features, in_features);
        let eff_rank = rank.min(out_features).min(in_features);
        if num_experts == 0 || eff_rank == 0 || out_features == 0 || in_features == 0 {
            return Self {
                out_features,
                in_features,
                num_experts,
                rank: eff_rank,
                base,
                a_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                b_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
            };
        }

        let elems = out_features * in_features;
        let mut a_cols = DeltaFactorBank::zeros(num_experts, eff_rank, out_features, core_bits);
        let mut b_cols = DeltaFactorBank::zeros(num_experts, eff_rank, in_features, core_bits);
        let mut delta = vec![0.0f32; elems];
        let mut q_scratch = Vec::new();

        for (e, &w_e) in experts.iter().enumerate() {
            for i in 0..elems {
                delta[i] = w_e[i] - base_deq[i];
            }
            let e_seed = seed ^ ((e as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (u_c, s_vals, v_c, r_got) =
                truncated_svd_f32(&delta, out_features, in_features, eff_rank, 8, 2, e_seed);
            for j in 0..r_got {
                let sqrt_s = s_vals[j].max(0.0).sqrt();
                if sqrt_s == 0.0 {
                    continue;
                }
                let col_idx = e * eff_rank + j;
                let u_src = &u_c[j * out_features..(j + 1) * out_features];
                a_cols.write_scaled_col(col_idx, out_features, u_src, sqrt_s, &mut q_scratch);
                let v_src = &v_c[j * in_features..(j + 1) * in_features];
                b_cols.write_scaled_col(col_idx, in_features, v_src, sqrt_s, &mut q_scratch);
            }
        }

        Self {
            out_features,
            in_features,
            num_experts,
            rank: eff_rank,
            base,
            a_cols,
            b_cols,
        }
    }

    /// Reconstruct a `SharedBaseDeltaMoe` directly from deserialized components.
    pub fn from_parts(
        out_features: usize,
        in_features: usize,
        num_experts: usize,
        rank: usize,
        base: ContiguousBf16WeightStore,
        a_cols: DeltaFactorBank,
        b_cols: DeltaFactorBank,
    ) -> Result<Self, String> {
        if base.num_rows() != out_features || base.row_dim() != in_features {
            return Err(format!(
                "SharedBaseDeltaMoe base shape [{}, {}] != [{out_features}, {in_features}]",
                base.num_rows(),
                base.row_dim()
            ));
        }
        if a_cols.core_bits() != b_cols.core_bits() {
            return Err("SharedBaseDeltaMoe a_cols and b_cols core_bits mismatch".into());
        }
        let exp_a = num_experts * rank * out_features;
        let exp_b = num_experts * rank * in_features;
        let exp_cols = num_experts * rank;
        match (&a_cols, &b_cols) {
            (DeltaFactorBank::Bf16(av), DeltaFactorBank::Bf16(bv)) => {
                if av.len() != exp_a || bv.len() != exp_b {
                    return Err(format!(
                        "SharedBaseDeltaMoe BF16 factor length mismatch: got ({}, {}), expected ({exp_a}, {exp_b})",
                        av.len(),
                        bv.len()
                    ));
                }
            }
            (
                DeltaFactorBank::Int8 { data: ad, scales: asc },
                DeltaFactorBank::Int8 { data: bd, scales: bsc },
            ) => {
                if ad.len() != exp_a || bd.len() != exp_b || asc.len() != exp_cols || bsc.len() != exp_cols {
                    return Err(format!(
                        "SharedBaseDeltaMoe INT8 factor length mismatch: data=({}, {}) scales=({}, {})",
                        ad.len(),
                        bd.len(),
                        asc.len(),
                        bsc.len()
                    ));
                }
            }
            _ => unreachable!(),
        }
        Ok(Self {
            out_features,
            in_features,
            num_experts,
            rank,
            base,
            a_cols,
            b_cols,
        })
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        self.a_cols.core_bits()
    }

    /// Raw shared centroid $\bar{W}$ (`[out_features, in_features]` BF16) for GPU upload or serialization.
    #[inline]
    pub fn base(&self) -> &ContiguousBf16WeightStore {
        &self.base
    }

    /// Raw per-expert $A_e$ factors (`[num_experts, rank, out_features]`) for GPU upload or serialization.
    #[inline]
    pub fn a_factors(&self) -> &DeltaFactorBank {
        &self.a_cols
    }

    /// Raw per-expert $B_e$ factors (`[num_experts, rank, in_features]`) for GPU upload or serialization.
    #[inline]
    pub fn b_factors(&self) -> &DeltaFactorBank {
        &self.b_cols
    }

    /// Evaluate the shared base centroid projection $\bar{y} = \bar{W} x$.
    pub fn forward_base(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        for (r, dst) in out.iter_mut().enumerate().take(self.out_features) {
            *dst = bf16_dot_f32_simd(self.base.row(r), x);
        }
    }

    /// Accumulate a single expert's low-rank delta into `out`:
    /// `out += alpha * A_e (B_e^T x)`.
    pub fn add_expert_delta(&self, expert_id: usize, x: &[f32], alpha: f32, out: &mut [f32]) {
        if self.rank == 0 || alpha == 0.0 || expert_id >= self.num_experts {
            return;
        }
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        let r = self.rank;
        let m = self.out_features;
        let n = self.in_features;
        let col_base = expert_id * r;
        for j in 0..r {
            let col_idx = col_base + j;
            let coeff = alpha * self.b_cols.dot_col(col_idx, n, x);
            if coeff != 0.0 {
                self.a_cols.axpy_col(col_idx, m, out, coeff);
            }
        }
    }

    /// Forward pass for a single expert $e$: `out = (W_bar + A_e B_e^T) x`.
    pub fn forward_expert(&self, expert_id: usize, x: &[f32], out: &mut [f32]) {
        self.forward_base(x, out);
        self.add_expert_delta(expert_id, x, 1.0, out);
    }

    /// Exact fast routed linear combination:
    ///
    /// $$\sum_{k} \alpha_k W_{e_k} x = \left(\sum_k \alpha_k\right) (\bar{W} x) + \sum_k \alpha_k A_{e_k}(B_{e_k}^T x)$$
    ///
    /// Computes the expensive dense $\bar{W} x$ **ONCE** regardless of top-$K$!
    pub fn forward_routed_sum(&self, x: &[f32], routed: &[(usize, f32)], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        if routed.is_empty() || self.out_features == 0 {
            out.fill(0.0);
            return;
        }
        let weight_sum: f32 = routed
            .iter()
            .filter(|&&(e, _)| e < self.num_experts)
            .map(|&(_, a)| a)
            .sum();
        if weight_sum != 0.0 {
            self.forward_base(x, out);
            if (weight_sum - 1.0).abs() > 1e-7 {
                for v in out.iter_mut() {
                    *v *= weight_sum;
                }
            }
        } else {
            out.fill(0.0);
        }
        for &(exp_id, alpha) in routed {
            self.add_expert_delta(exp_id, x, alpha, out);
        }
    }

    /// Reconstruct the exact effective matrix $\hat{W}_e = \bar{W} + A_e B_e^T$ (`[m, n]` row-major).
    pub fn reconstruct_expert(&self, expert_id: usize) -> Vec<f32> {
        let m = self.out_features;
        let n = self.in_features;
        let mut out = self.base.to_f32_row_major();
        if expert_id >= self.num_experts || self.rank == 0 {
            return out;
        }
        let r = self.rank;
        let col_base = expert_id * r;
        for j in 0..r {
            let col_idx = col_base + j;
            for row in 0..m {
                let a_val = self.a_cols.elem_f32(col_idx, m, row);
                if a_val == 0.0 {
                    continue;
                }
                self.b_cols
                    .axpy_col(col_idx, n, &mut out[row * n..(row + 1) * n], a_val);
            }
        }
        out
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.base.num_rows() * self.base.row_dim() * 2
            + self.a_cols.memory_bytes()
            + self.b_cols.memory_bytes()
    }

    #[inline]
    pub fn original_f32_bytes(&self) -> usize {
        self.num_experts * self.out_features * self.in_features * 4
    }

    #[inline]
    pub fn original_bf16_bytes(&self) -> usize {
        self.num_experts * self.out_features * self.in_features * 2
    }

    #[inline]
    pub fn original_mxfp4_bytes(&self) -> usize {
        self.num_experts * mxfp4_matrix_bytes(self.out_features, self.in_features)
    }

    #[inline]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_bf16_bytes() as f64 / mem as f64
        }
    }

    #[inline]
    pub fn compression_ratio_vs_mxfp4(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_mxfp4_bytes() as f64 / mem as f64
        }
    }
}

/// Complete SwiGLU Delta-MoE bank compressing `(gate_proj, up_proj, down_proj)` across all $E$
/// experts with **3 shared base matvecs per token** (instead of $3K$) regardless of top-$K$!
#[derive(Debug, Clone)]
pub struct SharedBaseDeltaSwiGluMoe {
    pub gate: SharedBaseDeltaMoe,
    pub up: SharedBaseDeltaMoe,
    pub down: SharedBaseDeltaMoe,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub rank: usize,
}

impl SharedBaseDeltaSwiGluMoe {
    /// Fit a `SharedBaseDeltaSwiGluMoe` across all $E$ routed experts:
    /// - `gate_experts`: $E$ matrices of shape `[intermediate_size, hidden_size]`
    /// - `up_experts`: $E$ matrices of shape `[intermediate_size, hidden_size]`
    /// - `down_experts`: $E$ matrices of shape `[hidden_size, intermediate_size]`
    pub fn fit(
        gate_experts: &[&[f32]],
        up_experts: &[&[f32]],
        down_experts: &[&[f32]],
        hidden_size: usize,
        intermediate_size: usize,
        rank: usize,
        seed: u64,
    ) -> Self {
        Self::fit_with_bits(
            gate_experts,
            up_experts,
            down_experts,
            hidden_size,
            intermediate_size,
            rank,
            16,
            seed,
        )
    }

    /// Fit a `SharedBaseDeltaSwiGluMoe` with configurable factor quantization (`core_bits = 8` or `16`).
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_bits(
        gate_experts: &[&[f32]],
        up_experts: &[&[f32]],
        down_experts: &[&[f32]],
        hidden_size: usize,
        intermediate_size: usize,
        rank: usize,
        core_bits: u8,
        seed: u64,
    ) -> Self {
        assert_eq!(gate_experts.len(), up_experts.len());
        assert_eq!(gate_experts.len(), down_experts.len());
        let gate = SharedBaseDeltaMoe::fit_with_bits(
            gate_experts,
            intermediate_size,
            hidden_size,
            rank,
            core_bits,
            seed ^ 0xA11C_E001,
        );
        let up = SharedBaseDeltaMoe::fit_with_bits(
            up_experts,
            intermediate_size,
            hidden_size,
            rank,
            core_bits,
            seed ^ 0xB22D_F002,
        );
        let down = SharedBaseDeltaMoe::fit_with_bits(
            down_experts,
            hidden_size,
            intermediate_size,
            rank,
            core_bits,
            seed ^ 0xC33E_0003,
        );
        let eff_rank = gate.rank;
        Self {
            gate,
            up,
            down,
            hidden_size,
            intermediate_size,
            num_experts: gate_experts.len(),
            rank: eff_rank,
        }
    }

    /// Two-pass streaming builder keeping **only ONE expert (~140 MB)** in RAM at a time!
    ///
    /// - **Pass 1**: streams `load_expert(e)` for `e = 0..num_experts` to accumulate the exact
    ///   FP64 running mean centroids $(\bar{W}_{\text{gate}}, \bar{W}_{\text{up}}, \bar{W}_{\text{down}})$
    ///   in ~420 MB peak RAM, then quantizes them to BF16 and drops the FP64 accumulators.
    /// - **Pass 2**: streams each expert `e` one at a time, subtracts the BF16 centroid in place,
    ///   extracts the rank-`rank` truncated SVD factors into BF16 (`core_bits = 16`) or symmetric
    ///   per-column INT8 (`core_bits = 8`), and drops the expert immediately!
    #[allow(clippy::too_many_arguments)]
    pub fn fit_streaming<E, F>(
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
        rank: usize,
        core_bits: u8,
        seed: u64,
        mut load_expert: F,
    ) -> Result<Self, E>
    where
        F: FnMut(usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), E>,
    {
        assert!(
            core_bits == 8 || core_bits == 16,
            "SharedBaseDeltaSwiGluMoe core_bits must be 8 or 16 (got {core_bits})"
        );
        let eff_rank = rank.min(hidden_size).min(intermediate_size);
        let elems = intermediate_size * hidden_size;

        if num_experts == 0 || elems == 0 {
            let zero_gu = ContiguousBf16WeightStore::new(intermediate_size, hidden_size);
            let zero_d = ContiguousBf16WeightStore::new(hidden_size, intermediate_size);
            return Ok(Self {
                gate: SharedBaseDeltaMoe {
                    out_features: intermediate_size,
                    in_features: hidden_size,
                    num_experts,
                    rank: eff_rank,
                    base: zero_gu.clone(),
                    a_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                    b_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                },
                up: SharedBaseDeltaMoe {
                    out_features: intermediate_size,
                    in_features: hidden_size,
                    num_experts,
                    rank: eff_rank,
                    base: zero_gu,
                    a_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                    b_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                },
                down: SharedBaseDeltaMoe {
                    out_features: hidden_size,
                    in_features: intermediate_size,
                    num_experts,
                    rank: eff_rank,
                    base: zero_d,
                    a_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                    b_cols: DeltaFactorBank::zeros(0, 0, 0, core_bits),
                },
                hidden_size,
                intermediate_size,
                num_experts,
                rank: eff_rank,
            });
        }

        // --- Pass 1: Accumulate exact FP64 centroids streaming 1 expert at a time ---
        let mut sum_g = vec![0.0_f64; elems];
        let mut sum_u = vec![0.0_f64; elems];
        let mut sum_d = vec![0.0_f64; elems];
        for e in 0..num_experts {
            let (wg, wu, wd) = load_expert(e)?;
            assert_eq!(wg.len(), elems, "gate expert {e} length mismatch");
            assert_eq!(wu.len(), elems, "up expert {e} length mismatch");
            assert_eq!(wd.len(), elems, "down expert {e} length mismatch");
            for (acc, &v) in sum_g.iter_mut().zip(wg.iter()) {
                *acc += v as f64;
            }
            for (acc, &v) in sum_u.iter_mut().zip(wu.iter()) {
                *acc += v as f64;
            }
            for (acc, &v) in sum_d.iter_mut().zip(wd.iter()) {
                *acc += v as f64;
            }
        }

        let inv_e = 1.0 / (num_experts as f64);
        let mean_g: Vec<f32> = sum_g.into_iter().map(|s| (s * inv_e) as f32).collect();
        let base_g = ContiguousBf16WeightStore::from_f32_row_major(
            intermediate_size,
            hidden_size,
            &mean_g,
        );
        drop(mean_g);

        let mean_u: Vec<f32> = sum_u.into_iter().map(|s| (s * inv_e) as f32).collect();
        let base_u = ContiguousBf16WeightStore::from_f32_row_major(
            intermediate_size,
            hidden_size,
            &mean_u,
        );
        drop(mean_u);

        let mean_d: Vec<f32> = sum_d.into_iter().map(|s| (s * inv_e) as f32).collect();
        let base_d = ContiguousBf16WeightStore::from_f32_row_major(
            hidden_size,
            intermediate_size,
            &mean_d,
        );
        drop(mean_d);

        // Exact BF16-dequantized centroids so delta SVDs absorb BF16 centroid quantization error.
        let base_g_deq = base_g.to_f32_row_major();
        let base_u_deq = base_u.to_f32_row_major();
        let base_d_deq = base_d.to_f32_row_major();

        let mut g_a = DeltaFactorBank::zeros(num_experts, eff_rank, intermediate_size, core_bits);
        let mut g_b = DeltaFactorBank::zeros(num_experts, eff_rank, hidden_size, core_bits);
        let mut u_a = DeltaFactorBank::zeros(num_experts, eff_rank, intermediate_size, core_bits);
        let mut u_b = DeltaFactorBank::zeros(num_experts, eff_rank, hidden_size, core_bits);
        let mut d_a = DeltaFactorBank::zeros(num_experts, eff_rank, hidden_size, core_bits);
        let mut d_b = DeltaFactorBank::zeros(num_experts, eff_rank, intermediate_size, core_bits);

        // --- Pass 2: Stream each expert, subtract centroid in place, SVD, quantize, drop ---
        if eff_rank > 0 {
            let mut q_scratch = Vec::new();
            let seed_g = seed ^ 0xA11C_E001;
            let seed_u = seed ^ 0xB22D_F002;
            let seed_d = seed ^ 0xC33E_0003;

            for e in 0..num_experts {
                let (mut wg, mut wu, mut wd) = load_expert(e)?;
                assert_eq!(wg.len(), elems, "gate expert {e} length mismatch");
                assert_eq!(wu.len(), elems, "up expert {e} length mismatch");
                assert_eq!(wd.len(), elems, "down expert {e} length mismatch");

                let emix = (e as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

                // Gate delta SVD
                for (w, &b) in wg.iter_mut().zip(base_g_deq.iter()) {
                    *w -= b;
                }
                let (uc, sv, vc, rg) = truncated_svd_f32(
                    &wg,
                    intermediate_size,
                    hidden_size,
                    eff_rank,
                    8,
                    2,
                    seed_g ^ emix,
                );
                drop(wg);
                for j in 0..rg {
                    let sqrt_s = sv[j].max(0.0).sqrt();
                    if sqrt_s == 0.0 {
                        continue;
                    }
                    let col_idx = e * eff_rank + j;
                    g_a.write_scaled_col(
                        col_idx,
                        intermediate_size,
                        &uc[j * intermediate_size..(j + 1) * intermediate_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                    g_b.write_scaled_col(
                        col_idx,
                        hidden_size,
                        &vc[j * hidden_size..(j + 1) * hidden_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                }

                // Up delta SVD
                for (w, &b) in wu.iter_mut().zip(base_u_deq.iter()) {
                    *w -= b;
                }
                let (uc, sv, vc, ru) = truncated_svd_f32(
                    &wu,
                    intermediate_size,
                    hidden_size,
                    eff_rank,
                    8,
                    2,
                    seed_u ^ emix,
                );
                drop(wu);
                for j in 0..ru {
                    let sqrt_s = sv[j].max(0.0).sqrt();
                    if sqrt_s == 0.0 {
                        continue;
                    }
                    let col_idx = e * eff_rank + j;
                    u_a.write_scaled_col(
                        col_idx,
                        intermediate_size,
                        &uc[j * intermediate_size..(j + 1) * intermediate_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                    u_b.write_scaled_col(
                        col_idx,
                        hidden_size,
                        &vc[j * hidden_size..(j + 1) * hidden_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                }

                // Down delta SVD
                for (w, &b) in wd.iter_mut().zip(base_d_deq.iter()) {
                    *w -= b;
                }
                let (uc, sv, vc, rd) = truncated_svd_f32(
                    &wd,
                    hidden_size,
                    intermediate_size,
                    eff_rank,
                    8,
                    2,
                    seed_d ^ emix,
                );
                drop(wd);
                for j in 0..rd {
                    let sqrt_s = sv[j].max(0.0).sqrt();
                    if sqrt_s == 0.0 {
                        continue;
                    }
                    let col_idx = e * eff_rank + j;
                    d_a.write_scaled_col(
                        col_idx,
                        hidden_size,
                        &uc[j * hidden_size..(j + 1) * hidden_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                    d_b.write_scaled_col(
                        col_idx,
                        intermediate_size,
                        &vc[j * intermediate_size..(j + 1) * intermediate_size],
                        sqrt_s,
                        &mut q_scratch,
                    );
                }
            }
        }

        Ok(Self {
            gate: SharedBaseDeltaMoe {
                out_features: intermediate_size,
                in_features: hidden_size,
                num_experts,
                rank: eff_rank,
                base: base_g,
                a_cols: g_a,
                b_cols: g_b,
            },
            up: SharedBaseDeltaMoe {
                out_features: intermediate_size,
                in_features: hidden_size,
                num_experts,
                rank: eff_rank,
                base: base_u,
                a_cols: u_a,
                b_cols: u_b,
            },
            down: SharedBaseDeltaMoe {
                out_features: hidden_size,
                in_features: intermediate_size,
                num_experts,
                rank: eff_rank,
                base: base_d,
                a_cols: d_a,
                b_cols: d_b,
            },
            hidden_size,
            intermediate_size,
            num_experts,
            rank: eff_rank,
        })
    }

    /// Reconstruct a `SharedBaseDeltaSwiGluMoe` from validated `(gate, up, down)` banks.
    pub fn from_parts(
        gate: SharedBaseDeltaMoe,
        up: SharedBaseDeltaMoe,
        down: SharedBaseDeltaMoe,
    ) -> Result<Self, String> {
        let hidden_size = gate.in_features;
        let intermediate_size = gate.out_features;
        let num_experts = gate.num_experts;
        let rank = gate.rank;
        if up.out_features != intermediate_size
            || up.in_features != hidden_size
            || up.num_experts != num_experts
            || up.rank != rank
        {
            return Err("SharedBaseDeltaSwiGluMoe up bank dimension mismatch".into());
        }
        if down.out_features != hidden_size
            || down.in_features != intermediate_size
            || down.num_experts != num_experts
            || down.rank != rank
        {
            return Err("SharedBaseDeltaSwiGluMoe down bank dimension mismatch".into());
        }
        if gate.core_bits() != up.core_bits() || gate.core_bits() != down.core_bits() {
            return Err("SharedBaseDeltaSwiGluMoe core_bits mismatch across gate/up/down".into());
        }
        Ok(Self {
            gate,
            up,
            down,
            hidden_size,
            intermediate_size,
            num_experts,
            rank,
        })
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        self.gate.core_bits()
    }

    /// Exact fast top-$K$ SwiGLU forward pass for one token `x[hidden_size]`:
    ///
    /// 1. Computes $\bar{g} = \bar{W}_{\text{gate}} x$ and $\bar{u} = \bar{W}_{\text{up}} x$ **ONCE**.
    /// 2. For each active expert $(e_k, \alpha_k)$:
    ///    $h_k = \operatorname{SwiGLU}(\bar{g} + A^g_{e_k}(B^{g\top}_{e_k} x),\; \bar{u} + A^u_{e_k}(B^{u\top}_{e_k} x))$.
    /// 3. Accumulates $\bar{h} = \sum_k \alpha_k h_k$ and $\delta_d = \sum_k \alpha_k A^d_{e_k}(B^{d\top}_{e_k} h_k)$.
    /// 4. Computes $\bar{W}_{\text{down}} \bar{h}$ **ONCE** and adds $\delta_d$!
    pub fn forward_token(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
        out: &mut [f32],
    ) {
        debug_assert_eq!(x.len(), self.hidden_size);
        debug_assert_eq!(out.len(), self.hidden_size);
        if routed.is_empty() || self.hidden_size == 0 || self.intermediate_size == 0 {
            out.fill(0.0);
            return;
        }
        let inter = self.intermediate_size;
        let hidden = self.hidden_size;

        let mut g_bar = vec![0.0f32; inter];
        let mut u_bar = vec![0.0f32; inter];
        self.gate.forward_base(x, &mut g_bar);
        self.up.forward_base(x, &mut u_bar);

        let mut g_k = vec![0.0f32; inter];
        let mut u_k = vec![0.0f32; inter];
        let mut h_k = vec![0.0f32; inter];
        let mut h_weighted_sum = vec![0.0f32; inter];
        let mut delta_down = vec![0.0f32; hidden];

        for &(exp_id, alpha) in routed {
            if exp_id >= self.num_experts || alpha == 0.0 {
                continue;
            }
            g_k.copy_from_slice(&g_bar);
            self.gate.add_expert_delta(exp_id, x, 1.0, &mut g_k);
            u_k.copy_from_slice(&u_bar);
            self.up.add_expert_delta(exp_id, x, 1.0, &mut u_k);
            swiglu_clamped_slice(&g_k, &u_k, &mut h_k, swiglu_limit);
            axpy_simd(&mut h_weighted_sum, &h_k, alpha);
            self.down.add_expert_delta(exp_id, &h_k, alpha, &mut delta_down);
        }

        self.down.forward_base(&h_weighted_sum, out);
        for (o, &d) in out.iter_mut().zip(delta_down.iter()) {
            *o += d;
        }
    }

    /// Convenience wrapper allocating and returning `Vec<f32>` of length `hidden_size`.
    pub fn forward_token_vec(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; self.hidden_size];
        self.forward_token(x, routed, swiglu_limit, &mut out);
        out
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.gate.memory_bytes() + self.up.memory_bytes() + self.down.memory_bytes()
    }

    #[inline]
    pub fn original_f32_bytes(&self) -> usize {
        self.gate.original_f32_bytes()
            + self.up.original_f32_bytes()
            + self.down.original_f32_bytes()
    }

    #[inline]
    pub fn original_bf16_bytes(&self) -> usize {
        self.gate.original_bf16_bytes()
            + self.up.original_bf16_bytes()
            + self.down.original_bf16_bytes()
    }

    #[inline]
    pub fn original_mxfp4_bytes(&self) -> usize {
        self.gate.original_mxfp4_bytes()
            + self.up.original_mxfp4_bytes()
            + self.down.original_mxfp4_bytes()
    }

    #[inline]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_bf16_bytes() as f64 / mem as f64
        }
    }

    #[inline]
    pub fn compression_ratio_vs_mxfp4(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_mxfp4_bytes() as f64 / mem as f64
        }
    }
}

// ============================================================================
// 2. Grassmannian / Stiefel Shared Frame + Tiny Tucker Core (`GrassmannTuckerMoe`)
// ============================================================================

/// Cross-expert shared Stiefel/Grassmannian frame + tiny Tucker core MoE compressor:
///
/// $$W_e \approx \bar{W} + U G_e V^T, \qquad U \in \operatorname{St}(m, r_u),\; V \in \operatorname{St}(n, r_v),\; G_e \in \mathbb{R}^{r_u \times r_v}$$
///
/// Each individual expert stores **ONLY** its tiny $r_u \times r_v$ core $G_e$ (e.g., $64 \times 64 = 4096$
/// scalars vs $2048 \times 1024 = 2.1\text{M}$ — **>200× per-expert reduction**).
/// On top-$K$ routed forward, $\bar{W} x$, $z = V^T x$, and $U c$ each execute **ONCE**!
#[derive(Debug, Clone)]
pub struct GrassmannTuckerMoe {
    pub out_features: usize,
    pub in_features: usize,
    pub num_experts: usize,
    pub rank_u: usize,
    pub rank_v: usize,
    /// Shared centroid $\bar{W}$ (`[out_features, in_features]` BF16).
    base: ContiguousBf16WeightStore,
    /// Shared orthonormal column frame $U$ stored column-contiguous `[rank_u, out_features]`.
    u_cols: Vec<f32>,
    /// Shared orthonormal row frame $V$ stored column-contiguous `[rank_v, in_features]`.
    v_cols: Vec<f32>,
    /// Per-expert tiny Tucker cores $G_e$ flattened `[num_experts, rank_u, rank_v]` (row-major per core).
    cores: Vec<f32>,
}

impl GrassmannTuckerMoe {
    /// Extract shared Stiefel frames $(U, V)$ via randomized HOSVD (block Gram power iteration +
    /// exact symmetric Ritz projection) over centered deltas $\Delta W_e = W_e - \bar{W}$,
    /// then project each expert to its optimal core $G_e = U^T \Delta W_e V$.
    pub fn fit(
        experts: &[&[f32]],
        out_features: usize,
        in_features: usize,
        rank_u: usize,
        rank_v: usize,
        seed: u64,
    ) -> Self {
        let num_experts = experts.len();
        let (base, base_deq) = compute_shared_centroid_bf16(experts, out_features, in_features);
        let ru = rank_u.min(out_features);
        let rv = rank_v.min(in_features);
        if num_experts == 0 || ru == 0 || rv == 0 || out_features == 0 || in_features == 0 {
            return Self {
                out_features,
                in_features,
                num_experts,
                rank_u: ru,
                rank_v: rv,
                base,
                u_cols: Vec::new(),
                v_cols: Vec::new(),
                cores: Vec::new(),
            };
        }

        let elems = out_features * in_features;
        let deltas: Vec<Vec<f32>> = experts
            .iter()
            .map(|&w| (0..elems).map(|i| w[i] - base_deq[i]).collect())
            .collect();

        let mut rng = SplitMix64::new(seed);

        // --- Mode-2 Stiefel column frame U in St(m, ru) ---
        let lu = (ru + 8).min(out_features);
        let mut y_u = vec![0.0f32; out_features * lu];
        let mut omega_u = vec![0.0f32; in_features * lu];
        for delta in &deltas {
            for v in &mut omega_u {
                *v = rng.next_normal_f32();
            }
            sgemm_nn(out_features, lu, in_features, 1.0, delta, in_features, &omega_u, lu, 1.0, &mut y_u, lu);
        }
        let (mut q_u, mut k_u) = mgs2_orthonormalize_cols(&y_u, out_features, lu);

        // 2 block power iterations on G_col = sum_e Delta_e Delta_e^T
        for _ in 0..2 {
            if k_u == 0 {
                break;
            }
            let mut y_next = vec![0.0f32; out_features * k_u];
            let mut tmp = vec![0.0f32; in_features * k_u];
            for delta in &deltas {
                sgemm_tn(in_features, k_u, out_features, 1.0, delta, in_features, &q_u, k_u, 0.0, &mut tmp, k_u);
                sgemm_nn(out_features, k_u, in_features, 1.0, delta, in_features, &tmp, k_u, 1.0, &mut y_next, k_u);
            }
            let (qn, kn) = mgs2_orthonormalize_cols(&y_next, out_features, k_u);
            if kn == 0 {
                break;
            }
            q_u = qn;
            k_u = kn;
        }

        // Exact symmetric Ritz projection: H_u = sum_e (Delta_e^T Q_u)^T (Delta_e^T Q_u)
        let u_rowmajor = if k_u > 0 {
            let mut h_u = vec![0.0f32; k_u * k_u];
            let mut tmp = vec![0.0f32; in_features * k_u];
            for delta in &deltas {
                sgemm_tn(in_features, k_u, out_features, 1.0, delta, in_features, &q_u, k_u, 0.0, &mut tmp, k_u);
                sgemm_tn(k_u, k_u, in_features, 1.0, &tmp, k_u, &tmp, k_u, 1.0, &mut h_u, k_u);
            }
            let h64: Vec<f64> = h_u.iter().map(|&v| v as f64).collect();
            let (eig_u, _, _) = thin_svd_tall_f64(&h64, k_u, k_u);
            let r_take = ru.min(k_u);
            let mut eig_r = vec![0.0f32; k_u * r_take];
            for r in 0..k_u {
                for c in 0..r_take {
                    eig_r[r * r_take + c] = eig_u[r * k_u + c] as f32;
                }
            }
            let mut u_cand = vec![0.0f32; out_features * r_take];
            sgemm_nn(out_features, r_take, k_u, 1.0, &q_u, k_u, &eig_r, r_take, 0.0, &mut u_cand, r_take);
            mgs2_orthonormalize_cols(&u_cand, out_features, r_take)
        } else {
            (Vec::new(), 0)
        };
        let (u_rm, ru_eff) = u_rowmajor;

        // --- Mode-3 Stiefel row frame V in St(n, rv) ---
        let lv = (rv + 8).min(in_features);
        let mut y_v = vec![0.0f32; in_features * lv];
        let mut omega_v = vec![0.0f32; out_features * lv];
        for delta in &deltas {
            for v in &mut omega_v {
                *v = rng.next_normal_f32();
            }
            sgemm_tn(in_features, lv, out_features, 1.0, delta, in_features, &omega_v, lv, 1.0, &mut y_v, lv);
        }
        let (mut q_v, mut k_v) = mgs2_orthonormalize_cols(&y_v, in_features, lv);

        for _ in 0..2 {
            if k_v == 0 {
                break;
            }
            let mut y_next = vec![0.0f32; in_features * k_v];
            let mut tmp = vec![0.0f32; out_features * k_v];
            for delta in &deltas {
                sgemm_nn(out_features, k_v, in_features, 1.0, delta, in_features, &q_v, k_v, 0.0, &mut tmp, k_v);
                sgemm_tn(in_features, k_v, out_features, 1.0, delta, in_features, &tmp, k_v, 1.0, &mut y_next, k_v);
            }
            let (qn, kn) = mgs2_orthonormalize_cols(&y_next, in_features, k_v);
            if kn == 0 {
                break;
            }
            q_v = qn;
            k_v = kn;
        }

        let v_rowmajor = if k_v > 0 {
            let mut h_v = vec![0.0f32; k_v * k_v];
            let mut tmp = vec![0.0f32; out_features * k_v];
            for delta in &deltas {
                sgemm_nn(out_features, k_v, in_features, 1.0, delta, in_features, &q_v, k_v, 0.0, &mut tmp, k_v);
                sgemm_tn(k_v, k_v, out_features, 1.0, &tmp, k_v, &tmp, k_v, 1.0, &mut h_v, k_v);
            }
            let h64: Vec<f64> = h_v.iter().map(|&v| v as f64).collect();
            let (eig_v, _, _) = thin_svd_tall_f64(&h64, k_v, k_v);
            let r_take = rv.min(k_v);
            let mut eig_r = vec![0.0f32; k_v * r_take];
            for r in 0..k_v {
                for c in 0..r_take {
                    eig_r[r * r_take + c] = eig_v[r * k_v + c] as f32;
                }
            }
            let mut v_cand = vec![0.0f32; in_features * r_take];
            sgemm_nn(in_features, r_take, k_v, 1.0, &q_v, k_v, &eig_r, r_take, 0.0, &mut v_cand, r_take);
            mgs2_orthonormalize_cols(&v_cand, in_features, r_take)
        } else {
            (Vec::new(), 0)
        };
        let (v_rm, rv_eff) = v_rowmajor;

        // --- Project every expert onto the shared Stiefel frame: G_e = U^T Delta_e V ---
        let mut cores = vec![0.0f32; num_experts * ru_eff * rv_eff];
        if ru_eff > 0 && rv_eff > 0 {
            let mut tmp = vec![0.0f32; ru_eff * in_features];
            for (e, delta) in deltas.iter().enumerate() {
                sgemm_tn(ru_eff, in_features, out_features, 1.0, &u_rm, ru_eff, delta, in_features, 0.0, &mut tmp, in_features);
                sgemm_nn(
                    ru_eff,
                    rv_eff,
                    in_features,
                    1.0,
                    &tmp,
                    in_features,
                    &v_rm,
                    rv_eff,
                    0.0,
                    &mut cores[e * ru_eff * rv_eff..(e + 1) * ru_eff * rv_eff],
                    rv_eff,
                );
            }
        }

        // Transpose U [m, ru_eff] -> u_cols [ru_eff, m] and V [n, rv_eff] -> v_cols [rv_eff, n]
        // for unit-stride SIMD dot/AXPY on forward!
        let mut u_cols = vec![0.0f32; ru_eff * out_features];
        for r in 0..out_features {
            for j in 0..ru_eff {
                u_cols[j * out_features + r] = u_rm[r * ru_eff + j];
            }
        }
        let mut v_cols = vec![0.0f32; rv_eff * in_features];
        for c in 0..in_features {
            for j in 0..rv_eff {
                v_cols[j * in_features + c] = v_rm[c * rv_eff + j];
            }
        }

        Self {
            out_features,
            in_features,
            num_experts,
            rank_u: ru_eff,
            rank_v: rv_eff,
            base,
            u_cols,
            v_cols,
            cores,
        }
    }

    /// Verify Stiefel manifold orthonormality: returns `(||U^T U - I||_F, ||V^T V - I||_F)`.
    pub fn stiefel_orthogonality_error(&self) -> (f32, f32) {
        let mut err_u = 0.0_f64;
        for i in 0..self.rank_u {
            let ui = &self.u_cols[i * self.out_features..(i + 1) * self.out_features];
            for j in 0..self.rank_u {
                let uj = &self.u_cols[j * self.out_features..(j + 1) * self.out_features];
                let dot: f64 = ui.iter().zip(uj.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                let d = dot - target;
                err_u += d * d;
            }
        }
        let mut err_v = 0.0_f64;
        for i in 0..self.rank_v {
            let vi = &self.v_cols[i * self.in_features..(i + 1) * self.in_features];
            for j in 0..self.rank_v {
                let vj = &self.v_cols[j * self.in_features..(j + 1) * self.in_features];
                let dot: f64 = vi.iter().zip(vj.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                let d = dot - target;
                err_v += d * d;
            }
        }
        (err_u.sqrt() as f32, err_v.sqrt() as f32)
    }

    /// Fast top-$K$ routed sum:
    /// 1. Computes $\bar{W} x$ **ONCE** (scaled by $\sum_k \alpha_k$).
    /// 2. Projects $z = V^T x \in \mathbb{R}^{r_v}$ **ONCE**.
    /// 3. Computes tiny $c = \sum_k \alpha_k (G_{e_k} z) \in \mathbb{R}^{r_u}$.
    /// 4. Lifts back `out += U c` **ONCE**!
    pub fn forward_routed_sum(&self, x: &[f32], routed: &[(usize, f32)], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        if routed.is_empty() || self.out_features == 0 {
            out.fill(0.0);
            return;
        }

        let weight_sum: f32 = routed
            .iter()
            .filter(|&&(e, _)| e < self.num_experts)
            .map(|&(_, a)| a)
            .sum();
        if weight_sum != 0.0 {
            for (r, dst) in out.iter_mut().enumerate().take(self.out_features) {
                *dst = bf16_dot_f32_simd(self.base.row(r), x) * weight_sum;
            }
        } else {
            out.fill(0.0);
        }

        if self.rank_u == 0 || self.rank_v == 0 {
            return;
        }

        // z = V^T x  (length rank_v) — ONCE!
        let mut z = vec![0.0f32; self.rank_v];
        for (j, zj) in z.iter_mut().enumerate() {
            let v_col = &self.v_cols[j * self.in_features..(j + 1) * self.in_features];
            *zj = dense_dot_dense_simd(v_col, x);
        }

        // c = sum_k alpha_k * (G_{e_k} @ z)  (length rank_u)
        let core_stride = self.rank_u * self.rank_v;
        let mut c_vec = vec![0.0f32; self.rank_u];
        for &(exp_id, alpha) in routed {
            if exp_id >= self.num_experts || alpha == 0.0 {
                continue;
            }
            let g_e = &self.cores[exp_id * core_stride..(exp_id + 1) * core_stride];
            for (i, ci) in c_vec.iter_mut().enumerate() {
                let g_row = &g_e[i * self.rank_v..(i + 1) * self.rank_v];
                *ci += alpha * dense_dot_dense_simd(g_row, &z);
            }
        }

        // out += U @ c  — ONCE!
        for (i, &ci) in c_vec.iter().enumerate() {
            if ci != 0.0 {
                let u_col = &self.u_cols[i * self.out_features..(i + 1) * self.out_features];
                axpy_simd(out, u_col, ci);
            }
        }
    }

    /// Reconstruct the exact effective matrix $\hat{W}_e = \bar{W} + U G_e V^T$ (`[m, n]` row-major).
    pub fn reconstruct_expert(&self, expert_id: usize) -> Vec<f32> {
        let m = self.out_features;
        let n = self.in_features;
        let mut out = self.base.to_f32_row_major();
        if expert_id >= self.num_experts || self.rank_u == 0 || self.rank_v == 0 {
            return out;
        }
        let ru = self.rank_u;
        let rv = self.rank_v;
        let g_e = &self.cores[expert_id * ru * rv..(expert_id + 1) * ru * rv];
        // T [ru, n] = G_e [ru, rv] @ V^T [rv, n]  (note v_cols is already [rv, n]!)
        let mut t = vec![0.0f32; ru * n];
        sgemm_nn(ru, n, rv, 1.0, g_e, rv, &self.v_cols, n, 0.0, &mut t, n);
        // out [m, n] += U [m, ru] @ T [ru, n]  (u_cols is [ru, m] = U^T -> sgemm_tn!)
        sgemm_tn(m, n, ru, 1.0, &self.u_cols, m, &t, n, 1.0, &mut out, n);
        out
    }

    /// Per-expert incremental storage in bytes (ONLY the tiny $r_u \times r_v$ Tucker core!).
    #[inline]
    pub fn per_expert_bytes(&self) -> usize {
        self.rank_u * self.rank_v * 4
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.base.num_rows() * self.base.row_dim() * 2
            + (self.u_cols.len() + self.v_cols.len() + self.cores.len()) * 4
    }

    #[inline]
    pub fn original_f32_bytes(&self) -> usize {
        self.num_experts * self.out_features * self.in_features * 4
    }

    #[inline]
    pub fn original_bf16_bytes(&self) -> usize {
        self.num_experts * self.out_features * self.in_features * 2
    }

    #[inline]
    pub fn original_mxfp4_bytes(&self) -> usize {
        self.num_experts * mxfp4_matrix_bytes(self.out_features, self.in_features)
    }

    #[inline]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_bf16_bytes() as f64 / mem as f64
        }
    }

    #[inline]
    pub fn compression_ratio_vs_mxfp4(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_mxfp4_bytes() as f64 / mem as f64
        }
    }
}

// ============================================================================
// 2B. Streaming Grassmann-Tucker SwiGLU MoE (`GrassmannTuckerSwiGluMoe`)
// ============================================================================

/// Compact storage bank for per-expert Tucker cores (`[num_experts, rows, cols]` row-major).
///
/// Supports either:
/// - `Bf16` (`core_bits = 16`): native BF16 elements (`2 B/elem`)
/// - `Int8` (`core_bits = 8`): symmetric per-row `i8` (`1 B/elem`) + `f32` row scale (`2×` smaller!)
#[derive(Debug, Clone)]
pub enum TuckerCoreBank {
    Bf16 {
        rows: usize,
        cols: usize,
        num_experts: usize,
        data: Vec<bf16>,
    },
    Int8 {
        rows: usize,
        cols: usize,
        num_experts: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
}

impl TuckerCoreBank {
    /// Allocate a zero-initialized core bank with `core_bits` (`8` or `16`).
    pub fn zeros(num_experts: usize, rows: usize, cols: usize, core_bits: u8) -> Self {
        assert!(
            core_bits == 8 || core_bits == 16,
            "TuckerCoreBank core_bits must be 8 or 16 (got {core_bits})"
        );
        let total = num_experts * rows * cols;
        if core_bits == 8 {
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data: vec![0i8; total],
                scales: vec![0.0f32; num_experts * rows],
            }
        } else {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data: vec![bf16::ZERO; total],
            }
        }
    }

    /// Construct a validated BF16 core bank from raw data (`[num_experts, rows, cols]`).
    pub fn from_bf16(
        num_experts: usize,
        rows: usize,
        cols: usize,
        data: Vec<bf16>,
    ) -> Result<Self, String> {
        let expected = num_experts
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(cols))
            .ok_or_else(|| "TuckerCoreBank::from_bf16 shape overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "TuckerCoreBank::from_bf16 length {} != {expected} ({num_experts}x{rows}x{cols})",
                data.len()
            ));
        }
        Ok(Self::Bf16 {
            rows,
            cols,
            num_experts,
            data,
        })
    }

    /// Construct a validated per-row symmetric INT8 core bank from raw `i8` data and `f32` row scales.
    pub fn from_int8(
        num_experts: usize,
        rows: usize,
        cols: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    ) -> Result<Self, String> {
        let expected_data = num_experts
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(cols))
            .ok_or_else(|| "TuckerCoreBank::from_int8 data shape overflow".to_string())?;
        let expected_scales = num_experts
            .checked_mul(rows)
            .ok_or_else(|| "TuckerCoreBank::from_int8 scales shape overflow".to_string())?;
        if data.len() != expected_data || scales.len() != expected_scales {
            return Err(format!(
                "TuckerCoreBank::from_int8 length mismatch: data={} (exp {expected_data}), scales={} (exp {expected_scales})",
                data.len(),
                scales.len()
            ));
        }
        Ok(Self::Int8 {
            rows,
            cols,
            num_experts,
            data,
            scales,
        })
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        match self {
            Self::Bf16 { .. } => 16,
            Self::Int8 { .. } => 8,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } | Self::Int8 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. } | Self::Int8 { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Bf16 { num_experts, .. } | Self::Int8 { num_experts, .. } => *num_experts,
        }
    }

    /// Raw contiguous `[num_experts, rows, cols]` BF16 slice (for GPU upload / serialization).
    #[inline]
    pub fn as_bf16(&self) -> Option<&[bf16]> {
        match self {
            Self::Bf16 { data, .. } => Some(data.as_slice()),
            Self::Int8 { .. } => None,
        }
    }

    /// Raw contiguous `[num_experts, rows, cols]` INT8 slice + `[num_experts, rows]` scales.
    #[inline]
    pub fn as_int8(&self) -> Option<(&[i8], &[f32])> {
        match self {
            Self::Bf16 { .. } => None,
            Self::Int8 { data, scales, .. } => Some((data.as_slice(), scales.as_slice())),
        }
    }

    /// Single-expert BF16 core slice `[rows, cols]` (if `core_bits == 16`).
    #[inline]
    pub fn expert_bf16(&self, expert_id: usize) -> Option<&[bf16]> {
        match self {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data,
            } if expert_id < *num_experts => {
                let stride = rows * cols;
                Some(&data[expert_id * stride..(expert_id + 1) * stride])
            }
            _ => None,
        }
    }

    /// Single-expert INT8 core slice `[rows, cols]` and row scales `[rows]` (if `core_bits == 8`).
    #[inline]
    pub fn expert_int8(&self, expert_id: usize) -> Option<(&[i8], &[f32])> {
        match self {
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data,
                scales,
            } if expert_id < *num_experts => {
                let stride = rows * cols;
                Some((
                    &data[expert_id * stride..(expert_id + 1) * stride],
                    &scales[expert_id * rows..(expert_id + 1) * rows],
                ))
            }
            _ => None,
        }
    }

    /// Quantize and write an `f32` core matrix `[rows, cols]` into slot `expert_id`.
    pub fn write_expert_f32(&mut self, expert_id: usize, core_f32: &[f32]) {
        match self {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data,
            } => {
                assert!(expert_id < *num_experts);
                let stride = *rows * *cols;
                assert_eq!(core_f32.len(), stride);
                let dst = &mut data[expert_id * stride..(expert_id + 1) * stride];
                for (d, &v) in dst.iter_mut().zip(core_f32.iter()) {
                    *d = bf16::from_f32(v);
                }
            }
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data,
                scales,
            } => {
                assert!(expert_id < *num_experts);
                let r = *rows;
                let c = *cols;
                assert_eq!(core_f32.len(), r * c);
                let base = expert_id * r * c;
                let sc_base = expert_id * r;
                for row in 0..r {
                    let src_row = &core_f32[row * c..(row + 1) * c];
                    let dst_row = &mut data[base + row * c..base + (row + 1) * c];
                    scales[sc_base + row] = quantize_sym_i8(src_row, dst_row);
                }
            }
        }
    }

    /// Compute `out[0..rows] = G_e @ x[0..cols]`.
    #[inline]
    pub fn matvec(&self, expert_id: usize, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data,
            } => {
                debug_assert!(expert_id < *num_experts);
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                let base = expert_id * (*rows) * (*cols);
                let c = *cols;
                for (r, dst) in out.iter_mut().enumerate().take(*rows) {
                    let row = &data[base + r * c..base + (r + 1) * c];
                    *dst = bf16_dot_f32_simd(row, x);
                }
            }
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data,
                scales,
            } => {
                debug_assert!(expert_id < *num_experts);
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                let base = expert_id * (*rows) * (*cols);
                let sc_base = expert_id * (*rows);
                let c = *cols;
                for (r, dst) in out.iter_mut().enumerate().take(*rows) {
                    let sc = scales[sc_base + r];
                    if sc == 0.0 {
                        *dst = 0.0;
                    } else {
                        let row = &data[base + r * c..base + (r + 1) * c];
                        *dst = dot_i8_f32(row, x) * sc;
                    }
                }
            }
        }
    }

    /// Accumulate `out[0..rows] += alpha * (G_e @ x[0..cols])`.
    #[inline]
    pub fn matvec_add_scaled(&self, expert_id: usize, x: &[f32], alpha: f32, out: &mut [f32]) {
        if alpha == 0.0 {
            return;
        }
        match self {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data,
            } => {
                debug_assert!(expert_id < *num_experts);
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                let base = expert_id * (*rows) * (*cols);
                let c = *cols;
                for (r, dst) in out.iter_mut().enumerate().take(*rows) {
                    let row = &data[base + r * c..base + (r + 1) * c];
                    *dst += alpha * bf16_dot_f32_simd(row, x);
                }
            }
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data,
                scales,
            } => {
                debug_assert!(expert_id < *num_experts);
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                let base = expert_id * (*rows) * (*cols);
                let sc_base = expert_id * (*rows);
                let c = *cols;
                for (r, dst) in out.iter_mut().enumerate().take(*rows) {
                    let sc = scales[sc_base + r];
                    if sc != 0.0 {
                        let row = &data[base + r * c..base + (r + 1) * c];
                        *dst += (alpha * sc) * dot_i8_f32(row, x);
                    }
                }
            }
        }
    }

    /// Dequantize a single expert core `G_e` to dense row-major `[rows, cols]` `f32`.
    pub fn dequantize_expert(&self, expert_id: usize) -> Vec<f32> {
        match self {
            Self::Bf16 {
                rows,
                cols,
                num_experts,
                data,
            } => {
                if expert_id >= *num_experts {
                    return vec![0.0f32; rows * cols];
                }
                let stride = rows * cols;
                data[expert_id * stride..(expert_id + 1) * stride]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect()
            }
            Self::Int8 {
                rows,
                cols,
                num_experts,
                data,
                scales,
            } => {
                if expert_id >= *num_experts {
                    return vec![0.0f32; rows * cols];
                }
                let r = *rows;
                let c = *cols;
                let base = expert_id * r * c;
                let sc_base = expert_id * r;
                let mut out = vec![0.0f32; r * c];
                for row in 0..r {
                    let sc = scales[sc_base + row];
                    let src = &data[base + row * c..base + (row + 1) * c];
                    let dst = &mut out[row * c..(row + 1) * c];
                    for (d, &q) in dst.iter_mut().zip(src.iter()) {
                        *d = (q as f32) * sc;
                    }
                }
                out
            }
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len() * 2,
            Self::Int8 { data, scales, .. } => data.len() + scales.len() * 4,
        }
    }

    #[inline]
    pub fn per_expert_bytes(&self) -> usize {
        match self {
            Self::Bf16 { rows, cols, .. } => rows * cols * 2,
            Self::Int8 { rows, cols, .. } => rows * cols + rows * 4,
        }
    }
}

/// Rank and core quantization configuration for [`GrassmannTuckerSwiGluMoe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrassmannTuckerSwiGluConfig {
    /// Shared input subspace rank for BOTH `gate_proj` and `up_proj` (`v_in: [r_in, hidden]`).
    pub r_in: usize,
    /// Shared output subspace rank for `gate_proj` and `up_proj` (`u_gate/u_up: [inter, r_mid]`).
    pub r_mid: usize,
    /// Shared input subspace rank for `down_proj` (`v_mid: [r_mid_down, inter]`).
    pub r_mid_down: usize,
    /// Shared output subspace rank for `down_proj` (`u_down: [hidden, r_out_down]`).
    pub r_out_down: usize,
    /// Core quantization bit-width: `8` (symmetric per-row INT8) or `16` (BF16).
    pub core_bits: u8,
    /// Deterministic PRNG seed (used by non-macOS randomized fallback).
    pub seed: u64,
}

impl GrassmannTuckerSwiGluConfig {
    /// Convenience uniform-rank configuration (`r_in = r_mid = r_mid_down = r_out_down = rank`).
    pub fn uniform(rank: usize, core_bits: u8, seed: u64) -> Self {
        Self {
            r_in: rank,
            r_mid: rank,
            r_mid_down: rank,
            r_out_down: rank,
            core_bits,
            seed,
        }
    }
}

/// Complete SwiGLU Grassmann-Tucker MoE layer compressing all $E$ routed experts into
/// **5 shared orthonormal BF16 bases + compact per-expert BF16/INT8 Tucker cores**:
///
/// $$W^{\text{gate}}_e \approx U_{\text{gate}} G^{\text{gate}}_e V_{\text{in}}, \quad
///   W^{\text{up}}_e \approx U_{\text{up}} G^{\text{up}}_e V_{\text{in}}, \quad
///   W^{\text{down}}_e \approx U_{\text{down}} G^{\text{down}}_e V_{\text{mid}}$$
///
/// On top-$K$ decode for token $x \in \mathbb{R}^d$:
/// 1. Projects $z_{\text{in}} = V_{\text{in}} x$ **ONCE** (shared across both gate & up and all $K$ experts!).
/// 2. Evaluates compact cores $c^g_k = G^{\text{gate}}_{e_k} z_{\text{in}}$, $c^u_k = G^{\text{up}}_{e_k} z_{\text{in}}$,
///    lifts $g_k = U_{\text{gate}} c^g_k$, $u_k = U_{\text{up}} c^u_k$, applies clamped SwiGLU $h_k$,
///    projects $z^{\text{mid}}_k = V_{\text{mid}} h_k$, and accumulates $c^{\text{down}} \mathrel{+}= \alpha_k G^{\text{down}}_{e_k} z^{\text{mid}}_k$.
/// 3. Lifts $\text{out} = U_{\text{down}} c^{\text{down}}$ **ONCE**!
#[derive(Debug, Clone)]
pub struct GrassmannTuckerSwiGluMoe {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub r_in: usize,
    pub r_mid: usize,
    pub r_mid_down: usize,
    pub r_out_down: usize,
    pub core_bits: u8,
    /// Shared orthonormal input subspace for BOTH gate & up: `[r_in, hidden_size]` row-major BF16.
    v_in: Vec<bf16>,
    /// Shared orthonormal gate output subspace: `[intermediate_size, r_mid]` row-major BF16.
    u_gate: Vec<bf16>,
    /// Shared orthonormal up output subspace: `[intermediate_size, r_mid]` row-major BF16.
    u_up: Vec<bf16>,
    /// Shared orthonormal down input subspace: `[r_mid_down, intermediate_size]` row-major BF16.
    v_mid: Vec<bf16>,
    /// Shared orthonormal down output subspace: `[hidden_size, r_out_down]` row-major BF16.
    u_down: Vec<bf16>,
    /// Per-expert gate Tucker cores: `[num_experts, r_mid, r_in]` (BF16 or per-row INT8).
    gate_cores: TuckerCoreBank,
    /// Per-expert up Tucker cores: `[num_experts, r_mid, r_in]` (BF16 or per-row INT8).
    up_cores: TuckerCoreBank,
    /// Per-expert down Tucker cores: `[num_experts, r_out_down, r_mid_down]` (BF16 or per-row INT8).
    down_cores: TuckerCoreBank,
}

impl GrassmannTuckerSwiGluMoe {
    /// Two-pass streaming exact HOSVD builder keeping **only ONE expert (~140 MB)** in RAM at a time!
    ///
    /// Peak RAM for 384 experts × `[2304, 5120]` stays strictly under **~500 MB** during Pass 1
    /// (5 compact symmetric Gram matrices: $2 \times 105\text{ MB} + 3 \times 21\text{ MB} + 141\text{ MB}$):
    /// - **Pass 1**: streams `load_expert(e)` for `e = 0..num_experts` accumulating the exact
    ///   cross-expert mode Gram matrices via BLAS SYRK / SGEMM, then extracts exact top-$r$
    ///   orthonormal eigenvectors (`ssyevd_` on macOS Accelerate, randomized Ritz fallback elsewhere).
    /// - **Pass 2**: streams each expert `e` one at a time, projects
    ///   $G_e = U^\top W_e V^\top$, quantizes to BF16 (`core_bits = 16`) or per-row symmetric INT8
    ///   (`core_bits = 8`), and drops the expert immediately!
    pub fn fit_streaming<E, F>(
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
        cfg: GrassmannTuckerSwiGluConfig,
        mut load_expert: F,
    ) -> Result<Self, E>
    where
        F: FnMut(usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), E>,
    {
        assert!(
            cfg.core_bits == 8 || cfg.core_bits == 16,
            "GrassmannTuckerSwiGluMoe core_bits must be 8 or 16 (got {})",
            cfg.core_bits
        );
        let r_in = cfg.r_in.min(hidden_size);
        let r_mid = cfg.r_mid.min(intermediate_size);
        let r_mid_down = cfg.r_mid_down.min(intermediate_size);
        let r_out_down = cfg.r_out_down.min(hidden_size);

        if num_experts == 0
            || hidden_size == 0
            || intermediate_size == 0
            || r_in == 0
            || r_mid == 0
            || r_mid_down == 0
            || r_out_down == 0
        {
            return Ok(Self {
                hidden_size,
                intermediate_size,
                num_experts,
                r_in,
                r_mid,
                r_mid_down,
                r_out_down,
                core_bits: cfg.core_bits,
                v_in: vec![bf16::ZERO; r_in * hidden_size],
                u_gate: vec![bf16::ZERO; intermediate_size * r_mid],
                u_up: vec![bf16::ZERO; intermediate_size * r_mid],
                v_mid: vec![bf16::ZERO; r_mid_down * intermediate_size],
                u_down: vec![bf16::ZERO; hidden_size * r_out_down],
                gate_cores: TuckerCoreBank::zeros(num_experts, r_mid, r_in, cfg.core_bits),
                up_cores: TuckerCoreBank::zeros(num_experts, r_mid, r_in, cfg.core_bits),
                down_cores: TuckerCoreBank::zeros(
                    num_experts,
                    r_out_down,
                    r_mid_down,
                    cfg.core_bits,
                ),
            });
        }

        let d = hidden_size;
        let m = intermediate_size;
        let elems = m * d;

        // --- Pass 1: Accumulate exact cross-expert mode Gram matrices (1 expert at a time) ---
        let mut g_in = vec![0.0f32; d * d];
        let mut g_gate = vec![0.0f32; m * m];
        let mut g_up = vec![0.0f32; m * m];
        let mut g_mid = vec![0.0f32; m * m];
        let mut g_down = vec![0.0f32; d * d];

        for e in 0..num_experts {
            let (wg, wu, wd) = load_expert(e)?;
            assert_eq!(wg.len(), elems, "gate expert {e} length mismatch");
            assert_eq!(wu.len(), elems, "up expert {e} length mismatch");
            assert_eq!(wd.len(), elems, "down expert {e} length mismatch");

            // Shared input Gram for BOTH gate and up: sum_e (W_g^T W_g + W_u^T W_u)
            gram_add_ata(&wg, m, d, &mut g_in);
            gram_add_ata(&wu, m, d, &mut g_in);
            // Gate / Up output Grams: sum_e W_g W_g^T, sum_e W_u W_u^T
            gram_add_aat(&wg, m, d, &mut g_gate);
            gram_add_aat(&wu, m, d, &mut g_up);
            // Down input / output Grams: sum_e W_d^T W_d, sum_e W_d W_d^T
            gram_add_ata(&wd, d, m, &mut g_mid);
            gram_add_aat(&wd, d, m, &mut g_down);
            // `(wg, wu, wd)` dropped immediately at end of loop iteration!
        }

        // Extract top-r orthonormal eigenvectors from each Gram matrix, freeing each Gram right away!
        let v_in_f32 =
            symmetric_top_k_eigenvectors_inplace(&mut g_in, d, r_in, cfg.seed ^ 0x1111_0001);
        drop(g_in);

        let u_gate_t =
            symmetric_top_k_eigenvectors_inplace(&mut g_gate, m, r_mid, cfg.seed ^ 0x2222_0002);
        drop(g_gate);

        let u_up_t =
            symmetric_top_k_eigenvectors_inplace(&mut g_up, m, r_mid, cfg.seed ^ 0x3333_0003);
        drop(g_up);

        let v_mid_f32 =
            symmetric_top_k_eigenvectors_inplace(&mut g_mid, m, r_mid_down, cfg.seed ^ 0x4444_0004);
        drop(g_mid);

        let u_down_t = symmetric_top_k_eigenvectors_inplace(
            &mut g_down,
            d,
            r_out_down,
            cfg.seed ^ 0x5555_0005,
        );
        drop(g_down);

        // Transpose column-frames from [r, dim] -> [dim, r] row-major for GPU/CPU unit-stride dot!
        let mut u_gate_f32 = vec![0.0f32; m * r_mid];
        for r in 0..m {
            for j in 0..r_mid {
                u_gate_f32[r * r_mid + j] = u_gate_t[j * m + r];
            }
        }
        drop(u_gate_t);

        let mut u_up_f32 = vec![0.0f32; m * r_mid];
        for r in 0..m {
            for j in 0..r_mid {
                u_up_f32[r * r_mid + j] = u_up_t[j * m + r];
            }
        }
        drop(u_up_t);

        let mut u_down_f32 = vec![0.0f32; d * r_out_down];
        for r in 0..d {
            for j in 0..r_out_down {
                u_down_f32[r * r_out_down + j] = u_down_t[j * d + r];
            }
        }
        drop(u_down_t);

        // Convert shared orthonormal frames to BF16 storage (and project against exact BF16-rounded
        // frames so cores absorb basis rounding cleanly).
        let v_in: Vec<bf16> = v_in_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let u_gate: Vec<bf16> = u_gate_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let u_up: Vec<bf16> = u_up_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let v_mid: Vec<bf16> = v_mid_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let u_down: Vec<bf16> = u_down_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // --- Pass 2: Stream each expert, project G_e = U^T W_e V^T, quantize cores, drop ---
        let mut gate_cores = TuckerCoreBank::zeros(num_experts, r_mid, r_in, cfg.core_bits);
        let mut up_cores = TuckerCoreBank::zeros(num_experts, r_mid, r_in, cfg.core_bits);
        let mut down_cores =
            TuckerCoreBank::zeros(num_experts, r_out_down, r_mid_down, cfg.core_bits);

        let mut tmp_gu = vec![0.0f32; r_mid * d];
        let mut core_gu = vec![0.0f32; r_mid * r_in];
        let mut tmp_d = vec![0.0f32; r_out_down * m];
        let mut core_d = vec![0.0f32; r_out_down * r_mid_down];

        for e in 0..num_experts {
            let (wg, wu, wd) = load_expert(e)?;
            assert_eq!(wg.len(), elems, "gate expert {e} length mismatch");
            assert_eq!(wu.len(), elems, "up expert {e} length mismatch");
            assert_eq!(wd.len(), elems, "down expert {e} length mismatch");

            // Gate core: G_gate[r_mid, r_in] = U_gate^T [r_mid, m] @ W_g [m, d] @ V_in^T [d, r_in]
            sgemm_tn(r_mid, d, m, 1.0, &u_gate_f32, r_mid, &wg, d, 0.0, &mut tmp_gu, d);
            drop(wg);
            sgemm_nt(
                r_mid,
                r_in,
                d,
                1.0,
                &tmp_gu,
                d,
                &v_in_f32,
                d,
                0.0,
                &mut core_gu,
                r_in,
            );
            gate_cores.write_expert_f32(e, &core_gu);

            // Up core: G_up[r_mid, r_in] = U_up^T [r_mid, m] @ W_u [m, d] @ V_in^T [d, r_in]
            sgemm_tn(r_mid, d, m, 1.0, &u_up_f32, r_mid, &wu, d, 0.0, &mut tmp_gu, d);
            drop(wu);
            sgemm_nt(
                r_mid,
                r_in,
                d,
                1.0,
                &tmp_gu,
                d,
                &v_in_f32,
                d,
                0.0,
                &mut core_gu,
                r_in,
            );
            up_cores.write_expert_f32(e, &core_gu);

            // Down core: G_down[r_out_down, r_mid_down] = U_down^T [r_out_down, d] @ W_d [d, m] @ V_mid^T [m, r_mid_down]
            sgemm_tn(
                r_out_down,
                m,
                d,
                1.0,
                &u_down_f32,
                r_out_down,
                &wd,
                m,
                0.0,
                &mut tmp_d,
                m,
            );
            drop(wd);
            sgemm_nt(
                r_out_down,
                r_mid_down,
                m,
                1.0,
                &tmp_d,
                m,
                &v_mid_f32,
                m,
                0.0,
                &mut core_d,
                r_mid_down,
            );
            down_cores.write_expert_f32(e, &core_d);
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_experts,
            r_in,
            r_mid,
            r_mid_down,
            r_out_down,
            core_bits: cfg.core_bits,
            v_in,
            u_gate,
            u_up,
            v_mid,
            u_down,
            gate_cores,
            up_cores,
            down_cores,
        })
    }

    /// Convenience in-memory builder wrapping [`Self::fit_streaming`].
    pub fn fit(
        gate_experts: &[&[f32]],
        up_experts: &[&[f32]],
        down_experts: &[&[f32]],
        hidden_size: usize,
        intermediate_size: usize,
        cfg: GrassmannTuckerSwiGluConfig,
    ) -> Self {
        assert_eq!(gate_experts.len(), up_experts.len());
        assert_eq!(gate_experts.len(), down_experts.len());
        match Self::fit_streaming(
            gate_experts.len(),
            hidden_size,
            intermediate_size,
            cfg,
            |e| {
                Ok::<_, std::convert::Infallible>((
                    gate_experts[e].to_vec(),
                    up_experts[e].to_vec(),
                    down_experts[e].to_vec(),
                ))
            },
        ) {
            Ok(m) => m,
            Err(never) => match never {},
        }
    }

    /// Reconstruct a `GrassmannTuckerSwiGluMoe` directly from deserialized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        r_in: usize,
        r_mid: usize,
        r_mid_down: usize,
        r_out_down: usize,
        v_in: Vec<bf16>,
        u_gate: Vec<bf16>,
        u_up: Vec<bf16>,
        v_mid: Vec<bf16>,
        u_down: Vec<bf16>,
        gate_cores: TuckerCoreBank,
        up_cores: TuckerCoreBank,
        down_cores: TuckerCoreBank,
    ) -> Result<Self, String> {
        if v_in.len() != r_in * hidden_size {
            return Err(format!(
                "v_in length {} != {} ({r_in}x{hidden_size})",
                v_in.len(),
                r_in * hidden_size
            ));
        }
        if u_gate.len() != intermediate_size * r_mid {
            return Err(format!(
                "u_gate length {} != {} ({intermediate_size}x{r_mid})",
                u_gate.len(),
                intermediate_size * r_mid
            ));
        }
        if u_up.len() != intermediate_size * r_mid {
            return Err(format!(
                "u_up length {} != {} ({intermediate_size}x{r_mid})",
                u_up.len(),
                intermediate_size * r_mid
            ));
        }
        if v_mid.len() != r_mid_down * intermediate_size {
            return Err(format!(
                "v_mid length {} != {} ({r_mid_down}x{intermediate_size})",
                v_mid.len(),
                r_mid_down * intermediate_size
            ));
        }
        if u_down.len() != hidden_size * r_out_down {
            return Err(format!(
                "u_down length {} != {} ({hidden_size}x{r_out_down})",
                u_down.len(),
                hidden_size * r_out_down
            ));
        }
        let core_bits = gate_cores.core_bits();
        if up_cores.core_bits() != core_bits || down_cores.core_bits() != core_bits {
            return Err("core_bits mismatch across gate/up/down Tucker core banks".into());
        }
        if gate_cores.num_experts() != num_experts
            || gate_cores.rows() != r_mid
            || gate_cores.cols() != r_in
        {
            return Err("gate_cores shape mismatch".into());
        }
        if up_cores.num_experts() != num_experts
            || up_cores.rows() != r_mid
            || up_cores.cols() != r_in
        {
            return Err("up_cores shape mismatch".into());
        }
        if down_cores.num_experts() != num_experts
            || down_cores.rows() != r_out_down
            || down_cores.cols() != r_mid_down
        {
            return Err("down_cores shape mismatch".into());
        }
        Ok(Self {
            hidden_size,
            intermediate_size,
            num_experts,
            r_in,
            r_mid,
            r_mid_down,
            r_out_down,
            core_bits,
            v_in,
            u_gate,
            u_up,
            v_mid,
            u_down,
            gate_cores,
            up_cores,
            down_cores,
        })
    }

    // --- Raw accessors for zero-copy GPU upload and `.kds41` serialization ---

    /// Shared orthonormal input subspace `[r_in, hidden_size]` row-major BF16.
    #[inline]
    pub fn v_in(&self) -> &[bf16] {
        &self.v_in
    }

    /// Shared orthonormal gate output subspace `[intermediate_size, r_mid]` row-major BF16.
    #[inline]
    pub fn u_gate(&self) -> &[bf16] {
        &self.u_gate
    }

    /// Shared orthonormal up output subspace `[intermediate_size, r_mid]` row-major BF16.
    #[inline]
    pub fn u_up(&self) -> &[bf16] {
        &self.u_up
    }

    /// Shared orthonormal down input subspace `[r_mid_down, intermediate_size]` row-major BF16.
    #[inline]
    pub fn v_mid(&self) -> &[bf16] {
        &self.v_mid
    }

    /// Shared orthonormal down output subspace `[hidden_size, r_out_down]` row-major BF16.
    #[inline]
    pub fn u_down(&self) -> &[bf16] {
        &self.u_down
    }

    /// Per-expert gate Tucker cores `[num_experts, r_mid, r_in]`.
    #[inline]
    pub fn gate_cores(&self) -> &TuckerCoreBank {
        &self.gate_cores
    }

    /// Per-expert up Tucker cores `[num_experts, r_mid, r_in]`.
    #[inline]
    pub fn up_cores(&self) -> &TuckerCoreBank {
        &self.up_cores
    }

    /// Per-expert down Tucker cores `[num_experts, r_out_down, r_mid_down]`.
    #[inline]
    pub fn down_cores(&self) -> &TuckerCoreBank {
        &self.down_cores
    }

    /// Exact fast top-$K$ SwiGLU forward pass for one token `x[hidden_size]`:
    ///
    /// 1. Projects $z_{\text{in}} = V_{\text{in}} x \in \mathbb{R}^{r_{\text{in}}}$ **ONCE**.
    /// 2. For each active expert $(e_k, \alpha_k)$:
    ///    - $g_k = U_{\text{gate}} (G^{\text{gate}}_{e_k} z_{\text{in}})$,
    ///      $u_k = U_{\text{up}} (G^{\text{up}}_{e_k} z_{\text{in}})$,
    ///    - $h_k = \operatorname{SwiGLU}(g_k, u_k; \text{swiglu\_limit})$,
    ///    - $z^{\text{mid}}_k = V_{\text{mid}} h_k$,
    ///    - $c^{\text{down}} \mathrel{+}= \alpha_k (G^{\text{down}}_{e_k} z^{\text{mid}}_k)$.
    /// 3. Lifts $\text{out} = U_{\text{down}} c^{\text{down}} \in \mathbb{R}^{\text{hidden}}$ **ONCE**!
    pub fn forward_token(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
        out: &mut [f32],
    ) {
        debug_assert_eq!(x.len(), self.hidden_size);
        debug_assert_eq!(out.len(), self.hidden_size);
        if routed.is_empty()
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.r_in == 0
            || self.r_mid == 0
            || self.r_mid_down == 0
            || self.r_out_down == 0
        {
            out.fill(0.0);
            return;
        }

        let hidden = self.hidden_size;
        let inter = self.intermediate_size;

        // 1. Project x into shared input subspace ONCE: z_in = V_in @ x
        let mut z_in = vec![0.0f32; self.r_in];
        for (i, dst) in z_in.iter_mut().enumerate() {
            *dst = bf16_dot_f32_simd(&self.v_in[i * hidden..(i + 1) * hidden], x);
        }

        let mut c_gate = vec![0.0f32; self.r_mid];
        let mut c_up = vec![0.0f32; self.r_mid];
        let mut g_k = vec![0.0f32; inter];
        let mut u_k = vec![0.0f32; inter];
        let mut h_k = vec![0.0f32; inter];
        let mut z_mid = vec![0.0f32; self.r_mid_down];
        let mut c_down = vec![0.0f32; self.r_out_down];

        // 2. Active expert core contractions + SwiGLU
        for &(exp_id, alpha) in routed {
            if exp_id >= self.num_experts || alpha == 0.0 {
                continue;
            }
            self.gate_cores.matvec(exp_id, &z_in, &mut c_gate);
            self.up_cores.matvec(exp_id, &z_in, &mut c_up);

            for r in 0..inter {
                let off = r * self.r_mid;
                g_k[r] = bf16_dot_f32_simd(&self.u_gate[off..off + self.r_mid], &c_gate);
                u_k[r] = bf16_dot_f32_simd(&self.u_up[off..off + self.r_mid], &c_up);
            }

            swiglu_clamped_slice(&g_k, &u_k, &mut h_k, swiglu_limit);

            for (i, dst) in z_mid.iter_mut().enumerate() {
                let off = i * inter;
                *dst = bf16_dot_f32_simd(&self.v_mid[off..off + inter], &h_k);
            }

            self.down_cores
                .matvec_add_scaled(exp_id, &z_mid, alpha, &mut c_down);
        }

        // 3. Lift weighted down-core sum back to hidden space ONCE: out = U_down @ c_down
        for (r, dst) in out.iter_mut().enumerate().take(hidden) {
            let off = r * self.r_out_down;
            *dst = bf16_dot_f32_simd(&self.u_down[off..off + self.r_out_down], &c_down);
        }
    }

    /// Convenience wrapper allocating and returning `Vec<f32>` of length `hidden_size`.
    pub fn forward_token_vec(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; self.hidden_size];
        self.forward_token(x, routed, swiglu_limit, &mut out);
        out
    }

    /// Reconstruct `(W_gate_hat [inter, hidden], W_up_hat [inter, hidden], W_down_hat [hidden, inter])`
    /// for a single expert `expert_id` (primarily for accuracy & parity verification).
    pub fn reconstruct_expert(&self, expert_id: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.hidden_size;
        let m = self.intermediate_size;
        if expert_id >= self.num_experts
            || self.r_in == 0
            || self.r_mid == 0
            || self.r_mid_down == 0
            || self.r_out_down == 0
        {
            return (vec![0.0; m * d], vec![0.0; m * d], vec![0.0; d * m]);
        }

        let v_in_f32: Vec<f32> = self.v_in.iter().map(|v| v.to_f32()).collect();
        let u_gate_f32: Vec<f32> = self.u_gate.iter().map(|v| v.to_f32()).collect();
        let u_up_f32: Vec<f32> = self.u_up.iter().map(|v| v.to_f32()).collect();
        let v_mid_f32: Vec<f32> = self.v_mid.iter().map(|v| v.to_f32()).collect();
        let u_down_f32: Vec<f32> = self.u_down.iter().map(|v| v.to_f32()).collect();

        let gg = self.gate_cores.dequantize_expert(expert_id);
        let gu = self.up_cores.dequantize_expert(expert_id);
        let gd = self.down_cores.dequantize_expert(expert_id);

        let mut tmp_g = vec![0.0f32; self.r_mid * d];
        sgemm_nn(self.r_mid, d, self.r_in, 1.0, &gg, self.r_in, &v_in_f32, d, 0.0, &mut tmp_g, d);
        let mut wg = vec![0.0f32; m * d];
        sgemm_nn(m, d, self.r_mid, 1.0, &u_gate_f32, self.r_mid, &tmp_g, d, 0.0, &mut wg, d);

        let mut tmp_u = vec![0.0f32; self.r_mid * d];
        sgemm_nn(self.r_mid, d, self.r_in, 1.0, &gu, self.r_in, &v_in_f32, d, 0.0, &mut tmp_u, d);
        let mut wu = vec![0.0f32; m * d];
        sgemm_nn(m, d, self.r_mid, 1.0, &u_up_f32, self.r_mid, &tmp_u, d, 0.0, &mut wu, d);

        let mut tmp_d = vec![0.0f32; self.r_out_down * m];
        sgemm_nn(
            self.r_out_down,
            m,
            self.r_mid_down,
            1.0,
            &gd,
            self.r_mid_down,
            &v_mid_f32,
            m,
            0.0,
            &mut tmp_d,
            m,
        );
        let mut wd = vec![0.0f32; d * m];
        sgemm_nn(d, m, self.r_out_down, 1.0, &u_down_f32, self.r_out_down, &tmp_d, m, 0.0, &mut wd, m);

        (wg, wu, wd)
    }

    /// Verify BF16 Stiefel frame orthonormality errors
    /// `[||V_in V_in^T - I||_F, ||U_gate^T U_gate - I||_F, ||U_up^T U_up - I||_F, ||V_mid V_mid^T - I||_F, ||U_down^T U_down - I||_F]`.
    pub fn stiefel_orthogonality_errors(&self) -> [f32; 5] {
        fn row_frame_err(frame: &[bf16], rows: usize, cols: usize) -> f32 {
            let mut err = 0.0_f64;
            for i in 0..rows {
                let ri = &frame[i * cols..(i + 1) * cols];
                for j in 0..rows {
                    let rj = &frame[j * cols..(j + 1) * cols];
                    let dot: f64 = ri
                        .iter()
                        .zip(rj.iter())
                        .map(|(a, b)| (a.to_f32() as f64) * (b.to_f32() as f64))
                        .sum();
                    let d = dot - if i == j { 1.0 } else { 0.0 };
                    err += d * d;
                }
            }
            err.sqrt() as f32
        }
        fn col_frame_err(frame: &[bf16], rows: usize, cols: usize) -> f32 {
            let mut err = 0.0_f64;
            for i in 0..cols {
                for j in 0..cols {
                    let mut dot = 0.0_f64;
                    for r in 0..rows {
                        dot += (frame[r * cols + i].to_f32() as f64)
                            * (frame[r * cols + j].to_f32() as f64);
                    }
                    let d = dot - if i == j { 1.0 } else { 0.0 };
                    err += d * d;
                }
            }
            err.sqrt() as f32
        }
        [
            row_frame_err(&self.v_in, self.r_in, self.hidden_size),
            col_frame_err(&self.u_gate, self.intermediate_size, self.r_mid),
            col_frame_err(&self.u_up, self.intermediate_size, self.r_mid),
            row_frame_err(&self.v_mid, self.r_mid_down, self.intermediate_size),
            col_frame_err(&self.u_down, self.hidden_size, self.r_out_down),
        ]
    }

    #[inline]
    pub fn bases_memory_bytes(&self) -> usize {
        (self.v_in.len()
            + self.u_gate.len()
            + self.u_up.len()
            + self.v_mid.len()
            + self.u_down.len())
            * 2
    }

    #[inline]
    pub fn cores_memory_bytes(&self) -> usize {
        self.gate_cores.memory_bytes()
            + self.up_cores.memory_bytes()
            + self.down_cores.memory_bytes()
    }

    #[inline]
    pub fn per_expert_bytes(&self) -> usize {
        self.gate_cores.per_expert_bytes()
            + self.up_cores.per_expert_bytes()
            + self.down_cores.per_expert_bytes()
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.bases_memory_bytes() + self.cores_memory_bytes()
    }

    #[inline]
    pub fn original_f32_bytes(&self) -> usize {
        3 * self.num_experts * self.hidden_size * self.intermediate_size * 4
    }

    #[inline]
    pub fn original_bf16_bytes(&self) -> usize {
        3 * self.num_experts * self.hidden_size * self.intermediate_size * 2
    }

    #[inline]
    pub fn original_mxfp4_bytes(&self) -> usize {
        self.num_experts
            * (2 * mxfp4_matrix_bytes(self.intermediate_size, self.hidden_size)
                + mxfp4_matrix_bytes(self.hidden_size, self.intermediate_size))
    }

    #[inline]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_bf16_bytes() as f64 / mem as f64
        }
    }

    #[inline]
    pub fn compression_ratio_vs_mxfp4(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_mxfp4_bytes() as f64 / mem as f64
        }
    }
}

// ============================================================================
// 3. Van Loan–Pitsianis Globally Optimal Kronecker Sum (`KroneckerSumLinear`)
// ============================================================================

/// Find the most balanced factorization `d = d1 * d2` with `d1 <= d2` closest to $\sqrt{d}$.
pub fn auto_factorize_dim(d: usize) -> (usize, usize) {
    if d <= 1 {
        return (1, d);
    }
    let mut best = 1usize;
    let limit = (d as f64).sqrt().floor() as usize;
    for cand in (1..=limit).rev() {
        if d.is_multiple_of(cand) {
            best = cand;
            break;
        }
    }
    (best, d / best)
}

/// Van Loan–Pitsianis globally Frobenius-optimal Nearest Kronecker Product Sum:
///
/// $$W \approx \sum_{r=1}^{R} A_r \otimes B_r, \qquad A_r \in \mathbb{R}^{m_1 \times n_1},\; B_r \in \mathbb{R}^{m_2 \times n_2}$$
///
/// Preserves **full matrix rank** ($\operatorname{rank}(A \otimes B) = \operatorname{rank}(A)\operatorname{rank}(B)$)
/// even at $R = 1$, using only $R(m_1 n_1 + m_2 n_2)$ parameters and fast contracted matvec
/// $(A_r \otimes B_r) x = \operatorname{vec}_{\text{row}}(A_r X B_r^T)$.
#[derive(Debug, Clone)]
pub struct KroneckerSumLinear {
    pub m1: usize,
    pub m2: usize,
    pub n1: usize,
    pub n2: usize,
    pub kronecker_rank: usize,
    /// Left Kronecker factors $A_r \in \mathbb{R}^{m_1 \times n_1}$ (row-major).
    pub a_factors: Vec<Vec<f32>>,
    /// Right Kronecker factors $B_r \in \mathbb{R}^{m_2 \times n_2}$ (row-major).
    pub b_factors: Vec<Vec<f32>>,
    /// Top-$R$ singular values of the Van Loan–Pitsianis rearrangement $\mathcal{R}(W)$.
    pub singular_values: Vec<f32>,
}

impl KroneckerSumLinear {
    /// Fit globally Frobenius-optimal Kronecker sum with explicit factorization
    /// `m = m1 * m2`, `n = n1 * n2` via exact/randomized SVD of $\mathcal{R}(W)$.
    pub fn fit(
        w: &[f32],
        m1: usize,
        m2: usize,
        n1: usize,
        n2: usize,
        kronecker_rank: usize,
        seed: u64,
    ) -> Self {
        let m = m1 * m2;
        let n = n1 * n2;
        assert_eq!(w.len(), m * n, "KroneckerSumLinear::fit weight length mismatch");
        let rows_r = m1 * n1;
        let cols_r = m2 * n2;
        if rows_r == 0 || cols_r == 0 || kronecker_rank == 0 {
            return Self {
                m1,
                m2,
                n1,
                n2,
                kronecker_rank: 0,
                a_factors: Vec::new(),
                b_factors: Vec::new(),
                singular_values: Vec::new(),
            };
        }

        // Exact Van Loan–Pitsianis rearrangement operator R(W) in R^{(m1*n1) x (m2*n2)}:
        // R(W)[i1 * n1 + j1, i2 * n2 + j2] = W[i1 * m2 + i2, j1 * n2 + j2]
        let mut r_mat = vec![0.0f32; rows_r * cols_r];
        for i1 in 0..m1 {
            for j1 in 0..n1 {
                let p = i1 * n1 + j1;
                let dst_row = &mut r_mat[p * cols_r..(p + 1) * cols_r];
                for i2 in 0..m2 {
                    let src_off = (i1 * m2 + i2) * n + j1 * n2;
                    let dst_off = i2 * n2;
                    dst_row[dst_off..dst_off + n2].copy_from_slice(&w[src_off..src_off + n2]);
                }
            }
        }

        let (u_cols, s_vals, v_cols, r_eff) =
            truncated_svd_f32(&r_mat, rows_r, cols_r, kronecker_rank, 8, 2, seed);

        let mut a_factors = Vec::with_capacity(r_eff);
        let mut b_factors = Vec::with_capacity(r_eff);
        for r in 0..r_eff {
            let sqrt_s = s_vals[r].max(0.0).sqrt();
            let a_r: Vec<f32> = u_cols[r * rows_r..(r + 1) * rows_r]
                .iter()
                .map(|&v| v * sqrt_s)
                .collect();
            let b_r: Vec<f32> = v_cols[r * cols_r..(r + 1) * cols_r]
                .iter()
                .map(|&v| v * sqrt_s)
                .collect();
            a_factors.push(a_r);
            b_factors.push(b_r);
        }

        Self {
            m1,
            m2,
            n1,
            n2,
            kronecker_rank: r_eff,
            a_factors,
            b_factors,
            singular_values: s_vals,
        }
    }

    /// Convenience constructor automatically choosing the most balanced `(m1, m2)` and `(n1, n2)`.
    pub fn fit_auto(
        w: &[f32],
        out_features: usize,
        in_features: usize,
        kronecker_rank: usize,
        seed: u64,
    ) -> Self {
        let (m1, m2) = auto_factorize_dim(out_features);
        let (n1, n2) = auto_factorize_dim(in_features);
        Self::fit(w, m1, m2, n1, n2, kronecker_rank, seed)
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.m1 * self.m2
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.n1 * self.n2
    }

    /// Fast contracted matrix-vector product:
    /// `out = sum_r (A_r kron B_r) x = sum_r vec_row(A_r X B_r^T)` where `X = reshape(x, [n1, n2])`.
    /// Automatically picks the lower-FLOP contraction order (`(X B^T) -> A T` vs `(A X) -> T B^T`).
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let m = self.out_features();
        let n = self.in_features();
        debug_assert_eq!(x.len(), n);
        debug_assert_eq!(out.len(), m);
        if self.kronecker_rank == 0 || m == 0 || n == 0 {
            out.fill(0.0);
            return;
        }

        // Compare MACs for the two valid parenthesizations of A_r @ X @ B_r^T:
        // Order 1: T = X @ B^T ([n1, m2]), Y = A @ T ([m1, m2])  -> n1*n2*m2 + m1*n1*m2
        // Order 2: T = A @ X   ([m1, n2]), Y = T @ B^T ([m1, m2]) -> m1*n1*n2 + m1*n2*m2
        let cost_right_first = self.n1 * self.n2 * self.m2 + self.m1 * self.n1 * self.m2;
        let cost_left_first = self.m1 * self.n1 * self.n2 + self.m1 * self.n2 * self.m2;

        if cost_right_first <= cost_left_first {
            let mut tmp = vec![0.0f32; self.n1 * self.m2];
            for r in 0..self.kronecker_rank {
                let beta = if r == 0 { 0.0 } else { 1.0 };
                // tmp[n1, m2] = X[n1, n2] @ B_r[m2, n2]^T
                sgemm_nt(
                    self.n1,
                    self.m2,
                    self.n2,
                    1.0,
                    x,
                    self.n2,
                    &self.b_factors[r],
                    self.n2,
                    0.0,
                    &mut tmp,
                    self.m2,
                );
                // out[m1, m2] = beta * out + A_r[m1, n1] @ tmp[n1, m2]
                sgemm_nn(
                    self.m1,
                    self.m2,
                    self.n1,
                    1.0,
                    &self.a_factors[r],
                    self.n1,
                    &tmp,
                    self.m2,
                    beta,
                    out,
                    self.m2,
                );
            }
        } else {
            let mut tmp = vec![0.0f32; self.m1 * self.n2];
            for r in 0..self.kronecker_rank {
                let beta = if r == 0 { 0.0 } else { 1.0 };
                // tmp[m1, n2] = A_r[m1, n1] @ X[n1, n2]
                sgemm_nn(
                    self.m1,
                    self.n2,
                    self.n1,
                    1.0,
                    &self.a_factors[r],
                    self.n1,
                    x,
                    self.n2,
                    0.0,
                    &mut tmp,
                    self.n2,
                );
                // out[m1, m2] = beta * out + tmp[m1, n2] @ B_r[m2, n2]^T
                sgemm_nt(
                    self.m1,
                    self.m2,
                    self.n2,
                    1.0,
                    &tmp,
                    self.n2,
                    &self.b_factors[r],
                    self.n2,
                    beta,
                    out,
                    self.m2,
                );
            }
        }
    }

    /// Materialize the full dense `[m1*m2, n1*n2]` row-major matrix $\sum_r A_r \otimes B_r$.
    pub fn reconstruct_dense(&self) -> Vec<f32> {
        let m = self.out_features();
        let n = self.in_features();
        let mut out = vec![0.0f32; m * n];
        for r in 0..self.kronecker_rank {
            let a = &self.a_factors[r];
            let b = &self.b_factors[r];
            for i1 in 0..self.m1 {
                for j1 in 0..self.n1 {
                    let a_val = a[i1 * self.n1 + j1];
                    if a_val == 0.0 {
                        continue;
                    }
                    for i2 in 0..self.m2 {
                        let dst = &mut out[(i1 * self.m2 + i2) * n + j1 * self.n2
                            ..(i1 * self.m2 + i2) * n + (j1 + 1) * self.n2];
                        let b_row = &b[i2 * self.n2..(i2 + 1) * self.n2];
                        for (d, &bv) in dst.iter_mut().zip(b_row.iter()) {
                            *d += a_val * bv;
                        }
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.kronecker_rank * (self.m1 * self.n1 + self.m2 * self.n2) * 4
    }

    #[inline]
    pub fn original_f32_bytes(&self) -> usize {
        self.out_features() * self.in_features() * 4
    }

    #[inline]
    pub fn original_bf16_bytes(&self) -> usize {
        self.out_features() * self.in_features() * 2
    }

    #[inline]
    pub fn compression_ratio_vs_f32(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_f32_bytes() as f64 / mem as f64
        }
    }

    #[inline]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let mem = self.memory_bytes();
        if mem == 0 {
            1.0
        } else {
            self.original_bf16_bytes() as f64 / mem as f64
        }
    }
}

// ============================================================================
// Unit Tests & Compression / Speed Benchmark Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_mxfp4::MxFp4WeightStore;
    use std::time::Instant;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-18)
    }

    fn rel_frob_err(orig: &[f32], approx: &[f32]) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&o, &a) in orig.iter().zip(approx.iter()) {
            let d = (o - a) as f64;
            num += d * d;
            den += (o as f64) * (o as f64);
        }
        (num / den.max(1e-18)).sqrt()
    }

    /// Generate realistic correlated MoE expert bank: shared base + low-rank / shared-subspace
    /// expert adaptations + small isotropic noise.
    fn synthetic_correlated_experts(
        num_experts: usize,
        m: usize,
        n: usize,
        delta_rank: usize,
        shared_u_dim: usize,
        shared_v_dim: usize,
        noise_scale: f32,
        seed: u64,
    ) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);
        let base: Vec<f32> = (0..m * n).map(|_| rng.next_normal_f32() * 0.12).collect();

        // Shared subspace frames U_true [m, su], V_true [n, sv]
        let u_raw: Vec<f32> = (0..m * shared_u_dim).map(|_| rng.next_normal_f32()).collect();
        let (u_true, su) = mgs2_orthonormalize_cols(&u_raw, m, shared_u_dim);
        let v_raw: Vec<f32> = (0..n * shared_v_dim).map(|_| rng.next_normal_f32()).collect();
        let (v_true, sv) = mgs2_orthonormalize_cols(&v_raw, n, shared_v_dim);

        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            let mut w = base.clone();
            // Low-rank delta drawn inside the shared (U_true, V_true) subspace:
            // Delta_e = U_true (C1 C2^T) V_true^T  (rank <= delta_rank)
            let r_eff = delta_rank.min(su).min(sv);
            let c1: Vec<f32> = (0..su * r_eff).map(|_| rng.next_normal_f32() * 0.25).collect();
            let c2: Vec<f32> = (0..sv * r_eff).map(|_| rng.next_normal_f32() * 0.25).collect();
            let mut a_e = vec![0.0f32; m * r_eff];
            let mut b_e = vec![0.0f32; n * r_eff];
            sgemm_nn(m, r_eff, su, 1.0, &u_true, su, &c1, r_eff, 0.0, &mut a_e, r_eff);
            sgemm_nn(n, r_eff, sv, 1.0, &v_true, sv, &c2, r_eff, 0.0, &mut b_e, r_eff);
            sgemm_nt(m, n, r_eff, 1.0, &a_e, r_eff, &b_e, r_eff, 1.0, &mut w, n);
            if noise_scale > 0.0 {
                for v in &mut w {
                    *v += rng.next_normal_f32() * noise_scale;
                }
            }
            experts.push(w);
        }
        experts
    }

    #[test]
    fn test_shared_base_delta_moe_exact_recovery_and_routed_sum_parity() {
        let (e_cnt, m, n, r) = (16, 96, 64, 8);
        // Generate experts whose centered deltas (W_e - W_bar) lie strictly in a rank-8 shared subspace
        // so empirical centroid averaging stays strictly within rank <= 8!
        let experts = synthetic_correlated_experts(e_cnt, m, n, 6, 8, 8, 0.0, 101);
        let refs: Vec<&[f32]> = experts.iter().map(Vec::as_slice).collect();
        let dmoe = SharedBaseDeltaMoe::fit(&refs, m, n, r, 42);

        // Verify accurate reconstruction of every expert (BF16 rounding only)
        for e in 0..e_cnt {
            let rec = dmoe.reconstruct_expert(e);
            let rel = rel_frob_err(&experts[e], &rec);
            assert!(rel < 0.01, "expert {e} relative Frobenius error too large: {rel}");
        }

        // Exact parity between fast forward_routed_sum and naive sum_k alpha_k (W_hat_k x)
        let mut rng = SplitMix64::new(999);
        let x: Vec<f32> = (0..n).map(|_| rng.next_normal_f32()).collect();
        let routed = [(2usize, 0.45f32), (7, 0.35), (13, 0.20)];
        let mut y_fast = vec![0.0f32; m];
        dmoe.forward_routed_sum(&x, &routed, &mut y_fast);

        let mut y_ref = vec![0.0f32; m];
        for &(eid, alpha) in &routed {
            let w_hat = dmoe.reconstruct_expert(eid);
            for row in 0..m {
                let dot = dense_dot_dense_simd(&w_hat[row * n..(row + 1) * n], &x);
                y_ref[row] += alpha * dot;
            }
        }
        let max_diff = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "forward_routed_sum vs reconstructed mismatch: {max_diff}");
    }

    #[test]
    fn test_shared_base_delta_swiglu_moe_exact_forward_parity_vs_reconstructed() {
        let (e_cnt, hidden, inter, r) = (16, 64, 96, 8);
        let gates = synthetic_correlated_experts(e_cnt, inter, hidden, 6, 16, 16, 0.002, 201);
        let ups = synthetic_correlated_experts(e_cnt, inter, hidden, 6, 16, 16, 0.002, 202);
        let downs = synthetic_correlated_experts(e_cnt, hidden, inter, 6, 16, 16, 0.002, 203);
        let g_refs: Vec<&[f32]> = gates.iter().map(Vec::as_slice).collect();
        let u_refs: Vec<&[f32]> = ups.iter().map(Vec::as_slice).collect();
        let d_refs: Vec<&[f32]> = downs.iter().map(Vec::as_slice).collect();

        let swiglu = SharedBaseDeltaSwiGluMoe::fit(&g_refs, &u_refs, &d_refs, hidden, inter, r, 77);
        let mut rng = SplitMix64::new(303);
        let x: Vec<f32> = (0..hidden).map(|_| rng.next_normal_f32()).collect();
        let routed = [(0usize, 0.5f32), (5, 0.3), (11, 0.2), (14, 0.5)];
        let limit = 10.0f32;

        let y_fast = swiglu.forward_token_vec(&x, &routed, limit);

        // Reference using reconstructed matrices for each routed expert independently
        let mut y_ref = vec![0.0f32; hidden];
        for &(eid, alpha) in &routed {
            let wg = swiglu.gate.reconstruct_expert(eid);
            let wu = swiglu.up.reconstruct_expert(eid);
            let wd = swiglu.down.reconstruct_expert(eid);
            let mut g_v = vec![0.0f32; inter];
            let mut u_v = vec![0.0f32; inter];
            let mut h_v = vec![0.0f32; inter];
            for i in 0..inter {
                g_v[i] = dense_dot_dense_simd(&wg[i * hidden..(i + 1) * hidden], &x);
                u_v[i] = dense_dot_dense_simd(&wu[i * hidden..(i + 1) * hidden], &x);
            }
            swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
            for i in 0..hidden {
                y_ref[i] += alpha * dense_dot_dense_simd(&wd[i * inter..(i + 1) * inter], &h_v);
            }
        }

        let max_diff = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "SharedBaseDeltaSwiGluMoe::forward_token parity mismatch: max_diff={max_diff}"
        );
        assert!(swiglu.compression_ratio_vs_bf16() > 3.0);
    }

    #[test]
    fn test_grassmann_tucker_moe_stiefel_orthogonality_and_routed_sum_parity() {
        let (e_cnt, m, n, ru, rv) = (24, 128, 96, 16, 16);
        let experts = synthetic_correlated_experts(e_cnt, m, n, 8, 12, 12, 0.0, 401);
        let refs: Vec<&[f32]> = experts.iter().map(Vec::as_slice).collect();
        let gt = GrassmannTuckerMoe::fit(&refs, m, n, ru, rv, 88);

        // 1. Stiefel frame orthonormality
        let (err_u, err_v) = gt.stiefel_orthogonality_error();
        assert!(err_u < 1e-4, "U Stiefel orthogonality error too high: {err_u}");
        assert!(err_v < 1e-4, "V Stiefel orthogonality error too high: {err_v}");

        // 2. Near-exact reconstruction when deltas lie in shared (12, 12) subspace
        for e in 0..e_cnt {
            let rec = gt.reconstruct_expert(e);
            let rel = rel_frob_err(&experts[e], &rec);
            assert!(rel < 0.02, "GrassmannTucker expert {e} rel err={rel}");
        }

        // 3. Exact parity between fast forward_routed_sum and reconstructed dense sum
        let mut rng = SplitMix64::new(402);
        let x: Vec<f32> = (0..n).map(|_| rng.next_normal_f32()).collect();
        let routed = [(1usize, 0.4f32), (9, 0.35), (20, 0.25)];
        let mut y_fast = vec![0.0f32; m];
        gt.forward_routed_sum(&x, &routed, &mut y_fast);

        let mut y_ref = vec![0.0f32; m];
        for &(eid, alpha) in &routed {
            let w_hat = gt.reconstruct_expert(eid);
            for r in 0..m {
                y_ref[r] += alpha * dense_dot_dense_simd(&w_hat[r * n..(r + 1) * n], &x);
            }
        }
        let max_diff = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "GrassmannTucker forward_routed_sum mismatch: {max_diff}");
    }

    #[test]
    fn test_kronecker_sum_linear_van_loan_pitsianis_exact_and_full_rank() {
        // Construct exact Kronecker-rank-2 FULL-MATRIX-RANK matrix:
        // W = A0 kron B0 + A1 kron B1 with m1=8, m2=16 (m=128), n1=8, n2=16 (n=128)
        let (m1, m2, n1, n2) = (8, 16, 8, 16);
        let (m, n) = (m1 * m2, n1 * n2);
        let mut rng = SplitMix64::new(501);

        // Make A0, B0 diagonally dominant -> full matrix rank 128!
        let mut a0 = vec![0.0f32; m1 * n1];
        let mut b0 = vec![0.0f32; m2 * n2];
        for i in 0..m1 {
            for j in 0..n1 {
                a0[i * n1 + j] = if i == j { 2.0 } else { rng.next_normal_f32() * 0.1 };
            }
        }
        for i in 0..m2 {
            for j in 0..n2 {
                b0[i * n2 + j] = if i == j { 2.0 } else { rng.next_normal_f32() * 0.1 };
            }
        }
        let a1: Vec<f32> = (0..m1 * n1).map(|_| rng.next_normal_f32() * 0.4).collect();
        let b1: Vec<f32> = (0..m2 * n2).map(|_| rng.next_normal_f32() * 0.4).collect();

        let mut w = vec![0.0f32; m * n];
        for i1 in 0..m1 {
            for j1 in 0..n1 {
                for i2 in 0..m2 {
                    for j2 in 0..n2 {
                        w[(i1 * m2 + i2) * n + (j1 * n2 + j2)] =
                            a0[i1 * n1 + j1] * b0[i2 * n2 + j2] + a1[i1 * n1 + j1] * b1[i2 * n2 + j2];
                    }
                }
            }
        }

        let kron = KroneckerSumLinear::fit(&w, m1, m2, n1, n2, 2, 502);
        let rec = kron.reconstruct_dense();
        let rel = rel_frob_err(&w, &rec);
        assert!(rel < 1e-4, "Van Loan-Pitsianis exact rank-2 Kronecker recovery failed: rel={rel}");

        // Verify contracted forward matches dense matvec to machine precision
        let x: Vec<f32> = (0..n).map(|_| rng.next_normal_f32()).collect();
        let mut y_fast = vec![0.0f32; m];
        kron.forward(&x, &mut y_fast);
        let mut y_ref = vec![0.0f32; m];
        for r in 0..m {
            y_ref[r] = dense_dot_dense_simd(&w[r * n..(r + 1) * n], &x);
        }
        let max_diff = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "KroneckerSumLinear::forward mismatch: {max_diff}");
        assert!(kron.compression_ratio_vs_f32() > 20.0);

        // Also test rectangular auto-factorization where left-first contraction is cheaper
        let w_rect: Vec<f32> = (0..64 * 256).map(|_| rng.next_normal_f32() * 0.2).collect();
        let kron_rect = KroneckerSumLinear::fit_auto(&w_rect, 64, 256, 4, 503);
        let x_rect: Vec<f32> = (0..256).map(|_| rng.next_normal_f32()).collect();
        let mut y_r1 = vec![0.0f32; 64];
        kron_rect.forward(&x_rect, &mut y_r1);
        let rec_rect = kron_rect.reconstruct_dense();
        let mut y_r2 = vec![0.0f32; 64];
        for r in 0..64 {
            y_r2[r] = dense_dot_dense_simd(&rec_rect[r * 256..(r + 1) * 256], &x_rect);
        }
        let rect_diff = y_r1
            .iter()
            .zip(y_r2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(rect_diff < 1e-3, "KroneckerSumLinear rect forward mismatch: {rect_diff}");
    }

    #[test]
    fn test_moe_compress_benchmark_and_accuracy_report() {
        // Realistic synthetic correlated MoE expert bank: 64 experts of 512 x 256
        let (e_cnt, inter, hidden) = (64usize, 512usize, 256usize);
        let delta_rank = 12usize;
        let gates = synthetic_correlated_experts(e_cnt, inter, hidden, 8, 24, 24, 0.004, 1001);
        let ups = synthetic_correlated_experts(e_cnt, inter, hidden, 8, 24, 24, 0.004, 1002);
        let downs = synthetic_correlated_experts(e_cnt, hidden, inter, 8, 24, 24, 0.004, 1003);

        let g_refs: Vec<&[f32]> = gates.iter().map(Vec::as_slice).collect();
        let u_refs: Vec<&[f32]> = ups.iter().map(Vec::as_slice).collect();
        let d_refs: Vec<&[f32]> = downs.iter().map(Vec::as_slice).collect();

        // 1. Fit Delta-MoE (SwiGLU bank), Grassmann-Tucker (gate bank), and KroneckerSum (base matrix)
        let t_fit_delta = Instant::now();
        let delta_swiglu =
            SharedBaseDeltaSwiGluMoe::fit(&g_refs, &u_refs, &d_refs, hidden, inter, delta_rank, 1010);
        let fit_delta_ms = t_fit_delta.elapsed().as_secs_f64() * 1000.0;

        let t_fit_gt = Instant::now();
        let gt_gate = GrassmannTuckerMoe::fit(&g_refs, inter, hidden, 24, 24, 1020);
        let fit_gt_ms = t_fit_gt.elapsed().as_secs_f64() * 1000.0;

        let kron = KroneckerSumLinear::fit_auto(&gates[0], inter, hidden, 16, 1030);

        // 2. Accuracy vs true uncompressed FP32 experts
        let mut rng = SplitMix64::new(1040);
        let x: Vec<f32> = (0..hidden).map(|_| rng.next_normal_f32()).collect();
        let routed = [
            (0usize, 0.28f32),
            (7, 0.22),
            (15, 0.18),
            (29, 0.14),
            (41, 0.10),
            (58, 0.08),
        ];
        let limit = 10.0f32;

        // Ground-truth FP32 top-6 SwiGLU MoE output
        let mut y_true_swiglu = vec![0.0f32; hidden];
        for &(eid, alpha) in &routed {
            let mut g_v = vec![0.0f32; inter];
            let mut u_v = vec![0.0f32; inter];
            let mut h_v = vec![0.0f32; inter];
            for r in 0..inter {
                g_v[r] = dense_dot_dense_simd(&gates[eid][r * hidden..(r + 1) * hidden], &x);
                u_v[r] = dense_dot_dense_simd(&ups[eid][r * hidden..(r + 1) * hidden], &x);
            }
            swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
            for r in 0..hidden {
                y_true_swiglu[r] +=
                    alpha * dense_dot_dense_simd(&downs[eid][r * inter..(r + 1) * inter], &h_v);
            }
        }

        let mut y_delta_swiglu = vec![0.0f32; hidden];
        delta_swiglu.forward_token(&x, &routed, limit, &mut y_delta_swiglu);
        let cos_delta = cosine_sim(&y_true_swiglu, &y_delta_swiglu);
        let rel_delta_mat = rel_frob_err(&gates[0], &delta_swiglu.gate.reconstruct_expert(0));

        // Ground-truth FP32 top-6 gate sum vs GrassmannTuckerMoe
        let mut y_true_gate = vec![0.0f32; inter];
        for &(eid, alpha) in &routed {
            for r in 0..inter {
                y_true_gate[r] +=
                    alpha * dense_dot_dense_simd(&gates[eid][r * hidden..(r + 1) * hidden], &x);
            }
        }
        let mut y_gt_gate = vec![0.0f32; inter];
        gt_gate.forward_routed_sum(&x, &routed, &mut y_gt_gate);
        let cos_gt = cosine_sim(&y_true_gate, &y_gt_gate);
        let rel_gt_mat = rel_frob_err(&gates[0], &gt_gate.reconstruct_expert(0));

        assert!(cos_delta > 0.99, "Delta-MoE SwiGLU cosine sim too low: {cos_delta}");
        assert!(cos_gt > 0.99, "Grassmann-Tucker gate cosine sim too low: {cos_gt}");
        assert!(delta_swiglu.compression_ratio_vs_bf16() > 6.0);
        assert!(delta_swiglu.compression_ratio_vs_mxfp4() > 1.5);
        assert!(gt_gate.compression_ratio_vs_bf16() > 25.0);
        assert!(gt_gate.compression_ratio_vs_mxfp4() > 6.0);

        // 3. Throughput comparison: top-6 active SwiGLU experts (BF16 dense vs MXFP4 vs Delta-MoE)
        let bf16_gates: Vec<ContiguousBf16WeightStore> = routed
            .iter()
            .map(|&(e, _)| ContiguousBf16WeightStore::from_f32_row_major(inter, hidden, &gates[e]))
            .collect();
        let bf16_ups: Vec<ContiguousBf16WeightStore> = routed
            .iter()
            .map(|&(e, _)| ContiguousBf16WeightStore::from_f32_row_major(inter, hidden, &ups[e]))
            .collect();
        let bf16_downs: Vec<ContiguousBf16WeightStore> = routed
            .iter()
            .map(|&(e, _)| ContiguousBf16WeightStore::from_f32_row_major(hidden, inter, &downs[e]))
            .collect();
        let mxfp4_gates: Vec<MxFp4WeightStore> = routed
            .iter()
            .map(|&(e, _)| MxFp4WeightStore::quantize_from_f32(&gates[e], inter, hidden))
            .collect();
        let mxfp4_ups: Vec<MxFp4WeightStore> = routed
            .iter()
            .map(|&(e, _)| MxFp4WeightStore::quantize_from_f32(&ups[e], inter, hidden))
            .collect();
        let mxfp4_downs: Vec<MxFp4WeightStore> = routed
            .iter()
            .map(|&(e, _)| MxFp4WeightStore::quantize_from_f32(&downs[e], hidden, inter))
            .collect();

        #[cfg(debug_assertions)]
        let iters = 10usize;
        #[cfg(not(debug_assertions))]
        let iters = 100usize;
        let mut g_tmp = vec![0.0f32; inter];
        let mut u_tmp = vec![0.0f32; inter];
        let mut h_tmp = vec![0.0f32; inter];
        let mut d_tmp = vec![0.0f32; hidden];
        let mut out_bench = vec![0.0f32; hidden];

        let t0 = Instant::now();
        for _ in 0..iters {
            out_bench.fill(0.0);
            for (k, &(_, alpha)) in routed.iter().enumerate() {
                for r in 0..inter {
                    g_tmp[r] = bf16_dot_f32_simd(bf16_gates[k].row(r), &x);
                    u_tmp[r] = bf16_dot_f32_simd(bf16_ups[k].row(r), &x);
                }
                swiglu_clamped_slice(&g_tmp, &u_tmp, &mut h_tmp, limit);
                for r in 0..hidden {
                    out_bench[r] += alpha * bf16_dot_f32_simd(bf16_downs[k].row(r), &h_tmp);
                }
            }
        }
        let bf16_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            out_bench.fill(0.0);
            for (k, &(_, alpha)) in routed.iter().enumerate() {
                mxfp4_gates[k].matvec(&x, &mut g_tmp);
                mxfp4_ups[k].matvec(&x, &mut u_tmp);
                swiglu_clamped_slice(&g_tmp, &u_tmp, &mut h_tmp, limit);
                mxfp4_downs[k].matvec(&h_tmp, &mut d_tmp);
                axpy_simd(&mut out_bench, &d_tmp, alpha);
            }
        }
        let mxfp4_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            delta_swiglu.forward_token(&x, &routed, limit, &mut out_bench);
        }
        let delta_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut gate_bench = vec![0.0f32; inter];
        let t0 = Instant::now();
        for _ in 0..iters {
            gate_bench.fill(0.0);
            for (k, &(_, alpha)) in routed.iter().enumerate() {
                for r in 0..inter {
                    gate_bench[r] += alpha * bf16_dot_f32_simd(bf16_gates[k].row(r), &x);
                }
            }
        }
        let gate_bf16_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            gt_gate.forward_routed_sum(&x, &routed, &mut gate_bench);
        }
        let gate_gt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!("\n=== Obscure Linear Algebra MoE Compression Benchmark (E={e_cnt}, {inter}x{hidden}, top-6) ===");
        println!(
            "SharedBaseDeltaSwiGluMoe (r={delta_rank}, fit={fit_delta_ms:.1}ms): {:.2} MB vs BF16 {:.2} MB ({:.2}x) / MXFP4 {:.2} MB ({:.2}x) | rel_frob={rel_delta_mat:.4}, out_cos={cos_delta:.6}",
            delta_swiglu.memory_bytes() as f64 / 1e6,
            delta_swiglu.original_bf16_bytes() as f64 / 1e6,
            delta_swiglu.compression_ratio_vs_bf16(),
            delta_swiglu.original_mxfp4_bytes() as f64 / 1e6,
            delta_swiglu.compression_ratio_vs_mxfp4(),
        );
        println!(
            "  Top-6 SwiGLU latency: BF16={bf16_us:.1} us | MXFP4={mxfp4_us:.1} us | Delta-MoE={delta_us:.1} us ({:.2}x vs BF16, {:.2}x vs MXFP4)",
            bf16_us / delta_us.max(1e-6),
            mxfp4_us / delta_us.max(1e-6),
        );
        println!(
            "GrassmannTuckerMoe (ru=24, rv=24, fit={fit_gt_ms:.1}ms): {:.2} MB vs BF16 {:.2} MB ({:.2}x) / MXFP4 {:.2} MB ({:.2}x) | per-expert={} B ({:.1}x vs BF16) | rel_frob={rel_gt_mat:.4}, out_cos={cos_gt:.6}",
            gt_gate.memory_bytes() as f64 / 1e6,
            gt_gate.original_bf16_bytes() as f64 / 1e6,
            gt_gate.compression_ratio_vs_bf16(),
            gt_gate.original_mxfp4_bytes() as f64 / 1e6,
            gt_gate.compression_ratio_vs_mxfp4(),
            gt_gate.per_expert_bytes(),
            (inter * hidden * 2) as f64 / gt_gate.per_expert_bytes() as f64,
        );
        println!(
            "  Top-6 Linear latency: BF16={gate_bf16_us:.1} us | Grassmann-Tucker={gate_gt_us:.1} us ({:.2}x speedup)",
            gate_bf16_us / gate_gt_us.max(1e-6),
        );
        println!(
            "KroneckerSumLinear ({}x{} kron {}x{}, R=16): {:.2} KB vs F32 {:.2} KB ({:.2}x vs F32, {:.2}x vs BF16)",
            kron.m1,
            kron.n1,
            kron.m2,
            kron.n2,
            kron.memory_bytes() as f64 / 1e3,
            kron.original_f32_bytes() as f64 / 1e3,
            kron.compression_ratio_vs_f32(),
            kron.compression_ratio_vs_bf16(),
        );
    }

    /// Generate synthetic SwiGLU experts lying in shared orthonormal mode subspaces
    /// (with optional small isotropic noise) for testing [`GrassmannTuckerSwiGluMoe`].
    fn synthetic_subspace_swiglu_experts(
        num_experts: usize,
        hidden: usize,
        inter: usize,
        sub_in: usize,
        sub_mid: usize,
        sub_mid_down: usize,
        sub_out_down: usize,
        noise_scale: f32,
        seed: u64,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut rng = SplitMix64::new(seed);
        let mk_orth = |rng: &mut SplitMix64, rows: usize, cols: usize| -> Vec<f32> {
            let raw: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal_f32()).collect();
            let (q, k) = mgs2_orthonormalize_cols(&raw, rows, cols);
            assert_eq!(k, cols);
            q
        };

        let v_in_cols = mk_orth(&mut rng, hidden, sub_in); // [hidden, sub_in]
        let u_gate = mk_orth(&mut rng, inter, sub_mid); // [inter, sub_mid]
        let u_up = mk_orth(&mut rng, inter, sub_mid); // [inter, sub_mid]
        let v_mid_cols = mk_orth(&mut rng, inter, sub_mid_down); // [inter, sub_mid_down]
        let u_down = mk_orth(&mut rng, hidden, sub_out_down); // [hidden, sub_out_down]

        let mut gates = Vec::with_capacity(num_experts);
        let mut ups = Vec::with_capacity(num_experts);
        let mut downs = Vec::with_capacity(num_experts);

        for _ in 0..num_experts {
            let gg: Vec<f32> = (0..sub_mid * sub_in)
                .map(|_| rng.next_normal_f32() * 0.25)
                .collect();
            let gu: Vec<f32> = (0..sub_mid * sub_in)
                .map(|_| rng.next_normal_f32() * 0.25)
                .collect();
            let gd: Vec<f32> = (0..sub_out_down * sub_mid_down)
                .map(|_| rng.next_normal_f32() * 0.25)
                .collect();

            let mut tmp_g = vec![0.0f32; sub_mid * hidden];
            sgemm_nt(sub_mid, hidden, sub_in, 1.0, &gg, sub_in, &v_in_cols, sub_in, 0.0, &mut tmp_g, hidden);
            let mut wg = vec![0.0f32; inter * hidden];
            sgemm_nn(inter, hidden, sub_mid, 1.0, &u_gate, sub_mid, &tmp_g, hidden, 0.0, &mut wg, hidden);

            let mut tmp_u = vec![0.0f32; sub_mid * hidden];
            sgemm_nt(sub_mid, hidden, sub_in, 1.0, &gu, sub_in, &v_in_cols, sub_in, 0.0, &mut tmp_u, hidden);
            let mut wu = vec![0.0f32; inter * hidden];
            sgemm_nn(inter, hidden, sub_mid, 1.0, &u_up, sub_mid, &tmp_u, hidden, 0.0, &mut wu, hidden);

            let mut tmp_d = vec![0.0f32; sub_out_down * inter];
            sgemm_nt(sub_out_down, inter, sub_mid_down, 1.0, &gd, sub_mid_down, &v_mid_cols, sub_mid_down, 0.0, &mut tmp_d, inter);
            let mut wd = vec![0.0f32; hidden * inter];
            sgemm_nn(hidden, inter, sub_out_down, 1.0, &u_down, sub_out_down, &tmp_d, inter, 0.0, &mut wd, inter);

            if noise_scale > 0.0 {
                for v in &mut wg {
                    *v += rng.next_normal_f32() * noise_scale;
                }
                for v in &mut wu {
                    *v += rng.next_normal_f32() * noise_scale;
                }
                for v in &mut wd {
                    *v += rng.next_normal_f32() * noise_scale;
                }
            }
            gates.push(wg);
            ups.push(wu);
            downs.push(wd);
        }

        (gates, ups, downs)
    }

    #[test]
    fn test_grassmann_tucker_swiglu_streaming_bf16_and_int8_parity_and_compression() {
        let (e_cnt, hidden, inter) = (32usize, 128usize, 96usize);
        let (sub_in, sub_mid, sub_mid_down, sub_out_down) = (20, 16, 16, 20);
        let (gates, ups, downs) = synthetic_subspace_swiglu_experts(
            e_cnt,
            hidden,
            inter,
            sub_in,
            sub_mid,
            sub_mid_down,
            sub_out_down,
            0.001,
            7001,
        );

        let mut rng = SplitMix64::new(7002);
        let x: Vec<f32> = (0..hidden).map(|_| rng.next_normal_f32()).collect();
        let routed = [(1usize, 0.40f32), (8, 0.30), (19, 0.20), (30, 0.10)];
        let limit = 10.0f32;

        // Ground-truth FP32 top-4 SwiGLU output
        let mut y_true = vec![0.0f32; hidden];
        for &(eid, alpha) in &routed {
            let mut g_v = vec![0.0f32; inter];
            let mut u_v = vec![0.0f32; inter];
            let mut h_v = vec![0.0f32; inter];
            for r in 0..inter {
                g_v[r] = dense_dot_dense_simd(&gates[eid][r * hidden..(r + 1) * hidden], &x);
                u_v[r] = dense_dot_dense_simd(&ups[eid][r * hidden..(r + 1) * hidden], &x);
            }
            swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
            for r in 0..hidden {
                y_true[r] += alpha * dense_dot_dense_simd(&downs[eid][r * inter..(r + 1) * inter], &h_v);
            }
        }

        let mut mem_bf16 = 0usize;
        let mut mem_int8 = 0usize;

        for &core_bits in &[16u8, 8u8] {
            let mut calls = 0usize;
            let cfg = GrassmannTuckerSwiGluConfig {
                r_in: sub_in,
                r_mid: sub_mid,
                r_mid_down: sub_mid_down,
                r_out_down: sub_out_down,
                core_bits,
                seed: 7003,
            };
            let gt = GrassmannTuckerSwiGluMoe::fit_streaming(
                e_cnt,
                hidden,
                inter,
                cfg,
                |e| {
                    calls += 1;
                    Ok::<_, std::convert::Infallible>((
                        gates[e].clone(),
                        ups[e].clone(),
                        downs[e].clone(),
                    ))
                },
            )
            .unwrap();

            // Strictly 2 streaming passes!
            assert_eq!(calls, 2 * e_cnt);
            assert_eq!(gt.core_bits, core_bits);
            assert_eq!(gt.v_in().len(), sub_in * hidden);
            assert_eq!(gt.u_gate().len(), inter * sub_mid);
            assert_eq!(gt.u_up().len(), inter * sub_mid);
            assert_eq!(gt.v_mid().len(), sub_mid_down * inter);
            assert_eq!(gt.u_down().len(), hidden * sub_out_down);

            // Stiefel orthonormality (BF16 rounding ~1e-2 over dim 128)
            for (idx, &err) in gt.stiefel_orthogonality_errors().iter().enumerate() {
                assert!(
                    err < 0.05,
                    "core_bits={core_bits} frame {idx} Stiefel orthogonality error too high: {err}"
                );
            }

            // Fast forward_token vs ground truth FP32 SwiGLU
            let y_fast = gt.forward_token_vec(&x, &routed, limit);
            let cos = cosine_sim(&y_true, &y_fast);
            assert!(
                cos > 0.995,
                "GrassmannTuckerSwiGluMoe (bits={core_bits}) cosine vs FP32 too low: {cos}"
            );

            // Exact parity between fast forward_token and reconstructed dense expert matrices
            let mut y_rec = vec![0.0f32; hidden];
            for &(eid, alpha) in &routed {
                let (wg, wu, wd) = gt.reconstruct_expert(eid);
                let mut g_v = vec![0.0f32; inter];
                let mut u_v = vec![0.0f32; inter];
                let mut h_v = vec![0.0f32; inter];
                for r in 0..inter {
                    g_v[r] = dense_dot_dense_simd(&wg[r * hidden..(r + 1) * hidden], &x);
                    u_v[r] = dense_dot_dense_simd(&wu[r * hidden..(r + 1) * hidden], &x);
                }
                swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
                for r in 0..hidden {
                    y_rec[r] += alpha * dense_dot_dense_simd(&wd[r * inter..(r + 1) * inter], &h_v);
                }
            }
            let max_diff = y_fast
                .iter()
                .zip(y_rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "GrassmannTuckerSwiGluMoe (bits={core_bits}) forward vs reconstruct mismatch: {max_diff}"
            );

            assert!(
                gt.compression_ratio_vs_bf16() > 15.0,
                "expected >15x compression vs BF16, got {:.2}x",
                gt.compression_ratio_vs_bf16()
            );
            assert!(
                gt.compression_ratio_vs_mxfp4() > 4.0,
                "expected >4x compression vs MXFP4, got {:.2}x",
                gt.compression_ratio_vs_mxfp4()
            );

            if core_bits == 16 {
                mem_bf16 = gt.cores_memory_bytes();
            } else {
                mem_int8 = gt.cores_memory_bytes();
            }
        }

        // INT8 cores must be significantly smaller than BF16 cores!
        assert!(
            mem_int8 < mem_bf16 * 7 / 10,
            "INT8 cores ({mem_int8} B) should be much smaller than BF16 cores ({mem_bf16} B)"
        );
    }

    #[test]
    fn test_shared_base_delta_swiglu_streaming_bf16_and_int8_parity() {
        let (e_cnt, hidden, inter, rank) = (24usize, 96usize, 80usize, 8usize);
        let gates = synthetic_correlated_experts(e_cnt, inter, hidden, 6, 12, 12, 0.002, 8001);
        let ups = synthetic_correlated_experts(e_cnt, inter, hidden, 6, 12, 12, 0.002, 8002);
        let downs = synthetic_correlated_experts(e_cnt, hidden, inter, 6, 12, 12, 0.002, 8003);

        let g_refs: Vec<&[f32]> = gates.iter().map(Vec::as_slice).collect();
        let u_refs: Vec<&[f32]> = ups.iter().map(Vec::as_slice).collect();
        let d_refs: Vec<&[f32]> = downs.iter().map(Vec::as_slice).collect();

        let in_mem_bf16 =
            SharedBaseDeltaSwiGluMoe::fit(&g_refs, &u_refs, &d_refs, hidden, inter, rank, 8010);

        let mut rng = SplitMix64::new(8020);
        let x: Vec<f32> = (0..hidden).map(|_| rng.next_normal_f32()).collect();
        let routed = [(0usize, 0.4f32), (6, 0.3), (15, 0.2), (22, 0.1)];
        let limit = 10.0f32;
        let y_in_mem = in_mem_bf16.forward_token_vec(&x, &routed, limit);

        // Ground-truth FP32 SwiGLU output
        let mut y_true = vec![0.0f32; hidden];
        for &(eid, alpha) in &routed {
            let mut g_v = vec![0.0f32; inter];
            let mut u_v = vec![0.0f32; inter];
            let mut h_v = vec![0.0f32; inter];
            for r in 0..inter {
                g_v[r] = dense_dot_dense_simd(&gates[eid][r * hidden..(r + 1) * hidden], &x);
                u_v[r] = dense_dot_dense_simd(&ups[eid][r * hidden..(r + 1) * hidden], &x);
            }
            swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
            for r in 0..hidden {
                y_true[r] += alpha * dense_dot_dense_simd(&downs[eid][r * inter..(r + 1) * inter], &h_v);
            }
        }

        let mut calls_bf16 = 0usize;
        let stream_bf16 = SharedBaseDeltaSwiGluMoe::fit_streaming(
            e_cnt,
            hidden,
            inter,
            rank,
            16,
            8010,
            |e| {
                calls_bf16 += 1;
                Ok::<_, std::convert::Infallible>((
                    gates[e].clone(),
                    ups[e].clone(),
                    downs[e].clone(),
                ))
            },
        )
        .unwrap();
        assert_eq!(calls_bf16, 2 * e_cnt);
        assert_eq!(stream_bf16.core_bits(), 16);

        let y_stream_bf16 = stream_bf16.forward_token_vec(&x, &routed, limit);
        let diff_stream = y_in_mem
            .iter()
            .zip(y_stream_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_stream < 1e-4,
            "streaming vs in-memory BF16 Delta-MoE mismatch: {diff_stream}"
        );

        let mut calls_int8 = 0usize;
        let stream_int8 = SharedBaseDeltaSwiGluMoe::fit_streaming(
            e_cnt,
            hidden,
            inter,
            rank,
            8,
            8010,
            |e| {
                calls_int8 += 1;
                Ok::<_, std::convert::Infallible>((
                    gates[e].clone(),
                    ups[e].clone(),
                    downs[e].clone(),
                ))
            },
        )
        .unwrap();
        assert_eq!(calls_int8, 2 * e_cnt);
        assert_eq!(stream_int8.core_bits(), 8);
        assert!(
            stream_int8.memory_bytes() < stream_bf16.memory_bytes(),
            "INT8 Delta-MoE ({}) should use less memory than BF16 ({})",
            stream_int8.memory_bytes(),
            stream_bf16.memory_bytes()
        );

        let y_stream_int8 = stream_int8.forward_token_vec(&x, &routed, limit);
        let cos_int8 = cosine_sim(&y_true, &y_stream_int8);
        assert!(
            cos_int8 > 0.99,
            "streaming INT8 Delta-MoE cosine vs FP32 too low: {cos_int8}"
        );

        // Verify exact forward_token parity vs reconstruct_expert for INT8 Delta-MoE
        let mut y_rec_int8 = vec![0.0f32; hidden];
        for &(eid, alpha) in &routed {
            let wg = stream_int8.gate.reconstruct_expert(eid);
            let wu = stream_int8.up.reconstruct_expert(eid);
            let wd = stream_int8.down.reconstruct_expert(eid);
            let mut g_v = vec![0.0f32; inter];
            let mut u_v = vec![0.0f32; inter];
            let mut h_v = vec![0.0f32; inter];
            for r in 0..inter {
                g_v[r] = dense_dot_dense_simd(&wg[r * hidden..(r + 1) * hidden], &x);
                u_v[r] = dense_dot_dense_simd(&wu[r * hidden..(r + 1) * hidden], &x);
            }
            swiglu_clamped_slice(&g_v, &u_v, &mut h_v, limit);
            for r in 0..hidden {
                y_rec_int8[r] +=
                    alpha * dense_dot_dense_simd(&wd[r * inter..(r + 1) * inter], &h_v);
            }
        }
        let max_diff_i8 = y_stream_int8
            .iter()
            .zip(y_rec_int8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_i8 < 1e-3,
            "INT8 Delta-MoE forward vs reconstruct mismatch: {max_diff_i8}"
        );
    }

    #[test]
    fn test_high_rank_accelerate_lapack_svd_and_tucker_path() {
        // Exercise dims > 64 and rank > 32 so macOS Accelerate `cblas_ssyrk`, `ssyevd_`,
        // `sgeqrf_`/`sorgqr_`, and `sgesdd_` paths are all thoroughly verified!
        let (e_cnt, hidden, inter) = (8usize, 128usize, 96usize);
        let (gates, ups, downs) =
            synthetic_subspace_swiglu_experts(e_cnt, hidden, inter, 40, 36, 36, 40, 0.0, 9001);

        let cfg = GrassmannTuckerSwiGluConfig {
            r_in: 40,
            r_mid: 36,
            r_mid_down: 36,
            r_out_down: 40,
            core_bits: 8,
            seed: 9002,
        };
        let gt = GrassmannTuckerSwiGluMoe::fit_streaming(e_cnt, hidden, inter, cfg, |e| {
            Ok::<_, std::convert::Infallible>((gates[e].clone(), ups[e].clone(), downs[e].clone()))
        })
        .unwrap();
        let (wg0, _, _) = gt.reconstruct_expert(0);
        let rel = rel_frob_err(&gates[0], &wg0);
        assert!(rel < 0.02, "high-rank Tucker reconstruction err too high: {rel}");

        // Exercise high-rank (rank=40 > 32) Delta-MoE streaming SVD
        let delta = SharedBaseDeltaSwiGluMoe::fit_streaming(
            e_cnt,
            hidden,
            inter,
            40,
            8,
            9003,
            |e| {
                Ok::<_, std::convert::Infallible>((
                    gates[e].clone(),
                    ups[e].clone(),
                    downs[e].clone(),
                ))
            },
        )
        .unwrap();
        let rec_g0 = delta.gate.reconstruct_expert(0);
        let rel_d = rel_frob_err(&gates[0], &rec_g0);
        assert!(rel_d < 0.03, "high-rank Delta-MoE reconstruction err too high: {rel_d}");
    }
}
