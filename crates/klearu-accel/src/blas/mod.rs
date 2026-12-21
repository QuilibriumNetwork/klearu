//! Fast CPU single-precision matrix multiplication (`SGEMM`) shared across
//! `klearu-llm`, `klearu-vision`, `klearu-core`, and `klearu-dejavu`.
//!
//! On macOS, links Apple's `Accelerate.framework` (`cblas_sgemm`, AMX coprocessor)
//! with zero extra Cargo dependencies. On other targets, runs a tiled SIMD
//! fallback built on [`crate::simd::gemv_4rows_simd`] / [`crate::simd::axpy_simd`].

#[cfg(target_os = "macos")]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            transa: i32,
            transb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_raw(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS },
                if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS },
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda as i32,
                b.as_ptr(),
                ldb as i32,
                beta,
                c.as_mut_ptr(),
                ldc as i32,
            );
        }
    }
}

/// Row-major `C[m, n] = alpha * A[m, k] * B[n, k]^T + beta * C[m, n]`.
///
/// `a` has row stride `lda >= k`, `b` has row stride `ldb >= k`, `c` has row stride `ldc >= n`.
/// Works directly with [`crate::memory::ContiguousWeightStore`] by passing `ldb = store.stride()`!
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nt(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(lda >= k && ldb >= k && ldc >= n);
    debug_assert!(a.len() >= (m - 1) * lda + k);
    debug_assert!(b.len() >= (n - 1) * ldb + k);
    debug_assert!(c.len() >= (m - 1) * ldc + n);

    if k == 0 {
        for r in 0..m {
            let crow = &mut c[r * ldc..r * ldc + n];
            if beta == 0.0 {
                crow.fill(0.0);
            } else {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
        }
        return;
    }

    #[cfg(target_os = "macos")]
    {
        accelerate::sgemm_raw(false, true, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }

    #[cfg(not(target_os = "macos"))]
    {
        use crate::simd::{dense_dot_dense_simd, gemv_4rows_simd};
        for r in 0..m {
            let arow = &a[r * lda..r * lda + k];
            let crow = &mut c[r * ldc..r * ldc + n];
            let quads = n / 4;
            for q in 0..quads {
                let col = q * 4;
                let dots = gemv_4rows_simd(
                    &b[col * ldb..col * ldb + k],
                    &b[(col + 1) * ldb..(col + 1) * ldb + k],
                    &b[(col + 2) * ldb..(col + 2) * ldb + k],
                    &b[(col + 3) * ldb..(col + 3) * ldb + k],
                    arow,
                );
                for j in 0..4 {
                    let prev = if beta == 0.0 { 0.0 } else { crow[col + j] * beta };
                    crow[col + j] = prev + alpha * dots[j];
                }
            }
            for col in (quads * 4)..n {
                let d = dense_dot_dense_simd(arow, &b[col * ldb..col * ldb + k]);
                let prev = if beta == 0.0 { 0.0 } else { crow[col] * beta };
                crow[col] = prev + alpha * d;
            }
        }
    }
}

/// Row-major `C[m, n] = alpha * A[m, k] * B[k, n] + beta * C[m, n]`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(lda >= k && ldb >= n && ldc >= n);
    debug_assert!(a.len() >= (m - 1) * lda + k);
    debug_assert!(b.len() >= (k - 1) * ldb + n || k == 0);
    debug_assert!(c.len() >= (m - 1) * ldc + n);

    if k == 0 {
        for r in 0..m {
            let crow = &mut c[r * ldc..r * ldc + n];
            if beta == 0.0 {
                crow.fill(0.0);
            } else {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
        }
        return;
    }

    #[cfg(target_os = "macos")]
    {
        accelerate::sgemm_raw(false, false, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }

    #[cfg(not(target_os = "macos"))]
    {
        use crate::simd::axpy_simd;
        for r in 0..m {
            let arow = &a[r * lda..r * lda + k];
            let crow = &mut c[r * ldc..r * ldc + n];
            if beta == 0.0 {
                crow.fill(0.0);
            } else {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
            for kk in 0..k {
                let scale = alpha * arow[kk];
                if scale != 0.0 {
                    axpy_simd(crow, &b[kk * ldb..kk * ldb + n], scale);
                }
            }
        }
    }
}

/// Row-major `C[m, n] = alpha * A[k, m]^T * B[k, n] + beta * C[m, n]`.
///
/// Ideal for weight-gradient accumulation (`dW[out, in] = dY[batch, out]^T * X[batch, in]`)
/// without transposing `A`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_tn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(lda >= m && ldb >= n && ldc >= n);
    debug_assert!(a.len() >= (k - 1) * lda + m || k == 0);
    debug_assert!(b.len() >= (k - 1) * ldb + n || k == 0);
    debug_assert!(c.len() >= (m - 1) * ldc + n);

    if k == 0 {
        for r in 0..m {
            let crow = &mut c[r * ldc..r * ldc + n];
            if beta == 0.0 {
                crow.fill(0.0);
            } else {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
        }
        return;
    }

    #[cfg(target_os = "macos")]
    {
        accelerate::sgemm_raw(true, false, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }

    #[cfg(not(target_os = "macos"))]
    {
        use crate::simd::axpy_simd;
        for r in 0..m {
            let crow = &mut c[r * ldc..r * ldc + n];
            if beta == 0.0 {
                crow.fill(0.0);
            } else {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
        }
        for kk in 0..k {
            let arow = &a[kk * lda..kk * lda + m];
            let brow = &b[kk * ldb..kk * ldb + n];
            for r in 0..m {
                let scale = alpha * arow[r];
                if scale != 0.0 {
                    axpy_simd(&mut c[r * ldc..r * ldc + n], brow, scale);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::ContiguousWeightStore;

    #[test]
    fn test_sgemm_nt_with_strided_store() {
        let (m, n, k) = (7, 11, 19);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.13).sin()).collect();
        let b_flat: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.21).cos()).collect();
        let b_store = ContiguousWeightStore::from_row_major(n, k, &b_flat);

        let mut c = vec![0.0f32; m * n];
        sgemm_nt(m, n, k, 1.0, &a, k, b_store.as_raw_slice(), b_store.stride(), 0.0, &mut c, n);

        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|kk| a[r * k + kk] * b_flat[col * k + kk]).sum();
                assert!((c[r * n + col] - want).abs() < 1e-4, "r={r} col={col}");
            }
        }
    }

    #[test]
    fn test_sgemm_nn_matches_reference() {
        let (m, n, k) = (5, 9, 13);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.17).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.29).cos()).collect();
        let mut c = vec![1.0f32; m * n];
        sgemm_nn(m, n, k, 2.0, &a, k, &b, n, 0.5, &mut c, n);

        for r in 0..m {
            for col in 0..n {
                let dot: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + col]).sum();
                let want = 2.0 * dot + 0.5;
                assert!((c[r * n + col] - want).abs() < 1e-4, "r={r} col={col}");
            }
        }
    }

    #[test]
    fn test_sgemm_tn_matches_reference() {
        let (m, n, k) = (6, 8, 11);
        let a: Vec<f32> = (0..k * m).map(|i| (i as f32 * 0.19).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.23).cos()).collect();
        let mut c = vec![0.25f32; m * n];
        sgemm_tn(m, n, k, 1.5, &a, m, &b, n, 0.5, &mut c, n);

        for r in 0..m {
            for col in 0..n {
                let dot: f32 = (0..k).map(|kk| a[kk * m + r] * b[kk * n + col]).sum();
                let want = 1.5 * dot + 0.125;
                assert!((c[r * n + col] - want).abs() < 1e-4, "r={r} col={col}");
            }
        }
    }
}
