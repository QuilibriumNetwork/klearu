//! SIMD-accelerated operations for sparse and dense linear algebra.
//!
//! Provides runtime feature detection on x86_64 and compile-time dispatch on
//! aarch64 to select the fastest available implementation, with full bounds
//! safety on all safe public entry points.

// ---------------------------------------------------------------------------
// Sparse dot product: indices/values against a dense vector
// ---------------------------------------------------------------------------

/// SIMD-accelerated sparse dot product with a dense vector.
///
/// Gathers values from `dense` at positions given by `indices`, multiplies
/// element-wise with `values`, and returns the sum.
///
/// # Panics
///
/// Panics if `indices.len() != values.len()` or if any index is `>= dense.len()`.
pub fn sparse_dot_dense_simd(indices: &[u32], values: &[f32], dense: &[f32]) -> f32 {
    assert_eq!(indices.len(), values.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && dense.len() <= i32::MAX as usize
        {
            // Verify every index is in-bounds before entering unchecked AVX2 gather
            // (which also sign-extends i32 indices, so dense.len() <= i32::MAX guarantees
            // all valid u32 indices are non-negative as i32).
            let dlen = dense.len();
            assert!(
                indices.iter().all(|&idx| (idx as usize) < dlen),
                "sparse_dot_dense_simd: index out of bounds (dense.len() = {dlen})",
            );
            return unsafe { sparse_dot_dense_avx2(indices, values, dense) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { sparse_dot_dense_neon(indices, values, dense) };
    }

    #[allow(unreachable_code)]
    sparse_dot_dense_scalar(indices, values, dense)
}

/// Scalar fallback for sparse dot product.
pub fn sparse_dot_dense_scalar(indices: &[u32], values: &[f32], dense: &[f32]) -> f32 {
    assert_eq!(indices.len(), values.len());
    let mut sum = 0.0f32;
    for (i, &idx) in indices.iter().enumerate() {
        sum += values[i] * dense[idx as usize];
    }
    sum
}

// ---------------------------------------------------------------------------
// Dense dot product
// ---------------------------------------------------------------------------

/// SIMD-accelerated dot product of two dense vectors.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dense_dot_dense_simd(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dense_dot_dense_avx2(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dense_dot_dense_neon(a, b) };
    }

    #[allow(unreachable_code)]
    dense_dot_dense_scalar(a, b)
}

/// Scalar fallback for dense dot product.
pub fn dense_dot_dense_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Squared L2 norm `sum_i x[i]^2` using SIMD dot product.
#[inline]
pub fn l2_norm_sq_simd(x: &[f32]) -> f32 {
    dense_dot_dense_simd(x, x)
}

// ---------------------------------------------------------------------------
// 4-row tiled GEMV dot product (shares `x` loads across 4 weight rows)
// ---------------------------------------------------------------------------

/// Compute four dot products `[r0·x, r1·x, r2·x, r3·x]` in a single pass over `x`,
/// cutting L1 loads of `x` by 4× and amortizing CPUID dispatch.
///
/// # Panics
///
/// Panics if any row slice length differs from `x.len()`.
#[inline]
pub fn gemv_4rows_simd(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], x: &[f32]) -> [f32; 4] {
    let n = x.len();
    assert_eq!(r0.len(), n);
    assert_eq!(r1.len(), n);
    assert_eq!(r2.len(), n);
    assert_eq!(r3.len(), n);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { gemv_4rows_avx2(r0, r1, r2, r3, x) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { gemv_4rows_neon(r0, r1, r2, r3, x) };
    }

    #[allow(unreachable_code)]
    [
        dense_dot_dense_scalar(r0, x),
        dense_dot_dense_scalar(r1, x),
        dense_dot_dense_scalar(r2, x),
        dense_dot_dense_scalar(r3, x),
    ]
}

// ---------------------------------------------------------------------------
// AXPY: y[i] += alpha * x[i] (contiguous SIMD FMA for transposed down/o_proj)
// ---------------------------------------------------------------------------

/// SIMD-accelerated AXPY: `y[i] += alpha * x[i]` for all `i`.
///
/// Essential for fast sparse transposed `down_proj` / `o_proj` accumulation
/// and attention weighted-V accumulation.
///
/// # Panics
///
/// Panics if `y.len() != x.len()`.
#[inline]
pub fn axpy_simd(y: &mut [f32], x: &[f32], alpha: f32) {
    assert_eq!(y.len(), x.len());
    if alpha == 0.0 || y.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_avx2(y, x, alpha) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe { axpy_neon(y, x, alpha) };
        return;
    }

    #[allow(unreachable_code)]
    axpy_scalar(y, x, alpha);
}

/// Scalar fallback for AXPY: `y[i] += alpha * x[i]`.
pub fn axpy_scalar(y: &mut [f32], x: &[f32], alpha: f32) {
    assert_eq!(y.len(), x.len());
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Register-resident sparse column-panel FP32 accumulation:
/// `out64[j] = sum_i values[i] * panel[active_cols[i] * 64 + j]` for `j in 0..64`.
///
/// Designed for tiled `[out_features / 64][in_features][64]` weight layouts where
/// all 64 accumulators stay in SIMD registers (16 NEON / 8 AVX2 registers) across
/// the entire active-column loop with zero L1 write traffic.
#[inline]
pub fn f32_panel64_sparse_axpy_simd(
    panel: &[f32],
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    assert_eq!(panel.len() % 64, 0, "panel length must be a multiple of 64");
    assert_eq!(active_cols.len(), values.len());
    let max_cols = panel.len() / 64;
    for &col in active_cols {
        assert!(col < max_cols, "active column {col} out of range ({max_cols})");
    }
    if active_cols.is_empty() {
        out64.fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { f32_panel64_sparse_axpy_avx2(panel, active_cols, values, out64) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { f32_panel64_sparse_axpy_neon(panel, active_cols, values, out64) };
        return;
    }

    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        for (&col, &val) in active_cols.iter().zip(values.iter()) {
            if val != 0.0 {
                let row = &panel[col * 64..col * 64 + 64];
                for j in 0..64 {
                    out64[j] += val * row[j];
                }
            }
        }
    }
}

/// Register-resident TEAL sparse-input column-panel FP32 accumulation:
/// `out64[j] = sum_{col in active_cols} input[col] * panel[col * 64 + j]`.
#[inline]
pub fn f32_panel64_sparse_input_simd(
    panel: &[f32],
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    assert_eq!(panel.len() % 64, 0, "panel length must be a multiple of 64");
    let max_cols = (panel.len() / 64).min(input.len());
    for &col in active_cols {
        assert!(col < max_cols, "active column {col} out of range ({max_cols})");
    }
    if active_cols.is_empty() {
        out64.fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { f32_panel64_sparse_input_avx2(panel, active_cols, input, out64) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { f32_panel64_sparse_input_neon(panel, active_cols, input, out64) };
        return;
    }

    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        for &col in active_cols {
            let val = input[col];
            if val != 0.0 {
                let row = &panel[col * 64..col * 64 + 64];
                for j in 0..64 {
                    out64[j] += val * row[j];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scatter-add: add scaled values into a dense buffer at given indices
// ---------------------------------------------------------------------------

/// Bounds-checked scatter-add: for each `(indices[i], values[i])`, performs
/// `dense[indices[i]] += values[i] * scale`.
///
/// # Panics
///
/// Panics if `indices.len() != values.len()` or if any index is `>= dense.len()`.
pub fn scatter_add_simd(indices: &[u32], values: &[f32], dense: &mut [f32], scale: f32) {
    assert_eq!(indices.len(), values.len());

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            scatter_add_neon(indices, values, dense, scale);
        }
        return;
    }

    // On x86_64 (and other architectures), AVX2 has no scatter instruction and
    // spilling a __m256 to a stack array causes store-to-load forwarding stalls.
    // A 4-way unrolled bounds-checked loop hides latency cleanly with zero UB.
    #[allow(unreachable_code)]
    scatter_add_unrolled(indices, values, dense, scale);
}

/// Scalar fallback for scatter-add.
pub fn scatter_add_scalar(indices: &[u32], values: &[f32], dense: &mut [f32], scale: f32) {
    assert_eq!(indices.len(), values.len());
    for (i, &idx) in indices.iter().enumerate() {
        dense[idx as usize] += values[i] * scale;
    }
}

#[inline]
fn scatter_add_unrolled(indices: &[u32], values: &[f32], dense: &mut [f32], scale: f32) {
    let n = indices.len();
    let chunks = n / 4;
    for c in 0..chunks {
        let o = c * 4;
        let i0 = indices[o] as usize;
        let i1 = indices[o + 1] as usize;
        let i2 = indices[o + 2] as usize;
        let i3 = indices[o + 3] as usize;
        dense[i0] += values[o] * scale;
        dense[i1] += values[o + 1] * scale;
        dense[i2] += values[o + 2] * scale;
        dense[i3] += values[o + 3] * scale;
    }
    for i in (chunks * 4)..n {
        dense[indices[i] as usize] += values[i] * scale;
    }
}

// ===========================================================================
// x86_64 AVX2 implementations
// ===========================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Horizontal sum of all 8 lanes of a `__m256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_avx2(v: __m256) -> f32 {
    let high128 = _mm256_extractf128_ps(v, 1);
    let low128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(low128, high128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let result = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(result)
}

/// SAFETY: Caller must guarantee `indices.len() == values.len()`, `dense.len() <= i32::MAX`,
/// and every `idx` in `indices` satisfies `(idx as usize) < dense.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_dot_dense_avx2(indices: &[u32], values: &[f32], dense: &[f32]) -> f32 {
    let n = indices.len();
    let chunks = n / 8;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut c = 0usize;
    while c + 2 <= chunks {
        let off0 = c * 8;
        let off1 = off0 + 8;
        let idx0 = _mm256_loadu_si256(indices.as_ptr().add(off0) as *const __m256i);
        let idx1 = _mm256_loadu_si256(indices.as_ptr().add(off1) as *const __m256i);
        let g0 = _mm256_i32gather_ps::<4>(dense.as_ptr(), idx0);
        let g1 = _mm256_i32gather_ps::<4>(dense.as_ptr(), idx1);
        let v0 = _mm256_loadu_ps(values.as_ptr().add(off0));
        let v1 = _mm256_loadu_ps(values.as_ptr().add(off1));
        acc0 = _mm256_fmadd_ps(v0, g0, acc0);
        acc1 = _mm256_fmadd_ps(v1, g1, acc1);
        c += 2;
    }
    if c < chunks {
        let offset = c * 8;
        let idx = _mm256_loadu_si256(indices.as_ptr().add(offset) as *const __m256i);
        let gathered = _mm256_i32gather_ps::<4>(dense.as_ptr(), idx);
        let vals = _mm256_loadu_ps(values.as_ptr().add(offset));
        acc0 = _mm256_fmadd_ps(vals, gathered, acc0);
    }

    let mut sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for i in (chunks * 8)..n {
        sum += values[i] * dense[indices[i] as usize];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_dot_dense_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // 4-accumulator (32 floats/iter) unroll saturates 2x FMA x 4-cycle latency pipelines.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut offset = 0usize;
    while offset + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset)), _mm256_loadu_ps(b_ptr.add(offset)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset + 8)), _mm256_loadu_ps(b_ptr.add(offset + 8)), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset + 16)), _mm256_loadu_ps(b_ptr.add(offset + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset + 24)), _mm256_loadu_ps(b_ptr.add(offset + 24)), acc3);
        offset += 32;
    }
    if offset + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset)), _mm256_loadu_ps(b_ptr.add(offset)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset + 8)), _mm256_loadu_ps(b_ptr.add(offset + 8)), acc1);
        offset += 16;
    }
    if offset + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(offset)), _mm256_loadu_ps(b_ptr.add(offset)), acc0);
        offset += 8;
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let mut sum = hsum_avx2(_mm256_add_ps(sum01, sum23));

    while offset < n {
        sum += *a_ptr.add(offset) * *b_ptr.add(offset);
        offset += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_4rows_avx2(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], x: &[f32]) -> [f32; 4] {
    let n = x.len();
    let (p0, p1, p2, p3, px) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr(), x.as_ptr());
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut offset = 0usize;
    while offset + 8 <= n {
        let vx = _mm256_loadu_ps(px.add(offset));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(offset)), vx, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(offset)), vx, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(offset)), vx, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(offset)), vx, a3);
        offset += 8;
    }
    let mut out = [hsum_avx2(a0), hsum_avx2(a1), hsum_avx2(a2), hsum_avx2(a3)];
    while offset < n {
        let xv = *px.add(offset);
        out[0] += *p0.add(offset) * xv;
        out[1] += *p1.add(offset) * xv;
        out[2] += *p2.add(offset) * xv;
        out[3] += *p3.add(offset) * xv;
        offset += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f32], x: &[f32], alpha: f32) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let va = _mm256_set1_ps(alpha);

    let mut offset = 0usize;
    while offset + 32 <= n {
        let y0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(offset)), _mm256_loadu_ps(yp.add(offset)));
        let y1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(offset + 8)), _mm256_loadu_ps(yp.add(offset + 8)));
        let y2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(offset + 16)), _mm256_loadu_ps(yp.add(offset + 16)));
        let y3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(offset + 24)), _mm256_loadu_ps(yp.add(offset + 24)));
        _mm256_storeu_ps(yp.add(offset), y0);
        _mm256_storeu_ps(yp.add(offset + 8), y1);
        _mm256_storeu_ps(yp.add(offset + 16), y2);
        _mm256_storeu_ps(yp.add(offset + 24), y3);
        offset += 32;
    }
    while offset + 8 <= n {
        let y0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(offset)), _mm256_loadu_ps(yp.add(offset)));
        _mm256_storeu_ps(yp.add(offset), y0);
        offset += 8;
    }
    while offset < n {
        *yp.add(offset) += alpha * *xp.add(offset);
        offset += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_panel64_sparse_axpy_avx2(
    panel: &[f32],
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    let base = panel.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();

    for (&col, &val) in active_cols.iter().zip(values.iter()) {
        if val == 0.0 {
            continue;
        }
        let p = base.add(col * 64);
        let va = _mm256_set1_ps(val);
        a0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p), a0);
        a1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(8)), a1);
        a2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(16)), a2);
        a3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(24)), a3);
        a4 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(32)), a4);
        a5 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(40)), a5);
        a6 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(48)), a6);
        a7 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(56)), a7);
    }

    let op = out64.as_mut_ptr();
    _mm256_storeu_ps(op, a0);
    _mm256_storeu_ps(op.add(8), a1);
    _mm256_storeu_ps(op.add(16), a2);
    _mm256_storeu_ps(op.add(24), a3);
    _mm256_storeu_ps(op.add(32), a4);
    _mm256_storeu_ps(op.add(40), a5);
    _mm256_storeu_ps(op.add(48), a6);
    _mm256_storeu_ps(op.add(56), a7);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_panel64_sparse_input_avx2(
    panel: &[f32],
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    let base = panel.as_ptr();
    let in_ptr = input.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();

    for &col in active_cols {
        let val = *in_ptr.add(col);
        if val == 0.0 {
            continue;
        }
        let p = base.add(col * 64);
        let va = _mm256_set1_ps(val);
        a0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p), a0);
        a1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(8)), a1);
        a2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(16)), a2);
        a3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(24)), a3);
        a4 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(32)), a4);
        a5 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(40)), a5);
        a6 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(48)), a6);
        a7 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p.add(56)), a7);
    }

    let op = out64.as_mut_ptr();
    _mm256_storeu_ps(op, a0);
    _mm256_storeu_ps(op.add(8), a1);
    _mm256_storeu_ps(op.add(16), a2);
    _mm256_storeu_ps(op.add(24), a3);
    _mm256_storeu_ps(op.add(32), a4);
    _mm256_storeu_ps(op.add(40), a5);
    _mm256_storeu_ps(op.add(48), a6);
    _mm256_storeu_ps(op.add(56), a7);
}

// ===========================================================================
// aarch64 NEON implementations
// ===========================================================================

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Horizontal sum of a NEON `float32x4_t`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn hsum_neon(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

#[cfg(target_arch = "aarch64")]
unsafe fn sparse_dot_dense_neon(indices: &[u32], values: &[f32], dense: &[f32]) -> f32 {
    let n = indices.len();
    let chunks = n / 4;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);

    let mut c = 0usize;
    while c + 2 <= chunks {
        let o0 = c * 4;
        let o1 = o0 + 4;
        let g0 = vld1q_f32(
            [
                dense[indices[o0] as usize],
                dense[indices[o0 + 1] as usize],
                dense[indices[o0 + 2] as usize],
                dense[indices[o0 + 3] as usize],
            ]
            .as_ptr(),
        );
        let g1 = vld1q_f32(
            [
                dense[indices[o1] as usize],
                dense[indices[o1 + 1] as usize],
                dense[indices[o1 + 2] as usize],
                dense[indices[o1 + 3] as usize],
            ]
            .as_ptr(),
        );
        acc0 = vfmaq_f32(acc0, vld1q_f32(values.as_ptr().add(o0)), g0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(values.as_ptr().add(o1)), g1);
        c += 2;
    }
    if c < chunks {
        let offset = c * 4;
        let g = vld1q_f32(
            [
                dense[indices[offset] as usize],
                dense[indices[offset + 1] as usize],
                dense[indices[offset + 2] as usize],
                dense[indices[offset + 3] as usize],
            ]
            .as_ptr(),
        );
        let vals = vld1q_f32(values.as_ptr().add(offset));
        acc0 = vfmaq_f32(acc0, vals, g);
    }

    let mut sum = hsum_neon(vaddq_f32(acc0, acc1));
    for i in (chunks * 4)..n {
        sum += values[i] * dense[indices[i] as usize];
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn dense_dot_dense_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // 4-accumulator (16 floats/iter) unroll saturates Apple Silicon Firestorm's
    // 4× 128-bit NEON FMA pipelines and hides 3-cycle FMA latency.
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut offset = 0usize;
    while offset + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(offset)), vld1q_f32(b_ptr.add(offset)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a_ptr.add(offset + 4)), vld1q_f32(b_ptr.add(offset + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a_ptr.add(offset + 8)), vld1q_f32(b_ptr.add(offset + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a_ptr.add(offset + 12)), vld1q_f32(b_ptr.add(offset + 12)));
        offset += 16;
    }

    if offset + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(offset)), vld1q_f32(b_ptr.add(offset)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a_ptr.add(offset + 4)), vld1q_f32(b_ptr.add(offset + 4)));
        offset += 8;
    }
    if offset + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a_ptr.add(offset)), vld1q_f32(b_ptr.add(offset)));
        offset += 4;
    }

    let sum01 = vaddq_f32(acc0, acc1);
    let sum23 = vaddq_f32(acc2, acc3);
    let mut sum = vaddvq_f32(vaddq_f32(sum01, sum23));

    while offset < n {
        sum += *a_ptr.add(offset) * *b_ptr.add(offset);
        offset += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_4rows_neon(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], x: &[f32]) -> [f32; 4] {
    let n = x.len();
    let (p0, p1, p2, p3, px) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr(), x.as_ptr());

    let mut a0_lo = vdupq_n_f32(0.0);
    let mut a1_lo = vdupq_n_f32(0.0);
    let mut a2_lo = vdupq_n_f32(0.0);
    let mut a3_lo = vdupq_n_f32(0.0);
    let mut a0_hi = vdupq_n_f32(0.0);
    let mut a1_hi = vdupq_n_f32(0.0);
    let mut a2_hi = vdupq_n_f32(0.0);
    let mut a3_hi = vdupq_n_f32(0.0);

    let mut offset = 0usize;
    while offset + 8 <= n {
        let vx0 = vld1q_f32(px.add(offset));
        let vx1 = vld1q_f32(px.add(offset + 4));
        a0_lo = vfmaq_f32(a0_lo, vld1q_f32(p0.add(offset)), vx0);
        a1_lo = vfmaq_f32(a1_lo, vld1q_f32(p1.add(offset)), vx0);
        a2_lo = vfmaq_f32(a2_lo, vld1q_f32(p2.add(offset)), vx0);
        a3_lo = vfmaq_f32(a3_lo, vld1q_f32(p3.add(offset)), vx0);

        a0_hi = vfmaq_f32(a0_hi, vld1q_f32(p0.add(offset + 4)), vx1);
        a1_hi = vfmaq_f32(a1_hi, vld1q_f32(p1.add(offset + 4)), vx1);
        a2_hi = vfmaq_f32(a2_hi, vld1q_f32(p2.add(offset + 4)), vx1);
        a3_hi = vfmaq_f32(a3_hi, vld1q_f32(p3.add(offset + 4)), vx1);
        offset += 8;
    }
    if offset + 4 <= n {
        let vx0 = vld1q_f32(px.add(offset));
        a0_lo = vfmaq_f32(a0_lo, vld1q_f32(p0.add(offset)), vx0);
        a1_lo = vfmaq_f32(a1_lo, vld1q_f32(p1.add(offset)), vx0);
        a2_lo = vfmaq_f32(a2_lo, vld1q_f32(p2.add(offset)), vx0);
        a3_lo = vfmaq_f32(a3_lo, vld1q_f32(p3.add(offset)), vx0);
        offset += 4;
    }

    let mut out = [
        vaddvq_f32(vaddq_f32(a0_lo, a0_hi)),
        vaddvq_f32(vaddq_f32(a1_lo, a1_hi)),
        vaddvq_f32(vaddq_f32(a2_lo, a2_hi)),
        vaddvq_f32(vaddq_f32(a3_lo, a3_hi)),
    ];
    while offset < n {
        let xv = *px.add(offset);
        out[0] += *p0.add(offset) * xv;
        out[1] += *p1.add(offset) * xv;
        out[2] += *p2.add(offset) * xv;
        out[3] += *p3.add(offset) * xv;
        offset += 1;
    }
    out
}

#[cfg(target_arch = "aarch64")]
unsafe fn axpy_neon(y: &mut [f32], x: &[f32], alpha: f32) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let va = vdupq_n_f32(alpha);

    let mut offset = 0usize;
    while offset + 16 <= n {
        let y0 = vfmaq_f32(vld1q_f32(yp.add(offset)), va, vld1q_f32(xp.add(offset)));
        let y1 = vfmaq_f32(vld1q_f32(yp.add(offset + 4)), va, vld1q_f32(xp.add(offset + 4)));
        let y2 = vfmaq_f32(vld1q_f32(yp.add(offset + 8)), va, vld1q_f32(xp.add(offset + 8)));
        let y3 = vfmaq_f32(vld1q_f32(yp.add(offset + 12)), va, vld1q_f32(xp.add(offset + 12)));
        vst1q_f32(yp.add(offset), y0);
        vst1q_f32(yp.add(offset + 4), y1);
        vst1q_f32(yp.add(offset + 8), y2);
        vst1q_f32(yp.add(offset + 12), y3);
        offset += 16;
    }
    if offset + 8 <= n {
        let y0 = vfmaq_f32(vld1q_f32(yp.add(offset)), va, vld1q_f32(xp.add(offset)));
        let y1 = vfmaq_f32(vld1q_f32(yp.add(offset + 4)), va, vld1q_f32(xp.add(offset + 4)));
        vst1q_f32(yp.add(offset), y0);
        vst1q_f32(yp.add(offset + 4), y1);
        offset += 8;
    }
    if offset + 4 <= n {
        let y0 = vfmaq_f32(vld1q_f32(yp.add(offset)), va, vld1q_f32(xp.add(offset)));
        vst1q_f32(yp.add(offset), y0);
        offset += 4;
    }
    while offset < n {
        *yp.add(offset) += alpha * *xp.add(offset);
        offset += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn f32_panel64_sparse_axpy_neon(
    panel: &[f32],
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    let base = panel.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut a8 = vdupq_n_f32(0.0);
    let mut a9 = vdupq_n_f32(0.0);
    let mut a10 = vdupq_n_f32(0.0);
    let mut a11 = vdupq_n_f32(0.0);
    let mut a12 = vdupq_n_f32(0.0);
    let mut a13 = vdupq_n_f32(0.0);
    let mut a14 = vdupq_n_f32(0.0);
    let mut a15 = vdupq_n_f32(0.0);

    for (&col, &val) in active_cols.iter().zip(values.iter()) {
        if val == 0.0 {
            continue;
        }
        let p = base.add(col * 64);
        let va = vdupq_n_f32(val);
        a0 = vfmaq_f32(a0, va, vld1q_f32(p));
        a1 = vfmaq_f32(a1, va, vld1q_f32(p.add(4)));
        a2 = vfmaq_f32(a2, va, vld1q_f32(p.add(8)));
        a3 = vfmaq_f32(a3, va, vld1q_f32(p.add(12)));
        a4 = vfmaq_f32(a4, va, vld1q_f32(p.add(16)));
        a5 = vfmaq_f32(a5, va, vld1q_f32(p.add(20)));
        a6 = vfmaq_f32(a6, va, vld1q_f32(p.add(24)));
        a7 = vfmaq_f32(a7, va, vld1q_f32(p.add(28)));
        a8 = vfmaq_f32(a8, va, vld1q_f32(p.add(32)));
        a9 = vfmaq_f32(a9, va, vld1q_f32(p.add(36)));
        a10 = vfmaq_f32(a10, va, vld1q_f32(p.add(40)));
        a11 = vfmaq_f32(a11, va, vld1q_f32(p.add(44)));
        a12 = vfmaq_f32(a12, va, vld1q_f32(p.add(48)));
        a13 = vfmaq_f32(a13, va, vld1q_f32(p.add(52)));
        a14 = vfmaq_f32(a14, va, vld1q_f32(p.add(56)));
        a15 = vfmaq_f32(a15, va, vld1q_f32(p.add(60)));
    }

    let op = out64.as_mut_ptr();
    vst1q_f32(op, a0);
    vst1q_f32(op.add(4), a1);
    vst1q_f32(op.add(8), a2);
    vst1q_f32(op.add(12), a3);
    vst1q_f32(op.add(16), a4);
    vst1q_f32(op.add(20), a5);
    vst1q_f32(op.add(24), a6);
    vst1q_f32(op.add(28), a7);
    vst1q_f32(op.add(32), a8);
    vst1q_f32(op.add(36), a9);
    vst1q_f32(op.add(40), a10);
    vst1q_f32(op.add(44), a11);
    vst1q_f32(op.add(48), a12);
    vst1q_f32(op.add(52), a13);
    vst1q_f32(op.add(56), a14);
    vst1q_f32(op.add(60), a15);
}

#[cfg(target_arch = "aarch64")]
unsafe fn f32_panel64_sparse_input_neon(
    panel: &[f32],
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    let base = panel.as_ptr();
    let in_ptr = input.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut a8 = vdupq_n_f32(0.0);
    let mut a9 = vdupq_n_f32(0.0);
    let mut a10 = vdupq_n_f32(0.0);
    let mut a11 = vdupq_n_f32(0.0);
    let mut a12 = vdupq_n_f32(0.0);
    let mut a13 = vdupq_n_f32(0.0);
    let mut a14 = vdupq_n_f32(0.0);
    let mut a15 = vdupq_n_f32(0.0);

    for &col in active_cols {
        let val = *in_ptr.add(col);
        if val == 0.0 {
            continue;
        }
        let p = base.add(col * 64);
        let va = vdupq_n_f32(val);
        a0 = vfmaq_f32(a0, va, vld1q_f32(p));
        a1 = vfmaq_f32(a1, va, vld1q_f32(p.add(4)));
        a2 = vfmaq_f32(a2, va, vld1q_f32(p.add(8)));
        a3 = vfmaq_f32(a3, va, vld1q_f32(p.add(12)));
        a4 = vfmaq_f32(a4, va, vld1q_f32(p.add(16)));
        a5 = vfmaq_f32(a5, va, vld1q_f32(p.add(20)));
        a6 = vfmaq_f32(a6, va, vld1q_f32(p.add(24)));
        a7 = vfmaq_f32(a7, va, vld1q_f32(p.add(28)));
        a8 = vfmaq_f32(a8, va, vld1q_f32(p.add(32)));
        a9 = vfmaq_f32(a9, va, vld1q_f32(p.add(36)));
        a10 = vfmaq_f32(a10, va, vld1q_f32(p.add(40)));
        a11 = vfmaq_f32(a11, va, vld1q_f32(p.add(44)));
        a12 = vfmaq_f32(a12, va, vld1q_f32(p.add(48)));
        a13 = vfmaq_f32(a13, va, vld1q_f32(p.add(52)));
        a14 = vfmaq_f32(a14, va, vld1q_f32(p.add(56)));
        a15 = vfmaq_f32(a15, va, vld1q_f32(p.add(60)));
    }

    let op = out64.as_mut_ptr();
    vst1q_f32(op, a0);
    vst1q_f32(op.add(4), a1);
    vst1q_f32(op.add(8), a2);
    vst1q_f32(op.add(12), a3);
    vst1q_f32(op.add(16), a4);
    vst1q_f32(op.add(20), a5);
    vst1q_f32(op.add(24), a6);
    vst1q_f32(op.add(28), a7);
    vst1q_f32(op.add(32), a8);
    vst1q_f32(op.add(36), a9);
    vst1q_f32(op.add(40), a10);
    vst1q_f32(op.add(44), a11);
    vst1q_f32(op.add(48), a12);
    vst1q_f32(op.add(52), a13);
    vst1q_f32(op.add(56), a14);
    vst1q_f32(op.add(60), a15);
}

#[cfg(target_arch = "aarch64")]
unsafe fn scatter_add_neon(indices: &[u32], values: &[f32], dense: &mut [f32], scale: f32) {
    let n = indices.len();
    let scale_vec = vdupq_n_f32(scale);
    let chunks = n / 4;

    for c in 0..chunks {
        let offset = c * 4;
        let vals = vld1q_f32(values.as_ptr().add(offset));
        let scaled = vmulq_f32(vals, scale_vec);

        let s0 = vgetq_lane_f32(scaled, 0);
        let s1 = vgetq_lane_f32(scaled, 1);
        let s2 = vgetq_lane_f32(scaled, 2);
        let s3 = vgetq_lane_f32(scaled, 3);

        dense[indices[offset] as usize] += s0;
        dense[indices[offset + 1] as usize] += s1;
        dense[indices[offset + 2] as usize] += s2;
        dense[indices[offset + 3] as usize] += s3;
    }

    for i in (chunks * 4)..n {
        dense[indices[i] as usize] += values[i] * scale;
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn test_sparse_dot_dense_scalar_basic() {
        let dense = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let indices = vec![0, 2, 4];
        let values = vec![1.0, 1.0, 1.0];
        assert!(approx_eq(sparse_dot_dense_scalar(&indices, &values, &dense), 9.0, 1e-6));
    }

    #[test]
    fn test_sparse_dot_dense_scalar_weighted() {
        let dense = vec![10.0, 20.0, 30.0, 40.0];
        let indices = vec![1, 3];
        let values = vec![0.5, 0.25];
        assert!(approx_eq(sparse_dot_dense_scalar(&indices, &values, &dense), 20.0, 1e-6));
    }

    #[test]
    fn test_sparse_dot_dense_simd_matches_scalar() {
        let dense: Vec<f32> = (0..256).map(|i| i as f32 * 0.1).collect();
        let indices: Vec<u32> = (0..37).map(|i| (i * 7) % 256).collect();
        let values: Vec<f32> = (0..37).map(|i| (i as f32 + 1.0) * 0.01).collect();

        let scalar = sparse_dot_dense_scalar(&indices, &values, &dense);
        let simd = sparse_dot_dense_simd(&indices, &values, &dense);
        assert!(approx_eq(scalar, simd, 1e-3), "scalar={scalar}, simd={simd}");
    }

    #[test]
    fn test_sparse_dot_dense_simd_empty() {
        let dense = vec![1.0, 2.0, 3.0];
        assert!(approx_eq(sparse_dot_dense_simd(&[], &[], &dense), 0.0, 1e-6));
    }

    #[test]
    fn test_sparse_dot_dense_simd_exact_chunk() {
        let dense: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let indices: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let values = vec![1.0; 8];
        let expected: f32 = (0..8).map(|i| i as f32).sum();
        let result = sparse_dot_dense_simd(&indices, &values, &dense);
        assert!(approx_eq(result, expected, 1e-5), "result={result}, expected={expected}");
    }

    #[test]
    #[should_panic]
    fn test_sparse_dot_dense_simd_oob_panics() {
        let dense = vec![1.0; 4];
        let indices = vec![0, 1, 2, 3, 0, 1, 2, 99];
        let values = vec![1.0; 8];
        let _ = sparse_dot_dense_simd(&indices, &values, &dense);
    }

    #[test]
    fn test_dense_dot_dense_scalar() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert!(approx_eq(dense_dot_dense_scalar(&a, &b), 32.0, 1e-6));
    }

    #[test]
    fn test_dense_dot_dense_simd_matches_scalar() {
        for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 100, 1025] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.03 - 1.5).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.07 + 0.2).collect();
            let scalar = dense_dot_dense_scalar(&a, &b);
            let simd = dense_dot_dense_simd(&a, &b);
            assert!(
                approx_eq(scalar, simd, 1e-2 * scalar.abs().max(1.0)),
                "n={n}: scalar={scalar}, simd={simd}",
            );
        }
    }

    #[test]
    fn test_gemv_4rows_simd_matches_scalar() {
        for n in [0usize, 1, 5, 8, 13, 32, 77] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();
            let r0: Vec<f32> = (0..n).map(|i| (i as f32 * 0.21).cos()).collect();
            let r1: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let r2: Vec<f32> = (0..n).map(|i| (i as f32 * 0.53).cos()).collect();
            let r3: Vec<f32> = (0..n).map(|i| (i as f32 * 0.71).sin()).collect();
            let got = gemv_4rows_simd(&r0, &r1, &r2, &r3, &x);
            let want = [
                dense_dot_dense_scalar(&r0, &x),
                dense_dot_dense_scalar(&r1, &x),
                dense_dot_dense_scalar(&r2, &x),
                dense_dot_dense_scalar(&r3, &x),
            ];
            for k in 0..4 {
                assert!(approx_eq(got[k], want[k], 1e-4), "n={n} k={k}: got={} want={}", got[k], want[k]);
            }
        }
    }

    #[test]
    fn test_axpy_simd_matches_scalar() {
        for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 37, 131] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17).sin()).collect();
            let mut y_simd: Vec<f32> = (0..n).map(|i| (i as f32 * 0.09).cos()).collect();
            let mut y_scalar = y_simd.clone();
            axpy_simd(&mut y_simd, &x, -1.75);
            axpy_scalar(&mut y_scalar, &x, -1.75);
            for i in 0..n {
                assert!(
                    approx_eq(y_simd[i], y_scalar[i], 1e-5),
                    "n={n} i={i}: simd={} scalar={}",
                    y_simd[i],
                    y_scalar[i],
                );
            }
        }
    }

    #[test]
    fn test_scatter_add_scalar_basic() {
        let mut dense = vec![0.0; 8];
        let indices = vec![1, 3, 5];
        let values = vec![1.0, 2.0, 3.0];
        scatter_add_scalar(&indices, &values, &mut dense, 2.0);
        assert!(approx_eq(dense[1], 2.0, 1e-6));
        assert!(approx_eq(dense[3], 4.0, 1e-6));
        assert!(approx_eq(dense[5], 6.0, 1e-6));
        assert!(approx_eq(dense[0], 0.0, 1e-6));
    }

    #[test]
    fn test_scatter_add_simd_matches_scalar() {
        let mut dense_scalar = vec![1.0; 256];
        let mut dense_simd = dense_scalar.clone();
        let indices: Vec<u32> = (0..50).map(|i| (i * 5) % 256).collect();
        let values: Vec<f32> = (0..50).map(|i| (i as f32) * 0.1).collect();
        let scale = 0.5;

        scatter_add_scalar(&indices, &values, &mut dense_scalar, scale);
        scatter_add_simd(&indices, &values, &mut dense_simd, scale);

        for (i, (s, d)) in dense_scalar.iter().zip(dense_simd.iter()).enumerate() {
            assert!(approx_eq(*s, *d, 1e-4), "mismatch at {i}: scalar={s}, simd={d}");
        }
    }

    #[test]
    fn test_scatter_add_simd_empty() {
        let mut dense = vec![5.0; 4];
        scatter_add_simd(&[], &[], &mut dense, 1.0);
        assert!(dense.iter().all(|&v| approx_eq(v, 5.0, 1e-6)));
    }

    #[test]
    #[should_panic]
    fn test_scatter_add_simd_oob_panics() {
        let mut dense = vec![0.0; 4];
        let indices = vec![0, 1, 2, 3, 0, 1, 2, 100];
        let values = vec![1.0; 8];
        scatter_add_simd(&indices, &values, &mut dense, 1.0);
    }

    #[test]
    fn test_f32_panel64_sparse_axpy_and_input_match_scalar() {
        let cols = 19usize;
        let panel: Vec<f32> = (0..cols * 64)
            .map(|i| ((i * 7 + 3) as f32 * 0.11).sin())
            .collect();
        let active = vec![0usize, 2, 5, 7, 11, 18];
        let vals = vec![1.25f32, -0.5, 0.0, 2.0, -1.75, 0.3];
        let mut full_input = vec![0.0f32; cols];
        for (&c, &v) in active.iter().zip(vals.iter()) {
            full_input[c] = v;
        }

        let mut want = [0.0f32; 64];
        for (&c, &v) in active.iter().zip(vals.iter()) {
            for j in 0..64 {
                want[j] += v * panel[c * 64 + j];
            }
        }

        let mut got_axpy = [99.0f32; 64];
        f32_panel64_sparse_axpy_simd(&panel, &active, &vals, &mut got_axpy);
        let mut got_in = [99.0f32; 64];
        f32_panel64_sparse_input_simd(&panel, &active, &full_input, &mut got_in);

        for j in 0..64 {
            assert!(approx_eq(got_axpy[j], want[j], 1e-4), "axpy[{j}]: {} vs {}", got_axpy[j], want[j]);
            assert!(approx_eq(got_in[j], want[j], 1e-4), "in[{j}]: {} vs {}", got_in[j], want[j]);
        }

        f32_panel64_sparse_axpy_simd(&panel, &[], &[], &mut got_axpy);
        assert!(got_axpy.iter().all(|&v| v == 0.0));
    }
}
