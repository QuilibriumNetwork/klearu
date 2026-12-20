//! BF16 weight storage and SIMD dot/AXPY kernels with FP32 accumulation.
//!
//! Provides:
//! - Free SIMD routines [`bf16_dot_f32_simd`], [`bf16_dot_bf16_simd`], and
//!   [`bf16_axpy_f32_simd`] (NEON on aarch64, AVX2 on x86_64, scalar fallback).
//! - [`ContiguousBf16WeightStore`]: cache-line-aligned 2D BF16 weight matrix
//!   (2× smaller than FP32) with SIMD dot, SIMD AXPY, and tiled transpose.
//! - [`Bf16Weights`] (Mode 2): BF16 forward storage with lazy low-16-bit
//!   error-feedback residual buffer during `update_from_f32` so small SGD/Adam
//!   deltas never stagnate under BF16's 7-bit mantissa.
//! - [`Bf16FullMode`] (Mode 1): BF16 × BF16 dot product accumulated in FP32.

use half::bf16;

// ---------------------------------------------------------------------------
// Free SIMD BF16 kernels
// ---------------------------------------------------------------------------

/// Dot product of a BF16 slice with an FP32 slice, accumulated in FP32.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn bf16_dot_f32_simd(a: &[bf16], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "bf16_dot_f32_simd: length mismatch ({} vs {})",
        a.len(),
        b.len(),
    );
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        return unsafe { bf16_dot_f32_neon(a, b) };
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { bf16_dot_f32_avx2(a, b) };
        }
    }
    #[allow(unreachable_code)]
    a.iter().zip(b.iter()).map(|(w, &x)| w.to_f32() * x).sum()
}

/// Dot product of two BF16 slices, accumulated in FP32.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn bf16_dot_bf16_simd(a: &[bf16], b: &[bf16]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "bf16_dot_bf16_simd: length mismatch ({} vs {})",
        a.len(),
        b.len(),
    );
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        return unsafe { bf16_dot_bf16_neon(a, b) };
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { bf16_dot_bf16_avx2(a, b) };
        }
    }
    #[allow(unreachable_code)]
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.to_f32() * y.to_f32())
        .sum()
}

/// SIMD-accelerated BF16 AXPY: `y[i] += alpha * f32(x[i])`.
///
/// Ideal for sparse transposed `down_proj` / `o_proj` stored in BF16 (2× less
/// memory bandwidth than FP32, full FP32 accumulation).
///
/// # Panics
///
/// Panics if `y.len() != x.len()`.
#[inline]
pub fn bf16_axpy_f32_simd(y: &mut [f32], x: &[bf16], alpha: f32) {
    assert_eq!(
        y.len(),
        x.len(),
        "bf16_axpy_f32_simd: length mismatch ({} vs {})",
        y.len(),
        x.len(),
    );
    if alpha == 0.0 || y.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        unsafe { bf16_axpy_f32_neon(y, x, alpha) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { bf16_axpy_f32_avx2(y, x, alpha) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi.to_f32();
    }
}

/// Register-resident sparse column-panel BF16 accumulation:
/// `out64[j] = sum_i values[i] * f32(panel[active_cols[i] * 64 + j])` for `j in 0..64`.
///
/// Designed for tiled `[out_features / 64][in_features][64]` weight layouts where
/// each `(panel, col)` entry is a single 128-byte cache line (64 BF16 values) and
/// all 64 FP32 accumulators stay in SIMD registers (16 NEON / 8 AVX2 registers)
/// across the entire active-column loop with zero L1 write traffic.
///
/// # Panics
///
/// Panics if `panel.len() % 64 != 0`, `active_cols.len() != values.len()`,
/// or any column index is out of bounds (`>= panel.len() / 64`).
#[inline]
pub fn bf16_panel64_sparse_axpy_simd(
    panel: &[bf16],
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        unsafe { bf16_panel64_sparse_axpy_neon(panel, active_cols, values, out64) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { bf16_panel64_sparse_axpy_avx2(panel, active_cols, values, out64) };
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        for (&col, &val) in active_cols.iter().zip(values.iter()) {
            if val != 0.0 {
                let row = &panel[col * 64..col * 64 + 64];
                for j in 0..64 {
                    out64[j] += val * row[j].to_f32();
                }
            }
        }
    }
}

/// Register-resident TEAL sparse-input column-panel BF16 accumulation:
/// `out64[j] = sum_{col in active_cols} input[col] * f32(panel[col * 64 + j])`.
///
/// # Panics
///
/// Panics if `panel.len() % 64 != 0` or any `col` in `active_cols` is out of bounds.
#[inline]
pub fn bf16_panel64_sparse_input_simd(
    panel: &[bf16],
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        unsafe { bf16_panel64_sparse_input_neon(panel, active_cols, input, out64) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { bf16_panel64_sparse_input_avx2(panel, active_cols, input, out64) };
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        for &col in active_cols {
            let val = input[col];
            if val != 0.0 {
                let row = &panel[col * 64..col * 64 + 64];
                for j in 0..64 {
                    out64[j] += val * row[j].to_f32();
                }
            }
        }
    }
}

/// Convert an `f32` slice to `bf16`.
pub fn f32_to_bf16_slice(src: &[f32], dst: &mut [bf16]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = bf16::from_f32(s);
    }
}

/// Convert a `bf16` slice to `f32`.
pub fn bf16_to_f32_slice(src: &[bf16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = s.to_f32();
    }
}

// ---------------------------------------------------------------------------
// Contiguous 2D BF16 Weight Store
// ---------------------------------------------------------------------------

/// Contiguous row-major BF16 matrix `[num_rows, row_dim]` with 32-element (64B)
/// zero-padded row stride for cache-aligned SIMD dot and AXPY operations.
#[derive(Debug, Clone)]
pub struct ContiguousBf16WeightStore {
    data: Vec<bf16>,
    num_rows: usize,
    row_dim: usize,
    stride: usize,
}

impl ContiguousBf16WeightStore {
    const BF16_PER_LINE: usize = 32; // 64 bytes

    fn align_count(count: usize) -> usize {
        count
            .checked_add(Self::BF16_PER_LINE - 1)
            .expect("ContiguousBf16WeightStore: stride overflow")
            & !(Self::BF16_PER_LINE - 1)
    }

    pub fn new(num_rows: usize, row_dim: usize) -> Self {
        let stride = Self::align_count(row_dim);
        let total = num_rows
            .checked_mul(stride)
            .expect("ContiguousBf16WeightStore: allocation overflow");
        Self {
            data: vec![bf16::ZERO; total],
            num_rows,
            row_dim,
            stride,
        }
    }

    /// Build from a flat row-major `f32` matrix `[num_rows, row_dim]`.
    pub fn from_f32_row_major(num_rows: usize, row_dim: usize, src: &[f32]) -> Self {
        assert_eq!(src.len(), num_rows * row_dim);
        let mut store = Self::new(num_rows, row_dim);
        for r in 0..num_rows {
            let s = &src[r * row_dim..(r + 1) * row_dim];
            let d = store.row_mut(r);
            f32_to_bf16_slice(s, d);
        }
        store
    }

    /// Build directly from raw little-endian BF16 bytes `[num_rows, row_dim]`
    /// without materializing an intermediate `f32` matrix.
    pub fn from_bf16_le_bytes(num_rows: usize, row_dim: usize, bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), num_rows * row_dim * 2);
        let mut store = Self::new(num_rows, row_dim);
        for r in 0..num_rows {
            let b_row = &bytes[r * row_dim * 2..(r + 1) * row_dim * 2];
            let d = store.row_mut(r);
            for (c, chunk) in b_row.chunks_exact(2).enumerate() {
                d[c] = bf16::from_le_bytes([chunk[0], chunk[1]]);
            }
        }
        store
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn row_dim(&self) -> usize {
        self.row_dim
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[bf16] {
        assert!(r < self.num_rows, "row {r} out of range ({})", self.num_rows);
        let off = r * self.stride;
        &self.data[off..off + self.row_dim]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [bf16] {
        assert!(r < self.num_rows, "row {r} out of range ({})", self.num_rows);
        let off = r * self.stride;
        &mut self.data[off..off + self.row_dim]
    }

    /// Compute `row(r) · x` in FP32 using SIMD BF16 kernels.
    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        bf16_dot_f32_simd(self.row(r), x)
    }

    /// Accumulate `y += alpha * row(r)` in FP32 using SIMD BF16 AXPY.
    #[inline]
    pub fn axpy_row(&self, r: usize, y: &mut [f32], alpha: f32) {
        bf16_axpy_f32_simd(y, self.row(r), alpha);
    }

    /// Transpose `[num_rows, row_dim]` into `[row_dim, num_rows]` (tiled for L1 locality).
    pub fn transpose(&self) -> Self {
        let mut t = Self::new(self.row_dim, self.num_rows);
        const TILE: usize = 32;
        for r0 in (0..self.num_rows).step_by(TILE) {
            let r_end = (r0 + TILE).min(self.num_rows);
            for c0 in (0..self.row_dim).step_by(TILE) {
                let c_end = (c0 + TILE).min(self.row_dim);
                for r in r0..r_end {
                    let src = self.row(r);
                    for c in c0..c_end {
                        t.data[c * t.stride + r] = src[c];
                    }
                }
            }
        }
        t
    }

    /// L2 norm of each row (computed in FP32).
    pub fn row_l2_norms(&self) -> Vec<f32> {
        (0..self.num_rows)
            .map(|r| {
                let row = self.row(r);
                bf16_dot_bf16_simd(row, row).sqrt()
            })
            .collect()
    }

    /// Convert to a flat dense `Vec<f32>` `[num_rows, row_dim]` (for batched BLAS SGEMM).
    pub fn to_f32_row_major(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.num_rows * self.row_dim];
        for r in 0..self.num_rows {
            bf16_to_f32_slice(self.row(r), &mut out[r * self.row_dim..(r + 1) * self.row_dim]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Mode 2: BF16 storage, FP32 accumulation + exact low-16-bit update residual
// ---------------------------------------------------------------------------

/// BF16 weight storage with FP32 accumulation (Mode 2).
///
/// Forward reads touch only the compact `data: Vec<bf16>` (2 bytes/param).
/// Calling [`Self::update_from_f32`] lazily allocates a low-16-bit mantissa
/// tail (`lo16`) so that `f32 = (hi << 16) | lo` preserves exact FP32 update
/// precision without stagnating on small gradient steps (`|delta| < 0.004*|w|`).
#[derive(Debug, Clone)]
pub struct Bf16Weights {
    data: Vec<bf16>,
    /// Lazy low 16 bits of each FP32 weight, allocated only when `update_from_f32`
    /// is called (training mode). `None` in inference mode (zero extra memory).
    lo16: Option<Vec<u16>>,
    len: usize,
}

impl Bf16Weights {
    /// Create a zero-initialized weight vector of the given length.
    pub fn new(len: usize) -> Self {
        Self {
            data: vec![bf16::ZERO; len],
            lo16: None,
            len,
        }
    }

    /// Quantize an FP32 slice into BF16 storage.
    pub fn from_f32(data: &[f32]) -> Self {
        let bf_data: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
        let len = bf_data.len();
        Self {
            data: bf_data,
            lo16: None,
            len,
        }
    }

    /// Dequantize the full weight vector back to FP32.
    pub fn to_f32(&self) -> Vec<f32> {
        self.data.iter().map(|v| v.to_f32()).collect()
    }

    /// Read a single element as `f32`.
    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        self.data[index].to_f32()
    }

    /// Store a single `f32` value, converting to BF16 (and clearing any low-16 residual).
    #[inline]
    pub fn set(&mut self, index: usize, value: f32) {
        self.data[index] = bf16::from_f32(value);
        if let Some(lo) = &mut self.lo16 {
            lo[index] = 0;
        }
    }

    /// Dot product of this BF16 vector with an FP32 slice, accumulated in FP32.
    pub fn dot_f32(&self, other: &[f32]) -> f32 {
        bf16_dot_f32_simd(&self.data, other)
    }

    /// Exact FP32 read-modify-write: `w[index] += delta`, keeping the low 16 bits
    /// in `lo16` so arbitrarily small gradient steps accumulate without stagnating
    /// under BF16's 7-bit mantissa, while writing the rounded BF16 high bits to `data`.
    #[inline]
    pub fn update_from_f32(&mut self, index: usize, delta: f32) {
        let lo_buf = self.lo16.get_or_insert_with(|| vec![0u16; self.len]);
        let hi_bits = self.data[index].to_bits() as u32;
        let lo_bits = lo_buf[index] as u32;
        let exact_f32 = f32::from_bits((hi_bits << 16) | lo_bits);
        let updated = exact_f32 + delta;
        let updated_bits = updated.to_bits();
        // Store exact truncation bits (hi, lo) so reconstruction is bit-exact,
        // and note: for BF16 forward reads `hi` tracks `updated` within 1 ULP
        // without double-counting rounding error!
        self.data[index] = bf16::from_bits((updated_bits >> 16) as u16);
        lo_buf[index] = (updated_bits & 0xFFFF) as u16;
    }

    /// Number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View the raw BF16 data.
    #[inline]
    pub fn as_slice(&self) -> &[bf16] {
        &self.data
    }
}

// ---------------------------------------------------------------------------
// Mode 1: Full BF16
// ---------------------------------------------------------------------------

/// Full BF16 mode (Mode 1): both operands in BF16, accumulated in FP32.
pub struct Bf16FullMode;

impl Bf16FullMode {
    /// Dot product of two BF16 slices, accumulated in FP32.
    pub fn dot(a: &[bf16], b: &[bf16]) -> f32 {
        bf16_dot_bf16_simd(a, b)
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON BF16 kernels
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn bf16_dot_f32_neon(a: &[bf16], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let a_ptr = a.as_ptr() as *const u16;
    let b_ptr = b.as_ptr();

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 16 <= n {
        let w01 = vld1q_u16(a_ptr.add(i));
        let w23 = vld1q_u16(a_ptr.add(i + 8));

        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01)));
        let f1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01));
        let f2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w23)));
        let f3 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w23));

        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(b_ptr.add(i)));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(b_ptr.add(i + 4)));
        acc2 = vfmaq_f32(acc2, f2, vld1q_f32(b_ptr.add(i + 8)));
        acc3 = vfmaq_f32(acc3, f3, vld1q_f32(b_ptr.add(i + 12)));
        i += 16;
    }
    if i + 8 <= n {
        let w01 = vld1q_u16(a_ptr.add(i));
        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01)));
        let f1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(b_ptr.add(i)));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(b_ptr.add(i + 4)));
        i += 8;
    }
    if i + 4 <= n {
        let w0 = vld1_u16(a_ptr.add(i));
        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(w0));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(b_ptr.add(i)));
        i += 4;
    }

    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < n {
        sum += a[i].to_f32() * b[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn bf16_dot_bf16_neon(a: &[bf16], b: &[bf16]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let a_ptr = a.as_ptr() as *const u16;
    let b_ptr = b.as_ptr() as *const u16;

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 16 <= n {
        let wa01 = vld1q_u16(a_ptr.add(i));
        let wb01 = vld1q_u16(b_ptr.add(i));
        let wa23 = vld1q_u16(a_ptr.add(i + 8));
        let wb23 = vld1q_u16(b_ptr.add(i + 8));

        let fa0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wa01)));
        let fb0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wb01)));
        let fa1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wa01));
        let fb1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wb01));
        let fa2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wa23)));
        let fb2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wb23)));
        let fa3 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wa23));
        let fb3 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wb23));

        acc0 = vfmaq_f32(acc0, fa0, fb0);
        acc1 = vfmaq_f32(acc1, fa1, fb1);
        acc2 = vfmaq_f32(acc2, fa2, fb2);
        acc3 = vfmaq_f32(acc3, fa3, fb3);
        i += 16;
    }
    if i + 8 <= n {
        let wa01 = vld1q_u16(a_ptr.add(i));
        let wb01 = vld1q_u16(b_ptr.add(i));
        acc0 = vfmaq_f32(
            acc0,
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wa01))),
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wb01))),
        );
        acc1 = vfmaq_f32(
            acc1,
            vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wa01)),
            vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wb01)),
        );
        i += 8;
    }
    if i + 4 <= n {
        let wa0 = vld1_u16(a_ptr.add(i));
        let wb0 = vld1_u16(b_ptr.add(i));
        acc0 = vfmaq_f32(
            acc0,
            vreinterpretq_f32_u32(vshll_n_u16::<16>(wa0)),
            vreinterpretq_f32_u32(vshll_n_u16::<16>(wb0)),
        );
        i += 4;
    }

    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < n {
        sum += a[i].to_f32() * b[i].to_f32();
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn bf16_axpy_f32_neon(y: &mut [f32], x: &[bf16], alpha: f32) {
    use std::arch::aarch64::*;
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr() as *const u16;
    let va = vdupq_n_f32(alpha);

    let mut i = 0usize;
    while i + 16 <= n {
        let w01 = vld1q_u16(xp.add(i));
        let w23 = vld1q_u16(xp.add(i + 8));

        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01)));
        let f1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01));
        let f2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w23)));
        let f3 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w23));

        vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), va, f0));
        vst1q_f32(yp.add(i + 4), vfmaq_f32(vld1q_f32(yp.add(i + 4)), va, f1));
        vst1q_f32(yp.add(i + 8), vfmaq_f32(vld1q_f32(yp.add(i + 8)), va, f2));
        vst1q_f32(yp.add(i + 12), vfmaq_f32(vld1q_f32(yp.add(i + 12)), va, f3));
        i += 16;
    }
    if i + 8 <= n {
        let w01 = vld1q_u16(xp.add(i));
        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01)));
        let f1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01));
        vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), va, f0));
        vst1q_f32(yp.add(i + 4), vfmaq_f32(vld1q_f32(yp.add(i + 4)), va, f1));
        i += 8;
    }
    if i + 4 <= n {
        let w0 = vld1_u16(xp.add(i));
        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(w0));
        vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), va, f0));
        i += 4;
    }
    while i < n {
        *yp.add(i) += alpha * x[i].to_f32();
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn bf16_panel64_sparse_axpy_neon(
    panel: &[bf16],
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    use std::arch::aarch64::*;
    let base = panel.as_ptr() as *const u16;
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

        let w01 = vld1q_u16(p);
        let w23 = vld1q_u16(p.add(8));
        a0 = vfmaq_f32(a0, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01))));
        a1 = vfmaq_f32(a1, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01)));
        a2 = vfmaq_f32(a2, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w23))));
        a3 = vfmaq_f32(a3, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w23)));

        let w45 = vld1q_u16(p.add(16));
        let w67 = vld1q_u16(p.add(24));
        a4 = vfmaq_f32(a4, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w45))));
        a5 = vfmaq_f32(a5, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w45)));
        a6 = vfmaq_f32(a6, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w67))));
        a7 = vfmaq_f32(a7, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w67)));

        let w89 = vld1q_u16(p.add(32));
        let wab = vld1q_u16(p.add(40));
        a8 = vfmaq_f32(a8, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w89))));
        a9 = vfmaq_f32(a9, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w89)));
        a10 = vfmaq_f32(a10, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wab))));
        a11 = vfmaq_f32(a11, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wab)));

        let wcd = vld1q_u16(p.add(48));
        let wef = vld1q_u16(p.add(56));
        a12 = vfmaq_f32(a12, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wcd))));
        a13 = vfmaq_f32(a13, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wcd)));
        a14 = vfmaq_f32(a14, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wef))));
        a15 = vfmaq_f32(a15, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wef)));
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

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn bf16_panel64_sparse_input_neon(
    panel: &[bf16],
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    use std::arch::aarch64::*;
    let base = panel.as_ptr() as *const u16;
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

        let w01 = vld1q_u16(p);
        let w23 = vld1q_u16(p.add(8));
        a0 = vfmaq_f32(a0, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w01))));
        a1 = vfmaq_f32(a1, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w01)));
        a2 = vfmaq_f32(a2, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w23))));
        a3 = vfmaq_f32(a3, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w23)));

        let w45 = vld1q_u16(p.add(16));
        let w67 = vld1q_u16(p.add(24));
        a4 = vfmaq_f32(a4, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w45))));
        a5 = vfmaq_f32(a5, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w45)));
        a6 = vfmaq_f32(a6, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w67))));
        a7 = vfmaq_f32(a7, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w67)));

        let w89 = vld1q_u16(p.add(32));
        let wab = vld1q_u16(p.add(40));
        a8 = vfmaq_f32(a8, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w89))));
        a9 = vfmaq_f32(a9, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(w89)));
        a10 = vfmaq_f32(a10, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wab))));
        a11 = vfmaq_f32(a11, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wab)));

        let wcd = vld1q_u16(p.add(48));
        let wef = vld1q_u16(p.add(56));
        a12 = vfmaq_f32(a12, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wcd))));
        a13 = vfmaq_f32(a13, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wcd)));
        a14 = vfmaq_f32(a14, va, vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(wef))));
        a15 = vfmaq_f32(a15, va, vreinterpretq_f32_u32(vshll_high_n_u16::<16>(wef)));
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

// ---------------------------------------------------------------------------
// x86_64 AVX2 BF16 kernels
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let high128 = _mm256_extractf128_ps(v, 1);
    let low128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(low128, high128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_bf16x8_as_f32_avx2(ptr: *const u16) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let raw128 = _mm_loadu_si128(ptr as *const __m128i);
    let u32x8 = _mm256_cvtepu16_epi32(raw128);
    let shifted = _mm256_slli_epi32::<16>(u32x8);
    _mm256_castsi256_ps(shifted)
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_dot_f32_avx2(a: &[bf16], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let a_ptr = a.as_ptr() as *const u16;
    let b_ptr = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i)), _mm256_loadu_ps(b_ptr.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i + 8)), _mm256_loadu_ps(b_ptr.add(i + 8)), acc1);
        acc2 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i + 16)), _mm256_loadu_ps(b_ptr.add(i + 16)), acc2);
        acc3 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i + 24)), _mm256_loadu_ps(b_ptr.add(i + 24)), acc3);
        i += 32;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i)), _mm256_loadu_ps(b_ptr.add(i)), acc0);
        i += 8;
    }

    let mut sum = bf16_hsum_avx2(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    while i < n {
        sum += a[i].to_f32() * b[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_dot_bf16_avx2(a: &[bf16], b: &[bf16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let a_ptr = a.as_ptr() as *const u16;
    let b_ptr = b.as_ptr() as *const u16;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i)), load_bf16x8_as_f32_avx2(b_ptr.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i + 8)), load_bf16x8_as_f32_avx2(b_ptr.add(i + 8)), acc1);
        i += 16;
    }
    if i + 8 <= n {
        acc0 = _mm256_fmadd_ps(load_bf16x8_as_f32_avx2(a_ptr.add(i)), load_bf16x8_as_f32_avx2(b_ptr.add(i)), acc0);
        i += 8;
    }

    let mut sum = bf16_hsum_avx2(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += a[i].to_f32() * b[i].to_f32();
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_axpy_f32_avx2(y: &mut [f32], x: &[bf16], alpha: f32) {
    use std::arch::x86_64::*;
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr() as *const u16;
    let va = _mm256_set1_ps(alpha);

    let mut i = 0usize;
    while i + 32 <= n {
        let y0 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(xp.add(i)), _mm256_loadu_ps(yp.add(i)));
        let y1 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(xp.add(i + 8)), _mm256_loadu_ps(yp.add(i + 8)));
        let y2 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(xp.add(i + 16)), _mm256_loadu_ps(yp.add(i + 16)));
        let y3 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(xp.add(i + 24)), _mm256_loadu_ps(yp.add(i + 24)));
        _mm256_storeu_ps(yp.add(i), y0);
        _mm256_storeu_ps(yp.add(i + 8), y1);
        _mm256_storeu_ps(yp.add(i + 16), y2);
        _mm256_storeu_ps(yp.add(i + 24), y3);
        i += 32;
    }
    while i + 8 <= n {
        let y0 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(xp.add(i)), _mm256_loadu_ps(yp.add(i)));
        _mm256_storeu_ps(yp.add(i), y0);
        i += 8;
    }
    while i < n {
        *yp.add(i) += alpha * x[i].to_f32();
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_panel64_sparse_axpy_avx2(
    panel: &[bf16],
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    use std::arch::x86_64::*;
    let base = panel.as_ptr() as *const u16;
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
        a0 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p), a0);
        a1 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(8)), a1);
        a2 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(16)), a2);
        a3 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(24)), a3);
        a4 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(32)), a4);
        a5 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(40)), a5);
        a6 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(48)), a6);
        a7 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(56)), a7);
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

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_panel64_sparse_input_avx2(
    panel: &[bf16],
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    use std::arch::x86_64::*;
    let base = panel.as_ptr() as *const u16;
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
        a0 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p), a0);
        a1 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(8)), a1);
        a2 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(16)), a2);
        a3 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(24)), a3);
        a4 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(32)), a4);
        a5 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(40)), a5);
        a6 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(48)), a6);
        a7 = _mm256_fmadd_ps(va, load_bf16x8_as_f32_avx2(p.add(56)), a7);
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
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn test_new_zeros() {
        let w = Bf16Weights::new(16);
        assert_eq!(w.len(), 16);
        assert!(!w.is_empty());
        for &v in w.as_slice() {
            assert_eq!(v.to_f32(), 0.0);
        }
    }

    #[test]
    fn test_new_empty() {
        let w = Bf16Weights::new(0);
        assert_eq!(w.len(), 0);
        assert!(w.is_empty());
    }

    #[test]
    fn test_from_f32_roundtrip() {
        let original = vec![1.0f32, -2.5, 3.125, 0.0, 100.0, -0.001953125];
        let w = Bf16Weights::from_f32(&original);
        let recovered = w.to_f32();
        for (o, r) in original.iter().zip(recovered.iter()) {
            if *o == 0.0 {
                assert_eq!(*r, 0.0);
            } else {
                let rel = (o - r).abs() / o.abs();
                assert!(rel < 0.02, "original={o}, recovered={r}, rel={rel}");
            }
        }
    }

    #[test]
    fn test_get_set() {
        let mut w = Bf16Weights::new(4);
        w.set(0, 1.5);
        w.set(2, -3.0);
        assert!(approx_eq(w.get(0), 1.5, 0.1));
        assert!(approx_eq(w.get(1), 0.0, 1e-6));
        assert!(approx_eq(w.get(2), -3.0, 0.1));
    }

    #[test]
    fn test_dot_f32_and_axpy_all_lengths() {
        for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 37, 131] {
            let wf: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.27).cos()).collect();
            let wb = Bf16Weights::from_f32(&wf);

            let want_dot: f32 = wb.as_slice().iter().zip(&x).map(|(a, &b)| a.to_f32() * b).sum();
            let got_dot = wb.dot_f32(&x);
            assert!(approx_eq(want_dot, got_dot, 1e-4), "n={n}: want={want_dot}, got={got_dot}");

            let mut y_simd: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin()).collect();
            let mut y_ref = y_simd.clone();
            bf16_axpy_f32_simd(&mut y_simd, wb.as_slice(), -0.75);
            for (yi, wi) in y_ref.iter_mut().zip(wb.as_slice()) {
                *yi += -0.75 * wi.to_f32();
            }
            for i in 0..n {
                assert!(approx_eq(y_simd[i], y_ref[i], 1e-5), "axpy n={n} i={i}");
            }
        }
    }

    #[test]
    fn test_update_from_f32_small_deltas_do_not_stagnate() {
        // Previously, adding 0.001 to 1.0 in BF16 rounded right back to 1.0 (0% progress).
        let mut w = Bf16Weights::from_f32(&[1.0]);
        for _ in 0..1000 {
            w.update_from_f32(0, 0.001);
        }
        assert!(
            approx_eq(w.get(0), 2.0, 0.03),
            "BF16 small updates stagnated: got {}",
            w.get(0),
        );
    }

    #[test]
    fn test_update_from_f32_accumulation() {
        let mut w = Bf16Weights::from_f32(&[0.0]);
        for _ in 0..100 {
            w.update_from_f32(0, 0.125);
        }
        assert!(approx_eq(w.get(0), 12.5, 0.2), "accumulated value: {}", w.get(0));
    }

    #[test]
    fn test_full_mode_dot() {
        let a: Vec<bf16> = (0..37).map(|i| bf16::from_f32((i as f32 * 0.11).sin())).collect();
        let b: Vec<bf16> = (0..37).map(|i| bf16::from_f32((i as f32 * 0.19).cos())).collect();
        let want: f32 = a.iter().zip(&b).map(|(x, y)| x.to_f32() * y.to_f32()).sum();
        let got = Bf16FullMode::dot(&a, &b);
        assert!(approx_eq(want, got, 1e-4), "want={want}, got={got}");
    }

    #[test]
    fn test_contiguous_bf16_store_transpose_and_ops() {
        let src = vec![
            1.0f32, 2.0, 3.0,
            4.0, 5.0, 6.0,
        ];
        let s = ContiguousBf16WeightStore::from_f32_row_major(2, 3, &src);
        let t = s.transpose();
        assert_eq!(t.num_rows(), 3);
        assert_eq!(t.row_dim(), 2);
        let mut y = vec![0.0f32; 2];
        t.axpy_row(0, &mut y, 10.0);
        t.axpy_row(2, &mut y, 1.0);
        assert!(approx_eq(y[0], 13.0, 0.1));
        assert!(approx_eq(y[1], 46.0, 0.2));
    }

    #[test]
    fn test_bf16_panel64_sparse_axpy_and_input_match_scalar() {
        let cols = 19usize;
        let panel: Vec<bf16> = (0..cols * 64)
            .map(|i| bf16::from_f32(((i * 7 + 3) as f32 * 0.11).sin()))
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
                want[j] += v * panel[c * 64 + j].to_f32();
            }
        }

        let mut got_axpy = [99.0f32; 64];
        bf16_panel64_sparse_axpy_simd(&panel, &active, &vals, &mut got_axpy);
        let mut got_in = [99.0f32; 64];
        bf16_panel64_sparse_input_simd(&panel, &active, &full_input, &mut got_in);

        for j in 0..64 {
            assert!(approx_eq(got_axpy[j], want[j], 1e-4), "axpy[{j}]: {} vs {}", got_axpy[j], want[j]);
            assert!(approx_eq(got_in[j], want[j], 1e-4), "in[{j}]: {} vs {}", got_in[j], want[j]);
        }

        // Empty active set clears output
        bf16_panel64_sparse_axpy_simd(&panel, &[], &[], &mut got_axpy);
        assert!(got_axpy.iter().all(|&v| v == 0.0));
    }
}
