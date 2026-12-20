//! Memory layout optimizations for sparse & dense neural weights.
//!
//! Provides genuinely cache-line-aligned, contiguous weight storage (128-byte
//! aligned base allocation to satisfy both 64B x86_64 and 128B Apple Silicon
//! cache lines, with 64-byte/16-f32 row stride) so that SIMD loads/stores
//! never straddle cache-line boundaries.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::simd::l2_norm_sq_simd;

// ---------------------------------------------------------------------------
// Alignment helpers
// ---------------------------------------------------------------------------

/// Row stride alignment in bytes (64 bytes = 16 f32s).
pub const CACHE_LINE: usize = 64;

/// Base allocation alignment in bytes (128 bytes: aligned on both x86_64 64B
/// and Apple Silicon 128B cache lines).
pub const ALLOC_ALIGN: usize = 128;

/// Round `size` (in bytes) up to the next 64-byte cache-line boundary.
///
/// # Panics
///
/// Panics if rounding overflows `usize`.
///
/// ```
/// use klearu_accel::memory::align_to_cache_line;
/// assert_eq!(align_to_cache_line(1), 64);
/// assert_eq!(align_to_cache_line(64), 64);
/// assert_eq!(align_to_cache_line(65), 128);
/// ```
pub fn align_to_cache_line(size: usize) -> usize {
    size.checked_add(CACHE_LINE - 1)
        .expect("align_to_cache_line: size overflow")
        & !(CACHE_LINE - 1)
}

/// Number of `f32` elements per 64-byte cache line (64 / 4 = 16).
const F32_PER_CACHE_LINE: usize = CACHE_LINE / std::mem::size_of::<f32>();

/// Round a count of `f32` elements up to the next multiple of
/// [`F32_PER_CACHE_LINE`] (16), panicking on overflow.
fn align_f32_count(count: usize) -> usize {
    count
        .checked_add(F32_PER_CACHE_LINE - 1)
        .expect("align_f32_count: element count overflow")
        & !(F32_PER_CACHE_LINE - 1)
}

// ---------------------------------------------------------------------------
// Truly 128-byte aligned f32 buffer
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct AlignedF32Buf {
    ptr: NonNull<f32>,
    len: usize,
}

// SAFETY: AlignedF32Buf has sole ownership of its heap allocation (equivalent to Box<[f32]>).
unsafe impl Send for AlignedF32Buf {}
unsafe impl Sync for AlignedF32Buf {}

impl AlignedF32Buf {
    fn zeroed(len: usize) -> Self {
        if len == 0 {
            // Non-null, 128-byte aligned sentinel; never dereferenced or freed.
            let ptr = NonNull::new(ALLOC_ALIGN as *mut f32).expect("ALLOC_ALIGN != 0");
            return Self { ptr, len: 0 };
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("AlignedF32Buf: byte size overflow");
        let layout = Layout::from_size_align(bytes, ALLOC_ALIGN)
            .expect("AlignedF32Buf: invalid allocation layout");
        // SAFETY: bytes > 0 and ALLOC_ALIGN is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = match NonNull::new(raw as *mut f32) {
            Some(p) => p,
            None => handle_alloc_error(layout),
        };
        Self { ptr, len }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        // SAFETY: ptr is valid, aligned, and initialized for `self.len` f32s (or len == 0).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: exclusive &mut self guarantees unique access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Clone for AlignedF32Buf {
    fn clone(&self) -> Self {
        let mut copy = Self::zeroed(self.len);
        if self.len > 0 {
            copy.as_mut_slice().copy_from_slice(self.as_slice());
        }
        copy
    }
}

impl Drop for AlignedF32Buf {
    fn drop(&mut self) {
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<f32>();
            let layout = Layout::from_size_align(bytes, ALLOC_ALIGN).unwrap();
            // SAFETY: matches the exact layout used in `zeroed`.
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

impl Deref for AlignedF32Buf {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl DerefMut for AlignedF32Buf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}

// ---------------------------------------------------------------------------
// ContiguousWeightStore
// ---------------------------------------------------------------------------

/// Contiguous weight store: all neuron weights packed sequentially in a
/// 128-byte-aligned heap buffer with 64-byte (16-f32) row stride.
///
/// Every neuron's weight slice starts at an address aligned to 64 bytes
/// (base address aligned to 128 bytes). Padding elements `[neuron_dim..stride]`
/// are zero-filled and safe to read for tail-free SIMD kernels via
/// [`Self::get_weights_padded`].
#[derive(Debug, Clone)]
pub struct ContiguousWeightStore {
    data: AlignedF32Buf,
    neuron_dim: usize,
    stride: usize,
    num_neurons: usize,
}

impl ContiguousWeightStore {
    /// Allocate zero-initialized storage for `num_neurons`, each with `neuron_dim` weights.
    ///
    /// # Panics
    ///
    /// Panics if alignment or total element count overflows `usize`.
    pub fn new(num_neurons: usize, neuron_dim: usize) -> Self {
        let stride = align_f32_count(neuron_dim);
        let total = num_neurons
            .checked_mul(stride)
            .expect("ContiguousWeightStore: allocation size overflow");
        Self {
            data: AlignedF32Buf::zeroed(total),
            neuron_dim,
            stride,
            num_neurons,
        }
    }

    /// Build a cache-aligned store from a flat row-major slice of length `num_neurons * neuron_dim`.
    pub fn from_row_major(num_neurons: usize, neuron_dim: usize, src: &[f32]) -> Self {
        assert_eq!(
            src.len(),
            num_neurons.checked_mul(neuron_dim).expect("from_row_major: size overflow"),
            "from_row_major: length mismatch",
        );
        let mut store = Self::new(num_neurons, neuron_dim);
        for r in 0..num_neurons {
            let s = r * neuron_dim;
            store.set_weights(r, &src[s..s + neuron_dim]);
        }
        store
    }

    /// Return the weight slice for `neuron_id` (length = `neuron_dim`).
    ///
    /// # Panics
    ///
    /// Panics if `neuron_id >= num_neurons`.
    #[inline]
    pub fn get_weights(&self, neuron_id: usize) -> &[f32] {
        assert!(
            neuron_id < self.num_neurons,
            "neuron_id {neuron_id} out of range (num_neurons = {})",
            self.num_neurons,
        );
        let start = neuron_id * self.stride;
        &self.data[start..start + self.neuron_dim]
    }

    /// Return the zero-padded weight slice for `neuron_id` (length = `stride`,
    /// guaranteed multiple of 16 and 64-byte aligned).
    ///
    /// # Panics
    ///
    /// Panics if `neuron_id >= num_neurons`.
    #[inline]
    pub fn get_weights_padded(&self, neuron_id: usize) -> &[f32] {
        assert!(
            neuron_id < self.num_neurons,
            "neuron_id {neuron_id} out of range (num_neurons = {})",
            self.num_neurons,
        );
        let start = neuron_id * self.stride;
        &self.data[start..start + self.stride]
    }

    /// Return a mutable weight slice for `neuron_id` (length = `neuron_dim`).
    ///
    /// # Panics
    ///
    /// Panics if `neuron_id >= num_neurons`.
    #[inline]
    pub fn get_weights_mut(&mut self, neuron_id: usize) -> &mut [f32] {
        assert!(
            neuron_id < self.num_neurons,
            "neuron_id {neuron_id} out of range (num_neurons = {})",
            self.num_neurons,
        );
        let start = neuron_id * self.stride;
        &mut self.data[start..start + self.neuron_dim]
    }

    /// Overwrite the weights for `neuron_id`.
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != neuron_dim` or `neuron_id >= num_neurons`.
    pub fn set_weights(&mut self, neuron_id: usize, weights: &[f32]) {
        assert_eq!(
            weights.len(),
            self.neuron_dim,
            "set_weights: expected {} elements, got {}",
            self.neuron_dim,
            weights.len(),
        );
        let dst = self.get_weights_mut(neuron_id);
        dst.copy_from_slice(weights);
    }

    /// Transpose `[num_neurons, neuron_dim]` into a new `[neuron_dim, num_neurons]`
    /// cache-aligned store (so column gathers become contiguous SIMD AXPYs).
    pub fn transpose(&self) -> Self {
        let mut t = Self::new(self.neuron_dim, self.num_neurons);
        // Tile transpose in 32x32 blocks for L1 cache locality.
        const TILE: usize = 32;
        for r0 in (0..self.num_neurons).step_by(TILE) {
            let r_end = (r0 + TILE).min(self.num_neurons);
            for c0 in (0..self.neuron_dim).step_by(TILE) {
                let c_end = (c0 + TILE).min(self.neuron_dim);
                for r in r0..r_end {
                    let src_row = self.get_weights(r);
                    for c in c0..c_end {
                        t.data[c * t.stride + r] = src_row[c];
                    }
                }
            }
        }
        t
    }

    /// Compute the L2 norm of each row (`len = num_neurons`).
    pub fn row_l2_norms(&self) -> Vec<f32> {
        (0..self.num_neurons)
            .map(|r| l2_norm_sq_simd(self.get_weights(r)).sqrt())
            .collect()
    }

    /// Compute the L2 norm of each column (`len = neuron_dim`).
    ///
    /// For a row-major `down_proj [hidden, intermediate]`, column `i`'s L2 norm
    /// measures neuron `i`'s contribution scale to the residual stream.
    pub fn col_l2_norms(&self) -> Vec<f32> {
        let mut sq = vec![0.0f32; self.neuron_dim];
        for r in 0..self.num_neurons {
            let row = self.get_weights(r);
            for (acc, &w) in sq.iter_mut().zip(row.iter()) {
                *acc += w * w;
            }
        }
        for v in &mut sq {
            *v = v.sqrt();
        }
        sq
    }

    /// Copy the logical `[num_neurons, neuron_dim]` contents into a flat dense `Vec<f32>`
    /// (without row padding), suitable for BLAS SGEMM.
    pub fn to_dense_row_major(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.num_neurons * self.neuron_dim);
        for r in 0..self.num_neurons {
            out.extend_from_slice(self.get_weights(r));
        }
        out
    }

    /// Returns `true` if the base pointer is aligned to `CACHE_LINE` (and `ALLOC_ALIGN`).
    #[inline]
    pub fn is_cache_line_aligned(&self) -> bool {
        (self.data.as_ptr() as usize) % CACHE_LINE == 0
    }

    /// Number of neurons (rows) in the store.
    #[inline]
    pub fn num_neurons(&self) -> usize {
        self.num_neurons
    }

    /// Logical dimension (columns) of each neuron's weight vector.
    #[inline]
    pub fn neuron_dim(&self) -> usize {
        self.neuron_dim
    }

    /// Per-neuron stride in f32 elements (>= `neuron_dim`, rounded up to a
    /// multiple of 16 for 64-byte cache-line alignment).
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Total number of f32 elements in the backing store (including padding).
    #[inline]
    pub fn total_elements(&self) -> usize {
        self.data.len()
    }

    /// Raw view of the entire backing buffer.
    #[inline]
    pub fn as_raw_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable raw view of the entire backing buffer.
    #[inline]
    pub fn as_raw_slice_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_to_cache_line_exact() {
        assert_eq!(align_to_cache_line(64), 64);
        assert_eq!(align_to_cache_line(128), 128);
    }

    #[test]
    fn test_align_to_cache_line_rounds_up() {
        assert_eq!(align_to_cache_line(1), 64);
        assert_eq!(align_to_cache_line(63), 64);
        assert_eq!(align_to_cache_line(65), 128);
    }

    #[test]
    fn test_align_to_cache_line_zero() {
        assert_eq!(align_to_cache_line(0), 0);
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn test_align_to_cache_line_overflow_panics() {
        let _ = align_to_cache_line(usize::MAX);
    }

    #[test]
    fn test_align_f32_count_exact() {
        assert_eq!(align_f32_count(16), 16);
        assert_eq!(align_f32_count(32), 32);
    }

    #[test]
    fn test_align_f32_count_rounds_up() {
        assert_eq!(align_f32_count(1), 16);
        assert_eq!(align_f32_count(15), 16);
        assert_eq!(align_f32_count(17), 32);
    }

    #[test]
    fn test_align_f32_count_zero() {
        assert_eq!(align_f32_count(0), 0);
    }

    #[test]
    fn test_new_basic_and_true_alignment() {
        let store = ContiguousWeightStore::new(10, 100);
        assert_eq!(store.num_neurons(), 10);
        assert_eq!(store.neuron_dim(), 100);
        assert_eq!(store.stride(), 112);
        assert_eq!(store.total_elements(), 10 * 112);
        assert!(store.is_cache_line_aligned());
        assert_eq!((store.as_raw_slice().as_ptr() as usize) % ALLOC_ALIGN, 0);
        for nid in 0..10 {
            assert_eq!((store.get_weights(nid).as_ptr() as usize) % CACHE_LINE, 0);
        }
    }

    #[test]
    fn test_stride_is_multiple_of_16() {
        for dim in [1, 15, 16, 17, 31, 32, 33, 100, 128, 255, 256] {
            let store = ContiguousWeightStore::new(1, dim);
            assert!(store.stride() % 16 == 0);
            assert!(store.stride() >= dim);
            assert!(store.is_cache_line_aligned());
        }
    }

    #[test]
    fn test_get_set_weights() {
        let mut store = ContiguousWeightStore::new(3, 4);
        let w0 = vec![1.0, 2.0, 3.0, 4.0];
        let w1 = vec![5.0, 6.0, 7.0, 8.0];
        let w2 = vec![-1.0, -2.0, -3.0, -4.0];

        store.set_weights(0, &w0);
        store.set_weights(1, &w1);
        store.set_weights(2, &w2);

        assert_eq!(store.get_weights(0), &w0[..]);
        assert_eq!(store.get_weights(1), &w1[..]);
        assert_eq!(store.get_weights(2), &w2[..]);
        // Padded tail is zero-filled
        let padded = store.get_weights_padded(0);
        assert_eq!(padded.len(), 16);
        assert!(padded[4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_transpose_and_norms() {
        let src = vec![
            3.0, 0.0, 4.0, // row 0 norm = 5
            0.0, 6.0, 0.0, // row 1 norm = 6
        ];
        let store = ContiguousWeightStore::from_row_major(2, 3, &src);
        let t = store.transpose();
        assert_eq!(t.num_neurons(), 3);
        assert_eq!(t.neuron_dim(), 2);
        assert_eq!(t.get_weights(0), &[3.0, 0.0]);
        assert_eq!(t.get_weights(1), &[0.0, 6.0]);
        assert_eq!(t.get_weights(2), &[4.0, 0.0]);

        let rnorms = store.row_l2_norms();
        assert!((rnorms[0] - 5.0).abs() < 1e-5);
        assert!((rnorms[1] - 6.0).abs() < 1e-5);

        let cnorms = store.col_l2_norms();
        assert!((cnorms[0] - 3.0).abs() < 1e-5);
        assert!((cnorms[1] - 6.0).abs() < 1e-5);
        assert!((cnorms[2] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_get_weights_mut() {
        let mut store = ContiguousWeightStore::new(2, 3);
        store.set_weights(0, &[1.0, 2.0, 3.0]);
        {
            let w = store.get_weights_mut(0);
            w[1] = 42.0;
        }
        assert_eq!(store.get_weights(0), &[1.0, 42.0, 3.0]);
    }

    #[test]
    fn test_zero_initialized() {
        let store = ContiguousWeightStore::new(5, 10);
        for nid in 0..5 {
            assert!(store.get_weights(nid).iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn test_neurons_independent() {
        let mut store = ContiguousWeightStore::new(4, 5);
        store.set_weights(2, &[10.0, 20.0, 30.0, 40.0, 50.0]);
        for nid in [0, 1, 3] {
            assert!(store.get_weights(nid).iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_get_weights_oob() {
        let store = ContiguousWeightStore::new(3, 4);
        let _ = store.get_weights(3);
    }

    #[test]
    #[should_panic(expected = "expected 4 elements")]
    fn test_set_weights_wrong_len() {
        let mut store = ContiguousWeightStore::new(2, 4);
        store.set_weights(0, &[1.0, 2.0]);
    }

    #[test]
    fn test_dim_exactly_16() {
        let store = ContiguousWeightStore::new(2, 16);
        assert_eq!(store.stride(), 16);
        assert_eq!(store.total_elements(), 32);
    }

    #[test]
    fn test_dim_one() {
        let mut store = ContiguousWeightStore::new(3, 1);
        assert_eq!(store.stride(), 16);
        store.set_weights(0, &[42.0]);
        store.set_weights(2, &[99.0]);
        assert_eq!(store.get_weights(0), &[42.0]);
        assert_eq!(store.get_weights(1), &[0.0]);
        assert_eq!(store.get_weights(2), &[99.0]);
    }

    #[test]
    fn test_zero_neurons() {
        let store = ContiguousWeightStore::new(0, 100);
        assert_eq!(store.num_neurons(), 0);
        assert_eq!(store.total_elements(), 0);
        assert!(store.is_cache_line_aligned());
    }

    #[test]
    fn test_clone_preserves_alignment_and_data() {
        let mut store = ContiguousWeightStore::new(4, 19);
        store.set_weights(1, &(0..19).map(|i| i as f32).collect::<Vec<_>>());
        let cloned = store.clone();
        assert!(cloned.is_cache_line_aligned());
        assert_eq!(cloned.get_weights(1), store.get_weights(1));
    }
}
