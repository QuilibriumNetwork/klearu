//! Locality-Sensitive Hashing families for the SLIDE algorithm.
//!
//! Each hash family implements the [`HashFamily`] trait, which provides both
//! dense and sparse hashing for a configurable number of tables and hash bits.

mod dwta;
mod minhash;
mod mips;
mod simhash;
mod srp;
mod wta;

pub use dwta::DwtaHash;
pub use minhash::MinHash;
pub use mips::{
    augment_mips_query, augment_mips_weight, compute_max_norm, SimpleMipsHash, SimpleMipsIndex,
};
pub use simhash::SimHash;
pub use srp::SparseRandomProjection;
pub use wta::WtaHash;

use crate::tensor::SparseVector;

/// Maximum supported hash bit width per table (`u64` capacity).
pub const MAX_HASH_BITS: usize = 64;

/// Fast, stable SplitMix64 mixing function (platform- and toolchain-independent).
#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Universal multiply-shift projection of a 64-bit accumulator into `[0, 2^range_pow)`.
#[inline]
pub(crate) fn multiply_shift_hash(acc: u64, range_pow: usize) -> u64 {
    if range_pow == 0 {
        0
    } else if range_pow >= 64 {
        acc
    } else {
        // Odd 64-bit multiplier; take the top `range_pow` bits (highest entropy).
        const MULT: u64 = 0xBF58_476D_1CE4_E5B9;
        acc.wrapping_mul(MULT) >> (64 - range_pow)
    }
}

/// A family of locality-sensitive hash functions.
///
/// Each family is constructed with L tables and K hash functions per table.
/// Hashing a vector produces a hash code for each table.
pub trait HashFamily: Send + Sync {
    /// Hash a dense vector, returning the hash code for a given table.
    fn hash_dense(&self, input: &[f32], table: usize) -> u64;

    /// Hash a sparse vector, returning the hash code for a given table.
    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64;

    /// Hash a dense vector across all tables into `out` (length >= `num_tables()`).
    fn hash_dense_all(&self, input: &[f32], out: &mut [u64]) {
        let l = self.num_tables();
        debug_assert!(out.len() >= l);
        for (t, slot) in out.iter_mut().take(l).enumerate() {
            *slot = self.hash_dense(input, t);
        }
    }

    /// Hash a sparse vector across all tables into `out` (length >= `num_tables()`).
    fn hash_sparse_all(&self, input: &SparseVector, out: &mut [u64]) {
        let l = self.num_tables();
        debug_assert!(out.len() >= l);
        for (t, slot) in out.iter_mut().take(l).enumerate() {
            *slot = self.hash_sparse(input, t);
        }
    }

    /// Number of hash functions/bits per table (K).
    fn k(&self) -> usize;

    /// Effective bit width of the codes returned by `hash_dense` / `hash_sparse`.
    /// Defaults to `self.k().min(64)`.
    fn hash_bits(&self) -> usize {
        self.k().min(MAX_HASH_BITS)
    }

    /// Input dimensionality this family was constructed for.
    fn input_dim(&self) -> usize;

    /// Number of tables (L).
    fn num_tables(&self) -> usize;
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    /// Build a dense vector and its sparse twin, hash both, assert equal.
    pub fn assert_dense_sparse_agree<H: HashFamily>(h: &H, dense: &[f32]) {
        let sparse = SparseVector::from_dense(dense);
        for t in 0..h.num_tables() {
            let hd = h.hash_dense(dense, t);
            let hs = h.hash_sparse(&sparse, t);
            assert_eq!(
                hd, hs,
                "table {t}: dense hash {hd} != sparse hash {hs}"
            );
        }
    }

    /// Verify hash values are in `[0, 2^hash_bits)`.
    pub fn assert_hash_in_range<H: HashFamily>(h: &H, dense: &[f32]) {
        let bits = h.hash_bits();
        let max = if bits >= 64 { u64::MAX } else { 1u64 << bits };
        for t in 0..h.num_tables() {
            let hv = h.hash_dense(dense, t);
            if bits < 64 {
                assert!(hv < max, "table {t}: hash {hv} >= {max}");
            }
        }
    }

    /// Verify determinism: building twice from same seed gives same hashes.
    pub fn assert_deterministic<F>(build: F, dense: &[f32])
    where
        F: Fn() -> Box<dyn HashFamily>,
    {
        let h1 = build();
        let h2 = build();
        for t in 0..h1.num_tables() {
            assert_eq!(
                h1.hash_dense(dense, t),
                h2.hash_dense(dense, t),
                "table {t}: non-deterministic"
            );
        }
    }
}
