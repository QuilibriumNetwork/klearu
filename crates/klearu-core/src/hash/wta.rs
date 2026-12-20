//! Winner-Take-All (WTA) hashing.
//!
//! For each of `k` hash functions, a random "window" of `window_size` dimension
//! indices is drawn. The argmax within each window yields an ordinal ranking
//! hash invariant to positive monotone transformations of the input.
//!
//! All `k` window argmaxes are combined via universal multiply-shift hashing
//! into `[0, 2^range_pow)` so zero hash windows are ever silently truncated.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::tensor::SparseVector;

use super::{multiply_shift_hash, HashFamily, MAX_HASH_BITS};

/// Winner-Take-All locality-sensitive hash family.
///
/// Stores all windows in a single flat `Vec<u32>` of length
/// `num_tables * k * window_size` for cache locality, and combines all `k`
/// window argmaxes via universal multiply-shift hashing into `range_pow` bits.
pub struct WtaHash {
    /// Flat array of window indices: `windows[(table * k + h) * window_size .. +window_size]`.
    windows: Vec<u32>,
    input_dim: usize,
    k: usize,
    num_tables: usize,
    window_size: usize,
    range_pow: usize,
}

impl WtaHash {
    /// Create a new `WtaHash` family with `range_pow` defaulting to `k.min(64)`.
    ///
    /// # Arguments
    /// * `input_dim` - Dimensionality of input vectors.
    /// * `k` - Number of hash functions (windows) per table (`<= 64`).
    /// * `num_tables` - Number of hash tables (L).
    /// * `window_size` - Number of dimensions sampled per window (`1..=input_dim`).
    /// * `seed` - RNG seed for reproducibility.
    pub fn new(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        window_size: usize,
        seed: u64,
    ) -> Self {
        Self::with_range_pow(input_dim, k, num_tables, window_size, k.min(MAX_HASH_BITS), seed)
    }

    /// Create a new `WtaHash` family projecting all `k` windows into `[0, 2^range_pow)`
    /// via universal multiply-shift hashing (zero window truncation).
    pub fn with_range_pow(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        window_size: usize,
        range_pow: usize,
        seed: u64,
    ) -> Self {
        assert!(
            window_size > 0 && window_size <= input_dim,
            "window_size ({window_size}) must be in 1..={input_dim}"
        );
        assert!(
            k <= MAX_HASH_BITS,
            "WtaHash: k ({k}) must be <= {MAX_HASH_BITS}"
        );
        let range_pow = range_pow.min(MAX_HASH_BITS);

        let mut rng = StdRng::seed_from_u64(seed);
        let all_dims: Vec<u32> = (0..input_dim as u32).collect();
        let mut windows = Vec::with_capacity(num_tables * k * window_size);

        for _ in 0..num_tables {
            for _ in 0..k {
                let mut perm = all_dims.clone();
                // Partial Fisher-Yates: only shuffle the first `window_size` elements.
                let (chosen, _) = perm.partial_shuffle(&mut rng, window_size);
                windows.extend_from_slice(chosen);
            }
        }

        Self {
            windows,
            input_dim,
            k,
            num_tables,
            window_size,
            range_pow,
        }
    }

    /// Window size used by this hash family.
    #[inline]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Output bit width (`range_pow`) of hash codes.
    #[inline]
    pub fn range_pow(&self) -> usize {
        self.range_pow
    }

    /// Find the argmax position within a window for a dense input.
    #[inline]
    fn argmax_dense(input: &[f32], window: &[u32]) -> usize {
        let mut best_pos = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (pos, &dim_idx) in window.iter().enumerate() {
            let v = input[dim_idx as usize];
            if v > best_val {
                best_val = v;
                best_pos = pos;
            }
        }
        best_pos
    }

    /// Find the argmax position within a window for a sparse input without
    /// materializing an `O(input_dim)` dense buffer.
    #[inline]
    fn argmax_sparse(input: &SparseVector, window: &[u32]) -> usize {
        let mut best_pos = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (pos, &dim_idx) in window.iter().enumerate() {
            let v = match input.indices.binary_search(&dim_idx) {
                Ok(idx) => input.values[idx],
                Err(_) => 0.0,
            };
            if v > best_val {
                best_val = v;
                best_pos = pos;
            }
        }
        best_pos
    }

    /// Combine all `k` window argmaxes into `[0, 2^range_pow)` using universal
    /// multiply-shift hashing so every window contributes to the final code.
    #[inline]
    fn combine_argmaxes(&self, table: usize, mut next_argmax: impl FnMut(&[u32]) -> usize) -> u64 {
        if self.k == 0 || self.range_pow == 0 {
            return 0;
        }
        const PRIME: u64 = 0x517C_C1B7_2722_0A95;
        const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut acc = GOLD ^ (table as u64).wrapping_mul(PRIME);
        let table_base = table * self.k * self.window_size;
        for h_idx in 0..self.k {
            let start = table_base + h_idx * self.window_size;
            let window = &self.windows[start..start + self.window_size];
            let argmax = next_argmax(window) as u64;
            acc = acc
                .wrapping_mul(PRIME)
                .wrapping_add((argmax + 1).wrapping_mul(GOLD))
                .wrapping_add(h_idx as u64);
            acc ^= acc >> 31;
        }
        multiply_shift_hash(acc, self.range_pow)
    }
}

impl HashFamily for WtaHash {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        self.combine_argmaxes(table, |window| Self::argmax_dense(input, window))
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        self.combine_argmaxes(table, |window| Self::argmax_sparse(input, window))
    }

    fn k(&self) -> usize {
        self.k
    }

    fn hash_bits(&self) -> usize {
        self.range_pow
    }

    fn input_dim(&self) -> usize {
        self.input_dim
    }

    fn num_tables(&self) -> usize {
        self.num_tables
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::test_helpers::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const DIM: usize = 64;
    const K: usize = 4;
    const L: usize = 3;
    const WINDOW: usize = 8;
    const SEED: u64 = 42;

    fn random_dense(seed: u64, dim: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect()
    }

    #[test]
    fn deterministic_with_same_seed() {
        let v = random_dense(99, DIM);
        assert_deterministic(
            || Box::new(WtaHash::new(DIM, K, L, WINDOW, SEED)),
            &v,
        );
    }

    #[test]
    fn hash_in_range() {
        let h = WtaHash::new(DIM, K, L, WINDOW, SEED);
        let v = random_dense(100, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn with_range_pow_respects_range_and_uses_all_windows() {
        // K=12 windows of size 8 (36 raw bits) projected into range_pow=10 without truncation.
        let h = WtaHash::with_range_pow(DIM, 12, 4, 8, 10, SEED);
        let v = random_dense(100, DIM);
        let max = 1u64 << 10;
        for t in 0..4 {
            assert!(h.hash_dense(&v, t) < max);
        }
        // Modifying a dimension that only appears in later windows should change the hash.
        let mut v2 = v.clone();
        let last_win_start = (0 * 12 + 11) * 8;
        let last_win = &h.windows[last_win_start..last_win_start + 8];
        // Boost the non-max element in the last window so only its argmax changes.
        let orig_arg = WtaHash::argmax_dense(&v, last_win);
        let alt_pos = (orig_arg + 1) % last_win.len();
        v2[last_win[alt_pos] as usize] = 1e6;
        // Across multiple tables/seeds, changing the last window changes the hash.
        assert_ne!(h.hash_dense(&v, 0), h.hash_dense(&v2, 0));
    }

    #[test]
    fn dense_sparse_agree() {
        let h = WtaHash::new(DIM, K, L, WINDOW, SEED);
        let v = random_dense(101, DIM);
        assert_dense_sparse_agree(&h, &v);

        // Also test sparse vector with negative values and zeros.
        let mut sparse_neg = vec![0.0f32; DIM];
        sparse_neg[3] = -2.0;
        sparse_neg[10] = -0.5;
        sparse_neg[25] = 1.5;
        assert_dense_sparse_agree(&h, &sparse_neg);
    }

    #[test]
    fn different_inputs_different_hashes() {
        let h = WtaHash::new(DIM, K, L, WINDOW, SEED);
        let v1 = random_dense(200, DIM);
        let v2 = random_dense(201, DIM);
        let any_differ = (0..L).any(|t| h.hash_dense(&v1, t) != h.hash_dense(&v2, t));
        assert!(any_differ, "all tables gave same hash for different inputs");
    }

    #[test]
    fn invariant_to_positive_scaling() {
        let h = WtaHash::new(DIM, K, L, WINDOW, SEED);
        let v: Vec<f32> = random_dense(300, DIM);
        let v_scaled: Vec<f32> = v.iter().map(|x| x * 3.0).collect();
        for t in 0..L {
            assert_eq!(
                h.hash_dense(&v, t),
                h.hash_dense(&v_scaled, t),
                "scaling changed hash at table {t}"
            );
        }
    }
}
