//! Densified One Permutation Hashing (DOPH / MinHash).
//!
//! A single random permutation of the input dimensions is partitioned into `k`
//! balanced bins (`bin = (permuted * k) / input_dim`, eliminating trailing
//! permanently-empty bins when `k` does not divide `input_dim`). Within each
//! bin, the hash value is the minimum permuted index among non-zero entries.
//! Empty bins are densified by borrowing circularly from the next non-empty
//! bin. The `k` per-bin hashes are combined using universal multiply-shift
//! hashing taking the **high bits** `>> (64 - range_pow)`.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::tensor::SparseVector;

use super::{multiply_shift_hash, HashFamily, MAX_HASH_BITS};

/// Densified One Permutation MinHash family.
pub struct MinHash {
    /// For each table, the permutation of `[0..input_dim)`.
    /// `permutations[table][original_dim] = permuted_index`.
    permutations: Vec<Vec<u32>>,
    input_dim: usize,
    k: usize,
    num_tables: usize,
    range_pow: usize,
}

impl MinHash {
    /// Create a new MinHash (DOPH) family with `range_pow` defaulting to `k.min(64)`.
    pub fn new(input_dim: usize, k: usize, num_tables: usize, seed: u64) -> Self {
        Self::with_range_pow(input_dim, k, num_tables, k.min(MAX_HASH_BITS), seed)
    }

    /// Create a new MinHash (DOPH) family projecting into `[0, 2^range_pow)` via
    /// universal high-bit multiply-shift hashing.
    pub fn with_range_pow(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        range_pow: usize,
        seed: u64,
    ) -> Self {
        assert!(k > 0, "k must be > 0");
        assert!(input_dim > 0, "input_dim must be > 0");
        let range_pow = range_pow.min(MAX_HASH_BITS);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut permutations = Vec::with_capacity(num_tables);

        for _ in 0..num_tables {
            let mut perm: Vec<u32> = (0..input_dim as u32).collect();
            perm.shuffle(&mut rng);
            permutations.push(perm);
        }

        Self {
            permutations,
            input_dim,
            k,
            num_tables,
            range_pow,
        }
    }

    /// Map a permuted index in `0..input_dim` to a balanced bin in `0..k`.
    ///
    /// Unlike `permuted / ceil(input_dim / k)`, balanced partitioning guarantees
    /// every bin receives `floor(D/k)` or `ceil(D/k)` dimensions whenever `D >= k`
    /// (zero trailing empty bins).
    #[inline]
    fn bin_of(&self, permuted: u32) -> usize {
        ((permuted as u64 * self.k as u64) / self.input_dim as u64) as usize
    }

    /// Compute the `k` per-bin minimum permuted indices for a given table.
    fn compute_bin_mins(
        &self,
        nonzero_dims: impl Iterator<Item = u32>,
        table: usize,
    ) -> Vec<u32> {
        let perm = &self.permutations[table];
        let mut bin_mins = vec![u32::MAX; self.k];

        for dim in nonzero_dims {
            let permuted = perm[dim as usize];
            let bin = self.bin_of(permuted);
            bin_mins[bin] = bin_mins[bin].min(permuted);
        }

        bin_mins
    }

    /// Densify empty bins by borrowing from the nearest non-empty bin
    /// (searching forward, wrapping circularly).
    fn densify(bin_mins: &mut [u32]) {
        let k = bin_mins.len();
        if k == 0 {
            return;
        }

        if bin_mins.iter().all(|&v| v == u32::MAX) {
            bin_mins.fill(0);
            return;
        }

        for i in 0..k {
            if bin_mins[i] == u32::MAX {
                let mut j = (i + 1) % k;
                while bin_mins[j] == u32::MAX {
                    j = (j + 1) % k;
                }
                bin_mins[i] = bin_mins[j];
            }
        }
    }

    /// Combine `k` per-bin hash values into `[0, 2^range_pow)` using universal
    /// multiply-shift hashing (high bits `>> (64 - range_pow)`).
    fn combine(&self, bin_mins: &[u32]) -> u64 {
        if self.range_pow == 0 {
            return 0;
        }
        const PRIME: u64 = 0x517C_C1B7_2722_0A95;
        const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;

        let mut acc = 0u64;
        for (i, &h) in bin_mins.iter().enumerate() {
            acc = acc
                .wrapping_mul(PRIME)
                .wrapping_add((h as u64).wrapping_add(1).wrapping_mul(GOLD))
                .wrapping_add(i as u64);
            acc ^= acc >> 31;
        }
        multiply_shift_hash(acc, self.range_pow)
    }

    fn hash_impl(&self, nonzero_dims: impl Iterator<Item = u32>, table: usize) -> u64 {
        let mut bin_mins = self.compute_bin_mins(nonzero_dims, table);
        Self::densify(&mut bin_mins);
        self.combine(&bin_mins)
    }
}

impl HashFamily for MinHash {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        let nonzeros = input
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v != 0.0 { Some(i as u32) } else { None });
        self.hash_impl(nonzeros, table)
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        self.hash_impl(input.indices.iter().copied(), table)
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

    const DIM: usize = 128;
    const K: usize = 8;
    const L: usize = 4;
    const SEED: u64 = 42;

    fn random_dense(seed: u64, dim: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect()
    }

    #[test]
    fn deterministic_with_same_seed() {
        let v = random_dense(99, DIM);
        assert_deterministic(|| Box::new(MinHash::new(DIM, K, L, SEED)), &v);
    }

    #[test]
    fn hash_in_range() {
        let h = MinHash::new(DIM, K, L, SEED);
        let v = random_dense(100, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn dense_sparse_agree() {
        let h = MinHash::new(DIM, K, L, SEED);
        let v = random_dense(101, DIM);
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn different_inputs_different_hashes() {
        let h = MinHash::new(DIM, K, L, SEED);
        let mut v1 = vec![0.0f32; DIM];
        let mut v2 = vec![0.0f32; DIM];
        for i in 0..DIM / 2 {
            v1[i] = 1.0;
        }
        for i in DIM / 2..DIM {
            v2[i] = 1.0;
        }
        let any_differ = (0..L).any(|t| h.hash_dense(&v1, t) != h.hash_dense(&v2, t));
        assert!(any_differ, "all tables gave same hash for different inputs");
    }

    #[test]
    fn densification_handles_empty_bins() {
        let h = MinHash::new(DIM, K, L, SEED);
        let sparse = SparseVector::from_pairs(DIM, vec![(10, 1.0)]);
        let max = 1u64 << K;
        for t in 0..L {
            let hv = h.hash_sparse(&sparse, t);
            assert!(hv < max, "table {t}: hash {hv} >= {max}");
        }
    }

    #[test]
    fn no_trailing_empty_bin_when_k_does_not_divide_dim() {
        // Previously dim=10, k=6 gave bin_size = ceil(10/6) = 2, leaving bin 5 permanently empty!
        let h = MinHash::new(10, 6, 2, SEED);
        let all_dims: Vec<u32> = (0..10).collect();
        let mins = h.compute_bin_mins(all_dims.into_iter(), 0);
        assert!(
            mins.iter().all(|&m| m != u32::MAX),
            "all 6 bins should be populated for dim=10, got {mins:?}"
        );
    }

    #[test]
    fn high_bit_multiply_shift_mixes_even_values() {
        // Even-only bin mins should not force bit 0 to 0.
        let h = MinHash::with_range_pow(32, 4, 1, 8, SEED);
        let mut saw_odd = false;
        for base in (0u32..40).step_by(2) {
            let hv = h.combine(&[base, base + 2, base + 4, base + 6]);
            assert!(hv < 256);
            if hv & 1 == 1 {
                saw_odd = true;
            }
        }
        assert!(saw_odd, "multiply-shift high bits should mix even inputs into odd hashes");
    }

    #[test]
    fn all_empty_vector_hashes() {
        let h = MinHash::new(DIM, K, L, SEED);
        let sparse = SparseVector::new(DIM);
        let h1: Vec<u64> = (0..L).map(|t| h.hash_sparse(&sparse, t)).collect();
        let h2: Vec<u64> = (0..L).map(|t| h.hash_sparse(&sparse, t)).collect();
        assert_eq!(h1, h2);
    }

    #[test]
    fn sparse_input_agrees_with_dense_conversion() {
        let h = MinHash::new(DIM, K, L, SEED);
        let mut v = vec![0.0f32; DIM];
        v[3] = 1.0;
        v[17] = -0.5;
        v[50] = 2.0;
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn densify_circular_borrow() {
        let mut bins = vec![u32::MAX, 5, u32::MAX, u32::MAX];
        MinHash::densify(&mut bins);
        assert_eq!(bins, vec![5, 5, 5, 5]);
    }
}
