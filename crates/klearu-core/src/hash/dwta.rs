//! Densified Winner-Take-All (DWTA) hashing (Chen & Shrivastava, UAI 2018).
//!
//! Each hash table draws a **single random permutation** of `[0..input_dim)`
//! and partitions it into `k` balanced bins. Within each non-empty bin (a bin
//! containing at least one non-zero coordinate), the hash value is the local
//! argmax position among non-zero entries. Empty bins are **densified** by
//! borrowing circularly from the next non-empty bin with a stable SplitMix64
//! offset keyed by `(seed, table, empty_bin, borrow_distance)`.
//!
//! Both `hash_dense` and `hash_sparse` operate exclusively on non-zero entries
//! (`v != 0.0`) with deterministic tie-breaking, guaranteeing exact agreement
//! even when bins contain only negative values alongside zeros.
//!
//! All `k` bin hashes are combined via universal multiply-shift hashing into
//! `[0, 2^range_pow)` so zero bins are truncated.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::tensor::SparseVector;

use super::{multiply_shift_hash, splitmix64, HashFamily, MAX_HASH_BITS};

/// Densified Winner-Take-All hash family.
pub struct DwtaHash {
    /// For each table `t` and original dimension `d`: `(bin, local_pos)` in
    /// the table's single partitioned permutation.
    /// Layout: `dim_map[table * input_dim + d]`.
    dim_map: Vec<(u32, u32)>,
    input_dim: usize,
    k: usize,
    num_tables: usize,
    range_pow: usize,
    seed: u64,
}

impl DwtaHash {
    /// Create a new `DwtaHash` family.
    ///
    /// Note: `_window_size` is accepted for API compatibility; genuine DWTA
    /// partitions a single full permutation of `0..input_dim` into `k` balanced
    /// bins per table. `range_pow` defaults to `k.min(64)`.
    pub fn new(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        _window_size: usize,
        seed: u64,
    ) -> Self {
        Self::with_range_pow(input_dim, k, num_tables, k.min(MAX_HASH_BITS), seed)
    }

    /// Create a new `DwtaHash` family projecting all `k` bins into `[0, 2^range_pow)`
    /// via universal multiply-shift hashing.
    pub fn with_range_pow(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        range_pow: usize,
        seed: u64,
    ) -> Self {
        assert!(input_dim > 0, "DwtaHash: input_dim must be > 0");
        assert!(k > 0 && k <= MAX_HASH_BITS, "DwtaHash: k ({k}) must be in 1..={MAX_HASH_BITS}");
        let range_pow = range_pow.min(MAX_HASH_BITS);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut dim_map = vec![(0u32, 0u32); num_tables * input_dim];
        let mut perm: Vec<usize> = (0..input_dim).collect();

        for t in 0..num_tables {
            perm.shuffle(&mut rng);
            let mut bin_counts = vec![0u32; k];
            let table_slice = &mut dim_map[t * input_dim..(t + 1) * input_dim];
            // Assign each permuted position `p` to balanced bin `(p * k) / input_dim`.
            for (p, &orig_dim) in perm.iter().enumerate() {
                let bin = ((p as u64 * k as u64) / input_dim as u64) as usize;
                let local_pos = bin_counts[bin];
                bin_counts[bin] += 1;
                table_slice[orig_dim] = (bin as u32, local_pos);
            }
        }

        Self {
            dim_map,
            input_dim,
            k,
            num_tables,
            range_pow,
            seed,
        }
    }

    /// Output bit width (`range_pow`) of hash codes.
    #[inline]
    pub fn range_pow(&self) -> usize {
        self.range_pow
    }

    /// Core DWTA hashing over an iterator of `(dim_index, value)` non-zero pairs.
    ///
    /// Both `hash_dense` and `hash_sparse` route through this method, skipping
    /// exact zeros (`v == 0.0`) so negative values in otherwise-zero bins are
    /// handled identically across dense and sparse representations.
    fn hash_nonzeros(
        &self,
        table: usize,
        nonzeros: impl Iterator<Item = (usize, f32)>,
    ) -> u64 {
        let k = self.k;
        let table_map = &self.dim_map[table * self.input_dim..(table + 1) * self.input_dim];

        // Stack-allocated arrays since k <= 64 (zero heap allocations!).
        let mut best_vals = [f32::NEG_INFINITY; MAX_HASH_BITS];
        let mut best_pos = [u32::MAX; MAX_HASH_BITS];

        for (dim, val) in nonzeros {
            if val == 0.0 || dim >= self.input_dim {
                continue;
            }
            let (bin, local_pos) = table_map[dim];
            let b = bin as usize;
            let cur_val = best_vals[b];
            let cur_pos = best_pos[b];
            // Deterministic order-independent tie-breaking on `local_pos`.
            if cur_pos == u32::MAX || val > cur_val || (val == cur_val && local_pos < cur_pos) {
                best_vals[b] = val;
                best_pos[b] = local_pos;
            }
        }

        // Snapshot non-empty bins before circular densification.
        let mut final_bins = [0u64; MAX_HASH_BITS];
        let any_nonempty = best_pos[..k].iter().any(|&p| p != u32::MAX);

        if any_nonempty {
            for b in 0..k {
                if best_pos[b] != u32::MAX {
                    final_bins[b] = best_pos[b] as u64;
                } else {
                    // Circularly borrow from the nearest forward non-empty bin `src`,
                    // adding a stable SplitMix64 offset keyed on (seed, table, b, dist)
                    // so borrowed values do not spuriously collide with native winners.
                    let mut dist = 1usize;
                    while dist < k {
                        let src = (b + dist) % k;
                        if best_pos[src] != u32::MAX {
                            let offset = splitmix64(
                                self.seed
                                    ^ ((table as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    ^ ((b as u64) << 16)
                                    ^ (dist as u64),
                            );
                            final_bins[b] = (best_pos[src] as u64).wrapping_add(offset);
                            break;
                        }
                        dist += 1;
                    }
                }
            }
        } else {
            // All-zero input: stable deterministic fallback per (seed, table, bin).
            for b in 0..k {
                final_bins[b] = splitmix64(
                    self.seed
                        ^ ((table as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
                        ^ (b as u64),
                );
            }
        }

        // Combine all `k` bins via universal multiply-shift hashing (zero truncation).
        const PRIME: u64 = 0x517C_C1B7_2722_0A95;
        const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut acc = splitmix64(self.seed ^ (table as u64));
        for (b, &val) in final_bins[..k].iter().enumerate() {
            acc = acc
                .wrapping_mul(PRIME)
                .wrapping_add(val.wrapping_add(1).wrapping_mul(GOLD))
                .wrapping_add(b as u64);
            acc ^= acc >> 31;
        }
        multiply_shift_hash(acc, self.range_pow)
    }
}

impl HashFamily for DwtaHash {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        self.hash_nonzeros(table, input.iter().copied().enumerate())
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        self.hash_nonzeros(
            table,
            input
                .indices
                .iter()
                .zip(input.values.iter())
                .map(|(&idx, &val)| (idx as usize, val)),
        )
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
        assert_deterministic(|| Box::new(DwtaHash::new(DIM, K, L, WINDOW, SEED)), &v);
    }

    #[test]
    fn hash_in_range() {
        let h = DwtaHash::new(DIM, K, L, WINDOW, SEED);
        let v = random_dense(100, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn dense_sparse_agree_when_fully_dense() {
        let h = DwtaHash::new(DIM, K, L, WINDOW, SEED);
        let v = random_dense(101, DIM);
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn dense_sparse_agree_with_empty_windows_and_negative_values() {
        // Only negative non-zeros and many empty bins!
        // Both hash_dense and hash_sparse must skip 0.0 and agree bit-for-bit.
        let h = DwtaHash::with_range_pow(DIM, 8, 6, 10, SEED);
        let sparse = SparseVector::from_pairs(DIM, vec![(5, -3.0), (20, -0.5), (63, -10.0)]);
        let dense = sparse.to_dense();
        for t in 0..6 {
            assert_eq!(
                h.hash_dense(&dense, t),
                h.hash_sparse(&sparse, t),
                "table {t}: dense and sparse DWTA disagreed on negative sparse vector"
            );
        }

        // Changing which single coordinate is active must change the borrowed bin
        // values (unlike a static constant fallback that ignores the input).
        let sparse_a = SparseVector::from_pairs(DIM, vec![(1, 1.0)]);
        let sparse_b = SparseVector::from_pairs(DIM, vec![(2, 1.0)]);
        let any_differ = (0..6).any(|t| h.hash_sparse(&sparse_a, t) != h.hash_sparse(&sparse_b, t));
        assert!(
            any_differ,
            "circular densification should propagate input information across empty bins"
        );
    }

    #[test]
    fn sparse_input_produces_valid_hash() {
        let h = DwtaHash::new(DIM, K, L, WINDOW, SEED);
        let sparse = SparseVector::from_pairs(DIM, vec![(5, 1.0), (20, -2.0), (63, 0.5)]);
        let max = 1u64 << h.hash_bits();
        for t in 0..L {
            let hv = h.hash_sparse(&sparse, t);
            assert!(hv < max, "table {t}: hash {hv} >= {max}");
        }
    }

    #[test]
    fn empty_sparse_still_hashes() {
        let h = DwtaHash::new(DIM, K, L, WINDOW, SEED);
        let sparse = SparseVector::new(DIM);
        let dense = vec![0.0f32; DIM];
        for t in 0..L {
            assert_eq!(h.hash_sparse(&sparse, t), h.hash_dense(&dense, t));
        }
    }

    #[test]
    fn different_inputs_different_hashes() {
        let h = DwtaHash::new(DIM, K, L, WINDOW, SEED);
        let v1 = random_dense(200, DIM);
        let v2 = random_dense(201, DIM);
        let any_differ = (0..L).any(|t| h.hash_dense(&v1, t) != h.hash_dense(&v2, t));
        assert!(any_differ, "all tables gave same hash for different inputs");
    }

    #[test]
    fn invariant_to_positive_scaling() {
        let h = DwtaHash::with_range_pow(DIM, 8, 4, 12, SEED);
        let sparse = SparseVector::from_pairs(DIM, vec![(2, -1.5), (17, 2.0), (45, -0.2), (60, 0.7)]);
        let scaled = SparseVector::from_pairs(DIM, vec![(2, -6.0), (17, 8.0), (45, -0.8), (60, 2.8)]);
        for t in 0..4 {
            assert_eq!(h.hash_sparse(&sparse, t), h.hash_sparse(&scaled, t));
        }
    }
}
