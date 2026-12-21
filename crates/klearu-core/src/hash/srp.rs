//! Sparse Random Projection (SRP) hashing.
//!
//! A variant of SimHash where the random projection vectors are stored in
//! sparse format. Each component is drawn from the ternary distribution
//! `{-1, 0, +1}` with probabilities `(s/2, 1-s, s/2)` (default `s = 1/3`).
//!
//! Internally stores:
//! - Branchless flat `pos_indices`/`neg_indices` CSR rows for fast dense hashing.
//! - A transposed per-table CSC index mapping each input dimension to its
//!   non-zero `(bit, sign)` entries, so `hash_sparse` runs in `O(nnz * K * s)`
//!   (and across all `L` tables in `O(nnz * L * K * s)`) instead of
//!   `O(L * K * (D * s + nnz))`!

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::tensor::SparseVector;

use super::{HashFamily, MAX_HASH_BITS};

/// Sparse Random Projection locality-sensitive hash family.
pub struct SparseRandomProjection {
    /// Row-wise CSR offsets for positive (+1) indices: length `num_tables * k + 1`.
    pos_offsets: Vec<usize>,
    /// Flat array of positive (+1) dimension indices.
    pos_indices: Vec<u32>,
    /// Row-wise CSR offsets for negative (-1) indices: length `num_tables * k + 1`.
    neg_offsets: Vec<usize>,
    /// Flat array of negative (-1) dimension indices.
    neg_indices: Vec<u32>,
    /// Transposed per-table CSC column pointers: `csc_col_ptrs[table]` has length `input_dim + 1`.
    csc_col_ptrs: Vec<Vec<u32>>,
    /// Transposed per-table CSC entries: packed `(bit << 1) | sign_bit`
    /// (`sign_bit == 1` => `+1`, `sign_bit == 0` => `-1`).
    csc_entries: Vec<Vec<u8>>,
    input_dim: usize,
    k: usize,
    num_tables: usize,
}

impl SparseRandomProjection {
    /// Create a new Sparse Random Projection family.
    ///
    /// # Arguments
    /// * `input_dim` - Dimensionality of input vectors.
    /// * `k` - Number of hash bits per table (`<= 64`).
    /// * `num_tables` - Number of hash tables (L).
    /// * `sparsity` - Fraction of non-zero components in `[0.0, 1.0]` (default ~`1/3`).
    /// * `seed` - RNG seed for reproducibility.
    pub fn new(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        sparsity: f32,
        seed: u64,
    ) -> Self {
        assert!(
            (0.0..=1.0).contains(&sparsity),
            "sparsity must be in [0, 1]"
        );
        assert!(
            k <= MAX_HASH_BITS,
            "SparseRandomProjection: k ({k}) must be <= {MAX_HASH_BITS}"
        );

        let mut rng = StdRng::seed_from_u64(seed);
        let total = num_tables.saturating_mul(k);

        let est_half = ((total as f64) * (input_dim as f64) * (sparsity as f64) * 0.5) as usize;
        let mut pos_offsets = Vec::with_capacity(total + 1);
        let mut neg_offsets = Vec::with_capacity(total + 1);
        let mut pos_indices = Vec::with_capacity(est_half);
        let mut neg_indices = Vec::with_capacity(est_half);
        let mut csc_col_ptrs = Vec::with_capacity(num_tables);
        let mut csc_entries = Vec::with_capacity(num_tables);

        pos_offsets.push(0);
        neg_offsets.push(0);

        let prob_neg = sparsity as f64 / 2.0;
        let prob_zero_end = prob_neg + (1.0 - sparsity as f64);

        for _t in 0..num_tables {
            let mut col_counts = vec![0u32; input_dim];
            let mut table_pairs: Vec<(u32, u8)> = Vec::new();

            for bit in 0..k {
                for d in 0..input_dim {
                    let r: f64 = rng.gen();
                    if r < prob_neg {
                        neg_indices.push(d as u32);
                        col_counts[d] += 1;
                        table_pairs.push((d as u32, (bit as u8) << 1));
                    } else if r >= prob_zero_end {
                        pos_indices.push(d as u32);
                        col_counts[d] += 1;
                        table_pairs.push((d as u32, ((bit as u8) << 1) | 1));
                    }
                }
                pos_offsets.push(pos_indices.len());
                neg_offsets.push(neg_indices.len());
            }

            // Build transposed CSC for this table.
            let mut col_ptr = vec![0u32; input_dim + 1];
            let mut sum = 0u32;
            for d in 0..input_dim {
                col_ptr[d] = sum;
                sum += col_counts[d];
            }
            col_ptr[input_dim] = sum;

            let mut entries = vec![0u8; sum as usize];
            let mut cursor = col_ptr[..input_dim].to_vec();
            for (d, packed) in table_pairs {
                let idx = cursor[d as usize] as usize;
                entries[idx] = packed;
                cursor[d as usize] += 1;
            }

            csc_col_ptrs.push(col_ptr);
            csc_entries.push(entries);
        }

        Self {
            pos_offsets,
            pos_indices,
            neg_offsets,
            neg_indices,
            csc_col_ptrs,
            csc_entries,
            input_dim,
            k,
            num_tables,
        }
    }

    /// Number of non-zero entries in a specific projection `(table, bit)`.
    pub fn projection_nnz(&self, table: usize, bit: usize) -> usize {
        let p = table * self.k + bit;
        (self.pos_offsets[p + 1] - self.pos_offsets[p])
            + (self.neg_offsets[p + 1] - self.neg_offsets[p])
    }

    /// Total non-zero entries across all tables and hash bits.
    pub fn total_nonzeros(&self) -> usize {
        self.pos_indices.len() + self.neg_indices.len()
    }
}

impl HashFamily for SparseRandomProjection {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        if self.k == 0 {
            return 0;
        }
        let base = table * self.k;
        let mut hash = 0u64;
        for bit in 0..self.k {
            let p = base + bit;
            let mut sum = 0.0f32;
            for &idx in &self.pos_indices[self.pos_offsets[p]..self.pos_offsets[p + 1]] {
                sum += input[idx as usize];
            }
            for &idx in &self.neg_indices[self.neg_offsets[p]..self.neg_offsets[p + 1]] {
                sum -= input[idx as usize];
            }
            hash |= ((sum >= 0.0) as u64) << bit;
        }
        hash
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        if self.k == 0 {
            return 0;
        }
        let mut dots = [0.0f32; MAX_HASH_BITS];
        let col_ptr = &self.csc_col_ptrs[table];
        let entries = &self.csc_entries[table];

        // O(nnz * K * sparsity): only touches columns present in `input.indices`!
        for (&idx, &val) in input.indices.iter().zip(input.values.iter()) {
            let d = idx as usize;
            let start = col_ptr[d] as usize;
            let end = col_ptr[d + 1] as usize;
            for &packed in &entries[start..end] {
                let bit = (packed >> 1) as usize;
                let sign = ((packed & 1) as i32 * 2 - 1) as f32;
                dots[bit] += sign * val;
            }
        }

        let mut hash = 0u64;
        for (bit, &dot) in dots.iter().take(self.k).enumerate() {
            hash |= ((dot >= 0.0) as u64) << bit;
        }
        hash
    }

    fn k(&self) -> usize {
        self.k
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
    const SPARSITY: f32 = 1.0 / 3.0;
    const SEED: u64 = 42;

    fn random_dense(seed: u64, dim: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect()
    }

    #[test]
    fn deterministic_with_same_seed() {
        let v = random_dense(99, DIM);
        assert_deterministic(
            || Box::new(SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED)),
            &v,
        );
    }

    #[test]
    fn hash_in_range() {
        let h = SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED);
        let v = random_dense(100, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn dense_sparse_agree() {
        let h = SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED);
        let v = random_dense(101, DIM);
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn different_inputs_different_hashes() {
        let h = SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED);
        let v1 = random_dense(200, DIM);
        let v2 = random_dense(201, DIM);
        let any_differ = (0..L).any(|t| h.hash_dense(&v1, t) != h.hash_dense(&v2, t));
        assert!(any_differ, "all tables gave same hash for different inputs");
    }

    #[test]
    fn sparse_input_agrees() {
        let h = SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED);
        let mut v = vec![0.0f32; DIM];
        v[3] = 1.0;
        v[17] = -0.5;
        v[50] = 2.0;
        v[99] = -1.0;
        v[127] = 0.3;
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn zero_sparsity_all_projections_empty() {
        let h = SparseRandomProjection::new(DIM, K, L, 0.0, SEED);
        let v = random_dense(300, DIM);
        for t in 0..L {
            assert_eq!(h.hash_dense(&v, t), (1u64 << K) - 1);
        }
    }

    #[test]
    fn full_sparsity_matches_dense_distribution() {
        let h = SparseRandomProjection::new(DIM, K, L, 1.0, SEED);
        for t in 0..L {
            for b in 0..K {
                assert_eq!(h.projection_nnz(t, b), DIM);
            }
        }
        let v = random_dense(400, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn projection_sparsity_approximately_correct() {
        let h = SparseRandomProjection::new(DIM, K, L, SPARSITY, SEED);
        let total_components = L * K * DIM;
        let actual_sparsity = h.total_nonzeros() as f64 / total_components as f64;
        assert!(
            (actual_sparsity - SPARSITY as f64).abs() < 0.05,
            "expected sparsity ~{SPARSITY}, got {actual_sparsity}"
        );
    }

    #[test]
    fn high_dim_sparse_csc_agrees_with_dense() {
        let dim = 20_000;
        let h = SparseRandomProjection::new(dim, 8, 6, SPARSITY, 99);
        let sparse = SparseVector::from_pairs(
            dim,
            vec![(3, 1.25), (420, -2.5), (7777, 0.5), (19_999, -1.0)],
        );
        let dense = sparse.to_dense();
        for t in 0..6 {
            assert_eq!(h.hash_dense(&dense, t), h.hash_sparse(&sparse, t));
        }
    }
}
