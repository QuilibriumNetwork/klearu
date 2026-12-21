//! SimHash -- random hyperplane hashing.
//!
//! `h(x) = sign(r . x)` where each component of `r` is drawn from `{-1, 0, +1}`
//! with probabilities `(1/6, 2/3, 1/6)`. The sparse ternary distribution
//! reduces both storage and computation while preserving angular LSH
//! properties.
//!
//! Projections are flattened into contiguous memory for branchless SIMD
//! execution (`gemv_4rows_simd` / `dense_dot_dense_simd` /
//! `sparse_dot_dense_simd`), switching automatically to a branchless sparse
//! index layout for very high-dimensional inputs so memory stays bounded.

use klearu_accel::simd::{dense_dot_dense_simd, gemv_4rows_simd, sparse_dot_dense_simd};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::tensor::SparseVector;

use super::{HashFamily, MAX_HASH_BITS};

/// Maximum flat `f32` element budget (~32 MB) before switching to compact
/// branchless index storage for very high-dimensional inputs.
const DENSE_F32_ELEMENT_LIMIT: usize = 8_000_000;

enum SimHashStorage {
    /// Contiguous row-major `f32` matrix of shape `[num_tables * k, input_dim]`
    /// with entries in `{-1.0, 0.0, +1.0}` for branchless 4-row tiled SIMD GEMV.
    DenseSimd { planes: Vec<f32> },
    /// Compact branchless CSR (for dense input) + per-table CSC (for sparse input).
    CompactSparse {
        pos_offsets: Vec<usize>,
        pos_indices: Vec<u32>,
        neg_offsets: Vec<usize>,
        neg_indices: Vec<u32>,
        /// Per-table CSC column pointers: `csc_col_ptrs[table][dim..=dim+1]`.
        csc_col_ptrs: Vec<Vec<u32>>,
        /// Per-table CSC entries packing `(bit << 1) | sign_bit` (`sign_bit=1` => `+1`, `0` => `-1`).
        csc_entries: Vec<Vec<u8>>,
    },
}

/// Random-hyperplane (SimHash) locality-sensitive hash family.
///
/// Stores `num_tables * k` random ternary vectors of dimension `input_dim`.
/// Each vector's components are drawn from `{-1, 0, +1}` with probabilities
/// `(1/6, 2/3, 1/6)`.
pub struct SimHash {
    storage: SimHashStorage,
    input_dim: usize,
    k: usize,
    num_tables: usize,
}

impl SimHash {
    /// Create a new SimHash family.
    ///
    /// # Arguments
    /// * `input_dim` - Dimensionality of input vectors.
    /// * `k` - Number of hash bits per table (`<= 64`).
    /// * `num_tables` - Number of hash tables (L).
    /// * `seed` - RNG seed for reproducibility.
    ///
    /// # Panics
    ///
    /// Panics if `k > 64`.
    pub fn new(input_dim: usize, k: usize, num_tables: usize, seed: u64) -> Self {
        assert!(
            k <= MAX_HASH_BITS,
            "SimHash: k ({k}) must be <= {MAX_HASH_BITS}"
        );

        let mut rng = StdRng::seed_from_u64(seed);
        let total_planes = num_tables.saturating_mul(k);
        let total_elems = total_planes.saturating_mul(input_dim);

        let storage = if total_elems <= DENSE_F32_ELEMENT_LIMIT {
            let mut planes = Vec::with_capacity(total_elems);
            for _ in 0..total_planes {
                for _ in 0..input_dim {
                    planes.push(sample_ternary(&mut rng) as f32);
                }
            }
            SimHashStorage::DenseSimd { planes }
        } else {
            let mut pos_offsets = Vec::with_capacity(total_planes + 1);
            let mut neg_offsets = Vec::with_capacity(total_planes + 1);
            let mut pos_indices = Vec::with_capacity(total_elems / 6);
            let mut neg_indices = Vec::with_capacity(total_elems / 6);
            let mut csc_col_ptrs = Vec::with_capacity(num_tables);
            let mut csc_entries = Vec::with_capacity(num_tables);

            pos_offsets.push(0);
            neg_offsets.push(0);

            for _t in 0..num_tables {
                // Temporarily store (dim, packed) per table to build CSC cleanly.
                let mut col_counts = vec![0u32; input_dim];
                let mut table_pairs: Vec<(u32, u8)> = Vec::new();

                for bit in 0..k {
                    for d in 0..input_dim {
                        let v = sample_ternary(&mut rng);
                        if v == 1 {
                            pos_indices.push(d as u32);
                            col_counts[d] += 1;
                            table_pairs.push((d as u32, ((bit as u8) << 1) | 1));
                        } else if v == -1 {
                            neg_indices.push(d as u32);
                            col_counts[d] += 1;
                            table_pairs.push((d as u32, (bit as u8) << 1));
                        }
                    }
                    pos_offsets.push(pos_indices.len());
                    neg_offsets.push(neg_indices.len());
                }

                // Prefix sum for CSC column pointers.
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
                    let pos = cursor[d as usize] as usize;
                    entries[pos] = packed;
                    cursor[d as usize] += 1;
                }

                csc_col_ptrs.push(col_ptr);
                csc_entries.push(entries);
            }

            SimHashStorage::CompactSparse {
                pos_offsets,
                pos_indices,
                neg_offsets,
                neg_indices,
                csc_col_ptrs,
                csc_entries,
            }
        };

        Self {
            storage,
            input_dim,
            k,
            num_tables,
        }
    }
}

/// Sample from `{-1, 0, +1}` with probabilities `(1/6, 2/3, 1/6)`.
#[inline]
fn sample_ternary(rng: &mut StdRng) -> i8 {
    let r: f64 = rng.gen();
    if r < 1.0 / 6.0 {
        -1
    } else if r < 1.0 / 6.0 + 2.0 / 3.0 {
        0
    } else {
        1
    }
}

impl HashFamily for SimHash {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        if self.k == 0 {
            return 0;
        }
        let dim = self.input_dim;
        let base_plane = table * self.k;
        let mut hash = 0u64;

        match &self.storage {
            SimHashStorage::DenseSimd { planes } => {
                let mut bit = 0;
                while bit + 4 <= self.k {
                    let o0 = (base_plane + bit) * dim;
                    let o1 = o0 + dim;
                    let o2 = o1 + dim;
                    let o3 = o2 + dim;
                    let dots = gemv_4rows_simd(
                        &planes[o0..o0 + dim],
                        &planes[o1..o1 + dim],
                        &planes[o2..o2 + dim],
                        &planes[o3..o3 + dim],
                        input,
                    );
                    hash |= ((dots[0] >= 0.0) as u64) << bit;
                    hash |= ((dots[1] >= 0.0) as u64) << (bit + 1);
                    hash |= ((dots[2] >= 0.0) as u64) << (bit + 2);
                    hash |= ((dots[3] >= 0.0) as u64) << (bit + 3);
                    bit += 4;
                }
                while bit < self.k {
                    let o = (base_plane + bit) * dim;
                    let dot = dense_dot_dense_simd(&planes[o..o + dim], input);
                    hash |= ((dot >= 0.0) as u64) << bit;
                    bit += 1;
                }
            }
            SimHashStorage::CompactSparse {
                pos_offsets,
                pos_indices,
                neg_offsets,
                neg_indices,
                ..
            } => {
                for bit in 0..self.k {
                    let p = base_plane + bit;
                    let mut sum = 0.0f32;
                    for &idx in &pos_indices[pos_offsets[p]..pos_offsets[p + 1]] {
                        sum += input[idx as usize];
                    }
                    for &idx in &neg_indices[neg_offsets[p]..neg_offsets[p + 1]] {
                        sum -= input[idx as usize];
                    }
                    hash |= ((sum >= 0.0) as u64) << bit;
                }
            }
        }

        hash
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        if self.k == 0 {
            return 0;
        }
        let mut hash = 0u64;

        match &self.storage {
            SimHashStorage::DenseSimd { planes } => {
                let dim = self.input_dim;
                let base_plane = table * self.k;
                for bit in 0..self.k {
                    let o = (base_plane + bit) * dim;
                    let dot = sparse_dot_dense_simd(
                        &input.indices,
                        &input.values,
                        &planes[o..o + dim],
                    );
                    hash |= ((dot >= 0.0) as u64) << bit;
                }
            }
            SimHashStorage::CompactSparse {
                csc_col_ptrs,
                csc_entries,
                ..
            } => {
                let mut dots = [0.0f32; MAX_HASH_BITS];
                let col_ptr = &csc_col_ptrs[table];
                let entries = &csc_entries[table];
                for (&idx, &val) in input.indices.iter().zip(input.values.iter()) {
                    let d = idx as usize;
                    let start = col_ptr[d] as usize;
                    let end = col_ptr[d + 1] as usize;
                    for &packed in &entries[start..end] {
                        let bit = (packed >> 1) as usize;
                        // Branchless sign: bit 0 is 1 => +1.0, 0 => -1.0.
                        let sign = ((packed & 1) as i32 * 2 - 1) as f32;
                        dots[bit] += sign * val;
                    }
                }
                for (bit, &dot) in dots.iter().take(self.k).enumerate() {
                    hash |= ((dot >= 0.0) as u64) << bit;
                }
            }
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
    const SEED: u64 = 42;

    fn random_dense(seed: u64, dim: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect()
    }

    #[test]
    fn deterministic_with_same_seed() {
        let v = random_dense(99, DIM);
        assert_deterministic(|| Box::new(SimHash::new(DIM, K, L, SEED)), &v);
    }

    #[test]
    fn hash_in_range() {
        let h = SimHash::new(DIM, K, L, SEED);
        let v = random_dense(100, DIM);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn dense_sparse_agree() {
        let h = SimHash::new(DIM, K, L, SEED);
        let v = random_dense(101, DIM);
        assert_dense_sparse_agree(&h, &v);
    }

    #[test]
    fn different_inputs_different_hashes() {
        let h = SimHash::new(DIM, K, L, SEED);
        let v1 = random_dense(200, DIM);
        let v2 = random_dense(201, DIM);
        let any_differ = (0..L).any(|t| h.hash_dense(&v1, t) != h.hash_dense(&v2, t));
        assert!(any_differ, "all tables gave same hash for different inputs");
    }

    #[test]
    fn ternary_distribution() {
        let mut rng = StdRng::seed_from_u64(0);
        let n = 60_000;
        let mut counts = [0usize; 3]; // -1, 0, 1
        for _ in 0..n {
            let v = sample_ternary(&mut rng);
            counts[(v + 1) as usize] += 1;
        }
        let frac_neg = counts[0] as f64 / n as f64;
        let frac_zero = counts[1] as f64 / n as f64;
        let frac_pos = counts[2] as f64 / n as f64;
        assert!((frac_neg - 1.0 / 6.0).abs() < 0.02, "P(-1) = {frac_neg}");
        assert!((frac_zero - 2.0 / 3.0).abs() < 0.02, "P(0) = {frac_zero}");
        assert!((frac_pos - 1.0 / 6.0).abs() < 0.02, "P(+1) = {frac_pos}");
    }

    #[test]
    fn sparse_input_with_few_nonzeros() {
        let h = SimHash::new(DIM, K, L, SEED);
        let mut v = vec![0.0f32; DIM];
        v[3] = 1.0;
        v[17] = -0.5;
        v[50] = 2.0;
        v[99] = -1.0;
        v[127] = 0.3;
        assert_dense_sparse_agree(&h, &v);
        assert_hash_in_range(&h, &v);
    }

    #[test]
    fn zero_vector() {
        let h = SimHash::new(DIM, K, L, SEED);
        let v = vec![0.0f32; DIM];
        for t in 0..L {
            let hv = h.hash_dense(&v, t);
            assert_eq!(hv, (1u64 << K) - 1);
        }
    }

    #[test]
    #[should_panic(expected = "must be <=")]
    fn k_gt_64_panics() {
        let _ = SimHash::new(16, 65, 2, 42);
    }

    #[test]
    fn compact_sparse_storage_dense_sparse_agree() {
        // Construct a SimHash explicitly using the CompactSparse layout (high-dim path)
        // by exceeding DENSE_F32_ELEMENT_LIMIT or testing via dim=200_000, k=8, L=6 => 9.6M elems.
        let dim = 200_000;
        let h = SimHash::new(dim, 8, 6, 77);
        assert!(matches!(h.storage, SimHashStorage::CompactSparse { .. }));
        let sparse = SparseVector::from_pairs(
            dim,
            vec![(12, 1.5), (5001, -2.0), (99_999, 0.75), (199_999, -0.5)],
        );
        let dense = sparse.to_dense();
        for t in 0..6 {
            assert_eq!(h.hash_dense(&dense, t), h.hash_sparse(&sparse, t));
        }
    }
}
