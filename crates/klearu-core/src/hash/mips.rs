//! Simple-LSH Asymmetric Maximum Inner Product Search (MIPS) wrapper.
//!
//! Implements the Simple-LSH reduction (Neyshabur & Srebro, ICML 2015) so that
//! cosine-similarity LSH (e.g. [`SimHash`]) genuinely approximates Maximum
//! Inner Product Search on `w^T x + b` rather than norm-blind cosine similarity.
//!
//! Given weight vectors `w_i` with optional biases `b_i`, let
//! `w'_i = [w_i, b_i]` (or `w_i` when bias is omitted) and `M >= max_i ||w'_i||_2`.
//!
//! - **Weight transform**: `P(w'_i) = [w'_i / M, sqrt(max(0, 1 - ||w'_i||^2 / M^2))]`
//!   so `||P(w'_i)||_2 == 1` for every neuron.
//! - **Query transform**: `Q(x) = [x' / ||x'||_2, 0]` where `x' = [x, 1]` (or `x`),
//!   so `||Q(x)||_2 == 1` and:
//!   ```text
//!   cos(P(w'_i), Q(x)) = P(w'_i) · Q(x) = (w_i · x + b_i) / (M * ||x'||_2)
//!   ```
//!   which is strictly monotone in the exact pre-activation `w_i · x + b_i`!

use klearu_accel::simd::l2_norm_sq_simd;

use crate::bucket::NeuronId;
use crate::config::BucketType;
use crate::lsh::{LshCandidate, LshIndex, LshIndexTrait};
use crate::tensor::SparseVector;

use super::{HashFamily, SimHash};

/// Compute `M = max_i ||[w_i, b_i]||_2` (or `max_i ||w_i||_2` if `biases` is `None`).
///
/// Returns `1.0` if all vectors are zero or empty so division by `M` is always safe.
pub fn compute_max_norm(weights: &[&[f32]], biases: Option<&[f32]>) -> f32 {
    let mut max_sq = 0.0f32;
    for (i, w) in weights.iter().enumerate() {
        let mut sq = l2_norm_sq_simd(w);
        if let Some(bs) = biases {
            if let Some(&b) = bs.get(i) {
                sq += b * b;
            }
        }
        if sq > max_sq {
            max_sq = sq;
        }
    }
    let m = max_sq.sqrt();
    if m > 1e-12 {
        m
    } else {
        1.0
    }
}

/// Simple-LSH weight augmentation `P([w, b])`:
///
/// - If `bias` is `Some(b)`: returns `[w / M, b / M, sqrt(max(0, 1 - (||w||^2 + b^2)/M^2))]`
///   of length `weights.len() + 2`.
/// - If `bias` is `None`: returns `[w / M, sqrt(max(0, 1 - ||w||^2/M^2))]`
///   of length `weights.len() + 1`.
pub fn augment_mips_weight(weights: &[f32], bias: Option<f32>, max_norm: f32) -> Vec<f32> {
    let m = if max_norm > 1e-12 { max_norm } else { 1.0 };
    let inv_m = 1.0 / m;
    let extra = if bias.is_some() { 2 } else { 1 };
    let mut out = Vec::with_capacity(weights.len() + extra);

    let mut norm_sq = 0.0f32;
    for &w in weights {
        let scaled = w * inv_m;
        norm_sq += scaled * scaled;
        out.push(scaled);
    }
    if let Some(b) = bias {
        let sb = b * inv_m;
        norm_sq += sb * sb;
        out.push(sb);
    }

    let pad = (1.0 - norm_sq).max(0.0).sqrt();
    out.push(pad);
    out
}

/// Simple-LSH query augmentation `Q([x, 1])`:
///
/// - If `include_bias` is `true`: returns `[x / ||[x,1]||, 1 / ||[x,1]||, 0.0]`
///   of length `query.len() + 2`.
/// - If `include_bias` is `false`: returns `[x / ||x||, 0.0]` (or zeros if `||x|| == 0`)
///   of length `query.len() + 1`.
pub fn augment_mips_query(query: &[f32], include_bias: bool) -> Vec<f32> {
    let extra = if include_bias { 2 } else { 1 };
    let mut out = Vec::with_capacity(query.len() + extra);

    let mut norm_sq = l2_norm_sq_simd(query);
    if include_bias {
        norm_sq += 1.0;
    }
    let norm = norm_sq.sqrt();
    let inv_norm = if norm > 1e-12 { 1.0 / norm } else { 1.0 };

    for &x in query {
        out.push(x * inv_norm);
    }
    if include_bias {
        out.push(inv_norm);
    }
    out.push(0.0);
    out
}

/// Simple-LSH asymmetric MIPS wrapper around any cosine-LSH [`HashFamily`].
///
/// Use [`Self::hash_weight`] when indexing neuron weights `(w, b)` and
/// [`Self::hash_query_dense`] / [`Self::hash_query_sparse`] (or the [`HashFamily`]
/// methods) when hashing queries `x`.
pub struct SimpleMipsHash<H: HashFamily = SimHash> {
    inner: H,
    input_dim: usize,
    include_bias: bool,
    max_norm: f32,
}

impl<H: HashFamily> SimpleMipsHash<H> {
    /// Wrap an existing hash family constructed for `augmented_dim = input_dim + (if include_bias { 2 } else { 1 })`.
    pub fn new(inner: H, input_dim: usize, include_bias: bool, max_norm: f32) -> Self {
        let expected_dim = input_dim + if include_bias { 2 } else { 1 };
        assert_eq!(
            inner.input_dim(),
            expected_dim,
            "SimpleMipsHash: inner hash family input_dim ({}) != expected augmented dim ({expected_dim})",
            inner.input_dim(),
        );
        Self {
            inner,
            input_dim,
            include_bias,
            max_norm: if max_norm > 1e-12 { max_norm } else { 1.0 },
        }
    }

    /// Update the maximum weight norm `M` used for `P(w)` scaling.
    pub fn set_max_norm(&mut self, max_norm: f32) {
        self.max_norm = if max_norm > 1e-12 { max_norm } else { 1.0 };
    }

    /// Current maximum norm `M`.
    #[inline]
    pub fn max_norm(&self) -> f32 {
        self.max_norm
    }

    /// Whether biases are included in the augmented space (`w^T x + b` vs `w^T x`).
    #[inline]
    pub fn include_bias(&self) -> bool {
        self.include_bias
    }

    /// Dimensionality of the augmented space seen by the inner hash family.
    #[inline]
    pub fn augmented_dim(&self) -> usize {
        self.inner.input_dim()
    }

    /// Borrow the underlying hash family.
    #[inline]
    pub fn inner(&self) -> &H {
        &self.inner
    }

    /// Hash a neuron's `(weights, bias)` via the Simple-LSH weight map `P`.
    pub fn hash_weight(&self, weights: &[f32], bias: f32, table: usize) -> u64 {
        let aug = augment_mips_weight(
            weights,
            if self.include_bias { Some(bias) } else { None },
            self.max_norm,
        );
        self.inner.hash_dense(&aug, table)
    }

    /// Hash a dense query `x` via the Simple-LSH query map `Q`.
    pub fn hash_query_dense(&self, query: &[f32], table: usize) -> u64 {
        let aug = augment_mips_query(query, self.include_bias);
        self.inner.hash_dense(&aug, table)
    }

    /// Hash a sparse query `x` via the Simple-LSH query map `Q` without
    /// expanding to a dense vector.
    ///
    /// Because cosine LSH is invariant to positive scaling, `[x, 1, 0]` (or `[x, 0]`)
    /// produces the exact same hyperplanes signs as its unit-normalized form.
    pub fn hash_query_sparse(&self, query: &SparseVector, table: usize) -> u64 {
        let aug_dim = self.augmented_dim();
        let mut indices = Vec::with_capacity(query.indices.len() + usize::from(self.include_bias));
        let mut values = Vec::with_capacity(query.values.len() + usize::from(self.include_bias));
        indices.extend_from_slice(&query.indices);
        values.extend_from_slice(&query.values);
        if self.include_bias {
            indices.push(self.input_dim as u32);
            values.push(1.0);
        }
        let aug_sparse = SparseVector {
            indices,
            values,
            dim: aug_dim,
        };
        self.inner.hash_sparse(&aug_sparse, table)
    }
}

impl SimpleMipsHash<SimHash> {
    /// Convenience constructor wrapping a [`SimHash`] over the augmented space.
    pub fn simhash(
        input_dim: usize,
        k: usize,
        num_tables: usize,
        include_bias: bool,
        max_norm: f32,
        seed: u64,
    ) -> Self {
        let aug_dim = input_dim + if include_bias { 2 } else { 1 };
        let inner = SimHash::new(aug_dim, k, num_tables, seed);
        Self::new(inner, input_dim, include_bias, max_norm)
    }
}

impl<H: HashFamily> HashFamily for SimpleMipsHash<H> {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        self.hash_query_dense(input, table)
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        self.hash_query_sparse(input, table)
    }

    fn k(&self) -> usize {
        self.inner.k()
    }

    fn hash_bits(&self) -> usize {
        self.inner.hash_bits()
    }

    fn input_dim(&self) -> usize {
        self.input_dim
    }

    fn num_tables(&self) -> usize {
        self.inner.num_tables()
    }
}

/// Asymmetric Simple-LSH MIPS index that applies `P([w, b])` on insert and
/// `Q([x, 1])` on query.
pub struct SimpleMipsIndex<H: HashFamily + 'static = SimHash> {
    index: LshIndex<H>,
    input_dim: usize,
    include_bias: bool,
    max_norm: f32,
}

impl<H: HashFamily + 'static> SimpleMipsIndex<H> {
    /// Create a new MIPS index wrapping an `LshIndex<H>` constructed for
    /// `input_dim + (if include_bias { 2 } else { 1 })`.
    pub fn new(
        hash_family: H,
        input_dim: usize,
        range_pow: usize,
        bucket_type: BucketType,
        bucket_capacity: usize,
        include_bias: bool,
        max_norm: f32,
    ) -> Self {
        let expected_dim = input_dim + if include_bias { 2 } else { 1 };
        assert_eq!(
            hash_family.input_dim(),
            expected_dim,
            "SimpleMipsIndex: hash family input_dim ({}) != expected augmented dim ({expected_dim})",
            hash_family.input_dim(),
        );
        let index = LshIndex::with_range_pow(hash_family, range_pow, bucket_type, bucket_capacity);
        Self {
            index,
            input_dim,
            include_bias,
            max_norm: if max_norm > 1e-12 { max_norm } else { 1.0 },
        }
    }

    /// Update the max-norm bound `M` (should be followed by a rebuild if lowered).
    pub fn set_max_norm(&mut self, max_norm: f32) {
        self.max_norm = if max_norm > 1e-12 { max_norm } else { 1.0 };
    }

    /// Current max-norm bound `M`.
    #[inline]
    pub fn max_norm(&self) -> f32 {
        self.max_norm
    }

    /// Insert a neuron with weights and bias using Simple-LSH `P([w, b])`.
    pub fn insert_with_bias(&mut self, id: NeuronId, weights: &[f32], bias: f32) {
        let aug = augment_mips_weight(
            weights,
            if self.include_bias { Some(bias) } else { None },
            self.max_norm,
        );
        self.index.insert(id, &aug);
    }

    /// Rebuild the index from `(id, weights, bias)` tuples, automatically
    /// recomputing `M = max_i ||[w_i, b_i]||_2`.
    pub fn rebuild_with_biases(&mut self, neurons: &[(NeuronId, &[f32], f32)]) {
        let mut max_sq = 0.0f32;
        for &(_, w, b) in neurons {
            let mut sq = l2_norm_sq_simd(w);
            if self.include_bias {
                sq += b * b;
            }
            if sq > max_sq {
                max_sq = sq;
            }
        }
        self.set_max_norm(max_sq.sqrt());

        let augmented: Vec<(NeuronId, Vec<f32>)> = neurons
            .iter()
            .map(|&(id, w, b)| {
                (
                    id,
                    augment_mips_weight(
                        w,
                        if self.include_bias { Some(b) } else { None },
                        self.max_norm,
                    ),
                )
            })
            .collect();
        self.index.rebuild(&augmented);
    }

    fn augment_sparse_query(&self, input: &SparseVector) -> SparseVector {
        let aug_dim = self.input_dim + if self.include_bias { 2 } else { 1 };
        let mut indices = Vec::with_capacity(input.indices.len() + usize::from(self.include_bias));
        let mut values = Vec::with_capacity(input.values.len() + usize::from(self.include_bias));
        indices.extend_from_slice(&input.indices);
        values.extend_from_slice(&input.values);
        if self.include_bias {
            indices.push(self.input_dim as u32);
            values.push(1.0);
        }
        SparseVector {
            indices,
            values,
            dim: aug_dim,
        }
    }
}

impl SimpleMipsIndex<SimHash> {
    /// Convenience constructor backed by [`SimHash`].
    pub fn simhash(
        input_dim: usize,
        k: usize,
        range_pow: usize,
        num_tables: usize,
        bucket_type: BucketType,
        bucket_capacity: usize,
        include_bias: bool,
        max_norm: f32,
        seed: u64,
    ) -> Self {
        let aug_dim = input_dim + if include_bias { 2 } else { 1 };
        let hf = SimHash::new(aug_dim, k, num_tables, seed);
        Self::new(
            hf,
            input_dim,
            range_pow,
            bucket_type,
            bucket_capacity,
            include_bias,
            max_norm,
        )
    }
}

impl<H: HashFamily + 'static> LshIndexTrait for SimpleMipsIndex<H> {
    fn insert(&mut self, id: NeuronId, dense_weights: &[f32]) {
        self.insert_with_bias(id, dense_weights, 0.0);
    }

    fn insert_sparse(&mut self, id: NeuronId, weights: &SparseVector) {
        let dense = weights.to_dense();
        self.insert_with_bias(id, &dense, 0.0);
    }

    fn remove_with_weights(&mut self, id: NeuronId, dense_weights: &[f32]) {
        let aug = augment_mips_weight(
            dense_weights,
            if self.include_bias { Some(0.0) } else { None },
            self.max_norm,
        );
        self.index.remove_with_weights(id, &aug);
    }

    fn remove(&mut self, id: NeuronId) {
        self.index.remove(id);
    }

    fn query(&self, input: &[f32]) -> Vec<LshCandidate> {
        let aug = augment_mips_query(input, self.include_bias);
        self.index.query(&aug)
    }

    fn query_union(&self, input: &[f32]) -> Vec<NeuronId> {
        let aug = augment_mips_query(input, self.include_bias);
        self.index.query_union(&aug)
    }

    fn query_sparse_union(&self, input: &SparseVector) -> Vec<NeuronId> {
        let aug = self.augment_sparse_query(input);
        self.index.query_sparse_union(&aug)
    }

    fn query_with_counts(&self, input: &[f32]) -> Vec<LshCandidate> {
        let aug = augment_mips_query(input, self.include_bias);
        self.index.query_with_counts(&aug)
    }

    fn query_sparse_with_counts(&self, input: &SparseVector) -> Vec<LshCandidate> {
        let aug = self.augment_sparse_query(input);
        self.index.query_sparse_with_counts(&aug)
    }

    fn rebuild(&mut self, neurons: &[(NeuronId, Vec<f32>)]) {
        let refs: Vec<(NeuronId, &[f32], f32)> =
            neurons.iter().map(|(id, w)| (*id, w.as_slice(), 0.0)).collect();
        self.rebuild_with_biases(&refs);
    }

    fn num_tables(&self) -> usize {
        self.index.num_tables()
    }

    fn clear(&mut self) {
        self.index.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_accel::simd::dense_dot_dense_simd;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn simple_lsh_inner_product_equivalence() {
        // Verify mathematically that cos(P([w, b]), Q([x, 1])) = (w·x + b) / (M * ||[x,1]||).
        let w = [1.5f32, -0.5, 2.0, 0.3];
        let b = 0.7f32;
        let x = [0.4f32, 1.2, -0.8, 0.9];
        let m = 4.0f32;

        let p = augment_mips_weight(&w, Some(b), m);
        let q = augment_mips_query(&x, true);

        let p_norm = l2_norm_sq_simd(&p).sqrt();
        let q_norm = l2_norm_sq_simd(&q).sqrt();
        assert!((p_norm - 1.0).abs() < 1e-5, "||P(w)|| = {p_norm}");
        assert!((q_norm - 1.0).abs() < 1e-5, "||Q(x)|| = {q_norm}");

        let aug_dot = dense_dot_dense_simd(&p, &q);
        let true_pre_act = dense_dot_dense_simd(&w, &x) + b;
        let x_aug_norm = (l2_norm_sq_simd(&x) + 1.0).sqrt();
        let expected = true_pre_act / (m * x_aug_norm);
        assert!(
            (aug_dot - expected).abs() < 1e-5,
            "aug_dot={aug_dot}, expected={expected}"
        );
    }

    #[test]
    fn simple_lsh_mips_beats_cosine_lsh_when_norms_vary() {
        // Construct neurons where a high-norm neuron has a large inner product
        // w^T x + b while many tiny-norm neurons point in the exact direction of x
        // (cosine = 1.0 but tiny inner product).
        let dim = 16;
        let mut rng = StdRng::seed_from_u64(1234);

        let mut query = vec![0.0f32; dim];
        query[0] = 1.0;

        let mut neurons: Vec<(NeuronId, Vec<f32>, f32)> = Vec::new();
        // Neuron 0: large-norm, strong MIPS winner (w·x + b = 10*0.8 + 4 = 12.0).
        let mut winner = vec![0.0f32; dim];
        winner[0] = 8.0;
        winner[1] = 6.0; // norm = 10, cosine with query = 0.8
        neurons.push((0, winner, 4.0));

        // 150 tiny-norm distractors aligned with query (cosine = 1.0, but w·x + b = 0.05)
        // plus random background neurons.
        for i in 1..=50u32 {
            let mut w = vec![0.0f32; dim];
            w[0] = 0.05;
            neurons.push((i, w, 0.0));
        }
        for i in 51..200u32 {
            let w: Vec<f32> = (0..dim).map(|_| rng.gen_range(-0.5..0.5)).collect();
            neurons.push((i, w, rng.gen_range(-0.5..0.5)));
        }

        let mut mips = SimpleMipsIndex::simhash(
            dim,
            6,
            6,
            40,
            BucketType::Fifo,
            64,
            true,
            1.0,
            42,
        );
        let refs: Vec<(NeuronId, &[f32], f32)> = neurons
            .iter()
            .map(|(id, w, b)| (*id, w.as_slice(), *b))
            .collect();
        mips.rebuild_with_biases(&refs);

        let cands = mips.query_with_counts(&query);
        let winner_hits = cands.iter().find(|c| c.neuron_id == 0).map(|c| c.count).unwrap_or(0);
        let distractor_avg_hits: f32 = (1..=50u32)
            .map(|id| cands.iter().find(|c| c.neuron_id == id).map(|c| c.count).unwrap_or(0) as f32)
            .sum::<f32>()
            / 50.0;

        assert!(
            winner_hits > distractor_avg_hits as u32 + 5,
            "Simple-LSH MIPS winner (hits={winner_hits}) should strongly outrank tiny-norm aligned distractors (avg={distractor_avg_hits:.1})"
        );
    }

    #[test]
    fn simple_mips_hash_dense_sparse_query_agree() {
        let h = SimpleMipsHash::simhash(16, 8, 4, true, 5.0, 99);
        let mut q = vec![0.0f32; 16];
        q[2] = 1.5;
        q[7] = -0.8;
        q[14] = 2.0;
        let sq = SparseVector::from_dense(&q);
        for t in 0..4 {
            assert_eq!(h.hash_query_dense(&q, t), h.hash_query_sparse(&sq, t));
        }
    }
}
