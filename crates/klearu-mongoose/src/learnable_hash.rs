//! Learnable hash functions that implement `klearu_core`'s [`HashFamily`] trait,
//! trained with smooth triplet loss.
//!
//! MONGOOSE replaces fixed random hyperplanes with trainable projection matrices
//! refined via triplet loss using a smooth `tanh(beta * raw)` relaxation (avoiding
//! dying hard STE gradients) and hard-triplet mining that pulls missed true
//! neighbors together while pushing colliding distant items apart, per table.

use std::collections::HashMap;

use klearu_core::hash::{HashFamily, MAX_HASH_BITS};
use klearu_core::tensor::SparseVector;
use ndarray::{Array2, ArrayView1};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

// ---------------------------------------------------------------------------
// LearnableHashFamily trait
// ---------------------------------------------------------------------------

/// Extension trait for hash families that support learning.
pub trait LearnableHashFamily: HashFamily {
    /// Update hash function parameters given accumulated triplet gradients.
    fn update_params(&mut self, learning_rate: f64);

    /// Compute and accumulate gradients from a triplet `(anchor, positive, negative)`
    /// across all tables. Positive should hash close to anchor; negative far.
    fn triplet_gradient(&mut self, anchor: &[f32], positive: &[f32], negative: &[f32]);

    /// Get current training loss estimate (EMA preserved across `update_params` calls).
    fn current_loss(&self) -> f64;
}

// ---------------------------------------------------------------------------
// MongooseHash
// ---------------------------------------------------------------------------

/// MONGOOSE learnable hash function.
///
/// Uses trainable projection matrices `[k, input_dim]` per table refined via
/// smooth `tanh(beta * raw)` triplet loss:
///
/// ```text
/// h(x) = tanh(beta * W x)
/// d_smooth(a, b) = 0.5 * sum_i (1 - h(a)_i * h(b)_i)
/// L = max(0, d_smooth(a, p) - d_smooth(a, n) + margin)
/// ```
///
/// with exact derivative `d/dx tanh(beta * x) = beta * (1 - tanh(beta * x)^2)`.
pub struct MongooseHash {
    /// Trainable projection matrices, one per table (`[k, input_dim]`).
    projections: Vec<Array2<f32>>,
    /// Accumulated gradients for projections (`[k, input_dim]`).
    grad_projections: Vec<Array2<f32>>,
    /// Per-table accumulated gradient counts since the last `update_params()`.
    table_grad_counts: Vec<usize>,
    /// Number of hash bits per table (`<= 64`).
    k: usize,
    /// Input dimension.
    input_dim: usize,
    /// Number of tables.
    num_tables: usize,
    /// Running loss estimate (EMA, preserved across `update_params()` calls).
    loss_ema: f64,
    /// Whether `loss_ema` has been initialized with at least one sample.
    has_loss_ema: bool,
    /// Triplet margin for the relaxed Hamming distance loss.
    margin: f32,
    /// Sharpness `beta` of the smooth `tanh(beta * raw)` relaxation.
    beta: f32,
}

impl MongooseHash {
    /// Create a new `MongooseHash` family.
    ///
    /// Safely guards `input_dim == 0` (no `1 / 0` normal-distribution panic)
    /// and validates `k <= 64`.
    pub fn new(input_dim: usize, k: usize, num_tables: usize, seed: u64) -> Self {
        assert!(
            k <= MAX_HASH_BITS,
            "MongooseHash: k ({k}) must be <= {MAX_HASH_BITS}"
        );

        let mut rng = StdRng::seed_from_u64(seed);
        let stddev = if input_dim > 0 {
            1.0 / (input_dim as f64).sqrt()
        } else {
            1.0
        };
        let normal = Normal::new(0.0, stddev).expect("invalid normal distribution params");

        let mut projections = Vec::with_capacity(num_tables);
        let mut grad_projections = Vec::with_capacity(num_tables);

        for _ in 0..num_tables {
            let data: Vec<f32> = (0..k * input_dim)
                .map(|_| normal.sample(&mut rng) as f32)
                .collect();
            let mut proj = Array2::from_shape_vec((k, input_dim), data)
                .expect("shape mismatch building projection");
            Self::normalize_rows(&mut proj);
            projections.push(proj);
            grad_projections.push(Array2::zeros((k, input_dim)));
        }

        Self {
            projections,
            grad_projections,
            table_grad_counts: vec![0; num_tables],
            k,
            input_dim,
            num_tables,
            loss_ema: 0.0,
            has_loss_ema: false,
            margin: 1.0,
            beta: 2.0,
        }
    }

    /// Set the triplet margin (must be non-negative).
    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = margin.max(0.0);
        self
    }

    /// Set the smooth `tanh(beta * raw)` temperature/sharpness `beta > 0`.
    pub fn with_beta(mut self, beta: f32) -> Self {
        assert!(beta > 0.0 && beta.is_finite(), "beta must be finite and > 0");
        self.beta = beta;
        self
    }

    /// Current sharpness parameter `beta`.
    pub fn beta(&self) -> f32 {
        self.beta
    }

    /// Current triplet margin.
    pub fn margin(&self) -> f32 {
        self.margin
    }

    /// Hamming distance between two binary codes over `k` bits.
    #[inline]
    pub fn hamming(a: u64, b: u64, k: usize) -> u32 {
        let mask = if k >= 64 { u64::MAX } else { (1u64 << k) - 1 };
        ((a ^ b) & mask).count_ones()
    }

    /// Smooth triplet loss for a single table using `tanh(beta * raw)` relaxation.
    pub fn smooth_triplet_loss_table(
        &self,
        table: usize,
        anchor: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> f32 {
        if self.input_dim == 0 || self.k == 0 || table >= self.num_tables {
            return 0.0;
        }
        let a_view = ArrayView1::from(anchor);
        let p_view = ArrayView1::from(positive);
        let n_view = ArrayView1::from(negative);
        let proj = &self.projections[table];

        let mut dist_pos = 0.0f32;
        let mut dist_neg = 0.0f32;
        for bit in 0..self.k {
            let row = proj.row(bit);
            let ha = (self.beta * row.dot(&a_view)).tanh();
            let hp = (self.beta * row.dot(&p_view)).tanh();
            let hn = (self.beta * row.dot(&n_view)).tanh();
            dist_pos += 0.5 * (1.0 - ha * hp);
            dist_neg += 0.5 * (1.0 - ha * hn);
        }
        (dist_pos - dist_neg + self.margin).max(0.0)
    }

    /// Accumulate smooth `tanh(beta * raw)` triplet gradients for a single
    /// `table` only, keeping different hash tables diverse!
    ///
    /// Returns the smooth triplet loss for this table.
    pub fn triplet_gradient_table(
        &mut self,
        table: usize,
        anchor: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> f64 {
        if self.input_dim == 0 || self.k == 0 || table >= self.num_tables {
            return 0.0;
        }
        let loss = self.accumulate_table_grad(table, anchor, positive, negative);
        self.record_loss(loss);
        loss
    }

    /// Core per-table smooth gradient accumulation without cloning input slices.
    fn accumulate_table_grad(
        &mut self,
        table: usize,
        anchor: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> f64 {
        let a_view = ArrayView1::from(anchor);
        let p_view = ArrayView1::from(positive);
        let n_view = ArrayView1::from(negative);

        let proj = &self.projections[table];
        let beta = self.beta;

        // Stack-allocated buffers since k <= 64 (zero heap allocations!).
        let mut ha_buf = [0.0f32; MAX_HASH_BITS];
        let mut hp_buf = [0.0f32; MAX_HASH_BITS];
        let mut hn_buf = [0.0f32; MAX_HASH_BITS];

        let mut dist_pos = 0.0f32;
        let mut dist_neg = 0.0f32;

        for bit in 0..self.k {
            let row = proj.row(bit);
            let ha = (beta * row.dot(&a_view)).tanh();
            let hp = (beta * row.dot(&p_view)).tanh();
            let hn = (beta * row.dot(&n_view)).tanh();
            ha_buf[bit] = ha;
            hp_buf[bit] = hp;
            hn_buf[bit] = hn;
            dist_pos += 0.5 * (1.0 - ha * hp);
            dist_neg += 0.5 * (1.0 - ha * hn);
        }

        let loss = (dist_pos - dist_neg + self.margin).max(0.0);
        self.table_grad_counts[table] += 1;

        if loss <= 0.0 {
            return 0.0;
        }

        // Exact analytical gradient of smooth relaxed triplet loss:
        //   h_x = tanh(beta * (w . x)),  dh_x/d(w.x) = beta * (1 - h_x^2)
        //   d(dist_pos)/dw = -0.5 * (ga * hp * a + ha * gp * p)
        //   d(dist_neg)/dw = -0.5 * (ga * hn * a + ha * gn * n)
        //   dL/dw = d(dist_pos)/dw - d(dist_neg)/dw
        //         = -0.5 * ga * (hp - hn) * a - 0.5 * ha * gp * p + 0.5 * ha * gn * n
        let grad_proj = &mut self.grad_projections[table];
        for bit in 0..self.k {
            let ha = ha_buf[bit];
            let hp = hp_buf[bit];
            let hn = hn_buf[bit];

            let ga = beta * (1.0 - ha * ha);
            let gp = beta * (1.0 - hp * hp);
            let gn = beta * (1.0 - hn * hn);

            let scale_a = -0.5 * ga * (hp - hn);
            let scale_p = -0.5 * ha * gp;
            let scale_n = 0.5 * ha * gn;

            let mut grad_row = grad_proj.row_mut(bit);
            for d in 0..self.input_dim {
                grad_row[d] += scale_a * anchor[d] + scale_p * positive[d] + scale_n * negative[d];
            }
        }

        loss as f64
    }

    #[inline]
    fn record_loss(&mut self, sample_loss: f64) {
        if !self.has_loss_ema {
            self.loss_ema = sample_loss;
            self.has_loss_ema = true;
        } else {
            const ALPHA: f64 = 0.1;
            self.loss_ema = ALPHA * sample_loss + (1.0 - ALPHA) * self.loss_ema;
        }
    }

    /// Normalize each row of a projection matrix to unit L2 norm.
    fn normalize_rows(proj: &mut Array2<f32>) {
        let (rows, _cols) = proj.dim();
        for r in 0..rows {
            let mut row = proj.row_mut(r);
            let norm: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                row.mapv_inplace(|x| x * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HashFamily implementation
// ---------------------------------------------------------------------------

impl HashFamily for MongooseHash {
    fn hash_dense(&self, input: &[f32], table: usize) -> u64 {
        debug_assert_eq!(input.len(), self.input_dim);
        if self.k == 0 || table >= self.num_tables {
            return 0;
        }
        let input_view = ArrayView1::from(input);
        let proj = &self.projections[table];
        let mut hash = 0u64;
        for bit in 0..self.k {
            let dot = proj.row(bit).dot(&input_view);
            if dot >= 0.0 {
                hash |= 1u64 << bit;
            }
        }
        hash
    }

    fn hash_sparse(&self, input: &SparseVector, table: usize) -> u64 {
        if self.k == 0 || table >= self.num_tables {
            return 0;
        }
        let proj = &self.projections[table];
        let mut dots = [0.0f32; MAX_HASH_BITS];
        for (&idx, &val) in input.indices.iter().zip(input.values.iter()) {
            let col = idx as usize;
            if col < self.input_dim {
                for row in 0..self.k {
                    dots[row] += proj[[row, col]] * val;
                }
            }
        }
        let mut hash = 0u64;
        for (bit, &dot) in dots.iter().take(self.k).enumerate() {
            if dot >= 0.0 {
                hash |= 1u64 << bit;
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

// ---------------------------------------------------------------------------
// LearnableHashFamily implementation
// ---------------------------------------------------------------------------

impl LearnableHashFamily for MongooseHash {
    fn triplet_gradient(&mut self, anchor: &[f32], positive: &[f32], negative: &[f32]) {
        if self.input_dim == 0 || self.k == 0 || self.num_tables == 0 {
            return;
        }
        let mut total_loss = 0.0f64;
        for t in 0..self.num_tables {
            total_loss += self.accumulate_table_grad(t, anchor, positive, negative);
        }
        let avg_loss = total_loss / self.num_tables as f64;
        self.record_loss(avg_loss);
    }

    fn update_params(&mut self, learning_rate: f64) {
        for t in 0..self.num_tables {
            let count = self.table_grad_counts[t];
            if count == 0 {
                continue;
            }
            let scale = learning_rate as f32 / count as f32;
            let grad = &self.grad_projections[t];
            let proj = &mut self.projections[t];
            for r in 0..self.k {
                for c in 0..self.input_dim {
                    proj[[r, c]] -= scale * grad[[r, c]];
                }
            }
            self.grad_projections[t].fill(0.0);
            Self::normalize_rows(&mut self.projections[t]);
            self.table_grad_counts[t] = 0;
        }
        // Note: `loss_ema` and `has_loss_ema` are intentionally preserved across updates!
    }

    fn current_loss(&self) -> f64 {
        self.loss_ema
    }
}

// ---------------------------------------------------------------------------
// TripletMiner
// ---------------------------------------------------------------------------

/// Hard triplet miner for learnable LSH.
///
/// Mines informative, margin-violating triplets **per table**:
/// - **True positive**: highest cosine-similarity true neighbor of the anchor,
///   prioritizing **false negatives** (true neighbors currently hashing to a
///   *different* bucket / large Hamming distance).
/// - **Hard negative**: lowest cosine-similarity (distant) item that
///   **erroneously collided in the same bucket** (or within the Hamming margin
///   `hamming(a, p) + margin > hamming(a, n)`), guaranteeing non-zero triplet
///   gradients that pull true neighbors together and push colliding impostors
///   apart.
pub struct TripletMiner {
    margin: f32,
}

impl TripletMiner {
    /// Create a new `TripletMiner` with the given Hamming margin.
    pub fn new(margin: f32) -> Self {
        Self {
            margin: margin.max(0.0),
        }
    }

    /// Configured Hamming margin.
    pub fn margin(&self) -> f32 {
        self.margin
    }

    /// Mine informative hard triplets for a specific `table`.
    ///
    /// Returns `(anchor_idx, positive_idx, negative_idx)` tuples into `neurons`
    /// where `sim(a, p) > sim(a, n)` and `hamming(a, p) + margin > hamming(a, n)`.
    ///
    /// Uses single-pass hashing (no redundant re-hashing) and bounded neighbor
    /// scanning (never `O(N^3 D)`). Anchor iteration order is seeded by `table`
    /// so different tables mine diverse triplets.
    pub fn mine_triplets(
        &self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
        table: usize,
        max_triplets: usize,
    ) -> Vec<(usize, usize, usize)> {
        let n = neurons.len();
        if n < 3 || max_triplets == 0 {
            return Vec::new();
        }

        let k = hash_fn.k();

        // 1. Hash every neuron ONCE for this table and group into buckets.
        let mut codes = Vec::with_capacity(n);
        let mut bucket_map: HashMap<u64, Vec<usize>> = HashMap::new();
        for (i, (_, w)) in neurons.iter().enumerate() {
            let code = hash_fn.hash_dense(w, table);
            codes.push(code);
            bucket_map.entry(code).or_default().push(i);
        }

        // 2. Precompute L2 norms ONCE for fast cosine similarity.
        let norms: Vec<f32> = neurons
            .iter()
            .map(|(_, w)| w.iter().map(|x| x * x).sum::<f32>().sqrt())
            .collect();

        // 3. Permute anchor order deterministically per table for table diversity.
        let mut anchors: Vec<usize> = (0..n).collect();
        shuffle_with_seed(
            &mut anchors,
            0x9E37_79B9_7F4A_7C15u64 ^ ((table as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );

        // Cap candidate pool for very large N so mining stays fast (never O(N^3 D)).
        const MAX_POOL: usize = 256;
        let pool_indices: Vec<usize> = if n <= MAX_POOL {
            (0..n).collect()
        } else {
            anchors[..MAX_POOL].to_vec()
        };

        let mut triplets = Vec::with_capacity(max_triplets.min(n));
        let top_pos_window = (pool_indices.len() / 8).clamp(1, 8);

        for &a in &anchors {
            if triplets.len() >= max_triplets {
                break;
            }
            let code_a = codes[a];

            // Compute cosine similarity from anchor `a` to pool candidates.
            let mut sims: Vec<(usize, f32)> = Vec::with_capacity(pool_indices.len());
            for &j in &pool_indices {
                if j == a {
                    continue;
                }
                let s = cosine_sim(&neurons[a].1, norms[a], &neurons[j].1, norms[j]);
                sims.push((j, s));
            }
            if sims.len() < 2 {
                continue;
            }

            // Sort descending by true cosine similarity.
            sims.sort_by(|x, y| {
                y.1.partial_cmp(&x.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| x.0.cmp(&y.0))
            });

            // Mine true positive `p`: among the top true nearest neighbors, pick the
            // hardest false negative (largest Hamming distance / different bucket).
            let pos_candidates = &sims[..top_pos_window.min(sims.len())];
            let (pos_idx, pos_sim) = pos_candidates
                .iter()
                .copied()
                .max_by(|&(i1, s1), &(i2, s2)| {
                    let h1 = MongooseHash::hamming(code_a, codes[i1], k);
                    let h2 = MongooseHash::hamming(code_a, codes[i2], k);
                    h1.cmp(&h2)
                        .then_with(|| s1.partial_cmp(&s2).unwrap_or(std::cmp::Ordering::Equal))
                })
                .unwrap();
            let dist_pos = MongooseHash::hamming(code_a, codes[pos_idx], k) as f32;

            // Mine hard negative `n`:
            // Priority 1: distant item (`sim < pos_sim`) that erroneously COLLIDED
            // in the SAME bucket as `a` (hamming == 0).
            let mut best_neg: Option<(usize, u32, f32)> = None; // (idx, hamming, sim)
            if let Some(same_bucket) = bucket_map.get(&code_a) {
                for &j in same_bucket.iter().take(MAX_POOL) {
                    if j == a || j == pos_idx {
                        continue;
                    }
                    let sim_j = cosine_sim(&neurons[a].1, norms[a], &neurons[j].1, norms[j]);
                    if sim_j < pos_sim - 1e-6 && dist_pos + self.margin > 0.0 {
                        let replace = match best_neg {
                            None => true,
                            Some((_, _, cur_sim)) => sim_j < cur_sim,
                        };
                        if replace {
                            best_neg = Some((j, 0, sim_j));
                        }
                    }
                }
            }

            // Priority 2: if no colliding impostor in the same bucket, find a distant
            // item (`sim < pos_sim`) whose Hamming distance violates `dist_pos + margin > dist_neg`,
            // preferring smallest Hamming distance and lowest cosine similarity.
            if best_neg.is_none() {
                for &(j, sim_j) in sims.iter().rev() {
                    if j == pos_idx || sim_j >= pos_sim - 1e-6 {
                        continue;
                    }
                    let h_neg = MongooseHash::hamming(code_a, codes[j], k);
                    if dist_pos - (h_neg as f32) + self.margin > 0.0 {
                        let replace = match best_neg {
                            None => true,
                            Some((_, cur_h, cur_sim)) => {
                                h_neg < cur_h || (h_neg == cur_h && sim_j < cur_sim)
                            }
                        };
                        if replace {
                            best_neg = Some((j, h_neg, sim_j));
                        }
                    }
                }
            }

            if let Some((neg_idx, _, _)) = best_neg {
                triplets.push((a, pos_idx, neg_idx));
            }
        }

        triplets
    }

    /// Mine hard triplets independently for every table `0..hash_fn.num_tables()`.
    pub fn mine_triplets_per_table(
        &self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
        max_triplets_per_table: usize,
    ) -> Vec<Vec<(usize, usize, usize)>> {
        (0..hash_fn.num_tables())
            .map(|t| self.mine_triplets(neurons, hash_fn, t, max_triplets_per_table))
            .collect()
    }
}

#[inline]
fn cosine_sim(a: &[f32], norm_a: f32, b: &[f32], norm_b: f32) -> f32 {
    let denom = norm_a * norm_b;
    if denom <= 1e-12 {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot / denom
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn shuffle_with_seed(slice: &mut [usize], mut state: u64) {
    for i in (1..slice.len()).rev() {
        state = splitmix64(state);
        let j = (state as usize) % (i + 1);
        slice.swap(i, j);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const DIM: usize = 32;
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
        let h1 = MongooseHash::new(DIM, K, L, SEED);
        let h2 = MongooseHash::new(DIM, K, L, SEED);
        for t in 0..L {
            assert_eq!(h1.hash_dense(&v, t), h2.hash_dense(&v, t));
        }
    }

    #[test]
    fn different_seed_gives_different_hashes() {
        let v = random_dense(99, DIM);
        let h1 = MongooseHash::new(DIM, K, L, SEED);
        let h2 = MongooseHash::new(DIM, K, L, SEED + 1);
        assert!((0..L).any(|t| h1.hash_dense(&v, t) != h2.hash_dense(&v, t)));
    }

    #[test]
    fn input_dim_zero_guarded() {
        let mut h = MongooseHash::new(0, 4, 2, SEED);
        assert_eq!(h.hash_dense(&[], 0), (1u64 << 4) - 1);
        h.triplet_gradient(&[], &[], &[]);
        h.update_params(0.01);
        assert_eq!(h.current_loss(), 0.0);
    }

    #[test]
    fn dense_sparse_agree() {
        let h = MongooseHash::new(DIM, K, L, SEED);
        let dense = random_dense(101, DIM);
        let sparse = SparseVector::from_dense(&dense);
        for t in 0..L {
            assert_eq!(h.hash_dense(&dense, t), h.hash_sparse(&sparse, t));
        }
    }

    #[test]
    fn dense_sparse_agree_few_nonzeros() {
        let h = MongooseHash::new(DIM, K, L, SEED);
        let mut dense = vec![0.0f32; DIM];
        dense[3] = 1.0;
        dense[17] = -0.5;
        dense[25] = 2.0;
        let sparse = SparseVector::from_dense(&dense);
        for t in 0..L {
            assert_eq!(h.hash_dense(&dense, t), h.hash_sparse(&sparse, t));
        }
    }

    #[test]
    fn hash_in_range() {
        let h = MongooseHash::new(DIM, K, L, SEED);
        let v = random_dense(100, DIM);
        let max = 1u64 << K;
        for t in 0..L {
            assert!(h.hash_dense(&v, t) < max);
        }
    }

    #[test]
    fn smooth_tanh_gradient_matches_finite_difference() {
        // Verify exact analytical gradient of smooth tanh(beta * raw) triplet loss
        // including for large-magnitude inputs where old hard STE (|raw| < 1) died!
        let dim = 8;
        let k = 4;
        let mut h = MongooseHash::new(dim, k, 1, 123).with_beta(1.5).with_margin(2.0);

        let anchor = vec![1.5, -1.2, 0.8, 0.4, -0.9, 1.1, -0.3, 0.7];
        let positive = vec![1.2, -1.0, 0.7, 0.5, -0.7, 0.9, -0.4, 0.6];
        let negative = vec![1.1, -0.9, 0.6, 0.3, -0.6, 0.8, -0.2, 0.5];

        let loss = h.triplet_gradient_table(0, &anchor, &positive, &negative);
        assert!(loss > 0.0, "expected active smooth triplet loss, got {loss}");

        let grad_snapshot = h.grad_projections[0].clone();
        let eps = 1e-3f32;
        let mut any_nonzero = false;

        for r in 0..k {
            for c in 0..dim {
                let orig = h.projections[0][[r, c]];
                h.projections[0][[r, c]] = orig + eps;
                let lp = h.smooth_triplet_loss_table(0, &anchor, &positive, &negative);
                h.projections[0][[r, c]] = orig - eps;
                let lm = h.smooth_triplet_loss_table(0, &anchor, &positive, &negative);
                h.projections[0][[r, c]] = orig;

                let num = (lp - lm) / (2.0 * eps);
                let anal = grad_snapshot[[r, c]];
                if anal.abs() > 1e-4 {
                    any_nonzero = true;
                }
                assert!(
                    (anal - num).abs() < 2e-3,
                    "proj[{r},{c}]: analytical={anal} vs numeric={num}"
                );
            }
        }
        assert!(any_nonzero, "smooth tanh gradient should be non-zero");
    }

    #[test]
    fn loss_ema_preserved_across_update_params() {
        let mut h = MongooseHash::new(8, 4, 2, 42).with_margin(2.0);
        let a = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let n = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // deliberately high loss

        h.triplet_gradient(&a, &p, &n);
        let loss1 = h.current_loss();
        assert!(loss1 > 0.5);
        h.update_params(0.001);

        // Next triplet has 0 loss (identical positive, opposite negative).
        let p_easy = a.clone();
        let n_easy = vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        h.triplet_gradient(&a, &p_easy, &n_easy);
        let loss2 = h.current_loss();

        // If loss_ema was wiped on update_params(), loss2 would drop straight to ~0.
        // Preserving EMA means loss2 = 0.9 * loss1 + 0.1 * easy_loss > 0.5 * loss1!
        assert!(
            loss2 > 0.5 * loss1,
            "loss_ema was wiped across update_params(): loss1={loss1}, loss2={loss2}"
        );
    }

    #[test]
    fn triplet_training_reduces_loss_and_improves_separation() {
        let mut rng = StdRng::seed_from_u64(777);
        let dim = 16;
        let k = 6;
        let num_tables = 8;

        let anchor: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let positive: Vec<f32> = anchor
            .iter()
            .map(|&x| x + rng.gen_range(-0.1..0.1))
            .collect();
        let negative: Vec<f32> = anchor
            .iter()
            .map(|&x| -x + rng.gen_range(-0.3..0.3))
            .collect();

        let mut h = MongooseHash::new(dim, k, num_tables, 12345).with_margin(2.0);

        let initial_smooth: f32 = (0..num_tables)
            .map(|t| h.smooth_triplet_loss_table(t, &anchor, &positive, &negative))
            .sum::<f32>()
            / num_tables as f32;

        for _ in 0..100 {
            h.triplet_gradient(&anchor, &positive, &negative);
            h.update_params(0.05);
        }

        let final_smooth: f32 = (0..num_tables)
            .map(|t| h.smooth_triplet_loss_table(t, &anchor, &positive, &negative))
            .sum::<f32>()
            / num_tables as f32;

        assert!(
            final_smooth < initial_smooth,
            "smooth triplet loss must decrease: initial={initial_smooth:.4}, final={final_smooth:.4}"
        );
    }

    #[test]
    fn triplet_miner_mines_true_positives_and_hard_colliding_negatives() {
        // Construct two well-separated clusters and a coarse hash (k=1) so distant
        // items collide in the same bucket while true neighbors may split.
        let dim = 16;
        let k = 2;
        let h = MongooseHash::new(dim, k, 4, 42);
        let mut rng = StdRng::seed_from_u64(999);

        let mut neurons: Vec<(u32, Vec<f32>)> = Vec::new();
        for cluster in 0..4 {
            let mut center = vec![0.0f32; dim];
            center[cluster * 4] = 1.0;
            center[cluster * 4 + 1] = 1.0;
            for j in 0..4 {
                let w: Vec<f32> = center
                    .iter()
                    .map(|&x| x + rng.gen_range(-0.05..0.05))
                    .collect();
                neurons.push(((cluster * 4 + j) as u32, w));
            }
        }

        let miner = TripletMiner::new(1.0);
        let triplets = miner.mine_triplets(&neurons, &h, 0, 50);
        assert!(!triplets.is_empty(), "should mine hard triplets");

        // Every mined triplet MUST have true similarity(a, p) > similarity(a, n)
        // AND violate the Hamming margin so it yields non-zero gradient!
        let mut h_train = MongooseHash::new(dim, k, 4, 42).with_margin(1.0);
        let mut total_loss = 0.0;
        for &(a, p, n) in &triplets {
            assert_ne!(a, p);
            assert_ne!(a, n);
            assert_ne!(p, n);
            let na = neurons[a].1.iter().map(|x| x * x).sum::<f32>().sqrt();
            let np = neurons[p].1.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nn = neurons[n].1.iter().map(|x| x * x).sum::<f32>().sqrt();
            let sim_ap = cosine_sim(&neurons[a].1, na, &neurons[p].1, np);
            let sim_an = cosine_sim(&neurons[a].1, na, &neurons[n].1, nn);
            assert!(
                sim_ap > sim_an,
                "positive must be strictly closer than negative: sim_ap={sim_ap:.3} vs sim_an={sim_an:.3}"
            );

            let ca = h.hash_dense(&neurons[a].1, 0);
            let cp = h.hash_dense(&neurons[p].1, 0);
            let cn = h.hash_dense(&neurons[n].1, 0);
            let dp = MongooseHash::hamming(ca, cp, k) as f32;
            let dn = MongooseHash::hamming(ca, cn, k) as f32;
            assert!(
                dp - dn + miner.margin() > 0.0,
                "mined triplet must violate margin: dp={dp}, dn={dn}, margin={}",
                miner.margin()
            );

            total_loss += h_train.triplet_gradient_table(0, &neurons[a].1, &neurons[p].1, &neurons[n].1);
        }
        assert!(total_loss > 0.0, "mined triplets must produce positive gradient signal");
    }

    #[test]
    fn triplet_miner_respects_max_triplets_and_diversifies_tables() {
        let dim = 8;
        let k = 2;
        let num_tables = 4;
        let h = MongooseHash::new(dim, k, num_tables, 42);

        let mut rng = StdRng::seed_from_u64(123);
        let neurons: Vec<(u32, Vec<f32>)> = (0..20)
            .map(|i| {
                let w: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
                (i as u32, w)
            })
            .collect();

        let miner = TripletMiner::new(1.0);
        let per_table = miner.mine_triplets_per_table(&neurons, &h, 5);
        assert_eq!(per_table.len(), num_tables);
        for t_trips in &per_table {
            assert!(t_trips.len() <= 5);
        }
        // Different tables should mine different anchor/triplet lists.
        assert_ne!(per_table[0], per_table[1]);
    }

    #[test]
    fn hamming_distance_basic() {
        assert_eq!(MongooseHash::hamming(0b0000, 0b0000, 4), 0);
        assert_eq!(MongooseHash::hamming(0b0000, 0b1111, 4), 4);
        assert_eq!(MongooseHash::hamming(0b1010, 0b0101, 4), 4);
        assert_eq!(MongooseHash::hamming(0b1100, 0b1010, 4), 2);
    }

    #[test]
    fn update_with_no_gradients_is_noop() {
        let h1 = MongooseHash::new(DIM, K, L, SEED);
        let mut h2 = MongooseHash::new(DIM, K, L, SEED);
        h2.update_params(0.1);

        let v = random_dense(100, DIM);
        for t in 0..L {
            assert_eq!(h1.hash_dense(&v, t), h2.hash_dense(&v, t));
        }
    }

    #[test]
    fn zero_vector_hashes_all_ones() {
        let h = MongooseHash::new(DIM, K, L, SEED);
        let v = vec![0.0f32; DIM];
        let expected = (1u64 << K) - 1;
        for t in 0..L {
            assert_eq!(h.hash_dense(&v, t), expected);
        }
    }
}
