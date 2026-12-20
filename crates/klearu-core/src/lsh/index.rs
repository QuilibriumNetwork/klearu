//! Core LSH index data structure.
//!
//! Generic over the hash-function family `H: HashFamily`, honoring
//! `LshConfig::range_pow` (clamped `<= 20`, `k <= 64`) with universal
//! multiply-shift bucket mapping so zero hash bits/windows are truncated.
//!
//! Memory & latency optimizations:
//! - Lazy bucket allocation (zero eager `Vec::with_capacity(bucket_capacity)`
//!   per empty bucket; sparse per-table bucket maps when `range_pow > 12`,
//!   eliminating multi-GB OOM explosions at large `K`/`L`).
//! - Thread-local generation-stamped flat counter scratchpad for queries
//!   (eliminating per-query SipHash `HashMap` allocations).
//! - Rayon-parallelized `rebuild` across all `L` hash tables.

use std::cell::RefCell;
use std::collections::HashMap;

use rayon::prelude::*;

use crate::bucket::{Bucket, FifoBucket, NeuronId, ReservoirBucket};
use crate::config::{BucketType, HashFunctionType, LshConfig};
use crate::hash::{
    multiply_shift_hash, splitmix64, DwtaHash, HashFamily, MinHash, SimHash,
    SparseRandomProjection, WtaHash, MAX_HASH_BITS,
};
use crate::tensor::SparseVector;

use super::LshCandidate;

/// Maximum supported `range_pow` (`2^20 = 1,048,576` logical buckets per table).
pub const MAX_RANGE_POW: usize = 20;

/// Up to `2^12 = 4096` buckets per table, store flat `Vec<B>` for O(1) indexing.
/// Above `4096` buckets per table, store a sparse `HashMap<usize, B>` so memory
/// stays `O(N * L)` instead of `O(2^range_pow * L)`.
const DENSE_BUCKET_THRESHOLD: usize = 4096;

/// Maximum `NeuronId` handled directly by the flat generation-stamped scratchpad.
/// Larger arbitrary IDs spill safely into an overflow map.
const MAX_FLAT_SCRATCH_ID: usize = 4_194_304;

// ---------------------------------------------------------------------------
// Thread-local reusable generation-stamped query scratchpad
// ---------------------------------------------------------------------------

struct QueryScratch {
    gen: Vec<u32>,
    counts: Vec<u32>,
    touched: Vec<NeuronId>,
    overflow: HashMap<NeuronId, u32>,
    current_gen: u32,
}

impl QueryScratch {
    fn new() -> Self {
        Self {
            gen: Vec::new(),
            counts: Vec::new(),
            touched: Vec::new(),
            overflow: HashMap::new(),
            current_gen: 0,
        }
    }

    #[inline]
    fn begin_query(&mut self) -> u32 {
        self.touched.clear();
        self.overflow.clear();
        self.current_gen = self.current_gen.wrapping_add(1);
        if self.current_gen == 0 {
            self.gen.fill(0);
            self.current_gen = 1;
        }
        self.current_gen
    }

    #[inline]
    fn record_hit(&mut self, id: NeuronId, g: u32) {
        let idx = id as usize;
        if idx < MAX_FLAT_SCRATCH_ID {
            if idx >= self.gen.len() {
                let new_len = (idx + 1).next_power_of_two().min(MAX_FLAT_SCRATCH_ID);
                self.gen.resize(new_len, 0);
                self.counts.resize(new_len, 0);
            }
            if self.gen[idx] != g {
                self.gen[idx] = g;
                self.counts[idx] = 1;
                self.touched.push(id);
            } else {
                self.counts[idx] += 1;
            }
        } else {
            *self.overflow.entry(id).or_insert(0) += 1;
        }
    }

    fn finish_counts(&self) -> Vec<LshCandidate> {
        let mut out = Vec::with_capacity(self.touched.len() + self.overflow.len());
        for &id in &self.touched {
            out.push(LshCandidate {
                neuron_id: id,
                count: self.counts[id as usize],
            });
        }
        for (&id, &count) in &self.overflow {
            out.push(LshCandidate {
                neuron_id: id,
                count,
            });
        }
        out
    }

    fn finish_union(&self) -> Vec<NeuronId> {
        let mut out = Vec::with_capacity(self.touched.len() + self.overflow.len());
        out.extend_from_slice(&self.touched);
        out.extend(self.overflow.keys().copied());
        out
    }
}

thread_local! {
    static QUERY_SCRATCH: RefCell<QueryScratch> = RefCell::new(QueryScratch::new());
}

// ---------------------------------------------------------------------------
// LshIndexTrait -- object-safe trait for type-erased LSH index
// ---------------------------------------------------------------------------

/// Object-safe trait for LSH index operations.
pub trait LshIndexTrait: Send + Sync {
    /// Insert a neuron's dense weight vector into the index.
    fn insert(&mut self, id: NeuronId, dense_weights: &[f32]);

    /// Insert a neuron's sparse weight vector into the index.
    fn insert_sparse(&mut self, id: NeuronId, weights: &SparseVector);

    /// Remove a neuron that was previously inserted with `dense_weights`.
    /// Hashes the weights to locate the neuron's buckets for targeted removal.
    fn remove_with_weights(&mut self, id: NeuronId, dense_weights: &[f32]);

    /// Remove a neuron from all buckets across all tables.
    fn remove(&mut self, id: NeuronId);

    /// Query with a dense input, returning candidates with match counts.
    fn query(&self, input: &[f32]) -> Vec<LshCandidate>;

    /// Query with a dense input, returning a deduplicated set of candidate
    /// neuron IDs (union across all tables).
    fn query_union(&self, input: &[f32]) -> Vec<NeuronId>;

    /// Query with a sparse input, returning a deduplicated set of candidates.
    fn query_sparse_union(&self, input: &SparseVector) -> Vec<NeuronId>;

    /// Query with a dense input, returning each candidate with the number
    /// of tables it appeared in.
    fn query_with_counts(&self, input: &[f32]) -> Vec<LshCandidate>;

    /// Query with a sparse input, returning each candidate with match counts.
    fn query_sparse_with_counts(&self, input: &SparseVector) -> Vec<LshCandidate>;

    /// Clear and rebuild the entire index from a set of `(id, dense_weights)` pairs.
    fn rebuild(&mut self, neurons: &[(NeuronId, Vec<f32>)]);

    /// Clear and rebuild the index from borrowed `(id, &[f32])` slices without
    /// cloning weight vectors.
    fn rebuild_from_refs(&mut self, neurons: &[(NeuronId, &[f32])]) {
        let owned: Vec<(NeuronId, Vec<f32>)> =
            neurons.iter().map(|&(id, w)| (id, w.to_vec())).collect();
        self.rebuild(&owned);
    }

    /// Number of hash tables.
    fn num_tables(&self) -> usize;

    /// Clear all buckets without deallocating table structure.
    fn clear(&mut self);
}

// ---------------------------------------------------------------------------
// BucketStorage -- dense or sparse lazily-allocated per-table buckets
// ---------------------------------------------------------------------------

#[inline]
fn bucket_salt(table: usize, bucket: usize) -> u64 {
    splitmix64(((table as u64) << 32) ^ (bucket as u64) ^ 0xA076_1D64_78BD_642F)
}

enum TableBuckets<B> {
    Dense(Vec<B>),
    Sparse(HashMap<usize, B>),
}

impl TableBuckets<FifoBucket> {
    fn new_fifo(num_buckets: usize, capacity: usize) -> Self {
        if num_buckets <= DENSE_BUCKET_THRESHOLD {
            let buckets = (0..num_buckets).map(|_| FifoBucket::new(capacity)).collect();
            TableBuckets::Dense(buckets)
        } else {
            TableBuckets::Sparse(HashMap::new())
        }
    }

    #[inline]
    fn insert(&mut self, bucket: usize, id: NeuronId, capacity: usize) {
        match self {
            TableBuckets::Dense(v) => v[bucket].insert(id),
            TableBuckets::Sparse(m) => {
                m.entry(bucket)
                    .or_insert_with(|| FifoBucket::new(capacity))
                    .insert(id);
            }
        }
    }

    #[inline]
    fn remove(&mut self, bucket: usize, id: NeuronId) -> bool {
        match self {
            TableBuckets::Dense(v) => v[bucket].remove(id),
            TableBuckets::Sparse(m) => m.get_mut(&bucket).is_some_and(|b| b.remove(id)),
        }
    }

    #[inline]
    fn contents(&self, bucket: usize) -> &[NeuronId] {
        match self {
            TableBuckets::Dense(v) => v[bucket].contents(),
            TableBuckets::Sparse(m) => m.get(&bucket).map_or(&[], Bucket::contents),
        }
    }

    fn clear(&mut self) {
        match self {
            TableBuckets::Dense(v) => {
                for b in v.iter_mut() {
                    b.clear();
                }
            }
            TableBuckets::Sparse(m) => m.clear(),
        }
    }

    fn remove_all(&mut self, id: NeuronId) {
        match self {
            TableBuckets::Dense(v) => {
                for b in v.iter_mut() {
                    b.remove(id);
                }
            }
            TableBuckets::Sparse(m) => {
                for b in m.values_mut() {
                    b.remove(id);
                }
            }
        }
    }
}

impl TableBuckets<ReservoirBucket> {
    fn new_reservoir(table: usize, num_buckets: usize, capacity: usize) -> Self {
        if num_buckets <= DENSE_BUCKET_THRESHOLD {
            let buckets = (0..num_buckets)
                .map(|b| ReservoirBucket::new_with_salt(capacity, bucket_salt(table, b)))
                .collect();
            TableBuckets::Dense(buckets)
        } else {
            TableBuckets::Sparse(HashMap::new())
        }
    }

    #[inline]
    fn insert(&mut self, table: usize, bucket: usize, id: NeuronId, capacity: usize) {
        match self {
            TableBuckets::Dense(v) => v[bucket].insert(id),
            TableBuckets::Sparse(m) => {
                m.entry(bucket)
                    .or_insert_with(|| {
                        ReservoirBucket::new_with_salt(capacity, bucket_salt(table, bucket))
                    })
                    .insert(id);
            }
        }
    }

    #[inline]
    fn remove(&mut self, bucket: usize, id: NeuronId) -> bool {
        match self {
            TableBuckets::Dense(v) => v[bucket].remove(id),
            TableBuckets::Sparse(m) => m.get_mut(&bucket).is_some_and(|b| b.remove(id)),
        }
    }

    #[inline]
    fn contents(&self, bucket: usize) -> &[NeuronId] {
        match self {
            TableBuckets::Dense(v) => v[bucket].contents(),
            TableBuckets::Sparse(m) => m.get(&bucket).map_or(&[], Bucket::contents),
        }
    }

    fn clear(&mut self) {
        match self {
            TableBuckets::Dense(v) => {
                for b in v.iter_mut() {
                    b.clear();
                }
            }
            TableBuckets::Sparse(m) => m.clear(),
        }
    }

    fn remove_all(&mut self, id: NeuronId) {
        match self {
            TableBuckets::Dense(v) => {
                for b in v.iter_mut() {
                    b.remove(id);
                }
            }
            TableBuckets::Sparse(m) => {
                for b in m.values_mut() {
                    b.remove(id);
                }
            }
        }
    }
}

enum BucketStorage {
    Fifo {
        tables: Vec<TableBuckets<FifoBucket>>,
        capacity: usize,
    },
    Reservoir {
        tables: Vec<TableBuckets<ReservoirBucket>>,
        capacity: usize,
    },
}

impl BucketStorage {
    fn new(
        bucket_type: BucketType,
        num_tables: usize,
        num_buckets: usize,
        capacity: usize,
    ) -> Self {
        assert!(capacity > 0, "bucket capacity must be positive");
        match bucket_type {
            BucketType::Fifo => {
                let tables = (0..num_tables)
                    .map(|_| TableBuckets::new_fifo(num_buckets, capacity))
                    .collect();
                BucketStorage::Fifo { tables, capacity }
            }
            BucketType::Reservoir => {
                let tables = (0..num_tables)
                    .map(|t| TableBuckets::new_reservoir(t, num_buckets, capacity))
                    .collect();
                BucketStorage::Reservoir { tables, capacity }
            }
        }
    }

    #[inline]
    fn insert(&mut self, table: usize, bucket: usize, id: NeuronId) {
        match self {
            BucketStorage::Fifo { tables, capacity } => {
                tables[table].insert(bucket, id, *capacity);
            }
            BucketStorage::Reservoir { tables, capacity } => {
                tables[table].insert(table, bucket, id, *capacity);
            }
        }
    }

    #[inline]
    fn remove(&mut self, table: usize, bucket: usize, id: NeuronId) -> bool {
        match self {
            BucketStorage::Fifo { tables, .. } => tables[table].remove(bucket, id),
            BucketStorage::Reservoir { tables, .. } => tables[table].remove(bucket, id),
        }
    }

    #[inline]
    fn contents(&self, table: usize, bucket: usize) -> &[NeuronId] {
        match self {
            BucketStorage::Fifo { tables, .. } => tables[table].contents(bucket),
            BucketStorage::Reservoir { tables, .. } => tables[table].contents(bucket),
        }
    }

    fn clear(&mut self) {
        match self {
            BucketStorage::Fifo { tables, .. } => {
                for table in tables.iter_mut() {
                    table.clear();
                }
            }
            BucketStorage::Reservoir { tables, .. } => {
                for table in tables.iter_mut() {
                    table.clear();
                }
            }
        }
    }

    fn remove_all(&mut self, id: NeuronId) {
        match self {
            BucketStorage::Fifo { tables, .. } => {
                for table in tables.iter_mut() {
                    table.remove_all(id);
                }
            }
            BucketStorage::Reservoir { tables, .. } => {
                for table in tables.iter_mut() {
                    table.remove_all(id);
                }
            }
        }
    }

    /// Parallel rebuild across all `L` tables using Rayon.
    fn rebuild_parallel<F>(&mut self, bucket_for_table: F)
    where
        F: Fn(usize, &mut dyn FnMut(usize, NeuronId)) + Sync,
    {
        match self {
            BucketStorage::Fifo { tables, capacity } => {
                let cap = *capacity;
                tables
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(t, table)| {
                        table.clear();
                        let mut push = |b: usize, id: NeuronId| table.insert(b, id, cap);
                        bucket_for_table(t, &mut push);
                    });
            }
            BucketStorage::Reservoir { tables, capacity } => {
                let cap = *capacity;
                tables
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(t, table)| {
                        table.clear();
                        let mut push = |b: usize, id: NeuronId| table.insert(t, b, id, cap);
                        bucket_for_table(t, &mut push);
                    });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LshIndex<H: HashFamily>
// ---------------------------------------------------------------------------

/// LSH index parameterised by a hash-function family.
pub struct LshIndex<H: HashFamily> {
    hash_family: H,
    buckets: BucketStorage,
    num_tables: usize,
    range_pow: usize,
    num_buckets: usize,
    /// True when the hash family can produce codes >= `2^range_pow`, requiring
    /// universal multiply-shift hashing so high bits are never truncated.
    needs_compression: bool,
}

impl<H: HashFamily> LshIndex<H> {
    /// Create a new `LshIndex` with `range_pow` derived from `hash_family.hash_bits()`
    /// (clamped to [`MAX_RANGE_POW`]).
    pub fn new(hash_family: H, bucket_type: BucketType, bucket_capacity: usize) -> Self {
        let range_pow = hash_family.hash_bits().min(MAX_RANGE_POW);
        Self::with_range_pow(hash_family, range_pow, bucket_type, bucket_capacity)
    }

    /// Create a new `LshIndex` explicitly honoring `range_pow` (clamped `<= 20`).
    ///
    /// When `hash_family.hash_bits() > range_pow`, all hash bits are mixed into
    /// `[0, 2^range_pow)` via universal multiply-shift hashing so zero hash bits
    /// or windows are silently truncated.
    pub fn with_range_pow(
        hash_family: H,
        range_pow: usize,
        bucket_type: BucketType,
        bucket_capacity: usize,
    ) -> Self {
        assert!(
            hash_family.k() <= MAX_HASH_BITS,
            "LshIndex: hash_family.k() ({}) must be <= {MAX_HASH_BITS}",
            hash_family.k()
        );
        let range_pow = range_pow.min(MAX_RANGE_POW);
        let num_tables = hash_family.num_tables();
        let num_buckets = 1usize << range_pow;
        let needs_compression = hash_family.hash_bits() > range_pow;
        let buckets =
            BucketStorage::new(bucket_type, num_tables, num_buckets, bucket_capacity);
        Self {
            hash_family,
            buckets,
            num_tables,
            range_pow,
            num_buckets,
            needs_compression,
        }
    }

    /// Number of buckets per table (`2^range_pow`).
    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.num_buckets
    }

    /// Configured `range_pow` (clamped `<= 20`).
    #[inline]
    pub fn range_pow(&self) -> usize {
        self.range_pow
    }

    /// Map a raw `u64` hash code into `[0, 2^range_pow)`.
    #[inline]
    fn map_hash(&self, h: u64) -> usize {
        if self.range_pow == 0 {
            return 0;
        }
        if !self.needs_compression && (h as usize) < self.num_buckets {
            return h as usize;
        }
        // Universal multiply-shift hashing across all 64 bits.
        let mixed = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (h >> 32);
        multiply_shift_hash(mixed, self.range_pow) as usize
    }

    #[inline]
    fn bucket_idx_dense(&self, input: &[f32], table: usize) -> usize {
        self.map_hash(self.hash_family.hash_dense(input, table))
    }

    #[inline]
    fn bucket_idx_sparse(&self, input: &SparseVector, table: usize) -> usize {
        self.map_hash(self.hash_family.hash_sparse(input, table))
    }

    /// Collect candidate hit counts using the thread-local generation-stamped
    /// flat counter scratchpad (zero per-query HashMap allocation).
    fn collect_counts(&self, hashes: &[u64]) -> Vec<LshCandidate> {
        if self.num_tables == 0 {
            return Vec::new();
        }
        QUERY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let g = scratch.begin_query();
            for (t, &h) in hashes.iter().take(self.num_tables).enumerate() {
                let b = self.map_hash(h);
                for &id in self.buckets.contents(t, b) {
                    scratch.record_hit(id, g);
                }
            }
            scratch.finish_counts()
        })
    }

    /// Collect deduplicated union of candidates using the thread-local scratchpad.
    fn collect_union(&self, hashes: &[u64]) -> Vec<NeuronId> {
        if self.num_tables == 0 {
            return Vec::new();
        }
        QUERY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let g = scratch.begin_query();
            for (t, &h) in hashes.iter().take(self.num_tables).enumerate() {
                let b = self.map_hash(h);
                for &id in self.buckets.contents(t, b) {
                    scratch.record_hit(id, g);
                }
            }
            scratch.finish_union()
        })
    }

    #[inline]
    fn with_dense_hashes<R>(&self, input: &[f32], f: impl FnOnce(&[u64]) -> R) -> R {
        if self.num_tables <= 128 {
            let mut stack = [0u64; 128];
            self.hash_family
                .hash_dense_all(input, &mut stack[..self.num_tables]);
            f(&stack[..self.num_tables])
        } else {
            let mut heap = vec![0u64; self.num_tables];
            self.hash_family.hash_dense_all(input, &mut heap);
            f(&heap)
        }
    }

    #[inline]
    fn with_sparse_hashes<R>(&self, input: &SparseVector, f: impl FnOnce(&[u64]) -> R) -> R {
        if self.num_tables <= 128 {
            let mut stack = [0u64; 128];
            self.hash_family
                .hash_sparse_all(input, &mut stack[..self.num_tables]);
            f(&stack[..self.num_tables])
        } else {
            let mut heap = vec![0u64; self.num_tables];
            self.hash_family.hash_sparse_all(input, &mut heap);
            f(&heap)
        }
    }
}

// -- Trait implementation -------------------------------------------------

impl<H: HashFamily + 'static> LshIndexTrait for LshIndex<H> {
    fn insert(&mut self, id: NeuronId, dense_weights: &[f32]) {
        for t in 0..self.num_tables {
            let b = self.bucket_idx_dense(dense_weights, t);
            self.buckets.insert(t, b, id);
        }
    }

    fn insert_sparse(&mut self, id: NeuronId, weights: &SparseVector) {
        for t in 0..self.num_tables {
            let b = self.bucket_idx_sparse(weights, t);
            self.buckets.insert(t, b, id);
        }
    }

    fn remove_with_weights(&mut self, id: NeuronId, dense_weights: &[f32]) {
        for t in 0..self.num_tables {
            let b = self.bucket_idx_dense(dense_weights, t);
            self.buckets.remove(t, b, id);
        }
    }

    fn remove(&mut self, id: NeuronId) {
        self.buckets.remove_all(id);
    }

    fn query(&self, input: &[f32]) -> Vec<LshCandidate> {
        self.with_dense_hashes(input, |hashes| self.collect_counts(hashes))
    }

    fn query_union(&self, input: &[f32]) -> Vec<NeuronId> {
        self.with_dense_hashes(input, |hashes| self.collect_union(hashes))
    }

    fn query_sparse_union(&self, input: &SparseVector) -> Vec<NeuronId> {
        self.with_sparse_hashes(input, |hashes| self.collect_union(hashes))
    }

    fn query_with_counts(&self, input: &[f32]) -> Vec<LshCandidate> {
        self.with_dense_hashes(input, |hashes| self.collect_counts(hashes))
    }

    fn query_sparse_with_counts(&self, input: &SparseVector) -> Vec<LshCandidate> {
        self.with_sparse_hashes(input, |hashes| self.collect_counts(hashes))
    }

    fn rebuild(&mut self, neurons: &[(NeuronId, Vec<f32>)]) {
        let hf = &self.hash_family;
        let range_pow = self.range_pow;
        let num_buckets = self.num_buckets;
        let needs_compression = self.needs_compression;

        self.buckets.rebuild_parallel(|t, push| {
            for &(id, ref weights) in neurons {
                let h = hf.hash_dense(weights, t);
                let b = if range_pow == 0 {
                    0
                } else if !needs_compression && (h as usize) < num_buckets {
                    h as usize
                } else {
                    let mixed = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (h >> 32);
                    multiply_shift_hash(mixed, range_pow) as usize
                };
                push(b, id);
            }
        });
    }

    fn rebuild_from_refs(&mut self, neurons: &[(NeuronId, &[f32])]) {
        let hf = &self.hash_family;
        let range_pow = self.range_pow;
        let num_buckets = self.num_buckets;
        let needs_compression = self.needs_compression;

        self.buckets.rebuild_parallel(|t, push| {
            for &(id, weights) in neurons {
                let h = hf.hash_dense(weights, t);
                let b = if range_pow == 0 {
                    0
                } else if !needs_compression && (h as usize) < num_buckets {
                    h as usize
                } else {
                    let mixed = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (h >> 32);
                    multiply_shift_hash(mixed, range_pow) as usize
                };
                push(b, id);
            }
        });
    }

    fn num_tables(&self) -> usize {
        self.num_tables
    }

    fn clear(&mut self) {
        self.buckets.clear();
    }
}

// ---------------------------------------------------------------------------
// Factory function
// ---------------------------------------------------------------------------

/// Default window size for WTA when the config doesn't specify one.
const DEFAULT_WINDOW_SIZE: usize = 8;

/// Default sparsity for SRP when the config doesn't specify one.
const DEFAULT_SRP_SPARSITY: f32 = 1.0 / 3.0;

/// Create an LSH index from a configuration.
///
/// Honors `config.range_pow` (clamped `<= 20`) and validates `config.num_hashes <= 64`.
pub fn create_lsh_index(
    config: &LshConfig,
    input_dim: usize,
    seed: u64,
) -> Box<dyn LshIndexTrait> {
    assert!(
        config.num_hashes <= MAX_HASH_BITS,
        "LshConfig::num_hashes ({}) must be <= {MAX_HASH_BITS}",
        config.num_hashes
    );
    let k = config.num_hashes;
    let l = config.num_tables;
    let range_pow = config.range_pow.min(MAX_RANGE_POW);
    let bt = config.bucket_type;
    let cap = config.bucket_capacity.max(1);

    match config.hash_function {
        HashFunctionType::SimHash => {
            let hf = SimHash::new(input_dim, k, l, seed);
            Box::new(LshIndex::with_range_pow(hf, range_pow, bt, cap))
        }
        HashFunctionType::WtaHash => {
            let ws = DEFAULT_WINDOW_SIZE.min(input_dim).max(1);
            let hf = WtaHash::with_range_pow(input_dim, k, l, ws, range_pow, seed);
            Box::new(LshIndex::with_range_pow(hf, range_pow, bt, cap))
        }
        HashFunctionType::DwtaHash => {
            let k_eff = k.max(1);
            let hf = DwtaHash::with_range_pow(input_dim, k_eff, l, range_pow, seed);
            Box::new(LshIndex::with_range_pow(hf, range_pow, bt, cap))
        }
        HashFunctionType::MinHash => {
            let k_eff = k.max(1);
            let hf = MinHash::with_range_pow(input_dim, k_eff, l, range_pow, seed);
            Box::new(LshIndex::with_range_pow(hf, range_pow, bt, cap))
        }
        HashFunctionType::SparseRandomProjection => {
            let hf = SparseRandomProjection::new(input_dim, k, l, DEFAULT_SRP_SPARSITY, seed);
            Box::new(LshIndex::with_range_pow(hf, range_pow, bt, cap))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LshConfig;

    fn default_config() -> LshConfig {
        LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 4,
            range_pow: 3,
            num_hashes: 3,
            bucket_capacity: 32,
            rebuild_interval_base: 100,
            rebuild_decay: 0.1,
        }
    }

    #[test]
    fn insert_and_query_finds_self() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 8, 42);

        let weights = vec![1.0, 0.5, -0.3, 0.0, 2.0, -1.0, 0.1, 0.7];
        idx.insert(100, &weights);

        let results = idx.query_union(&weights);
        assert!(results.contains(&100));
    }

    #[test]
    fn insert_and_query_with_counts() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 8, 42);

        let weights = vec![1.0, 0.5, -0.3, 0.0, 2.0, -1.0, 0.1, 0.7];
        idx.insert(100, &weights);

        let results = idx.query_with_counts(&weights);
        let candidate = results.iter().find(|c| c.neuron_id == 100);
        assert!(candidate.is_some());
        assert_eq!(candidate.unwrap().count, config.num_tables as u32);
    }

    #[test]
    fn insert_multiple_and_query() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);

        idx.insert(1, &[1.0, 0.0, 0.0, 0.0]);
        idx.insert(2, &[0.0, 1.0, 0.0, 0.0]);
        idx.insert(3, &[0.0, 0.0, 1.0, 0.0]);

        let results = idx.query_union(&[1.0, 0.0, 0.0, 0.0]);
        assert!(results.contains(&1));
    }

    #[test]
    fn remove_neuron_with_weights() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);

        let w = vec![1.0, 0.5, -0.3, 0.2];
        idx.insert(10, &w);
        assert!(idx.query_union(&w).contains(&10));

        idx.remove_with_weights(10, &w);
        assert!(!idx.query_union(&w).contains(&10));
    }

    #[test]
    fn remove_neuron_brute_force() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);

        let w = vec![1.0, 0.5, -0.3, 0.2];
        idx.insert(10, &w);
        assert!(idx.query_union(&w).contains(&10));

        idx.remove(10);
        assert!(!idx.query_union(&w).contains(&10));
    }

    #[test]
    fn clear_empties_index() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);

        let w = vec![1.0, 0.5, -0.3, 0.2];
        idx.insert(10, &w);
        idx.clear();

        assert!(idx.query_union(&w).is_empty());
    }

    #[test]
    fn rebuild_from_scratch_parallel() {
        let mut config = default_config();
        config.num_tables = 16;
        let mut idx = create_lsh_index(&config, 4, 42);

        let w1 = vec![1.0, 0.0, 0.0, 0.0];
        let w2 = vec![0.0, 1.0, 0.0, 0.0];
        idx.insert(1, &w1);

        idx.rebuild(&[(2, w2.clone())]);

        assert!(!idx.query_union(&w1).contains(&1));
        assert!(idx.query_union(&w2).contains(&2));
    }

    #[test]
    fn sparse_insert_and_query() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 8, 42);

        let dense = vec![1.0, 0.0, 0.5, 0.0, 2.0, 0.0, 0.1, 0.3];
        let sparse = SparseVector::from_dense(&dense);

        idx.insert_sparse(50, &sparse);
        assert!(idx.query_sparse_union(&sparse).contains(&50));
    }

    #[test]
    fn sparse_query_with_counts() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 8, 42);

        let dense = vec![1.0, 0.0, 0.5, 0.0, 2.0, 0.0, 0.1, 0.3];
        let sparse = SparseVector::from_dense(&dense);

        idx.insert_sparse(50, &sparse);

        let results = idx.query_sparse_with_counts(&sparse);
        let candidate = results.iter().find(|c| c.neuron_id == 50);
        assert!(candidate.is_some());
        assert_eq!(candidate.unwrap().count, config.num_tables as u32);
    }

    #[test]
    fn large_range_pow_and_tables_does_not_oom() {
        // Previously L=200, range_pow=16, cap=128 eagerly allocated 7.13 GB!
        // Now sparse table buckets + lazy Vecs use only a few KB.
        let config = LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 200,
            range_pow: 20, // clamped at MAX_RANGE_POW = 20
            num_hashes: 24, // k > range_pow compressed via universal multiply-shift
            bucket_capacity: 128,
            rebuild_interval_base: 100,
            rebuild_decay: 0.1,
        };
        let mut idx = create_lsh_index(&config, 16, 42);
        let w = vec![1.0f32; 16];
        idx.insert(7, &w);
        let cands = idx.query_with_counts(&w);
        let hit = cands.iter().find(|c| c.neuron_id == 7).unwrap();
        assert_eq!(hit.count, 200);
    }

    #[test]
    fn range_pow_clamped_to_max() {
        let hf = SimHash::new(8, 32, 2, 42);
        let idx = LshIndex::with_range_pow(hf, 30, BucketType::Fifo, 32);
        assert_eq!(idx.range_pow(), MAX_RANGE_POW);
        assert_eq!(idx.num_buckets(), 1 << MAX_RANGE_POW);
    }

    #[test]
    fn factory_all_hash_functions_and_buckets() {
        for hf in [
            HashFunctionType::SimHash,
            HashFunctionType::WtaHash,
            HashFunctionType::DwtaHash,
            HashFunctionType::MinHash,
            HashFunctionType::SparseRandomProjection,
        ] {
            for bt in [BucketType::Fifo, BucketType::Reservoir] {
                let config = LshConfig {
                    hash_function: hf,
                    bucket_type: bt,
                    num_tables: 4,
                    range_pow: 5,
                    num_hashes: 6,
                    bucket_capacity: 32,
                    rebuild_interval_base: 100,
                    rebuild_decay: 0.1,
                };
                let mut idx = create_lsh_index(&config, 16, 42);
                let w = vec![1.0; 16];
                idx.insert(1, &w);
                assert!(idx.query_union(&w).contains(&1), "failed for {hf:?} / {bt:?}");
            }
        }
    }

    #[test]
    fn num_tables_matches_config() {
        let config = default_config();
        let idx = create_lsh_index(&config, 8, 42);
        assert_eq!(idx.num_tables(), config.num_tables);
    }

    #[test]
    fn query_empty_index() {
        let config = default_config();
        let idx = create_lsh_index(&config, 8, 42);
        assert!(idx.query_union(&[0.0; 8]).is_empty());
    }

    #[test]
    fn insert_same_neuron_twice_deduplicates_count() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);
        let w = vec![1.0, 0.5, -0.3, 0.2];
        idx.insert(10, &w);
        idx.insert(10, &w);
        let cands = idx.query_with_counts(&w);
        let hit = cands.iter().find(|c| c.neuron_id == 10).unwrap();
        assert_eq!(hit.count, config.num_tables as u32);
    }

    #[test]
    fn many_neurons_and_overflow_id() {
        let config = default_config();
        let mut idx = create_lsh_index(&config, 4, 42);
        for i in 0..200u32 {
            let w = vec![
                (i as f32).sin(),
                (i as f32).cos(),
                (i as f32 * 0.1).sin(),
                (i as f32 * 0.1).cos(),
            ];
            idx.insert(i, &w);
        }
        // Also test an arbitrary huge NeuronId beyond MAX_FLAT_SCRATCH_ID.
        let huge_id = (MAX_FLAT_SCRATCH_ID as u32) + 77;
        let w_huge = vec![1.0, 0.0, 0.0, 0.0];
        idx.insert(huge_id, &w_huge);
        assert!(idx.query_union(&w_huge).contains(&huge_id));

        let w50 = vec![
            (50.0f32).sin(),
            (50.0f32).cos(),
            (50.0f32 * 0.1).sin(),
            (50.0f32 * 0.1).cos(),
        ];
        assert!(idx.query_union(&w50).contains(&50));
    }
}
