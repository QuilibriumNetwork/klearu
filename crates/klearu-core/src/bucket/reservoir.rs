use super::{Bucket, NeuronId};
use serde::{Deserialize, Serialize};

/// Reservoir-sampling bucket using single-draw Algorithm R (Vitter, 1985) with
/// lazy allocation, deduplication, and per-bucket salt.
///
/// The first `capacity` unique items are stored directly; each subsequent unique
/// item draws a single uniform index `j` in `[0, count)` and, if `j < capacity`,
/// directly replaces `data[j]`. Every unique item seen so far has equal
/// probability `min(1, capacity / count)` of residing in the bucket.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReservoirBucket {
    data: Vec<NeuronId>,
    capacity: usize,
    /// Effective number of unique items observed in the stream.
    count: u64,
    /// Per-(table, bucket) salt to decorrelate sampling across tables/buckets.
    #[serde(default)]
    salt: u64,
}

impl ReservoirBucket {
    /// Create a new lazily-allocated reservoir bucket with the given maximum capacity.
    pub fn new(capacity: usize) -> Self {
        Self::new_with_salt(capacity, 0)
    }

    /// Create a new lazily-allocated reservoir bucket with a `(table, bucket)` salt.
    pub fn new_with_salt(capacity: usize, salt: u64) -> Self {
        assert!(capacity > 0, "bucket capacity must be positive");
        Self {
            data: Vec::new(),
            capacity,
            count: 0,
            salt,
        }
    }

    /// Total effective insertions observed (reconciled on `remove`).
    pub fn total_insertions(&self) -> u64 {
        self.count
    }

    /// Deterministic SplitMix64 + Lemire fast unbiased range reduction in `[0, bound)`.
    #[inline]
    fn deterministic_rand(seed: u64, bound: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z as u128 * bound as u128) >> 64) as u64
    }
}

impl Bucket for ReservoirBucket {
    fn insert(&mut self, id: NeuronId) {
        // Deduplicate: ignore already-present IDs without corrupting `count`.
        if self.data.contains(&id) {
            return;
        }

        self.count += 1;

        if self.data.len() < self.capacity {
            self.data.push(id);
        } else {
            // Single-draw Algorithm R: draw j in [0, count); if j < capacity, replace data[j].
            let seed = self
                .salt
                .wrapping_add(self.count.wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let j = Self::deterministic_rand(seed, self.count);
            if (j as usize) < self.capacity {
                self.data[j as usize] = id;
            }
        }
    }

    fn remove(&mut self, id: NeuronId) -> bool {
        if let Some(pos) = self.data.iter().position(|&x| x == id) {
            self.data.swap_remove(pos);
            // Reconcile stream count so subsequent inserts remain consistent.
            self.count = if self.data.is_empty() {
                0
            } else {
                self.count.saturating_sub(1).max(self.data.len() as u64)
            };
            true
        } else {
            false
        }
    }

    fn contents(&self) -> &[NeuronId] {
        &self.data
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn clear(&mut self) {
        self.data.clear();
        self.count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_bucket_is_lazily_allocated() {
        let b = ReservoirBucket::new(128);
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);
        assert_eq!(b.total_insertions(), 0);
        assert_eq!(b.data.capacity(), 0, "empty bucket must not eagerly allocate");
    }

    #[test]
    #[should_panic(expected = "bucket capacity must be positive")]
    fn test_zero_capacity_panics() {
        ReservoirBucket::new(0);
    }

    #[test]
    fn test_insert_within_capacity() {
        let mut b = ReservoirBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.insert(3);
        assert_eq!(b.len(), 3);
        assert_eq!(b.total_insertions(), 3);
        assert!(b.contents().contains(&1));
        assert!(b.contents().contains(&2));
        assert!(b.contents().contains(&3));
    }

    #[test]
    fn test_insert_deduplicates() {
        let mut b = ReservoirBucket::new(3);
        b.insert(1);
        b.insert(2);
        b.insert(3);
        b.insert(2);
        b.insert(1);
        assert_eq!(b.len(), 3);
        assert_eq!(b.total_insertions(), 3);
        assert_eq!(b.contents(), &[1, 2, 3]);
    }

    #[test]
    fn test_insert_at_capacity_does_not_exceed() {
        let mut b = ReservoirBucket::new(3);
        for i in 0..100 {
            b.insert(i);
        }
        assert!(b.len() <= 3);
        assert_eq!(b.total_insertions(), 100);
    }

    #[test]
    fn test_deterministic_behaviour() {
        let mut b1 = ReservoirBucket::new_with_salt(4, 12345);
        let mut b2 = ReservoirBucket::new_with_salt(4, 12345);
        for i in 0..50 {
            b1.insert(i);
            b2.insert(i);
        }
        assert_eq!(b1.contents(), b2.contents());
    }

    #[test]
    fn test_different_salts_decorrelate_evictions() {
        let mut b1 = ReservoirBucket::new_with_salt(4, 1);
        let mut b2 = ReservoirBucket::new_with_salt(4, 2);
        for i in 0..100 {
            b1.insert(i);
            b2.insert(i);
        }
        assert_ne!(b1.contents(), b2.contents());
    }

    #[test]
    fn test_remove_reconciles_count() {
        let mut b = ReservoirBucket::new(4);
        b.insert(10);
        b.insert(20);
        b.insert(30);
        assert!(b.remove(20));
        assert_eq!(b.len(), 2);
        assert_eq!(b.total_insertions(), 2);
        assert!(!b.contents().contains(&20));

        assert!(b.remove(10));
        assert!(b.remove(30));
        assert_eq!(b.len(), 0);
        assert_eq!(b.total_insertions(), 0);
    }

    #[test]
    fn test_remove_nonexistent() {
        let mut b = ReservoirBucket::new(4);
        b.insert(1);
        assert!(!b.remove(99));
        assert_eq!(b.len(), 1);
    }

    #[test]
    fn test_remove_from_empty() {
        let mut b = ReservoirBucket::new(4);
        assert!(!b.remove(1));
    }

    #[test]
    fn test_clear() {
        let mut b = ReservoirBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.clear();
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);
        assert_eq!(b.total_insertions(), 0);
    }

    #[test]
    fn test_capacity_one() {
        let mut b = ReservoirBucket::new(1);
        b.insert(10);
        assert_eq!(b.len(), 1);
        for i in 11..100 {
            b.insert(i);
        }
        assert_eq!(b.len(), 1);
    }

    #[test]
    fn test_reservoir_sampling_fairness() {
        let trials = 10_000;
        let mut counts = [0u32; 10];

        for trial in 0..trials {
            let mut b = ReservoirBucket::new_with_salt(5, trial as u64);
            for i in 0..10u32 {
                b.insert(i);
            }
            for &id in b.contents() {
                counts[id as usize] += 1;
            }
        }

        let expected = (trials * 5 / 10) as f64;
        for (id, &c) in counts.iter().enumerate() {
            let ratio = c as f64 / expected;
            assert!(
                (0.9..=1.1).contains(&ratio),
                "id {id} appeared {c} times, expected ~{expected} (ratio {ratio:.3})"
            );
        }
    }

    #[test]
    fn test_serde_roundtrip() {
        let mut b = ReservoirBucket::new_with_salt(4, 77);
        b.insert(1);
        b.insert(2);
        b.insert(3);

        let json = serde_json::to_string(&b).unwrap();
        let b2: ReservoirBucket = serde_json::from_str(&json).unwrap();
        assert_eq!(b.contents(), b2.contents());
        assert_eq!(b.total_insertions(), b2.total_insertions());
    }
}
