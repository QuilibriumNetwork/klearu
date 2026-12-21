use super::{Bucket, NeuronId};
use serde::{Deserialize, Serialize};

/// Fixed-capacity FIFO bucket with lazy allocation and deduplication.
///
/// Storage grows lazily from an empty `Vec::new()` up to `capacity` so unused
/// buckets incur zero heap allocations. Re-inserting an already-present
/// `NeuronId` is a no-op (preventing duplicates from evicting valid neurons).
/// Removal preserves strict FIFO ordering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FifoBucket {
    data: Vec<NeuronId>,
    capacity: usize,
}

impl FifoBucket {
    /// Create a new lazily-allocated FIFO bucket with the given capacity.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "bucket capacity must be positive");
        Self {
            data: Vec::new(),
            capacity,
        }
    }

    /// Maximum capacity of this bucket.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Bucket for FifoBucket {
    fn insert(&mut self, id: NeuronId) {
        // Deduplicate: never store the same NeuronId twice or let a duplicate
        // evict an existing valid neuron.
        if self.data.contains(&id) {
            return;
        }
        if self.data.len() >= self.capacity {
            // Evict the oldest entry (front of the Vec).
            self.data.remove(0);
        }
        self.data.push(id);
    }

    fn remove(&mut self, id: NeuronId) -> bool {
        if let Some(pos) = self.data.iter().position(|&x| x == id) {
            // Preserve FIFO insertion order (unlike swap_remove, which moves
            // the newest element to `pos` and corrupts eviction order).
            self.data.remove(pos);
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_bucket_is_lazily_allocated() {
        let b = FifoBucket::new(128);
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);
        assert_eq!(b.data.capacity(), 0, "empty bucket must not eagerly allocate");
    }

    #[test]
    #[should_panic(expected = "bucket capacity must be positive")]
    fn test_zero_capacity_panics() {
        FifoBucket::new(0);
    }

    #[test]
    fn test_insert_within_capacity() {
        let mut b = FifoBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.insert(3);
        assert_eq!(b.len(), 3);
        assert_eq!(b.contents(), &[1, 2, 3]);
    }

    #[test]
    fn test_insert_deduplicates_without_eviction() {
        let mut b = FifoBucket::new(3);
        b.insert(10);
        b.insert(20);
        b.insert(30);
        // Re-inserting an existing ID must NOT duplicate it or evict 10.
        b.insert(20);
        b.insert(30);
        assert_eq!(b.len(), 3);
        assert_eq!(b.contents(), &[10, 20, 30]);
    }

    #[test]
    fn test_insert_evicts_oldest_when_full() {
        let mut b = FifoBucket::new(3);
        b.insert(10);
        b.insert(20);
        b.insert(30);
        assert_eq!(b.contents(), &[10, 20, 30]);

        b.insert(40);
        assert_eq!(b.len(), 3);
        assert_eq!(b.contents(), &[20, 30, 40]);
    }

    #[test]
    fn test_fifo_order_after_multiple_evictions() {
        let mut b = FifoBucket::new(2);
        b.insert(1);
        b.insert(2);

        b.insert(3);
        assert_eq!(b.contents(), &[2, 3]);

        b.insert(4);
        assert_eq!(b.contents(), &[3, 4]);

        b.insert(5);
        assert_eq!(b.contents(), &[4, 5]);
    }

    #[test]
    fn test_remove_preserves_fifo_order() {
        let mut b = FifoBucket::new(3);
        b.insert(1);
        b.insert(2);
        b.insert(3);
        // Removing front element (1) must keep [2, 3] in FIFO order so 2 is evicted next, not 3!
        assert!(b.remove(1));
        assert_eq!(b.contents(), &[2, 3]);

        b.insert(4); // [2, 3, 4]
        b.insert(5); // evicts 2 -> [3, 4, 5]
        assert_eq!(b.contents(), &[3, 4, 5]);
    }

    #[test]
    fn test_remove_existing() {
        let mut b = FifoBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.insert(3);
        assert!(b.remove(2));
        assert_eq!(b.len(), 2);
        assert_eq!(b.contents(), &[1, 3]);
    }

    #[test]
    fn test_remove_nonexistent() {
        let mut b = FifoBucket::new(4);
        b.insert(1);
        assert!(!b.remove(99));
        assert_eq!(b.len(), 1);
    }

    #[test]
    fn test_remove_from_empty() {
        let mut b = FifoBucket::new(4);
        assert!(!b.remove(1));
    }

    #[test]
    fn test_clear() {
        let mut b = FifoBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.clear();
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);
        assert_eq!(b.contents(), &[] as &[u32]);
    }

    #[test]
    fn test_capacity_one() {
        let mut b = FifoBucket::new(1);
        b.insert(10);
        assert_eq!(b.contents(), &[10]);

        b.insert(20);
        assert_eq!(b.len(), 1);
        assert_eq!(b.contents(), &[20]);
    }

    #[test]
    fn test_serde_roundtrip() {
        let mut b = FifoBucket::new(4);
        b.insert(1);
        b.insert(2);
        b.insert(3);

        let json = serde_json::to_string(&b).unwrap();
        let b2: FifoBucket = serde_json::from_str(&json).unwrap();
        assert_eq!(b.contents(), b2.contents());
    }
}
