use super::SamplingStrategy;
use crate::bucket::NeuronId;
use crate::hash::splitmix64;

/// Top-K sampling: return the K candidates with the highest hit counts.
///
/// Uses `O(C)` `select_nth_unstable_by` partitioning + `O(K log K)` sorting of
/// only the top K entries, with deterministic (lower `NeuronId`) or seeded
/// hash-based tie-breaking.
///
/// If fewer than K candidates are available, all of them are returned.
pub struct TopKSampling {
    pub k: usize,
    /// Optional seed for randomized deterministic tie-breaking across NeuronIds
    /// (prevents systematic bias toward low NeuronIds when counts tie).
    tie_seed: Option<u64>,
}

impl TopKSampling {
    /// Create a new top-K sampler with deterministic lowest-ID tie-breaking.
    pub fn new(k: usize) -> Self {
        Self { k, tie_seed: None }
    }

    /// Create a new top-K sampler with deterministic seeded tie-breaking.
    pub fn with_seed(k: usize, seed: u64) -> Self {
        Self {
            k,
            tie_seed: Some(seed),
        }
    }

    #[inline]
    fn compare(&self, a: &(NeuronId, u32), b: &(NeuronId, u32)) -> std::cmp::Ordering {
        b.1.cmp(&a.1).then_with(|| match self.tie_seed {
            None => a.0.cmp(&b.0),
            Some(seed) => {
                let ka = splitmix64(seed ^ (a.0 as u64));
                let kb = splitmix64(seed ^ (b.0 as u64));
                ka.cmp(&kb).then_with(|| a.0.cmp(&b.0))
            }
        })
    }
}

impl SamplingStrategy for TopKSampling {
    fn select(&self, candidates: &[(NeuronId, u32)], _total_neurons: usize) -> Vec<NeuronId> {
        if candidates.is_empty() || self.k == 0 {
            return Vec::new();
        }

        let mut buf: Vec<(NeuronId, u32)> = candidates.to_vec();

        if buf.len() > self.k {
            // O(C) quickselect to place top-k elements into buf[..k].
            buf.select_nth_unstable_by(self.k - 1, |a, b| self.compare(a, b));
            buf.truncate(self.k);
        }

        // O(k log k) sort over only the retained top-k candidates.
        buf.sort_unstable_by(|a, b| self.compare(a, b));

        buf.into_iter().map(|(id, _)| id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topk_basic() {
        let sampler = TopKSampling::new(2);
        let candidates = vec![(0, 3), (1, 5), (2, 1), (3, 4)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected, vec![1, 3]);
    }

    #[test]
    fn test_topk_fewer_than_k() {
        let sampler = TopKSampling::new(10);
        let candidates = vec![(0, 1), (1, 2)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected, vec![1, 0]);
    }

    #[test]
    fn test_topk_exactly_k() {
        let sampler = TopKSampling::new(3);
        let candidates = vec![(10, 5), (20, 3), (30, 1)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected, vec![10, 20, 30]);
    }

    #[test]
    fn test_topk_empty_candidates() {
        let sampler = TopKSampling::new(5);
        let candidates: Vec<(NeuronId, u32)> = vec![];
        let selected = sampler.select(&candidates, 100);
        assert!(selected.is_empty());
    }

    #[test]
    fn test_topk_k_zero() {
        let sampler = TopKSampling::new(0);
        let candidates = vec![(0, 5), (1, 3)];
        let selected = sampler.select(&candidates, 100);
        assert!(selected.is_empty());
    }

    #[test]
    fn test_topk_ties_broken_by_id() {
        let sampler = TopKSampling::new(2);
        let candidates = vec![(5, 3), (2, 3), (8, 3), (1, 3)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected, vec![1, 2]);
    }

    #[test]
    fn test_topk_seeded_tie_breaking_is_deterministic_and_unbiased() {
        let candidates: Vec<(NeuronId, u32)> = (0..100).map(|i| (i, 3)).collect();
        let s1 = TopKSampling::with_seed(5, 42);
        let s2 = TopKSampling::with_seed(5, 42);
        let r1 = s1.select(&candidates, 100);
        let r2 = s2.select(&candidates, 100);
        assert_eq!(r1, r2, "same seed must be deterministic");
        // Seeded tie-break should not simply pick [0, 1, 2, 3, 4].
        assert_ne!(r1, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_topk_single_candidate() {
        let sampler = TopKSampling::new(5);
        let candidates = vec![(42, 10)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected, vec![42]);
    }

    #[test]
    fn test_topk_k_one() {
        let sampler = TopKSampling::new(1);
        let candidates = vec![(0, 1), (1, 10), (2, 5)];
        let selected = sampler.select(&candidates, 100);
        assert_eq!(selected, vec![1]);
    }

    #[test]
    fn test_topk_does_not_mutate_input() {
        let sampler = TopKSampling::new(2);
        let candidates = vec![(0, 3), (1, 5), (2, 1)];
        let _ = sampler.select(&candidates, 100);
        assert_eq!(candidates, vec![(0, 3), (1, 5), (2, 1)]);
    }
}
