/// Bitset-based parameter usage tracker.
///
/// Tracks which neurons/parameters were active in the current batch
/// to skip gradient computation for inactive parameters.
pub struct ParameterTracker {
    /// Bitset: one bit per neuron, 1 = active this batch.
    active: Vec<u64>,
    /// Total number of neurons tracked.
    num_neurons: usize,
}

impl ParameterTracker {
    pub fn new(num_neurons: usize) -> Self {
        let num_words = (num_neurons + 63) / 64;
        Self {
            active: vec![0u64; num_words],
            num_neurons,
        }
    }

    /// Mark a neuron as active.
    pub fn mark_active(&mut self, neuron_id: u32) {
        let idx = neuron_id as usize;
        if idx < self.num_neurons {
            self.active[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    /// Check if a neuron is active.
    pub fn is_active(&self, neuron_id: u32) -> bool {
        let idx = neuron_id as usize;
        if idx >= self.num_neurons {
            return false;
        }
        (self.active[idx / 64] >> (idx % 64)) & 1 == 1
    }

    /// Get all active neuron IDs in ascending order.
    pub fn active_neurons(&self) -> Vec<u32> {
        let mut result = Vec::new();
        for (word_idx, &word) in self.active.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let base = (word_idx * 64) as u32;
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros();
                let neuron_id = base + bit;
                if (neuron_id as usize) < self.num_neurons {
                    result.push(neuron_id);
                }
                w &= w - 1;
            }
        }
        result
    }

    /// Count of active neurons.
    pub fn num_active(&self) -> usize {
        self.active.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Total number of neurons tracked.
    pub fn num_neurons(&self) -> usize {
        self.num_neurons
    }

    /// Reset all neurons to inactive.
    pub fn reset(&mut self) {
        self.active.fill(0);
    }

    /// Fraction of neurons that are active (`num_active / num_neurons`).
    /// Returns `0.0` when `num_neurons == 0`.
    pub fn density(&self) -> f32 {
        if self.num_neurons == 0 {
            return 0.0;
        }
        self.num_active() as f32 / self.num_neurons as f32
    }

    /// True sparsity: fraction of neurons that are **inactive** (`1.0 - density()`).
    /// Returns `0.0` when `num_neurons == 0`.
    pub fn sparsity(&self) -> f32 {
        if self.num_neurons == 0 {
            return 0.0;
        }
        1.0 - self.density()
    }

    /// Mark multiple neurons as active at once.
    pub fn mark_active_batch(&mut self, neuron_ids: &[u32]) {
        for &id in neuron_ids {
            self.mark_active(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_empty() {
        let tracker = ParameterTracker::new(0);
        assert_eq!(tracker.num_neurons(), 0);
        assert_eq!(tracker.num_active(), 0);
        assert!(tracker.active_neurons().is_empty());
    }

    #[test]
    fn test_new_small() {
        let tracker = ParameterTracker::new(1);
        assert_eq!(tracker.num_neurons(), 1);
        assert_eq!(tracker.num_active(), 0);
        assert!(!tracker.is_active(0));
    }

    #[test]
    fn test_new_exact_word_boundary() {
        let tracker = ParameterTracker::new(64);
        assert_eq!(tracker.num_neurons(), 64);
        assert_eq!(tracker.active.len(), 1);
    }

    #[test]
    fn test_new_one_past_boundary() {
        let tracker = ParameterTracker::new(65);
        assert_eq!(tracker.num_neurons(), 65);
        assert_eq!(tracker.active.len(), 2);
    }

    #[test]
    fn test_new_two_words() {
        let tracker = ParameterTracker::new(128);
        assert_eq!(tracker.active.len(), 2);
    }

    #[test]
    fn test_mark_and_check_single() {
        let mut tracker = ParameterTracker::new(10);
        assert!(!tracker.is_active(5));
        tracker.mark_active(5);
        assert!(tracker.is_active(5));
        assert!(!tracker.is_active(4));
        assert!(!tracker.is_active(6));
    }

    #[test]
    fn test_mark_first_and_last_neuron() {
        let mut tracker = ParameterTracker::new(100);
        tracker.mark_active(0);
        tracker.mark_active(99);
        assert!(tracker.is_active(0));
        assert!(tracker.is_active(99));
        assert!(!tracker.is_active(100));
        assert_eq!(tracker.num_active(), 2);
    }

    #[test]
    fn test_mark_out_of_bounds_ignored() {
        let mut tracker = ParameterTracker::new(10);
        tracker.mark_active(10);
        tracker.mark_active(100);
        assert_eq!(tracker.num_active(), 0);
        assert!(!tracker.is_active(10));
        assert!(!tracker.is_active(u32::MAX));
    }

    #[test]
    fn test_mark_idempotent() {
        let mut tracker = ParameterTracker::new(10);
        tracker.mark_active(3);
        tracker.mark_active(3);
        assert!(tracker.is_active(3));
        assert_eq!(tracker.num_active(), 1);
    }

    #[test]
    fn test_mark_multiple_across_words() {
        let mut tracker = ParameterTracker::new(200);
        for id in [0, 63, 64, 127, 128, 199] {
            tracker.mark_active(id);
        }
        assert_eq!(tracker.num_active(), 6);
        assert_eq!(tracker.active_neurons(), vec![0, 63, 64, 127, 128, 199]);
    }

    #[test]
    fn test_active_neurons_sorted() {
        let mut tracker = ParameterTracker::new(200);
        tracker.mark_active(150);
        tracker.mark_active(10);
        tracker.mark_active(75);
        tracker.mark_active(0);
        assert_eq!(tracker.active_neurons(), vec![0, 10, 75, 150]);
    }

    #[test]
    fn test_active_neurons_partial_last_word() {
        let mut tracker = ParameterTracker::new(70);
        tracker.mark_active(63);
        tracker.mark_active(64);
        tracker.mark_active(69);
        tracker.mark_active(70);
        assert_eq!(tracker.active_neurons(), vec![63, 64, 69]);
    }

    #[test]
    fn test_reset_clears_all_and_reuses() {
        let mut tracker = ParameterTracker::new(200);
        for i in 0..200 {
            tracker.mark_active(i);
        }
        assert_eq!(tracker.num_active(), 200);

        tracker.reset();
        assert_eq!(tracker.num_active(), 0);
        assert!(tracker.active_neurons().is_empty());

        tracker.mark_active(25);
        assert_eq!(tracker.num_active(), 1);
        assert!(tracker.is_active(25));
    }

    #[test]
    fn test_density_and_true_sparsity() {
        // Empty tracker: both 0.0.
        let empty = ParameterTracker::new(0);
        assert!((empty.density() - 0.0).abs() < f32::EPSILON);
        assert!((empty.sparsity() - 0.0).abs() < f32::EPSILON);

        // None active: density = 0.0, true sparsity = 1.0.
        let mut tracker = ParameterTracker::new(100);
        assert!((tracker.density() - 0.0).abs() < f32::EPSILON);
        assert!((tracker.sparsity() - 1.0).abs() < f32::EPSILON);

        // Half active: density = 0.5, sparsity = 0.5.
        for i in 0..50 {
            tracker.mark_active(i);
        }
        assert!((tracker.density() - 0.5).abs() < f32::EPSILON);
        assert!((tracker.sparsity() - 0.5).abs() < f32::EPSILON);

        // All active: density = 1.0, sparsity = 0.0.
        for i in 50..100 {
            tracker.mark_active(i);
        }
        assert!((tracker.density() - 1.0).abs() < f32::EPSILON);
        assert!((tracker.sparsity() - 0.0).abs() < f32::EPSILON);

        // 1 of 1000 active: density = 0.001, sparsity = 0.999.
        let mut big = ParameterTracker::new(1000);
        big.mark_active(500);
        assert!((big.density() - 0.001).abs() < 1e-6);
        assert!((big.sparsity() - 0.999).abs() < 1e-6);
        assert!((big.density() + big.sparsity() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mark_active_batch() {
        let mut tracker = ParameterTracker::new(100);
        tracker.mark_active_batch(&[5, 10, 10, 50, 99, 200]);
        assert_eq!(tracker.num_active(), 4);
        assert_eq!(tracker.active_neurons(), vec![5, 10, 50, 99]);
    }

    #[test]
    fn test_large_tracker() {
        let n = 10_000;
        let mut tracker = ParameterTracker::new(n);
        for i in (0..n).step_by(100) {
            tracker.mark_active(i as u32);
        }
        assert_eq!(tracker.num_active(), 100);
        assert!((tracker.density() - 0.01).abs() < 1e-6);
        assert!((tracker.sparsity() - 0.99).abs() < 1e-6);
    }
}
