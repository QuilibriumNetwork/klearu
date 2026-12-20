//! Adaptive rebuild scheduling based on fractional `(neuron, table)` hash drift.
//!
//! Monitors the fraction of sampled `(neuron_id, table)` hash entries whose
//! code has changed since the last rebuild and triggers a rebuild directly when
//! measured drift meets or exceeds `drift_threshold` (without cold-start EMA
//! dead-time lag). Baselines are keyed by `neuron_id` rather than slice position.

use std::collections::HashMap;

use klearu_core::hash::HashFamily;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

// ---------------------------------------------------------------------------
// AdaptiveScheduler
// ---------------------------------------------------------------------------

/// Adaptive scheduler that monitors fractional `(neuron, table)` hash drift
/// and triggers an LSH rebuild when hash codes drift past `drift_threshold`.
pub struct AdaptiveScheduler {
    /// Minimum steps between drift checks.
    min_interval: usize,
    /// Maximum steps between rebuilds (forced rebuild).
    max_interval: usize,
    /// Fraction of neurons to sample for drift estimation (`0.0..=1.0`).
    /// `0.0` disables sampling (falls back solely to `max_interval`).
    sample_fraction: f32,
    /// Threshold on fractional `(neuron, table)` hash drift to trigger rebuild.
    drift_threshold: f32,
    /// Smoothed EMA of observed drift (for telemetry, initialized without cold-start zero lag).
    drift_ema: f32,
    /// Whether at least one drift sample has been recorded since the last rebuild.
    has_drift_sample: bool,
    /// EMA decay factor.
    ema_alpha: f32,
    /// Steps since last rebuild.
    steps_since_rebuild: usize,
    /// Steps since last drift check.
    steps_since_check: usize,
    /// Stored hash codes keyed by `neuron_id` (independent of slice ordering!).
    baseline_codes: HashMap<u32, Vec<u64>>,
    /// Set by `notify_rebuild()` so the next `should_rebuild` refreshes baseline
    /// codes automatically if `record_baseline()` was not called explicitly.
    needs_baseline_refresh: bool,
    /// Seed counter for deterministic automatic baseline refreshes.
    refresh_seed: u64,
}

impl AdaptiveScheduler {
    /// Create a new `AdaptiveScheduler`.
    pub fn new(
        min_interval: usize,
        max_interval: usize,
        sample_fraction: f32,
        drift_threshold: f32,
    ) -> Self {
        assert!(
            min_interval <= max_interval,
            "min_interval ({min_interval}) must be <= max_interval ({max_interval})"
        );
        assert!(
            (0.0..=1.0).contains(&sample_fraction),
            "sample_fraction must be in [0, 1], got {sample_fraction}"
        );
        assert!(
            (0.0..=1.0).contains(&drift_threshold),
            "drift_threshold must be in [0, 1], got {drift_threshold}"
        );

        Self {
            min_interval,
            max_interval,
            sample_fraction,
            drift_threshold,
            drift_ema: 0.0,
            has_drift_sample: false,
            ema_alpha: 0.3,
            steps_since_rebuild: 0,
            steps_since_check: 0,
            baseline_codes: HashMap::new(),
            needs_baseline_refresh: false,
            refresh_seed: 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Record baseline hash codes for sampled neurons, keyed by `neuron_id`.
    ///
    /// Respects `sample_fraction == 0.0` (records 0 neurons).
    pub fn record_baseline(
        &mut self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
        seed: u64,
    ) {
        let num_tables = hash_fn.num_tables();
        let n = neurons.len();
        let sample_size = if self.sample_fraction == 0.0 || n == 0 {
            0
        } else {
            ((n as f32 * self.sample_fraction).ceil() as usize)
                .max(1)
                .min(n)
        };

        self.baseline_codes.clear();
        if sample_size > 0 && num_tables > 0 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut indices: Vec<usize> = (0..n).collect();
            indices.shuffle(&mut rng);
            indices.truncate(sample_size);

            self.baseline_codes.reserve(sample_size);
            for i in indices {
                let (neuron_id, ref weights) = neurons[i];
                let codes: Vec<u64> = (0..num_tables)
                    .map(|t| hash_fn.hash_dense(weights, t))
                    .collect();
                self.baseline_codes.insert(neuron_id, codes);
            }
        }

        self.steps_since_rebuild = 0;
        self.steps_since_check = 0;
        self.drift_ema = 0.0;
        self.has_drift_sample = false;
        self.needs_baseline_refresh = false;
        self.refresh_seed = seed.wrapping_add(1);
    }

    /// Check if a rebuild should happen. Call once per training step.
    pub fn should_rebuild(
        &mut self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
    ) -> bool {
        // If `notify_rebuild()` was called without a subsequent `record_baseline()`,
        // refresh baseline codes from the current post-rebuild neuron weights now.
        if self.needs_baseline_refresh {
            let seed = self.refresh_seed;
            self.record_baseline(neurons, hash_fn, seed);
        }

        self.steps_since_rebuild += 1;
        self.steps_since_check += 1;

        // Forced rebuild at max_interval.
        if self.steps_since_rebuild >= self.max_interval {
            self.steps_since_rebuild = 0;
            self.steps_since_check = 0;
            return true;
        }

        // Don't check drift more frequently than min_interval.
        if self.steps_since_check < self.min_interval {
            return false;
        }

        self.steps_since_check = 0;

        // When sampling is disabled (`sample_fraction == 0.0`) or no baseline exists,
        // skip drift check and wait for `max_interval`.
        if self.sample_fraction == 0.0 || self.baseline_codes.is_empty() {
            return false;
        }

        let drift = self.estimate_drift(neurons, hash_fn);
        if !self.has_drift_sample {
            self.drift_ema = drift;
            self.has_drift_sample = true;
        } else {
            self.drift_ema = self.ema_alpha * drift + (1.0 - self.ema_alpha) * self.drift_ema;
        }

        // Compare measured fractional drift directly against `drift_threshold`
        // (no initial dead-time EMA lag).
        if drift >= self.drift_threshold {
            self.steps_since_rebuild = 0;
            true
        } else {
            false
        }
    }

    /// Estimate fractional `(neuron, table)` hash drift across sampled neurons,
    /// matched by `neuron_id` (completely independent of slice ordering).
    fn estimate_drift(
        &self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
    ) -> f32 {
        let num_tables = hash_fn.num_tables();
        if self.baseline_codes.is_empty() || num_tables == 0 {
            return 0.0;
        }

        let mut changed_entries = 0usize;
        let mut total_entries = 0usize;

        for (neuron_id, weights) in neurons {
            let Some(baseline_hash) = self.baseline_codes.get(neuron_id) else {
                continue;
            };
            let tables = num_tables.min(baseline_hash.len());
            for (t, &base_code) in baseline_hash.iter().take(tables).enumerate() {
                total_entries += 1;
                if hash_fn.hash_dense(weights, t) != base_code {
                    changed_entries += 1;
                }
            }
        }

        if total_entries == 0 {
            0.0
        } else {
            changed_entries as f32 / total_entries as f32
        }
    }

    /// Notify that a rebuild was performed.
    ///
    /// Resets step counters and drift estimate, and schedules baseline code
    /// refresh on the next `should_rebuild` call (or immediately if you call
    /// [`Self::notify_rebuild_with_baseline`] / [`Self::record_baseline`]).
    pub fn notify_rebuild(&mut self) {
        self.steps_since_rebuild = 0;
        self.steps_since_check = 0;
        self.drift_ema = 0.0;
        self.has_drift_sample = false;
        self.needs_baseline_refresh = true;
    }

    /// Notify that a rebuild was performed and immediately refresh baseline codes.
    pub fn notify_rebuild_with_baseline(
        &mut self,
        neurons: &[(u32, Vec<f32>)],
        hash_fn: &dyn HashFamily,
        seed: u64,
    ) {
        self.record_baseline(neurons, hash_fn, seed);
    }

    /// Get the current drift estimate.
    pub fn drift_estimate(&self) -> f32 {
        self.drift_ema
    }

    /// Get steps since last rebuild.
    pub fn steps_since_rebuild(&self) -> usize {
        self.steps_since_rebuild
    }

    /// Number of neurons currently tracked in the baseline.
    pub fn baseline_len(&self) -> usize {
        self.baseline_codes.len()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_core::hash::SimHash;

    const DIM: usize = 32;
    const K: usize = 8;
    const L: usize = 4;
    const SEED: u64 = 42;

    fn make_neurons(n: usize, dim: usize, seed: u64) -> Vec<(u32, Vec<f32>)> {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|i| {
                let w: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
                (i as u32, w)
            })
            .collect()
    }

    #[test]
    fn forced_rebuild_at_max_interval() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(20, DIM, 100);
        let mut sched = AdaptiveScheduler::new(5, 10, 0.5, 0.5);

        sched.record_baseline(&neurons, &hash_fn, 99);

        for step in 1..10 {
            assert!(!sched.should_rebuild(&neurons, &hash_fn), "unexpected rebuild at step {step}");
        }
        assert!(sched.should_rebuild(&neurons, &hash_fn));
    }

    #[test]
    fn no_rebuild_before_min_interval() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(20, DIM, 100);
        let mut sched = AdaptiveScheduler::new(5, 100, 0.5, 0.0);

        sched.record_baseline(&neurons, &hash_fn, 99);

        for step in 1..5 {
            assert!(!sched.should_rebuild(&neurons, &hash_fn), "unexpected rebuild at step {step}");
        }
    }

    #[test]
    fn high_drift_triggers_immediately_without_ema_lag() {
        // Previously threshold=0.5 failed on step 1 even when drift=1.0 because
        // cold-start EMA gave 0.3 * 1.0 = 0.3 < 0.5!
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons_before = make_neurons(50, DIM, 100);
        let mut sched = AdaptiveScheduler::new(1, 1000, 1.0, 0.7);

        sched.record_baseline(&neurons_before, &hash_fn, 99);

        // Negating every weight flips every SimHash bit (drift = 1.0 across all tables).
        let neurons_after: Vec<(u32, Vec<f32>)> = neurons_before
            .iter()
            .map(|(id, w)| (*id, w.iter().map(|x| -x).collect()))
            .collect();

        assert!(
            sched.should_rebuild(&neurons_after, &hash_fn),
            "100% drift must trigger immediately on first check without EMA dead-time lag (drift={})",
            sched.drift_estimate()
        );
        assert!(sched.drift_estimate() > 0.9);
    }

    #[test]
    fn fractional_neuron_table_drift_does_not_inflate_with_many_tables() {
        // With L=50 tables and a tiny perturbation, fractional (neuron, table) drift
        // stays small rather than inflating to 1 - (1 - p)^50 via `any()`.
        let hash_fn = SimHash::new(DIM, 4, 50, SEED);
        let neurons = make_neurons(40, DIM, 100);
        let mut sched = AdaptiveScheduler::new(1, 1000, 1.0, 0.5);
        sched.record_baseline(&neurons, &hash_fn, 42);

        // Perturb weights very slightly (~1%): only a small fraction of (neuron, table) entries change.
        let perturbed: Vec<(u32, Vec<f32>)> = neurons
            .iter()
            .map(|(id, w)| (*id, w.iter().map(|&x| x + 0.01).collect()))
            .collect();

        let rebuild = sched.should_rebuild(&perturbed, &hash_fn);
        assert!(
            !rebuild,
            "tiny perturbation should not exceed 0.5 fractional (neuron, table) drift; got {}",
            sched.drift_estimate()
        );
        assert!(sched.drift_estimate() < 0.25);
    }

    #[test]
    fn indexed_by_neuron_id_not_slice_position() {
        // Reordering the `neurons` slice must report 0.0 drift when weights haven't changed!
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(30, DIM, 100);
        let mut sched = AdaptiveScheduler::new(1, 1000, 1.0, 0.1);
        sched.record_baseline(&neurons, &hash_fn, 42);

        let mut reversed = neurons.clone();
        reversed.reverse();

        assert!(
            !sched.should_rebuild(&reversed, &hash_fn),
            "reordering slice with unchanged neuron_ids must report 0 drift, got {}",
            sched.drift_estimate()
        );
        assert_eq!(sched.drift_estimate(), 0.0);
    }

    #[test]
    fn notify_rebuild_resets_drift_and_refreshes_baseline() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons_before = make_neurons(30, DIM, 100);
        let neurons_after: Vec<(u32, Vec<f32>)> = neurons_before
            .iter()
            .map(|(id, w)| (*id, w.iter().map(|x| -x).collect()))
            .collect();

        let mut sched = AdaptiveScheduler::new(1, 1000, 1.0, 0.5);
        sched.record_baseline(&neurons_before, &hash_fn, 42);

        assert!(sched.should_rebuild(&neurons_after, &hash_fn));
        assert!(sched.drift_estimate() > 0.9);

        // Notify rebuild: resets drift to 0 and schedules baseline refresh to `neurons_after`.
        sched.notify_rebuild();
        assert_eq!(sched.steps_since_rebuild(), 0);
        assert_eq!(sched.drift_estimate(), 0.0);

        // Subsequent checks on the same `neurons_after` must NOT spuriously trigger rebuild!
        for _ in 0..5 {
            assert!(
                !sched.should_rebuild(&neurons_after, &hash_fn),
                "stale baseline should not re-trigger rebuild after notify_rebuild()"
            );
        }
    }

    #[test]
    fn respects_sample_fraction_zero() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(30, DIM, 100);
        let mut sched = AdaptiveScheduler::new(1, 5, 0.0, 0.0);

        sched.record_baseline(&neurons, &hash_fn, 42);
        assert_eq!(sched.baseline_len(), 0, "sample_fraction=0.0 must sample 0 neurons");

        // Negated weights should NOT trigger early drift rebuild; only max_interval (step 5) fires.
        let negated: Vec<(u32, Vec<f32>)> = neurons
            .iter()
            .map(|(id, w)| (*id, w.iter().map(|x| -x).collect()))
            .collect();
        for step in 1..5 {
            assert!(
                !sched.should_rebuild(&negated, &hash_fn),
                "sample_fraction=0.0 must not rebuild before max_interval (step {step})"
            );
        }
        assert!(sched.should_rebuild(&negated, &hash_fn));
    }

    #[test]
    fn no_drift_no_early_rebuild() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(50, DIM, 100);
        let mut sched = AdaptiveScheduler::new(1, 1000, 1.0, 0.3);

        sched.record_baseline(&neurons, &hash_fn, 99);

        for _ in 0..20 {
            assert!(!sched.should_rebuild(&neurons, &hash_fn));
        }
    }

    #[test]
    fn sample_fraction_controls_sample_size() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let neurons = make_neurons(100, DIM, 100);

        let mut sched = AdaptiveScheduler::new(1, 100, 0.1, 0.5);
        sched.record_baseline(&neurons, &hash_fn, 42);
        assert_eq!(sched.baseline_len(), 10);

        let mut sched2 = AdaptiveScheduler::new(1, 100, 0.5, 0.5);
        sched2.record_baseline(&neurons, &hash_fn, 42);
        assert_eq!(sched2.baseline_len(), 50);
    }

    #[test]
    fn empty_and_single_neuron_do_not_panic() {
        let hash_fn = SimHash::new(DIM, K, L, SEED);
        let empty: Vec<(u32, Vec<f32>)> = Vec::new();
        let mut sched = AdaptiveScheduler::new(1, 10, 0.5, 0.5);
        sched.record_baseline(&empty, &hash_fn, 42);
        let _ = sched.should_rebuild(&empty, &hash_fn);

        let single = make_neurons(1, DIM, 100);
        sched.record_baseline(&single, &hash_fn, 42);
        for _ in 0..5 {
            let _ = sched.should_rebuild(&single, &hash_fn);
        }
    }
}
