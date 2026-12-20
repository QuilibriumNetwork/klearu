//! Hash-table rebuild scheduling.
//!
//! The [`RebuildScheduler`] controls when the LSH index should be rebuilt from
//! scratch. Rebuilds start at a base interval and grow exponentially with each
//! successive rebuild:
//!
//! ```text
//! interval_i = max(1, floor(base * e^(lambda * i)))
//! ```
//!
//! All arithmetic is overflow-safe (exponent capping + `saturating_add`) so
//! `next_rebuild_step` can never panic in debug mode or wrap around into an
//! infinite rebuild loop in release mode.

/// Maximum exponent passed to `f64::exp` before saturating to `usize::MAX`.
/// `e^44 ≈ 1.285e19`, comfortably saturating 64-bit `usize` without infinity.
const MAX_DECAY_EXPONENT: f64 = 44.0;

/// Exponential-decay rebuild scheduler.
///
/// Tracks a step counter and determines when the next rebuild should happen.
/// The interval between rebuilds grows exponentially by a factor of `e^decay`
/// with each successive rebuild.
pub struct RebuildScheduler {
    base_interval: usize,
    decay: f64,
    rebuild_count: usize,
    next_rebuild_step: usize,
    current_step: usize,
}

impl RebuildScheduler {
    /// Create a new scheduler.
    ///
    /// # Arguments
    /// * `base_interval` - Number of steps before the first rebuild.
    /// * `decay` - Exponential growth rate (`lambda`). A value of `0.0` gives a
    ///   fixed interval; positive values make rebuilds increasingly rare.
    pub fn new(base_interval: usize, decay: f64) -> Self {
        Self {
            base_interval,
            decay,
            rebuild_count: 0,
            next_rebuild_step: base_interval,
            current_step: 0,
        }
    }

    /// Compute the next interval safely without float-to-int overflow or wrap.
    fn compute_next_interval(&self) -> usize {
        if self.base_interval == 0 {
            return 1;
        }
        let exponent = self.decay * (self.rebuild_count as f64);
        if !exponent.is_finite() || exponent >= MAX_DECAY_EXPONENT {
            return usize::MAX;
        }
        let exp_val = exponent.max(-50.0).exp();
        let scaled = (self.base_interval as f64) * exp_val;
        if !scaled.is_finite() || scaled >= (usize::MAX as f64) {
            usize::MAX
        } else {
            (scaled as usize).max(1)
        }
    }

    fn trigger_rebuild(&mut self) {
        self.rebuild_count = self.rebuild_count.saturating_add(1);
        let next_interval = self.compute_next_interval();
        self.next_rebuild_step = self.current_step.saturating_add(next_interval);
    }

    /// Advance by one step. Returns `true` if a rebuild should be performed at
    /// this step.
    pub fn step(&mut self) -> bool {
        self.current_step = self.current_step.saturating_add(1);
        if self.next_rebuild_step != usize::MAX && self.current_step >= self.next_rebuild_step {
            self.trigger_rebuild();
            true
        } else {
            false
        }
    }

    /// Check if a rebuild should happen at the given step, and update internal
    /// state.
    pub fn should_rebuild(&mut self, step: u64) -> bool {
        self.current_step = usize::try_from(step).unwrap_or(usize::MAX);
        if self.next_rebuild_step != usize::MAX && self.current_step >= self.next_rebuild_step {
            self.trigger_rebuild();
            true
        } else {
            false
        }
    }

    /// The step number at which the next rebuild will happen.
    pub fn next_rebuild(&self) -> usize {
        self.next_rebuild_step
    }

    /// How many rebuilds have happened so far.
    pub fn rebuild_count(&self) -> usize {
        self.rebuild_count
    }

    /// The current step number.
    pub fn current_step(&self) -> usize {
        self.current_step
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_rebuild_at_base_interval() {
        let mut s = RebuildScheduler::new(10, 0.0);
        for _ in 0..9 {
            assert!(!s.step(), "should not rebuild before base_interval");
        }
        assert!(s.step(), "should rebuild at step 10");
    }

    #[test]
    fn zero_decay_gives_fixed_interval() {
        let mut s = RebuildScheduler::new(5, 0.0);
        let mut rebuild_steps = Vec::new();
        for _ in 0..30 {
            if s.step() {
                rebuild_steps.push(s.current_step());
            }
        }
        assert_eq!(rebuild_steps, vec![5, 10, 15, 20, 25, 30]);
    }

    #[test]
    fn positive_decay_increases_interval() {
        let mut s = RebuildScheduler::new(10, 0.5);
        let mut intervals = Vec::new();
        let mut last_rebuild = 0;
        for _ in 0..500 {
            if s.step() {
                intervals.push(s.current_step() - last_rebuild);
                last_rebuild = s.current_step();
            }
        }
        for window in intervals.windows(2) {
            assert!(
                window[1] >= window[0],
                "interval should not decrease: {:?}",
                intervals
            );
        }
    }

    #[test]
    fn next_rebuild_accessor() {
        let mut s = RebuildScheduler::new(10, 0.0);
        assert_eq!(s.next_rebuild(), 10);
        for _ in 0..10 {
            s.step();
        }
        assert_eq!(s.next_rebuild(), 20);
    }

    #[test]
    fn rebuild_count_increments() {
        let mut s = RebuildScheduler::new(5, 0.0);
        assert_eq!(s.rebuild_count(), 0);
        for _ in 0..5 {
            s.step();
        }
        assert_eq!(s.rebuild_count(), 1);
        for _ in 0..5 {
            s.step();
        }
        assert_eq!(s.rebuild_count(), 2);
    }

    #[test]
    fn base_interval_one() {
        let mut s = RebuildScheduler::new(1, 0.0);
        assert!(s.step(), "should rebuild immediately at step 1");
        assert!(s.step(), "should rebuild again at step 2");
    }

    #[test]
    fn large_decay_still_rebuilds() {
        let mut s = RebuildScheduler::new(5, 2.0);
        let mut count = 0;
        for _ in 0..10_000 {
            if s.step() {
                count += 1;
            }
        }
        assert!(count >= 1);
    }

    #[test]
    fn extreme_decay_and_large_steps_never_overflow_or_loop() {
        // Previously decay=100.0 caused exp(100) -> overflow -> panic/wrap -> infinite rebuilds.
        let mut s = RebuildScheduler::new(10, 100.0);
        assert!(s.should_rebuild(10));
        assert_eq!(s.next_rebuild(), usize::MAX);
        // Subsequent steps (even huge ones) must NOT spuriously rebuild or panic.
        for step in [11u64, 1_000, 1_000_000_000, u64::MAX / 2] {
            assert!(
                !s.should_rebuild(step),
                "unexpected rebuild at step {step} after saturation"
            );
        }

        // Also test many rebuilds driving decay * rebuild_count > 1000 via should_rebuild jumps.
        let mut s2 = RebuildScheduler::new(1, 1.0);
        let mut step = 1u64;
        let mut rebuilds = 0usize;
        for _ in 0..2000 {
            if s2.should_rebuild(step) {
                rebuilds += 1;
                if s2.next_rebuild() == usize::MAX {
                    break;
                }
                step = s2.next_rebuild() as u64;
            } else {
                step = step.saturating_add(1);
            }
        }
        assert!(rebuilds > 0 && rebuilds < 100, "unexpected rebuild count: {rebuilds}");
        assert!(!s2.step(), "must not enter infinite rebuild loop after saturation");
    }

    #[test]
    fn current_step_tracks_calls() {
        let mut s = RebuildScheduler::new(100, 0.0);
        assert_eq!(s.current_step(), 0);
        s.step();
        assert_eq!(s.current_step(), 1);
        for _ in 0..9 {
            s.step();
        }
        assert_eq!(s.current_step(), 10);
    }
}
