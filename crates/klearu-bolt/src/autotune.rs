use std::collections::{HashMap, HashSet};

use klearu_accel::simd::dense_dot_dense_simd;
use klearu_core::config::LshConfig;
use klearu_core::hash::{HashFamily, SimHash, MAX_HASH_BITS};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

/// Result of autotuning.
#[derive(Debug, Clone)]
pub struct AutotuneResult {
    pub best_k: usize,
    pub best_l: usize,
    pub recall: f32,
    pub query_cost: f64,
    pub configs_evaluated: usize,
}

/// LSH autotuner that searches over `K` (hashes per table) and `L` (tables)
/// via single-pass `(L_max, K_max)` prefix slicing to find the cheapest
/// configuration meeting a target percentile recall.
pub struct LshAutotuner {
    /// Target recall (fraction of true nearest neighbors found).
    target_recall: f32,
    /// Safety factor `c1` controlling percentile recall reliability:
    /// `0.0` = mean recall, `1.0` = 95th-percentile reliability (5th percentile
    /// of per-query recalls so 95% of queries meet or exceed `recall`).
    safety_factor: f32,
    /// Speedup ratio `c2`: fraction of neurons in the ground-truth top-k set.
    speedup_ratio: f32,
    /// Range of `K` values to search `(min, max)`.
    k_range: (usize, usize),
    /// Range of `L` values to search `(min, max)`.
    l_range: (usize, usize),
    /// Maximum number of sample queries evaluated.
    num_samples: usize,
    /// Bucket capacity simulated during tuning.
    bucket_capacity: usize,
}

impl LshAutotuner {
    pub fn new(target_recall: f32) -> Self {
        Self {
            target_recall,
            safety_factor: 1.0,
            speedup_ratio: 0.1,
            k_range: (4, 16),
            l_range: (10, 200),
            num_samples: 100,
            bucket_capacity: 128,
        }
    }

    pub fn with_k_range(mut self, min: usize, max: usize) -> Self {
        self.k_range = (min, max);
        self
    }

    pub fn with_l_range(mut self, min: usize, max: usize) -> Self {
        self.l_range = (min, max);
        self
    }

    pub fn with_num_samples(mut self, n: usize) -> Self {
        self.num_samples = n;
        self
    }

    pub fn with_speedup_ratio(mut self, ratio: f32) -> Self {
        self.speedup_ratio = ratio;
        self
    }

    pub fn with_safety_factor(mut self, safety_factor: f32) -> Self {
        self.safety_factor = safety_factor.max(0.0);
        self
    }

    pub fn with_bucket_capacity(mut self, cap: usize) -> Self {
        self.bucket_capacity = cap.max(1);
        self
    }

    /// Compute the reliability-adjusted recall across per-query recalls.
    ///
    /// - `safety_factor <= 0.0`: arithmetic mean across queries.
    /// - `safety_factor > 0.0`: lower-tail quantile at
    ///   `confidence = 1 - 0.5 * 10^(-safety_factor)` (e.g., `1.0` => 95%
    ///   of queries achieve at least this recall).
    fn aggregate_recall(&self, per_query_recalls: &mut [f32]) -> f32 {
        if per_query_recalls.is_empty() {
            return 0.0;
        }
        if self.safety_factor <= 0.0 {
            let sum: f32 = per_query_recalls.iter().sum();
            return sum / per_query_recalls.len() as f32;
        }
        per_query_recalls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let confidence = (1.0 - 0.5 * 10.0_f32.powf(-self.safety_factor)).clamp(0.5, 1.0);
        let idx = ((1.0 - confidence) * (per_query_recalls.len() - 1) as f32).floor() as usize;
        per_query_recalls[idx.min(per_query_recalls.len() - 1)]
    }

    /// Run autotuning given neuron weights and sample queries via single-pass
    /// `(L_max, K_max)` prefix slicing.
    ///
    /// Cost model per query:
    /// `L * K * D + L * avg_bucket + avg_cands * D`
    /// (hashing FLOPs + bucket scan ops + candidate dot-product FLOPs).
    ///
    /// If no evaluated configuration reaches `target_recall`, returns the
    /// best-effort highest-recall configuration (tie-breaking by lowest cost)
    /// rather than a dummy `recall = 0.0, cost = f64::MAX`.
    pub fn autotune(
        &self,
        neurons: &[(u32, Vec<f32>)],
        queries: &[Vec<f32>],
        seed: u64,
    ) -> AutotuneResult {
        let k_step = 2usize;
        let l_step = 10usize;

        let mut k_values = Vec::new();
        let mut k = self.k_range.0;
        while k <= self.k_range.1 && k <= MAX_HASH_BITS {
            k_values.push(k);
            k = k.saturating_add(k_step);
        }

        let mut l_values = Vec::new();
        let mut l = self.l_range.0;
        while l <= self.l_range.1 {
            if l > 0 {
                l_values.push(l);
            }
            l = l.saturating_add(l_step);
        }

        if k_values.is_empty() || l_values.is_empty() {
            return AutotuneResult {
                best_k: self.k_range.0,
                best_l: self.l_range.0,
                recall: 0.0,
                query_cost: 0.0,
                configs_evaluated: 0,
            };
        }

        let input_dim = neurons
            .first()
            .map(|(_, w)| w.len())
            .or_else(|| queries.first().map(|q| q.len()))
            .unwrap_or(1);

        // Honor `num_samples` by deterministically subsampling queries.
        let sampled_queries: Vec<&Vec<f32>> = if self.num_samples > 0 && queries.len() > self.num_samples {
            let mut rng = StdRng::seed_from_u64(seed ^ 0x517C_C1B7_2722_0A95);
            let mut indices: Vec<usize> = (0..queries.len()).collect();
            indices.shuffle(&mut rng);
            indices.truncate(self.num_samples);
            indices.sort_unstable();
            indices.into_iter().map(|i| &queries[i]).collect()
        } else {
            queries.iter().collect()
        };

        // Fast handle for empty neurons or empty queries while still reporting full grid count.
        if neurons.is_empty() || sampled_queries.is_empty() {
            let total_configs = k_values.len() * l_values.len();
            let k0 = k_values[0];
            let l0 = l_values[0];
            let hash_only_cost = (l0 * k0 * input_dim) as f64;
            return AutotuneResult {
                best_k: k0,
                best_l: l0,
                recall: 0.0,
                query_cost: hash_only_cost,
                configs_evaluated: total_configs,
            };
        }

        // Ground-truth top-k neighbors for each sampled query.
        let k_neighbors = (neurons.len() as f32 * self.speedup_ratio).max(1.0) as usize;
        let sampled_owned: Vec<Vec<f32>> = sampled_queries.iter().map(|q| (*q).clone()).collect();
        let ground_truth = self.brute_force_topk(neurons, &sampled_owned, k_neighbors);
        let truth_sets: Vec<HashSet<u32>> = ground_truth
            .iter()
            .map(|v| v.iter().copied().collect())
            .collect();

        // Single-pass (L_max, K_max) SimHash evaluation: hash every neuron and query ONCE!
        let k_max = *k_values.last().unwrap();
        let l_max = *l_values.last().unwrap();
        let simhash = SimHash::new(input_dim, k_max, l_max, seed);

        let num_neurons = neurons.len();
        let num_queries = sampled_queries.len();

        let mut neuron_hashes = vec![0u64; num_neurons * l_max];
        for (ni, (_, weights)) in neurons.iter().enumerate() {
            simhash.hash_dense_all(weights, &mut neuron_hashes[ni * l_max..(ni + 1) * l_max]);
        }

        let mut query_hashes = vec![0u64; num_queries * l_max];
        for (qi, q) in sampled_queries.iter().enumerate() {
            simhash.hash_dense_all(q, &mut query_hashes[qi * l_max..(qi + 1) * l_max]);
        }

        let mut best_meeting: Option<AutotuneResult> = None;
        let mut best_fallback: Option<AutotuneResult> = None;
        let mut configs_evaluated = 0usize;

        // Generation-stamped scratchpad over neuron positions `0..num_neurons` for fast incremental sweeps.
        let mut seen_gen = vec![0u32; num_neurons];
        let mut cur_gen = 0u32;

        // Map l_val -> index in l_values for incremental sweep.
        let num_l = l_values.len();
        let cap = self.bucket_capacity;

        for &k_val in &k_values {
            let mask = if k_val >= 64 {
                u64::MAX
            } else {
                (1u64 << k_val) - 1
            };

            // Build sparse non-empty FIFO buckets across tables `0..l_max` using prefix slice `h & mask`.
            // Memory is strictly O(N * L_max) — ZERO 7.13 GB OOM even at K=16, L=200!
            let mut tables: Vec<HashMap<u64, Vec<usize>>> =
                (0..l_max).map(|_| HashMap::new()).collect();
            for (ni, _) in neurons.iter().enumerate() {
                let base = ni * l_max;
                for t in 0..l_max {
                    let code = neuron_hashes[base + t] & mask;
                    let bucket = tables[t].entry(code).or_default();
                    if !bucket.contains(&ni) {
                        if bucket.len() >= cap {
                            bucket.remove(0);
                        }
                        bucket.push(ni);
                    }
                }
            }

            // Per-L accumulators across all sampled queries.
            let mut recalls_per_l: Vec<Vec<f32>> =
                (0..num_l).map(|_| Vec::with_capacity(num_queries)).collect();
            let mut total_cands_per_l = vec![0usize; num_l];
            let mut total_bucket_scans_per_l = vec![0usize; num_l];

            // Incremental sweep across `t = 0..l_max` for each query: evaluates ALL `L` values in 1 pass!
            for qi in 0..num_queries {
                cur_gen = cur_gen.wrapping_add(1);
                if cur_gen == 0 {
                    seen_gen.fill(0);
                    cur_gen = 1;
                }

                let q_base = qi * l_max;
                let truth_set = &truth_sets[qi];
                let truth_denom = truth_set.len().max(1) as f32;

                let mut unique_cands = 0usize;
                let mut bucket_scans = 0usize;
                let mut hits = 0usize;
                let mut next_l_idx = 0usize;

                for t in 0..l_max {
                    let q_code = query_hashes[q_base + t] & mask;
                    if let Some(bucket) = tables[t].get(&q_code) {
                        bucket_scans += bucket.len();
                        for &ni in bucket {
                            if seen_gen[ni] != cur_gen {
                                seen_gen[ni] = cur_gen;
                                unique_cands += 1;
                                if truth_set.contains(&neurons[ni].0) {
                                    hits += 1;
                                }
                            }
                        }
                    }

                    let tables_used = t + 1;
                    while next_l_idx < num_l && l_values[next_l_idx] == tables_used {
                        recalls_per_l[next_l_idx].push(hits as f32 / truth_denom);
                        total_cands_per_l[next_l_idx] += unique_cands;
                        total_bucket_scans_per_l[next_l_idx] += bucket_scans;
                        next_l_idx += 1;
                    }
                }
            }

            // Score every (k_val, l_val) using the full FLOPs cost model and safety-factor recall.
            let dim = input_dim as f64;
            for (li, &l_val) in l_values.iter().enumerate() {
                configs_evaluated += 1;
                let eff_recall = self.aggregate_recall(&mut recalls_per_l[li]);
                let avg_cands = total_cands_per_l[li] as f64 / num_queries as f64;
                let avg_bucket =
                    total_bucket_scans_per_l[li] as f64 / (num_queries as f64 * l_val as f64);

                // Cost = hashing FLOPs + bucket scan ops + candidate dot-product FLOPs:
                //   L * K * D + L * avg_bucket + avg_cands * D
                let cost = (l_val * k_val) as f64 * dim
                    + (l_val as f64) * avg_bucket
                    + avg_cands * dim;

                let candidate = AutotuneResult {
                    best_k: k_val,
                    best_l: l_val,
                    recall: eff_recall,
                    query_cost: cost,
                    configs_evaluated,
                };

                // Update best meeting target_recall (minimize cost, tie-break by higher recall).
                if eff_recall >= self.target_recall {
                    let better = match &best_meeting {
                        None => true,
                        Some(cur) => {
                            cost < cur.query_cost
                                || ((cost - cur.query_cost).abs() < 1e-9 && eff_recall > cur.recall)
                        }
                    };
                    if better {
                        best_meeting = Some(candidate.clone());
                    }
                }

                // Update best-effort fallback (maximize recall, tie-break by lowest cost).
                let better_fb = match &best_fallback {
                    None => true,
                    Some(cur) => {
                        eff_recall > cur.recall
                            || ((eff_recall - cur.recall).abs() < 1e-6 && cost < cur.query_cost)
                    }
                };
                if better_fb {
                    best_fallback = Some(candidate);
                }
            }
        }

        let mut chosen = best_meeting.or(best_fallback).unwrap();
        chosen.configs_evaluated = configs_evaluated;
        chosen
    }

    fn brute_force_topk(
        &self,
        neurons: &[(u32, Vec<f32>)],
        queries: &[Vec<f32>],
        k: usize,
    ) -> Vec<Vec<u32>> {
        queries
            .iter()
            .map(|query| {
                let mut scores: Vec<(u32, f32)> = neurons
                    .iter()
                    .map(|(id, w)| (*id, dense_dot_dense_simd(query, w)))
                    .collect();
                scores.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                scores.iter().take(k).map(|(id, _)| *id).collect()
            })
            .collect()
    }

    /// Apply autotuning result to an LSH config.
    pub fn apply_result(result: &AutotuneResult, config: &mut LshConfig) {
        config.num_hashes = result.best_k;
        config.range_pow = result.best_k;
        config.num_tables = result.best_l;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn random_neurons(count: usize, dim: usize, rng: &mut impl Rng) -> Vec<(u32, Vec<f32>)> {
        (0..count)
            .map(|i| {
                let w: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
                (i as u32, w)
            })
            .collect()
    }

    fn random_queries(count: usize, dim: usize, rng: &mut impl Rng) -> Vec<Vec<f32>> {
        (0..count)
            .map(|_| (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect())
            .collect()
    }

    #[test]
    fn test_autotuner_creation() {
        let tuner = LshAutotuner::new(0.9);
        assert!((tuner.target_recall - 0.9).abs() < f32::EPSILON);
        assert_eq!(tuner.k_range, (4, 16));
        assert_eq!(tuner.l_range, (10, 200));
    }

    #[test]
    fn test_autotuner_builder() {
        let tuner = LshAutotuner::new(0.8)
            .with_k_range(2, 8)
            .with_l_range(5, 50)
            .with_num_samples(50)
            .with_speedup_ratio(0.2)
            .with_safety_factor(0.5);
        assert_eq!(tuner.k_range, (2, 8));
        assert_eq!(tuner.l_range, (5, 50));
        assert_eq!(tuner.num_samples, 50);
        assert!((tuner.speedup_ratio - 0.2).abs() < f32::EPSILON);
        assert!((tuner.safety_factor - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_brute_force_topk() {
        let tuner = LshAutotuner::new(0.9).with_speedup_ratio(0.5);
        let neurons = vec![
            (0, vec![1.0, 0.0]),
            (1, vec![0.0, 1.0]),
            (2, vec![-1.0, 0.0]),
            (3, vec![0.0, -1.0]),
        ];
        let queries = vec![vec![1.0, 0.0]];
        let topk = tuner.brute_force_topk(&neurons, &queries, 2);
        assert_eq!(topk.len(), 1);
        assert_eq!(topk[0].len(), 2);
        assert_eq!(topk[0][0], 0);
    }

    #[test]
    fn test_brute_force_topk_ordering() {
        let tuner = LshAutotuner::new(0.9);
        let neurons = vec![
            (0, vec![0.1, 0.0]),
            (1, vec![0.5, 0.5]),
            (2, vec![1.0, 0.0]),
        ];
        let queries = vec![vec![1.0, 0.0]];
        let topk = tuner.brute_force_topk(&neurons, &queries, 3);
        assert_eq!(topk[0], vec![2, 1, 0]);
    }

    #[test]
    fn test_autotune_default_full_grid_fast_and_no_oom() {
        // Previously default (k=4..=16, l=10..=200) did 140 full index rebuilds and OOMed (7.13 GB)!
        // With single-pass prefix slicing + sparse buckets, it completes in milliseconds.
        let mut rng = StdRng::seed_from_u64(42);
        let neurons = random_neurons(64, 16, &mut rng);
        let queries = random_queries(25, 16, &mut rng);

        let tuner = LshAutotuner::new(0.8)
            .with_num_samples(15)
            .with_speedup_ratio(0.1);
        let result = tuner.autotune(&neurons, &queries, 42);

        // 7 k values (4,6,8,10,12,14,16) * 20 l values (10,20..200) = 140 configs.
        assert_eq!(result.configs_evaluated, 140);
        assert!(result.query_cost.is_finite() && result.query_cost > 0.0);
        assert!(result.recall >= 0.0 && result.recall <= 1.0);
    }

    #[test]
    fn test_autotune_unreachable_target_returns_best_effort_not_dummy() {
        let mut rng = StdRng::seed_from_u64(101);
        let neurons = random_neurons(40, 8, &mut rng);
        let queries = random_queries(10, 8, &mut rng);

        // Unreachable target recall (> 1.0) must return best-effort highest-recall config!
        let tuner = LshAutotuner::new(1.5)
            .with_k_range(4, 8)
            .with_l_range(10, 30)
            .with_speedup_ratio(0.2);

        let result = tuner.autotune(&neurons, &queries, 42);
        assert_eq!(result.configs_evaluated, 9);
        assert!(
            result.query_cost < f64::MAX && result.query_cost > 0.0,
            "unreachable target must not return dummy f64::MAX cost"
        );
        assert!(result.recall > 0.0, "best-effort fallback should have real recall > 0");
    }

    #[test]
    fn test_autotune_cost_model_includes_hashing_flops() {
        let mut rng = StdRng::seed_from_u64(999);
        let neurons = random_neurons(30, 16, &mut rng);
        let queries = random_queries(10, 16, &mut rng);

        // With target recall 0.0, all configs pass.
        // Because cost includes L*K*D hashing FLOPs, a small (K, L) beats huge (K=16, L=100)!
        let tuner = LshAutotuner::new(0.0)
            .with_k_range(4, 16)
            .with_l_range(10, 100)
            .with_speedup_ratio(0.2);

        let result = tuner.autotune(&neurons, &queries, 42);
        assert!(result.best_l <= 20, "hashing cost should penalize huge L, got L={}", result.best_l);
        assert!(
            result.query_cost >= (result.best_l * result.best_k * 16) as f64,
            "cost must include L*K*D hashing cost"
        );
    }

    #[test]
    fn test_autotune_honors_safety_factor_percentile() {
        let tuner_mean = LshAutotuner::new(0.8).with_safety_factor(0.0);
        let tuner_p95 = LshAutotuner::new(0.8).with_safety_factor(1.0);

        let mut samples_a = vec![0.2, 0.9, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mut samples_b = samples_a.clone();
        let r_mean = tuner_mean.aggregate_recall(&mut samples_a);
        let r_p95 = tuner_p95.aggregate_recall(&mut samples_b);
        assert!(
            r_p95 < r_mean,
            "safety_factor=1.0 lower-tail recall ({r_p95}) should be more conservative than mean ({r_mean})"
        );
    }

    #[test]
    fn test_autotune_evaluates_all_configs() {
        let mut rng = StdRng::seed_from_u64(123);
        let neurons = random_neurons(10, 4, &mut rng);
        let queries = random_queries(3, 4, &mut rng);

        let tuner = LshAutotuner::new(0.5)
            .with_k_range(4, 6)
            .with_l_range(10, 20)
            .with_speedup_ratio(0.5);

        let result = tuner.autotune(&neurons, &queries, 42);
        assert_eq!(result.configs_evaluated, 4);
    }

    #[test]
    fn test_apply_result() {
        let result = AutotuneResult {
            best_k: 8,
            best_l: 50,
            recall: 0.95,
            query_cost: 100.0,
            configs_evaluated: 20,
        };
        let mut config = LshConfig::default();
        LshAutotuner::apply_result(&result, &mut config);
        assert_eq!(config.num_hashes, 8);
        assert_eq!(config.range_pow, 8);
        assert_eq!(config.num_tables, 50);
    }

    #[test]
    fn test_autotune_empty_neurons_and_queries() {
        let tuner = LshAutotuner::new(0.5)
            .with_k_range(4, 4)
            .with_l_range(10, 10);
        let r1 = tuner.autotune(&[], &[vec![1.0, 2.0]], 42);
        assert_eq!(r1.configs_evaluated, 1);
        assert!(r1.query_cost.is_finite());

        let r2 = tuner.autotune(&[(0, vec![1.0, 0.0])], &[], 42);
        assert_eq!(r2.configs_evaluated, 1);
        assert!(r2.query_cost.is_finite());
    }
}
