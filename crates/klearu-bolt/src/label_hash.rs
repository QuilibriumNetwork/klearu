use std::collections::{HashMap, HashSet};

use klearu_core::bucket::NeuronId;
use klearu_core::lsh::LshIndexTrait;

/// Default maximum number of neighbors retained per label in the pruned
/// co-occurrence adjacency map.
const DEFAULT_MAX_NEIGHBORS: usize = 64;

/// Tracks label co-occurrence statistics in a pruned per-label adjacency list
/// normalized by PMI / conditional probability `P(b|a)`, and augments active
/// candidate sets or LSH buckets under query vectors to improve recall.
pub struct LabelAwareInserter {
    /// Pruned per-label adjacency map: `adjacency[a][b] = co-occurrence count` (`a != b`).
    adjacency: HashMap<u32, HashMap<u32, u32>>,
    /// Total examples in which each unique label appeared.
    label_counts: HashMap<u32, u32>,
    /// Total observed training examples (for PMI computation).
    total_examples: u64,
    /// Minimum co-occurrence count required to consider a pair.
    min_cooccurrence: u32,
    /// Maximum neighbors stored per label after pruning.
    max_neighbors: usize,
}

impl LabelAwareInserter {
    /// Create a new `LabelAwareInserter` with the given minimum co-occurrence threshold.
    pub fn new(min_cooccurrence: u32) -> Self {
        Self {
            adjacency: HashMap::new(),
            label_counts: HashMap::new(),
            total_examples: 0,
            min_cooccurrence,
            max_neighbors: DEFAULT_MAX_NEIGHBORS,
        }
    }

    /// Configure the maximum number of co-occurring neighbors retained per label.
    pub fn with_max_neighbors(mut self, max_neighbors: usize) -> Self {
        self.max_neighbors = max_neighbors.max(1);
        self
    }

    /// Return the minimum co-occurrence threshold.
    pub fn min_cooccurrence(&self) -> u32 {
        self.min_cooccurrence
    }

    /// Return the number of unique examples in which `label` was observed.
    pub fn label_count(&self, label: u32) -> u32 {
        self.label_counts.get(&label).copied().unwrap_or(0)
    }

    /// Return the co-occurrence count for a pair of distinct labels `(a, b)`.
    /// Always returns `0` for self-pairs `(a, a)`.
    pub fn pair_count(&self, a: u32, b: u32) -> u32 {
        if a == b {
            return 0;
        }
        self.adjacency
            .get(&a)
            .and_then(|nbrs| nbrs.get(&b))
            .copied()
            .unwrap_or(0)
    }

    /// Conditional probability `P(b | a) = count(a, b) / count(a)`.
    pub fn conditional_prob(&self, a: u32, b: u32) -> f32 {
        let ca = self.label_count(a);
        if ca == 0 || a == b {
            return 0.0;
        }
        self.pair_count(a, b) as f32 / ca as f32
    }

    /// Pointwise Mutual Information `PMI(a, b) = ln(P(a, b) / (P(a) * P(b)))`.
    /// Returns `0.0` if either label or the pair has zero count.
    pub fn pmi(&self, a: u32, b: u32) -> f32 {
        if a == b || self.total_examples == 0 {
            return 0.0;
        }
        let cab = self.pair_count(a, b) as f64;
        let ca = self.label_count(a) as f64;
        let cb = self.label_count(b) as f64;
        if cab <= 0.0 || ca <= 0.0 || cb <= 0.0 {
            return 0.0;
        }
        let lift = (cab * self.total_examples as f64) / (ca * cb);
        lift.ln() as f32
    }

    /// Normalized association score combining conditional probability `P(b|a)`
    /// with PMI lift so rare strongly-correlated partners outrank globally
    /// frequent noise labels, while gracefully degrading to `P(b|a)` when
    /// lift == 1.0.
    fn association_score(&self, a: u32, b: u32, pair_cnt: u32) -> f32 {
        let ca = self.label_count(a) as f64;
        let cb = self.label_count(b) as f64;
        if ca <= 0.0 || cb <= 0.0 || self.total_examples == 0 {
            return 0.0;
        }
        let cab = pair_cnt as f64;
        let cond_p = cab / ca;
        let lift = (cab * self.total_examples as f64) / (ca * cb);
        let score = if lift <= 1.0 {
            cond_p * lift
        } else {
            cond_p * (1.0 + lift.ln())
        };
        score as f32
    }

    /// Update co-occurrence statistics from a training example's labels.
    ///
    /// Input labels are deduplicated first so no `(a, a)` self-pairs or double
    /// counts are ever recorded. Per-label adjacency maps are lazily pruned to
    /// `max_neighbors` to keep memory bounded `O(V * max_neighbors)`.
    pub fn observe_labels(&mut self, labels: &[u32]) {
        if labels.is_empty() {
            return;
        }

        // Deduplicate input labels so each unique label and distinct pair is counted once.
        let mut uniq: Vec<u32> = labels.to_vec();
        uniq.sort_unstable();
        uniq.dedup();

        self.total_examples = self.total_examples.saturating_add(1);
        for &label in &uniq {
            *self.label_counts.entry(label).or_insert(0) += 1;
        }

        for i in 0..uniq.len() {
            let a = uniq[i];
            for &b in &uniq[(i + 1)..] {
                *self.adjacency.entry(a).or_default().entry(b).or_insert(0) += 1;
                *self.adjacency.entry(b).or_default().entry(a).or_insert(0) += 1;
            }
        }

        // Prune any adjacency map that grew past 2 * max_neighbors.
        let prune_trigger = self.max_neighbors.saturating_mul(2);
        for &label in &uniq {
            let needs_prune = self
                .adjacency
                .get(&label)
                .is_some_and(|nbrs| nbrs.len() > prune_trigger);
            if needs_prune {
                self.prune_neighbors(label);
            }
        }
    }

    fn prune_neighbors(&mut self, label: u32) {
        let scored: Vec<(u32, u32, f32)> = match self.adjacency.get(&label) {
            Some(nbrs) => nbrs
                .iter()
                .map(|(&other, &cnt)| (other, cnt, self.association_score(label, other, cnt)))
                .collect(),
            None => return,
        };

        let mut ranked = scored;
        ranked.sort_by(|x, y| {
            y.2.partial_cmp(&x.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| y.1.cmp(&x.1))
                .then_with(|| x.0.cmp(&y.0))
        });
        ranked.truncate(self.max_neighbors);

        let keep: HashMap<u32, u32> = ranked.into_iter().map(|(id, cnt, _)| (id, cnt)).collect();
        self.adjacency.insert(label, keep);
    }

    /// Get labels that most strongly co-occur with `label`, ranked by
    /// PMI-normalized conditional probability `P(b|a)` descending.
    pub fn get_cooccurring_labels(&self, label: u32, top_k: usize) -> Vec<u32> {
        if top_k == 0 {
            return Vec::new();
        }
        let Some(nbrs) = self.adjacency.get(&label) else {
            return Vec::new();
        };

        let mut related: Vec<(u32, u32, f32)> = nbrs
            .iter()
            .filter(|&(_, &count)| count >= self.min_cooccurrence)
            .map(|(&other, &count)| (other, count, self.association_score(label, other, count)))
            .collect();

        related.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        related.into_iter().take(top_k).map(|(id, _, _)| id).collect()
    }

    /// Augment an active candidate set with missed `seed_labels` and their
    /// top-`top_k` PMI-ranked co-occurring labels (deduplicated).
    pub fn augment_candidates(
        &self,
        selected_neurons: &[NeuronId],
        seed_labels: &[u32],
        top_k: usize,
    ) -> Vec<NeuronId> {
        let mut seen: HashSet<NeuronId> = selected_neurons.iter().copied().collect();
        let mut out: Vec<NeuronId> = selected_neurons.to_vec();

        for &label in seed_labels {
            let nid = label as NeuronId;
            if seen.insert(nid) {
                out.push(nid);
            }
            for co_label in self.get_cooccurring_labels(label, top_k) {
                let co_nid = co_label as NeuronId;
                if seen.insert(co_nid) {
                    out.push(co_nid);
                }
            }
        }

        out
    }

    /// Insert missed ground-truth labels and their strongly co-occurring
    /// partners into `lsh_index` under the **`query_input`** vector so future
    /// similar queries retrieve them (never re-inserting duplicates under the
    /// neuron's own weights!).
    ///
    /// Returns the number of newly inserted neuron IDs.
    pub fn augment_index(
        &self,
        lsh_index: &mut dyn LshIndexTrait,
        query_input: &[f32],
        selected_neurons: &[NeuronId],
        correct_labels: &[u32],
        top_k: usize,
    ) -> usize {
        let mut already_present: HashSet<NeuronId> = selected_neurons.iter().copied().collect();
        let mut inserted = 0usize;

        for &label in correct_labels {
            // Insert missed true label under `query_input`.
            let label_nid = label as NeuronId;
            if already_present.insert(label_nid) {
                lsh_index.insert(label_nid, query_input);
                inserted += 1;
            }
            // Insert co-occurring labels not already retrieved under `query_input`.
            for co_label in self.get_cooccurring_labels(label, top_k) {
                let co_nid = co_label as NeuronId;
                if already_present.insert(co_nid) {
                    lsh_index.insert(co_nid, query_input);
                    inserted += 1;
                }
            }
        }

        inserted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_core::config::{BucketType, HashFunctionType, LshConfig};
    use klearu_core::lsh::create_lsh_index;

    #[test]
    fn test_new_inserter() {
        let inserter = LabelAwareInserter::new(3);
        assert_eq!(inserter.min_cooccurrence(), 3);
        assert_eq!(inserter.label_count(0), 0);
        assert_eq!(inserter.pair_count(0, 1), 0);
    }

    #[test]
    fn test_observe_single_label() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[5]);
        assert_eq!(inserter.label_count(5), 1);
        assert_eq!(inserter.label_count(0), 0);
    }

    #[test]
    fn test_observe_pair() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[2, 7]);
        assert_eq!(inserter.label_count(2), 1);
        assert_eq!(inserter.label_count(7), 1);
        assert_eq!(inserter.pair_count(2, 7), 1);
        assert_eq!(inserter.pair_count(7, 2), 1);
    }

    #[test]
    fn test_observe_triple() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[1, 3, 5]);
        assert_eq!(inserter.pair_count(1, 3), 1);
        assert_eq!(inserter.pair_count(1, 5), 1);
        assert_eq!(inserter.pair_count(3, 5), 1);
        assert_eq!(inserter.label_count(1), 1);
        assert_eq!(inserter.label_count(3), 1);
        assert_eq!(inserter.label_count(5), 1);
    }

    #[test]
    fn test_observe_deduplicates_labels_and_prevents_self_pairs() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[1, 1, 2, 1, 2]);
        assert_eq!(inserter.label_count(1), 1);
        assert_eq!(inserter.label_count(2), 1);
        assert_eq!(inserter.pair_count(1, 1), 0);
        assert_eq!(inserter.pair_count(2, 2), 0);
        assert_eq!(inserter.pair_count(1, 2), 1);
        assert_eq!(inserter.get_cooccurring_labels(1, 10), vec![2]);
    }

    #[test]
    fn test_pmi_ranks_true_partner_above_global_noise_label() {
        let mut inserter = LabelAwareInserter::new(2);
        // 100 examples total:
        // Label 99 is a globally frequent noise label (appears in 90 examples).
        // Label 1 appears 10 times: 9 times with noise 99 (pure chance), 5 times with rare partner 2.
        // Label 2 appears ONLY with label 1 (5 times total).
        for i in 0..10 {
            if i < 5 {
                inserter.observe_labels(&[1, 2, 99]);
            } else if i < 9 {
                inserter.observe_labels(&[1, 99]);
            } else {
                inserter.observe_labels(&[1]);
            }
        }
        for i in 0..81 {
            inserter.observe_labels(&[99, 100 + i]);
        }
        for i in 0..9 {
            inserter.observe_labels(&[200 + i]);
        }

        // PMI(1, 2) = ln(5 * 100 / (10 * 5)) = ln(10) > 2.3
        // PMI(1, 99) = ln(9 * 100 / (10 * 90)) = ln(1) = 0.0
        assert!(inserter.pmi(1, 2) > 2.0);
        assert!(inserter.pmi(1, 99).abs() < 0.05);

        let related = inserter.get_cooccurring_labels(1, 2);
        assert_eq!(
            related[0], 2,
            "rare high-PMI partner 2 must rank above globally frequent noise 99, got {related:?}"
        );
    }

    #[test]
    fn test_pruned_adjacency_bounds_neighbor_count() {
        let mut inserter = LabelAwareInserter::new(1).with_max_neighbors(4);
        for other in 1..=20u32 {
            for _ in 0..other {
                inserter.observe_labels(&[0, other]);
            }
        }
        let nbrs = inserter.adjacency.get(&0).unwrap();
        assert!(
            nbrs.len() <= 8,
            "pruned adjacency should remain bounded near max_neighbors, got {}",
            nbrs.len()
        );
        // Strongest neighbor 20 must still be retained.
        let top = inserter.get_cooccurring_labels(0, 3);
        assert_eq!(top[0], 20);
    }

    #[test]
    fn test_get_cooccurring_labels_basic() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[10, 20]);
        inserter.observe_labels(&[10, 30]);
        inserter.observe_labels(&[10, 20]);

        let related = inserter.get_cooccurring_labels(10, 5);
        assert_eq!(related, vec![20, 30]);
    }

    #[test]
    fn test_get_cooccurring_labels_min_threshold() {
        let mut inserter = LabelAwareInserter::new(3);
        inserter.observe_labels(&[1, 2]);
        inserter.observe_labels(&[1, 2]);
        assert!(inserter.get_cooccurring_labels(1, 10).is_empty());

        inserter.observe_labels(&[1, 2]);
        assert_eq!(inserter.get_cooccurring_labels(1, 10), vec![2]);
    }

    #[test]
    fn test_get_cooccurring_labels_top_k_limit() {
        let mut inserter = LabelAwareInserter::new(1);
        for i in 1..=10 {
            for _ in 0..i {
                inserter.observe_labels(&[0, i]);
            }
        }

        let related = inserter.get_cooccurring_labels(0, 3);
        assert_eq!(related, vec![10, 9, 8]);
    }

    #[test]
    fn test_augment_candidates_adds_missed_and_cooccurring() {
        let mut inserter = LabelAwareInserter::new(2);
        for _ in 0..4 {
            inserter.observe_labels(&[0, 2, 5]);
        }

        // Only neuron 0 was retrieved; true labels are [0, 3], co-occurring with 0 are [2, 5].
        let augmented = inserter.augment_candidates(&[0], &[0, 3], 5);
        assert!(augmented.contains(&0));
        assert!(augmented.contains(&3));
        assert!(augmented.contains(&2));
        assert!(augmented.contains(&5));
        // No duplicates.
        let uniq: HashSet<u32> = augmented.iter().copied().collect();
        assert_eq!(uniq.len(), augmented.len());
    }

    #[test]
    fn test_augment_index_inserts_under_query_vector() {
        let dim = 4;
        let config = LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 20,
            range_pow: 4,
            num_hashes: 4,
            bucket_capacity: 128,
            rebuild_interval_base: 1000,
            rebuild_decay: 0.0,
        };
        let mut index = create_lsh_index(&config, dim, 42);

        // Neurons 0 and 2 have orthogonal weights!
        index.insert(0, &[1.0, 0.0, 0.0, 0.0]);
        index.insert(2, &[0.0, 0.0, 1.0, 0.0]);

        let mut inserter = LabelAwareInserter::new(2);
        for _ in 0..5 {
            inserter.observe_labels(&[0, 2]);
        }

        // Query aligned with neuron 0 initially misses neuron 2.
        let query = vec![1.0, 0.0, 0.0, 0.0];
        let selected = vec![0u32];
        let inserted = inserter.augment_index(index.as_mut(), &query, &selected, &[0], 5);
        assert_eq!(inserted, 1);

        // Querying AGAIN with `query` MUST now retrieve neuron 2 (because it was
        // inserted under `query`, NOT re-inserted under its own orthogonal weight!).
        let cands = index.query(&query);
        let found: Vec<NeuronId> = cands.iter().map(|c| c.neuron_id).collect();
        assert!(
            found.contains(&2),
            "Expected neuron 2 under query vector after augmentation, got {found:?}"
        );
    }

    #[test]
    fn test_augment_skips_already_selected() {
        let config = LshConfig {
            hash_function: HashFunctionType::SimHash,
            bucket_type: BucketType::Fifo,
            num_tables: 10,
            range_pow: 4,
            num_hashes: 4,
            bucket_capacity: 128,
            rebuild_interval_base: 1000,
            rebuild_decay: 0.0,
        };
        let mut index = create_lsh_index(&config, 2, 42);

        let mut inserter = LabelAwareInserter::new(1);
        for _ in 0..3 {
            inserter.observe_labels(&[0, 1]);
        }

        let inserted = inserter.augment_index(index.as_mut(), &[1.0, 0.0], &[0, 1], &[0], 5);
        assert_eq!(inserted, 0);
    }

    #[test]
    fn test_pair_count_symmetry() {
        let mut inserter = LabelAwareInserter::new(1);
        inserter.observe_labels(&[3, 7]);
        assert_eq!(inserter.pair_count(3, 7), inserter.pair_count(7, 3));
    }
}
