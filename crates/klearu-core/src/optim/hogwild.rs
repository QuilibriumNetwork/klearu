//! Safe parallel mini-batch training wrapper around [`Network`].
//!
//! Replaces unsound `UnsafeCell` / aliasing `&mut Network` access with
//! `parking_lot::RwLock` plus thread-local sparse gradient accumulation across
//! Rayon worker chunks:
//!
//! 1. **Parallel gradient phase (shared read lock)**: `num_threads` workers
//!    concurrently run sparse forward/backward passes on disjoint batch chunks,
//!    accumulating sparse per-neuron gradients locally with zero aliasing UB.
//! 2. **Merge & update phase (exclusive write lock)**: sparse gradients are
//!    merged, averaged by total sample count, applied to `Network`, and any
//!    scheduled LSH index rebuilds execute cleanly without racing readers.

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use rayon::prelude::*;

use crate::data::Example;
use crate::network::{BatchGradients, Network};

/// Thread-safe parallel mini-batch training wrapper around [`Network`].
///
/// Zero `unsafe` code: synchronized cleanly via [`parking_lot::RwLock`] so
/// concurrent forward/backward workers never race with weight updates or LSH
/// index rebuilds.
pub struct HogwildNetwork {
    inner: RwLock<Network>,
}

impl HogwildNetwork {
    /// Wrap a network for safe parallel mini-batch training.
    pub fn new(network: Network) -> Self {
        Self {
            inner: RwLock::new(network),
        }
    }

    /// Acquire a shared read guard to inspect the underlying network.
    pub fn read(&self) -> RwLockReadGuard<'_, Network> {
        self.inner.read()
    }

    /// Acquire an exclusive write guard to mutate the underlying network safely.
    pub fn write(&self) -> RwLockWriteGuard<'_, Network> {
        self.inner.write()
    }

    /// Consume the wrapper and return the inner network.
    pub fn into_inner(self) -> Network {
        self.inner.into_inner()
    }

    /// Train the network on a batch of examples in parallel using `num_threads`
    /// workers, returning the sample-weighted average loss across all examples.
    ///
    /// Respects `num_threads` via a scoped Rayon thread pool (or direct execution
    /// when `num_threads == 1`), accumulates sparse gradients per worker under a
    /// shared read lock, merges them cleanly, and applies one averaged update
    /// (plus any scheduled LSH rebuilds) under an exclusive write lock.
    pub fn train_parallel(
        &self,
        batch: &[Example],
        num_threads: usize,
        lr: f64,
        _step: u64,
    ) -> f32 {
        if batch.is_empty() || num_threads == 0 {
            return 0.0;
        }

        let effective_threads = num_threads.min(batch.len());

        // Phase 1: Parallel forward/backward gradient accumulation under shared read lock.
        let (merged_grads, total_loss, total_samples, num_layers) = {
            let net = self.inner.read();
            let num_layers = net.layers.len();
            if num_layers == 0 {
                return 0.0;
            }

            if effective_threads == 1 {
                let refs: Vec<&Example> = batch.iter().collect();
                let (grads, loss_sum) = net.accumulate_chunk_gradients(&refs);
                (grads, loss_sum, batch.len(), num_layers)
            } else {
                let chunk_size = (batch.len() + effective_threads - 1) / effective_threads;
                let chunks: Vec<&[Example]> = batch.chunks(chunk_size).collect();

                let run_chunks = || -> Vec<(BatchGradients, f64, usize)> {
                    chunks
                        .par_iter()
                        .map(|chunk| {
                            let refs: Vec<&Example> = chunk.iter().collect();
                            let (grads, loss_sum) = net.accumulate_chunk_gradients(&refs);
                            (grads, loss_sum, chunk.len())
                        })
                        .collect()
                };

                let partials = match rayon::ThreadPoolBuilder::new()
                    .num_threads(effective_threads)
                    .build()
                {
                    Ok(pool) => pool.install(run_chunks),
                    Err(_) => run_chunks(),
                };

                let mut merged = BatchGradients::new(num_layers);
                let mut loss_sum = 0.0f64;
                let mut sample_count = 0usize;
                for (g, l, n) in partials {
                    merged.merge(g);
                    loss_sum += l;
                    sample_count += n;
                }
                (merged, loss_sum, sample_count, num_layers)
            }
        };

        if num_layers == 0 || total_samples == 0 {
            return 0.0;
        }

        // Phase 2: Merge-applied update + safe LSH rebuild under exclusive write lock.
        {
            let mut net = self.inner.write();
            net.apply_batch_gradients(merged_grads, total_samples, lr);
        }

        // Sample-weighted average loss across all examples in the batch.
        (total_loss / total_samples as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::config::*;
    use crate::data::Example;

    fn make_tiny_config() -> SlideConfig {
        SlideConfig {
            network: NetworkConfig {
                layers: vec![
                    LayerConfig::hidden(4, 8),
                    LayerConfig::output(8, 3),
                ],
                optimizer: OptimizerType::Sgd,
                learning_rate: 0.01,
                batch_size: 4,
                num_threads: 2,
            },
            seed: 42,
            hogwild: true,
        }
    }

    #[test]
    fn test_hogwild_new_and_into_inner() {
        let net = Network::new(make_tiny_config());
        let num_layers = net.layers.len();
        let hogwild = HogwildNetwork::new(net);
        let recovered = hogwild.into_inner();
        assert_eq!(recovered.layers.len(), num_layers);
    }

    #[test]
    fn test_hogwild_read_and_write_guards() {
        let hogwild = HogwildNetwork::new(Network::new(make_tiny_config()));
        assert_eq!(hogwild.read().layers.len(), 2);
        assert_eq!(hogwild.write().layers.len(), 2);
    }

    #[test]
    fn test_hogwild_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<HogwildNetwork>();
        assert_sync::<HogwildNetwork>();
    }

    #[test]
    fn test_hogwild_train_parallel_empty_batch() {
        let hogwild = HogwildNetwork::new(Network::new(make_tiny_config()));
        assert_eq!(hogwild.train_parallel(&[], 2, 0.01, 1), 0.0);
        assert_eq!(hogwild.train_parallel(&[Example::new(vec![1.0; 4], vec![0])], 0, 0.01, 1), 0.0);
    }

    #[test]
    fn test_hogwild_parallel_matches_single_thread_sample_weighted_loss() {
        // Odd batch size (7) across 3 threads -> chunks of [3, 3, 1].
        // Sample-weighted average loss must match single-threaded exact mini-batch loss!
        let examples: Vec<Example> = (0..7)
            .map(|i| Example::new(vec![(i as f32 + 1.0) * 0.2, -0.3, 0.5, 0.1 * i as f32], vec![i % 3]))
            .collect();

        let net_seq = HogwildNetwork::new(Network::new(make_tiny_config()));
        let net_par = HogwildNetwork::new(Network::new(make_tiny_config()));

        let loss_seq = net_seq.train_parallel(&examples, 1, 0.05, 1);
        let loss_par = net_par.train_parallel(&examples, 3, 0.05, 1);

        assert!(
            (loss_seq - loss_par).abs() < 1e-5,
            "sample-weighted parallel loss ({loss_par}) != sequential ({loss_seq})"
        );
    }

    #[test]
    fn test_hogwild_concurrent_training_and_rebuild_stress() {
        // Stress test: multiple OS threads calling train_parallel concurrently
        // with aggressive LSH rebuilds every 2 steps (rebuild_interval_base=2, decay=0.0).
        let mut config = make_tiny_config();
        config.network.optimizer = OptimizerType::Adam;
        for layer in &mut config.network.layers {
            layer.lsh.rebuild_interval_base = 2;
            layer.lsh.rebuild_decay = 0.0;
        }
        let shared = Arc::new(HogwildNetwork::new(Network::new(config)));

        let examples: Arc<Vec<Example>> = Arc::new(vec![
            Example::new(vec![1.0, 0.0, 0.0, 0.0], vec![0]),
            Example::new(vec![0.0, 1.0, 0.0, 0.0], vec![1]),
            Example::new(vec![0.0, 0.0, 1.0, 0.0], vec![2]),
            Example::new(vec![0.5, 0.5, 0.0, 0.0], vec![0]),
            Example::new(vec![0.0, 0.5, 0.5, 0.0], vec![1]),
        ]);

        let mut handles = Vec::new();
        for _t in 0..4 {
            let net = Arc::clone(&shared);
            let data = Arc::clone(&examples);
            handles.push(std::thread::spawn(move || {
                for step in 1..=25u64 {
                    let loss = net.train_parallel(&data, 2, 0.02, step);
                    assert!(loss.is_finite(), "non-finite loss {loss}");
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked");
        }

        let net = shared.read();
        assert_eq!(net.step, 100);
        assert!(
            net.rebuild_scheduler.rebuild_count() >= 40,
            "expected many rebuilds under concurrency, got {}",
            net.rebuild_scheduler.rebuild_count()
        );
    }
}
