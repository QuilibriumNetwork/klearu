use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::simd::{dense_dot_dense_simd, gemv_4rows_simd};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Token embedding table backed by ContiguousWeightStore.
///
/// Layout: `[vocab_size × hidden_size]`.
/// Also serves as LM head when `tie_word_embeddings = true`.
pub struct Embedding {
    pub weights: ContiguousWeightStore,
    vocab_size: usize,
    hidden_size: usize,
}

impl Embedding {
    pub fn new(vocab_size: usize, hidden_size: usize) -> Self {
        Self {
            weights: ContiguousWeightStore::new(vocab_size, hidden_size),
            vocab_size,
            hidden_size,
        }
    }

    /// Look up embedding for a single token ID.
    pub fn forward(&self, token_id: u32, output: &mut [f32]) {
        let row = self.weights.get_weights(token_id as usize);
        output[..self.hidden_size].copy_from_slice(&row[..self.hidden_size]);
    }

    /// Use embedding weights as LM head (tied embeddings).
    /// Computes `logits[i] = dot(hidden, embedding[i])` for each vocab token
    /// using 4-row tiled SIMD GEMV, parallelized in cache-friendly chunks with rayon.
    pub fn lm_head_forward(&self, hidden: &[f32], logits: &mut [f32]) {
        let vocab = self.vocab_size;
        let hs = self.hidden_size;
        let out = &mut logits[..vocab];
        #[cfg(feature = "parallel")]
        {
            let weights = &self.weights;
            out.par_chunks_mut(64)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * 64;
                    let len = chunk.len();
                    let quads = len / 4;
                    for q in 0..quads {
                        let r = base + q * 4;
                        let dots = gemv_4rows_simd(
                            &weights.get_weights(r)[..hs],
                            &weights.get_weights(r + 1)[..hs],
                            &weights.get_weights(r + 2)[..hs],
                            &weights.get_weights(r + 3)[..hs],
                            hidden,
                        );
                        chunk[q * 4] = dots[0];
                        chunk[q * 4 + 1] = dots[1];
                        chunk[q * 4 + 2] = dots[2];
                        chunk[q * 4 + 3] = dots[3];
                    }
                    for local in (quads * 4)..len {
                        let row = weights.get_weights(base + local);
                        chunk[local] = dense_dot_dense_simd(&row[..hs], hidden);
                    }
                });
            return;
        }
        #[cfg(not(feature = "parallel"))]
        {
            let quads = vocab / 4;
            for q in 0..quads {
                let r = q * 4;
                let dots = gemv_4rows_simd(
                    &self.weights.get_weights(r)[..hs],
                    &self.weights.get_weights(r + 1)[..hs],
                    &self.weights.get_weights(r + 2)[..hs],
                    &self.weights.get_weights(r + 3)[..hs],
                    hidden,
                );
                out[r] = dots[0];
                out[r + 1] = dots[1];
                out[r + 2] = dots[2];
                out[r + 3] = dots[3];
            }
            for i in (quads * 4)..vocab {
                let row = self.weights.get_weights(i);
                out[i] = dense_dot_dense_simd(&row[..hs], hidden);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding_lookup() {
        let mut emb = Embedding::new(4, 3);
        emb.weights.set_weights(0, &[1.0, 0.0, 0.0]);
        emb.weights.set_weights(1, &[0.0, 1.0, 0.0]);
        emb.weights.set_weights(2, &[0.0, 0.0, 1.0]);
        emb.weights.set_weights(3, &[1.0, 1.0, 1.0]);

        let mut out = vec![0.0; 3];
        emb.forward(2, &mut out);
        assert_eq!(&out, &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_tied_lm_head() {
        let mut emb = Embedding::new(3, 4);
        emb.weights.set_weights(0, &[1.0, 0.0, 0.0, 0.0]);
        emb.weights.set_weights(1, &[0.0, 1.0, 0.0, 0.0]);
        emb.weights.set_weights(2, &[0.0, 0.0, 1.0, 0.0]);

        let hidden = vec![0.5, 0.3, 0.8, 0.0];
        let mut logits = vec![0.0; 3];
        emb.lm_head_forward(&hidden, &mut logits);

        assert!((logits[0] - 0.5).abs() < 1e-5);
        assert!((logits[1] - 0.3).abs() < 1e-5);
        assert!((logits[2] - 0.8).abs() < 1e-5);
    }
}
