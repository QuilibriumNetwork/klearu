/// Global Response Normalization (ConvNeXt V2).
///
/// Forward: `x = x * (gamma * norm(x) / (mean_norm + eps)) + beta + x`.
/// Where `norm(x)` is L2 norm per-spatial-position across channels,
/// and `mean_norm` is the spatial average of these norms.

pub struct GRN {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl GRN {
    pub fn new(dim: usize) -> Self {
        Self {
            gamma: vec![0.0f32; dim],
            beta: vec![0.0f32; dim],
        }
    }

    pub fn dim(&self) -> usize {
        self.gamma.len()
    }

    /// In-place GRN on a single `[dim]` token (H=W=1 spatial degenerate case:
    /// per-channel spatial norm is `|x[c]|`, normalized against the mean across channels).
    pub fn forward(&self, x: &mut [f32]) {
        self.forward_batch(x, 1);
    }

    /// In-place ConvNeXt V2 Global Response Normalization over `[num_tokens, dim]`.
    ///
    /// Computes per-channel L2 norm across all spatial positions `(H * W = num_tokens)`,
    /// divides by the mean norm across channels, and applies residual affine scaling:
    ///   `Gx[c] = sqrt(sum_t x[t, c]^2)`
    ///   `Nx[c] = Gx[c] / (mean_c(Gx) + 1e-6)`
    ///   `x[t, c] = x[t, c] + gamma[c] * x[t, c] * Nx[c] + beta[c]`
    pub fn forward_batch(&self, x: &mut [f32], num_tokens: usize) {
        let dim = self.gamma.len();
        debug_assert_eq!(x.len(), num_tokens * dim);
        if num_tokens == 0 || dim == 0 {
            return;
        }

        // Spatial L2 norm per channel across all tokens.
        let mut gx = vec![0.0f32; dim];
        for t in 0..num_tokens {
            let token = &x[t * dim..(t + 1) * dim];
            for c in 0..dim {
                gx[c] += token[c] * token[c];
            }
        }
        let mut sum_gx = 0.0f32;
        for c in 0..dim {
            gx[c] = gx[c].sqrt();
            sum_gx += gx[c];
        }
        let denom = sum_gx / dim as f32 + 1e-6;
        for c in 0..dim {
            gx[c] /= denom;
        }

        for t in 0..num_tokens {
            let token = &mut x[t * dim..(t + 1) * dim];
            for c in 0..dim {
                token[c] = token[c] + self.gamma[c] * token[c] * gx[c] + self.beta[c];
            }
        }
    }

    /// In-place sparse ConvNeXt V2 Global Response Normalization over an active
    /// subset of channels `[num_tokens, active_channels.len()]`.
    ///
    /// Computes per-channel spatial L2 norms across all `num_tokens` positions for
    /// each active channel, divides by the full-channel mean norm (`sum_gx / total_dim + 1e-6`,
    /// accurately assuming pruned channels have ~0 activation), and applies `gamma`/`beta`
    /// ONLY to the active channels (never leaking `beta` into pruned channels).
    ///
    /// When `active_channels == 0..self.dim()`, this matches [`Self::forward_batch`] exactly.
    pub fn forward_batch_sparse(
        &self,
        x: &mut [f32],
        num_tokens: usize,
        active_channels: &[usize],
    ) {
        let total_dim = self.gamma.len();
        let k = active_channels.len();
        debug_assert_eq!(x.len(), num_tokens * k);
        if num_tokens == 0 || k == 0 || total_dim == 0 {
            return;
        }

        let mut gx = vec![0.0f32; k];
        for t in 0..num_tokens {
            let row = &x[t * k..(t + 1) * k];
            for si in 0..k {
                gx[si] += row[si] * row[si];
            }
        }
        let mut sum_gx = 0.0f32;
        for si in 0..k {
            gx[si] = gx[si].sqrt();
            sum_gx += gx[si];
        }
        let denom = sum_gx / total_dim as f32 + 1e-6;
        for si in 0..k {
            gx[si] /= denom;
        }

        for t in 0..num_tokens {
            let row = &mut x[t * k..(t + 1) * k];
            for (si, &c) in active_channels.iter().enumerate() {
                let v = row[si];
                row[si] = v + self.gamma[c] * v * gx[si] + self.beta[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grn() {
        let grn = GRN::new(4);
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        grn.forward(&mut x);
        // With gamma=0 and beta=0, output = x + x*0*gx + 0 = x
        assert_eq!(x, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_grn_batch() {
        let grn = GRN::new(4);
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        grn.forward_batch(&mut x, 2);
        for &v in &x {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_grn_batch_sparse_full_matches_dense() {
        let mut grn = GRN::new(8);
        for c in 0..8 {
            grn.gamma[c] = 0.25 + 0.1 * c as f32;
            grn.beta[c] = -0.15 + 0.05 * c as f32;
        }
        let num_tokens = 6;
        let orig: Vec<f32> = (0..num_tokens * 8)
            .map(|i| (i as f32 * 0.23).sin() * 2.0)
            .collect();
        let mut dense = orig.clone();
        let mut sparse = orig;
        let all: Vec<usize> = (0..8).collect();
        grn.forward_batch(&mut dense, num_tokens);
        grn.forward_batch_sparse(&mut sparse, num_tokens, &all);

        for i in 0..dense.len() {
            assert!(
                (dense[i] - sparse[i]).abs() < 1e-6,
                "idx {i}: dense={}, sparse={}",
                dense[i],
                sparse[i]
            );
        }
    }
}
