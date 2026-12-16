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
}
