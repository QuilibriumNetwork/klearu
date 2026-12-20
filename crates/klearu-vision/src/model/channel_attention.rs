use klearu_accel::blas::sgemm_nt;

use crate::layers::LinearBias;

/// Channel group attention.
///
/// Unlike window attention which attends over spatial positions within windows,
/// channel attention transposes and attends over the head_dim dimension,
/// treating channels as the sequence dimension. This captures global spatial context.
pub struct ChannelAttention {
    pub qkv: LinearBias,
    pub proj: LinearBias,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl ChannelAttention {
    pub fn new(dim: usize, num_heads: usize) -> Self {
        let head_dim = dim / num_heads;
        Self {
            qkv: LinearBias::new(dim, dim * 3),
            proj: LinearBias::new(dim, dim),
            num_heads,
            head_dim,
        }
    }

    /// Forward pass.
    ///
    /// Input: `[N, C]` where N = H*W spatial tokens.
    /// Output: `[N, C]`.
    ///
    /// Channel attention transposes Q/K/V so that head_dim positions become
    /// the sequence dimension (length = head_dim), and N spatial positions
    /// become the feature dimension. Scale factor is `N^(-0.5)`.
    pub fn forward(&self, input: &[f32], n: usize) -> Vec<f32> {
        let dim = self.num_heads * self.head_dim;
        debug_assert_eq!(input.len(), n * dim);
        if n == 0 || dim == 0 {
            return Vec::new();
        }

        // Batched QKV projection: [N, dim] → [N, 3*dim]
        let qkv_buf = self.qkv.forward_batch_alloc(input, n);

        let scale = (n as f32).powf(-0.5);
        let hd = self.head_dim;
        let qkv_stride = 3 * dim;
        let mut attn_output = vec![0.0f32; n * dim];
        let mut q_t = vec![0.0f32; hd * n];
        let mut k_t = vec![0.0f32; hd * n];
        let mut scores = vec![0.0f32; hd * hd];

        for head in 0..self.num_heads {
            let head_offset = head * hd;

            // Gather transposed Q_t[hd, N] and K_t[hd, N] for contiguous BLAS SGEMM
            for t in 0..n {
                let q_base = t * qkv_stride + head_offset;
                let k_base = q_base + dim;
                for d in 0..hd {
                    q_t[d * n + t] = qkv_buf[q_base + d];
                    k_t[d * n + t] = qkv_buf[k_base + d];
                }
            }

            // scores[hd, hd] = Q_t[hd, N] @ K_t[hd, N]^T * scale
            sgemm_nt(hd, hd, n, scale, &q_t, n, &k_t, n, 0.0, &mut scores, hd);

            // Softmax per row (over d2)
            for d1 in 0..hd {
                let row = &mut scores[d1 * hd..(d1 + 1) * hd];
                let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in row.iter_mut() {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }

            // Weighted sum: out[N, hd] = V_h[N, hd] @ scores[hd, hd]^T via BLAS SGEMM
            sgemm_nt(
                n,
                hd,
                hd,
                1.0,
                &qkv_buf[2 * dim + head_offset..],
                qkv_stride,
                &scores,
                hd,
                0.0,
                &mut attn_output[head_offset..],
                dim,
            );
        }

        // Batched output projection: [N, dim] → [N, dim]
        self.proj.forward_batch_alloc(&attn_output, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channel_attention_output_shape() {
        let ca = ChannelAttention::new(8, 2);
        let n = 49; // 7x7
        let input = vec![0.1f32; n * 8];
        let output = ca.forward(&input, n);
        assert_eq!(output.len(), n * 8);
    }

    #[test]
    fn test_channel_attention_finite() {
        let ca = ChannelAttention::new(8, 2);
        let n = 16;
        let input = vec![0.1f32; n * 8];
        let output = ca.forward(&input, n);
        for (i, &v) in output.iter().enumerate() {
            assert!(v.is_finite(), "output[{i}] is not finite: {v}");
        }
    }
}
