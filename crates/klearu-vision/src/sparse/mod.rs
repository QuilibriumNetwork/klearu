pub mod sparse_mlp;
pub mod sparse_attention;
pub mod sparse_convnext;
pub mod sparse_eva02;
pub mod sparse_hiera;
pub mod sparse_qwen_vision;
pub mod sparse_swin;
pub mod sparse_vit;
pub mod predictor_store;
pub mod calibrate;
pub mod tome;

use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::simd::axpy_simd;
use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::DaViTConfig;
use crate::layers::gelu_inplace;
use crate::model::DaViTModel;
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_attention::{pack_active_proj_transposed, pack_active_qkv};
use crate::sparse::sparse_mlp::{forward_sparse_mlp_batch, sanitize_active_indices};

/// DaViT model wrapper with SLIDE-based sparsity for MLPs and attention heads.
///
/// Each `(SpatialBlock, ChannelBlock)` pair produces two flat predictor indices:
/// the SpatialBlock at `2*i` and the ChannelBlock at `2*i+1`. Total predictors:
/// `2 * sum(depths)`.
pub struct SparseDaViTModel {
    pub model: DaViTModel,
    pub predictors: VisionPredictorStore,
}

impl SparseDaViTModel {
    pub fn new(model: DaViTModel, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Build a `VisionPredictorStore` for DaViT with per-stage dimensions.
    ///
    /// DaViT has varying `embed_dims`, `num_heads`, and `mlp_hidden_dim` per stage,
    /// and each depth step contains a SpatialBlock + ChannelBlock pair (2 predictors).
    pub fn build_predictors(
        config: &DaViTConfig,
        predictor_hidden: usize,
        neuron_sparsity: f32,
        head_sparsity: f32,
        seed: u64,
    ) -> VisionPredictorStore {
        let total_blocks: usize = config.depths.iter().sum::<usize>() * 2;
        let mut mlp_predictors = Vec::with_capacity(total_blocks);
        let mut head_predictors = Vec::with_capacity(total_blocks);

        let mut flat_idx: u64 = 0;
        for s in 0..4 {
            let dim = config.embed_dims[s];
            let mlp_hidden = config.mlp_hidden_dim(s);
            let num_heads = config.num_heads[s];

            for _ in 0..config.depths[s] {
                // SpatialBlock predictor
                mlp_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    mlp_hidden,
                    seed + flat_idx,
                ));
                head_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    num_heads,
                    seed + total_blocks as u64 + flat_idx,
                ));
                flat_idx += 1;

                // ChannelBlock predictor
                mlp_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    mlp_hidden,
                    seed + flat_idx,
                ));
                head_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    num_heads,
                    seed + total_blocks as u64 + flat_idx,
                ));
                flat_idx += 1;
            }
        }

        VisionPredictorStore::from_predictors(
            mlp_predictors,
            head_predictors,
            neuron_sparsity,
            head_sparsity,
            false,
        )
    }

    /// Forward pass with packed-weight sparse MLP and sparse attention.
    ///
    /// When sparsity = 1.0 (or uncalibrated), matches dense forward within floating-point tolerance.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let config = &self.model.config;

        // Patch embedding (dense)
        let (mut features, mut h, mut w) = self.model.stem.forward(
            image,
            config.image_size,
            config.image_size,
        );

        let mut flat_block_idx = 0usize;

        for (s, stage) in self.model.stages.iter().enumerate() {
            // Downsample (dense)
            if let Some(ref ds) = stage.downsample {
                let result = ds.forward(&features, h, w);
                features = result.0;
                h = result.1;
                w = result.2;
            }

            let dim = config.embed_dims[s];
            let num_heads = config.num_heads[s];
            let mlp_hidden = config.mlp_hidden_dim(s);

            for (spatial, channel) in &stage.blocks {
                // ────────────────────────────────────────────────────
                // SpatialBlock: CPE1 → norm1 → sparse WindowAttn → CPE2 → norm2 → sparse MLP
                // ────────────────────────────────────────────────────
                spatial.cpe1.forward(&mut features, h, w);

                let n = h * w;
                let mut tokens = channel_first_to_tokens(&features, dim, h, w);

                let mut normed1 = tokens.clone();
                for t in 0..n {
                    spatial.norm1.forward(&mut normed1[t * dim..(t + 1) * dim]);
                }

                let attn_mean = mean_token(&normed1, n, dim);
                let active_heads =
                    self.predictors
                        .select_heads(flat_block_idx, &attn_mean, num_heads);

                let attn_out = if let Some(ref heads) = active_heads {
                    forward_sparse_window_attention(&spatial.attn, &normed1, h, w, heads)
                } else {
                    spatial.attn.forward(&normed1, h, w)
                };
                for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                    *x += a;
                }

                tokens_to_channel_first(&tokens, &mut features, dim, h, w);
                spatial.cpe2.forward(&mut features, h, w);
                tokens = channel_first_to_tokens(&features, dim, h, w);

                // Post-attention norm2 & packed sparse/dense MLP
                let mut normed2 = tokens.clone();
                for t in 0..n {
                    spatial.norm2.forward(&mut normed2[t * dim..(t + 1) * dim]);
                }
                let mlp_mean = mean_token(&normed2, n, dim);
                let active_neurons =
                    self.predictors
                        .select_neurons(flat_block_idx, &mlp_mean, mlp_hidden);

                let mlp_out = if let Some(ref neurons) = active_neurons {
                    forward_sparse_mlp_batch(
                        &spatial.mlp_fc1,
                        &spatial.mlp_fc2,
                        &normed2,
                        n,
                        neurons,
                    )
                } else {
                    let mut hidden = spatial.mlp_fc1.forward_batch_alloc(&normed2, n);
                    gelu_inplace(&mut hidden);
                    spatial.mlp_fc2.forward_batch_alloc(&hidden, n)
                };
                for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                    *x += m;
                }

                tokens_to_channel_first(&tokens, &mut features, dim, h, w);
                flat_block_idx += 1;

                // ────────────────────────────────────────────────────
                // ChannelBlock: CPE1 → norm1 → sparse ChannelAttn → CPE2 → norm2 → sparse MLP
                // ────────────────────────────────────────────────────
                channel.cpe1.forward(&mut features, h, w);

                let mut tokens = channel_first_to_tokens(&features, dim, h, w);

                let mut normed1 = tokens.clone();
                for t in 0..n {
                    channel.norm1.forward(&mut normed1[t * dim..(t + 1) * dim]);
                }

                let attn_mean = mean_token(&normed1, n, dim);
                let active_heads =
                    self.predictors
                        .select_heads(flat_block_idx, &attn_mean, num_heads);

                let attn_out = if let Some(ref heads) = active_heads {
                    forward_sparse_channel_attention(&channel.attn, &normed1, n, heads)
                } else {
                    channel.attn.forward(&normed1, n)
                };
                for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                    *x += a;
                }

                tokens_to_channel_first(&tokens, &mut features, dim, h, w);
                channel.cpe2.forward(&mut features, h, w);
                tokens = channel_first_to_tokens(&features, dim, h, w);

                let mut normed2 = tokens.clone();
                for t in 0..n {
                    channel.norm2.forward(&mut normed2[t * dim..(t + 1) * dim]);
                }
                let mlp_mean = mean_token(&normed2, n, dim);
                let active_neurons =
                    self.predictors
                        .select_neurons(flat_block_idx, &mlp_mean, mlp_hidden);

                let mlp_out = if let Some(ref neurons) = active_neurons {
                    forward_sparse_mlp_batch(
                        &channel.mlp_fc1,
                        &channel.mlp_fc2,
                        &normed2,
                        n,
                        neurons,
                    )
                } else {
                    let mut hidden = channel.mlp_fc1.forward_batch_alloc(&normed2, n);
                    gelu_inplace(&mut hidden);
                    channel.mlp_fc2.forward_batch_alloc(&hidden, n)
                };
                for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                    *x += m;
                }

                tokens_to_channel_first(&tokens, &mut features, dim, h, w);
                flat_block_idx += 1;
            }
        }

        // Classification head (dense)
        self.model.head.forward(&features, config.embed_dims[3], h, w)
    }
}

// ─── Layout conversion helpers ──────────────────────────────────────────────

fn channel_first_to_tokens(chw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let n = h * w;
    let mut tokens = vec![0.0f32; n * c];
    for ch in 0..c {
        let src = &chw[ch * n..(ch + 1) * n];
        for t in 0..n {
            tokens[t * c + ch] = src[t];
        }
    }
    tokens
}

fn tokens_to_channel_first(tokens: &[f32], chw: &mut [f32], c: usize, h: usize, w: usize) {
    let n = h * w;
    for ch in 0..c {
        let dst = &mut chw[ch * n..(ch + 1) * n];
        for t in 0..n {
            dst[t] = tokens[t * c + ch];
        }
    }
}

// ─── Packed sparse window attention ─────────────────────────────────────────

/// Packed sparse window attention: packs active heads' QKV rows and `proj` columns
/// ONCE per block, runs batched BLAS `sgemm_nt`/`sgemm_nn` per window, and uses
/// cache-friendly `axpy_simd` for Weighted V.
pub fn forward_sparse_window_attention(
    attn: &crate::model::window_attention::WindowAttention,
    input: &[f32],
    h: usize,
    w: usize,
    active_heads: &[usize],
) -> Vec<f32> {
    let dim = attn.num_heads * attn.head_dim;
    let hd = attn.head_dim;
    let n = h * w;
    if n == 0 || dim == 0 {
        return Vec::new();
    }

    let active = sanitize_active_indices(active_heads, attn.num_heads);
    let k_heads = active.len();
    if k_heads == 0 {
        let mut output = vec![0.0f32; n * dim];
        for t in 0..n {
            output[t * dim..(t + 1) * dim].copy_from_slice(&attn.proj.bias);
        }
        return output;
    }

    let ws = attn.window_size;
    let num_windows_h = h / ws;
    let num_windows_w = w / ws;
    let window_tokens = ws * ws;
    let active_dim = k_heads * hd;
    let qkv_stride = 3 * active_dim;
    let scale = (hd as f32).powf(-0.5);

    // Pack active QKV and proj weights ONCE across all windows in this block
    let (w_qkv_packed, b_qkv_packed) = pack_active_qkv(&attn.qkv, &active, hd, dim);
    let w_proj_packed_t = pack_active_proj_transposed(&attn.proj, &active, hd);
    let rel_bias = attn.get_relative_position_bias();

    let mut output = vec![0.0f32; n * dim];
    let mut window_input = vec![0.0f32; window_tokens * dim];
    let mut qkv = vec![0.0f32; window_tokens * qkv_stride];
    let mut attn_packed = vec![0.0f32; window_tokens * active_dim];
    let mut scores = vec![0.0f32; window_tokens * window_tokens];
    let mut proj_out = vec![0.0f32; window_tokens * dim];

    for wy in 0..num_windows_h {
        for wx in 0..num_windows_w {
            for sy in 0..ws {
                for sx in 0..ws {
                    let global_idx = (wy * ws + sy) * w + (wx * ws + sx);
                    let local_idx = sy * ws + sx;
                    window_input[local_idx * dim..(local_idx + 1) * dim]
                        .copy_from_slice(&input[global_idx * dim..(global_idx + 1) * dim]);
                }
            }

            // Packed QKV projection via BLAS SGEMM
            sgemm_nt(
                window_tokens,
                qkv_stride,
                dim,
                1.0,
                &window_input,
                dim,
                &w_qkv_packed,
                dim,
                0.0,
                &mut qkv,
                qkv_stride,
            );
            for t in 0..window_tokens {
                let row = &mut qkv[t * qkv_stride..(t + 1) * qkv_stride];
                for (o, &b) in row.iter_mut().zip(b_qkv_packed.iter()) {
                    *o += b;
                }
            }

            attn_packed.fill(0.0);

            for (sh, &orig_head) in active.iter().enumerate() {
                let head_offset = sh * hd;

                sgemm_nt(
                    window_tokens,
                    window_tokens,
                    hd,
                    scale,
                    &qkv[head_offset..],
                    qkv_stride,
                    &qkv[active_dim + head_offset..],
                    qkv_stride,
                    0.0,
                    &mut scores,
                    window_tokens,
                );

                if let Some(ref bias) = rel_bias {
                    let bias_offset = orig_head * window_tokens * window_tokens;
                    for i in 0..window_tokens * window_tokens {
                        scores[i] += bias[bias_offset + i];
                    }
                }

                for qi in 0..window_tokens {
                    let row = &mut scores[qi * window_tokens..(qi + 1) * window_tokens];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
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

                // Cache-friendly Weighted V with axpy_simd
                for qi in 0..window_tokens {
                    let out_row = &mut attn_packed
                        [qi * active_dim + head_offset..qi * active_dim + head_offset + hd];
                    let score_row = &scores[qi * window_tokens..(qi + 1) * window_tokens];
                    for (vi, &s) in score_row.iter().enumerate() {
                        let v_base = vi * qkv_stride + 2 * active_dim + head_offset;
                        axpy_simd(out_row, &qkv[v_base..v_base + hd], s);
                    }
                }
            }

            // Packed output projection via BLAS SGEMM
            sgemm_nn(
                window_tokens,
                dim,
                active_dim,
                1.0,
                &attn_packed,
                active_dim,
                &w_proj_packed_t,
                dim,
                0.0,
                &mut proj_out,
                dim,
            );
            for t in 0..window_tokens {
                let row = &mut proj_out[t * dim..(t + 1) * dim];
                for (o, &b) in row.iter_mut().zip(attn.proj.bias.iter()) {
                    *o += b;
                }
            }

            for sy in 0..ws {
                for sx in 0..ws {
                    let global_idx = (wy * ws + sy) * w + (wx * ws + sx);
                    let local_idx = sy * ws + sx;
                    output[global_idx * dim..(global_idx + 1) * dim]
                        .copy_from_slice(&proj_out[local_idx * dim..(local_idx + 1) * dim]);
                }
            }
        }
    }

    output
}

// ─── Packed sparse channel attention ────────────────────────────────────────

/// Packed sparse channel attention: packs active heads' QKV rows and `proj` columns
/// ONCE per block and uses BLAS SGEMM for QKV, channel scores, weighted V, and `proj`.
pub fn forward_sparse_channel_attention(
    attn: &crate::model::channel_attention::ChannelAttention,
    input: &[f32],
    n: usize,
    active_heads: &[usize],
) -> Vec<f32> {
    let dim = attn.num_heads * attn.head_dim;
    let hd = attn.head_dim;
    if n == 0 || dim == 0 {
        return Vec::new();
    }

    let active = sanitize_active_indices(active_heads, attn.num_heads);
    let k_heads = active.len();
    if k_heads == 0 {
        let mut output = vec![0.0f32; n * dim];
        for t in 0..n {
            output[t * dim..(t + 1) * dim].copy_from_slice(&attn.proj.bias);
        }
        return output;
    }

    let active_dim = k_heads * hd;
    let qkv_stride = 3 * active_dim;

    let (w_qkv_packed, b_qkv_packed) = pack_active_qkv(&attn.qkv, &active, hd, dim);
    let mut qkv = vec![0.0f32; n * qkv_stride];
    sgemm_nt(
        n,
        qkv_stride,
        dim,
        1.0,
        input,
        dim,
        &w_qkv_packed,
        dim,
        0.0,
        &mut qkv,
        qkv_stride,
    );
    for t in 0..n {
        let row = &mut qkv[t * qkv_stride..(t + 1) * qkv_stride];
        for (o, &b) in row.iter_mut().zip(b_qkv_packed.iter()) {
            *o += b;
        }
    }

    let scale = (n as f32).powf(-0.5);
    let mut attn_packed = vec![0.0f32; n * active_dim];
    let mut q_t = vec![0.0f32; hd * n];
    let mut k_t = vec![0.0f32; hd * n];
    let mut scores = vec![0.0f32; hd * hd];

    for sh in 0..k_heads {
        let head_offset = sh * hd;

        for t in 0..n {
            let q_base = t * qkv_stride + head_offset;
            let k_base = q_base + active_dim;
            for d in 0..hd {
                q_t[d * n + t] = qkv[q_base + d];
                k_t[d * n + t] = qkv[k_base + d];
            }
        }

        sgemm_nt(hd, hd, n, scale, &q_t, n, &k_t, n, 0.0, &mut scores, hd);

        for d1 in 0..hd {
            let row = &mut scores[d1 * hd..(d1 + 1) * hd];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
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

        sgemm_nt(
            n,
            hd,
            hd,
            1.0,
            &qkv[2 * active_dim + head_offset..],
            qkv_stride,
            &scores,
            hd,
            0.0,
            &mut attn_packed[head_offset..],
            active_dim,
        );
    }

    let w_proj_packed_t = pack_active_proj_transposed(&attn.proj, &active, hd);
    let mut proj_out = vec![0.0f32; n * dim];
    sgemm_nn(
        n,
        dim,
        active_dim,
        1.0,
        &attn_packed,
        active_dim,
        &w_proj_packed_t,
        dim,
        0.0,
        &mut proj_out,
        dim,
    );
    for t in 0..n {
        let row = &mut proj_out[t * dim..(t + 1) * dim];
        for (o, &b) in row.iter_mut().zip(attn.proj.bias.iter()) {
            *o += b;
        }
    }

    proj_out
}

// ─── Deterministic non-zero weight initializers for real tests ──────────────

#[cfg(test)]
pub(crate) mod test_utils {
    use crate::layers::{Conv2d, GRN, LayerNorm, LayerScale, LinearBias};
    use crate::model::DaViTModel;
    use crate::model::channel_attention::ChannelAttention;
    use crate::model::convnext::ConvNextModel;
    use crate::model::eva02::EVA02Model;
    use crate::model::hiera::HieraModel;
    use crate::model::qwen_vision::QwenVisionEncoder;
    use crate::model::swin::SwinModel;
    use crate::model::vit::{ViTBlock, ViTModel, ViTSelfAttention};
    use crate::model::window_attention::WindowAttention;

    /// Deterministic SplitMix64 PRNG producing values in `[-scale, +scale]`.
    pub(crate) fn next_f32(state: &mut u64, scale: f32) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 40) as f32 / ((1u32 << 24) as f32); // [0, 1)
        (u * 2.0 - 1.0) * scale
    }

    pub(crate) fn make_test_image(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len).map(|_| next_f32(&mut s, 1.0)).collect()
    }

    pub(crate) fn fill_slice_nonzero(slice: &mut [f32], state: &mut u64, scale: f32) {
        for v in slice.iter_mut() {
            *v = next_f32(state, scale);
        }
    }

    pub(crate) fn fill_linear_nonzero(lb: &mut LinearBias, state: &mut u64, scale: f32) {
        let in_f = lb.in_features();
        let out_f = lb.out_features();
        let w_scale = scale / (in_f.max(1) as f32).sqrt();
        let mut row = vec![0.0f32; in_f];
        for r in 0..out_f {
            fill_slice_nonzero(&mut row, state, w_scale);
            lb.weights.set_weights(r, &row);
        }
        fill_slice_nonzero(&mut lb.bias, state, scale * 0.2);
    }

    pub(crate) fn fill_conv2d_nonzero(conv: &mut Conv2d, state: &mut u64, scale: f32) {
        let fan_in = (conv.in_channels / conv.groups.max(1)) * conv.kernel_h * conv.kernel_w;
        let w_scale = scale / (fan_in.max(1) as f32).sqrt();
        fill_slice_nonzero(&mut conv.weight, state, w_scale);
        if let Some(ref mut b) = conv.bias {
            fill_slice_nonzero(b, state, scale * 0.2);
        }
    }

    pub(crate) fn fill_layernorm_nonzero(ln: &mut LayerNorm, state: &mut u64) {
        for w in &mut ln.weight {
            *w = 1.0 + next_f32(state, 0.25);
        }
        fill_slice_nonzero(&mut ln.bias, state, 0.15);
    }

    pub(crate) fn fill_layerscale_nonzero(ls: &mut LayerScale, state: &mut u64) {
        for g in &mut ls.gamma {
            *g = 0.75 + next_f32(state, 0.35);
        }
    }

    pub(crate) fn fill_grn_nonzero(grn: &mut GRN, state: &mut u64) {
        fill_slice_nonzero(&mut grn.gamma, state, 0.6);
        fill_slice_nonzero(&mut grn.beta, state, 0.25);
    }

    fn fill_vit_attn(attn: &mut ViTSelfAttention, state: &mut u64) {
        fill_linear_nonzero(&mut attn.qkv, state, 0.8);
        fill_linear_nonzero(&mut attn.proj, state, 0.8);
    }

    fn fill_vit_block(block: &mut ViTBlock, state: &mut u64) {
        fill_layernorm_nonzero(&mut block.norm1, state);
        fill_vit_attn(&mut block.attn, state);
        if let Some(ref mut ls1) = block.ls1 {
            fill_layerscale_nonzero(ls1, state);
        }
        fill_layernorm_nonzero(&mut block.norm2, state);
        fill_linear_nonzero(&mut block.mlp_fc1, state, 0.8);
        fill_linear_nonzero(&mut block.mlp_fc2, state, 0.8);
        if let Some(ref mut ls2) = block.ls2 {
            fill_layerscale_nonzero(ls2, state);
        }
    }

    fn fill_window_attn(attn: &mut WindowAttention, state: &mut u64) {
        fill_linear_nonzero(&mut attn.qkv, state, 0.8);
        fill_linear_nonzero(&mut attn.proj, state, 0.8);
        if let Some(ref mut table) = attn.relative_position_bias_table {
            fill_slice_nonzero(table, state, 0.3);
        }
    }

    fn fill_channel_attn(attn: &mut ChannelAttention, state: &mut u64) {
        fill_linear_nonzero(&mut attn.qkv, state, 0.8);
        fill_linear_nonzero(&mut attn.proj, state, 0.8);
    }

    pub(crate) fn init_vit_nonzero(model: &mut ViTModel, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.patch_embed.proj, &mut s, 0.8);
        fill_slice_nonzero(&mut model.cls_token, &mut s, 0.5);
        fill_slice_nonzero(&mut model.pos_embed, &mut s, 0.4);
        for block in &mut model.blocks {
            fill_vit_block(block, &mut s);
        }
        fill_layernorm_nonzero(&mut model.norm, &mut s);
        fill_linear_nonzero(&mut model.head, &mut s, 0.8);
    }

    pub(crate) fn init_eva02_nonzero(model: &mut EVA02Model, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.patch_embed.proj, &mut s, 0.8);
        fill_slice_nonzero(&mut model.cls_token, &mut s, 0.5);
        fill_slice_nonzero(&mut model.pos_embed, &mut s, 0.4);
        for block in &mut model.blocks {
            fill_layernorm_nonzero(&mut block.norm1, &mut s);
            fill_vit_attn(&mut block.attn, &mut s);
            fill_layernorm_nonzero(&mut block.sub_norm, &mut s);
            fill_layernorm_nonzero(&mut block.norm2, &mut s);
            fill_linear_nonzero(&mut block.mlp.gate_proj, &mut s, 0.8);
            fill_linear_nonzero(&mut block.mlp.up_proj, &mut s, 0.8);
            fill_linear_nonzero(&mut block.mlp.down_proj, &mut s, 0.8);
        }
        fill_layernorm_nonzero(&mut model.norm, &mut s);
        fill_linear_nonzero(&mut model.head, &mut s, 0.8);
    }

    pub(crate) fn init_convnext_nonzero(model: &mut ConvNextModel, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.stem_conv, &mut s, 0.8);
        fill_layernorm_nonzero(&mut model.stem_norm, &mut s);
        for ds_opt in &mut model.downsamples {
            if let Some(ds) = ds_opt {
                fill_layernorm_nonzero(&mut ds.norm, &mut s);
                fill_conv2d_nonzero(&mut ds.conv, &mut s, 0.8);
            }
        }
        for stage in &mut model.stages {
            for block in stage {
                fill_conv2d_nonzero(&mut block.dwconv, &mut s, 0.8);
                fill_layernorm_nonzero(&mut block.norm, &mut s);
                fill_linear_nonzero(&mut block.fc1, &mut s, 0.8);
                fill_linear_nonzero(&mut block.fc2, &mut s, 0.8);
                if let Some(ref mut ls) = block.layer_scale {
                    fill_layerscale_nonzero(ls, &mut s);
                }
                if let Some(ref mut grn) = block.grn {
                    fill_grn_nonzero(grn, &mut s);
                }
            }
        }
        fill_layernorm_nonzero(&mut model.final_norm, &mut s);
        fill_linear_nonzero(&mut model.head, &mut s, 0.8);
    }

    pub(crate) fn init_swin_nonzero(model: &mut SwinModel, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.patch_embed, &mut s, 0.8);
        fill_layernorm_nonzero(&mut model.patch_norm, &mut s);
        for stage in &mut model.stages {
            if let Some(ref mut ds) = stage.downsample {
                fill_layernorm_nonzero(&mut ds.norm, &mut s);
                fill_linear_nonzero(&mut ds.reduction, &mut s, 0.8);
            }
            for block in &mut stage.blocks {
                fill_layernorm_nonzero(&mut block.norm1, &mut s);
                fill_window_attn(&mut block.attn, &mut s);
                fill_layernorm_nonzero(&mut block.norm2, &mut s);
                fill_linear_nonzero(&mut block.mlp_fc1, &mut s, 0.8);
                fill_linear_nonzero(&mut block.mlp_fc2, &mut s, 0.8);
            }
        }
        fill_layernorm_nonzero(&mut model.final_norm, &mut s);
        fill_linear_nonzero(&mut model.head, &mut s, 0.8);
    }

    pub(crate) fn init_hiera_nonzero(model: &mut HieraModel, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.patch_embed, &mut s, 0.8);
        for merge_opt in &mut model.merges {
            if let Some(merge) = merge_opt {
                fill_linear_nonzero(&mut merge.proj, &mut s, 0.8);
            }
        }
        for stage in &mut model.stages {
            for block in stage {
                fill_layernorm_nonzero(&mut block.norm1, &mut s);
                fill_vit_attn(&mut block.attn, &mut s);
                fill_layernorm_nonzero(&mut block.norm2, &mut s);
                fill_linear_nonzero(&mut block.mlp_fc1, &mut s, 0.8);
                fill_linear_nonzero(&mut block.mlp_fc2, &mut s, 0.8);
            }
        }
        fill_layernorm_nonzero(&mut model.final_norm, &mut s);
        fill_linear_nonzero(&mut model.head, &mut s, 0.8);
    }

    pub(crate) fn init_qwen_vision_nonzero(model: &mut QwenVisionEncoder, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.patch_embed, &mut s, 0.8);
        fill_slice_nonzero(&mut model.pos_embed, &mut s, 0.4);
        for block in &mut model.blocks {
            fill_vit_block(block, &mut s);
        }
        fill_layernorm_nonzero(&mut model.merger.norm, &mut s);
        fill_linear_nonzero(&mut model.merger.fc1, &mut s, 0.8);
        fill_linear_nonzero(&mut model.merger.fc2, &mut s, 0.8);
    }

    pub(crate) fn init_davit_nonzero(model: &mut DaViTModel, seed: u64) {
        let mut s = seed;
        fill_conv2d_nonzero(&mut model.stem.conv, &mut s, 0.8);
        fill_layernorm_nonzero(&mut model.stem.norm, &mut s);
        for stage in &mut model.stages {
            if let Some(ref mut ds) = stage.downsample {
                fill_layernorm_nonzero(&mut ds.norm, &mut s);
                fill_conv2d_nonzero(&mut ds.conv, &mut s, 0.8);
            }
            for (spatial, channel) in &mut stage.blocks {
                fill_conv2d_nonzero(&mut spatial.cpe1.proj, &mut s, 0.5);
                fill_layernorm_nonzero(&mut spatial.norm1, &mut s);
                fill_window_attn(&mut spatial.attn, &mut s);
                fill_conv2d_nonzero(&mut spatial.cpe2.proj, &mut s, 0.5);
                fill_layernorm_nonzero(&mut spatial.norm2, &mut s);
                fill_linear_nonzero(&mut spatial.mlp_fc1, &mut s, 0.8);
                fill_linear_nonzero(&mut spatial.mlp_fc2, &mut s, 0.8);

                fill_conv2d_nonzero(&mut channel.cpe1.proj, &mut s, 0.5);
                fill_layernorm_nonzero(&mut channel.norm1, &mut s);
                fill_channel_attn(&mut channel.attn, &mut s);
                fill_conv2d_nonzero(&mut channel.cpe2.proj, &mut s, 0.5);
                fill_layernorm_nonzero(&mut channel.norm2, &mut s);
                fill_linear_nonzero(&mut channel.mlp_fc1, &mut s, 0.8);
                fill_linear_nonzero(&mut channel.mlp_fc2, &mut s, 0.8);
            }
        }
        fill_layernorm_nonzero(&mut model.head.norm, &mut s);
        fill_linear_nonzero(&mut model.head.fc, &mut s, 0.8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DaViTConfig;
    use test_utils::{init_davit_nonzero, make_test_image};

    fn tiny_test_config() -> DaViTConfig {
        DaViTConfig {
            image_size: 224,
            in_channels: 3,
            embed_dims: [8, 16, 32, 64],
            num_heads: [2, 2, 4, 8],
            depths: [1, 1, 1, 1],
            window_size: 7,
            mlp_ratio: 2.0,
            num_classes: 10,
            layer_norm_eps: 1e-5,
        }
    }

    #[test]
    fn test_sparse_davit_nonzero_full_sparsity_matches_dense() {
        let config = tiny_test_config();

        let mut model_dense = DaViTModel::new(config.clone());
        init_davit_nonzero(&mut model_dense, 1313);

        let mut model_sparse = DaViTModel::new(config.clone());
        init_davit_nonzero(&mut model_sparse, 1313);

        let input = make_test_image(3 * 224 * 224, 53);
        let dense_out = model_dense.forward(&input);
        assert!(dense_out.iter().any(|&v| v.abs() > 1e-3));

        let predictors =
            SparseDaViTModel::build_predictors(&config, 8, 1.0, 1.0, 42).with_calibrated(true);
        let sparse_model = SparseDaViTModel::new(model_sparse, predictors);
        let sparse_out = sparse_model.forward(&input);

        assert_eq!(dense_out.len(), sparse_out.len());
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                "logit[{i}]: dense={}, sparse={}",
                dense_out[i],
                sparse_out[i],
            );
        }
    }

    #[test]
    fn test_packed_sparse_window_and_channel_attention_full_keep_match_dense() {
        let config = tiny_test_config();
        let mut model = DaViTModel::new(config);
        init_davit_nonzero(&mut model, 1414);

        // Stage 2: dim=32, num_heads=4, 14x14 spatial (4 windows of 7x7)
        let (ref spatial, ref channel) = model.stages[2].blocks[0];
        let input = make_test_image(14 * 14 * 32, 59);
        let all_heads = vec![0, 1, 2, 3];

        let dense_win = spatial.attn.forward(&input, 14, 14);
        let packed_win = forward_sparse_window_attention(&spatial.attn, &input, 14, 14, &all_heads);
        for i in 0..dense_win.len() {
            assert!(
                (dense_win[i] - packed_win[i]).abs() < 1e-4,
                "win idx {i}: dense={}, packed={}",
                dense_win[i],
                packed_win[i]
            );
        }

        let dense_ch = channel.attn.forward(&input, 14 * 14);
        let packed_ch = forward_sparse_channel_attention(&channel.attn, &input, 14 * 14, &all_heads);
        for i in 0..dense_ch.len() {
            assert!(
                (dense_ch[i] - packed_ch[i]).abs() < 1e-4,
                "ch idx {i}: dense={}, packed={}",
                dense_ch[i],
                packed_ch[i]
            );
        }
    }

    #[test]
    fn test_sparse_davit_calibrated_pruning_runs() {
        let config = tiny_test_config();
        let predictors =
            SparseDaViTModel::build_predictors(&config, 8, 0.5, 0.5, 42).with_calibrated(true);
        let mut model = DaViTModel::new(config);
        init_davit_nonzero(&mut model, 1515);
        let sparse_model = SparseDaViTModel::new(model, predictors);

        let input = make_test_image(3 * 224 * 224, 61);
        let logits = sparse_model.forward(&input);
        assert_eq!(logits.len(), 10);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_sparse_davit_predictor_counts() {
        let config = tiny_test_config();
        let total_predictors: usize = config.depths.iter().sum::<usize>() * 2;
        let predictors = SparseDaViTModel::build_predictors(&config, 4, 0.5, 0.5, 42);

        assert_eq!(predictors.mlp_predictors.len(), total_predictors);
        assert_eq!(predictors.head_predictors.len(), total_predictors);
    }
}
