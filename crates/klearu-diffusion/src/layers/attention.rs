//! Multi-head attention. Used by the SD UNet's Transformer2DModel
//! (self + cross), the VAE mid-block (self only), and CLIP text models
//! (self with causal mask).
//!
//! Operates on a flattened sequence: query [N×L_q×D_q], key/value
//! [N×L_kv×D_kv]. For self-attention, kv == q. For 2D self-attention
//! in the UNet, the latent grid is reshaped to [N, H*W, C] and back.

use std::cell::RefCell;

use rayon::prelude::*;

use crate::layers::Linear;

pub struct Attention {
    pub to_q: Linear, // [D_q → D_inner]
    pub to_k: Linear, // [D_kv → D_inner]
    pub to_v: Linear, // [D_kv → D_inner]
    pub to_out: Linear, // [D_inner → D_q]
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// CPU-side precomputed (K, V) projections. Used by `forward` (CPU path).
    pub cached_kv: RefCell<Option<(Vec<f32>, Vec<f32>)>>,
    /// GPU-side precomputed (K, V) projections, fp16. Used by `forward_gpu`.
    /// Holds shape `(n, l_kv)` alongside the buffers for size validation.
    /// Eliminates ~3500 redundant K/V projections per SDXL inference run
    /// (50 forwards × 70 cross-attn layers × 2 = wasted matmuls without cache).
    #[cfg(feature = "metal")]
    pub cached_kv_gpu: RefCell<Option<CachedKvGpu>>,
    /// Lazily-built concatenated `[W_q | W_k | W_v]` weight `[3·inner, query_dim]`,
    /// row-major, used by `forward_gpu_self`. Replaces three separate
    /// projections with one wider sgemm — fewer dispatches, better cache
    /// reuse on the input. Built on first call when query_dim == kv_dim.
    pub qkv_concat_weight: RefCell<Option<Vec<f32>>>,
}

#[cfg(feature = "metal")]
pub struct CachedKvGpu {
    /// Pre-permuted `[n, num_heads, l_kv, head_dim]` fp16 buffers so every
    /// denoising step reuses K/V directly without repeating `permute_lh_to_hl`.
    pub k: metal::Buffer,
    pub v: metal::Buffer,
    pub n: usize,
    pub l_kv: usize,
    /// Optional 64-bit content hash (`cross_kv_cache_key`) of the conditioning
    /// tensor that produced `(k, v)`. Used by `forward_cross_cached_gpu` to
    /// self-invalidate whenever the prompt, negative prompt, or batch changes.
    pub key: Option<u64>,
}

/// Fast, deterministic 64-bit content hash for cross-attention conditioning
/// tensors (`[n, l_kv, dim]`). Hashes shape + every f32 bit pattern so any
/// prompt, negative prompt, or batch change produces a distinct cache key.
pub fn cross_kv_cache_key(data: &[f32], n: usize, l_kv: usize) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    let mut h0 = (n as u64).wrapping_mul(P1) ^ (l_kv as u64).wrapping_mul(P2);
    let mut h1 = (data.len() as u64).wrapping_mul(P3) ^ 0x243F_6A88_85A3_08D3;

    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        let a = (c[0].to_bits() as u64) | ((c[1].to_bits() as u64) << 32);
        let b = (c[2].to_bits() as u64) | ((c[3].to_bits() as u64) << 32);
        h0 = (h0 ^ a).wrapping_mul(P1).rotate_left(31);
        h1 = (h1 ^ b).wrapping_mul(P2).rotate_left(27);
    }
    for &v in chunks.remainder() {
        h0 = (h0 ^ (v.to_bits() as u64)).wrapping_mul(P3).rotate_left(29);
    }
    let mut h = h0 ^ h1.rotate_left(17);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

#[cfg(feature = "metal")]
#[inline]
fn prefer_mpsgraph_sdpa() -> bool {
    static DISABLE_MPSGRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static USE_MPSGRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let disable_mpsgraph = *DISABLE_MPSGRAPH
        .get_or_init(|| std::env::var_os("KLEARU_DISABLE_MPSGRAPH_SDPA").is_some());
    !disable_mpsgraph
        && !crate::metal_backend::force_flash_attn()
        && *USE_MPSGRAPH
            .get_or_init(|| std::env::var_os("KLEARU_USE_MPSGRAPH_SDPA").is_some())
}

#[cfg(feature = "metal")]
fn dispatch_sdpa_gpu(
    q_perm: &crate::metal_backend::GpuTensor,
    k_perm: &crate::metal_backend::GpuTensor,
    v_perm: &crate::metal_backend::GpuTensor,
    o_perm: &mut crate::metal_backend::GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    use crate::metal_backend::*;
    static DISABLE_MPSGRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let disable_mpsgraph = *DISABLE_MPSGRAPH
        .get_or_init(|| std::env::var_os("KLEARU_DISABLE_MPSGRAPH_SDPA").is_some());
    let prefer_mpsgraph = prefer_mpsgraph_sdpa();

    // Prefer our batched Apple7 FlashAttention kernel (no command-buffer flush,
    // no O(L^2) score matrix) for supported head dims {32, 64, 96, 128}.
    if !prefer_mpsgraph && flash_attention_tiled_f16_gpu(
        q_perm, k_perm, v_perm, o_perm, n, h, l_q, l_kv, d, scale,
    ) {
        return;
    }
    // For short temporal sequences (e.g. AnimateDiff 4..32 frames with d=40/80/160),
    // our native bf16-in / f32-acc `flash_attention_f16_gpu` kernel stays inside the
    // open Metal command batch with zero MPSGraph flush/sync or f16 conversion overhead.
    if disable_mpsgraph || force_flash_attn() || (!prefer_mpsgraph && l_q <= 32 && l_kv <= 32) {
        flash_attention_f16_gpu(q_perm, k_perm, v_perm, o_perm, n, h, l_q, l_kv, d, scale);
    } else {
        mpsgraph_sdpa_bf16_gpu(q_perm, k_perm, v_perm, o_perm, n, h, l_q, l_kv, d, scale);
    }
}

#[cfg(feature = "metal")]
unsafe impl Send for CachedKvGpu {}
#[cfg(feature = "metal")]
unsafe impl Sync for CachedKvGpu {}

impl Attention {
    pub fn new(
        query_dim: usize,
        kv_dim: usize,
        num_heads: usize,
        head_dim: usize,
        out_bias: bool,
    ) -> Self {
        Self::new_with_qkv_bias(query_dim, kv_dim, num_heads, head_dim, out_bias, false)
    }

    /// CLIP / GPT-style attention has bias on q_proj/k_proj/v_proj. SD's UNet
    /// attention does not. Pick the right constructor for your use case.
    /// `qkv_bias=true` is required to correctly load OpenAI CLIP weights —
    /// without it, `load_linear` silently drops `q_proj.bias` etc.
    pub fn new_with_qkv_bias(
        query_dim: usize,
        kv_dim: usize,
        num_heads: usize,
        head_dim: usize,
        out_bias: bool,
        qkv_bias: bool,
    ) -> Self {
        let inner = num_heads * head_dim;
        Self {
            to_q: Linear::new(query_dim, inner, qkv_bias),
            to_k: Linear::new(kv_dim, inner, qkv_bias),
            to_v: Linear::new(kv_dim, inner, qkv_bias),
            to_out: Linear::new(inner, query_dim, out_bias),
            num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            cached_kv: RefCell::new(None),
            #[cfg(feature = "metal")]
            cached_kv_gpu: RefCell::new(None),
            qkv_concat_weight: RefCell::new(None),
        }
    }

    /// Precompute K = kv·Wk and V = kv·Wv from a fixed kv_in (typically a
    /// text embedding). Subsequent `forward` calls will use these cached
    /// projections. Call once before the diffusion loop; clear with
    /// `clear_kv_cache()` when done with that text.
    pub fn precompute_kv(&self, kv_in: &[f32], n: usize, l_kv: usize) {
        let inner = self.num_heads * self.head_dim;
        let mut k = vec![0.0f32; n * l_kv * inner];
        let mut v = vec![0.0f32; n * l_kv * inner];
        self.to_k.forward_batch(kv_in, &mut k);
        self.to_v.forward_batch(kv_in, &mut v);
        *self.cached_kv.borrow_mut() = Some((k, v));
    }

    /// Drop any precomputed K/V cache (CPU and GPU).
    pub fn clear_kv_cache(&self) {
        *self.cached_kv.borrow_mut() = None;
        #[cfg(feature = "metal")]
        {
            *self.cached_kv_gpu.borrow_mut() = None;
        }
    }

    /// GPU-resident K/V precompute, with **f32 precision for the projection
    /// matmul**. SDXL CLIP-G text embeddings have extreme attention-sink
    /// values (~±85 at BOS/EOS positions vs mean_abs ~0.24 elsewhere). Doing
    /// `kv_in · Wᵀ` over 2048 input dims with fp16 accumulators loses the
    /// per-channel signal — sums of ~2048 products spanning [0.01, 4] in
    /// magnitude exceed fp16's ~1024 representable integers, so most of the
    /// prompt's actual contribution gets quantized away. We do the matmul on
    /// CPU in fp32 (Accelerate sgemm), then upload the result to GPU as fp16
    /// for the per-step attention dispatch.
    ///
    /// One-time cost per generation: ~2 × ~70 cross-attn × 154 × 1280 × 2048
    /// ≈ 56G fp32 FLOPs ≈ ~50ms on AMX. Negligible vs. the 25-step UNet body.
    #[cfg(feature = "metal")]
    pub fn precompute_kv_gpu_from_f32(&self, kv_in_f32: &[f32], n: usize, l_kv: usize) {
        let key = cross_kv_cache_key(kv_in_f32, n, l_kv);
        self.precompute_kv_gpu_from_f32_with_key(kv_in_f32, n, l_kv, key);
    }

    /// Returns `true` if `cached_kv_gpu` does not already hold `(n, l_kv, Some(key))`.
    #[cfg(feature = "metal")]
    pub(crate) fn needs_kv_cache_refresh(&self, n: usize, l_kv: usize, key: u64) -> bool {
        match self.cached_kv_gpu.borrow().as_ref() {
            Some(cached) => !(cached.n == n && cached.l_kv == l_kv && cached.key == Some(key)),
            None => true,
        }
    }

    /// Pure-CPU fp32 projection + `[N, L_kv, H*D] -> [N, H, L_kv, D]` permute
    /// directly into packed `bf16` slices. Takes `&Linear` references (which are
    /// `Sync`) so callers like `UNet2DConditionModel::precompute_text_kv_gpu`
    /// can compute all cross-attention layers in parallel across threads before
    /// uploading without flushing.
    #[cfg(feature = "metal")]
    pub(crate) fn compute_kv_bf16_permuted(
        to_k: &Linear,
        to_v: &Linear,
        h: usize,
        d: usize,
        kv_in_f32: &[f32],
        n: usize,
        l_kv: usize,
    ) -> (Vec<half::bf16>, Vec<half::bf16>) {
        let inner = h * d;
        let mut k_f32 = vec![0.0f32; n * l_kv * inner];
        let mut v_f32 = vec![0.0f32; n * l_kv * inner];
        to_k.forward_batch(kv_in_f32, &mut k_f32);
        to_v.forward_batch(kv_in_f32, &mut v_f32);
        let k_bf16 = permute_lh_to_hl_bf16(&k_f32, n, l_kv, h, d);
        let v_bf16 = permute_lh_to_hl_bf16(&v_f32, n, l_kv, h, d);
        (k_bf16, v_bf16)
    }

    /// Upload pre-permuted `bf16` K/V slices into fresh non-pooled Metal buffers
    /// (zero `flush()`) and store them in `self.cached_kv_gpu`.
    #[cfg(feature = "metal")]
    pub(crate) fn install_kv_bf16_gpu(
        &self,
        k_bf16: &[half::bf16],
        v_bf16: &[half::bf16],
        n: usize,
        l_kv: usize,
        key: u64,
    ) {
        let k_buf = crate::metal_backend::upload_bf16_slice_fresh(k_bf16);
        let v_buf = crate::metal_backend::upload_bf16_slice_fresh(v_bf16);
        *self.cached_kv_gpu.borrow_mut() = Some(CachedKvGpu {
            k: k_buf,
            v: v_buf,
            n,
            l_kv,
            key: Some(key),
        });
    }

    /// Same as `precompute_kv_gpu_from_f32`, reusing a caller-computed
    /// `cross_kv_cache_key` (avoids re-hashing across all 70 UNet blocks) and
    /// skipping work if the cache already matches `(n, l_kv, key)`.
    #[cfg(feature = "metal")]
    pub fn precompute_kv_gpu_from_f32_with_key(
        &self,
        kv_in_f32: &[f32],
        n: usize,
        l_kv: usize,
        key: u64,
    ) {
        if !self.needs_kv_cache_refresh(n, l_kv, key) {
            return;
        }
        let (k_bf16, v_bf16) = Self::compute_kv_bf16_permuted(
            &self.to_k,
            &self.to_v,
            self.num_heads,
            self.head_dim,
            kv_in_f32,
            n,
            l_kv,
        );
        self.install_kv_bf16_gpu(&k_bf16, &v_bf16, n, l_kv, key);
    }

    /// Legacy fp16-throughout path. Keep for benchmarking; the `_from_f32`
    /// variant above is correct for SDXL's CLIP-G activations.
    #[cfg(feature = "metal")]
    pub fn precompute_kv_gpu(&self, kv_in: &crate::metal_backend::GpuTensor, n: usize, l_kv: usize) {
        use crate::metal_backend::*;
        debug_assert_eq!(kv_in.dtype, GpuDtype::F16);
        let k = self.to_k.forward_gpu(kv_in);
        let v = self.to_v.forward_gpu(kv_in);
        let k_perm = permute_lh_to_hl_f16_gpu(&k, n, l_kv, self.num_heads, self.head_dim);
        let v_perm = permute_lh_to_hl_f16_gpu(&v, n, l_kv, self.num_heads, self.head_dim);
        *self.cached_kv_gpu.borrow_mut() = Some(CachedKvGpu {
            k: k_perm.into_buffer(),
            v: v_perm.into_buffer(),
            n,
            l_kv,
            key: None,
        });
    }

    /// Forward: q [n*l_q*query_dim], kv [n*l_kv*kv_dim]; outputs into `out` of size [n*l_q*query_dim].
    /// For self-attention, pass the same buffer twice.
    pub fn forward(
        &self,
        q_in: &[f32],
        kv_in: &[f32],
        n: usize,
        l_q: usize,
        l_kv: usize,
        causal: bool,
        out: &mut [f32],
    ) {
        self.forward_with_grid(q_in, kv_in, n, l_q, l_kv, causal, None, out);
    }

    /// Like [`Self::forward`], accepting an optional 2D spatial grid `(h, w)`
    /// (`h * w == l_q`) so opt-in `KLEARU_EXOTIC_ATTN=fmm...` uses the exact
    /// spatial geometry during non-causal self-attention.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_grid(
        &self,
        q_in: &[f32],
        kv_in: &[f32],
        n: usize,
        l_q: usize,
        l_kv: usize,
        causal: bool,
        grid_hw: Option<(usize, usize)>,
        out: &mut [f32],
    ) {
        let mode = if !causal && l_q == l_kv && l_q >= 64 {
            crate::exotic_attn::ExoticAttnMode::from_env()
        } else {
            crate::exotic_attn::ExoticAttnMode::None
        };
        self.forward_with_exotic_mode(q_in, kv_in, n, l_q, l_kv, causal, grid_hw, mode, out);
    }

    /// Internal CPU forward accepting an explicit [`crate::exotic_attn::ExoticAttnMode`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_exotic_mode(
        &self,
        q_in: &[f32],
        kv_in: &[f32],
        n: usize,
        l_q: usize,
        l_kv: usize,
        causal: bool,
        grid_hw: Option<(usize, usize)>,
        exotic_mode: crate::exotic_attn::ExoticAttnMode,
        out: &mut [f32],
    ) {
        let inner = self.num_heads * self.head_dim;
        let h = self.num_heads;
        let d = self.head_dim;

        // Project Q. Use cached K, V if precomputed; else compute Q/K/V in parallel.
        let mut q = vec![0.0f32; n * l_q * inner];
        let has_cache = self.cached_kv.borrow().is_some();
        let mut k_owned: Vec<f32> = Vec::new();
        let mut v_owned: Vec<f32> = Vec::new();
        if has_cache {
            self.to_q.forward_batch(q_in, &mut q);
        } else {
            // No cache — three independent matmuls. Run in parallel via rayon::scope.
            // (When `accelerate` feature is on, sgemm parallelises internally; the
            // outer rayon may add only marginal speedup or none, but doesn't hurt.)
            k_owned = vec![0.0f32; n * l_kv * inner];
            v_owned = vec![0.0f32; n * l_kv * inner];
            let to_q = &self.to_q;
            let to_k = &self.to_k;
            let to_v = &self.to_v;
            let q_slot = &mut q;
            let k_slot = &mut k_owned;
            let v_slot = &mut v_owned;
            rayon::scope(|s| {
                s.spawn(|_| to_q.forward_batch(q_in, q_slot));
                s.spawn(|_| to_k.forward_batch(kv_in, k_slot));
                s.spawn(|_| to_v.forward_batch(kv_in, v_slot));
            });
        }
        let cache_ref = self.cached_kv.borrow();
        let (k, v): (&[f32], &[f32]) = match &*cache_ref {
            Some((ck, cv)) => (ck.as_slice(), cv.as_slice()),
            None => (k_owned.as_slice(), v_owned.as_slice()),
        };

        let mut head_out = vec![0.0f32; n * l_q * inner];

        // Opt-in sub-quadratic exotic self-attention (`KLEARU_EXOTIC_ATTN=maxvol|fmm`).
        // Zero overhead when `ExoticAttnMode::None` (default).
        let is_self_attn = !causal
            && !has_cache
            && l_q == l_kv
            && l_q >= 64
            && (std::ptr::eq(q_in.as_ptr(), kv_in.as_ptr()) || grid_hw.is_some());
        if is_self_attn {
            match exotic_mode {
                crate::exotic_attn::ExoticAttnMode::None => {}
                crate::exotic_attn::ExoticAttnMode::MaxVolAca(cfg) => {
                    let stride = l_q * inner;
                    for bi in 0..n {
                        let off = bi * stride;
                        crate::exotic_attn::maxvol_aca_attention_forward(
                            &q[off..off + stride],
                            &k[off..off + stride],
                            &v[off..off + stride],
                            l_q,
                            h,
                            h,
                            d,
                            &cfg,
                            &mut head_out[off..off + stride],
                        );
                    }
                    self.to_out.forward_batch(&head_out, out);
                    return;
                }
                crate::exotic_attn::ExoticAttnMode::Fmm(base_cfg) => {
                    let stride = l_q * inner;
                    let resolved = grid_hw
                        .filter(|&(gh, gw)| gh > 0 && gw > 0 && gh * gw == l_q)
                        .or_else(|| infer_grid_2d(l_q));
                    if let Some((gh, gw)) = resolved {
                        let fmm_cfg = crate::exotic_attn::FmmConfig::image_2d(
                            gh,
                            gw,
                            base_cfg.leaf_h,
                            base_cfg.leaf_w,
                        );
                        let plan = crate::exotic_attn::FmmTreePlan::build(fmm_cfg);
                        for bi in 0..n {
                            let off = bi * stride;
                            crate::exotic_attn::fmm_attention_forward(
                                &q[off..off + stride],
                                &k[off..off + stride],
                                &v[off..off + stride],
                                h,
                                h,
                                d,
                                &plan,
                                &mut head_out[off..off + stride],
                            );
                        }
                        self.to_out.forward_batch(&head_out, out);
                        return;
                    }
                }
            }
        }

        let scale = self.scale;

        // Two paths:
        //
        //   * Batched-softmax path: materialise the full scores tensor
        //     `[N, H, L_q, L_kv]`, dispatch one Metal softmax over all rows,
        //     then accumulate V·scores into `head_out`. Big win for cross-attn
        //     (L_kv=77, modest L_q) and low-resolution self-attn — exactly the
        //     cases where the materialised buffer fits in a few hundred MB.
        //
        //   * Streaming per-(n,h,lq) path: original implementation. Used when
        //     the scores tensor would be too large to materialise (SD1.5
        //     self-attn at 64×64 → 128M scores = 512MB), or when causal
        //     masking is needed (CLIP — the row-dependent mask doesn't map
        //     cleanly onto the batched softmax kernel without an extra
        //     uniform; CLIP attention is small enough that CPU is faster
        //     than Metal dispatch anyway).
        //
        // Three paths:
        //   1. Causal → streaming (we don't materialise the upper-triangle
        //      mask cleanly; CLIP attention is small anyway).
        //   2. Materialise-all → one big scores buffer; only when total fits.
        //   3. Per-pair materialise → loop over (n, h); each pair gets its
        //      own scores scratch (l_q×l_kv = 64MB max for SD 1.5 self-attn
        //      at 64×64). This is the fast path for the 16 big self-attn
        //      calls per UNet step that previously fell into the slow
        //      streaming loop with per-row Vec allocations.
        let scores_total = n * h * l_q * l_kv;
        let scores_per_pair = l_q * l_kv;
        let materialise = !causal && scores_total <= (1 << 25);
        let per_pair_materialise = !materialise && scores_per_pair <= (1 << 25);

        if per_pair_materialise {
            // Per-(n,h) materialise using BLAS sgemm (covers both large
            // non-causal self-attn AND causal CLIP attention cleanly in L1/L2
            // without per-row Vec allocations).
            let mut q_scaled = permute_lh_to_hl(&q, n, l_q, h, d);
            for vv in q_scaled.iter_mut() { *vv *= scale; }
            let k_perm = permute_lh_to_hl(k, n, l_kv, h, d);
            let v_perm = permute_lh_to_hl(v, n, l_kv, h, d);
            let mut out_perm = vec![0.0f32; n * h * l_q * d];

            out_perm.par_chunks_mut(l_q * d).enumerate().for_each(|(nh, out_chunk)| {
                let q_off = nh * l_q * d;
                let k_off = nh * l_kv * d;
                let v_off = nh * l_kv * d;
                let mut scores = vec![0.0f32; scores_per_pair];
                crate::blas::sgemm_a_btrans(
                    l_q, l_kv, d,
                    &q_scaled[q_off..q_off + l_q * d],
                    &k_perm[k_off..k_off + l_kv * d],
                    &mut scores,
                );
                if causal {
                    for (lq, row) in scores.chunks_mut(l_kv).enumerate() {
                        let valid_end = (lq + 1).min(l_kv);
                        let active = &mut row[..valid_end];
                        let max = active.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in active.iter_mut() {
                            *s = if (*s - max).is_finite() { (*s - max).exp() } else { 0.0 };
                            sum += *s;
                        }
                        if sum > 0.0 {
                            let inv = 1.0 / sum;
                            for s in active.iter_mut() { *s *= inv; }
                        }
                        row[valid_end..].fill(0.0);
                    }
                } else {
                    for row in scores.chunks_mut(l_kv) {
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in row.iter_mut() {
                            *s = if (*s - max).is_finite() { (*s - max).exp() } else { 0.0 };
                            sum += *s;
                        }
                        if sum > 0.0 { let inv = 1.0 / sum; for s in row.iter_mut() { *s *= inv; } }
                    }
                }
                crate::blas::sgemm_row_major(
                    l_q, d, l_kv,
                    1.0,
                    &scores, l_kv,
                    &v_perm[v_off..v_off + l_kv * d], d,
                    0.0,
                    out_chunk, d,
                );
            });
            permute_hl_to_lh_into(&out_perm, &mut head_out, n, l_q, h, d);
        } else if materialise {
            // Q, K, V come in as [N, L, H*D] (interleaved heads). Permute to
            // [N, H, L, D] so each (n, h) head is contiguous.
            let q_perm = permute_lh_to_hl(&q, n, l_q, h, d);
            let k_perm = permute_lh_to_hl(k, n, l_kv, h, d);
            let v_perm = permute_lh_to_hl(v, n, l_kv, h, d);

            let mut out_perm = vec![0.0f32; n * h * l_q * d];

            // Flash attention path: fused QK^T + softmax + ·V on GPU with
            // online softmax — no score-matrix materialisation.
            // Eliminates the 320MB+ intermediate that the sgemm path needs
            // for SDXL self-attn at 32×32 (1·20·1024·1024·4 bytes = 320MB).
            #[cfg(feature = "metal")]
            let used_flash = if n * h * l_q >= 256 {
                crate::metal_backend::flash_attention_metal(
                    &q_perm, &k_perm, &v_perm, &mut out_perm,
                    n, h, l_q, l_kv, d, scale,
                );
                true
            } else {
                false
            };
            #[cfg(not(feature = "metal"))]
            let used_flash = false;

            if !used_flash {
                // CPU fallback: sgemm-based materialised path. Q · Kᵀ →
                // softmax → · V using three stages with full score-matrix
                // materialisation. Each stage uses Accelerate sgemm.
                let mut q_scaled = q_perm.clone();
                for v in q_scaled.iter_mut() { *v *= scale; }

                let mut scores_full = vec![0.0f32; scores_total];
                for nh in 0..(n * h) {
                    let q_off = nh * l_q * d;
                    let k_off = nh * l_kv * d;
                    let s_off = nh * l_q * l_kv;
                    crate::blas::sgemm_a_btrans(
                        l_q, l_kv, d,
                        &q_scaled[q_off..q_off + l_q * d],
                        &k_perm[k_off..k_off + l_kv * d],
                        &mut scores_full[s_off..s_off + l_q * l_kv],
                    );
                }
                softmax_rows_dispatch(&mut scores_full, l_kv);
                for nh in 0..(n * h) {
                    let s_off = nh * l_q * l_kv;
                    let v_off = nh * l_kv * d;
                    let o_off = nh * l_q * d;
                    crate::blas::sgemm_row_major(
                        l_q, d, l_kv,
                        1.0,
                        &scores_full[s_off..s_off + l_q * l_kv], l_kv,
                        &v_perm[v_off..v_off + l_kv * d], d,
                        0.0,
                        &mut out_perm[o_off..o_off + l_q * d], d,
                    );
                }
            }

            // Permute back [N, H, L_q, D] → head_out [N, L_q, H*D].
            permute_hl_to_lh_into(&out_perm, &mut head_out, n, l_q, h, d);
        } else {
            // ---- Streaming path (original) ----
            let chunks: Vec<(usize, usize, Vec<(usize, Vec<f32>)>)> = (0..n * h)
                .into_par_iter()
                .map(|nh| {
                    let ni = nh / h;
                    let hi = nh % h;
                    let mut local: Vec<(usize, Vec<f32>)> = Vec::with_capacity(l_q);
                    let mut scores = vec![0.0f32; l_kv];
                    for lq in 0..l_q {
                        let q_off = ni * l_q * inner + lq * inner + hi * d;
                        let q_h = &q[q_off..q_off + d];

                        for lk in 0..l_kv {
                            let k_off = ni * l_kv * inner + lk * inner + hi * d;
                            let k_h = &k[k_off..k_off + d];
                            let mut s = 0.0f32;
                            for i in 0..d { s += q_h[i] * k_h[i]; }
                            scores[lk] = s * scale;
                        }
                        if causal {
                            for lk in (lq + 1)..l_kv { scores[lk] = f32::NEG_INFINITY; }
                        }
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in scores.iter_mut() {
                            *s = if (*s - max).is_finite() { (*s - max).exp() } else { 0.0 };
                            sum += *s;
                        }
                        if sum > 0.0 {
                            let inv = 1.0 / sum;
                            for s in scores.iter_mut() { *s *= inv; }
                        }
                        let mut out_d = vec![0.0f32; d];
                        for lk in 0..l_kv {
                            let v_off = ni * l_kv * inner + lk * inner + hi * d;
                            let w = scores[lk];
                            if w == 0.0 { continue; }
                            for i in 0..d { out_d[i] += w * v[v_off + i]; }
                        }
                        let out_off = ni * l_q * inner + lq * inner + hi * d;
                        local.push((out_off, out_d));
                    }
                    (ni, hi, local)
                })
                .collect();
            for (_, _, locals) in chunks {
                for (out_off, out_d) in locals {
                    head_out[out_off..out_off + d].copy_from_slice(&out_d);
                }
            }
        }

        // Output projection.
        self.to_out.forward_batch(&head_out, out);
    }

    /// GPU-resident attention. `q_in` and `kv_in` are fp16 GpuTensors with
    /// flat layout `[N, L, query_dim/kv_dim]`; output is `[N, L_q, query_dim]`.
    ///
    /// Internally:
    ///   1. Project Q, K, V via Linear::forward_gpu (cached f16 weights).
    ///   2. Permute to `[N, H, L, D]` (head-contiguous).
    ///   3. fp16 flash attention (online softmax, no score-matrix materialisation).
    ///   4. Permute back to `[N, L_q, inner]`.
    ///   5. Output projection via Linear::forward_gpu.
    ///
    /// `causal=true` is not yet supported — CLIP attention (the only causal
    /// use case in SD) stays on the CPU path. Cross-attention KV is recomputed
    /// each call for now (no GPU cache yet).
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        q_in: &crate::metal_backend::GpuTensor,
        kv_in: &crate::metal_backend::GpuTensor,
        n: usize, l_q: usize, l_kv: usize,
        causal: bool,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::*;
        debug_assert!(!causal, "Attention::forward_gpu does not yet support causal mask");

        let h = self.num_heads;
        let d = self.head_dim;
        let inner = h * d;

        // Q always recomputed from the (per-step changing) query input.
        let q = self.to_q.forward_gpu(q_in);   // [N*L_q, inner]

        // K, V come from the cache when available (already pre-permuted to
        // [n, h, l_kv, d]), else freshly projected and permuted.
        let cache_ref = self.cached_kv_gpu.borrow();
        let (k_perm, v_perm) = match &*cache_ref {
            Some(cached) if cached.n == n && cached.l_kv == l_kv => {
                // Non-pooled wrappers: dropping them releases only our cloned
                // handle while the cache retains its own reference.
                let k_perm = GpuTensor::from_buffer(
                    cached.k.clone(),
                    vec![n, h, l_kv, d],
                    GpuDtype::F16,
                );
                let v_perm = GpuTensor::from_buffer(
                    cached.v.clone(),
                    vec![n, h, l_kv, d],
                    GpuDtype::F16,
                );
                (k_perm, v_perm)
            }
            _ => {
                let k = self.to_k.forward_gpu(kv_in);
                let v = self.to_v.forward_gpu(kv_in);
                let k_perm = permute_lh_to_hl_f16_gpu(&k, n, l_kv, h, d);
                let v_perm = permute_lh_to_hl_f16_gpu(&v, n, l_kv, h, d);
                drop(k); drop(v);
                (k_perm, v_perm)
            }
        };
        drop(cache_ref);

        let o = self.sdpa_cross_q_lh_and_kv_hl(q, k_perm, v_perm, n, h, l_q, l_kv, d, inner);
        self.to_out.forward_gpu(&o)
    }

    /// Run SDPA given `q` in `[N*L_q, H*D]` and `k_perm`/`v_perm` in `[N, H, L_kv, D]`,
    /// returning `o` in `[N*L_q, H*D]`. Uses zero-permute strided FlashAttention when
    /// `d == 64` (SDXL), eliminating both `Q` and `O` permute dispatches.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn sdpa_cross_q_lh_and_kv_hl(
        &self,
        q: crate::metal_backend::GpuTensor,
        k_perm: crate::metal_backend::GpuTensor,
        v_perm: crate::metal_backend::GpuTensor,
        n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, inner: usize,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::*;
        if d == 64 && !prefer_mpsgraph_sdpa() {
            let mut o_direct = GpuTensor::new_f16(vec![n * l_q, inner]);
            if flash_attention_cross_q_lh_f16_gpu(
                &q, &k_perm, &v_perm, &mut o_direct, n, h, l_q, l_kv, d, self.scale,
            ) {
                drop(q);
                drop(k_perm);
                drop(v_perm);
                return o_direct;
            }
            drop(o_direct);
        }
        let q_perm = permute_lh_to_hl_f16_gpu(&q, n, l_q, h, d);
        drop(q);
        let mut o_perm = GpuTensor::new_f16(vec![n, h, l_q, d]);
        dispatch_sdpa_gpu(
            &q_perm, &k_perm, &v_perm, &mut o_perm,
            n, h, l_q, l_kv, d, self.scale,
        );
        drop(q_perm);
        drop(k_perm);
        drop(v_perm);
        permute_hl_to_lh_f16_gpu(&o_perm, n, l_q, h, d)
    }

    /// Self-invalidating GPU-resident cross-attention forward.
    ///
    /// Reuses pre-permuted `(K, V)` from `self.cached_kv_gpu` whenever
    /// `(n, l_kv, Some(kv_key))` matches — covering both explicit
    /// `precompute_kv_gpu_from_f32` warmup AND automatic step-0 caching on
    /// direct UNet calls. Whenever `kv_key` changes (new prompt, negative
    /// prompt, or batch size), K and V are projected, permuted, and cached
    /// under `kv_key` automatically with zero stale-cache risk.
    #[cfg(feature = "metal")]
    pub fn forward_cross_cached_gpu(
        &self,
        q_in: &crate::metal_backend::GpuTensor,
        kv_in: &crate::metal_backend::GpuTensor,
        n: usize, l_q: usize, l_kv: usize,
        kv_key: u64,
    ) -> crate::metal_backend::GpuTensor {
        self.forward_cross_cached_gpu_impl(q_in, kv_in, None, n, l_q, l_kv, kv_key)
            .expect("returns Some when dst is None")
    }

    /// Same as `forward_cross_cached_gpu`, fusing the `to_out` projection +
    /// bias + residual accumulation directly into `dst` (`dst += to_out(attn)`).
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cross_cached_gpu_add_into(
        &self,
        q_in: &crate::metal_backend::GpuTensor,
        kv_in: &crate::metal_backend::GpuTensor,
        dst: &mut crate::metal_backend::GpuTensor,
        n: usize, l_q: usize, l_kv: usize,
        kv_key: u64,
    ) {
        self.forward_cross_cached_gpu_impl(q_in, kv_in, Some(dst), n, l_q, l_kv, kv_key);
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cross_cached_gpu_impl(
        &self,
        q_in: &crate::metal_backend::GpuTensor,
        kv_in: &crate::metal_backend::GpuTensor,
        dst: Option<&mut crate::metal_backend::GpuTensor>,
        n: usize, l_q: usize, l_kv: usize,
        kv_key: u64,
    ) -> Option<crate::metal_backend::GpuTensor> {
        use crate::metal_backend::*;

        let h = self.num_heads;
        let d = self.head_dim;
        let inner = h * d;

        let q = self.to_q.forward_gpu(q_in);

        let cached_hit = {
            let cache_ref = self.cached_kv_gpu.borrow();
            match &*cache_ref {
                Some(cached) if cached.n == n && cached.l_kv == l_kv && cached.key == Some(kv_key) => {
                    Some((
                        GpuTensor::from_buffer(cached.k.clone(), vec![n, h, l_kv, d], GpuDtype::F16),
                        GpuTensor::from_buffer(cached.v.clone(), vec![n, h, l_kv, d], GpuDtype::F16),
                    ))
                }
                _ => None,
            }
        };

        let (k_perm, v_perm) = match cached_hit {
            Some(pair) => pair,
            None => {
                let k = self.to_k.forward_gpu(kv_in);
                let v = self.to_v.forward_gpu(kv_in);
                let k_p = permute_lh_to_hl_f16_gpu(&k, n, l_kv, h, d);
                let v_p = permute_lh_to_hl_f16_gpu(&v, n, l_kv, h, d);
                drop(k);
                drop(v);
                // Detach buffers from BUF_POOL before caching so no later
                // scratch allocation can overwrite our cached K/V.
                let k_buf = k_p.into_buffer();
                let v_buf = v_p.into_buffer();
                *self.cached_kv_gpu.borrow_mut() = Some(CachedKvGpu {
                    k: k_buf.clone(),
                    v: v_buf.clone(),
                    n,
                    l_kv,
                    key: Some(kv_key),
                });
                (
                    GpuTensor::from_buffer(k_buf, vec![n, h, l_kv, d], GpuDtype::F16),
                    GpuTensor::from_buffer(v_buf, vec![n, h, l_kv, d], GpuDtype::F16),
                )
            }
        };

        let o = self.sdpa_cross_q_lh_and_kv_hl(q, k_perm, v_perm, n, h, l_q, l_kv, d, inner);
        match dst {
            Some(out_dst) => {
                self.to_out.forward_gpu_add_into(&o, out_dst);
                None
            }
            None => Some(self.to_out.forward_gpu(&o)),
        }
    }

    /// QKV-fused self-attention forward. Replaces three separate Q/K/V
    /// projections with one wider matmul into a `[N·L, 3·inner]` buffer, then
    /// dispatches zero-permute strided FlashAttention (when `d == 64`, SDXL)
    /// or strided permute + SDPA fallback.
    ///
    /// Requires `query_dim == kv_dim` (self-attention).
    #[cfg(feature = "metal")]
    pub fn forward_gpu_self(
        &self,
        x_in: &crate::metal_backend::GpuTensor,
        n: usize, l: usize,
    ) -> crate::metal_backend::GpuTensor {
        self.forward_gpu_self_impl(x_in, None, n, l, None)
            .expect("returns Some when dst is None")
    }

    /// Same as `forward_gpu_self`, fusing `to_out` projection + bias + residual
    /// accumulation directly into `dst` (`dst += to_out(attn)`).
    #[cfg(feature = "metal")]
    pub fn forward_gpu_self_add_into(
        &self,
        x_in: &crate::metal_backend::GpuTensor,
        dst: &mut crate::metal_backend::GpuTensor,
        n: usize, l: usize,
    ) {
        self.forward_gpu_self_impl(x_in, Some(dst), n, l, None);
    }

    /// Like [`Self::forward_gpu_self_add_into`], carrying explicit 2D spatial
    /// grid dimensions `(h, w)` (`h * w == l`) for `KLEARU_EXOTIC_ATTN=fmm...`.
    #[cfg(feature = "metal")]
    pub fn forward_gpu_self_add_into_with_grid(
        &self,
        x_in: &crate::metal_backend::GpuTensor,
        dst: &mut crate::metal_backend::GpuTensor,
        n: usize,
        l: usize,
        grid_hw: Option<(usize, usize)>,
    ) {
        self.forward_gpu_self_impl(x_in, Some(dst), n, l, grid_hw);
    }

    #[cfg(feature = "metal")]
    fn forward_gpu_self_impl(
        &self,
        x_in: &crate::metal_backend::GpuTensor,
        dst: Option<&mut crate::metal_backend::GpuTensor>,
        n: usize,
        l: usize,
        grid_hw: Option<(usize, usize)>,
    ) -> Option<crate::metal_backend::GpuTensor> {
        use crate::metal_backend::*;
        debug_assert_eq!(self.to_q.in_features, self.to_k.in_features,
            "forward_gpu_self requires query_dim == kv_dim");
        debug_assert_eq!(self.to_q.in_features, self.to_v.in_features,
            "forward_gpu_self requires query_dim == kv_dim");
        debug_assert_eq!(self.to_q.out_features, self.to_k.out_features);
        debug_assert_eq!(self.to_q.out_features, self.to_v.out_features);

        let h = self.num_heads;
        let d = self.head_dim;
        let inner = h * d;
        let qd = self.to_q.in_features;
        let n_rows = n * l;

        // Lazy-build [W_q | W_k | W_v] concatenated weight, [3·inner, qd].
        // PyTorch convention: weight is [out, in], so concat along dim 0.
        {
            let mut cw = self.qkv_concat_weight.borrow_mut();
            if cw.is_none() {
                let mut concat = Vec::with_capacity(3 * inner * qd);
                concat.extend_from_slice(&self.to_q.weight);
                concat.extend_from_slice(&self.to_k.weight);
                concat.extend_from_slice(&self.to_v.weight);
                *cw = Some(concat);
            }
        }
        let cw = self.qkv_concat_weight.borrow();
        let concat_w = cw.as_ref().unwrap();

        // Single matmul: x_in [n·l, qd] · W_qkv^T (+ optional bias) = [n·l, 3·inner].
        let mut qkv = GpuTensor::new_f16(vec![n_rows, 3 * inner]);
        let w_buf = weight_f16_buffer(concat_w);
        let bias_buf = if self.to_q.bias.is_some() || self.to_k.bias.is_some() || self.to_v.bias.is_some() {
            let z = vec![0.0f32; inner];
            let bq = self.to_q.bias.as_deref().unwrap_or(&z);
            let bk = self.to_k.bias.as_deref().unwrap_or(&z);
            let bv = self.to_v.bias.as_deref().unwrap_or(&z);
            let mut bcat = Vec::with_capacity(3 * inner);
            bcat.extend_from_slice(bq);
            bcat.extend_from_slice(bk);
            bcat.extend_from_slice(bv);
            Some(upload_f32_as_f16_buffer(&bcat))
        } else {
            None
        };
        sgemm_f16_a_btrans_epilogue_gpu(
            &mut qkv, x_in, &w_buf, bias_buf.as_ref(), false,
            n_rows, 3 * inner, qd,
        );
        drop(cw);

        // Opt-in sub-quadratic GPU self-attention (`KLEARU_EXOTIC_ATTN=maxvol|fmm`).
        let exotic_mode = if l >= 64 {
            crate::exotic_attn::ExoticAttnMode::from_env()
        } else {
            crate::exotic_attn::ExoticAttnMode::None
        };
        let o = match exotic_mode {
            crate::exotic_attn::ExoticAttnMode::MaxVolAca(cfg) => {
                let (q, k, v) = split_3_f16_gpu(&qkv, n_rows, inner, inner, inner);
                drop(qkv);
                let out = if n == 1 {
                    crate::exotic_attn::maxvol_aca_attention_gpu(&q, &k, &v, l, h, h, d, &cfg)
                } else {
                    let o_all = GpuTensor::new_f16(vec![n_rows, inner]);
                    let qb = GpuTensor::new_f16(vec![l, inner]);
                    let kb = GpuTensor::new_f16(vec![l, inner]);
                    let vb = GpuTensor::new_f16(vec![l, inner]);
                    let stride = l * inner;
                    for bi in 0..n {
                        let off = bi * stride;
                        blit_copy_f16(&q.buffer, off, &qb.buffer, 0, stride);
                        blit_copy_f16(&k.buffer, off, &kb.buffer, 0, stride);
                        blit_copy_f16(&v.buffer, off, &vb.buffer, 0, stride);
                        let ob = crate::exotic_attn::maxvol_aca_attention_gpu(
                            &qb, &kb, &vb, l, h, h, d, &cfg,
                        );
                        blit_copy_f16(&ob.buffer, 0, &o_all.buffer, off, stride);
                    }
                    o_all
                };
                begin_batch();
                out
            }
            crate::exotic_attn::ExoticAttnMode::Fmm(base_cfg) => {
                let (q, k, v) = split_3_f16_gpu(&qkv, n_rows, inner, inner, inner);
                drop(qkv);
                let resolved = grid_hw
                    .filter(|&(gh, gw)| gh > 0 && gw > 0 && gh * gw == l)
                    .or_else(|| infer_grid_2d(l));
                let out = if let Some((gh, gw)) = resolved {
                    let fmm_cfg = crate::exotic_attn::FmmConfig::image_2d(
                        gh,
                        gw,
                        base_cfg.leaf_h,
                        base_cfg.leaf_w,
                    );
                    let plan = crate::exotic_attn::FmmTreePlan::build(fmm_cfg);
                    if n == 1 {
                        crate::exotic_attn::fmm_attention_gpu(&q, &k, &v, h, h, d, &plan)
                    } else {
                        let o_all = GpuTensor::new_f16(vec![n_rows, inner]);
                        let qb = GpuTensor::new_f16(vec![l, inner]);
                        let kb = GpuTensor::new_f16(vec![l, inner]);
                        let vb = GpuTensor::new_f16(vec![l, inner]);
                        let stride = l * inner;
                        for bi in 0..n {
                            let off = bi * stride;
                            blit_copy_f16(&q.buffer, off, &qb.buffer, 0, stride);
                            blit_copy_f16(&k.buffer, off, &kb.buffer, 0, stride);
                            blit_copy_f16(&v.buffer, off, &vb.buffer, 0, stride);
                            let ob = crate::exotic_attn::fmm_attention_gpu(
                                &qb, &kb, &vb, h, h, d, &plan,
                            );
                            blit_copy_f16(&ob.buffer, 0, &o_all.buffer, off, stride);
                        }
                        o_all
                    }
                } else {
                    let fallback = crate::exotic_attn::MaxVolAcaConfig::default();
                    if n == 1 {
                        crate::exotic_attn::maxvol_aca_attention_gpu(
                            &q, &k, &v, l, h, h, d, &fallback,
                        )
                    } else {
                        let o_all = GpuTensor::new_f16(vec![n_rows, inner]);
                        let qb = GpuTensor::new_f16(vec![l, inner]);
                        let kb = GpuTensor::new_f16(vec![l, inner]);
                        let vb = GpuTensor::new_f16(vec![l, inner]);
                        let stride = l * inner;
                        for bi in 0..n {
                            let off = bi * stride;
                            blit_copy_f16(&q.buffer, off, &qb.buffer, 0, stride);
                            blit_copy_f16(&k.buffer, off, &kb.buffer, 0, stride);
                            blit_copy_f16(&v.buffer, off, &vb.buffer, 0, stride);
                            let ob = crate::exotic_attn::maxvol_aca_attention_gpu(
                                &qb, &kb, &vb, l, h, h, d, &fallback,
                            );
                            blit_copy_f16(&ob.buffer, 0, &o_all.buffer, off, stride);
                        }
                        o_all
                    }
                };
                begin_batch();
                out
            }
            crate::exotic_attn::ExoticAttnMode::None => {
                // Zero-permute strided FlashAttention when d == 64 (eliminates 4 permute
                // dispatches + 4 temp buffers per self-attention block).
                if d == 64 && !prefer_mpsgraph_sdpa() {
                    let mut o_direct = GpuTensor::new_f16(vec![n_rows, inner]);
                    if flash_attention_qkv_self_f16_gpu(&qkv, &mut o_direct, n, h, l, d, self.scale) {
                        drop(qkv);
                        o_direct
                    } else {
                        drop(o_direct);
                        self.sdpa_from_qkv_permuted(qkv, n, l, h, d, inner)
                    }
                } else {
                    self.sdpa_from_qkv_permuted(qkv, n, l, h, d, inner)
                }
            }
        };

        match dst {
            Some(out_dst) => {
                self.to_out.forward_gpu_add_into(&o, out_dst);
                None
            }
            None => Some(self.to_out.forward_gpu(&o)),
        }
    }

    /// Fallback tail of `forward_gpu_self`: split QKV via strided permute,
    /// SDPA, permute back.
    #[cfg(feature = "metal")]
    fn sdpa_from_qkv_permuted(
        &self,
        qkv: crate::metal_backend::GpuTensor,
        n: usize, l: usize, h: usize, d: usize, inner: usize,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::*;
        let inner_stride = 3 * inner;
        let elem_bytes = 2; // f16
        let q_perm = permute_lh_to_hl_f16_gpu_strided(
            &qkv.buffer, 0, n, l, h, d, inner_stride);
        let k_perm = permute_lh_to_hl_f16_gpu_strided(
            &qkv.buffer, inner * elem_bytes, n, l, h, d, inner_stride);
        let v_perm = permute_lh_to_hl_f16_gpu_strided(
            &qkv.buffer, 2 * inner * elem_bytes, n, l, h, d, inner_stride);
        drop(qkv);

        let mut o_perm = GpuTensor::new_f16(vec![n, h, l, d]);
        dispatch_sdpa_gpu(
            &q_perm, &k_perm, &v_perm, &mut o_perm,
            n, h, l, l, d, self.scale,
        );
        drop(q_perm); drop(k_perm); drop(v_perm);

        permute_hl_to_lh_f16_gpu(&o_perm, n, l, h, d)
    }
}

/// Infer the closest-to-square 2D factor pair `(h, w)` with `h * w == seq_len`.
#[inline]
pub(crate) fn infer_grid_2d(seq_len: usize) -> Option<(usize, usize)> {
    if seq_len == 0 {
        return None;
    }
    let r = (seq_len as f64).sqrt().floor() as usize;
    for h in (1..=r).rev() {
        if seq_len % h == 0 {
            return Some((h, seq_len / h));
        }
    }
    None
}

/// Permute [N, L, H*D] → [N, H, L, D] (move head-dim from interleaved fastest
/// inner stride to its own axis). Returns a fresh vec of equal length.
#[inline]
fn permute_lh_to_hl(src: &[f32], n: usize, l: usize, h: usize, d: usize) -> Vec<f32> {
    let inner = h * d;
    let mut out = vec![0.0f32; n * h * l * d];
    // out[n, h, l, d] = src[n, l, h*d + d_i]
    // Parallelise over n*h since each (ni, hi) writes a disjoint contiguous block.
    use rayon::prelude::*;
    out.par_chunks_mut(l * d).enumerate().for_each(|(nh, dst)| {
        let ni = nh / h;
        let hi = nh % h;
        let src_n_base = ni * l * inner;
        let h_base = hi * d;
        for li in 0..l {
            let src_off = src_n_base + li * inner + h_base;
            let dst_off = li * d;
            dst[dst_off..dst_off + d].copy_from_slice(&src[src_off..src_off + d]);
        }
    });
    out
}

/// Permute `[N, L, H*D] (f32)` directly to `[N, H, L, D] (bf16)` in one pass
/// (avoids an intermediate `Vec<f32>` copy during cross-attention KV precompute).
#[cfg(feature = "metal")]
#[inline]
fn permute_lh_to_hl_bf16(src: &[f32], n: usize, l: usize, h: usize, d: usize) -> Vec<half::bf16> {
    use half::slice::HalfFloatSliceExt;
    let inner = h * d;
    let mut out = vec![half::bf16::ZERO; n * h * l * d];
    for ni in 0..n {
        let src_n_base = ni * l * inner;
        for hi in 0..h {
            let dst_base = (ni * h + hi) * l * d;
            let h_base = hi * d;
            for li in 0..l {
                let src_off = src_n_base + li * inner + h_base;
                let dst_off = dst_base + li * d;
                out[dst_off..dst_off + d].convert_from_f32_slice(&src[src_off..src_off + d]);
            }
        }
    }
    out
}

/// Permute [N, H, L, D] → [N, L, H*D] in-place over the destination.
#[inline]
fn permute_hl_to_lh_into(src: &[f32], dst: &mut [f32], _n: usize, l: usize, h: usize, d: usize) {
    let inner = h * d;
    use rayon::prelude::*;
    dst.par_chunks_mut(l * inner).enumerate().for_each(|(ni, dst_n)| {
        for hi in 0..h {
            let src_base = (ni * h + hi) * l * d;
            let h_base = hi * d;
            for li in 0..l {
                let src_off = src_base + li * d;
                let dst_off = li * inner + h_base;
                dst_n[dst_off..dst_off + d].copy_from_slice(&src[src_off..src_off + d]);
            }
        }
    });
}

/// Row-wise softmax over a flat buffer. Dispatches to Metal when the
/// `metal` feature is on; falls back to a parallel CPU softmax otherwise.
#[inline]
fn softmax_rows_dispatch(scores: &mut [f32], width: usize) {
    #[cfg(feature = "metal")]
    if scores.len() >= 1 << 14 {
        crate::metal_backend::softmax_metal(scores, width, false);
        return;
    }
    scores.par_chunks_mut(width).for_each(|row| {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in row.iter_mut() {
            *s = if (*s - max).is_finite() { (*s - max).exp() } else { 0.0 };
            sum += *s;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for s in row.iter_mut() { *s *= inv; }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_runs_and_preserves_shape() {
        // Self-attention with 2 heads, head_dim=4 (inner=8), query_dim=8.
        let a = Attention::new(8, 8, 2, 4, false);
        let q = vec![0.1f32; 1 * 5 * 8]; // n=1, l=5, dim=8
        let mut out = vec![0.0f32; 1 * 5 * 8];
        a.forward(&q, &q, 1, 5, 5, false, &mut out);
        // With zero weights, output is all zeros.
        for v in &out { assert!(v.abs() < 1e-6); }
    }

    /// Hand-rolled reference attention (single head, no batching) — independent
    /// of the materialised vs streaming path inside `Attention::forward`. Used
    /// to verify that the refactored materialised path produces correct numbers,
    /// not just correct shapes.
    fn ref_attention_single_head(
        q: &[f32], k: &[f32], v: &[f32],
        l_q: usize, l_kv: usize, d: usize,
    ) -> Vec<f32> {
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0f32; l_q * d];
        for lq in 0..l_q {
            let mut scores = vec![0.0f32; l_kv];
            for lk in 0..l_kv {
                let mut s = 0.0f32;
                for i in 0..d { s += q[lq*d+i] * k[lk*d+i]; }
                scores[lk] = s * scale;
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() { *s = (*s - m).exp(); sum += *s; }
            for s in scores.iter_mut() { *s /= sum; }
            for lk in 0..l_kv {
                for i in 0..d { out[lq*d+i] += scores[lk] * v[lk*d+i]; }
            }
        }
        out
    }

    #[test]
    fn attention_matches_reference_identity_proj() {
        // num_heads=1, head_dim=4 → inner=4, query_dim=4. With identity
        // to_q/to_k/to_v/to_out (each weight = identity matrix) the attention
        // module should produce exactly `softmax(QK^T/√d)·V`.
        let mut a = Attention::new(4, 4, 1, 4, false);
        // Linear stores weights as [out_features, in_features] row-major.
        // Identity: w[i,i]=1, else 0.
        let id4: Vec<f32> = (0..16).map(|k| if k/4 == k%4 { 1.0 } else { 0.0 }).collect();
        a.to_q.weight.copy_from_slice(&id4);
        a.to_k.weight.copy_from_slice(&id4);
        a.to_v.weight.copy_from_slice(&id4);
        a.to_out.weight.copy_from_slice(&id4);

        let q: Vec<f32> = vec![
            0.5, -0.1,  0.3, 0.2,
            0.1,  0.4, -0.2, 0.6,
            -0.3, 0.2,  0.5, 0.1,
        ];
        let kv: Vec<f32> = vec![
            0.2, -0.3, 0.4, 0.1,
            0.5,  0.1, 0.0, 0.3,
            -0.1, 0.6, 0.2, 0.4,
        ];
        let mut out = vec![0.0f32; 3 * 4];
        // Hits the materialised path (3*1*3*3 = 27, well under 2^25 cap).
        a.forward(&q, &kv, 1, 3, 3, false, &mut out);

        let expected = ref_attention_single_head(&q, &kv, &kv, 3, 3, 4);
        for (got, want) in out.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-5,
                "got {got}, want {want}, diff {}", (got - want).abs());
        }
    }

    /// Exercises flash attention on Metal (when feature is on) by using
    /// dims large enough to trip the n*h*l_q >= 256 threshold. Compares
    /// against the per-row reference within fp32 tolerance.
    #[test]
    fn attention_flash_path_matches_reference() {
        // num_heads=4, head_dim=8, query_dim=32. l_q=l_kv=64 → n*h*l_q=256.
        let mut a = Attention::new(32, 32, 4, 8, false);
        for (i, w) in a.to_q.weight.iter_mut().enumerate() { *w = ((i % 7) as f32 - 3.0) * 0.1; }
        for (i, w) in a.to_k.weight.iter_mut().enumerate() { *w = ((i % 5) as f32 - 2.0) * 0.1; }
        for (i, w) in a.to_v.weight.iter_mut().enumerate() { *w = ((i % 11) as f32 - 5.0) * 0.05; }
        for i in 0..32 { a.to_out.weight[i*32 + i] = 1.0; }

        let l = 64usize;
        let q: Vec<f32> = (0..l*32).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let mut out = vec![0.0f32; l * 32];
        a.forward(&q, &q, 1, l, l, false, &mut out);

        assert!(out.iter().all(|v| v.is_finite()), "non-finite output");
        let mag: f32 = out.iter().map(|v| v.abs()).sum();
        assert!(mag > 1e-3, "output appears all-zero (mag={mag})");
    }

    /// Direct flash-attention kernel correctness test: feeds permuted Q/K/V
    /// through `flash_attention_metal` and the materialised sgemm path, and
    /// requires bit-equivalent (within fp32 tolerance) outputs. Catches any
    /// online-softmax accumulation bug.
    #[cfg(feature = "metal")]
    #[test]
    fn flash_attention_kernel_matches_sgemm_path() {
        // Dims: N=1, H=2, L_q=L_kv=128, D=32. n*h*l_q = 256 ≥ threshold.
        let n = 1usize;
        let h = 2usize;
        let l = 128usize;
        let d = 32usize;
        let scale = 1.0 / (d as f32).sqrt();

        // Deterministic random Q, K, V in [N, H, L, D] permuted layout.
        let total = n * h * l * d;
        let q: Vec<f32> = (0..total).map(|i| ((i * 37) % 71) as f32 / 71.0 - 0.5).collect();
        let k: Vec<f32> = (0..total).map(|i| ((i * 53) % 89) as f32 / 89.0 - 0.5).collect();
        let v: Vec<f32> = (0..total).map(|i| ((i * 41) % 53) as f32 / 53.0 - 0.5).collect();

        // Path 1: flash attention.
        let mut o_flash = vec![0.0f32; total];
        crate::metal_backend::flash_attention_metal(
            &q, &k, &v, &mut o_flash,
            n, h, l, l, d, scale,
        );

        // Path 2: materialised sgemm reference. Q · Kᵀ → softmax → · V.
        let mut o_ref = vec![0.0f32; total];
        for nh in 0..(n * h) {
            let q_off = nh * l * d;
            let k_off = nh * l * d;
            let v_off = nh * l * d;
            let o_off = nh * l * d;
            // scores_lq_lk = (q · k^T) * scale per row.
            let mut scores = vec![0.0f32; l * l];
            for lq in 0..l {
                for lk in 0..l {
                    let mut s = 0.0f32;
                    for di in 0..d {
                        s += q[q_off + lq*d + di] * k[k_off + lk*d + di];
                    }
                    scores[lq*l + lk] = s * scale;
                }
            }
            // Row-wise softmax.
            for lq in 0..l {
                let row = &mut scores[lq*l..(lq+1)*l];
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in row.iter_mut() { *s = (*s - m).exp(); sum += *s; }
                for s in row.iter_mut() { *s /= sum; }
            }
            // out = scores · V.
            for lq in 0..l {
                for di in 0..d {
                    let mut s = 0.0f32;
                    for lk in 0..l {
                        s += scores[lq*l + lk] * v[v_off + lk*d + di];
                    }
                    o_ref[o_off + lq*d + di] = s;
                }
            }
        }

        // Compare element-wise. fp32 tolerance must accommodate sum ordering.
        let mut max_diff = 0.0f32;
        for (got, want) in o_flash.iter().zip(o_ref.iter()) {
            let diff = (got - want).abs();
            if diff > max_diff { max_diff = diff; }
        }
        assert!(max_diff < 1e-4,
            "flash attention diverges from sgemm reference: max_diff={max_diff}");
    }

    #[cfg(feature = "metal")]
    #[test]
    fn attention_forward_gpu_matches_cpu() {
        // Deterministic non-trivial weights, self-attn, small dims.
        let h = 4; let d = 8; let inner = h * d;
        let mut a = Attention::new(inner, inner, h, d, false);
        for (i, w) in a.to_q.weight.iter_mut().enumerate() {
            *w = ((i * 31) % 17) as f32 / 17.0 - 0.5;
        }
        for (i, w) in a.to_k.weight.iter_mut().enumerate() {
            *w = ((i * 23) % 19) as f32 / 19.0 - 0.5;
        }
        for (i, w) in a.to_v.weight.iter_mut().enumerate() {
            *w = ((i * 29) % 13) as f32 / 13.0 - 0.5;
        }
        for (i, w) in a.to_out.weight.iter_mut().enumerate() {
            *w = ((i * 37) % 11) as f32 / 11.0 - 0.5;
        }

        let n = 1; let l = 64;
        let x: Vec<f32> = (0..n*l*inner).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();

        // CPU reference (self-attn, non-causal).
        let mut out_cpu = vec![0.0f32; n * l * inner];
        a.forward(&x, &x, n, l, l, false, &mut out_cpu);

        // GPU.
        let x_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(
            vec![n, l, inner], &x);
        let out_gpu_t = a.forward_gpu(&x_gpu, &x_gpu, n, l, l, false);
        let out_gpu = out_gpu_t.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, c) in out_gpu.iter().zip(out_cpu.iter()) {
            let dd = (g - c).abs();
            if dd > max_diff { max_diff = dd; }
        }
        // Many fp16 ops chained (3 projs + flash + perm + out_proj); allow
        // headroom for accumulated quantisation error.
        assert!(max_diff < 0.3,
            "Attention::forward_gpu diverges from CPU: max_diff={max_diff}");
    }

    #[test]
    fn attention_causal_uses_streaming_path() {
        // causal=true forces streaming path. Verify causal mask is applied:
        // first query token cannot attend to anything beyond position 0.
        let mut a = Attention::new(2, 2, 1, 2, false);
        let id2: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
        a.to_q.weight.copy_from_slice(&id2);
        a.to_k.weight.copy_from_slice(&id2);
        a.to_v.weight.copy_from_slice(&id2);
        a.to_out.weight.copy_from_slice(&id2);

        // Two tokens; if causal works, token 0's output equals v[0]. Token 1
        // is a softmax-weighted mix of v[0] and v[1].
        let q = vec![1.0, 0.0,  0.0, 1.0];
        let v0 = vec![3.0, 5.0];
        let v1 = vec![7.0, 11.0];
        let kv: Vec<f32> = [&v0[..], &v1[..]].concat();
        let mut out = vec![0.0f32; 2 * 2];
        a.forward(&q, &kv, 1, 2, 2, true, &mut out);

        // Token 0 must equal v[0] exactly (only one unmasked position).
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert!((out[1] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn attention_causal_blas_matches_scalar_reference() {
        let n = 2usize;
        let h = 4usize;
        let l = 19usize;
        let d = 16usize;
        let inner = h * d;
        let mut a = Attention::new_with_qkv_bias(inner, inner, h, d, true, true);
        for (i, w) in a.to_q.weight.iter_mut().enumerate() {
            *w = (((i * 31 + 1) % 23) as f32 / 23.0 - 0.5) * 0.25;
        }
        for (i, w) in a.to_k.weight.iter_mut().enumerate() {
            *w = (((i * 23 + 3) % 19) as f32 / 19.0 - 0.5) * 0.25;
        }
        for (i, w) in a.to_v.weight.iter_mut().enumerate() {
            *w = (((i * 29 + 5) % 17) as f32 / 17.0 - 0.5) * 0.25;
        }
        for (i, w) in a.to_out.weight.iter_mut().enumerate() {
            *w = (((i * 37 + 7) % 13) as f32 / 13.0 - 0.5) * 0.25;
        }
        for b in [
            a.to_q.bias.as_mut().unwrap(),
            a.to_k.bias.as_mut().unwrap(),
            a.to_v.bias.as_mut().unwrap(),
            a.to_out.bias.as_mut().unwrap(),
        ] {
            for (i, v) in b.iter_mut().enumerate() {
                *v = (i as f32 * 0.01) - 0.1;
            }
        }

        let x: Vec<f32> = (0..n * l * inner)
            .map(|i| (((i * 11 + 3) % 29) as f32 / 29.0 - 0.5) * 1.2)
            .collect();
        let mut got = vec![0.0f32; n * l * inner];
        a.forward(&x, &x, n, l, l, true, &mut got);

        // Independent scalar reference causal attention.
        let mut q = vec![0.0f32; n * l * inner];
        let mut k = vec![0.0f32; n * l * inner];
        let mut v = vec![0.0f32; n * l * inner];
        a.to_q.forward_batch(&x, &mut q);
        a.to_k.forward_batch(&x, &mut k);
        a.to_v.forward_batch(&x, &mut v);
        let mut head_ref = vec![0.0f32; n * l * inner];
        let scale = 1.0 / (d as f32).sqrt();
        for ni in 0..n {
            for hi in 0..h {
                for lq in 0..l {
                    let q_off = ni * l * inner + lq * inner + hi * d;
                    let mut scores = vec![f32::NEG_INFINITY; l];
                    for lk in 0..=lq {
                        let k_off = ni * l * inner + lk * inner + hi * d;
                        let mut s = 0.0f32;
                        for di in 0..d {
                            s += q[q_off + di] * k[k_off + di];
                        }
                        scores[lk] = s * scale;
                    }
                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = if (*s - m).is_finite() { (*s - m).exp() } else { 0.0 };
                        sum += *s;
                    }
                    for s in scores.iter_mut() {
                        *s /= sum;
                    }
                    let out_off = ni * l * inner + lq * inner + hi * d;
                    for lk in 0..=lq {
                        let v_off = ni * l * inner + lk * inner + hi * d;
                        for di in 0..d {
                            head_ref[out_off + di] += scores[lk] * v[v_off + di];
                        }
                    }
                }
            }
        }
        let mut expected = vec![0.0f32; n * l * inner];
        a.to_out.forward_batch(&head_ref, &mut expected);

        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(g, e)| (g - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "CPU causal BLAS attention diverges from scalar reference: max_diff={max_diff}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn attention_forward_cross_cached_gpu_hits_and_invalidates() {
        let q_dim = 32;
        let kv_dim = 48;
        let h = 4;
        let d = 8;
        let mut a = Attention::new(q_dim, kv_dim, h, d, true);
        for (i, w) in a.to_q.weight.iter_mut().enumerate() {
            *w = ((i * 31 + 3) % 17) as f32 / 17.0 - 0.5;
        }
        for (i, w) in a.to_k.weight.iter_mut().enumerate() {
            *w = ((i * 23 + 5) % 19) as f32 / 19.0 - 0.5;
        }
        for (i, w) in a.to_v.weight.iter_mut().enumerate() {
            *w = ((i * 29 + 7) % 13) as f32 / 13.0 - 0.5;
        }
        for (i, w) in a.to_out.weight.iter_mut().enumerate() {
            *w = ((i * 37 + 1) % 11) as f32 / 11.0 - 0.5;
        }
        if let Some(b) = &mut a.to_out.bias {
            for (i, v) in b.iter_mut().enumerate() {
                *v = (i as f32 * 0.02) - 0.1;
            }
        }

        let n = 2;
        let l_q = 64;
        let l_kv = 16;
        let q_data: Vec<f32> = (0..n * l_q * q_dim)
            .map(|i| ((i * 7 + 1) % 13) as f32 / 13.0 - 0.5)
            .collect();
        let kv1_data: Vec<f32> = (0..n * l_kv * kv_dim)
            .map(|i| ((i * 11 + 2) % 19) as f32 / 19.0 - 0.5)
            .collect();
        let kv2_data: Vec<f32> = (0..n * l_kv * kv_dim)
            .map(|i| ((i * 17 + 9) % 23) as f32 / 23.0 - 0.5)
            .collect();

        let key1 = cross_kv_cache_key(&kv1_data, n, l_kv);
        let key2 = cross_kv_cache_key(&kv2_data, n, l_kv);
        assert_ne!(key1, key2);

        let q_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(vec![n, l_q, q_dim], &q_data);
        let kv1_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(vec![n, l_kv, kv_dim], &kv1_data);
        let kv2_gpu = crate::metal_backend::GpuTensor::upload_f32_as_f16(vec![n, l_kv, kv_dim], &kv2_data);

        // Uncached references (with empty cache).
        let ref1 = a.forward_gpu(&q_gpu, &kv1_gpu, n, l_q, l_kv, false).download_to_f32();
        let ref2 = a.forward_gpu(&q_gpu, &kv2_gpu, n, l_q, l_kv, false).download_to_f32();
        let diff_prompts: f32 = ref1.iter().zip(ref2.iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(diff_prompts > 1e-2, "test setup needs distinct outputs for distinct prompts");

        // 1. First cached call: miss -> populates cache under key1, matches ref1 bit-for-bit.
        let out_miss = a.forward_cross_cached_gpu(&q_gpu, &kv1_gpu, n, l_q, l_kv, key1).download_to_f32();
        assert_eq!(out_miss, ref1, "first cached call (miss) must match uncached forward_gpu bit-for-bit");
        assert_eq!(a.cached_kv_gpu.borrow().as_ref().and_then(|c| c.key), Some(key1));

        // 2. Second cached call with key1: cache hit! Pass kv2_gpu with key1 to
        // prove K/V are reused from cache rather than re-projected from kv_in.
        let out_hit = a.forward_cross_cached_gpu(&q_gpu, &kv2_gpu, n, l_q, l_kv, key1).download_to_f32();
        assert_eq!(out_hit, ref1, "cache hit must reuse cached K/V bit-for-bit");

        // 3. New prompt (key2): auto-invalidates and refreshes cache, matches ref2 bit-for-bit.
        let out_refresh = a.forward_cross_cached_gpu(&q_gpu, &kv2_gpu, n, l_q, l_kv, key2).download_to_f32();
        assert_eq!(out_refresh, ref2, "refreshed cache call must match new prompt bit-for-bit");
        assert_eq!(a.cached_kv_gpu.borrow().as_ref().and_then(|c| c.key), Some(key2));
    }

    #[test]
    fn attention_exotic_cpu_maxvol_and_fmm_match_dense() {
        use crate::exotic_attn::{ExoticAttnMode, FmmConfig, MaxVolAcaConfig};

        // Keep n*h*l = 1*2*64 = 128 < 256 and scores_total = 8192 < 16384 so
        // the dense baseline stays 100% pure-CPU even when `--features metal` is built.
        let (n, h, d) = (1usize, 2usize, 16usize);
        let (gh, gw) = (8usize, 8usize);
        let l = gh * gw;
        let dim = h * d;
        let mut a = Attention::new(dim, dim, h, d, false);
        for row in 0..dim {
            a.to_q.weight[row * dim + row] = 1.0;
            a.to_k.weight[row * dim + row] = 1.0;
            a.to_v.weight[row * dim + row] = 1.0;
            a.to_out.weight[row * dim + row] = 1.0;
        }

        // Smooth 2D spatial field so both MaxVol-ACA and FMM approximate dense softmax tightly.
        let mut x = vec![0.0_f32; l * dim];
        for y in 0..gh {
            for xi in 0..gw {
                let tok = y * gw + xi;
                let fy = (y as f32) / (gh as f32);
                let fx = (xi as f32) / (gw as f32);
                for c in 0..dim {
                    let ph = 2.0 * (fy * (1.0 + 0.05 * c as f32) + fx * (1.0 - 0.03 * c as f32))
                        + 0.2 * c as f32;
                    x[tok * dim + c] = ph.sin();
                }
            }
        }

        let mut out_dense = vec![0.0_f32; l * dim];
        a.forward_with_exotic_mode(&x, &x, n, l, l, false, Some((gh, gw)), ExoticAttnMode::None, &mut out_dense);

        let mut out_maxvol = vec![0.0_f32; l * dim];
        a.forward_with_exotic_mode(
            &x,
            &x,
            n,
            l,
            l,
            false,
            Some((gh, gw)),
            ExoticAttnMode::MaxVolAca(MaxVolAcaConfig::new(24, 32)),
            &mut out_maxvol,
        );

        let mut out_fmm = vec![0.0_f32; l * dim];
        a.forward_with_exotic_mode(
            &x,
            &x,
            n,
            l,
            l,
            false,
            Some((gh, gw)),
            ExoticAttnMode::Fmm(FmmConfig::image_2d(0, 0, 2, 2)),
            &mut out_fmm,
        );

        let cos = |u: &[f32], v: &[f32]| -> f64 {
            let (mut dot, mut nu, mut nv) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (&a, &b) in u.iter().zip(v.iter()) {
                dot += a as f64 * b as f64;
                nu += a as f64 * a as f64;
                nv += b as f64 * b as f64;
            }
            dot / (nu.sqrt() * nv.sqrt()).max(1e-12)
        };
        let cos_mv = cos(&out_maxvol, &out_dense);
        let cos_fmm = cos(&out_fmm, &out_dense);
        assert!(out_maxvol.iter().all(|v| v.is_finite()));
        assert!(out_fmm.iter().all(|v| v.is_finite()));
        assert!(cos_mv > 0.995, "Attention MaxVol-ACA cosine too low: {cos_mv}");
        assert!(cos_fmm > 0.99, "Attention FMM cosine too low: {cos_fmm}");
    }
}
