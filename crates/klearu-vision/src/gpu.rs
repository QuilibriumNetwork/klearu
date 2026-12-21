//! Unified NVIDIA CUDA + AMD ROCm HIP GPU backend for `klearu-vision`.
//!
//! Builds ViT patch embedding ([`CudaHipPatchEmbed`]), BF16 / zero-LUT Leech $\Lambda_{24}$
//! + Compact WY linear layers ([`CudaHipVisionLinear`]), and full Pre-LayerNorm ViT
//! transformer blocks ([`CudaHipViTBlock`]) directly on top of
//! [`klearu_accel::gpu::ComputeDevice`].

use std::sync::Arc;

use klearu_accel::e8::{
    choose_hadamard_block_size, fwht_rows_inplace, HadamardMode, DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::gpu::{
    conv2d_output_hw, AttentionMaskMode, ComputeBuffer, ComputeDevice, GpuBackendKind, GpuError,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;

use crate::layers::LinearBias;
use crate::model::vit::{ViTBlock, ViTPatchEmbed};

// ============================================================================
// Unified CUDA / HIP Vision Backend Handle
// ============================================================================

/// Unified NVIDIA CUDA / AMD ROCm HIP vision compute backend handle.
#[derive(Debug, Clone)]
pub struct CudaHipVisionBackend {
    pub dev: Arc<ComputeDevice>,
}

impl CudaHipVisionBackend {
    /// Auto-detect and initialize an available CUDA or HIP GPU on `ordinal`.
    pub fn auto_detect(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::auto_detect(ordinal)?),
        })
    }

    /// Explicitly initialize an NVIDIA CUDA device on `ordinal`.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::new_cuda(ordinal)?),
        })
    }

    /// Explicitly initialize an AMD ROCm HIP device on `ordinal`.
    #[cfg(feature = "hip")]
    pub fn new_hip(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::new_hip(ordinal)?),
        })
    }

    /// Wrap an existing shared [`ComputeDevice`].
    #[inline]
    pub fn from_device(dev: Arc<ComputeDevice>) -> Self {
        Self { dev }
    }

    /// Active backend kind (`GpuBackendKind::Cuda` or `GpuBackendKind::Hip`).
    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        self.dev.backend_kind()
    }

    /// Human-readable device name.
    #[inline]
    pub fn device_name(&self) -> &str {
        self.dev.device_name()
    }

    /// Device ordinal.
    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.dev.device_ordinal()
    }

    /// Wait for all queued GPU work to complete.
    #[inline]
    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.dev.synchronize()
    }
}

// ============================================================================
// Compact WY & BF16 / Leech Lambda_24 Vision Linear Layer
// ============================================================================

/// Persistent Compact WY Householder outlier-alignment operator (`Y: [in_f, k]`, `T: [k, k]`)
/// on CUDA/HIP.
#[derive(Debug)]
pub struct CudaHipVisionWy {
    pub y: ComputeBuffer,
    pub t: ComputeBuffer,
    pub k: usize,
}

impl CudaHipVisionWy {
    pub fn from_cpu(dev: &ComputeDevice, wy: &CompactWy) -> Result<Option<Self>, GpuError> {
        if wy.k == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            y: dev.upload_f32_as_bf16(&wy.y)?,
            t: dev.upload_f32_as_bf16(&wy.t)?,
            k: wy.k,
        }))
    }

    #[inline]
    pub fn as_tuple(&self) -> (&ComputeBuffer, &ComputeBuffer, usize) {
        (&self.y, &self.t, self.k)
    }
}

/// Extract contiguous `(codes_bytes, scales_bf16_bytes)` matching `linear_leech_bf16`.
fn extract_leech_gpu_buffers(store: &ContiguousLeechWeightStore) -> (Vec<u8>, Vec<u8>) {
    let n_rows = store.num_rows();
    let gpr = store.groups_per_row();
    let bpg = store.bits().bytes_per_group96();
    let mut codes = Vec::with_capacity(n_rows * gpr * bpg);
    let mut scales_bf16_bytes = Vec::with_capacity(n_rows * gpr * 2);
    for r in 0..n_rows {
        let (rc, rs) = store.row_slices(r);
        codes.extend_from_slice(rc);
        for &s in rs {
            scales_bf16_bytes.extend_from_slice(&s.to_le_bytes());
        }
    }
    (codes, scales_bf16_bytes)
}

/// Fit an optional Compact WY outlier-alignment rotation `Q` on `src [out_f, in_f]`
/// returning `(src * Q, Some(wy))` when `wy_rank > 0` and non-degenerate.
fn fit_and_apply_wy_right(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    wy_rank: usize,
) -> (Vec<f32>, Option<CompactWy>) {
    if wy_rank == 0 || out_f == 0 || in_f <= 1 {
        return (src.to_vec(), None);
    }
    let wy = CompactWy::fit_outlier_alignment(src, out_f, in_f, wy_rank);
    if wy.k == 0 {
        return (src.to_vec(), None);
    }
    let mut rotated = vec![0.0f32; out_f * in_f];
    wy.apply_right(src, out_f, &mut rotated);
    (rotated, Some(wy))
}

/// Weight storage backing [`CudaHipVisionLinear`] (BF16 or zero-LUT Leech $\Lambda_{24}$,
/// each with optional Compact WY Householder alignment).
#[derive(Debug)]
pub enum CudaHipVisionWeight {
    Bf16 {
        weight: ComputeBuffer,
        wy: Option<CudaHipVisionWy>,
    },
    Leech {
        codes: ComputeBuffer,
        scales: ComputeBuffer,
        bits: LeechBits,
        hadamard_block: usize,
        wy: Option<CudaHipVisionWy>,
    },
}

/// GPU-resident vision linear layer (`out = x @ W^T [+ bias]`) supporting lossless BF16
/// or zero-LUT Leech $\Lambda_{24}$ lattice quantization + optional Compact WY alignment.
#[derive(Debug)]
pub struct CudaHipVisionLinear {
    pub weight: CudaHipVisionWeight,
    pub bias: Option<ComputeBuffer>,
    pub out_f: usize,
    pub in_f: usize,
}

impl CudaHipVisionLinear {
    /// Upload a row-major `f32` `[out_f, in_f]` weight matrix in BF16 (with optional Compact WY).
    pub fn from_f32_bf16(
        dev: &ComputeDevice,
        w: &[f32],
        bias: Option<&[f32]>,
        out_f: usize,
        in_f: usize,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        let expected = out_f
            .checked_mul(in_f)
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipVisionLinear shape overflow".into()))?;
        if w.len() != expected {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipVisionLinear::from_f32_bf16: weight len {} != {out_f}*{in_f}={expected}",
                w.len()
            )));
        }
        let bias_buf = upload_optional_bias(dev, bias, out_f)?;
        let (rot, wy_cpu) = fit_and_apply_wy_right(w, out_f, in_f, wy_rank);
        let wy = match wy_cpu.as_ref() {
            Some(op) => CudaHipVisionWy::from_cpu(dev, op)?,
            None => None,
        };
        Ok(Self {
            weight: CudaHipVisionWeight::Bf16 {
                weight: dev.upload_f32_as_bf16(&rot)?,
                wy,
            },
            bias: bias_buf,
            out_f,
            in_f,
        })
    }

    /// Quantize a row-major `f32` `[out_f, in_f]` weight matrix into zero-LUT Leech $\Lambda_{24}$
    /// (`Bit1_5` = 1.667 bpw or `Bit2_5` = 2.667 bpw) with optional Compact WY alignment, and
    /// upload directly to CUDA/HIP device memory.
    ///
    /// Falls back cleanly to BF16 if `in_f < 32` or `in_f % 32 != 0`.
    pub fn from_f32_leech(
        dev: &ComputeDevice,
        w: &[f32],
        bias: Option<&[f32]>,
        out_f: usize,
        in_f: usize,
        bits: LeechBits,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        if in_f < 32 || in_f % 32 != 0 {
            return Self::from_f32_bf16(dev, w, bias, out_f, in_f, wy_rank);
        }
        let expected = out_f
            .checked_mul(in_f)
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipVisionLinear shape overflow".into()))?;
        if w.len() != expected {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipVisionLinear::from_f32_leech: weight len {} != {out_f}*{in_f}={expected}",
                w.len()
            )));
        }
        let bias_buf = upload_optional_bias(dev, bias, out_f)?;

        let (store, hadamard_block, wy_cpu) = if wy_rank > 0 && in_f > 1 && out_f > 0 {
            let mut work = w.to_vec();
            let hb = choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK);
            if hb > 1 {
                fwht_rows_inplace(&mut work, out_f, in_f, hb);
            }
            let (rot, wy) = fit_and_apply_wy_right(&work, out_f, in_f, wy_rank);
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                out_f,
                in_f,
                &rot,
                bits,
                HadamardMode::None,
            );
            (store, hb, wy)
        } else {
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                out_f,
                in_f,
                w,
                bits,
                HadamardMode::Right,
            );
            let hb = store.right_block();
            (store, hb, None)
        };

        let (codes_bytes, scales_bytes) = extract_leech_gpu_buffers(&store);
        let wy = match wy_cpu.as_ref() {
            Some(op) => CudaHipVisionWy::from_cpu(dev, op)?,
            None => None,
        };
        Ok(Self {
            weight: CudaHipVisionWeight::Leech {
                codes: dev.upload_bytes(&codes_bytes)?,
                scales: dev.upload_bytes(&scales_bytes)?,
                bits,
                hadamard_block,
                wy,
            },
            bias: bias_buf,
            out_f,
            in_f,
        })
    }

    /// Upload a CPU [`LinearBias`] layer in BF16 (`leech: None`) or Leech $\Lambda_{24}$
    /// (`leech: Some(bits)`) with optional Compact WY alignment (`wy_rank > 0`).
    pub fn from_linear_bias(
        dev: &ComputeDevice,
        layer: &LinearBias,
        leech: Option<LeechBits>,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        let out_f = layer.out_features();
        let in_f = layer.in_features();
        let mut flat = Vec::with_capacity(out_f * in_f);
        for r in 0..out_f {
            flat.extend_from_slice(&layer.weights.get_weights(r)[..in_f]);
        }
        let bias = if layer.bias.len() == out_f {
            Some(layer.bias.as_slice())
        } else {
            None
        };
        match leech {
            Some(bits) => Self::from_f32_leech(dev, &flat, bias, out_f, in_f, bits, wy_rank),
            None => Self::from_f32_bf16(dev, &flat, bias, out_f, in_f, wy_rank),
        }
    }

    /// Execute `out[rows, out_f] = [out +] x[rows, in_f] @ W^T [+ bias]` into `out`.
    pub fn forward_into(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        rows: usize,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || self.out_f == 0 || self.in_f == 0 {
            return Ok(());
        }
        match &self.weight {
            CudaHipVisionWeight::Bf16 { weight, wy } => {
                let x_rot = match wy.as_ref() {
                    Some(op) if op.k > 0 => Some(dev.compact_wy_apply_inverse_bf16(
                        x, &op.y, &op.t, rows, self.in_f, op.k,
                    )?),
                    _ => None,
                };
                let x_use = x_rot.as_ref().unwrap_or(x);
                dev.sgemm_bf16_nt(
                    x_use,
                    weight,
                    out,
                    rows,
                    self.out_f,
                    self.in_f,
                    self.bias.as_ref(),
                    add_c,
                )
            }
            CudaHipVisionWeight::Leech {
                codes,
                scales,
                bits,
                hadamard_block,
                wy,
            } => dev.linear_leech_bf16(
                x,
                codes,
                scales,
                out,
                rows,
                self.out_f,
                self.in_f,
                *bits,
                *hadamard_block,
                wy.as_ref().map(CudaHipVisionWy::as_tuple),
                None,
                self.bias.as_ref(),
                add_c,
            ),
        }
    }

    /// Forward linear projection returning a fresh BF16 buffer `[rows, out_f]`.
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let out_bytes = rows
            .checked_mul(self.out_f)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipVisionLinear output overflow".into()))?;
        let out = dev.alloc(out_bytes)?;
        self.forward_into(dev, x, &out, rows, false)?;
        Ok(out)
    }
}

fn upload_optional_bias(
    dev: &ComputeDevice,
    bias: Option<&[f32]>,
    out_f: usize,
) -> Result<Option<ComputeBuffer>, GpuError> {
    match bias {
        Some(b) => {
            if b.len() != out_f {
                return Err(GpuError::InvalidArgument(format!(
                    "vision linear bias len {} != out_f ({out_f})",
                    b.len()
                )));
            }
            Ok(Some(dev.upload_f32_as_bf16(b)?))
        }
        None => Ok(None),
    }
}

// ============================================================================
// GPU Patch Embedding (`conv2d_nchw_bf16` -> token layout `[N * num_patches, D]`)
// ============================================================================

/// GPU-resident ViT patch embedding using [`ComputeDevice::conv2d_nchw_bf16`] +
/// [`ComputeDevice::nchw_nhwc_convert_bf16`] to produce `[batch * out_h * out_w, embed_dim]`.
#[derive(Debug)]
pub struct CudaHipPatchEmbed {
    /// Conv2d OIHW weight `[embed_dim, in_channels, patch_h, patch_w]` in BF16.
    pub weight: ComputeBuffer,
    /// Optional per-channel bias `[embed_dim]` in BF16.
    pub bias: Option<ComputeBuffer>,
    pub in_channels: usize,
    pub embed_dim: usize,
    pub patch_h: usize,
    pub patch_w: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
}

impl CudaHipPatchEmbed {
    /// Upload raw OIHW `f32` patch projection weights and optional bias.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32(
        dev: &ComputeDevice,
        weight: &[f32],
        bias: Option<&[f32]>,
        in_channels: usize,
        embed_dim: usize,
        patch_h: usize,
        patch_w: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self, GpuError> {
        let expected = embed_dim
            .checked_mul(in_channels)
            .and_then(|v| v.checked_mul(patch_h))
            .and_then(|v| v.checked_mul(patch_w))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipPatchEmbed weight overflow".into()))?;
        if weight.len() != expected {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipPatchEmbed::from_f32: weight len {} != {expected}",
                weight.len()
            )));
        }
        let bias_buf = upload_optional_bias(dev, bias, embed_dim)?;
        Ok(Self {
            weight: dev.upload_f32_as_bf16(weight)?,
            bias: bias_buf,
            in_channels,
            embed_dim,
            patch_h,
            patch_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        })
    }

    /// Upload a CPU [`ViTPatchEmbed`] directly to CUDA/HIP device buffers.
    pub fn from_vit_patch_embed(
        dev: &ComputeDevice,
        pe: &ViTPatchEmbed,
    ) -> Result<Self, GpuError> {
        let p = &pe.proj;
        if p.groups != 1 {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipPatchEmbed requires groups == 1, got {}",
                p.groups
            )));
        }
        Self::from_f32(
            dev,
            &p.weight,
            p.bias.as_deref(),
            p.in_channels,
            p.out_channels,
            p.kernel_h,
            p.kernel_w,
            p.stride_h,
            p.stride_w,
            p.padding_h,
            p.padding_w,
        )
    }

    /// Project NCHW image `[batch, in_channels, h, w]` to patch tokens
    /// `([batch * out_h * out_w, embed_dim], out_h, out_w)`.
    pub fn forward_nchw(
        &self,
        dev: &ComputeDevice,
        image_nchw: &ComputeBuffer,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(ComputeBuffer, usize, usize), GpuError> {
        let (out_h, out_w) = conv2d_output_hw(
            h,
            w,
            self.patch_h,
            self.patch_w,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
        )?;
        let conv_nchw = dev.conv2d_nchw_bf16(
            image_nchw,
            &self.weight,
            self.bias.as_ref(),
            batch,
            self.in_channels,
            h,
            w,
            self.embed_dim,
            self.patch_h,
            self.patch_w,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
        )?;
        let token_elems = batch
            .checked_mul(out_h)
            .and_then(|v| v.checked_mul(out_w))
            .and_then(|v| v.checked_mul(self.embed_dim))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipPatchEmbed token overflow".into()))?;
        let tokens = dev.alloc(token_elems * 2)?;
        dev.nchw_nhwc_convert_bf16(
            &conv_nchw,
            &tokens,
            batch,
            self.embed_dim,
            out_h,
            out_w,
            true,
        )?;
        Ok((tokens, out_h, out_w))
    }
}

// ============================================================================
// GPU Vision Transformer Block (`CudaHipViTBlock`)
// ============================================================================

/// GPU-resident Vision Transformer block on CUDA/HIP:
/// `Pre-LayerNorm -> fused QKV -> FlashAttention GQA -> o_proj -> optional LayerScale + residual
///  -> Pre-LayerNorm -> fc1 -> GELU -> fc2 -> optional LayerScale + residual`.
#[derive(Debug)]
pub struct CudaHipViTBlock {
    pub norm1_weight: ComputeBuffer,
    pub norm1_bias: ComputeBuffer,
    pub norm1_eps: f32,
    pub qkv: CudaHipVisionLinear,
    pub o_proj: CudaHipVisionLinear,
    pub ls1: Option<ComputeBuffer>,
    pub norm2_weight: ComputeBuffer,
    pub norm2_bias: ComputeBuffer,
    pub norm2_eps: f32,
    pub fc1: CudaHipVisionLinear,
    pub fc2: CudaHipVisionLinear,
    pub ls2: Option<ComputeBuffer>,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
}

impl CudaHipViTBlock {
    /// Upload a CPU [`ViTBlock`] to CUDA/HIP device buffers with optional Leech $\Lambda_{24}$
    /// weight quantization and Compact WY outlier alignment.
    pub fn from_vit_block(
        dev: &ComputeDevice,
        blk: &ViTBlock,
        leech: Option<LeechBits>,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        let embed_dim = blk.norm1.dim();
        let num_heads = blk.attn.num_heads;
        let head_dim = blk.attn.head_dim;
        if num_heads * head_dim != embed_dim {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipViTBlock::from_vit_block: num_heads({num_heads})*head_dim({head_dim}) != embed_dim({embed_dim})"
            )));
        }
        let mlp_hidden = blk.mlp_fc1.out_features();

        let ls1 = match blk.ls1.as_ref() {
            Some(ls) => Some(dev.upload_f32_as_bf16(&ls.gamma)?),
            None => None,
        };
        let ls2 = match blk.ls2.as_ref() {
            Some(ls) => Some(dev.upload_f32_as_bf16(&ls.gamma)?),
            None => None,
        };

        Ok(Self {
            norm1_weight: dev.upload_f32_as_bf16(&blk.norm1.weight)?,
            norm1_bias: dev.upload_f32_as_bf16(&blk.norm1.bias)?,
            norm1_eps: blk.norm1.eps,
            qkv: CudaHipVisionLinear::from_linear_bias(dev, &blk.attn.qkv, leech, wy_rank)?,
            o_proj: CudaHipVisionLinear::from_linear_bias(dev, &blk.attn.proj, leech, wy_rank)?,
            ls1,
            norm2_weight: dev.upload_f32_as_bf16(&blk.norm2.weight)?,
            norm2_bias: dev.upload_f32_as_bf16(&blk.norm2.bias)?,
            norm2_eps: blk.norm2.eps,
            fc1: CudaHipVisionLinear::from_linear_bias(dev, &blk.mlp_fc1, leech, wy_rank)?,
            fc2: CudaHipVisionLinear::from_linear_bias(dev, &blk.mlp_fc2, leech, wy_rank)?,
            ls2,
            embed_dim,
            num_heads,
            head_dim,
            mlp_hidden,
        })
    }

    /// Forward pass in-place on `tokens [seq_len, embed_dim]` (BF16), with optional
    /// 2D interleaved-pair RoPE `rope_2d_cos_sin [seq_len, head_dim]` (FP32).
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        tokens: &mut ComputeBuffer,
        seq_len: usize,
        rope_2d_cos_sin: Option<&ComputeBuffer>,
    ) -> Result<(), GpuError> {
        if seq_len == 0 || self.embed_dim == 0 {
            return Ok(());
        }
        let dim = self.embed_dim;
        let total_tok = seq_len * dim;

        // 1. Pre-LayerNorm -> fused QKV -> split_3 -> FlashAttention GQA -> o_proj -> residual
        let h = dev.alloc(total_tok * 2)?;
        dev.layer_norm_bf16(
            tokens,
            Some(&self.norm1_weight),
            Some(&self.norm1_bias),
            &h,
            seq_len,
            dim,
            self.norm1_eps,
        )?;

        let qkv_buf = self.qkv.forward(dev, &h, seq_len)?;
        let q_lh = dev.alloc(total_tok * 2)?;
        let k_lh = dev.alloc(total_tok * 2)?;
        let v_lh = dev.alloc(total_tok * 2)?;
        dev.split_3_bf16(&qkv_buf, &q_lh, &k_lh, &v_lh, seq_len, dim, dim, dim)?;

        if let Some(cs) = rope_2d_cos_sin {
            dev.rope_2d_pairs_bf16(&q_lh, cs, seq_len, self.num_heads, self.head_dim, 0)?;
            dev.rope_2d_pairs_bf16(&k_lh, cs, seq_len, self.num_heads, self.head_dim, 0)?;
        }

        let q_hl = dev.alloc(total_tok * 2)?;
        let k_hl = dev.alloc(total_tok * 2)?;
        let v_hl = dev.alloc(total_tok * 2)?;
        let o_hl = dev.alloc(total_tok * 2)?;
        let o_lh = dev.alloc(total_tok * 2)?;

        dev.permute_lh_to_hl_bf16(&q_lh, &q_hl, seq_len, self.num_heads, self.head_dim)?;
        dev.permute_lh_to_hl_bf16(&k_lh, &k_hl, seq_len, self.num_heads, self.head_dim)?;
        dev.permute_lh_to_hl_bf16(&v_lh, &v_hl, seq_len, self.num_heads, self.head_dim)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        dev.flash_attention_gqa_bf16(
            &q_hl,
            &k_hl,
            &v_hl,
            &o_hl,
            seq_len,
            seq_len,
            self.num_heads,
            self.num_heads,
            self.head_dim,
            scale,
            AttentionMaskMode::None as u32,
            0,
        )?;
        dev.permute_hl_to_lh_bf16(&o_hl, &o_lh, seq_len, self.num_heads, self.head_dim)?;

        let attn_out = self.o_proj.forward(dev, &o_lh, seq_len)?;
        if let Some(ref gamma) = self.ls1 {
            dev.gate_rows_add_bf16(tokens, &attn_out, gamma, seq_len, dim, true)?;
        } else {
            dev.eadd_bf16(tokens, &attn_out, total_tok)?;
        }

        // 2. Pre-LayerNorm -> fc1 -> GELU -> fc2 -> residual
        dev.layer_norm_bf16(
            tokens,
            Some(&self.norm2_weight),
            Some(&self.norm2_bias),
            &h,
            seq_len,
            dim,
            self.norm2_eps,
        )?;
        let mlp_h = self.fc1.forward(dev, &h, seq_len)?;
        dev.gelu_bf16(&mlp_h, seq_len * self.mlp_hidden)?;
        let mlp_out = self.fc2.forward(dev, &mlp_h, seq_len)?;
        if let Some(ref gamma) = self.ls2 {
            dev.gate_rows_add_bf16(tokens, &mlp_out, gamma, seq_len, dim, true)?;
        } else {
            dev.eadd_bf16(tokens, &mlp_out, total_tok)?;
        }
        Ok(())
    }
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Execution Required)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_cuda_hip_missing_driver_returns_clean_library_not_found() {
        let res = CudaHipVisionBackend::auto_detect(0);
        #[cfg(target_os = "macos")]
        assert!(
            matches!(res, Err(GpuError::LibraryNotFound(_))),
            "expected Err(GpuError::LibraryNotFound(_)) on macOS, got {:?}",
            res.err()
        );
        #[cfg(not(target_os = "macos"))]
        if let Err(e) = res {
            assert!(
                matches!(e, GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }),
                "unexpected vision GPU error: {e:?}"
            );
        }

        #[cfg(feature = "cuda")]
        {
            let cuda_res = CudaHipVisionBackend::new_cuda(0);
            #[cfg(target_os = "macos")]
            assert!(matches!(cuda_res, Err(GpuError::LibraryNotFound(_))));
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = cuda_res {
                assert!(matches!(
                    e,
                    GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }
                ));
            }
        }

        #[cfg(feature = "hip")]
        {
            let hip_res = CudaHipVisionBackend::new_hip(0);
            #[cfg(target_os = "macos")]
            assert!(matches!(hip_res, Err(GpuError::LibraryNotFound(_))));
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = hip_res {
                assert!(matches!(
                    e,
                    GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }
                ));
            }
        }
    }

    #[test]
    fn test_vision_leech_buffer_extraction_and_wy_rotation_cpu() {
        let (out_f, in_f) = (48usize, 96usize);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.4)
            .collect();
        let (rot, wy) = fit_and_apply_wy_right(&w, out_f, in_f, 4);
        assert!(wy.is_some());
        assert_eq!(rot.len(), out_f * in_f);

        let store = ContiguousLeechWeightStore::from_f32_row_major(
            out_f,
            in_f,
            &rot,
            LeechBits::Bit2_5,
            HadamardMode::None,
        );
        let (codes, scales) = extract_leech_gpu_buffers(&store);
        let gpr = store.groups_per_row();
        assert_eq!(codes.len(), out_f * gpr * LeechBits::Bit2_5.bytes_per_group96());
        assert_eq!(scales.len(), out_f * gpr * 2);
    }
}
