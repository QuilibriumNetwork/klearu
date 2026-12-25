//! Native `DeepSeek-V4.1-Flash` (`model_type: "deepseek_v41"` / `"deepseek_v41_text"`)
//! transformer architecture implementation with:
//! - Native OCP **FP8 `E4M3FN`** (`[32, 32]` `UE8M0` or `[128, 128]` `F32`) &
//!   **MXFP4 `E2M1`** (packed 2/byte + block-32 `UE8M0`) linear weights
//! - **Single-Pass mHC (Manifold-Constrained Hyper-Connections)**: 4 parallel residual
//!   streams mixed via `H_pre = sigmoid`, `H_post = 2*sigmoid`, and Birkhoff doubly-stochastic
//!   `H_res = Sinkhorn-Knopp(comb, 20)`
//! - **CSA2 (Compressed Sparse Attention 2) + CED + SWA**: static per-layer `SlidingWindow`,
//!   `Full`, `Reindex`, and `Reuse` modes sharing compressed single-head latent KV states
//!   and hierarchical sparse indexer top-K selections
//! - **Sparse Mixture-of-Experts (MoE)**: `sqrt(softplus(·))` router with FP32
//!   `e_score_correction_bias`, auxiliary-loss-free top-K selection, `routed_scaling_factor`,
//!   MXFP4 routed experts + shared expert + clamped SwiGLU (`swiglu_limit = 10.0`)
//! - **Host-Offloaded Zero-Copy Mmap Engram Conditional Memory**: $O(1)$ per-token n-gram
//!   hash lookup directly from memory-mapped safetensors shards (never copying ~475 GiB into
//!   RAM/VRAM), vocabulary canonicalization, disjoint prime moduli, `wkv` projection, and
//!   signed square-root gating.

use std::collections::{HashMap, HashSet};
#[cfg(any(feature = "native-io", test))]
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use klearu_accel::bf16::{bf16_dot_f32_simd, ContiguousBf16WeightStore};
use klearu_accel::e8::{choose_hadamard_block_size, HadamardMode};
#[cfg(any(feature = "native-io", test))]
use klearu_accel::fp8_mxfp4::Fp8BlockScales;
use klearu_accel::fp8_mxfp4::{
    mhc_constrain_coefficients_eps, swiglu_clamped_slice, Fp8BlockWeightStore, MxFp4WeightStore,
};
#[cfg(feature = "native-io")]
use klearu_accel::fp8_mxfp4::{
    fp8_dequantize_row_slice, fp8_matmul_nt_slice, fp8_matvec_row_range_slice,
    fp8_matvec_row_single_slice, fp8_matvec_sparse_cols_slice, mxfp4_dequantize_row_slice,
    mxfp4_matmul_nt_slice, mxfp4_matvec_row_range_slice, mxfp4_matvec_row_single_slice,
    mxfp4_matvec_sparse_cols_slice, Fp8BlockScalesRef,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::moe_compress::{GrassmannTuckerSwiGluMoe, SharedBaseDeltaSwiGluMoe};
use klearu_accel::simd::dense_dot_dense_simd;
use klearu_accel::wy::CompactWy;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::cats_teal::select_teal_active_indices;
use crate::config::{Csa2LayerMode, DeepseekRopeScalingConfig, DeepseekV41Config, LlmConfig};
use crate::error::{LlmError, Result};
use crate::model::embedding::Embedding;
use crate::model::rms_norm::RmsNorm;

#[cfg(feature = "native-io")]
use crate::ds41_compress::{Ds41CompressedLayerPayload, Ds41CompressedReader};
#[cfg(feature = "native-io")]
use crate::tokenizer::Tokenizer;
#[cfg(feature = "native-io")]
use crate::weight::safetensors::{Dtype, MmapTensorRef, SafeTensorsArchive};

// ============================================================================
// Unified Quantized / Native Linear Projection (`QuantLinear`)
// ============================================================================

/// Zero-copy disk-mmap OCP MXFP4 linear weight (`packed` & `scales` backed directly by OS mmap pages).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapMxFp4Weight {
    pub packed: MmapTensorRef,
    /// Raw UE8M0 (`U8`/`F8_E8M0`) mmap scale tensor (`0` heap bytes).
    pub scales: Option<MmapTensorRef>,
    /// Non-UE8M0 mmap scale tensor (e.g. `F8_E4M3`/`BF16`/`F16`/`F32`, `0` heap bytes at load).
    pub scales_alt: Option<MmapTensorRef>,
    /// Legacy/tiny heap fallback scales (always empty when loaded from mmap archive).
    pub scales_fallback: Vec<u8>,
    pub out_features: usize,
    pub in_features: usize,
}

#[cfg(feature = "native-io")]
impl MmapMxFp4Weight {
    #[inline]
    pub fn raw_ue8m0_scales(&self) -> Option<&[u8]> {
        if let Some(ref s) = self.scales {
            Some(s.raw_bytes())
        } else if !self.scales_fallback.is_empty() {
            Some(&self.scales_fallback)
        } else {
            None
        }
    }

    /// Materialize UE8M0 scale bytes `[out_features * ceil(in_features / 32)]` on demand
    /// (only invoked when an expert with non-UE8M0 or absent scale tensor is actually executed
    /// or uploaded to GPU — never allocated during checkpoint load!).
    pub fn materialize_ue8m0_scales(&self) -> Vec<u8> {
        if let Some(raw) = self.raw_ue8m0_scales() {
            return raw.to_vec();
        }
        let expected = self.out_features * self.in_features.div_ceil(32);
        if let Some(ref alt) = self.scales_alt {
            let mut out = Vec::with_capacity(expected);
            let rows = alt.num_rows();
            let cols = alt.row_elems();
            let mut row_buf = vec![0.0f32; cols];
            for r in 0..rows {
                alt.read_row_f32(r, None, &mut row_buf);
                for &v in &row_buf {
                    out.push(klearu_accel::fp8_mxfp4::f32_to_ue8m0_ceil(v));
                }
            }
            if out.len() < expected {
                out.resize(expected, 127u8);
            } else if out.len() > expected {
                out.truncate(expected);
            }
            return out;
        }
        vec![127u8; expected]
    }

    #[inline]
    pub fn row_ue8m0_scales(&self, r: usize, scratch: &mut Vec<u8>) {
        let blocks = self.in_features.div_ceil(32);
        if let Some(raw) = self.raw_ue8m0_scales() {
            scratch.clear();
            scratch.extend_from_slice(&raw[r * blocks..(r + 1) * blocks]);
            return;
        }
        scratch.resize(blocks, 127u8);
        if let Some(ref alt) = self.scales_alt {
            let s_rows = alt.num_rows();
            let s_cols = alt.row_elems();
            if s_rows > 0 && s_cols > 0 {
                let blk_r = self.out_features.div_ceil(s_rows).max(1);
                let sr = (r / blk_r).min(s_rows - 1);
                let mut row_f32 = vec![0.0f32; s_cols];
                alt.read_row_f32(sr, None, &mut row_f32);
                for (b, dst) in scratch.iter_mut().enumerate() {
                    let sc = (b * s_cols / blocks.max(1)).min(s_cols - 1);
                    *dst = klearu_accel::fp8_mxfp4::f32_to_ue8m0_ceil(row_f32[sc]);
                }
            }
        } else {
            scratch.fill(127u8);
        }
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.packed.advise_dontneed();
        if let Some(ref s) = self.scales {
            s.advise_dontneed();
        }
        if let Some(ref s) = self.scales_alt {
            s.advise_dontneed();
        }
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.packed.advise_willneed();
        if let Some(ref s) = self.scales {
            s.advise_willneed();
        }
        if let Some(ref s) = self.scales_alt {
            s.advise_willneed();
        }
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.packed.clone());
        if let Some(ref s) = self.scales {
            out.push(s.clone());
        }
        if let Some(ref s) = self.scales_alt {
            out.push(s.clone());
        }
    }
}

/// Zero-copy disk-mmap OCP FP8 linear weight (`data` & scales backed directly by OS mmap pages).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapFp8Weight {
    pub data: MmapTensorRef,
    pub scales_ue8m0: Option<MmapTensorRef>,
    /// Non-UE8M0 mmap scale tensor (e.g. `F32`/`BF16`/`F16`, `0` heap bytes at load).
    pub scales_alt: Option<MmapTensorRef>,
    pub scales_f32: Option<Vec<f32>>,
    pub out_features: usize,
    pub in_features: usize,
    pub block_r: usize,
    pub block_c: usize,
}

#[cfg(feature = "native-io")]
impl MmapFp8Weight {
    #[inline]
    pub fn scales_ref(&self) -> Option<Fp8BlockScalesRef<'_>> {
        if let Some(ref s) = self.scales_ue8m0 {
            Some(Fp8BlockScalesRef::Ue8m0(s.raw_bytes()))
        } else if let Some(ref f) = self.scales_f32 {
            Some(Fp8BlockScalesRef::F32(f.as_slice()))
        } else {
            None
        }
    }

    /// Materialize F32 block scales on demand (only called when `scales_ue8m0` is absent).
    pub fn materialize_f32_scales(&self) -> Vec<f32> {
        if let Some(ref f) = self.scales_f32 {
            return f.clone();
        }
        let sr = self.out_features.div_ceil(self.block_r.max(1));
        let sc = self.in_features.div_ceil(self.block_c.max(1));
        let expected = sr * sc;
        if let Some(ref alt) = self.scales_alt {
            let mut out = Vec::with_capacity(expected);
            let rows = alt.num_rows();
            let cols = alt.row_elems();
            let mut row_buf = vec![0.0f32; cols];
            for r in 0..rows {
                alt.read_row_f32(r, None, &mut row_buf);
                out.extend_from_slice(&row_buf);
            }
            if out.len() < expected {
                out.resize(expected, 1.0f32);
            } else if out.len() > expected {
                out.truncate(expected);
            }
            return out;
        }
        vec![1.0f32; expected]
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.data.advise_dontneed();
        if let Some(ref s) = self.scales_ue8m0 {
            s.advise_dontneed();
        }
        if let Some(ref s) = self.scales_alt {
            s.advise_dontneed();
        }
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.data.advise_willneed();
        if let Some(ref s) = self.scales_ue8m0 {
            s.advise_willneed();
        }
        if let Some(ref s) = self.scales_alt {
            s.advise_willneed();
        }
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.data.clone());
        if let Some(ref s) = self.scales_ue8m0 {
            out.push(s.clone());
        }
        if let Some(ref s) = self.scales_alt {
            out.push(s.clone());
        }
    }
}

/// Zero-copy disk-mmap BF16 weight backed directly by a safetensors shard
/// (`0` heap weight bytes!).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapBf16Weight {
    pub data: MmapTensorRef,
    pub out_features: usize,
    pub in_features: usize,
}

#[cfg(feature = "native-io")]
impl MmapBf16Weight {
    #[inline]
    fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let row_bytes = self.in_features * 2;
        let slice = &self.data.raw_bytes()[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (ch, &xv) in slice.chunks_exact(2).zip(x.iter()) {
            acc += half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32() * xv;
        }
        acc
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.data.advise_dontneed();
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.data.advise_willneed();
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.data.clone());
    }
}

/// Zero-copy disk-mmap IEEE FP16 weight backed directly by a safetensors shard (`0` heap bytes).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapF16Weight {
    pub data: MmapTensorRef,
    pub out_features: usize,
    pub in_features: usize,
}

#[cfg(feature = "native-io")]
impl MmapF16Weight {
    #[inline]
    fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let row_bytes = self.in_features * 2;
        let slice = &self.data.raw_bytes()[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (ch, &xv) in slice.chunks_exact(2).zip(x.iter()) {
            acc += half::f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32() * xv;
        }
        acc
    }

    /// Convert raw FP16 bytes to packed little-endian BF16 bytes for GPU upload.
    pub fn to_bf16_le_bytes(&self) -> Vec<u8> {
        let raw = self.data.raw_bytes();
        let mut out = Vec::with_capacity(raw.len());
        for ch in raw.chunks_exact(2) {
            let v = half::f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.data.advise_dontneed();
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.data.advise_willneed();
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.data.clone());
    }
}

/// Zero-copy disk-mmap signed INT8 weight (`I8`) with optional per-row/block mmap scale (`0` heap bytes).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapI8Weight {
    pub data: MmapTensorRef,
    pub scales: Option<MmapTensorRef>,
    pub out_features: usize,
    pub in_features: usize,
}

#[cfg(feature = "native-io")]
impl MmapI8Weight {
    #[inline]
    fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let mut row = vec![0.0f32; self.in_features];
        self.data.read_row_f32(r, self.scales.as_ref(), &mut row);
        dense_dot_dense_simd(&row, x)
    }

    /// Convert dequantized INT8 weights directly to packed little-endian BF16 bytes for GPU upload.
    pub fn to_bf16_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.out_features * self.in_features * 2);
        let mut row = vec![0.0f32; self.in_features];
        for r in 0..self.out_features {
            self.data.read_row_f32(r, self.scales.as_ref(), &mut row);
            for &v in &row {
                out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
        }
        out
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.data.advise_dontneed();
        if let Some(ref s) = self.scales {
            s.advise_dontneed();
        }
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.data.advise_willneed();
        if let Some(ref s) = self.scales {
            s.advise_willneed();
        }
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.data.clone());
        if let Some(ref s) = self.scales {
            out.push(s.clone());
        }
    }
}

/// Zero-copy disk-mmap FP32 weight backed directly by a safetensors shard (`0` heap bytes).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
pub struct MmapF32Weight {
    pub data: MmapTensorRef,
    pub out_features: usize,
    pub in_features: usize,
}

#[cfg(feature = "native-io")]
impl MmapF32Weight {
    #[inline]
    fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let row_bytes = self.in_features * 4;
        let slice = &self.data.raw_bytes()[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (ch, &xv) in slice.chunks_exact(4).zip(x.iter()) {
            acc += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * xv;
        }
        acc
    }

    /// Convert raw FP32 bytes to packed little-endian BF16 bytes for GPU upload.
    pub fn to_bf16_le_bytes(&self) -> Vec<u8> {
        let raw = self.data.raw_bytes();
        let mut out = Vec::with_capacity(raw.len() / 2);
        for ch in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[inline]
    pub fn advise_dontneed(&self) {
        self.data.advise_dontneed();
    }

    #[inline]
    pub fn advise_willneed(&self) {
        self.data.advise_willneed();
    }

    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        out.push(self.data.clone());
    }
}

/// Zero-LUT Leech lattice $\Lambda_{24}$ weight wrapper (`1.667 bpw` or `2.667 bpw`)
/// with optional Compact WY orthogonal input pre-conditioner.
#[derive(Debug, Clone)]
pub struct LeechLinearWeight {
    pub store: ContiguousLeechWeightStore,
    pub input_wy: Option<CompactWy>,
}

/// Multi-precision linear weight matrix `[out_features, in_features]` supporting
/// native FP8 `[block_r, block_c]` (UE8M0 / F32), OCP MXFP4 (E2M1 + UE8M0), zero-copy disk-mmap
/// FP8/MXFP4/BF16/F16/I8/F32, zero-LUT Leech lattice $\Lambda_{24}$ (`1.5`/`2.5 bpw`), BF16, and FP32.
#[derive(Clone)]
pub enum QuantLinear {
    F32(ContiguousWeightStore),
    Bf16(ContiguousBf16WeightStore),
    Fp8Block(Fp8BlockWeightStore),
    MxFp4(MxFp4WeightStore),
    #[cfg(feature = "native-io")]
    MmapMxFp4(MmapMxFp4Weight),
    #[cfg(feature = "native-io")]
    MmapFp8(MmapFp8Weight),
    #[cfg(feature = "native-io")]
    MmapBf16(MmapBf16Weight),
    #[cfg(feature = "native-io")]
    MmapF16(MmapF16Weight),
    #[cfg(feature = "native-io")]
    MmapI8(MmapI8Weight),
    #[cfg(feature = "native-io")]
    MmapF32(MmapF32Weight),
    Leech(Box<LeechLinearWeight>),
}

impl std::fmt::Debug for QuantLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::F32(_) => "F32",
            Self::Bf16(_) => "BF16",
            Self::Fp8Block(_) => "FP8_E4M3",
            Self::MxFp4(_) => "MXFP4_E2M1",
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(_) => "MMAP_MXFP4_E2M1",
            #[cfg(feature = "native-io")]
            Self::MmapFp8(_) => "MMAP_FP8_E4M3",
            #[cfg(feature = "native-io")]
            Self::MmapBf16(_) => "MMAP_BF16",
            #[cfg(feature = "native-io")]
            Self::MmapF16(_) => "MMAP_F16",
            #[cfg(feature = "native-io")]
            Self::MmapI8(_) => "MMAP_I8",
            #[cfg(feature = "native-io")]
            Self::MmapF32(_) => "MMAP_F32",
            Self::Leech(_) => "LEECH_L24",
        };
        f.debug_struct("QuantLinear")
            .field("kind", &kind)
            .field("out_features", &self.out_features())
            .field("in_features", &self.in_features())
            .finish()
    }
}

#[inline]
fn prepare_leech_input<'a>(
    lw: &LeechLinearWeight,
    x: &'a [f32],
    scratch: &'a mut Vec<f32>,
) -> &'a [f32] {
    let has_wy = lw.input_wy.as_ref().is_some_and(|w| w.k > 0);
    let has_fwht = lw.store.right_block() > 1;
    if !has_wy && !has_fwht {
        return x;
    }
    scratch.resize(x.len(), 0.0);
    if let Some(ref wy) = lw.input_wy {
        if wy.k > 0 {
            wy.apply_inverse(x, 1, scratch);
        } else {
            scratch.copy_from_slice(x);
        }
    } else {
        scratch.copy_from_slice(x);
    }
    if has_fwht {
        lw.store.rotate_input_inplace(scratch);
    }
    scratch.as_slice()
}

impl QuantLinear {
    pub fn zeros_f32(out_features: usize, in_features: usize) -> Self {
        Self::F32(ContiguousWeightStore::new(out_features, in_features))
    }

    pub fn from_f32(out_features: usize, in_features: usize, data: &[f32]) -> Self {
        Self::F32(ContiguousWeightStore::from_row_major(
            out_features,
            in_features,
            data,
        ))
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::F32(w) => w.num_neurons(),
            Self::Bf16(w) => w.num_rows(),
            Self::Fp8Block(w) => w.out_features,
            Self::MxFp4(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => w.out_features,
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => w.out_features,
            Self::Leech(lw) => lw.store.num_rows(),
        }
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::F32(w) => w.neuron_dim(),
            Self::Bf16(w) => w.row_dim(),
            Self::Fp8Block(w) => w.in_features,
            Self::MxFp4(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => w.in_features,
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => w.in_features,
            Self::Leech(lw) => lw.store.row_dim(),
        }
    }

    /// Heap RAM bytes occupied by this weight (`0` for pure disk-mmap weights!).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::F32(w) => w.num_neurons() * w.neuron_dim() * 4,
            Self::Bf16(w) => w.num_rows() * w.row_dim() * 2,
            Self::Fp8Block(w) => w.memory_bytes(),
            Self::MxFp4(w) => w.memory_bytes(),
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => w.scales_fallback.len(),
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => w.scales_f32.as_ref().map_or(0, |v| v.len() * 4),
            #[cfg(feature = "native-io")]
            Self::MmapBf16(_) | Self::MmapF16(_) | Self::MmapI8(_) | Self::MmapF32(_) => 0,
            Self::Leech(lw) => {
                lw.store.memory_bytes()
                    + lw.input_wy
                        .as_ref()
                        .map_or(0, |wy| (wy.y.len() + wy.t.len()) * 4)
            }
        }
    }

    /// Disk-mmap backed bytes (`0` for RAM-resident weights).
    #[inline]
    pub fn disk_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                w.packed.raw_bytes().len()
                    + w.scales.as_ref().map_or(0, |s| s.raw_bytes().len())
                    + w.scales_alt.as_ref().map_or(0, |s| s.raw_bytes().len())
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                w.data.raw_bytes().len()
                    + w.scales_ue8m0.as_ref().map_or(0, |s| s.raw_bytes().len())
                    + w.scales_alt.as_ref().map_or(0, |s| s.raw_bytes().len())
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => w.data.raw_bytes().len(),
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => w.data.raw_bytes().len(),
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                w.data.raw_bytes().len() + w.scales.as_ref().map_or(0, |s| s.raw_bytes().len())
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => w.data.raw_bytes().len(),
            _ => 0,
        }
    }

    #[inline]
    pub fn is_mmap(&self) -> bool {
        #[cfg(feature = "native-io")]
        {
            matches!(
                self,
                Self::MmapMxFp4(_)
                    | Self::MmapFp8(_)
                    | Self::MmapBf16(_)
                    | Self::MmapF16(_)
                    | Self::MmapI8(_)
                    | Self::MmapF32(_)
            )
        }
        #[cfg(not(feature = "native-io"))]
        {
            false
        }
    }

    #[inline]
    pub fn is_leech(&self) -> bool {
        matches!(self, Self::Leech(_))
    }

    /// Advise the OS to release host page cache for any disk-mmap tensors backing this linear.
    #[cfg(feature = "native-io")]
    #[inline]
    pub fn advise_dontneed(&self) {
        match self {
            Self::MmapMxFp4(w) => w.advise_dontneed(),
            Self::MmapFp8(w) => w.advise_dontneed(),
            Self::MmapBf16(w) => w.advise_dontneed(),
            Self::MmapF16(w) => w.advise_dontneed(),
            Self::MmapI8(w) => w.advise_dontneed(),
            Self::MmapF32(w) => w.advise_dontneed(),
            _ => {}
        }
    }

    /// Advise the OS to asynchronously prefetch any disk-mmap tensors backing this linear.
    #[cfg(feature = "native-io")]
    #[inline]
    pub fn advise_willneed(&self) {
        match self {
            Self::MmapMxFp4(w) => w.advise_willneed(),
            Self::MmapFp8(w) => w.advise_willneed(),
            Self::MmapBf16(w) => w.advise_willneed(),
            Self::MmapF16(w) => w.advise_willneed(),
            Self::MmapI8(w) => w.advise_willneed(),
            Self::MmapF32(w) => w.advise_willneed(),
            _ => {}
        }
    }

    /// Append any backing zero-copy [`MmapTensorRef`] handles to `out`.
    #[cfg(feature = "native-io")]
    #[inline]
    pub fn collect_mmap_refs(&self, out: &mut Vec<MmapTensorRef>) {
        match self {
            Self::MmapMxFp4(w) => w.collect_mmap_refs(out),
            Self::MmapFp8(w) => w.collect_mmap_refs(out),
            Self::MmapBf16(w) => w.collect_mmap_refs(out),
            Self::MmapF16(w) => w.collect_mmap_refs(out),
            Self::MmapI8(w) => w.collect_mmap_refs(out),
            Self::MmapF32(w) => w.collect_mmap_refs(out),
            _ => {}
        }
    }

    /// Materialize a disk-mmap weight into contiguous aligned host RAM (`MmapMxFp4 -> MxFp4`,
    /// `MmapFp8 -> Fp8Block`, `MmapBf16/F16/I8/F32 -> Bf16`); RAM-resident variants clone directly.
    pub fn materialize_to_ram(&self) -> QuantLinear {
        match self {
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let store = MxFp4WeightStore::from_raw(
                    w.packed.raw_bytes().to_vec(),
                    w.materialize_ue8m0_scales(),
                    w.out_features,
                    w.in_features,
                )
                .expect("validated MmapMxFp4Weight must materialize cleanly");
                Self::MxFp4(store)
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let scales = if let Some(ref s) = w.scales_ue8m0 {
                    Fp8BlockScales::Ue8m0(s.raw_bytes().to_vec())
                } else {
                    Fp8BlockScales::F32(w.materialize_f32_scales())
                };
                let store = Fp8BlockWeightStore::from_raw(
                    w.data.raw_bytes().to_vec(),
                    scales,
                    w.out_features,
                    w.in_features,
                    w.block_r,
                    w.block_c,
                )
                .expect("validated MmapFp8Weight must materialize cleanly");
                Self::Fp8Block(store)
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => {
                let store = ContiguousBf16WeightStore::from_bf16_le_bytes(
                    w.out_features,
                    w.in_features,
                    w.data.raw_bytes(),
                );
                Self::Bf16(store)
            }
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => {
                let bf = w.to_bf16_le_bytes();
                let store = ContiguousBf16WeightStore::from_bf16_le_bytes(
                    w.out_features,
                    w.in_features,
                    &bf,
                );
                Self::Bf16(store)
            }
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                let bf = w.to_bf16_le_bytes();
                let store = ContiguousBf16WeightStore::from_bf16_le_bytes(
                    w.out_features,
                    w.in_features,
                    &bf,
                );
                Self::Bf16(store)
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => {
                let bf = w.to_bf16_le_bytes();
                let store = ContiguousBf16WeightStore::from_bf16_le_bytes(
                    w.out_features,
                    w.in_features,
                    &bf,
                );
                Self::Bf16(store)
            }
            _ => self.clone(),
        }
    }

    /// Quantize any [`QuantLinear`] variant (F32, BF16, FP8, MXFP4, Mmap, or existing Leech)
    /// into zero-LUT Leech lattice $\Lambda_{24}$ storage (`1.667 bpw` or `2.667 bpw`) with
    /// right-side block FWHT incoherence when `hadamard_block > 1` and `in_features` has a
    /// power-of-two divisor `> 1`.
    pub fn quantize_to_leech(&self, bits: LeechBits, hadamard_block: usize) -> Self {
        let out_f = self.out_features();
        let in_f = self.in_features();
        if out_f == 0 || in_f == 0 {
            return self.clone();
        }
        let hadamard = if hadamard_block > 1
            && choose_hadamard_block_size(in_f, hadamard_block) > 1
        {
            HadamardMode::Right
        } else {
            HadamardMode::None
        };
        let flat = self.to_f32_row_major();
        let store = ContiguousLeechWeightStore::from_f32_row_major(out_f, in_f, &flat, bits, hadamard);
        Self::Leech(Box::new(LeechLinearWeight {
            store,
            input_wy: None,
        }))
    }

    /// Single-token matrix-vector product: `out[0..out_features] = W @ x[0..in_features]`.
    /// Parallelizes across CPU cores via Rayon for large matrices (`out_f >= 128 && work >= 16K`).
    pub fn forward_row(&self, x: &[f32], out: &mut [f32]) {
        let out_f = self.out_features();
        let in_f = self.in_features();
        if out_f == 0 || in_f == 0 {
            out.fill(0.0);
            return;
        }
        debug_assert_eq!(x.len(), in_f);
        debug_assert_eq!(out.len(), out_f);

        #[cfg(feature = "parallel")]
        if out_f >= 128 && out_f * in_f >= 16_384 {
            const CHUNK: usize = 64;
            match self {
                Self::F32(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = dense_dot_dense_simd(w.get_weights(base + local), x);
                        }
                    });
                }
                Self::Bf16(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = bf16_dot_f32_simd(w.row(base + local), x);
                        }
                    });
                }
                Self::Fp8Block(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        w.matvec_row_range(x, ci * CHUNK, chunk);
                    });
                }
                Self::MxFp4(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        w.matvec_row_range(x, ci * CHUNK, chunk);
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapMxFp4(w) => {
                    let packed = w.packed.raw_bytes();
                    let owned_scales;
                    let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                        raw
                    } else {
                        owned_scales = w.materialize_ue8m0_scales();
                        &owned_scales
                    };
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        mxfp4_matvec_row_range_slice(
                            packed,
                            scales,
                            w.out_features,
                            w.in_features,
                            x,
                            ci * CHUNK,
                            chunk,
                        );
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapFp8(w) => {
                    let data = w.data.raw_bytes();
                    let owned_f32;
                    let scales = if let Some(sr) = w.scales_ref() {
                        sr
                    } else {
                        owned_f32 = w.materialize_f32_scales();
                        Fp8BlockScalesRef::F32(&owned_f32)
                    };
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        fp8_matvec_row_range_slice(
                            data,
                            scales,
                            w.out_features,
                            w.in_features,
                            w.block_r,
                            w.block_c,
                            x,
                            ci * CHUNK,
                            chunk,
                        );
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapBf16(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = w.dot_row(base + local, x);
                        }
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapF16(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = w.dot_row(base + local, x);
                        }
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapI8(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = w.dot_row(base + local, x);
                        }
                    });
                }
                #[cfg(feature = "native-io")]
                Self::MmapF32(w) => {
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        for (local, dst) in chunk.iter_mut().enumerate() {
                            *dst = w.dot_row(base + local, x);
                        }
                    });
                }
                Self::Leech(lw) => {
                    let mut x_scratch = Vec::new();
                    let x_eff = prepare_leech_input(lw, x, &mut x_scratch);
                    let store = &lw.store;
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                        let base = ci * CHUNK;
                        let len = chunk.len();
                        let quads = len / 4;
                        for q in 0..quads {
                            let dots = store.dot_rotated_4rows(base + q * 4, x_eff);
                            chunk[q * 4] = dots[0];
                            chunk[q * 4 + 1] = dots[1];
                            chunk[q * 4 + 2] = dots[2];
                            chunk[q * 4 + 3] = dots[3];
                        }
                        for local in (quads * 4)..len {
                            chunk[local] = store.dot_rotated_row(base + local, x_eff);
                        }
                    });
                    if store.left_block() > 1 {
                        store.unrotate_output_inplace(out);
                    }
                }
            }
            return;
        }

        match self {
            Self::F32(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = dense_dot_dense_simd(w.get_weights(r), x);
                }
            }
            Self::Bf16(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = bf16_dot_f32_simd(w.row(r), x);
                }
            }
            Self::Fp8Block(w) => w.matvec(x, out),
            Self::MxFp4(w) => w.matvec(x, out),
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let owned_scales;
                let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                    raw
                } else {
                    owned_scales = w.materialize_ue8m0_scales();
                    &owned_scales
                };
                mxfp4_matvec_row_range_slice(
                    w.packed.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    x,
                    0,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let owned_f32;
                let scales = if let Some(sr) = w.scales_ref() {
                    sr
                } else {
                    owned_f32 = w.materialize_f32_scales();
                    Fp8BlockScalesRef::F32(&owned_f32)
                };
                fp8_matvec_row_range_slice(
                    w.data.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    w.block_r,
                    w.block_c,
                    x,
                    0,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    *dst = w.dot_row(r, x);
                }
            }
            Self::Leech(lw) => {
                let mut x_scratch = Vec::new();
                let x_eff = prepare_leech_input(lw, x, &mut x_scratch);
                let store = &lw.store;
                let quads = out_f / 4;
                for q in 0..quads {
                    let r = q * 4;
                    let dots = store.dot_rotated_4rows(r, x_eff);
                    out[r] = dots[0];
                    out[r + 1] = dots[1];
                    out[r + 2] = dots[2];
                    out[r + 3] = dots[3];
                }
                for (r, dst) in out.iter_mut().enumerate().take(out_f).skip(quads * 4) {
                    *dst = store.dot_rotated_row(r, x_eff);
                }
                if store.left_block() > 1 {
                    store.unrotate_output_inplace(out);
                }
            }
        }
    }

    /// Evaluate ONLY contiguous output rows `row_start..row_start + out.len()` (used by
    /// grouped block-diagonal `wo_a` to avoid 8x redundant matrix-vector work).
    pub fn forward_row_range(&self, x: &[f32], row_start: usize, out: &mut [f32]) {
        let count = out.len();
        if count == 0 || self.in_features() == 0 {
            return;
        }
        debug_assert!(row_start + count <= self.out_features());
        match self {
            Self::F32(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = dense_dot_dense_simd(w.get_weights(row_start + local), x);
                }
            }
            Self::Bf16(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = bf16_dot_f32_simd(w.row(row_start + local), x);
                }
            }
            Self::Fp8Block(w) => w.matvec_row_range(x, row_start, out),
            Self::MxFp4(w) => w.matvec_row_range(x, row_start, out),
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let owned_scales;
                let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                    raw
                } else {
                    owned_scales = w.materialize_ue8m0_scales();
                    &owned_scales
                };
                mxfp4_matvec_row_range_slice(
                    w.packed.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    x,
                    row_start,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let owned_f32;
                let scales = if let Some(sr) = w.scales_ref() {
                    sr
                } else {
                    owned_f32 = w.materialize_f32_scales();
                    Fp8BlockScalesRef::F32(&owned_f32)
                };
                fp8_matvec_row_range_slice(
                    w.data.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    w.block_r,
                    w.block_c,
                    x,
                    row_start,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = w.dot_row(row_start + local, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = w.dot_row(row_start + local, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = w.dot_row(row_start + local, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => {
                for (local, dst) in out.iter_mut().enumerate() {
                    *dst = w.dot_row(row_start + local, x);
                }
            }
            Self::Leech(lw) => {
                if lw.store.left_block() > 1 {
                    let mut full = vec![0.0f32; lw.store.num_rows()];
                    self.forward_row(x, &mut full);
                    out.copy_from_slice(&full[row_start..row_start + count]);
                } else {
                    let mut x_scratch = Vec::new();
                    let x_eff = prepare_leech_input(lw, x, &mut x_scratch);
                    for (local, dst) in out.iter_mut().enumerate() {
                        *dst = lw.store.dot_rotated_row(row_start + local, x_eff);
                    }
                }
            }
        }
    }

    /// Evaluate ONLY selected output rows `active_rows` (used by CATS sparse `up_proj`).
    pub fn forward_row_subset(&self, x: &[f32], active_rows: &[usize], out_vals: &mut [f32]) {
        debug_assert_eq!(active_rows.len(), out_vals.len());
        match self {
            Self::F32(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = dense_dot_dense_simd(w.get_weights(r), x);
                }
            }
            Self::Bf16(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = bf16_dot_f32_simd(w.row(r), x);
                }
            }
            Self::Fp8Block(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.matvec_row_single(r, x);
                }
            }
            Self::MxFp4(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.matvec_row_single(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let packed = w.packed.raw_bytes();
                if let Some(scales) = w.raw_ue8m0_scales() {
                    for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                        *dst = mxfp4_matvec_row_single_slice(packed, scales, w.in_features, r, x);
                    }
                } else {
                    let row_packed_bytes = w.in_features.div_ceil(2);
                    let mut sc_row = Vec::new();
                    for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                        w.row_ue8m0_scales(r, &mut sc_row);
                        *dst = mxfp4_matvec_row_single_slice(
                            &packed[r * row_packed_bytes..(r + 1) * row_packed_bytes],
                            &sc_row,
                            w.in_features,
                            0,
                            x,
                        );
                    }
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let data = w.data.raw_bytes();
                let owned_f32;
                let scales = if let Some(sr) = w.scales_ref() {
                    sr
                } else {
                    owned_f32 = w.materialize_f32_scales();
                    Fp8BlockScalesRef::F32(&owned_f32)
                };
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = fp8_matvec_row_single_slice(
                        data,
                        scales,
                        w.in_features,
                        w.block_r,
                        w.block_c,
                        r,
                        x,
                    );
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.dot_row(r, x);
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => {
                for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                    *dst = w.dot_row(r, x);
                }
            }
            Self::Leech(lw) => {
                if lw.store.left_block() > 1 {
                    let mut full = vec![0.0f32; lw.store.num_rows()];
                    self.forward_row(x, &mut full);
                    for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                        *dst = full[r];
                    }
                } else {
                    let mut x_scratch = Vec::new();
                    let x_eff = prepare_leech_input(lw, x, &mut x_scratch);
                    for (&r, dst) in active_rows.iter().zip(out_vals.iter_mut()) {
                        *dst = lw.store.dot_rotated_row(r, x_eff);
                    }
                }
            }
        }
    }

    /// Sparse-column matrix-vector product evaluating ONLY `active_cols` (used by CATS `down_proj`).
    pub fn forward_row_sparse_cols(&self, x: &[f32], active_cols: &[usize], out: &mut [f32]) {
        let out_f = self.out_features();
        if out_f == 0 || active_cols.is_empty() {
            out.fill(0.0);
            return;
        }
        match self {
            Self::F32(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    let row = w.get_weights(r);
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        acc += row[c] * x[c];
                    }
                    *dst = acc;
                }
            }
            Self::Bf16(w) => {
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    let row = w.row(r);
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        acc += row[c].to_f32() * x[c];
                    }
                    *dst = acc;
                }
            }
            Self::Fp8Block(w) => w.matvec_sparse_cols(x, active_cols, out),
            Self::MxFp4(w) => w.matvec_sparse_cols(x, active_cols, out),
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let owned_scales;
                let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                    raw
                } else {
                    owned_scales = w.materialize_ue8m0_scales();
                    &owned_scales
                };
                mxfp4_matvec_sparse_cols_slice(
                    w.packed.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    x,
                    active_cols,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let owned_f32;
                let scales = if let Some(sr) = w.scales_ref() {
                    sr
                } else {
                    owned_f32 = w.materialize_f32_scales();
                    Fp8BlockScalesRef::F32(&owned_f32)
                };
                fp8_matvec_sparse_cols_slice(
                    w.data.raw_bytes(),
                    scales,
                    w.out_features,
                    w.in_features,
                    w.block_r,
                    w.block_c,
                    x,
                    active_cols,
                    out,
                );
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => {
                let raw = w.data.raw_bytes();
                let row_bytes = w.in_features * 2;
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        let off = c * 2;
                        acc += half::bf16::from_bits(u16::from_le_bytes([row[off], row[off + 1]]))
                            .to_f32()
                            * x[c];
                    }
                    *dst = acc;
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => {
                let raw = w.data.raw_bytes();
                let row_bytes = w.in_features * 2;
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        let off = c * 2;
                        acc += half::f16::from_bits(u16::from_le_bytes([row[off], row[off + 1]]))
                            .to_f32()
                            * x[c];
                    }
                    *dst = acc;
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                let mut row = vec![0.0f32; w.in_features];
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    w.data.read_row_f32(r, w.scales.as_ref(), &mut row);
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        acc += row[c] * x[c];
                    }
                    *dst = acc;
                }
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => {
                let raw = w.data.raw_bytes();
                let row_bytes = w.in_features * 4;
                for (r, dst) in out.iter_mut().enumerate().take(out_f) {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = 0.0f32;
                    for &c in active_cols {
                        let off = c * 4;
                        acc += f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]])
                            * x[c];
                    }
                    *dst = acc;
                }
            }
            Self::Leech(_) => {
                let mut x_masked = vec![0.0f32; self.in_features()];
                for &c in active_cols {
                    x_masked[c] = x[c];
                }
                self.forward_row(&x_masked, out);
            }
        }
    }

    /// Batched forward `Y[seq, out] = [Y +] X[seq, in] @ W^T`.
    /// For `seq >= 4`, routes FP8, MXFP4, Mmap, Leech, and F32 directly to L2-tiled Accelerate AMX BLAS `sgemm_nt`!
    pub fn forward_batch(&self, x: &[f32], seq: usize, out: &mut [f32], add_c: bool) {
        let out_f = self.out_features();
        let in_f = self.in_features();
        if seq == 0 || out_f == 0 || in_f == 0 {
            if !add_c {
                out.fill(0.0);
            }
            return;
        }
        if seq == 1 {
            if add_c {
                let mut tmp = vec![0.0f32; out_f];
                self.forward_row(x, &mut tmp);
                for (y, &v) in out.iter_mut().zip(tmp.iter()) {
                    *y += v;
                }
            } else {
                self.forward_row(x, out);
            }
            return;
        }
        if seq >= 4 {
            match self {
                Self::Fp8Block(w) => {
                    w.matmul(x, seq, out, add_c);
                    return;
                }
                Self::MxFp4(w) => {
                    w.matmul(x, seq, out, add_c);
                    return;
                }
                #[cfg(feature = "native-io")]
                Self::MmapMxFp4(w) => {
                    let owned_scales;
                    let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                        raw
                    } else {
                        owned_scales = w.materialize_ue8m0_scales();
                        &owned_scales
                    };
                    mxfp4_matmul_nt_slice(
                        w.packed.raw_bytes(),
                        scales,
                        w.out_features,
                        w.in_features,
                        x,
                        seq,
                        out,
                        add_c,
                    );
                    return;
                }
                #[cfg(feature = "native-io")]
                Self::MmapFp8(w) => {
                    let owned_f32;
                    let scales = if let Some(sr) = w.scales_ref() {
                        sr
                    } else {
                        owned_f32 = w.materialize_f32_scales();
                        Fp8BlockScalesRef::F32(&owned_f32)
                    };
                    fp8_matmul_nt_slice(
                        w.data.raw_bytes(),
                        scales,
                        w.out_features,
                        w.in_features,
                        w.block_r,
                        w.block_c,
                        x,
                        seq,
                        out,
                        add_c,
                    );
                    return;
                }
                Self::Leech(lw) => {
                    let store = &lw.store;
                    let has_wy = lw.input_wy.as_ref().is_some_and(|w| w.k > 0);
                    let has_rb = store.right_block() > 1;
                    let mut x_buf;
                    let x_eff: &[f32] = if has_wy || has_rb {
                        x_buf = vec![0.0f32; seq * in_f];
                        if let Some(ref wy) = lw.input_wy {
                            if wy.k > 0 {
                                wy.apply_inverse(x, seq, &mut x_buf);
                            } else {
                                x_buf.copy_from_slice(x);
                            }
                        } else {
                            x_buf.copy_from_slice(x);
                        }
                        if has_rb {
                            for t in 0..seq {
                                store.rotate_input_inplace(&mut x_buf[t * in_f..(t + 1) * in_f]);
                            }
                        }
                        &x_buf
                    } else {
                        x
                    };

                    const PANEL_ROWS: usize = 64;
                    let panel_cap = PANEL_ROWS.min(out_f);
                    let mut panel = vec![0.0f32; panel_cap * in_f];
                    let needs_left = store.left_block() > 1;
                    let mut tmp_out = if needs_left && add_c {
                        vec![0.0f32; seq * out_f]
                    } else {
                        Vec::new()
                    };
                    let (dst_buf, beta) = if needs_left && add_c {
                        (tmp_out.as_mut_slice(), 0.0f32)
                    } else {
                        (&mut *out, if add_c { 1.0f32 } else { 0.0f32 })
                    };

                    let mut row0 = 0usize;
                    while row0 < out_f {
                        let rows = (out_f - row0).min(panel_cap);
                        for local in 0..rows {
                            store.dequantize_rotated_row(
                                row0 + local,
                                &mut panel[local * in_f..(local + 1) * in_f],
                            );
                        }
                        klearu_accel::blas::sgemm_nt(
                            seq,
                            rows,
                            in_f,
                            1.0,
                            x_eff,
                            in_f,
                            &panel[..rows * in_f],
                            in_f,
                            beta,
                            &mut dst_buf[row0..],
                            out_f,
                        );
                        row0 += rows;
                    }
                    if needs_left {
                        for t in 0..seq {
                            store.unrotate_output_inplace(&mut dst_buf[t * out_f..(t + 1) * out_f]);
                        }
                        if add_c {
                            for (y, &v) in out.iter_mut().zip(tmp_out.iter()) {
                                *y += v;
                            }
                        }
                    }
                    return;
                }
                Self::F32(w) => {
                    let beta = if add_c { 1.0 } else { 0.0 };
                    klearu_accel::blas::sgemm_nt(
                        seq,
                        out_f,
                        in_f,
                        1.0,
                        x,
                        in_f,
                        w.as_raw_slice(),
                        w.stride(),
                        beta,
                        out,
                        out_f,
                    );
                    return;
                }
                #[cfg(feature = "native-io")]
                Self::Bf16(_)
                | Self::MmapBf16(_)
                | Self::MmapF16(_)
                | Self::MmapI8(_)
                | Self::MmapF32(_) => {}
                #[cfg(not(feature = "native-io"))]
                Self::Bf16(_) => {}
            }
        }
        let mut tmp = if add_c { vec![0.0f32; out_f] } else { Vec::new() };
        for t in 0..seq {
            let xr = &x[t * in_f..(t + 1) * in_f];
            let yr = &mut out[t * out_f..(t + 1) * out_f];
            if add_c {
                self.forward_row(xr, &mut tmp);
                for (y, &v) in yr.iter_mut().zip(tmp.iter()) {
                    *y += v;
                }
            } else {
                self.forward_row(xr, yr);
            }
        }
    }

    /// Dequantize full matrix to row-major FP32 `[out_features * in_features]`.
    pub fn to_f32_row_major(&self) -> Vec<f32> {
        let out_f = self.out_features();
        let in_f = self.in_features();
        match self {
            Self::F32(w) => {
                let mut v = Vec::with_capacity(out_f * in_f);
                for r in 0..out_f {
                    v.extend_from_slice(w.get_weights(r));
                }
                v
            }
            Self::Bf16(w) => {
                let mut v = Vec::with_capacity(out_f * in_f);
                for r in 0..out_f {
                    for &b in w.row(r) {
                        v.push(b.to_f32());
                    }
                }
                v
            }
            Self::Fp8Block(w) => w.dequantize_all_f32(),
            Self::MxFp4(w) => w.dequantize_all_f32(),
            #[cfg(feature = "native-io")]
            Self::MmapMxFp4(w) => {
                let packed = w.packed.raw_bytes();
                let owned_scales;
                let scales: &[u8] = if let Some(raw) = w.raw_ue8m0_scales() {
                    raw
                } else {
                    owned_scales = w.materialize_ue8m0_scales();
                    &owned_scales
                };
                let mut out = vec![0.0f32; out_f * in_f];
                for r in 0..out_f {
                    mxfp4_dequantize_row_slice(
                        packed,
                        scales,
                        in_f,
                        r,
                        &mut out[r * in_f..(r + 1) * in_f],
                    );
                }
                out
            }
            #[cfg(feature = "native-io")]
            Self::MmapFp8(w) => {
                let data = w.data.raw_bytes();
                let owned_f32;
                let scales = if let Some(sr) = w.scales_ref() {
                    sr
                } else {
                    owned_f32 = w.materialize_f32_scales();
                    Fp8BlockScalesRef::F32(&owned_f32)
                };
                let mut out = vec![0.0f32; out_f * in_f];
                for r in 0..out_f {
                    fp8_dequantize_row_slice(
                        data,
                        scales,
                        in_f,
                        w.block_r,
                        w.block_c,
                        r,
                        &mut out[r * in_f..(r + 1) * in_f],
                    );
                }
                out
            }
            #[cfg(feature = "native-io")]
            Self::MmapBf16(w) => w
                .data
                .raw_bytes()
                .chunks_exact(2)
                .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect(),
            #[cfg(feature = "native-io")]
            Self::MmapF16(w) => w
                .data
                .raw_bytes()
                .chunks_exact(2)
                .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect(),
            #[cfg(feature = "native-io")]
            Self::MmapI8(w) => {
                let mut out = vec![0.0f32; out_f * in_f];
                for r in 0..out_f {
                    w.data
                        .read_row_f32(r, w.scales.as_ref(), &mut out[r * in_f..(r + 1) * in_f]);
                }
                out
            }
            #[cfg(feature = "native-io")]
            Self::MmapF32(w) => w
                .data
                .raw_bytes()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Self::Leech(lw) => {
                let flat = lw.store.to_f32_row_major();
                if let Some(ref wy) = lw.input_wy {
                    if wy.k > 0 {
                        let mut orig = vec![0.0f32; out_f * in_f];
                        wy.apply(&flat, out_f, &mut orig);
                        return orig;
                    }
                }
                flat
            }
        }
    }
}

// ============================================================================
// Manifold-Constrained Hyper-Connections (mHC)
// ============================================================================

/// Single-Pass Manifold-Constrained Hyper-Connection block for Attention or FFN sublayers.
#[derive(Debug, Clone)]
pub struct DeepseekMhc {
    /// Projection `[mix_hc, hc_mult * hidden_size]` (`hc_attn_fn` / `hc_ffn_fn`).
    pub fn_weight: Option<QuantLinear>,
    /// Static bias `[mix_hc]` in `[pre(M), post(M), comb(M*M)]` order (`hc_attn_base` / `hc_ffn_base`).
    pub base: Vec<f32>,
    /// Optional scale vector (`[mix_hc]` or `[3]` for pre/post/comb).
    pub scale: Option<Vec<f32>>,
    pub hc_mult: usize,
    pub sinkhorn_iters: usize,
    pub rms_norm_eps: f32,
    /// Epsilon used inside `hc_split_sinkhorn` (`hc_eps = 1e-6`, distinct from `rms_norm_eps = 1e-20`).
    pub hc_eps: f32,
}

impl DeepseekMhc {
    /// Identity-initialized mHC (`H_pre = uniform`, `H_post = 1`, `H_res = I` when base=identity).
    pub fn new(hc_mult: usize, sinkhorn_iters: usize, rms_norm_eps: f32, hc_eps: f32) -> Self {
        let m = hc_mult.max(1);
        let mix_hc = 2 * m + m * m;
        let mut base = vec![0.0f32; mix_hc];
        // Initialize comb diagonal high so identity fallback stays clean if weights absent.
        for r in 0..m {
            for c in 0..m {
                base[2 * m + r * m + c] = if r == c { 4.0 } else { -4.0 };
            }
        }
        Self {
            fn_weight: None,
            base,
            scale: None,
            hc_mult: m,
            sinkhorn_iters: sinkhorn_iters.max(1),
            rms_norm_eps,
            hc_eps,
        }
    }

    #[inline]
    pub fn mix_dim(&self) -> usize {
        2 * self.hc_mult + self.hc_mult * self.hc_mult
    }

    /// Compute `(h_in[seq, dim], h_pre_next[seq, M], h_post[seq, M], h_res[seq, M*M])` from
    /// multi-stream `streams[seq, M, dim]` using the **incoming** shifted `pre_mix_in[seq, M]`.
    ///
    /// Matches official DeepSeek-V4.1 `Block.forward`:
    /// - `attn_pre, attn_post, attn_comb = hc_mixes(x)`
    /// - `h_in = hc_pre(x, pre_mix_in)` (uses the previous sublayer's `pre`!)
    pub fn compute_read(
        &self,
        streams: &[f32],
        pre_mix_in: &[f32],
        seq: usize,
        dim: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let m = self.hc_mult;
        let flat_dim = m * dim;
        let mix_dim = self.mix_dim();
        let mut h_in = vec![0.0f32; seq * dim];
        let mut h_pre_all = vec![0.0f32; seq * m];
        let mut h_post_all = vec![0.0f32; seq * m];
        let mut h_res_all = vec![0.0f32; seq * m * m];

        if m == 1 && self.fn_weight.is_none() {
            h_in.copy_from_slice(streams);
            h_pre_all.fill(1.0);
            h_post_all.fill(1.0);
            h_res_all.fill(1.0);
            return (h_in, h_pre_all, h_post_all, h_res_all);
        }

        let mut norm_flat = vec![0.0f32; flat_dim];
        let mut raw_mix = vec![0.0f32; mix_dim];

        for t in 0..seq {
            let s_slice = &streams[t * flat_dim..(t + 1) * flat_dim];
            // Unit RMSNorm over flattened [M * dim] using `norm_eps`
            let ss: f32 = s_slice.iter().map(|&v| v * v).sum();
            let inv = (ss / (flat_dim as f32) + self.rms_norm_eps).sqrt().recip();
            for (dst, &v) in norm_flat.iter_mut().zip(s_slice.iter()) {
                *dst = v * inv;
            }

            if let Some(ref w) = self.fn_weight {
                if w.out_features() == mix_dim && w.in_features() == flat_dim {
                    w.forward_row(&norm_flat, &mut raw_mix);
                } else {
                    raw_mix.fill(0.0);
                }
            } else {
                raw_mix.fill(0.0);
            }

            // Apply optional dynamic scaling (`scale`) and static bias (`base`).
            if let Some(ref sc) = self.scale {
                if sc.len() == mix_dim {
                    for (v, &s) in raw_mix.iter_mut().zip(sc.iter()) {
                        *v *= s;
                    }
                } else if sc.len() == 3 {
                    for v in &mut raw_mix[..m] {
                        *v *= sc[0];
                    }
                    for v in &mut raw_mix[m..2 * m] {
                        *v *= sc[1];
                    }
                    for v in &mut raw_mix[2 * m..] {
                        *v *= sc[2];
                    }
                } else if sc.len() == 1 {
                    for v in &mut raw_mix {
                        *v *= sc[0];
                    }
                }
            }
            for (i, v) in raw_mix.iter_mut().enumerate() {
                if i < self.base.len() {
                    *v += self.base[i];
                }
            }

            mhc_constrain_coefficients_eps(
                &raw_mix,
                m,
                self.sinkhorn_iters,
                self.hc_eps,
                &mut h_pre_all[t * m..(t + 1) * m],
                &mut h_post_all[t * m..(t + 1) * m],
                &mut h_res_all[t * m * m..(t + 1) * m * m],
            );

            // Collapse streams with incoming `pre_mix_in`: h_in[t] = sum_s pre_mix_in[t, s] * streams[t, s]
            let w_in = &pre_mix_in[t * m..(t + 1) * m];
            let out_t = &mut h_in[t * dim..(t + 1) * dim];
            for (s, &w_pre) in w_in.iter().enumerate() {
                let s_vec = &s_slice[s * dim..(s + 1) * dim];
                for (o, &sv) in out_t.iter_mut().zip(s_vec.iter()) {
                    *o += w_pre * sv;
                }
            }
        }

        (h_in, h_pre_all, h_post_all, h_res_all)
    }

    /// Birkhoff multi-stream residual update matching official `Block.hc_post`:
    /// `streams_next[t, s_out] = H_post[t, s_out] * y[t] + sum_{s_in} H_res[t, s_in, s_out] * streams[t, s_in]`.
    pub fn write_back(
        &self,
        streams: &mut [f32],
        sublayer_y: &[f32],
        h_post: &[f32],
        h_res: &[f32],
        seq: usize,
        dim: usize,
    ) {
        let m = self.hc_mult;
        let flat_dim = m * dim;
        if m == 1 && self.fn_weight.is_none() {
            for (s, &y) in streams.iter_mut().zip(sublayer_y.iter()) {
                *s += y;
            }
            return;
        }
        let mut next = vec![0.0f32; flat_dim];
        for t in 0..seq {
            let s_cur = &streams[t * flat_dim..(t + 1) * flat_dim];
            let y_t = &sublayer_y[t * dim..(t + 1) * dim];
            let hp = &h_post[t * m..(t + 1) * m];
            let hr = &h_res[t * m * m..(t + 1) * m * m];
            next.fill(0.0);
            for s_out in 0..m {
                let dst = &mut next[s_out * dim..(s_out + 1) * dim];
                let post_w = hp[s_out];
                for (d, &yv) in dst.iter_mut().zip(y_t.iter()) {
                    *d = post_w * yv;
                }
                for s_in in 0..m {
                    let mix_w = hr[s_in * m + s_out];
                    let src = &s_cur[s_in * dim..(s_in + 1) * dim];
                    for (d, &sv) in dst.iter_mut().zip(src.iter()) {
                        *d += mix_w * sv;
                    }
                }
            }
            streams[t * flat_dim..(t + 1) * flat_dim].copy_from_slice(&next);
        }
    }
}

// ============================================================================
// Host-Offloaded Zero-Copy Mmap Engram Conditional Memory
// ============================================================================

/// Deterministic tokenizer vocabulary canonicalizer for Engram N-gram hashing,
/// matching official `engram.py::build_compressed_token_map` bit-for-bit:
/// `NFKC -> NFD -> StripAccents -> Lowercase -> Replace(r"[ \t\r\n]+", " ") -> Replace(r"^ $", "\u{E000}") -> Strip -> Replace("\u{E000}", " ")`.
#[derive(Debug, Clone)]
pub struct EngramVocabCompressor {
    token_map: Vec<u32>,
    compressed_vocab_size: usize,
}

impl EngramVocabCompressor {
    /// Identity compressor (used before a tokenizer is attached or in unit tests).
    pub fn identity(vocab_size: usize) -> Self {
        Self {
            token_map: (0..vocab_size as u32).collect(),
            compressed_vocab_size: vocab_size.max(1),
        }
    }

    /// Build compressed token ID lookup table from a loaded HuggingFace [`Tokenizer`],
    /// matching official `engram.py::build_compressed_token_map` (yielding `99092` on DeepSeek-V4.1).
    #[cfg(feature = "native-io")]
    pub fn from_tokenizer(tokenizer: &Tokenizer, vocab_size: usize) -> Self {
        use tokenizers::normalizers::replace::ReplacePattern;
        use tokenizers::normalizers::{
            Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC,
        };
        use tokenizers::{NormalizedString, Normalizer};

        const SENTINEL: &str = "\u{E000}";
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::from(NFKC),
            NormalizerWrapper::from(NFD),
            NormalizerWrapper::from(StripAccents),
            NormalizerWrapper::from(Lowercase),
            NormalizerWrapper::from(
                Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".to_string()), " ")
                    .expect("valid whitespace regex"),
            ),
            NormalizerWrapper::from(
                Replace::new(ReplacePattern::Regex(r"^ $".to_string()), SENTINEL)
                    .expect("valid space sentinel regex"),
            ),
            NormalizerWrapper::from(Strip::new(true, true)),
            NormalizerWrapper::from(
                Replace::new(ReplacePattern::String(SENTINEL.to_string()), " ")
                    .expect("valid sentinel restore"),
            ),
        ]);

        let tok_vocab = tokenizer.vocab_size();
        let effective_vocab = if tok_vocab > 0 { tok_vocab } else { vocab_size };
        let mut canonical_to_id: HashMap<String, u32> = HashMap::with_capacity(effective_vocab);
        let mut next_id = 0u32;
        let mut token_map = Vec::with_capacity(effective_vocab.max(vocab_size));

        for tok_id in 0..effective_vocab {
            let text = tokenizer.decode_raw(&[tok_id as u32]).unwrap_or_default();
            let key = if text.contains('\u{FFFD}') {
                tokenizer
                    .id_to_token(tok_id as u32)
                    .unwrap_or(text)
            } else {
                let mut ns = NormalizedString::from(text.as_str());
                let _ = normalizer.normalize(&mut ns);
                let normalized = ns.get();
                if normalized.is_empty() {
                    text
                } else {
                    normalized.to_string()
                }
            };
            let cid = *canonical_to_id.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            token_map.push(cid);
        }
        // Pad any model vocab slots above `tok_vocab` with unique fallback IDs (not counted in compressed_vocab_size).
        for tok_id in effective_vocab..vocab_size {
            token_map.push(tok_id as u32);
        }

        let compressed_vocab_size = (next_id as usize).max(1);
        tracing::info!(
            tok_vocab,
            model_vocab = vocab_size,
            compressed_vocab_size,
            "built exact DeepSeek-V4.1 Engram vocabulary compressor"
        );
        Self {
            token_map,
            compressed_vocab_size,
        }
    }

    #[inline]
    pub fn compressed_vocab_size(&self) -> usize {
        self.compressed_vocab_size
    }

    #[inline]
    pub fn compress(&self, token_id: u32) -> i64 {
        self.token_map
            .get(token_id as usize)
            .copied()
            .unwrap_or(token_id) as i64
    }
}

// ============================================================================
// Exact NumPy `SeedSequence` + `PCG64` + 64-Bit Lemire Bounded Integers
// (Bit-Exact Match to `engram.py::compute_hash_multipliers`)
// ============================================================================

struct NumpySeedSequence {
    pool: [u32; 4],
}

impl NumpySeedSequence {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;

    fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
        let mut v = value ^ *hash_const;
        *hash_const = hash_const.wrapping_mul(Self::MULT_A);
        v = v.wrapping_mul(*hash_const);
        v ^ (v >> Self::XSHIFT)
    }

    fn mix(x: u32, y: u32) -> u32 {
        let res = Self::MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(Self::MIX_MULT_R.wrapping_mul(y));
        res ^ (res >> Self::XSHIFT)
    }

    fn new_from_u64(seed: u64) -> Self {
        let mut words = Vec::with_capacity(2);
        let lo = (seed & 0xFFFF_FFFF) as u32;
        let hi = (seed >> 32) as u32;
        words.push(lo);
        if hi != 0 {
            words.push(hi);
        }
        let mut hash_const = Self::INIT_A;
        let mut pool = [0u32; 4];
        for i in 0..4 {
            let w = words.get(i).copied().unwrap_or(0);
            pool[i] = Self::hashmix(w, &mut hash_const);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    pool[i_dst] = Self::mix(pool[i_dst], Self::hashmix(pool[i_src], &mut hash_const));
                }
            }
        }
        for &w in words.iter().skip(4) {
            for dst in &mut pool {
                *dst = Self::mix(*dst, Self::hashmix(w, &mut hash_const));
            }
        }
        Self { pool }
    }

    fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut hash_const = Self::INIT_B;
        let mut out = Vec::with_capacity(n_words);
        for i in 0..n_words {
            let mut v = self.pool[i % 4] ^ hash_const;
            hash_const = hash_const.wrapping_mul(Self::MULT_B);
            v = v.wrapping_mul(hash_const);
            v ^= v >> Self::XSHIFT;
            out.push(v);
        }
        out
    }

    fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let w32 = self.generate_state_u32(n_words * 2);
        let mut out = Vec::with_capacity(n_words);
        for pair in w32.chunks_exact(2) {
            out.push((pair[0] as u64) | ((pair[1] as u64) << 32));
        }
        out
    }
}

struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

    fn from_seed_u64(seed: u64) -> Self {
        let ss = NumpySeedSequence::new_from_u64(seed);
        let val = ss.generate_state_u64(4);
        let initstate = ((val[0] as u128) << 64) | (val[1] as u128);
        let initseq = ((val[2] as u128) << 64) | (val[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Exact NumPy `random_bounded_uint64` (Lemire rejection sampling over `[0, rng_excl)`).
    fn next_bounded_u64(&mut self, rng_excl: u64) -> u64 {
        if rng_excl <= 1 {
            return 0;
        }
        let rng_u128 = rng_excl as u128;
        let mut m = (self.next64() as u128) * rng_u128;
        let mut lo = m as u64;
        if lo < rng_excl {
            let thresh = rng_excl.wrapping_neg() % rng_excl;
            while lo < thresh {
                m = (self.next64() as u128) * rng_u128;
                lo = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Compute exact DeepSeek-V4.1 Engram odd hash multipliers for `layer_id`, matching
/// `engram.py::compute_hash_multipliers` bit-for-bit!
pub fn compute_engram_hash_multipliers(
    layer_id: usize,
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<i64> {
    let max_n = max_ngram_size.max(1);
    let vocab = compressed_vocab_size.max(1) as i64;
    let multiplier_bound = ((i64::MAX / vocab) / 2).max(1) as u64;
    let seed = 10007u64.wrapping_mul(layer_id as u64);
    let mut rng = NumpyPcg64::from_seed_u64(seed);
    let mut out = Vec::with_capacity(max_n);
    for _ in 0..max_n {
        let val = rng.next_bounded_u64(multiplier_bound) as i64;
        out.push(val * 2 + 1);
    }
    out
}

/// Deterministic primality test for disjoint Engram bucket allocation.
fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    if n % 3 == 0 {
        return n == 3;
    }
    let mut d = 5u64;
    while d * d <= n {
        if n % d == 0 || n % (d + 2) == 0 {
            return false;
        }
        d += 6;
    }
    true
}

/// Smallest prime STRICTLY greater than `start` not in `seen` (matches `engram.py::find_next_prime`).
fn find_next_prime_strict(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut cand = start.saturating_add(1).max(2);
    while !is_prime_u64(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Compute the exact global disjoint `(prime, offset)` bucket table for every Engram layer,
/// matching `engram.py::EngramLayout.from_args` bit-for-bit!
pub fn compute_engram_head_buckets(
    engram_layer_ids: &[usize],
    engram_vocab_size: usize,
    max_ngram_size: usize,
    n_heads: usize,
) -> HashMap<usize, Vec<(u64, u64)>> {
    let mut out = HashMap::new();
    let n_orders = max_ngram_size.saturating_sub(1);
    if engram_vocab_size == 0 || n_orders == 0 || n_heads == 0 {
        return out;
    }
    let mut seen = HashSet::new();
    let start_base = (engram_vocab_size as u64).saturating_sub(1);
    for &layer_id in engram_layer_ids {
        let mut pairs = Vec::with_capacity(n_orders * n_heads);
        let mut offset = 0u64;
        for _order in 0..n_orders {
            let mut cur = start_base;
            for _h in 0..n_heads {
                let p = find_next_prime_strict(cur, &mut seen);
                pairs.push((p, offset));
                offset = offset.saturating_add(p);
                cur = p;
            }
        }
        out.insert(layer_id, pairs);
    }
    out
}

/// Backing storage for an Engram embedding table: either zero-copy memory-mapped on disk
/// (for 475 GiB production checkpoints!) or compact in-memory FP32 (for synthetic unit tests).
#[derive(Debug, Clone)]
pub enum EngramTableBacking {
    #[cfg(feature = "native-io")]
    Mmap {
        weights: MmapTensorRef,
        scales: Option<MmapTensorRef>,
    },
    InMemory {
        data: Vec<f32>,
        num_rows: usize,
        row_dim: usize,
    },
}

impl EngramTableBacking {
    #[inline]
    pub fn num_rows(&self) -> usize {
        match self {
            #[cfg(feature = "native-io")]
            Self::Mmap { weights, .. } => weights.num_rows(),
            Self::InMemory { num_rows, .. } => *num_rows,
        }
    }

    #[inline]
    pub fn row_dim(&self) -> usize {
        match self {
            #[cfg(feature = "native-io")]
            Self::Mmap { weights, .. } => weights.row_elems(),
            Self::InMemory { row_dim, .. } => *row_dim,
        }
    }

    #[inline]
    pub fn mmap_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "native-io")]
            Self::Mmap { weights, scales } => {
                weights.raw_bytes().len() + scales.as_ref().map_or(0, |s| s.raw_bytes().len())
            }
            Self::InMemory { .. } => 0,
        }
    }

    #[inline]
    pub fn read_row(&self, row_idx: usize, dst: &mut [f32]) {
        let nr = self.num_rows();
        if nr == 0 {
            dst.fill(0.0);
            return;
        }
        let idx = row_idx % nr;
        match self {
            #[cfg(feature = "native-io")]
            Self::Mmap { weights, scales } => {
                weights.read_row_f32(idx, scales.as_ref(), dst);
            }
            Self::InMemory { data, row_dim, .. } => {
                dst.copy_from_slice(&data[idx * *row_dim..(idx + 1) * *row_dim]);
            }
        }
    }
}

/// Host-offloaded Engram N-gram conditional memory module (layers `[1, 14]` in DeepSeek-V4.1-Flash).
#[derive(Debug, Clone)]
pub struct DeepseekEngramModule {
    pub layer_id: usize,
    pub hc_mult: usize,
    pub max_ngram_size: usize,
    pub n_heads_per_ngram: usize,
    pub pad_token_id: u32,
    pub clamp_value: f32,
    pub rms_norm_eps: f32,
    /// Zero-copy mmap backing table (`engram.embed`).
    pub table: Option<EngramTableBacking>,
    /// Key/value projection (`engram.wkv` `[(hc_mult + 1)*hidden, concat_dim]` or legacy `[2*hidden, concat_dim]`).
    pub wkv: Option<QuantLinear>,
    pub wk: Option<QuantLinear>,
    pub wv: Option<QuantLinear>,
    /// Official DeepSeek-V4.1 per-HC-stream RMSNorm gating weights (`[hc_mult * hidden_size]`).
    pub q_weight: Option<Vec<f32>>,
    pub k_weight: Option<Vec<f32>>,
    pub norm_h: Option<RmsNorm>,
    pub norm_k: Option<RmsNorm>,
    /// Optional causal depthwise `short_conv` weights `[hidden, kernel_size]`.
    pub short_conv_weight: Option<Vec<f32>>,
    pub short_conv_kernel: usize,
    /// Per-order odd hash multipliers `[max_ngram_size]` from NumPy `default_rng(10007 * layer_id)`.
    multipliers: Vec<i64>,
    /// Disjoint prime moduli + bucket offsets `(prime, offset)` for each `(order 2..=max, head)`.
    head_buckets: Vec<(u64, u64)>,
    /// Whether `head_buckets` were explicitly configured from `engram_vocab_size` (don't overwrite on `set_table`).
    buckets_fixed: bool,
    /// Rolling compressed token history for exact prefill-vs-decode n-gram hashing.
    recent_compressed: Vec<i64>,
    /// Rolling conv state `[short_conv_kernel - 1, hidden]`.
    conv_state: Vec<f32>,
}

impl DeepseekEngramModule {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_id: usize,
        hc_mult: usize,
        max_ngram_size: usize,
        n_heads_per_ngram: usize,
        pad_token_id: u32,
        compressed_vocab_size: usize,
        clamp_value: f32,
        rms_norm_eps: f32,
        fixed_buckets: Option<Vec<(u64, u64)>>,
        table: Option<EngramTableBacking>,
    ) -> Self {
        let max_n = max_ngram_size.max(2);
        let n_heads = n_heads_per_ngram.max(1);
        let multipliers =
            compute_engram_hash_multipliers(layer_id, max_n, compressed_vocab_size.max(1));

        let (head_buckets, buckets_fixed) = if let Some(b) = fixed_buckets {
            (b, true)
        } else {
            let total_rows = table.as_ref().map_or(0, EngramTableBacking::num_rows) as u64;
            let b = fallback_table_buckets(total_rows, max_n - 1, n_heads);
            (b, false)
        };

        Self {
            layer_id,
            hc_mult: hc_mult.max(1),
            max_ngram_size: max_n,
            n_heads_per_ngram: n_heads,
            pad_token_id,
            clamp_value: clamp_value.max(1e-12),
            rms_norm_eps,
            table,
            wkv: None,
            wk: None,
            wv: None,
            q_weight: None,
            k_weight: None,
            norm_h: None,
            norm_k: None,
            short_conv_weight: None,
            short_conv_kernel: 0,
            multipliers,
            head_buckets,
            buckets_fixed,
            recent_compressed: Vec::new(),
            conv_state: Vec::new(),
        }
    }

    pub fn update_multipliers_for_vocab(&mut self, compressed_vocab_size: usize) {
        self.multipliers = compute_engram_hash_multipliers(
            self.layer_id,
            self.max_ngram_size,
            compressed_vocab_size.max(1),
        );
    }

    pub fn reset_state(&mut self) {
        self.recent_compressed.clear();
        self.conv_state.clear();
    }

    #[inline]
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    #[inline]
    pub fn head_buckets(&self) -> &[(u64, u64)] {
        &self.head_buckets
    }

    /// Attach a loaded mmap/in-memory table; only synthesizes fallback buckets if official
    /// `engram_vocab_size`-based buckets were not configured.
    pub fn set_table(&mut self, table: EngramTableBacking) {
        if !self.buckets_fixed || self.head_buckets.is_empty() {
            let total_rows = table.num_rows() as u64;
            let n_orders = self.max_ngram_size.saturating_sub(1).max(1);
            self.head_buckets = fallback_table_buckets(total_rows, n_orders, self.n_heads_per_ngram);
        }
        self.table = Some(table);
    }

    /// Compute pre-multiplied `q_weight * k_weight` of length `hc_mult * hidden_size` (defaults to `1.0`).
    pub fn combined_qk_weight(&self, hidden_size: usize) -> Vec<f32> {
        let len = self.hc_mult * hidden_size;
        let mut w = vec![1.0f32; len];
        if let Some(ref qw) = self.q_weight {
            if qw.len() == len {
                for (dst, &v) in w.iter_mut().zip(qw.iter()) {
                    *dst *= v;
                }
            }
        }
        if let Some(ref kw) = self.k_weight {
            if kw.len() == len {
                for (dst, &v) in w.iter_mut().zip(kw.iter()) {
                    *dst *= v;
                }
            }
        }
        w
    }

    /// Gather $O(1)$ host-offloaded N-gram memory features for `token_ids` using official
    /// DeepSeek-V4.1 XOR rolling hash (`engram.py::NgramHashState`).
    pub fn gather_host_features(
        &mut self,
        token_ids: &[u32],
        compressor: &EngramVocabCompressor,
    ) -> Option<(Vec<f32>, usize)> {
        let table = self.table.as_ref()?;
        if table.num_rows() == 0 || self.head_buckets.is_empty() {
            return None;
        }
        let row_dim = table.row_dim();
        let total_heads = self.head_buckets.len();
        let expected_in = self
            .wkv
            .as_ref()
            .map(QuantLinear::in_features)
            .or_else(|| self.wk.as_ref().map(QuantLinear::in_features))
            .unwrap_or(row_dim);
        let concat_heads = expected_in >= total_heads * row_dim;
        let feat_dim = if concat_heads {
            total_heads * row_dim
        } else {
            row_dim
        };

        let pad_compressed = compressor.compress(self.pad_token_id);
        let seq = token_ids.len();
        let mut out = vec![0.0f32; seq * feat_dim];
        let mut row_tmp = vec![0.0f32; row_dim];

        for (t, &tok) in token_ids.iter().enumerate() {
            self.recent_compressed.push(compressor.compress(tok));
            let hist_len = self.recent_compressed.len();
            let dst_t = &mut out[t * feat_dim..(t + 1) * feat_dim];

            let mut products = [0i64; 16];
            let max_n = self.max_ngram_size.min(16);
            for shift in 0..max_n {
                let c_tok = if shift < hist_len {
                    self.recent_compressed[hist_len - 1 - shift]
                } else {
                    pad_compressed
                };
                products[shift] = c_tok.wrapping_mul(self.multipliers[shift]);
            }

            let mut rolling = products[0];
            let mut head_flat = 0usize;
            for order_idx in 0..(max_n - 1) {
                rolling ^= products[order_idx + 1];
                let u_rolling = rolling as u64;
                for _h in 0..self.n_heads_per_ngram {
                    let (prime, offset) = self.head_buckets[head_flat];
                    let hash_id = (u_rolling % prime.max(1)).wrapping_add(offset);
                    table.read_row(hash_id as usize, &mut row_tmp);
                    if concat_heads {
                        let base = head_flat * row_dim;
                        dst_t[base..base + row_dim].copy_from_slice(&row_tmp);
                    } else {
                        let scale = 1.0 / (total_heads as f32);
                        for (d, &v) in dst_t.iter_mut().zip(row_tmp.iter()) {
                            *d += v * scale;
                        }
                    }
                    head_flat += 1;
                }
            }
            if self.recent_compressed.len() > self.max_ngram_size * 2 {
                let drop_n = self.recent_compressed.len() - self.max_ngram_size;
                self.recent_compressed.drain(0..drop_n);
            }
        }
        Some((out, feat_dim))
    }

    /// Official DeepSeek-V4.1 per-HC-stream Engram forward pass (mutating `streams[seq, hc_mult, hidden_size]` in place):
    /// - `kv = wkv(embed(hash_ids))` split into `key[hc_mult, dim]` and `value[dim]`
    /// - `weight = q_weight * k_weight` (`[hc_mult, dim]`)
    /// - For each HC copy `c`: `dot = sum(h[c] * weight[c] * key[c]) * rstd(h[c]) * rstd(key[c]) / sqrt(dim)`
    /// - `gate[c] = sigmoid(copysign(sqrt(max(|dot|, clamp_value)), dot))`
    /// - `streams[t, c, d] += gate[c] * value[d]`
    pub fn forward_streams_inplace(
        &mut self,
        streams: &mut [f32],
        token_ids: &[u32],
        compressor: &EngramVocabCompressor,
        hidden_size: usize,
    ) {
        let Some((feats, feat_dim)) = self.gather_host_features(token_ids, compressor) else {
            return;
        };
        let seq = token_ids.len();
        let m = self.hc_mult;
        let inv_sqrt_d = (hidden_size as f32).sqrt().recip();

        // Official DeepSeek-V4.1 multi-stream path: `wkv` outputs `[(hc_mult + 1) * hidden_size]`
        if let Some(ref wkv) = self.wkv {
            let out_f = wkv.out_features();
            if wkv.in_features() == feat_dim && out_f == (m + 1) * hidden_size {
                let mut kv_buf = vec![0.0f32; seq * out_f];
                wkv.forward_batch(&feats, seq, &mut kv_buf, false);
                let qk_w = self.combined_qk_weight(hidden_size);
                for t in 0..seq {
                    let kv_t = &kv_buf[t * out_f..(t + 1) * out_f];
                    let keys_t = &kv_t[..m * hidden_size];
                    let val_t = &kv_t[m * hidden_size..(m + 1) * hidden_size];
                    for c in 0..m {
                        let h_c = &mut streams[(t * m + c) * hidden_size..(t * m + c + 1) * hidden_size];
                        let k_c = &keys_t[c * hidden_size..(c + 1) * hidden_size];
                        let w_c = &qk_w[c * hidden_size..(c + 1) * hidden_size];
                        let h_ss: f32 = h_c.iter().map(|&v| v * v).sum();
                        let k_ss: f32 = k_c.iter().map(|&v| v * v).sum();
                        let rstd_h = (h_ss / (hidden_size as f32) + self.rms_norm_eps).sqrt().recip();
                        let rstd_k = (k_ss / (hidden_size as f32) + self.rms_norm_eps).sqrt().recip();
                        let mut dot = 0.0f32;
                        for d in 0..hidden_size {
                            dot += h_c[d] * w_c[d] * k_c[d];
                        }
                        dot *= rstd_h * rstd_k * inv_sqrt_d;
                        let signed_sqrt = dot.abs().max(self.clamp_value).sqrt().copysign(dot);
                        let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
                        for (h_d, &v_d) in h_c.iter_mut().zip(val_t.iter()) {
                            *h_d += gate * v_d;
                        }
                    }
                }
                return;
            }
        }

        // Legacy fallback for synthetic checkpoints with single-key `wkv` (`2 * hidden_size`) or `wk`/`wv`
        let mut keys = vec![0.0f32; seq * hidden_size];
        let mut vals = vec![0.0f32; seq * hidden_size];
        if let Some(ref wkv) = self.wkv {
            let out_f = wkv.out_features();
            if out_f >= 2 * hidden_size && wkv.in_features() == feat_dim {
                let mut kv_buf = vec![0.0f32; seq * out_f];
                wkv.forward_batch(&feats, seq, &mut kv_buf, false);
                for t in 0..seq {
                    keys[t * hidden_size..(t + 1) * hidden_size]
                        .copy_from_slice(&kv_buf[t * out_f..t * out_f + hidden_size]);
                    vals[t * hidden_size..(t + 1) * hidden_size].copy_from_slice(
                        &kv_buf[t * out_f + hidden_size..t * out_f + 2 * hidden_size],
                    );
                }
            } else if out_f == hidden_size && wkv.in_features() == feat_dim {
                wkv.forward_batch(&feats, seq, &mut vals, false);
                keys.copy_from_slice(&vals);
            } else {
                return;
            }
        } else if let (Some(ref wk), Some(ref wv)) = (&self.wk, &self.wv) {
            if wk.in_features() != feat_dim || wv.in_features() != feat_dim {
                return;
            }
            wk.forward_batch(&feats, seq, &mut keys, false);
            wv.forward_batch(&feats, seq, &mut vals, false);
        } else if feat_dim == hidden_size {
            keys.copy_from_slice(&feats);
            vals.copy_from_slice(&feats);
        } else {
            return;
        }

        let mut h_norm = vec![0.0f32; hidden_size];
        let mut k_norm = vec![0.0f32; hidden_size];
        let mut delta = vec![0.0f32; seq * hidden_size];
        let inv_m = 1.0 / (m as f32);
        let mut collapsed = vec![0.0f32; hidden_size];

        for t in 0..seq {
            collapsed.fill(0.0);
            for c in 0..m {
                let h_c = &streams[(t * m + c) * hidden_size..(t * m + c + 1) * hidden_size];
                for (dst, &v) in collapsed.iter_mut().zip(h_c.iter()) {
                    *dst += v * inv_m;
                }
            }
            let k_t = &keys[t * hidden_size..(t + 1) * hidden_size];
            let v_t = &vals[t * hidden_size..(t + 1) * hidden_size];

            if let Some(ref nh) = self.norm_h {
                h_norm.copy_from_slice(&collapsed);
                nh.forward(&mut h_norm);
            } else {
                unit_rmsnorm(&collapsed, &mut h_norm, self.rms_norm_eps);
            }
            if let Some(ref nk) = self.norm_k {
                k_norm.copy_from_slice(k_t);
                nk.forward(&mut k_norm);
            } else {
                unit_rmsnorm(k_t, &mut k_norm, self.rms_norm_eps);
            }

            let dot = dense_dot_dense_simd(&h_norm, &k_norm) * inv_sqrt_d;
            let signed_sqrt = dot.abs().max(self.clamp_value).sqrt().copysign(dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            let out_t = &mut delta[t * hidden_size..(t + 1) * hidden_size];
            for (o, &vv) in out_t.iter_mut().zip(v_t.iter()) {
                *o = gate * vv;
            }
        }

        for t in 0..seq {
            let dt = &delta[t * hidden_size..(t + 1) * hidden_size];
            for c in 0..m {
                let dst = &mut streams[(t * m + c) * hidden_size..(t * m + c + 1) * hidden_size];
                for (o, &v) in dst.iter_mut().zip(dt.iter()) {
                    *o += v;
                }
            }
        }
    }
}

fn fallback_table_buckets(total_rows: u64, n_orders: usize, n_heads: usize) -> Vec<(u64, u64)> {
    let total_heads = n_orders * n_heads;
    let mut head_buckets = Vec::with_capacity(total_heads);
    if total_rows > 0 && total_heads > 0 {
        let approx_stride = (total_rows / total_heads as u64).max(3);
        let mut seen = HashSet::new();
        let mut offset = 0u64;
        for _ in 0..total_heads {
            let target = approx_stride
                .min(total_rows.saturating_sub(offset).max(3))
                .saturating_sub(1);
            let p = find_next_prime_strict(target, &mut seen).min(total_rows);
            let safe_off = if offset + p <= total_rows { offset } else { 0 };
            head_buckets.push((p, safe_off));
            offset = offset.saturating_add(p);
        }
    }
    head_buckets
}

#[inline]
fn unit_rmsnorm(x: &[f32], out: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = (ss / (x.len().max(1) as f32) + eps).sqrt().recip();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}

// ============================================================================
// DeepSeek-V4.1 RoPE + YaRN + Interleaved Complex Rotation Helpers
// ============================================================================

/// Return `(rope_theta, yarn_config)` for a layer given its `compress_ratio`:
/// - `compress_ratio == 0` (pure sliding window): `rope_theta`, NO YaRN
/// - `compress_ratio > 0`: `compress_rope_theta` (`160000`), WITH YaRN scaling
#[inline]
pub fn deepseek_layer_rope_params(
    config: &LlmConfig,
    ds: &DeepseekV41Config,
    compress_ratio: usize,
) -> (f32, Option<DeepseekRopeScalingConfig>) {
    if compress_ratio > 0 {
        (ds.compress_rope_theta, ds.rope_scaling.clone())
    } else {
        (config.rope_theta, None)
    }
}

/// Precompute `[max_seq, rotary_dim / 2]` `(cos, sin)` tables matching official
/// `model.py::precompute_freqs_cis` (with YaRN linear ramp when `yarn` is `Some`).
pub fn precompute_deepseek_rope_cos_sin(
    rotary_dim: usize,
    max_seq: usize,
    base: f32,
    yarn: Option<&DeepseekRopeScalingConfig>,
) -> (Vec<f32>, Vec<f32>) {
    let rdim = rotary_dim & !1;
    let half = rdim / 2;
    if half == 0 || max_seq == 0 {
        return (Vec::new(), Vec::new());
    }
    let base_f64 = base as f64;
    let dim_f = rdim as f64;
    let mut freqs = vec![0.0f64; half];
    for i in 0..half {
        freqs[i] = 1.0 / base_f64.powf((2 * i) as f64 / dim_f);
    }
    if let Some(ys) = yarn {
        if ys.original_max_position_embeddings > 0 && ys.factor > 1.0 {
            let orig = ys.original_max_position_embeddings as f64;
            let corrected_dim = |rotations: f64| -> f64 {
                dim_f * (orig / (rotations * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * base_f64.ln())
            };
            let low = corrected_dim(ys.beta_fast as f64).floor().max(0.0);
            let high = corrected_dim(ys.beta_slow as f64).ceil().min((rdim - 1) as f64);
            let span = (high - low).max(1e-3);
            let factor = ys.factor as f64;
            for (i, f) in freqs.iter_mut().enumerate() {
                let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *f = *f / factor * (1.0 - smooth) + *f * smooth;
            }
        }
    }
    let mut cos_tab = Vec::with_capacity(max_seq * half);
    let mut sin_tab = Vec::with_capacity(max_seq * half);
    for pos in 0..max_seq {
        let p = pos as f64;
        for &freq in &freqs {
            let (s, c) = (p * freq).sin_cos();
            cos_tab.push(c as f32);
            sin_tab.push(s as f32);
        }
    }
    (cos_tab, sin_tab)
}

/// Compute single-position `(cos, sin)` vectors of length `rotary_dim / 2` on the fly
/// (used on CPU when `pos` exceeds any cached table).
fn compute_rope_cos_sin_pos(
    rotary_dim: usize,
    pos: usize,
    base: f32,
    yarn: Option<&DeepseekRopeScalingConfig>,
) -> (Vec<f32>, Vec<f32>) {
    let rdim = rotary_dim & !1;
    let half = rdim / 2;
    let base_f64 = base as f64;
    let dim_f = rdim as f64;
    let mut freqs = vec![0.0f64; half];
    for i in 0..half {
        freqs[i] = 1.0 / base_f64.powf((2 * i) as f64 / dim_f);
    }
    if let Some(ys) = yarn {
        if ys.original_max_position_embeddings > 0 && ys.factor > 1.0 {
            let orig = ys.original_max_position_embeddings as f64;
            let corrected_dim = |rotations: f64| -> f64 {
                dim_f * (orig / (rotations * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * base_f64.ln())
            };
            let low = corrected_dim(ys.beta_fast as f64).floor().max(0.0);
            let high = corrected_dim(ys.beta_slow as f64).ceil().min((rdim - 1) as f64);
            let span = (high - low).max(1e-3);
            let factor = ys.factor as f64;
            for (i, f) in freqs.iter_mut().enumerate() {
                let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *f = *f / factor * (1.0 - smooth) + *f * smooth;
            }
        }
    }
    let p = pos as f64;
    let mut cos_v = Vec::with_capacity(half);
    let mut sin_v = Vec::with_capacity(half);
    for &freq in &freqs {
        let (s, c) = (p * freq).sin_cos();
        cos_v.push(c as f32);
        sin_v.push(s as f32);
    }
    (cos_v, sin_v)
}

/// Apply official DeepSeek-V4.1 **interleaved adjacent-pair** rotary embedding in-place to the
/// trailing `rotary_dim` elements of `vec` (`inverse = true` conjugates `freqs_cis`, i.e., `-sin`).
#[inline]
pub fn apply_rope_tail_interleaved_inplace(
    vec: &mut [f32],
    rotary_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
    inverse: bool,
) {
    let dim = vec.len();
    let rdim = rotary_dim.min(dim) & !1;
    let half = rdim / 2;
    if half == 0 {
        return;
    }
    let start = dim - rdim;
    for i in 0..half {
        let c = cos_row[i];
        let s = if inverse { -sin_row[i] } else { sin_row[i] };
        let x0 = vec[start + 2 * i];
        let x1 = vec[start + 2 * i + 1];
        vec[start + 2 * i] = x0 * c - x1 * s;
        vec[start + 2 * i + 1] = x0 * s + x1 * c;
    }
}

/// Level-1 two-level candidate block filter matching `model.py::select_candidate_blocks`:
/// scores each block of `block_size` compressed positions by its max logit, pins the newest
/// reachable block `(compress_len - 1) / block_size` to `+inf`, keeps `topk_blocks`, and returns
/// a per-position boolean keep mask of length `scores.len()`.
pub fn select_candidate_blocks_row(
    scores: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = scores.len();
    if width == 0 {
        return Vec::new();
    }
    if compress_len == 0 || topk_blocks == 0 || block_size == 0 {
        return vec![false; width];
    }
    let num_blocks = width.div_ceil(block_size);
    let mut block_scores: Vec<(usize, f32)> = Vec::with_capacity(num_blocks);
    let pinned_block = (compress_len - 1) / block_size;
    for b in 0..num_blocks {
        let lo = b * block_size;
        let hi = (lo + block_size).min(width);
        let mut mx = f32::NEG_INFINITY;
        for &v in &scores[lo..hi] {
            if v > mx {
                mx = v;
            }
        }
        if b == pinned_block {
            mx = f32::INFINITY;
        }
        block_scores.push((b, mx));
    }
    let k_sel = topk_blocks.min(num_blocks);
    if k_sel < num_blocks {
        block_scores.select_nth_unstable_by(k_sel - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
    }
    let mut keep = vec![false; width];
    for &(b, val) in &block_scores[..k_sel] {
        if val > f32::NEG_INFINITY {
            let lo = b * block_size;
            let hi = (lo + block_size).min(width);
            for slot in &mut keep[lo..hi] {
                *slot = true;
            }
        }
    }
    keep
}

// ============================================================================
// CSA2 Compressed Sparse Attention + Compressor + Hierarchical Sparse Indexer
// ============================================================================

/// Learned KV compressor (`attn.compressor`) on `kv_source_layers` (`[2, 8, 14, 20]`):
/// - `compress_ratio == 2` (layers 2, 8, 14): FP32 `wkv(x)` + `wgate(x)`, softmax-pooled per 2 tokens, then `norm`.
/// - `compress_ratio == 1` (layer 20): `norm(wkv(x))` directly (no `wgate`).
#[derive(Debug, Clone)]
pub struct DeepseekCompressor {
    pub compress_ratio: usize,
    pub head_dim: usize,
    pub wkv: Option<QuantLinear>,
    pub wgate: Option<QuantLinear>,
    pub norm: Option<RmsNorm>,
}

impl DeepseekCompressor {
    /// Process tokens `x[seq, hidden_size]` at absolute positions `start_pos .. start_pos + seq`,
    /// updating per-group partial state and returning every completed `(group_idx, pre_rope_latent[head_dim])`.
    pub fn forward_positions(
        &self,
        x: &[f32],
        seq: usize,
        _hidden_size: usize,
        start_pos: usize,
        partial_kv: &mut Vec<Vec<Vec<f32>>>,
        partial_score: &mut Vec<Vec<Vec<f32>>>,
    ) -> Vec<(usize, Vec<f32>)> {
        let ratio = self.compress_ratio.max(1);
        let Some(ref wkv) = self.wkv else {
            return Vec::new();
        };
        let hd = self.head_dim;
        let mut raw_kv = vec![0.0f32; seq * hd];
        wkv.forward_batch(x, seq, &mut raw_kv, false);

        if ratio == 1 {
            let mut completed = Vec::with_capacity(seq);
            for t in 0..seq {
                let mut lat = raw_kv[t * hd..(t + 1) * hd].to_vec();
                if let Some(ref norm) = self.norm {
                    if norm.weight.len() == hd {
                        norm.forward(&mut lat);
                    }
                }
                completed.push((start_pos + t, lat));
            }
            return completed;
        }

        let mut raw_score = vec![0.0f32; seq * hd];
        if let Some(ref wgate) = self.wgate {
            wgate.forward_batch(x, seq, &mut raw_score, false);
        }

        let mut completed = Vec::new();
        for t in 0..seq {
            let pos = start_pos + t;
            let g = pos / ratio;
            let slot = pos % ratio;
            if partial_kv.len() <= g {
                partial_kv.resize_with(g + 1, || vec![vec![0.0f32; hd]; ratio]);
                partial_score.resize_with(g + 1, || vec![vec![f32::NEG_INFINITY; hd]; ratio]);
            }
            partial_kv[g][slot].copy_from_slice(&raw_kv[t * hd..(t + 1) * hd]);
            partial_score[g][slot].copy_from_slice(&raw_score[t * hd..(t + 1) * hd]);

            if slot + 1 == ratio {
                // Softmax-pool over `s in 0..ratio` independently for each feature `d in 0..hd`.
                let mut lat = vec![0.0f32; hd];
                for d in 0..hd {
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..ratio {
                        mx = mx.max(partial_score[g][s][d]);
                    }
                    let mut denom = 0.0f32;
                    let mut num = 0.0f32;
                    for s in 0..ratio {
                        let w = (partial_score[g][s][d] - mx).exp();
                        denom += w;
                        num += w * partial_kv[g][s][d];
                    }
                    lat[d] = if denom > 0.0 { num / denom } else { 0.0 };
                }
                if let Some(ref norm) = self.norm {
                    if norm.weight.len() == hd {
                        norm.forward(&mut lat);
                    }
                }
                completed.push((g, lat));
            }
        }
        completed
    }
}

/// Lightweight hierarchical sparse indexer (scores compressed KV entries to select top-K).
#[derive(Debug, Clone)]
pub struct DeepseekSparseIndexer {
    pub wq_b: Option<QuantLinear>,
    pub wk: Option<QuantLinear>,
    pub weights: Option<QuantLinear>,
    pub k_norm: Option<RmsNorm>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
}

/// Output projection supporting either grouped low-rank `(wo_a, wo_b)` (`o_groups=8`, `o_lora_rank=1024`)
/// or standard single-matrix `wo` / `o_proj`.
#[derive(Debug, Clone)]
pub enum DeepseekOutProj {
    Factorized {
        /// Either full `[o_groups * o_lora_rank, num_heads * v_dim]` or grouped block-diagonal
        /// `[o_groups * o_lora_rank, (num_heads / o_groups) * v_dim]`.
        wo_a: QuantLinear,
        wo_b: QuantLinear,
        o_groups: usize,
        o_lora_rank: usize,
    },
    Dense(QuantLinear),
}

impl DeepseekOutProj {
    pub fn forward_batch(&self, x: &[f32], seq: usize, hidden_size: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * hidden_size];
        match self {
            Self::Dense(w) => {
                w.forward_batch(x, seq, &mut out, false);
            }
            Self::Factorized {
                wo_a,
                wo_b,
                o_groups,
                o_lora_rank,
            } => {
                let in_total = x.len() / seq.max(1);
                if *o_groups > 1
                    && in_total.is_multiple_of(*o_groups)
                    && wo_a.in_features() == in_total / *o_groups
                {
                    // Grouped block-diagonal `wo_a`: evaluate ONLY rows `[g * g_out .. (g+1) * g_out]`!
                    let g_in = in_total / *o_groups;
                    let g_out = (*o_lora_rank).min(wo_a.out_features() / (*o_groups).max(1));
                    let total_mid = (*o_groups) * g_out;
                    let mut mid_buf = vec![0.0f32; seq * total_mid];
                    for t in 0..seq {
                        for g in 0..*o_groups {
                            let gx = &x[t * in_total + g * g_in..t * in_total + (g + 1) * g_in];
                            let dst = &mut mid_buf
                                [t * total_mid + g * g_out..t * total_mid + (g + 1) * g_out];
                            wo_a.forward_row_range(gx, g * g_out, dst);
                        }
                    }
                    wo_b.forward_batch(&mid_buf, seq, &mut out, false);
                } else if wo_a.in_features() == in_total {
                    // Direct matrix multiply `[o_mid, in_total]` -> `[hidden, o_mid]`
                    let mid = wo_a.out_features();
                    let mut mid_buf = vec![0.0f32; seq * mid];
                    wo_a.forward_batch(x, seq, &mut mid_buf, false);
                    wo_b.forward_batch(&mid_buf, seq, &mut out, false);
                }
            }
        }
        out
    }

}

/// DeepSeek-V4.1 CSA2 attention layer.
#[derive(Debug, Clone)]
pub struct DeepseekCsa2Attention {
    pub layer_idx: usize,
    pub mode: Csa2LayerMode,
    /// Compression ratio for this layer (`0` = pure sliding window, `2` or `1` = window + compressed).
    pub compress_ratio: usize,
    /// Whether this layer owns & updates the shared compressed KV cache (`kv_source_layers`).
    pub is_kv_source: bool,
    /// Whether this layer runs its own sparse indexer (`index_source_layers`).
    pub is_index_source: bool,
    /// Layer index owning the shared compressed KV cache read by this layer.
    pub kv_source_layer: usize,
    /// Layer index owning the sparse top-K indices read by this layer.
    pub index_source_layer: usize,
    /// Level-1 two-level candidate block filtering (`candidate_source_layer_id = 20`).
    pub is_candidate_source: bool,
    pub uses_candidates: bool,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub v_dim: usize,
    pub qk_rope_head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rope_scaling: Option<DeepseekRopeScalingConfig>,
    pub rms_norm_eps: f32,

    /// Per-head FP32 attention sink logit (`attn.attn_sink`, `[num_heads]`).
    pub attn_sink: Option<Vec<f32>>,
    // Query path: x -> wq_a -> q_norm -> wq_b
    pub wq_a: Option<QuantLinear>,
    pub q_norm: Option<RmsNorm>,
    pub wq_b: Option<QuantLinear>,
    /// Optional fused query+KV down-projection (`wqkv_a`).
    pub wqkv_a: Option<QuantLinear>,
    /// Own sliding-window KV projection (`wkv` + `kv_norm`, present on ALL 40 layers!).
    pub wkv: Option<QuantLinear>,
    pub kv_norm: Option<RmsNorm>,
    /// Learned KV compressor (present on `is_kv_source` layers: `[2, 8, 14, 20]`).
    pub compressor: Option<DeepseekCompressor>,
    /// Hierarchical sparse indexer (present on `is_index_source` layers).
    pub indexer: Option<DeepseekSparseIndexer>,
    /// Output projection (`wo_a` + `wo_b` or dense `o_proj`/`wo`).
    pub out_proj: DeepseekOutProj,
}

/// Cross-layer shared KV + sliding-window KV + compressor state + sparse index cache for DeepSeek-V4.1 CSA2.
#[derive(Debug, Clone)]
pub struct DeepseekCsa2Cache {
    /// Per-layer own sliding-window KV cache (`[seq_len * head_dim]`, ALL layers!).
    pub window_kv: Vec<Vec<f32>>,
    /// Per-layer shared compressed KV latent cache (`[(seq_len / ratio) * head_dim]`, `kv_source_layers`).
    pub compress_kv: Vec<Vec<f32>>,
    /// Per-layer partial compressor raw `wkv(x)` state (`[group][slot][head_dim]`) for exact arbitrary `start_pos`/`truncate`.
    pub compressor_partial_kv: Vec<Vec<Vec<Vec<f32>>>>,
    /// Per-layer partial compressor raw `wgate(x)` state (`[group][slot][head_dim]`).
    pub compressor_partial_score: Vec<Vec<Vec<Vec<f32>>>>,
    /// Per-layer indexer key cache (`[(seq_len / ratio) * index_head_dim]`, `kv_source_layers`).
    pub indexer_keys: Vec<Vec<f32>>,
    /// Level-1 candidate block mask published by `candidate_source_layer_id` for the current step (`[seq][compress_len]`).
    pub candidates: Vec<Vec<bool>>,
    /// Per-layer cached sparse top-K compressed indices for the current step (`[seq_q][<= index_topk]`).
    pub last_topk_indices: Vec<Vec<Vec<usize>>>,
    pub current_len: usize,
}

impl DeepseekCsa2Cache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            window_kv: vec![Vec::new(); num_layers],
            compress_kv: vec![Vec::new(); num_layers],
            compressor_partial_kv: vec![Vec::new(); num_layers],
            compressor_partial_score: vec![Vec::new(); num_layers],
            indexer_keys: vec![Vec::new(); num_layers],
            candidates: Vec::new(),
            last_topk_indices: vec![Vec::new(); num_layers],
            current_len: 0,
        }
    }

    pub fn reset(&mut self) {
        for v in &mut self.window_kv {
            v.clear();
        }
        for v in &mut self.compress_kv {
            v.clear();
        }
        for v in &mut self.compressor_partial_kv {
            v.clear();
        }
        for v in &mut self.compressor_partial_score {
            v.clear();
        }
        for v in &mut self.indexer_keys {
            v.clear();
        }
        self.candidates.clear();
        for v in &mut self.last_topk_indices {
            v.clear();
        }
        self.current_len = 0;
    }
}

impl DeepseekCsa2Attention {
    pub fn forward_batch(
        &self,
        x: &[f32],
        seq: usize,
        hidden_size: usize,
        start_pos: usize,
        cache: &mut DeepseekCsa2Cache,
    ) -> Vec<f32> {
        let hd = self.head_dim;
        let rd = self.qk_rope_head_dim;
        let end_pos = start_pos + seq;

        // Precompute cos/sin for query positions `start_pos..end_pos`.
        let mut q_cos: Vec<Vec<f32>> = Vec::with_capacity(seq);
        let mut q_sin: Vec<Vec<f32>> = Vec::with_capacity(seq);
        for t in 0..seq {
            let (c, s) = compute_rope_cos_sin_pos(
                rd,
                start_pos + t,
                self.rope_theta,
                self.rope_scaling.as_ref(),
            );
            q_cos.push(c);
            q_sin.push(s);
        }

        // 1. Compute q_latent (`wq_a`) and own sliding-window KV (`wkv` on ALL layers!).
        let (q_latent, q_rank, kv_win_opt) = if let Some(ref wqkv) = self.wqkv_a {
            let total_out = wqkv.out_features();
            let q_r = total_out.saturating_sub(hd);
            let mut fused = vec![0.0f32; seq * total_out];
            wqkv.forward_batch(x, seq, &mut fused, false);
            let mut ql = vec![0.0f32; seq * q_r];
            let mut kvl = vec![0.0f32; seq * hd];
            for t in 0..seq {
                ql[t * q_r..(t + 1) * q_r]
                    .copy_from_slice(&fused[t * total_out..t * total_out + q_r]);
                kvl[t * hd..(t + 1) * hd]
                    .copy_from_slice(&fused[t * total_out + q_r..t * total_out + q_r + hd]);
            }
            (ql, q_r, Some(kvl))
        } else {
            let (ql, qr) = if let Some(ref wqa) = self.wq_a {
                let qr = wqa.out_features();
                let mut buf = vec![0.0f32; seq * qr];
                wqa.forward_batch(x, seq, &mut buf, false);
                (buf, qr)
            } else {
                (x.to_vec(), hidden_size)
            };
            let kvl = self.wkv.as_ref().map(|wkv| {
                let kv_out = wkv.out_features();
                let mut buf = vec![0.0f32; seq * kv_out];
                wkv.forward_batch(x, seq, &mut buf, false);
                buf
            });
            (ql, qr, kvl)
        };

        // 2. Apply q_norm -> wq_b -> interleaved tail RoPE on `q[seq, num_heads, head_dim]`.
        let mut q_normed = q_latent;
        if let Some(ref qn) = self.q_norm {
            if qn.weight.len() == q_rank {
                for t in 0..seq {
                    qn.forward(&mut q_normed[t * q_rank..(t + 1) * q_rank]);
                }
            }
        }
        let q_total_dim = self.num_heads * hd;
        let mut q = vec![0.0f32; seq * q_total_dim];
        if let Some(ref wqb) = self.wq_b {
            if wqb.out_features() == q_total_dim && wqb.in_features() == q_rank {
                wqb.forward_batch(&q_normed, seq, &mut q, false);
            }
        }
        for t in 0..seq {
            for h in 0..self.num_heads {
                let q_vec = &mut q[(t * self.num_heads + h) * hd..(t * self.num_heads + h + 1) * hd];
                apply_rope_tail_interleaved_inplace(q_vec, rd, &q_cos[t], &q_sin[t], false);
            }
        }

        // 3. Own sliding-window KV (`kv_norm -> interleaved tail RoPE -> window_kv[layer_idx]`) on ALL layers!
        if let Some(mut kvl) = kv_win_opt {
            let kv_raw_dim = kvl.len() / seq.max(1);
            let kv_store = &mut cache.window_kv[self.layer_idx];
            if kv_store.len() < end_pos * hd {
                kv_store.resize(end_pos * hd, 0.0);
            }
            for t in 0..seq {
                let src = &mut kvl[t * kv_raw_dim..(t + 1) * kv_raw_dim];
                if let Some(ref kvn) = self.kv_norm {
                    let nd = kvn.weight.len();
                    if nd <= kv_raw_dim {
                        kvn.forward(&mut src[..nd]);
                    }
                }
                apply_rope_tail_interleaved_inplace(src, rd, &q_cos[t], &q_sin[t], false);
                let dst_base = (start_pos + t) * hd;
                let copy_n = kv_raw_dim.min(hd);
                kv_store[dst_base..dst_base + copy_n].copy_from_slice(&src[..copy_n]);
                if copy_n < hd {
                    kv_store[dst_base + copy_n..dst_base + hd].fill(0.0);
                }
            }
        }

        // 4. Shared compressed KV + Compressor + Sparse Indexer (when `compress_ratio > 0`).
        let kv_src = self.kv_source_layer;
        let has_compress = self.compress_ratio > 0;
        if has_compress {
            let ratio = self.compress_ratio;
            let total_compress_len = end_pos / ratio;

            // 4a. If this layer is a `kv_source`, run Compressor (or direct fallback if no compressor
            //     weights in synthetic tests), build pre-RoPE indexer keys, then RoPE + write `compress_kv`!
            if self.is_kv_source {
                let completed: Vec<(usize, Vec<f32>)> = if let Some(ref comp) = self.compressor {
                    if comp.wkv.is_some() {
                        comp.forward_positions(
                            x,
                            seq,
                            hidden_size,
                            start_pos,
                            &mut cache.compressor_partial_kv[self.layer_idx],
                            &mut cache.compressor_partial_score[self.layer_idx],
                        )
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };

                if !completed.is_empty() {
                    let comp_store = &mut cache.compress_kv[self.layer_idx];
                    if comp_store.len() < total_compress_len * hd {
                        comp_store.resize(total_compress_len * hd, 0.0);
                    }
                    let ik_store = &mut cache.indexer_keys[self.layer_idx];
                    for (g, mut lat) in completed {
                        let group_pos = g * ratio;
                        let (g_cos, g_sin) = compute_rope_cos_sin_pos(
                            rd,
                            group_pos,
                            self.rope_theta,
                            self.rope_scaling.as_ref(),
                        );
                        // Indexer `wk` reads PRE-RoPE compressed latent!
                        if let Some(ref idx) = self.indexer {
                            if let Some(ref wk) = idx.wk {
                                let kdim = wk.out_features();
                                let mut ik = vec![0.0f32; kdim];
                                if wk.in_features() == lat.len() {
                                    wk.forward_row(&lat, &mut ik);
                                }
                                if let Some(ref kn) = idx.k_norm {
                                    if kn.weight.len() == kdim {
                                        kn.forward(&mut ik);
                                    }
                                }
                                apply_rope_tail_interleaved_inplace(
                                    &mut ik,
                                    rd.min(kdim),
                                    &g_cos,
                                    &g_sin,
                                    false,
                                );
                                if ik_store.len() < (g + 1) * kdim {
                                    ik_store.resize((g + 1) * kdim, 0.0);
                                }
                                ik_store[g * kdim..(g + 1) * kdim].copy_from_slice(&ik);
                            }
                        }
                        // Rotate compressed latent at `group_pos = g * ratio` and store into `compress_kv`!
                        apply_rope_tail_interleaved_inplace(&mut lat, rd, &g_cos, &g_sin, false);
                        comp_store[g * hd..(g + 1) * hd].copy_from_slice(&lat[..hd]);
                    }
                }
            }

            // 4b. If this layer is an `index_source`, compute top-K compressed positions per query!
            if self.is_index_source {
                if total_compress_len == 0 {
                    cache.last_topk_indices[self.layer_idx] = vec![Vec::new(); seq];
                    if self.is_candidate_source {
                        cache.candidates = vec![Vec::new(); seq];
                    }
                } else if let Some(ref idx) = self.indexer {
                    let ik_buf = &cache.indexer_keys[kv_src];
                    let kdim = idx.head_dim.max(1);
                    let n_ik = (ik_buf.len() / kdim).min(total_compress_len);
                    if let Some(ref wqb_idx) = idx.wq_b {
                        if n_ik > 0 && wqb_idx.in_features() == q_rank {
                            let iq_out = wqb_idx.out_features();
                            let mut iq = vec![0.0f32; seq * iq_out];
                            wqb_idx.forward_batch(&q_normed, seq, &mut iq, false);
                            let ih_count = (iq_out / kdim).max(1);

                            // Apply interleaved tail RoPE to indexer queries at `start_pos + t`!
                            for t in 0..seq {
                                for h in 0..ih_count {
                                    let qv = &mut iq
                                        [t * iq_out + h * kdim..t * iq_out + (h + 1) * kdim];
                                    apply_rope_tail_interleaved_inplace(
                                        qv,
                                        rd.min(kdim),
                                        &q_cos[t],
                                        &q_sin[t],
                                        false,
                                    );
                                }
                            }

                            // weights = weights_proj(x) * (index_head_dim^-0.5 * index_n_heads^-0.5)
                            let w_scale = (kdim as f32).sqrt().recip()
                                * (ih_count as f32).sqrt().recip();
                            let mut h_weights = vec![w_scale; seq * ih_count];
                            if let Some(ref ww) = idx.weights {
                                if ww.in_features() == hidden_size && ww.out_features() == ih_count {
                                    ww.forward_batch(x, seq, &mut h_weights, false);
                                    for w in &mut h_weights {
                                        *w *= w_scale;
                                    }
                                }
                            }

                            let mut per_q_indices = Vec::with_capacity(seq);
                            let mut next_candidates = if self.is_candidate_source {
                                Vec::with_capacity(seq)
                            } else {
                                Vec::new()
                            };

                            for t in 0..seq {
                                let q_pos = start_pos + t;
                                let q_comp_len = ((q_pos + 1) / ratio).min(n_ik);
                                let mut scores = vec![f32::NEG_INFINITY; n_ik];
                                for ki in 0..q_comp_len {
                                    let kv = &ik_buf[ki * kdim..(ki + 1) * kdim];
                                    let mut total_s = 0.0f32;
                                    for h in 0..ih_count {
                                        let qv = &iq
                                            [t * iq_out + h * kdim..t * iq_out + (h + 1) * kdim];
                                        let dot = dense_dot_dense_simd(qv, kv).max(0.0);
                                        total_s += h_weights[t * ih_count + h] * dot;
                                    }
                                    scores[ki] = total_s;
                                }

                                if self.is_candidate_source {
                                    let keep = select_candidate_blocks_row(
                                        &scores,
                                        q_comp_len,
                                        self.candidate_topk_blocks,
                                        self.candidate_block_size,
                                    );
                                    next_candidates.push(keep);
                                } else if self.uses_candidates {
                                    if let Some(keep) = cache.candidates.get(t) {
                                        for (ki, sc) in scores.iter_mut().enumerate() {
                                            if !keep.get(ki).copied().unwrap_or(false) {
                                                *sc = f32::NEG_INFINITY;
                                            }
                                        }
                                    }
                                }

                                if q_comp_len == 0 {
                                    per_q_indices.push(Vec::new());
                                } else {
                                    let topk = idx.topk.min(n_ik);
                                    let mut indexed: Vec<(usize, f32)> = scores
                                        .iter()
                                        .copied()
                                        .enumerate()
                                        .collect();
                                    if topk > 0 && topk < indexed.len() {
                                        indexed.select_nth_unstable_by(topk - 1, |a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                    }
                                    let mut chosen: Vec<usize> = indexed[..topk]
                                        .iter()
                                        .filter(|&&(i, v)| i < q_comp_len && v > f32::NEG_INFINITY)
                                        .map(|&(i, _)| i)
                                        .collect();
                                    chosen.sort_unstable();
                                    per_q_indices.push(chosen);
                                }
                            }
                            if self.is_candidate_source {
                                cache.candidates = next_candidates;
                            }
                            cache.last_topk_indices[self.layer_idx] = per_q_indices;
                        }
                    }
                }
            }
        }

        // 5. Execute dual-source attention over:
        //    (a) THIS layer's own sliding-window KV `[max(0, q_pos+1-window)..=q_pos]`, AND
        //    (b) Shared compressed KV `compress_kv[kv_source_layer]` at `last_topk_indices[index_source_layer][t]`
        //    plus per-head FP32 `attn_sink`!
        let win_kv_buf = &cache.window_kv[self.layer_idx];
        let l_win = win_kv_buf.len() / hd.max(1);
        let comp_kv_buf = &cache.compress_kv[kv_src];
        let l_comp = if has_compress {
            comp_kv_buf.len() / hd.max(1)
        } else {
            0
        };
        let sparse_ref = if has_compress && l_comp > 0 {
            let candidate = &cache.last_topk_indices[self.index_source_layer];
            if candidate.len() == seq {
                Some(candidate.as_slice())
            } else {
                None
            }
        } else {
            None
        };

        let mut attn_out = vec![0.0f32; seq * self.num_heads * self.v_dim];
        if l_win > 0 || l_comp > 0 {
            let scale = (hd as f32).sqrt().recip();
            let num_heads = self.num_heads;
            let v_dim = self.v_dim;
            let sliding_window = self.sliding_window;
            let sink_ref = self.attn_sink.as_deref();

            let run_head = |(th_idx, ov): (usize, &mut [f32])| {
                let t = th_idx / num_heads;
                let h = th_idx % num_heads;
                let q_pos = start_pos + t;
                let max_win = (q_pos + 1).min(l_win);
                let win_start = if sliding_window > 0 {
                    max_win.saturating_sub(sliding_window)
                } else {
                    0
                };
                let qv = &q[(t * num_heads + h) * hd..(t * num_heads + h + 1) * hd];

                // `(is_compress, idx, score)`
                let mut scores_buf: Vec<(bool, usize, f32)> = Vec::new();
                scores_buf.reserve(
                    max_win.saturating_sub(win_start)
                        + sparse_ref.map_or(0, |sp| sp[t].len()),
                );
                for ki in win_start..max_win {
                    let kvv = &win_kv_buf[ki * hd..(ki + 1) * hd];
                    scores_buf.push((false, ki, dense_dot_dense_simd(qv, kvv) * scale));
                }
                if let Some(sparse_lists) = sparse_ref {
                    for &ci in &sparse_lists[t] {
                        if ci < l_comp {
                            let kvv = &comp_kv_buf[ci * hd..(ci + 1) * hd];
                            scores_buf.push((true, ci, dense_dot_dense_simd(qv, kvv) * scale));
                        }
                    }
                }

                let sink_opt = sink_ref.and_then(|s| s.get(h).copied());
                if scores_buf.is_empty() && sink_opt.is_none() {
                    return;
                }
                let mut m_max = scores_buf
                    .iter()
                    .map(|s| s.2)
                    .fold(f32::NEG_INFINITY, f32::max);
                if let Some(sink) = sink_opt {
                    m_max = m_max.max(sink);
                }
                let mut denom = 0.0f32;
                for s in &mut scores_buf {
                    s.2 = (s.2 - m_max).exp();
                    denom += s.2;
                }
                if let Some(sink) = sink_opt {
                    denom += (sink - m_max).exp();
                }
                let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for &(is_comp, idx, w) in &scores_buf {
                    let p = w * inv_d;
                    let vv = if is_comp {
                        &comp_kv_buf[idx * hd..idx * hd + v_dim]
                    } else {
                        &win_kv_buf[idx * hd..idx * hd + v_dim]
                    };
                    for (o, &v) in ov.iter_mut().zip(vv.iter()) {
                        *o += p * v;
                    }
                }
            };

            #[cfg(feature = "parallel")]
            if seq * num_heads >= 4 {
                attn_out
                    .par_chunks_mut(v_dim)
                    .enumerate()
                    .for_each(run_head);
            } else {
                attn_out.chunks_mut(v_dim).enumerate().for_each(run_head);
            }
            #[cfg(not(feature = "parallel"))]
            attn_out.chunks_mut(v_dim).enumerate().for_each(run_head);
        }

        // 6. Apply INVERSE interleaved tail RoPE to `attn_out[..., -qk_rope_head_dim:]` before `out_proj`!
        if self.v_dim == hd && rd > 0 {
            for t in 0..seq {
                for h in 0..self.num_heads {
                    let ov = &mut attn_out[(t * self.num_heads + h) * hd
                        ..(t * self.num_heads + h + 1) * hd];
                    apply_rope_tail_interleaved_inplace(ov, rd, &q_cos[t], &q_sin[t], true);
                }
            }
        }

        // 7. Grouped block-diagonal `wo_a` -> `wo_b` (or dense `o_proj`).
        self.out_proj.forward_batch(&attn_out, seq, hidden_size)
    }
}

// ============================================================================
// DeepSeek-V4.1 Sparse Mixture-of-Experts (MXFP4 Routed + Shared + Clamped SwiGLU)
// ============================================================================

/// Single expert (or shared/dense) SwiGLU MLP with optional `swiglu_limit = 10.0`
/// and optional predictor-free CATS activation sparsity (`cats_keep_ratio < 1.0`).
#[derive(Debug, Clone)]
pub struct DeepseekExpertMlp {
    pub gate_proj: Option<QuantLinear>,
    pub up_proj: Option<QuantLinear>,
    /// Optional fused `[2 * inter, hidden]` projection (`gate_up_proj`).
    pub gate_up_proj: Option<QuantLinear>,
    pub down_proj: QuantLinear,
    pub swiglu_limit: f32,
    /// CATS keep ratio in `(0.0, 1.0]`: `1.0` = exact dense (default); `< 1.0` skips pruned
    /// `up_proj` rows and `down_proj` columns!
    pub cats_keep_ratio: f32,
}

impl DeepseekExpertMlp {
    /// Total heap RAM bytes occupied by this expert's weight projections.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.gate_proj.as_ref().map_or(0, QuantLinear::memory_bytes)
            + self.up_proj.as_ref().map_or(0, QuantLinear::memory_bytes)
            + self.gate_up_proj.as_ref().map_or(0, QuantLinear::memory_bytes)
            + self.down_proj.memory_bytes()
    }

    /// Total disk-mmap bytes backed by OS memory-mapped safetensors pages.
    #[inline]
    pub fn disk_bytes(&self) -> usize {
        self.gate_proj.as_ref().map_or(0, QuantLinear::disk_bytes)
            + self.up_proj.as_ref().map_or(0, QuantLinear::disk_bytes)
            + self.gate_up_proj.as_ref().map_or(0, QuantLinear::disk_bytes)
            + self.down_proj.disk_bytes()
    }

    /// Returns `true` if any projection in this expert is zero-copy disk-mmap backed.
    #[inline]
    pub fn has_mmap_weights(&self) -> bool {
        self.gate_proj.as_ref().is_some_and(QuantLinear::is_mmap)
            || self.up_proj.as_ref().is_some_and(QuantLinear::is_mmap)
            || self.gate_up_proj.as_ref().is_some_and(QuantLinear::is_mmap)
            || self.down_proj.is_mmap()
    }

    /// Advise the OS to asynchronously prefetch all disk-mmap tensors of this expert.
    #[cfg(feature = "native-io")]
    #[inline]
    pub fn advise_willneed(&self) {
        if let Some(ref w) = self.gate_proj {
            w.advise_willneed();
        }
        if let Some(ref w) = self.up_proj {
            w.advise_willneed();
        }
        if let Some(ref w) = self.gate_up_proj {
            w.advise_willneed();
        }
        self.down_proj.advise_willneed();
    }

    /// Collect all backing zero-copy [`MmapTensorRef`] handles of this expert for async prefetch.
    #[cfg(feature = "native-io")]
    pub fn collect_mmap_refs(&self) -> Vec<MmapTensorRef> {
        let mut refs = Vec::new();
        if let Some(ref w) = self.gate_proj {
            w.collect_mmap_refs(&mut refs);
        }
        if let Some(ref w) = self.up_proj {
            w.collect_mmap_refs(&mut refs);
        }
        if let Some(ref w) = self.gate_up_proj {
            w.collect_mmap_refs(&mut refs);
        }
        self.down_proj.collect_mmap_refs(&mut refs);
        refs
    }

    /// Materialize any disk-mmap projections into contiguous aligned host RAM.
    pub fn materialize_to_ram(&self) -> Self {
        Self {
            gate_proj: self.gate_proj.as_ref().map(QuantLinear::materialize_to_ram),
            up_proj: self.up_proj.as_ref().map(QuantLinear::materialize_to_ram),
            gate_up_proj: self.gate_up_proj.as_ref().map(QuantLinear::materialize_to_ram),
            down_proj: self.down_proj.materialize_to_ram(),
            swiglu_limit: self.swiglu_limit,
            cats_keep_ratio: self.cats_keep_ratio,
        }
    }

    /// Quantize all linear projections in this expert to Leech $\Lambda_{24}$ format,
    /// returning `(tensors_quantized, bytes_before, bytes_after)`.
    pub fn quantize_to_leech(&mut self, bits: LeechBits, hadamard_block: usize) -> (usize, usize, usize) {
        let mut count = 0usize;
        let mut before = 0usize;
        let mut after = 0usize;
        for opt in [&mut self.gate_proj, &mut self.up_proj, &mut self.gate_up_proj] {
            if let Some(ref mut w) = opt {
                if w.out_features() > 0 && w.in_features() > 0 {
                    before += w.memory_bytes() + w.disk_bytes();
                    *w = w.quantize_to_leech(bits, hadamard_block);
                    after += w.memory_bytes();
                    count += 1;
                }
            }
        }
        if self.down_proj.out_features() > 0 && self.down_proj.in_features() > 0 {
            before += self.down_proj.memory_bytes() + self.down_proj.disk_bytes();
            self.down_proj = self.down_proj.quantize_to_leech(bits, hadamard_block);
            after += self.down_proj.memory_bytes();
            count += 1;
        }
        (count, before, after)
    }

    pub fn forward_row(&self, x: &[f32], out: &mut [f32]) {
        let inter = self.down_proj.in_features();
        let use_cats = self.cats_keep_ratio > 0.0 && self.cats_keep_ratio < 1.0 && inter >= 16;
        let mut act = vec![0.0f32; inter];

        if let Some(ref gu) = self.gate_up_proj {
            let mut both = vec![0.0f32; 2 * inter];
            gu.forward_row(x, &mut both);
            swiglu_clamped_slice(&both[..inter], &both[inter..], &mut act, self.swiglu_limit);
            if use_cats {
                let mut active = Vec::new();
                if select_teal_active_indices(&act, 0.0, self.cats_keep_ratio, &mut active) {
                    self.down_proj.forward_row_sparse_cols(&act, &active, out);
                    return;
                }
            }
        } else if let (Some(ref g), Some(ref u)) = (&self.gate_proj, &self.up_proj) {
            let mut gb = vec![0.0f32; inter];
            g.forward_row(x, &mut gb);
            if use_cats {
                // True predictor-free CATS: threshold `silu(min(gate, limit))`, then run ONLY
                // active rows of `up_proj` and active columns of `down_proj`!
                let lim = self.swiglu_limit;
                let mut silu_g = vec![0.0f32; inter];
                for (dst, &gv) in silu_g.iter_mut().zip(gb.iter()) {
                    let gc = if lim > 0.0 && lim.is_finite() { gv.min(lim) } else { gv };
                    *dst = gc / (1.0 + (-gc).exp());
                }
                let mut active = Vec::new();
                if select_teal_active_indices(&silu_g, 0.0, self.cats_keep_ratio, &mut active) {
                    let mut up_vals = vec![0.0f32; active.len()];
                    u.forward_row_subset(x, &active, &mut up_vals);
                    for (&idx, &uv) in active.iter().zip(up_vals.iter()) {
                        let uc = if lim > 0.0 && lim.is_finite() {
                            uv.clamp(-lim, lim)
                        } else {
                            uv
                        };
                        act[idx] = silu_g[idx] * uc;
                    }
                    self.down_proj.forward_row_sparse_cols(&act, &active, out);
                    return;
                }
            }
            let mut ub = vec![0.0f32; inter];
            u.forward_row(x, &mut ub);
            swiglu_clamped_slice(&gb, &ub, &mut act, self.swiglu_limit);
        } else {
            out.fill(0.0);
            return;
        }
        self.down_proj.forward_row(&act, out);
    }

    pub fn forward_batch(&self, x: &[f32], seq: usize, out: &mut [f32], add_c: bool) {
        let in_f = self
            .gate_proj
            .as_ref()
            .or(self.gate_up_proj.as_ref())
            .map_or(0, QuantLinear::in_features);
        let inter = self.down_proj.in_features();
        let out_f = self.down_proj.out_features();
        if seq == 0 || in_f == 0 || inter == 0 || out_f == 0 {
            if !add_c {
                out.fill(0.0);
            }
            return;
        }
        // True batched GEMM (hits Apple Accelerate AMX BLAS for seq >= 4!) when dense.
        if seq >= 2 && (self.cats_keep_ratio >= 1.0 || self.cats_keep_ratio <= 0.0) {
            let mut act = vec![0.0f32; seq * inter];
            if let Some(ref gu) = self.gate_up_proj {
                let mut both = vec![0.0f32; seq * 2 * inter];
                gu.forward_batch(x, seq, &mut both, false);
                for t in 0..seq {
                    let row = &both[t * 2 * inter..(t + 1) * 2 * inter];
                    swiglu_clamped_slice(
                        &row[..inter],
                        &row[inter..],
                        &mut act[t * inter..(t + 1) * inter],
                        self.swiglu_limit,
                    );
                }
            } else if let (Some(ref g), Some(ref u)) = (&self.gate_proj, &self.up_proj) {
                let mut gb = vec![0.0f32; seq * inter];
                let mut ub = vec![0.0f32; seq * inter];
                g.forward_batch(x, seq, &mut gb, false);
                u.forward_batch(x, seq, &mut ub, false);
                swiglu_clamped_slice(&gb, &ub, &mut act, self.swiglu_limit);
            } else {
                if !add_c {
                    out.fill(0.0);
                }
                return;
            }
            self.down_proj.forward_batch(&act, seq, out, add_c);
            return;
        }

        let mut tmp = vec![0.0f32; out_f];
        for t in 0..seq {
            self.forward_row(&x[t * in_f..(t + 1) * in_f], &mut tmp);
            let dst = &mut out[t * out_f..(t + 1) * out_f];
            if add_c {
                for (d, &v) in dst.iter_mut().zip(tmp.iter()) {
                    *d += v;
                }
            } else {
                dst.copy_from_slice(&tmp);
            }
        }
    }
}

// ============================================================================
// Zipfian Expert Frequency Tracking & Bounded Host Expert LRU Cache
// ============================================================================

/// Lock-free online Zipfian expert activation frequency tracker.
pub struct ExpertFrequencyTracker {
    counts: Vec<AtomicU64>,
    total_routes: AtomicU64,
}

impl Clone for ExpertFrequencyTracker {
    fn clone(&self) -> Self {
        Self {
            counts: self
                .counts
                .iter()
                .map(|c| AtomicU64::new(c.load(Ordering::Relaxed)))
                .collect(),
            total_routes: AtomicU64::new(self.total_routes.load(Ordering::Relaxed)),
        }
    }
}

impl std::fmt::Debug for ExpertFrequencyTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertFrequencyTracker")
            .field("num_experts", &self.counts.len())
            .field("total_routes", &self.total_routes())
            .finish()
    }
}

impl ExpertFrequencyTracker {
    pub fn new(num_experts: usize) -> Self {
        Self {
            counts: (0..num_experts).map(|_| AtomicU64::new(0)).collect(),
            total_routes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn num_experts(&self) -> usize {
        self.counts.len()
    }

    /// Resize tracker capacity while preserving existing counts.
    pub fn ensure_len(&mut self, num_experts: usize) {
        if self.counts.len() < num_experts {
            self.counts
                .resize_with(num_experts, || AtomicU64::new(0));
        }
    }

    #[inline]
    pub fn record_hit(&self, exp_id: usize) {
        if let Some(c) = self.counts.get(exp_id) {
            c.fetch_add(1, Ordering::Relaxed);
        }
        self.total_routes.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_hits(&self, routed: &[(usize, f32)]) {
        for &(exp_id, _) in routed {
            if let Some(c) = self.counts.get(exp_id) {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !routed.is_empty() {
            self.total_routes
                .fetch_add(routed.len() as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn hit_count(&self, id: usize) -> u64 {
        self.counts
            .get(id)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn total_routes(&self) -> u64 {
        self.total_routes.load(Ordering::Relaxed)
    }

    pub fn snapshot_counts(&self) -> Vec<u64> {
        self.counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }

    /// Return `(expert_id, hits)` sorted descending by hits (tie-broken ascending by `expert_id`).
    pub fn ranked_hot_experts(&self) -> Vec<(usize, u64)> {
        let mut ranked: Vec<(usize, u64)> = self
            .counts
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c.load(Ordering::Relaxed)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }

    pub fn reset(&self) {
        for c in &self.counts {
            c.store(0, Ordering::Relaxed);
        }
        self.total_routes.store(0, Ordering::Relaxed);
    }
}

/// Telemetry snapshot for [`HostExpertLruCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_experts: usize,
    pub resident_bytes: usize,
    pub budget_bytes: usize,
}

#[inline]
pub(crate) fn zipfian_lru_eviction_score(hits: u64, last_tick: u64, current_tick: u64) -> f64 {
    let freq = ((hits as f64) + 1.0).log2() * 0.35;
    let recency = (last_tick as f64 / current_tick.max(1) as f64) * 0.65;
    freq + recency
}

struct HostCachedExpertEntry {
    expert: Arc<DeepseekExpertMlp>,
    bytes: usize,
    last_tick: u64,
    hits: u64,
}

struct HostExpertLruInner {
    entries: HashMap<(usize, usize), HostCachedExpertEntry>,
    resident_bytes: usize,
    budget_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// Cross-layer bounded host RAM LRU cache for disk-mmap routed experts.
///
/// Promotes hot experts from OS mmap pages into contiguous aligned RAM using Zipfian
/// frequency-weighted LRU eviction (`0.35 * log2(hits + 1) + 0.65 * recency`), while cold
/// experts stream straight from OS mmap pages with zero RAM allocation!
pub struct HostExpertLruCache {
    inner: Mutex<HostExpertLruInner>,
}

impl std::fmt::Debug for HostExpertLruCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("HostExpertLruCache")
            .field("resident_experts", &s.resident_experts)
            .field("resident_bytes", &s.resident_bytes)
            .field("budget_bytes", &s.budget_bytes)
            .field("hits", &s.hits)
            .field("misses", &s.misses)
            .field("evictions", &s.evictions)
            .finish()
    }
}

impl HostExpertLruCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(HostExpertLruInner {
                entries: HashMap::new(),
                resident_bytes: 0,
                budget_bytes,
                tick: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    /// Construct from `KLEARU_EXPERT_CACHE_MB` (default `4096` MB; `0` = direct mmap streaming).
    pub fn from_env() -> Self {
        let mb: usize = std::env::var("KLEARU_EXPERT_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4096);
        Self::new(mb.saturating_mul(1024 * 1024))
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .budget_bytes
    }

    pub fn stats(&self) -> HostExpertCacheStats {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        HostExpertCacheStats {
            hits: g.hits,
            misses: g.misses,
            evictions: g.evictions,
            resident_experts: g.entries.len(),
            resident_bytes: g.resident_bytes,
            budget_bytes: g.budget_bytes,
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.entries.clear();
        g.resident_bytes = 0;
    }

    pub fn remove(&self, layer_idx: usize, expert_id: usize) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = g.entries.remove(&(layer_idx, expert_id)) {
            g.resident_bytes = g.resident_bytes.saturating_sub(old.bytes);
        }
    }

    /// Look up `(layer_idx, expert_id)` in the bounded host RAM cache; on miss, materializes
    /// `source` to contiguous RAM (outside the lock) and admits it with Zipfian LRU eviction.
    /// Returns `None` when `budget_bytes == 0` (direct zero-copy mmap streaming mode).
    pub fn get_or_materialize(
        &self,
        layer_idx: usize,
        expert_id: usize,
        source: &DeepseekExpertMlp,
    ) -> Option<Arc<DeepseekExpertMlp>> {
        let key = (layer_idx, expert_id);
        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if g.budget_bytes == 0 {
                return None;
            }
            if g.entries.contains_key(&key) {
                g.tick += 1;
                let cur_tick = g.tick;
                g.hits += 1;
                let entry = g.entries.get_mut(&key).unwrap();
                entry.hits += 1;
                entry.last_tick = cur_tick;
                return Some(Arc::clone(&entry.expert));
            }
        }

        // Materialize outside mutex so concurrent Rayon threads never stall on page faults/memcpy.
        let materialized = Arc::new(source.materialize_to_ram());
        let bytes = materialized.memory_bytes().max(1);

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.budget_bytes == 0 {
            return None;
        }
        if g.entries.contains_key(&key) {
            g.tick += 1;
            let cur_tick = g.tick;
            g.hits += 1;
            let entry = g.entries.get_mut(&key).unwrap();
            entry.hits += 1;
            entry.last_tick = cur_tick;
            return Some(Arc::clone(&entry.expert));
        }

        g.misses += 1;
        g.tick += 1;
        let cur_tick = g.tick;

        if bytes <= g.budget_bytes {
            while g.resident_bytes + bytes > g.budget_bytes && !g.entries.is_empty() {
                let victim = g
                    .entries
                    .iter()
                    .min_by(|(ka, ea), (kb, eb)| {
                        let sa = zipfian_lru_eviction_score(ea.hits, ea.last_tick, cur_tick);
                        let sb = zipfian_lru_eviction_score(eb.hits, eb.last_tick, cur_tick);
                        sa.total_cmp(&sb)
                            .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                            .then_with(|| ka.cmp(kb))
                    })
                    .map(|(&k, _)| k);
                let Some(vk) = victim else {
                    break;
                };
                if let Some(evicted) = g.entries.remove(&vk) {
                    g.resident_bytes = g.resident_bytes.saturating_sub(evicted.bytes);
                    g.evictions += 1;
                }
            }
            if g.resident_bytes + bytes <= g.budget_bytes {
                g.entries.insert(
                    key,
                    HostCachedExpertEntry {
                        expert: Arc::clone(&materialized),
                        bytes,
                        last_tick: cur_tick,
                        hits: 1,
                    },
                );
                g.resident_bytes += bytes;
            }
        }

        Some(materialized)
    }
}

/// Summary report returned by [`DeepseekV41Model::quantize_to_leech`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LeechQuantSummary {
    pub attn_tensors_quantized: usize,
    pub expert_tensors_quantized: usize,
    pub bytes_before: usize,
    pub bytes_after: usize,
}

impl LeechQuantSummary {
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.bytes_after == 0 {
            1.0
        } else {
            self.bytes_before as f64 / self.bytes_after as f64
        }
    }
}

/// Summary report returned by [`DeepseekMoeLayer::compress_routed_to_delta_moe`] /
/// [`DeepseekV41Model::compress_moe_delta`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DeltaMoeCompressStats {
    pub layers_compressed: usize,
    pub experts_compressed: usize,
    pub rank: usize,
    pub bytes_before: usize,
    pub bytes_after: usize,
}

impl DeltaMoeCompressStats {
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.bytes_after == 0 {
            1.0
        } else {
            self.bytes_before as f64 / self.bytes_after as f64
        }
    }
}

/// Per-layer Zipfian expert activation usage summary.
#[derive(Debug, Clone)]
pub struct LayerExpertUsageStats {
    pub layer_idx: usize,
    pub total_experts: usize,
    pub live_experts: usize,
    pub total_routes: u64,
    pub active_experts_seen: usize,
    pub top_experts: Vec<(usize, u64)>,
}

/// DeepSeek-V4.1 Mixture-of-Experts FFN layer (384 routed MXFP4 experts top-6 + 1 shared expert,
/// or dense MLP fallback for dense layers).
#[derive(Debug, Clone)]
pub struct DeepseekMoeLayer {
    pub layer_idx: usize,
    pub router_gate: Option<QuantLinear>,
    /// Auxiliary-loss-free load-balancing bias (strictly FP32!).
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub routed_experts: Vec<Option<DeepseekExpertMlp>>,
    pub shared_expert: Option<DeepseekExpertMlp>,
    pub dense_mlp: Option<DeepseekExpertMlp>,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub n_group: usize,
    pub topk_group: usize,
    pub swiglu_limit: f32,
    /// Online Zipfian expert frequency tracker (lock-free atomics).
    pub freq_tracker: ExpertFrequencyTracker,
    /// Optional shared cross-layer host RAM LRU cache for disk-mmap routed experts.
    pub host_expert_cache: Option<Arc<HostExpertLruCache>>,
    /// Optional cross-expert Shared-Base + Low-Rank Delta-MoE bank replacing `routed_experts`.
    pub delta_compressed: Option<SharedBaseDeltaSwiGluMoe>,
    /// Optional cross-expert Shared Stiefel/Grassmannian Frame + Tucker Core bank replacing `routed_experts`.
    pub grassmann_compressed: Option<GrassmannTuckerSwiGluMoe>,
    /// Optional hybrid Full-Rank Hot-Q2 + Low-Rank Cold-DeltaMoe bank replacing `routed_experts`.
    pub hybrid_compressed: Option<crate::ds41_compress::HybridHotDeltaSwiGluMoe>,
}

impl DeepseekMoeLayer {
    /// Route a single token hidden vector `x` and return `(expert_idx, normalized_weight)` pairs.
    /// Automatically excludes pruned (`None`) expert slots when `routed_experts` is active so
    /// cold-tail pruning NEVER drops top-K probability mass!
    pub fn route_token(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let Some(ref gate) = self.router_gate else {
            return Vec::new();
        };
        let n_exp = gate.out_features();
        if n_exp == 0 || self.num_experts_per_tok == 0 {
            return Vec::new();
        }
        let mut logits = vec![0.0f32; n_exp];
        gate.forward_row(x, &mut logits);

        // Compute affinity scores according to `scoring_func` (DeepSeek-V4.1: `sqrt_softplus`).
        let mut scores = vec![0.0f32; n_exp];
        match self.scoring_func.as_str() {
            "sigmoid" => {
                for (s, &l) in scores.iter_mut().zip(logits.iter()) {
                    *s = 1.0 / (1.0 + (-l).exp());
                }
            }
            "softmax" => {
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (s, &l) in scores.iter_mut().zip(logits.iter()) {
                    let e = (l - mx).exp();
                    *s = e;
                    sum += e;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for s in &mut scores {
                    *s *= inv;
                }
            }
            _ => {
                // DeepSeek-V4 / V4.1 native: sqrt(softplus(logit))
                for (s, &l) in scores.iter_mut().zip(logits.iter()) {
                    let sp = if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
                    *s = sp.max(0.0).sqrt();
                }
            }
        }

        // Selection scores = scores + e_score_correction_bias (selection ONLY, never weights!).
        let mut sel_scores = scores.clone();
        if let Some(ref bias) = self.e_score_correction_bias {
            for (s, &b) in sel_scores.iter_mut().zip(bias.iter()) {
                *s += b;
            }
        }

        let filter_pruned = !self.routed_experts.is_empty()
            && self.delta_compressed.is_none()
            && self.grassmann_compressed.is_none()
            && self.hybrid_compressed.is_none();
        let is_live = |e: usize| -> bool {
            !filter_pruned || self.routed_experts.get(e).is_some_and(Option::is_some)
        };

        // Optional group-limited routing (DeepSeek-V3/V4 group filter when n_group > 1).
        let mut candidates: Vec<(usize, f32)> = if self.n_group > 1 && n_exp.is_multiple_of(self.n_group) {
            let per_g = n_exp / self.n_group;
            let mut g_scores: Vec<(usize, f32)> = (0..self.n_group)
                .map(|g| {
                    let mut gs: Vec<f32> = (g * per_g..(g + 1) * per_g)
                        .filter(|&e| is_live(e))
                        .map(|e| sel_scores[e])
                        .collect();
                    if gs.is_empty() {
                        (g, f32::NEG_INFINITY)
                    } else {
                        gs.sort_by(|a, b| b.total_cmp(a));
                        let sum2: f32 = gs.iter().take(2).sum();
                        (g, sum2)
                    }
                })
                .collect();
            g_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let keep_g = self.topk_group.clamp(1, self.n_group);
            let mut cands = Vec::with_capacity(keep_g * per_g);
            for &(g, gs) in g_scores.iter().take(keep_g) {
                if gs.is_finite() {
                    for e in g * per_g..(g + 1) * per_g {
                        if is_live(e) {
                            cands.push((e, sel_scores[e]));
                        }
                    }
                }
            }
            if cands.len() < self.num_experts_per_tok {
                // Fallback to all live experts if selected groups were heavily pruned.
                cands = sel_scores
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(e, _)| is_live(e))
                    .collect();
            }
            cands
        } else {
            sel_scores
                .iter()
                .copied()
                .enumerate()
                .filter(|&(e, _)| is_live(e))
                .collect()
        };

        let k = self.num_experts_per_tok.min(candidates.len());
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(k);

        // Gather UNBIASED affinity scores, optionally normalize, and multiply by `routed_scaling_factor`.
        let denom: f32 = if self.norm_topk_prob && self.num_experts_per_tok > 1 {
            candidates.iter().map(|&(e, _)| scores[e]).sum::<f32>() + 1e-20
        } else {
            1.0
        };
        candidates
            .into_iter()
            .map(|(e, _)| (e, (scores[e] / denom) * self.routed_scaling_factor))
            .collect()
    }

    #[inline]
    fn resolve_cached_expert(
        &self,
        exp_id: usize,
        source: &DeepseekExpertMlp,
    ) -> Option<Arc<DeepseekExpertMlp>> {
        if !source.has_mmap_weights() {
            return None;
        }
        let cache = self.host_expert_cache.as_ref()?;
        cache.get_or_materialize(self.layer_idx, exp_id, source)
    }

    /// Prune the coldest routed experts based on online Zipfian hit counts, keeping at least
    /// `max(ceil(live * keep_ratio), min_keep, num_experts_per_tok)` experts.
    /// Returns the number of experts pruned from this layer.
    pub fn prune_cold_experts(&mut self, keep_ratio: f32, min_keep: usize) -> usize {
        let live_ids: Vec<usize> = self
            .routed_experts
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.as_ref().map(|_| i))
            .collect();
        let live_count = live_ids.len();
        if live_count == 0 {
            return 0;
        }
        let target_keep = ((live_count as f32) * keep_ratio.clamp(0.0, 1.0)).ceil() as usize;
        let keep = target_keep
            .max(min_keep)
            .max(self.num_experts_per_tok)
            .min(live_count);
        if keep >= live_count {
            return 0;
        }

        let mut ranked_live: Vec<(usize, u64)> = live_ids
            .into_iter()
            .map(|id| (id, self.freq_tracker.hit_count(id)))
            .collect();
        // Keep hottest first; tie-break by smaller expert_id kept.
        ranked_live.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut pruned = 0usize;
        for &(exp_id, _) in ranked_live.iter().skip(keep) {
            if self.routed_experts[exp_id].take().is_some() {
                pruned += 1;
                if let Some(ref cache) = self.host_expert_cache {
                    cache.remove(self.layer_idx, exp_id);
                }
            }
        }
        pruned
    }

    /// Compress all routed experts in this layer into a single cross-expert Shared-Centroid +
    /// rank-`rank` Delta-MoE SwiGLU bank ([`SharedBaseDeltaSwiGluMoe`]), freeing `routed_experts`!
    pub fn compress_routed_to_delta_moe(&mut self, rank: usize) -> Result<DeltaMoeCompressStats> {
        let n_exp = self.routed_experts.len();
        if n_exp == 0 {
            return Ok(DeltaMoeCompressStats::default());
        }
        let Some(first_live) = self.routed_experts.iter().flatten().next() else {
            return Ok(DeltaMoeCompressStats::default());
        };
        let hidden = first_live.down_proj.out_features();
        let inter = first_live.down_proj.in_features();
        if hidden == 0 || inter == 0 {
            return Ok(DeltaMoeCompressStats::default());
        }
        self.swiglu_limit = first_live.swiglu_limit;

        let mut bytes_before = 0usize;
        let mut gates = Vec::with_capacity(n_exp);
        let mut ups = Vec::with_capacity(n_exp);
        let mut downs = Vec::with_capacity(n_exp);

        for slot in &self.routed_experts {
            if let Some(ref exp) = slot {
                bytes_before += exp.memory_bytes() + exp.disk_bytes();
                let (g_f32, u_f32) = if let Some(ref gu) = exp.gate_up_proj {
                    let full = gu.to_f32_row_major();
                    let half = inter * hidden;
                    if full.len() >= 2 * half {
                        (full[..half].to_vec(), full[half..2 * half].to_vec())
                    } else {
                        return Err(LlmError::ShapeMismatch {
                            expected: format!("gate_up_proj [{}, {}]", 2 * inter, hidden),
                            got: format!("[{}, {}]", gu.out_features(), gu.in_features()),
                        });
                    }
                } else if let (Some(ref g), Some(ref u)) = (&exp.gate_proj, &exp.up_proj) {
                    (g.to_f32_row_major(), u.to_f32_row_major())
                } else {
                    (vec![0.0f32; inter * hidden], vec![0.0f32; inter * hidden])
                };
                let d_f32 = exp.down_proj.to_f32_row_major();
                if g_f32.len() != inter * hidden
                    || u_f32.len() != inter * hidden
                    || d_f32.len() != hidden * inter
                {
                    return Err(LlmError::ShapeMismatch {
                        expected: format!("expert SwiGLU hidden={hidden}, inter={inter}"),
                        got: format!(
                            "gate={}, up={}, down={}",
                            g_f32.len(),
                            u_f32.len(),
                            d_f32.len()
                        ),
                    });
                }
                gates.push(g_f32);
                ups.push(u_f32);
                downs.push(d_f32);
            } else {
                gates.push(vec![0.0f32; inter * hidden]);
                ups.push(vec![0.0f32; inter * hidden]);
                downs.push(vec![0.0f32; hidden * inter]);
            }
        }

        let g_refs: Vec<&[f32]> = gates.iter().map(Vec::as_slice).collect();
        let u_refs: Vec<&[f32]> = ups.iter().map(Vec::as_slice).collect();
        let d_refs: Vec<&[f32]> = downs.iter().map(Vec::as_slice).collect();
        let seed = 0xD317_A000_0000_0001u64 ^ ((self.layer_idx as u64).wrapping_mul(0x9E37_79B9));
        let dmoe = SharedBaseDeltaSwiGluMoe::fit(&g_refs, &u_refs, &d_refs, hidden, inter, rank, seed);
        let bytes_after = dmoe.memory_bytes();
        let eff_rank = dmoe.rank;

        self.delta_compressed = Some(dmoe);
        self.grassmann_compressed = None;
        self.hybrid_compressed = None;
        self.routed_experts.clear();
        if let Some(ref cache) = self.host_expert_cache {
            for e in 0..n_exp {
                cache.remove(self.layer_idx, e);
            }
        }

        Ok(DeltaMoeCompressStats {
            layers_compressed: 1,
            experts_compressed: n_exp,
            rank: eff_rank,
            bytes_before,
            bytes_after,
        })
    }

    /// Total heap RAM bytes occupied by this MoE layer (router, shared/dense MLP,
    /// compressed expert banks, and RAM-resident routed experts).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let routed: usize = self
            .routed_experts
            .iter()
            .flatten()
            .map(DeepseekExpertMlp::memory_bytes)
            .sum();
        self.router_gate.as_ref().map_or(0, QuantLinear::memory_bytes)
            + self
                .shared_expert
                .as_ref()
                .map_or(0, DeepseekExpertMlp::memory_bytes)
            + self
                .dense_mlp
                .as_ref()
                .map_or(0, DeepseekExpertMlp::memory_bytes)
            + self
                .delta_compressed
                .as_ref()
                .map_or(0, SharedBaseDeltaSwiGluMoe::memory_bytes)
            + self
                .grassmann_compressed
                .as_ref()
                .map_or(0, GrassmannTuckerSwiGluMoe::memory_bytes)
            + self
                .hybrid_compressed
                .as_ref()
                .map_or(0, crate::ds41_compress::HybridHotDeltaSwiGluMoe::memory_bytes)
            + routed
    }

    pub fn forward_batch(&self, x: &[f32], seq: usize, hidden_size: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * hidden_size];
        if let Some(ref dense) = self.dense_mlp {
            dense.forward_batch(x, seq, &mut out, false);
            return out;
        }
        // Shared expert runs on every token (batched AMX BLAS for seq >= 4!).
        if let Some(ref shared) = self.shared_expert {
            shared.forward_batch(x, seq, &mut out, false);
        }

        // Cross-expert Shared Stiefel/Grassmannian Frame + Tucker Core fast path
        if let Some(ref gt) = self.grassmann_compressed {
            if self.router_gate.is_some() {
                let mut tok_out = vec![0.0f32; hidden_size];
                for t in 0..seq {
                    let xt = &x[t * hidden_size..(t + 1) * hidden_size];
                    let routed = self.route_token(xt);
                    self.freq_tracker.record_hits(&routed);
                    gt.forward_token(xt, &routed, self.swiglu_limit, &mut tok_out);
                    let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
                    for (d, &v) in dst.iter_mut().zip(tok_out.iter()) {
                        *d += v;
                    }
                }
            }
            return out;
        }

        // Cross-expert Hybrid Full-Rank Hot-Q2 + Low-Rank Cold-DeltaMoe fast path
        if let Some(ref hhd) = self.hybrid_compressed {
            if self.router_gate.is_some() {
                let mut tok_out = vec![0.0f32; hidden_size];
                for t in 0..seq {
                    let xt = &x[t * hidden_size..(t + 1) * hidden_size];
                    let routed = self.route_token(xt);
                    self.freq_tracker.record_hits(&routed);
                    hhd.forward_token(xt, &routed, self.swiglu_limit, &mut tok_out);
                    let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
                    for (d, &v) in dst.iter_mut().zip(tok_out.iter()) {
                        *d += v;
                    }
                }
            }
            return out;
        }

        // Cross-expert Shared-Centroid + Low-Rank Delta-MoE fast path (3 shared base matvecs/tok!)
        if let Some(ref dmoe) = self.delta_compressed {
            if self.router_gate.is_some() {
                let mut tok_out = vec![0.0f32; hidden_size];
                for t in 0..seq {
                    let xt = &x[t * hidden_size..(t + 1) * hidden_size];
                    let routed = self.route_token(xt);
                    self.freq_tracker.record_hits(&routed);
                    dmoe.forward_token(xt, &routed, self.swiglu_limit, &mut tok_out);
                    let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
                    for (d, &v) in dst.iter_mut().zip(tok_out.iter()) {
                        *d += v;
                    }
                }
            }
            return out;
        }

        // Sparse routed experts: parallel multi-core decode (seq == 1) or
        // expert-grouped parallel batched AMX prefill (seq > 1), with optional bounded Host LRU cache!
        if self.router_gate.is_some() && !self.routed_experts.is_empty() {
            if seq == 1 {
                let xt = &x[..hidden_size];
                let routed = self.route_token(xt);
                self.freq_tracker.record_hits(&routed);
                let run_exp = |&(exp_id, weight): &(usize, f32)| -> Option<(f32, Vec<f32>)> {
                    let source = self.routed_experts.get(exp_id)?.as_ref()?;
                    let mut buf = vec![0.0f32; hidden_size];
                    if let Some(cached) = self.resolve_cached_expert(exp_id, source) {
                        cached.forward_row(xt, &mut buf);
                    } else {
                        source.forward_row(xt, &mut buf);
                    }
                    Some((weight, buf))
                };
                #[cfg(feature = "parallel")]
                let partials: Vec<(f32, Vec<f32>)> = if routed.len() >= 2 {
                    routed.par_iter().filter_map(run_exp).collect()
                } else {
                    routed.iter().filter_map(run_exp).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let partials: Vec<(f32, Vec<f32>)> = routed.iter().filter_map(run_exp).collect();
                for (weight, buf) in partials {
                    for (d, &v) in out.iter_mut().zip(buf.iter()) {
                        *d += weight * v;
                    }
                }
            } else {
                // Group tokens by expert_id so each active expert runs ONE batched GEMM (AMX BLAS)!
                let n_exp = self.routed_experts.len();
                let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
                for t in 0..seq {
                    let xt = &x[t * hidden_size..(t + 1) * hidden_size];
                    let routed = self.route_token(xt);
                    self.freq_tracker.record_hits(&routed);
                    for (exp_id, weight) in routed {
                        if exp_id < n_exp {
                            groups[exp_id].push((t, weight));
                        }
                    }
                }
                let active_groups: Vec<(usize, &[(usize, f32)])> = groups
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| !g.is_empty())
                    .map(|(eid, g)| (eid, g.as_slice()))
                    .collect();

                let eval_group = |&(exp_id, assigns): &(usize, &[(usize, f32)])| -> Option<(Vec<(usize, f32)>, Vec<f32>)> {
                    let source = self.routed_experts.get(exp_id)?.as_ref()?;
                    let count = assigns.len();
                    let mut x_grp = vec![0.0f32; count * hidden_size];
                    for (j, &(t, _)) in assigns.iter().enumerate() {
                        x_grp[j * hidden_size..(j + 1) * hidden_size]
                            .copy_from_slice(&x[t * hidden_size..(t + 1) * hidden_size]);
                    }
                    let mut y_grp = vec![0.0f32; count * hidden_size];
                    if let Some(cached) = self.resolve_cached_expert(exp_id, source) {
                        cached.forward_batch(&x_grp, count, &mut y_grp, false);
                    } else {
                        source.forward_batch(&x_grp, count, &mut y_grp, false);
                    }
                    Some((assigns.to_vec(), y_grp))
                };

                #[cfg(feature = "parallel")]
                let results: Vec<(Vec<(usize, f32)>, Vec<f32>)> = if active_groups.len() >= 2 {
                    active_groups.par_iter().filter_map(eval_group).collect()
                } else {
                    active_groups.iter().filter_map(eval_group).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let results: Vec<(Vec<(usize, f32)>, Vec<f32>)> =
                    active_groups.iter().filter_map(eval_group).collect();

                for (assigns, y_grp) in results {
                    for (j, (t, weight)) in assigns.into_iter().enumerate() {
                        let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
                        let src = &y_grp[j * hidden_size..(j + 1) * hidden_size];
                        for (d, &v) in dst.iter_mut().zip(src.iter()) {
                            *d += weight * v;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn usage_stats(&self) -> LayerExpertUsageStats {
        let total_experts = if let Some(ref gt) = self.grassmann_compressed {
            gt.num_experts
        } else if let Some(ref dmoe) = self.delta_compressed {
            dmoe.num_experts
        } else if let Some(ref hhd) = self.hybrid_compressed {
            hhd.num_experts
        } else {
            self.routed_experts.len()
        };
        let live_experts = if let Some(ref gt) = self.grassmann_compressed {
            gt.num_experts
        } else if let Some(ref dmoe) = self.delta_compressed {
            dmoe.num_experts
        } else if let Some(ref hhd) = self.hybrid_compressed {
            hhd.num_experts
        } else {
            self.routed_experts.iter().filter(|e| e.is_some()).count()
        };
        let ranked = self.freq_tracker.ranked_hot_experts();
        let active_experts_seen = ranked.iter().filter(|&&(_, c)| c > 0).count();
        let top_experts = ranked.into_iter().take(8).collect();
        LayerExpertUsageStats {
            layer_idx: self.layer_idx,
            total_experts,
            live_experts,
            total_routes: self.freq_tracker.total_routes(),
            active_experts_seen,
            top_experts,
        }
    }
}

// ============================================================================
// DeepSeek-V4.1 Full Transformer Block & Model
// ============================================================================

#[derive(Debug, Clone)]
pub struct DeepseekV41Layer {
    pub layer_idx: usize,
    pub attn_norm: RmsNorm,
    pub attn_mhc: DeepseekMhc,
    pub attention: DeepseekCsa2Attention,
    pub engram: Option<DeepseekEngramModule>,
    pub mlp_norm: RmsNorm,
    pub ffn_mhc: DeepseekMhc,
    pub moe: DeepseekMoeLayer,
}

/// Diagnostic memory & tensor-layout audit recorded during [`load_deepseek_v41_from_dir`].
#[derive(Debug, Clone, Default)]
pub struct DeepseekV41LoadSummary {
    pub shards: usize,
    pub total_tensors: usize,
    pub total_archive_bytes: u64,
    pub mmap_mode: bool,
    pub dtype_histogram: Vec<(String, usize)>,
    pub mmap_linears: usize,
    pub fp8_ram_linears: usize,
    pub mxfp4_ram_linears: usize,
    pub bf16_ram_linears: usize,
    pub f32_ram_linears: usize,
    pub embed_mmap_bytes: usize,
    pub embed_ram_bytes: usize,
    pub routed_mmap_bytes: usize,
    pub routed_ram_bytes: usize,
    pub backbone_ram_bytes: usize,
    pub engram_mmap_tables: usize,
    pub engram_mmap_bytes: usize,
    pub compressed_routed_bytes: usize,
    pub has_mtp_tensors: bool,
    pub skipped_count: usize,
    pub sample_skipped_names: Vec<String>,
}

/// Native DeepSeek-V4.1 DSpark Multi-Token Prediction (MTP) speculative draft head (`mtp.0..2`).
///
/// Consumes concatenated mean-pooled pre-attention hidden states from `target_layer_ids`
/// (`[37, 38, 39]`), projects via `main_proj -> main_norm` into sliding-window KV caches
/// across 3 lightweight 128-expert (top-3) transformer stages, and proposes `block_size` (`5`)
/// draft tokens in parallel refined by `markov_head` + `confidence_head`.
pub struct DeepseekDsparkMtp {
    pub block_size: usize,
    pub noise_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub markov_rank: usize,
    pub main_proj: Option<QuantLinear>,
    pub main_norm: RmsNorm,
    pub layers: Vec<DeepseekV41Layer>,
    pub final_norm: RmsNorm,
    pub markov_embed: Option<QuantLinear>,
    pub markov_head: Option<QuantLinear>,
    pub confidence_proj: Option<Vec<f32>>,
}

impl DeepseekDsparkMtp {
    pub fn build_stage_layer(
        config: &LlmConfig,
        ds_config: &DeepseekV41Config,
        stage_idx: usize,
        main_num_layers: usize,
        host_expert_cache: &Arc<HostExpertLruCache>,
    ) -> DeepseekV41Layer {
        let global_layer_idx = main_num_layers + stage_idx;
        let hc_mult = ds_config.hc_mult.max(1);
        let n_routed = ds_config.dspark_n_routed_experts.max(1);
        let topk = ds_config.dspark_num_experts_per_tok.max(1).min(n_routed);
        let attention = DeepseekCsa2Attention {
            layer_idx: global_layer_idx,
            mode: Csa2LayerMode::SlidingWindow,
            compress_ratio: 0,
            is_kv_source: false,
            is_index_source: false,
            kv_source_layer: global_layer_idx,
            index_source_layer: global_layer_idx,
            is_candidate_source: false,
            uses_candidates: false,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            num_heads: config.num_heads,
            head_dim: config.head_dim,
            v_dim: config.head_dim,
            qk_rope_head_dim: ds_config.qk_rope_head_dim,
            sliding_window: ds_config.sliding_window,
            rope_theta: config.rope_theta,
            rope_scaling: None,
            rms_norm_eps: config.rms_norm_eps,
            attn_sink: None,
            wq_a: None,
            q_norm: None,
            wq_b: None,
            wqkv_a: None,
            wkv: None,
            kv_norm: None,
            compressor: None,
            indexer: None,
            out_proj: DeepseekOutProj::Dense(QuantLinear::zeros_f32(0, 0)),
        };
        let moe = DeepseekMoeLayer {
            layer_idx: global_layer_idx,
            router_gate: None,
            e_score_correction_bias: None,
            routed_experts: vec![None; n_routed],
            shared_expert: None,
            dense_mlp: None,
            num_experts_per_tok: topk,
            routed_scaling_factor: ds_config.routed_scaling_factor,
            norm_topk_prob: ds_config.norm_topk_prob,
            scoring_func: ds_config.scoring_func.clone(),
            n_group: ds_config.n_group,
            topk_group: ds_config.topk_group,
            swiglu_limit: ds_config.swiglu_limit,
            freq_tracker: ExpertFrequencyTracker::new(n_routed),
            host_expert_cache: Some(Arc::clone(host_expert_cache)),
            delta_compressed: None,
            grassmann_compressed: None,
            hybrid_compressed: None,
        };
        DeepseekV41Layer {
            layer_idx: global_layer_idx,
            attn_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
            attn_mhc: DeepseekMhc::new(
                hc_mult,
                ds_config.hc_sinkhorn_iters,
                config.rms_norm_eps,
                ds_config.hc_eps,
            ),
            attention,
            engram: None,
            mlp_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
            ffn_mhc: DeepseekMhc::new(
                hc_mult,
                ds_config.hc_sinkhorn_iters,
                config.rms_norm_eps,
                ds_config.hc_eps,
            ),
            moe,
        }
    }

    pub fn new_skeleton(
        config: &LlmConfig,
        ds_config: &DeepseekV41Config,
        num_stages: usize,
        main_num_layers: usize,
        host_expert_cache: &Arc<HostExpertLruCache>,
    ) -> Self {
        let mut layers = Vec::with_capacity(num_stages);
        for s in 0..num_stages {
            layers.push(Self::build_stage_layer(
                config,
                ds_config,
                s,
                main_num_layers,
                host_expert_cache,
            ));
        }
        let target_layer_ids = if ds_config.dspark_target_layer_ids.is_empty() {
            let start = main_num_layers.saturating_sub(3);
            (start..main_num_layers).collect()
        } else {
            ds_config.dspark_target_layer_ids.clone()
        };
        Self {
            block_size: ds_config.dspark_block_size.max(5),
            noise_token_id: ds_config.dspark_noise_token_id,
            target_layer_ids,
            markov_rank: ds_config.dspark_markov_rank.max(1),
            main_proj: None,
            main_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
            layers,
            final_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
            markov_embed: None,
            markov_head: None,
            confidence_proj: None,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.block_size > 0
            && !self.target_layer_ids.is_empty()
            && !self.layers.is_empty()
            && self.main_proj.is_some()
            && self.markov_embed.is_some()
            && self.markov_head.is_some()
            && self.layers.iter().all(|l| l.attention.wq_b.is_some() && l.attention.wkv.is_some())
    }
}

/// Complete native `DeepSeek-V4.1-Flash` model runtime.
pub struct DeepseekV41Model {
    pub config: LlmConfig,
    pub ds_config: DeepseekV41Config,
    pub embedding: Embedding,
    /// Optional zero-copy disk-mmap token embedding table (`0` CPU heap bytes until GPU upload
    /// or per-token lookup!).
    #[cfg(feature = "native-io")]
    pub embedding_mmap: Option<MmapTensorRef>,
    #[cfg(feature = "native-io")]
    pub embedding_scales_mmap: Option<MmapTensorRef>,
    pub layers: Vec<DeepseekV41Layer>,
    /// Optional native DeepSeek-V4.1 DSpark MTP speculative draft stages (`mtp.0..2`).
    pub dspark_mtp: Option<DeepseekDsparkMtp>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<QuantLinear>,
    pub cache: DeepseekCsa2Cache,
    pub engram_compressor: EngramVocabCompressor,
    pub allocated_max_seq: usize,
    /// Shared cross-layer bounded host RAM LRU cache for disk-mmap routed experts.
    pub host_expert_cache: Arc<HostExpertLruCache>,
    /// Populated by `load_deepseek_v41_from_archive` for phase-by-phase memory auditing.
    pub load_summary: Option<DeepseekV41LoadSummary>,
}

impl DeepseekV41Model {
    /// Construct an initialized empty `DeepseekV41Model` skeleton from config.
    pub fn new(config: LlmConfig) -> Self {
        Self::new_with_options(config, false)
    }

    /// Construct a `DeepseekV41Model` skeleton, optionally deferring the FP32 `Embedding`
    /// allocation (`lazy_embedding = true` allocates `0` bytes for `embedding` so huge
    /// checkpoints never peak-allocate `vocab * hidden * 4 B` before mmap attachment!).
    pub fn new_with_options(config: LlmConfig, lazy_embedding: bool) -> Self {
        let ds_config = config.deepseek_v41.clone().unwrap_or_default();
        let max_seq = config.runtime_max_seq_len();
        let num_layers = config.num_layers;
        let hc_mult = ds_config.hc_mult.max(1);
        let host_expert_cache = Arc::new(HostExpertLruCache::from_env());

        // Precompute global disjoint Engram prime buckets across all engram_layer_ids.
        let global_engram_buckets = compute_engram_head_buckets(
            &ds_config.engram_layer_ids,
            ds_config.engram_vocab_size,
            ds_config.engram_max_ngram_size,
            ds_config.engram_n_heads_per_ngram,
        );
        let init_engram_vocab = if ds_config.engram_compressed_vocab_size > 0 {
            ds_config.engram_compressed_vocab_size
        } else {
            config.vocab_size.max(1)
        };

        // Precompute cross-layer KV & index source map per official DeepSeek-V4.1 specification.
        let mut last_kv_source = 0usize;
        let mut last_index_source = 0usize;
        let mut layers = Vec::with_capacity(num_layers);

        for i in 0..num_layers {
            let mode = config.csa2_layer_mode(i);
            let compress_ratio = ds_config
                .compress_ratios
                .get(i)
                .copied()
                .unwrap_or_else(|| if mode == Csa2LayerMode::SlidingWindow { 0 } else { 1 });
            let is_kv_source = if !ds_config.kv_source_layer_ids.is_empty() {
                ds_config.kv_source_layer_ids.contains(&i)
            } else {
                mode == Csa2LayerMode::Full
            };
            let is_index_source = if !ds_config.index_source_layer_ids.is_empty() {
                ds_config.index_source_layer_ids.contains(&i)
            } else {
                matches!(mode, Csa2LayerMode::Full | Csa2LayerMode::Reindex)
            };
            let kv_source_layer = if compress_ratio == 0 {
                i
            } else if is_kv_source {
                last_kv_source = i;
                i
            } else {
                last_kv_source
            };
            let index_source_layer = if compress_ratio == 0 {
                i
            } else if is_index_source {
                last_index_source = i;
                i
            } else {
                last_index_source
            };
            let is_candidate_source = ds_config.candidate_source_layer_id == Some(i);
            let uses_candidates = ds_config.candidate_source_layer_id.is_some_and(|cid| i > cid)
                && ds_config.candidate_topk_blocks > 0
                && ds_config.candidate_block_size > 0;
            let (layer_rope_theta, layer_rope_scaling) =
                deepseek_layer_rope_params(&config, &ds_config, compress_ratio);

            let v_dim = config.head_dim;
            let attention = DeepseekCsa2Attention {
                layer_idx: i,
                mode,
                compress_ratio,
                is_kv_source,
                is_index_source,
                kv_source_layer,
                index_source_layer,
                is_candidate_source,
                uses_candidates,
                candidate_topk_blocks: ds_config.candidate_topk_blocks,
                candidate_block_size: ds_config.candidate_block_size,
                num_heads: config.num_heads,
                head_dim: config.head_dim,
                v_dim,
                qk_rope_head_dim: ds_config.qk_rope_head_dim,
                sliding_window: ds_config.sliding_window,
                rope_theta: layer_rope_theta,
                rope_scaling: layer_rope_scaling,
                rms_norm_eps: config.rms_norm_eps,
                attn_sink: None,
                wq_a: None,
                q_norm: None,
                wq_b: None,
                wqkv_a: None,
                wkv: None,
                kv_norm: None,
                compressor: if is_kv_source && compress_ratio > 0 {
                    Some(DeepseekCompressor {
                        compress_ratio,
                        head_dim: config.head_dim,
                        wkv: None,
                        wgate: None,
                        norm: None,
                    })
                } else {
                    None
                },
                indexer: if is_index_source {
                    Some(DeepseekSparseIndexer {
                        wq_b: None,
                        wk: None,
                        weights: None,
                        k_norm: None,
                        n_heads: ds_config.index_n_heads,
                        head_dim: ds_config.index_head_dim,
                        topk: ds_config.index_topk,
                    })
                } else {
                    None
                },
                out_proj: DeepseekOutProj::Dense(QuantLinear::zeros_f32(0, 0)),
            };

            let engram = if ds_config.engram_layer_ids.contains(&i) {
                Some(DeepseekEngramModule::new(
                    i,
                    hc_mult,
                    ds_config.engram_max_ngram_size,
                    ds_config.engram_n_heads_per_ngram,
                    ds_config.engram_pad_token_id,
                    init_engram_vocab,
                    ds_config.engram_clamp_value,
                    config.rms_norm_eps,
                    global_engram_buckets.get(&i).cloned(),
                    None,
                ))
            } else {
                None
            };

            let is_dense = i < ds_config.first_k_dense_replace || ds_config.n_routed_experts == 0;
            let n_routed = if is_dense { 0 } else { ds_config.n_routed_experts };
            let moe = DeepseekMoeLayer {
                layer_idx: i,
                router_gate: None,
                e_score_correction_bias: None,
                routed_experts: vec![None; n_routed],
                shared_expert: None,
                dense_mlp: None,
                num_experts_per_tok: ds_config.num_experts_per_tok,
                routed_scaling_factor: ds_config.routed_scaling_factor,
                norm_topk_prob: ds_config.norm_topk_prob,
                scoring_func: ds_config.scoring_func.clone(),
                n_group: ds_config.n_group,
                topk_group: ds_config.topk_group,
                swiglu_limit: ds_config.swiglu_limit,
                freq_tracker: ExpertFrequencyTracker::new(n_routed),
                host_expert_cache: Some(Arc::clone(&host_expert_cache)),
                delta_compressed: None,
                grassmann_compressed: None,
                hybrid_compressed: None,
            };

            layers.push(DeepseekV41Layer {
                layer_idx: i,
                attn_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
                attn_mhc: DeepseekMhc::new(
                    hc_mult,
                    ds_config.hc_sinkhorn_iters,
                    config.rms_norm_eps,
                    ds_config.hc_eps,
                ),
                attention,
                engram,
                mlp_norm: RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps),
                ffn_mhc: DeepseekMhc::new(
                    hc_mult,
                    ds_config.hc_sinkhorn_iters,
                    config.rms_norm_eps,
                    ds_config.hc_eps,
                ),
                moe,
            });
        }

        let embedding = if lazy_embedding {
            Embedding::new(0, 0)
        } else {
            Embedding::new(config.vocab_size, config.hidden_size)
        };
        let final_norm = RmsNorm::new_ones(config.hidden_size, config.rms_norm_eps);
        let cache = DeepseekCsa2Cache::new(num_layers);
        let engram_compressor = EngramVocabCompressor::identity(config.vocab_size);

        Self {
            config,
            ds_config,
            embedding,
            #[cfg(feature = "native-io")]
            embedding_mmap: None,
            #[cfg(feature = "native-io")]
            embedding_scales_mmap: None,
            layers,
            dspark_mtp: None,
            final_norm,
            lm_head: None,
            cache,
            engram_compressor,
            allocated_max_seq: max_seq,
            host_expert_cache,
            load_summary: None,
        }
    }

    #[cfg(feature = "native-io")]
    pub fn attach_tokenizer_for_engram(&mut self, tokenizer: &Tokenizer) {
        self.engram_compressor =
            EngramVocabCompressor::from_tokenizer(tokenizer, self.config.vocab_size);
        let compressed_vocab = if self.ds_config.engram_compressed_vocab_size > 0 {
            if self.engram_compressor.compressed_vocab_size()
                != self.ds_config.engram_compressed_vocab_size
            {
                tracing::warn!(
                    computed = self.engram_compressor.compressed_vocab_size(),
                    expected = self.ds_config.engram_compressed_vocab_size,
                    "Engram compressed vocab size differs from config.json; using computed vocab size for multipliers"
                );
            }
            self.engram_compressor.compressed_vocab_size()
        } else {
            self.engram_compressor.compressed_vocab_size()
        };
        for layer in &mut self.layers {
            if let Some(ref mut eg) = layer.engram {
                eg.update_multipliers_for_vocab(compressed_vocab);
            }
        }
    }

    pub fn reset_caches(&mut self) {
        self.cache.reset();
        for layer in &mut self.layers {
            if let Some(ref mut eg) = layer.engram {
                eg.reset_state();
            }
        }
    }

    /// Configure predictor-free CATS activation sparsity (`keep_ratio` in `(0.0, 1.0]`)
    /// on all shared experts and dense MLPs (`1.0` = exact dense).
    pub fn set_cats_keep_ratio(&mut self, keep_ratio: f32) {
        let ratio = keep_ratio.clamp(0.05, 1.0);
        for layer in &mut self.layers {
            if let Some(ref mut sh) = layer.moe.shared_expert {
                sh.cats_keep_ratio = ratio;
            }
            if let Some(ref mut dense) = layer.moe.dense_mlp {
                dense.cats_keep_ratio = ratio;
            }
        }
    }

    /// Total bytes backed by zero-copy host-offloaded Engram mmap tables.
    pub fn engram_mmap_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.engram.as_ref())
            .filter_map(|e| e.table.as_ref())
            .map(EngramTableBacking::mmap_bytes)
            .sum()
    }

    /// Total disk-mmap bytes held by zero-copy disk-backed routed experts.
    pub fn routed_expert_mmap_bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| l.moe.routed_experts.iter().flatten())
            .map(DeepseekExpertMlp::disk_bytes)
            .sum()
    }

    /// Total heap RAM bytes held by RAM-resident routed experts.
    pub fn routed_expert_ram_bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| l.moe.routed_experts.iter().flatten())
            .map(DeepseekExpertMlp::memory_bytes)
            .sum()
    }

    /// Returns `true` when at least one routed expert projection is backed by zero-copy disk-mmap.
    pub fn has_mmap_routed_experts(&self) -> bool {
        self.layers.iter().any(|l| {
            l.moe
                .routed_experts
                .iter()
                .flatten()
                .any(DeepseekExpertMlp::has_mmap_weights)
        })
    }

    /// Returns `true` when at least one MoE layer uses `.kds41` compressed routed experts
    /// (`GrassmannTucker` or `DeltaMoe`).
    pub fn has_compressed_routed_experts(&self) -> bool {
        self.layers.iter().any(|l| {
            l.moe.grassmann_compressed.is_some()
                || l.moe.delta_compressed.is_some()
                || l.moe.hybrid_compressed.is_some()
        })
    }

    /// Total in-memory bytes held by compressed routed expert banks (`GrassmannTucker` + `DeltaMoe` + `HybridHotDelta`).
    pub fn compressed_routed_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.moe
                    .grassmann_compressed
                    .as_ref()
                    .map_or(0, GrassmannTuckerSwiGluMoe::memory_bytes)
                    + l.moe
                        .delta_compressed
                        .as_ref()
                        .map_or(0, SharedBaseDeltaSwiGluMoe::memory_bytes)
                    + l.moe
                        .hybrid_compressed
                        .as_ref()
                        .map_or(0, crate::ds41_compress::HybridHotDeltaSwiGluMoe::memory_bytes)
            })
            .sum()
    }

    /// Human-readable description of the active `.kds41` routed-expert compression mode, if any.
    pub fn compressed_mode_label(&self) -> Option<String> {
        for layer in &self.layers {
            if let Some(ref gt) = layer.moe.grassmann_compressed {
                let bits_lbl = if gt.core_bits == 8 { "INT8" } else { "BF16" };
                if gt.r_in == gt.r_mid && gt.r_mid == gt.r_mid_down && gt.r_mid_down == gt.r_out_down
                {
                    return Some(format!(
                        "Grassmann-Tucker (r={}, {})",
                        gt.r_in, bits_lbl
                    ));
                }
                return Some(format!(
                    "Grassmann-Tucker (r={}/{}/{}/{}, {})",
                    gt.r_in, gt.r_mid, gt.r_mid_down, gt.r_out_down, bits_lbl
                ));
            }
            if let Some(ref dm) = layer.moe.delta_compressed {
                let bits_lbl = if dm.core_bits() == 8 { "INT8" } else { "BF16" };
                return Some(format!("Delta-MoE (r={}, {})", dm.rank, bits_lbl));
            }
            if let Some(ref hhd) = layer.moe.hybrid_compressed {
                let bits_lbl = if hhd.core_bits() == 8 { "INT8" } else { "BF16" };
                return Some(format!(
                    "Hybrid Hot-Q2 ({}) + Delta-MoE (r={}, {})",
                    hhd.hot_experts.len(),
                    hhd.cold_delta.rank,
                    bits_lbl
                ));
            }
        }
        None
    }

    /// Quantize ONLY the non-expert backbone (attention + shared_expert + dense_mlp + lm_head)
    /// to zero-LUT Leech lattice $\Lambda_{24}$ (`1.667 bpw` or `2.667 bpw`), leaving routed
    /// experts (raw, mmap, or `.kds41` compressed) completely untouched!
    pub fn quantize_backbone_to_leech(
        &mut self,
        bits: LeechBits,
        hadamard_block: usize,
    ) -> LeechQuantSummary {
        self.quantize_to_leech(Some(bits), None, hadamard_block)
    }

    /// Total heap RAM bytes held by all linear weights across layers and LM head
    /// (excludes disk-mmap bytes and Engram mmap tables).
    pub fn weight_memory_bytes(&self) -> usize {
        let mut total = self.lm_head.as_ref().map_or(0, QuantLinear::memory_bytes);
        for layer in &self.layers {
            total += layer.attn_mhc.fn_weight.as_ref().map_or(0, QuantLinear::memory_bytes);
            total += layer.ffn_mhc.fn_weight.as_ref().map_or(0, QuantLinear::memory_bytes);
            let attn = &layer.attention;
            total += attn.wq_a.as_ref().map_or(0, QuantLinear::memory_bytes)
                + attn.wq_b.as_ref().map_or(0, QuantLinear::memory_bytes)
                + attn.wqkv_a.as_ref().map_or(0, QuantLinear::memory_bytes)
                + attn.wkv.as_ref().map_or(0, QuantLinear::memory_bytes);
            total += match &attn.out_proj {
                DeepseekOutProj::Dense(w) => w.memory_bytes(),
                DeepseekOutProj::Factorized { wo_a, wo_b, .. } => {
                    wo_a.memory_bytes() + wo_b.memory_bytes()
                }
            };
            if let Some(ref comp) = attn.compressor {
                total += comp.wkv.as_ref().map_or(0, QuantLinear::memory_bytes)
                    + comp.wgate.as_ref().map_or(0, QuantLinear::memory_bytes);
            }
            if let Some(ref idx) = attn.indexer {
                total += idx.wq_b.as_ref().map_or(0, QuantLinear::memory_bytes)
                    + idx.wk.as_ref().map_or(0, QuantLinear::memory_bytes)
                    + idx.weights.as_ref().map_or(0, QuantLinear::memory_bytes);
            }
            if let Some(ref eg) = layer.engram {
                total += eg.wkv.as_ref().map_or(0, QuantLinear::memory_bytes)
                    + eg.wk.as_ref().map_or(0, QuantLinear::memory_bytes)
                    + eg.wv.as_ref().map_or(0, QuantLinear::memory_bytes);
            }
            total += layer.moe.memory_bytes();
        }
        total
    }

    /// Replace the shared cross-layer host expert LRU cache budget across all layers.
    pub fn set_host_expert_cache(&mut self, cache: Arc<HostExpertLruCache>) {
        self.host_expert_cache = Arc::clone(&cache);
        for layer in &mut self.layers {
            layer.moe.host_expert_cache = Some(Arc::clone(&cache));
        }
    }

    /// Snapshot hit/miss/eviction telemetry of the host RAM expert LRU cache.
    pub fn host_expert_cache_stats(&self) -> HostExpertCacheStats {
        self.host_expert_cache.stats()
    }

    /// Quantize attention/shared/dense projections (`attn_bits`) and/or routed MoE experts
    /// (`expert_bits`) to zero-LUT Leech lattice $\Lambda_{24}$ (`1.667 bpw` or `2.667 bpw`).
    ///
    /// Keeps tiny control weights (`router_gate`, mHC controllers, indexer head weights) in
    /// original precision for stable routing and Sinkhorn-Knopp manifold control.
    pub fn quantize_to_leech(
        &mut self,
        attn_bits: Option<LeechBits>,
        expert_bits: Option<LeechBits>,
        hadamard_block: usize,
    ) -> LeechQuantSummary {
        let mut summary = LeechQuantSummary::default();

        let quant_ql = |ql: &mut QuantLinear, bits: LeechBits, s: &mut LeechQuantSummary, is_expert: bool| {
            if ql.out_features() == 0 || ql.in_features() == 0 {
                return;
            }
            s.bytes_before += ql.memory_bytes() + ql.disk_bytes();
            let quantized = ql.quantize_to_leech(bits, hadamard_block);
            #[cfg(feature = "native-io")]
            ql.advise_dontneed();
            *ql = quantized;
            s.bytes_after += ql.memory_bytes();
            if is_expert {
                s.expert_tensors_quantized += 1;
            } else {
                s.attn_tensors_quantized += 1;
            }
        };

        if let Some(ab) = attn_bits {
            if let Some(ref mut head) = self.lm_head {
                quant_ql(head, ab, &mut summary, false);
            }
        }

        for layer in &mut self.layers {
            if let Some(ab) = attn_bits {
                for opt in [
                    &mut layer.attention.wq_a,
                    &mut layer.attention.wq_b,
                    &mut layer.attention.wqkv_a,
                    &mut layer.attention.wkv,
                ] {
                    if let Some(ref mut w) = opt {
                        quant_ql(w, ab, &mut summary, false);
                    }
                }
                match &mut layer.attention.out_proj {
                    DeepseekOutProj::Dense(w) => quant_ql(w, ab, &mut summary, false),
                    DeepseekOutProj::Factorized { wo_a, wo_b, .. } => {
                        quant_ql(wo_a, ab, &mut summary, false);
                        quant_ql(wo_b, ab, &mut summary, false);
                    }
                }
                if let Some(ref mut idx) = layer.attention.indexer {
                    if let Some(ref mut w) = idx.wq_b {
                        quant_ql(w, ab, &mut summary, false);
                    }
                    if let Some(ref mut w) = idx.wk {
                        quant_ql(w, ab, &mut summary, false);
                    }
                }
                if let Some(ref mut eg) = layer.engram {
                    for opt in [&mut eg.wkv, &mut eg.wk, &mut eg.wv] {
                        if let Some(ref mut w) = opt {
                            quant_ql(w, ab, &mut summary, false);
                        }
                    }
                }
                if let Some(ref mut sh) = layer.moe.shared_expert {
                    let (c, b, a) = sh.quantize_to_leech(ab, hadamard_block);
                    summary.attn_tensors_quantized += c;
                    summary.bytes_before += b;
                    summary.bytes_after += a;
                }
                if let Some(ref mut dm) = layer.moe.dense_mlp {
                    let (c, b, a) = dm.quantize_to_leech(ab, hadamard_block);
                    summary.attn_tensors_quantized += c;
                    summary.bytes_before += b;
                    summary.bytes_after += a;
                }
            }

            if let Some(eb) = expert_bits {
                for exp in layer.moe.routed_experts.iter_mut().flatten() {
                    let (c, b, a) = exp.quantize_to_leech(eb, hadamard_block);
                    summary.expert_tensors_quantized += c;
                    summary.bytes_before += b;
                    summary.bytes_after += a;
                }
            }
        }

        self.host_expert_cache.clear();
        summary
    }

    /// Prune cold-tail routed experts across all MoE layers based on observed Zipfian activation
    /// frequencies, keeping at least `max(ceil(live * keep_ratio), num_experts_per_tok)` per layer.
    /// Returns the total number of pruned experts across the model.
    pub fn prune_cold_experts(&mut self, keep_ratio: f32) -> usize {
        let mut total_pruned = 0usize;
        for layer in &mut self.layers {
            let min_keep = layer.moe.num_experts_per_tok;
            total_pruned += layer.moe.prune_cold_experts(keep_ratio, min_keep);
        }
        total_pruned
    }

    /// Collect per-layer Zipfian expert usage telemetry across all layers.
    pub fn expert_usage_report(&self) -> Vec<LayerExpertUsageStats> {
        self.layers
            .iter()
            .map(|l| l.moe.usage_stats())
            .collect()
    }

    /// Compress all routed MoE layers into cross-expert Shared-Centroid + Low-Rank Delta-MoE
    /// banks ([`SharedBaseDeltaSwiGluMoe`]) of rank `rank`, freeing the original expert arrays!
    pub fn compress_moe_delta(&mut self, rank: usize) -> Result<DeltaMoeCompressStats> {
        let mut agg = DeltaMoeCompressStats {
            rank,
            ..DeltaMoeCompressStats::default()
        };
        for layer in &mut self.layers {
            if layer.moe.routed_experts.iter().any(Option::is_some) {
                let s = layer.moe.compress_routed_to_delta_moe(rank)?;
                agg.layers_compressed += s.layers_compressed;
                agg.experts_compressed += s.experts_compressed;
                agg.bytes_before += s.bytes_before;
                agg.bytes_after += s.bytes_after;
                agg.rank = s.rank;
            }
        }
        Ok(agg)
    }

    /// Broadcast `[seq, hidden]` embeddings into `hc_mult` parallel mHC residual streams `[seq, M, hidden]`.
    fn expand_streams(&self, embeds: &[f32], seq: usize) -> Vec<f32> {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let mut streams = vec![0.0f32; seq * m * d];
        for t in 0..seq {
            let src = &embeds[t * d..(t + 1) * d];
            for s in 0..m {
                streams[(t * m + s) * d..(t * m + s + 1) * d].copy_from_slice(src);
            }
        }
        streams
    }

    /// Collapse `hc_mult` parallel mHC residual streams `[seq, M, hidden]` to `[seq, hidden]`
    /// using explicit per-token weights `pre_mix[seq, M]` (`hc_pre`).
    fn collapse_streams_weighted(&self, streams: &[f32], pre_mix: &[f32], seq: usize) -> Vec<f32> {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let mut out = vec![0.0f32; seq * d];
        for t in 0..seq {
            let dst = &mut out[t * d..(t + 1) * d];
            for s in 0..m {
                let w = pre_mix[t * m + s];
                let src = &streams[(t * m + s) * d..(t * m + s + 1) * d];
                for (o, &v) in dst.iter_mut().zip(src.iter()) {
                    *o += w * v;
                }
            }
        }
        out
    }

    /// Core forward pass on continuous embeddings `embeds[seq, hidden]` + optional `token_ids` (for Engram).
    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_internal(
        &mut self,
        embeds: &[f32],
        seq: usize,
        engram_tokens: Option<&[u32]>,
        start_pos: usize,
        extract_layer: Option<usize>,
        collect_last_residuals: bool,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let mut streams = self.expand_streams(embeds, seq);
        // Official `make_identity_pre_mix`: one-hot `[1.0, 0.0, ..., 0.0]` per token before layer 0!
        let mut pre_mix = vec![0.0f32; seq * m];
        for t in 0..seq {
            pre_mix[t * m] = 1.0;
        }
        let mut layer_resids = if collect_last_residuals {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        let mut norm_buf = vec![0.0f32; seq * d];

        for l_idx in 0..self.layers.len() {
            // 1. Optional Engram conditional memory injection directly on the `hc_mult` streams
            if let Some(toks) = engram_tokens {
                if let Some(ref mut eg) = self.layers[l_idx].engram {
                    eg.forward_streams_inplace(&mut streams, toks, &self.engram_compressor, d);
                }
            }

            // 2. Attention sublayer wrapped in shifted Single-Pass mHC:
            //    computes `(attn_pre, attn_post, attn_comb)` while collapsing with incoming `pre_mix`!
            let (h_attn_in, attn_pre, hp_attn, hr_attn) =
                self.layers[l_idx]
                    .attn_mhc
                    .compute_read(&streams, &pre_mix, seq, d);
            norm_buf.copy_from_slice(&h_attn_in);
            for t in 0..seq {
                self.layers[l_idx]
                    .attn_norm
                    .forward(&mut norm_buf[t * d..(t + 1) * d]);
            }
            let attn_out = self.layers[l_idx].attention.forward_batch(
                &norm_buf,
                seq,
                d,
                start_pos,
                &mut self.cache,
            );
            self.layers[l_idx].attn_mhc.write_back(
                &mut streams,
                &attn_out,
                &hp_attn,
                &hr_attn,
                seq,
                d,
            );

            // 3. MoE / FFN sublayer wrapped in shifted Single-Pass mHC:
            //    computes `(ffn_pre, ffn_post, ffn_comb)` while collapsing with `attn_pre`!
            let (h_ffn_in, ffn_pre, hp_ffn, hr_ffn) =
                self.layers[l_idx]
                    .ffn_mhc
                    .compute_read(&streams, &attn_pre, seq, d);
            norm_buf.copy_from_slice(&h_ffn_in);
            for t in 0..seq {
                self.layers[l_idx]
                    .mlp_norm
                    .forward(&mut norm_buf[t * d..(t + 1) * d]);
            }
            let moe_out = self.layers[l_idx].moe.forward_batch(&norm_buf, seq, d);
            self.layers[l_idx].ffn_mhc.write_back(
                &mut streams,
                &moe_out,
                &hp_ffn,
                &hr_ffn,
                seq,
                d,
            );
            pre_mix = ffn_pre;

            if collect_last_residuals {
                let mut last_r = vec![0.0f32; d];
                let t = seq - 1;
                for s in 0..m {
                    let w = pre_mix[t * m + s];
                    let src = &streams[(t * m + s) * d..(t * m + s + 1) * d];
                    for (o, &v) in last_r.iter_mut().zip(src.iter()) {
                        *o += w * v;
                    }
                }
                layer_resids.push(last_r);
            }

            if extract_layer == Some(l_idx) {
                return (
                    self.collapse_streams_weighted(&streams, &pre_mix, seq),
                    layer_resids,
                );
            }
        }

        // Official final collapse: `h = hc_pre(h, pre_mix)` -> `final_norm` -> `head`!
        let mut final_h = self.collapse_streams_weighted(&streams, &pre_mix, seq);
        for t in 0..seq {
            self.final_norm
                .forward(&mut final_h[t * d..(t + 1) * d]);
        }
        (final_h, layer_resids)
    }

    /// Read a single embedding row into `dst[..hidden_size]` from either zero-copy mmap
    /// (`embedding_mmap`) or in-memory `ContiguousWeightStore`.
    #[inline]
    pub fn read_embedding_row(&self, tok: usize, dst: &mut [f32]) {
        #[cfg(feature = "native-io")]
        if let Some(ref em) = self.embedding_mmap {
            let nr = em.num_rows();
            if nr == 0 {
                dst.fill(0.0);
                return;
            }
            let safe = tok.min(nr - 1);
            let cols = em.row_elems();
            if cols == dst.len() {
                em.read_row_f32(safe, self.embedding_scales_mmap.as_ref(), dst);
            } else {
                let mut tmp = vec![0.0f32; cols];
                em.read_row_f32(safe, self.embedding_scales_mmap.as_ref(), &mut tmp);
                let n = dst.len().min(cols);
                dst[..n].copy_from_slice(&tmp[..n]);
                if n < dst.len() {
                    dst[n..].fill(0.0);
                }
            }
            return;
        }
        let max_id = self.embedding.weights.num_neurons().saturating_sub(1) as u32;
        if self.embedding.weights.num_neurons() == 0 {
            dst.fill(0.0);
            return;
        }
        let safe_tok = (tok as u32).min(max_id);
        self.embedding.forward(safe_tok, dst);
    }

    #[inline]
    pub fn embedding_num_rows(&self) -> usize {
        #[cfg(feature = "native-io")]
        if let Some(ref em) = self.embedding_mmap {
            return em.num_rows();
        }
        self.embedding.weights.num_neurons()
    }

    fn embed_tokens_batch(&self, token_ids: &[u32], out: &mut [f32]) {
        let d = self.config.hidden_size;
        for (t, &tok) in token_ids.iter().enumerate() {
            self.read_embedding_row(tok as usize, &mut out[t * d..(t + 1) * d]);
        }
    }

    /// Project a post-final-norm hidden vector `[hidden_size]` to `[vocab_size]` logits.
    pub fn apply_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.config.vocab_size];
        if let Some(ref head) = self.lm_head {
            head.forward_row(hidden, &mut logits);
        } else {
            let d = self.config.hidden_size;
            let mut row = vec![0.0f32; d];
            for (v, dst) in logits.iter_mut().enumerate() {
                self.read_embedding_row(v, &mut row);
                *dst = dense_dot_dense_simd(&row, &hidden[..d]);
            }
        }
        logits
    }

    pub fn forward_prefill_hidden(&mut self, token_ids: &[u32]) -> Vec<f32> {
        self.reset_caches();
        let d = self.config.hidden_size;
        if token_ids.is_empty() {
            return vec![0.0f32; d];
        }
        let seq = token_ids.len();
        let mut embeds = vec![0.0f32; seq * d];
        self.embed_tokens_batch(token_ids, &mut embeds);
        let (final_h, _) =
            self.forward_embeds_internal(&embeds, seq, Some(token_ids), 0, None, false);
        self.cache.current_len = seq;
        final_h[(seq - 1) * d..seq * d].to_vec()
    }

    pub fn forward_prefill(&mut self, token_ids: &[u32]) -> Vec<f32> {
        if token_ids.is_empty() {
            return vec![0.0f32; self.config.vocab_size];
        }
        let hidden = self.forward_prefill_hidden(token_ids);
        self.apply_lm_head(&hidden)
    }

    pub fn forward_decode_hidden(&mut self, token_id: u32) -> Vec<f32> {
        let d = self.config.hidden_size;
        let mut embed = vec![0.0f32; d];
        self.embed_tokens_batch(&[token_id], &mut embed);
        let pos = self.cache.current_len;
        let (final_h, _) =
            self.forward_embeds_internal(&embed, 1, Some(&[token_id]), pos, None, false);
        self.cache.current_len = pos + 1;
        final_h
    }

    pub fn forward_decode(&mut self, token_id: u32) -> Vec<f32> {
        let final_h = self.forward_decode_hidden(token_id);
        self.apply_lm_head(&final_h)
    }

    pub fn forward_decode_with_embedding(&mut self, embedding: &[f32]) -> Vec<f32> {
        let d = self.config.hidden_size;
        let pos = self.cache.current_len;
        let (final_h, _) = self.forward_embeds_internal(
            &embedding[..d],
            1,
            Some(&[0u32]),
            pos,
            None,
            false,
        );
        self.cache.current_len = pos + 1;
        self.apply_lm_head(&final_h)
    }

    pub fn forward_prefill_hidden_with_prefix_embeds(
        &mut self,
        prefix_embeds: &[f32],
        num_prefix: usize,
        token_ids: &[u32],
    ) -> Vec<f32> {
        self.reset_caches();
        let d = self.config.hidden_size;
        let seq = num_prefix + token_ids.len();
        if seq == 0 {
            return vec![0.0f32; d];
        }
        let mut embeds = vec![0.0f32; seq * d];
        if num_prefix > 0 {
            embeds[..num_prefix * d].copy_from_slice(&prefix_embeds[..num_prefix * d]);
        }
        if !token_ids.is_empty() {
            self.embed_tokens_batch(token_ids, &mut embeds[num_prefix * d..]);
        }
        let mut engram_ids = vec![0u32; num_prefix];
        engram_ids.extend_from_slice(token_ids);
        let (final_h, _) =
            self.forward_embeds_internal(&embeds, seq, Some(&engram_ids), 0, None, false);
        self.cache.current_len = seq;
        final_h[(seq - 1) * d..seq * d].to_vec()
    }

    pub fn forward_hidden_states_at_layer(
        &mut self,
        token_ids: &[u32],
        extract_layer: Option<usize>,
    ) -> Vec<f32> {
        let saved_cache = self.cache.clone();
        self.reset_caches();
        let d = self.config.hidden_size;
        let seq = token_ids.len();
        if seq == 0 {
            self.cache = saved_cache;
            return Vec::new();
        }
        let mut embeds = vec![0.0f32; seq * d];
        self.embed_tokens_batch(token_ids, &mut embeds);
        let (h, _) = self.forward_embeds_internal(
            &embeds,
            seq,
            Some(token_ids),
            0,
            extract_layer,
            false,
        );
        self.cache = saved_cache;
        h
    }

    pub fn forward_prefill_layer_residuals(&mut self, token_ids: &[u32]) -> Vec<Vec<f32>> {
        self.reset_caches();
        if token_ids.is_empty() {
            return vec![vec![0.0f32; self.config.hidden_size]; self.layers.len()];
        }
        let d = self.config.hidden_size;
        let seq = token_ids.len();
        let mut embeds = vec![0.0f32; seq * d];
        self.embed_tokens_batch(token_ids, &mut embeds);
        let (_, resids) =
            self.forward_embeds_internal(&embeds, seq, Some(token_ids), 0, None, true);
        self.cache.current_len = seq;
        resids
    }

    pub fn embed_token_ids_mean(&self, token_ids: &[u32]) -> Vec<f32> {
        let d = self.config.hidden_size;
        if token_ids.is_empty() || d == 0 {
            return vec![0.0f32; d];
        }
        let max_rows = self.embedding_num_rows();
        let mut acc = vec![0.0f64; d];
        let mut row = vec![0.0f32; d];
        let mut count = 0usize;
        for &tid in token_ids {
            if (tid as usize) < max_rows {
                self.read_embedding_row(tid as usize, &mut row);
                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                    *a += v as f64;
                }
                count += 1;
            }
        }
        if count == 0 {
            return vec![0.0f32; d];
        }
        let inv = 1.0 / (count as f64);
        acc.into_iter().map(|v| (v * inv) as f32).collect()
    }

    pub fn embedding_rms(&self, max_tokens: usize) -> f32 {
        let d = self.config.hidden_size;
        let n_rows = self.embedding_num_rows().min(max_tokens);
        if d == 0 || n_rows == 0 {
            return 0.0;
        }
        let mut sum_sq = 0.0f64;
        let mut nonzero = 0usize;
        let mut row = vec![0.0f32; d];
        for tid in 0..n_rows {
            self.read_embedding_row(tid, &mut row);
            let sq: f64 = row[..d].iter().map(|&v| (v as f64) * (v as f64)).sum();
            if sq > 0.0 && sq.is_finite() {
                sum_sq += sq;
                nonzero += 1;
            }
        }
        if nonzero == 0 {
            0.0
        } else {
            (sum_sq / ((nonzero * d) as f64)).sqrt() as f32
        }
    }

}

// ============================================================================
// Multi-Shard Safetensors Loader for DeepSeek-V4.1-Flash
// ============================================================================

#[cfg(feature = "native-io")]
fn find_scale_tensor_name(archive: &SafeTensorsArchive, base_weight_name: &str) -> Option<String> {
    let stem = base_weight_name
        .strip_suffix(".weight")
        .unwrap_or(base_weight_name);
    let candidates = [
        format!("{base_weight_name}_scale_inv"),
        format!("{base_weight_name}_scales_inv"),
        format!("{base_weight_name}_scale"),
        format!("{base_weight_name}_scales"),
        format!("{stem}.weight_scale_inv"),
        format!("{stem}.weight_scales_inv"),
        format!("{stem}.weight_scale"),
        format!("{stem}.weight_scales"),
        format!("{stem}.scale_inv"),
        format!("{stem}.scales_inv"),
        format!("{stem}.scale"),
        format!("{stem}.scales"),
        format!("{stem}_scale_inv"),
        format!("{stem}_scales_inv"),
        format!("{stem}_scale"),
        format!("{stem}_scales"),
    ];
    for c in candidates {
        if archive.contains(&c) {
            return Some(c);
        }
    }
    None
}

#[cfg(feature = "native-io")]
fn is_auxiliary_scale_tensor_name(name: &str) -> bool {
    // mHC learnable dynamic scaling vectors (`hc_attn_scale`, `hc_ffn_scale`, `hc_mlp_scale`,
    // `attn_hc.scale`, `ffn_hc.scale`) are model parameters, NOT weight quantization scales!
    if name.ends_with(".hc_attn_scale")
        || name.ends_with(".hc_ffn_scale")
        || name.ends_with(".hc_mlp_scale")
        || name.ends_with(".attn_hc.scale")
        || name.ends_with(".ffn_hc.scale")
        || name == "hc_attn_scale"
        || name == "hc_ffn_scale"
        || name == "hc_mlp_scale"
    {
        return false;
    }
    name.ends_with("_scale_inv")
        || name.ends_with("_scales_inv")
        || name.ends_with("_scale")
        || name.ends_with("_scales")
        || name.ends_with("_scale_2")
        || name.ends_with(".scale_inv")
        || name.ends_with(".scales_inv")
        || name.ends_with(".scale")
        || name.ends_with(".scales")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".input_scale")
        || name.ends_with("_input_scale")
        || name.ends_with(".amax")
        || name.ends_with("_amax")
}

/// Detect PyTorch-exported packed MXFP4 (`float4_e2m1fn_x2` serialized as `Dtype::I8`
/// with `[out_f, (in_f_raw * 2).div_ceil(32)]` `UE8M0`/`F8_E8M0` scales).
#[cfg(feature = "native-io")]
fn is_i8_packed_mxfp4(
    archive: &SafeTensorsArchive,
    scale_name: Option<&str>,
    out_f: usize,
    in_f_raw: usize,
) -> bool {
    let Some(sn) = scale_name else {
        return false;
    };
    let Some(s_info) = archive.tensor_info(sn) else {
        return false;
    };
    matches!(s_info.dtype, Dtype::U8 | Dtype::F8E8M0)
        && s_info.shape.len() == 2
        && s_info.shape[0] == out_f
        && s_info.shape[1] == (in_f_raw * 2).div_ceil(32)
}

#[cfg(feature = "native-io")]
fn load_quant_linear_from_archive(
    archive: &SafeTensorsArchive,
    name: &str,
    default_block: [usize; 2],
    keep_bf16: bool,
) -> Result<QuantLinear> {
    let info = archive
        .tensor_info(name)
        .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
    if info.shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D weight matrix".into(),
            got: format!("{:?} for {name}", info.shape),
        });
    }
    let out_f = info.shape[0];
    let in_f_raw = info.shape[1];
    let scale_name = find_scale_tensor_name(archive, name);
    let i8_is_mxfp4 = info.dtype == Dtype::I8
        && is_i8_packed_mxfp4(archive, scale_name.as_deref(), out_f, in_f_raw);

    match info.dtype {
        Dtype::F8E4M3 => {
            let raw = archive.tensor_data(name)?.to_vec();
            let (scales, br, bc) = if let Some(ref sn) = scale_name {
                let s_info = archive.tensor_info(sn).unwrap();
                let sr = s_info.shape.first().copied().unwrap_or(1).max(1);
                let sc = s_info.shape.get(1).copied().unwrap_or(1).max(1);
                let br = out_f.div_ceil(sr).max(1);
                let bc = in_f_raw.div_ceil(sc).max(1);
                let scales = match s_info.dtype {
                    Dtype::U8 | Dtype::F8E8M0 => {
                        Fp8BlockScales::Ue8m0(archive.tensor_data(sn)?.to_vec())
                    }
                    _ => Fp8BlockScales::F32(archive.tensor_to_f32(sn)?),
                };
                (scales, br, bc)
            } else {
                let br = default_block[0].max(1);
                let bc = default_block[1].max(1);
                let sr = out_f.div_ceil(br);
                let sc = in_f_raw.div_ceil(bc);
                (Fp8BlockScales::Ue8m0(vec![127u8; sr * sc]), br, bc)
            };
            let store = Fp8BlockWeightStore::from_raw(raw, scales, out_f, in_f_raw, br, bc)
                .map_err(LlmError::WeightLoad)?;
            Ok(QuantLinear::Fp8Block(store))
        }
        Dtype::U8 | Dtype::F4E2M1 => {
            // Packed OCP MXFP4 (`[out_f, in_f / 2]` or unpacked shape `[out_f, in_f]` with
            // `out_f * in_f / 2` bytes + `[out_f, in_f / 32]` `UE8M0`/`F8_E8M0` scales)
            let packed = archive.tensor_data(name)?.to_vec();
            let in_f = if packed.len() == out_f.saturating_mul(in_f_raw) {
                in_f_raw * 2
            } else if packed.len().saturating_mul(2) == out_f.saturating_mul(in_f_raw) {
                in_f_raw
            } else {
                in_f_raw * 2
            };
            let scales = if let Some(ref sn) = scale_name {
                let s_info = archive.tensor_info(sn).unwrap();
                if matches!(s_info.dtype, Dtype::U8 | Dtype::F8E8M0) {
                    archive.tensor_data(sn)?.to_vec()
                } else {
                    archive
                        .tensor_to_f32(sn)?
                        .into_iter()
                        .map(klearu_accel::fp8_mxfp4::f32_to_ue8m0_ceil)
                        .collect()
                }
            } else {
                vec![127u8; out_f * in_f.div_ceil(32)]
            };
            let store = MxFp4WeightStore::from_raw(packed, scales, out_f, in_f)
                .map_err(LlmError::WeightLoad)?;
            Ok(QuantLinear::MxFp4(store))
        }
        Dtype::I8 if i8_is_mxfp4 => {
            // PyTorch `float4_e2m1fn_x2` exported as `I8` `[out_f, in_f / 2]` + `F8_E8M0` scales!
            let packed = archive.tensor_data(name)?.to_vec();
            let in_f = in_f_raw * 2;
            let sn = scale_name.as_deref().unwrap();
            let scales = archive.tensor_data(sn)?.to_vec();
            let store = MxFp4WeightStore::from_raw(packed, scales, out_f, in_f)
                .map_err(LlmError::WeightLoad)?;
            Ok(QuantLinear::MxFp4(store))
        }
        Dtype::BF16 if keep_bf16 => {
            let raw = archive.tensor_data(name)?;
            let store = ContiguousBf16WeightStore::from_bf16_le_bytes(out_f, in_f_raw, raw);
            Ok(QuantLinear::Bf16(store))
        }
        _ => {
            let f32s = archive.tensor_to_f32(name)?;
            Ok(QuantLinear::from_f32(out_f, in_f_raw, &f32s))
        }
    }
}

#[cfg(feature = "native-io")]
fn strip_ds41_prefix(name: &str) -> &str {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name)
}

#[cfg(feature = "native-io")]
fn load_quant_linear_mmap_from_archive(
    archive: &SafeTensorsArchive,
    name: &str,
    default_block: [usize; 2],
    keep_bf16: bool,
) -> Result<QuantLinear> {
    let info = archive
        .tensor_info(name)
        .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
    if info.shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D weight matrix".into(),
            got: format!("{:?} for {name}", info.shape),
        });
    }
    let out_f = info.shape[0];
    let in_f_raw = info.shape[1];
    let scale_name = find_scale_tensor_name(archive, name);
    let i8_is_mxfp4 = info.dtype == Dtype::I8
        && is_i8_packed_mxfp4(archive, scale_name.as_deref(), out_f, in_f_raw);

    match info.dtype {
        Dtype::U8 | Dtype::F4E2M1 => {
            // Zero-copy disk-mmap OCP MXFP4 (`[out_f, in_f / 2]` or unpacked shape `[out_f, in_f]`
            // + `[out_f, in_f / 32]` `UE8M0`/`F8_E8M0` scales)
            let packed = archive.mmap_tensor_ref(name)?;
            let packed_len = packed.raw_bytes().len();
            let (in_f, expected_packed) = if packed_len == out_f.saturating_mul(in_f_raw) {
                (in_f_raw * 2, out_f.saturating_mul(in_f_raw))
            } else if packed_len.saturating_mul(2) == out_f.saturating_mul(in_f_raw) {
                (in_f_raw, out_f.saturating_mul(in_f_raw) / 2)
            } else {
                (
                    in_f_raw * 2,
                    out_f
                        .checked_mul(in_f_raw)
                        .ok_or_else(|| LlmError::WeightLoad("MXFP4 packed shape overflow".into()))?,
                )
            };
            if packed_len != expected_packed {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap MXFP4 packed byte length {packed_len} != {out_f}x{in_f_raw} ({expected_packed})",
                )));
            }
            let expected_scales = out_f * in_f.div_ceil(32);
            let (scales, scales_alt) = if let Some(ref sn) = scale_name {
                let s_info = archive.tensor_info(sn).unwrap();
                let s_ref = archive.mmap_tensor_ref(sn)?;
                if matches!(s_info.dtype, Dtype::U8 | Dtype::F8E8M0) {
                    if s_ref.raw_bytes().len() != expected_scales {
                        return Err(LlmError::WeightLoad(format!(
                            "Mmap MXFP4 scale byte length {} != {expected_scales} for {sn}",
                            s_ref.raw_bytes().len()
                        )));
                    }
                    (Some(s_ref), None)
                } else {
                    // Keep non-UE8M0 scales (e.g. NVFP4 F8_E4M3, BF16, F16, F32) strictly zero-copy mmap!
                    (None, Some(s_ref))
                }
            } else {
                // Zero-heap implicit unit scale (no 17 GB Vec<u8> allocation!).
                (None, None)
            };
            Ok(QuantLinear::MmapMxFp4(MmapMxFp4Weight {
                packed,
                scales,
                scales_alt,
                scales_fallback: Vec::new(),
                out_features: out_f,
                in_features: in_f,
            }))
        }
        Dtype::I8 if i8_is_mxfp4 => {
            // Zero-copy disk-mmap PyTorch `float4_e2m1fn_x2` exported as `I8` + `F8_E8M0` scales!
            let packed = archive.mmap_tensor_ref(name)?;
            let in_f = in_f_raw * 2;
            let expected_packed = out_f
                .checked_mul(in_f_raw)
                .ok_or_else(|| LlmError::WeightLoad("MXFP4 I8 packed shape overflow".into()))?;
            if packed.raw_bytes().len() != expected_packed {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap MXFP4(I8) packed byte length {} != {out_f}x{in_f_raw} ({expected_packed})",
                    packed.raw_bytes().len()
                )));
            }
            let sn = scale_name.as_deref().unwrap();
            let s_ref = archive.mmap_tensor_ref(sn)?;
            let expected_scales = out_f * in_f.div_ceil(32);
            if s_ref.raw_bytes().len() != expected_scales {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap MXFP4(I8) scale byte length {} != {expected_scales} for {sn}",
                    s_ref.raw_bytes().len()
                )));
            }
            Ok(QuantLinear::MmapMxFp4(MmapMxFp4Weight {
                packed,
                scales: Some(s_ref),
                scales_alt: None,
                scales_fallback: Vec::new(),
                out_features: out_f,
                in_features: in_f,
            }))
        }
        Dtype::F8E4M3 => {
            // Zero-copy disk-mmap OCP FP8 (`[out_f, in_f]` + UE8M0 or F32/BF16 mmap block scales)
            let data = archive.mmap_tensor_ref(name)?;
            let expected_data = out_f
                .checked_mul(in_f_raw)
                .ok_or_else(|| LlmError::WeightLoad("FP8 shape overflow".into()))?;
            if data.raw_bytes().len() != expected_data {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap FP8 data byte length {} != {expected_data}",
                    data.raw_bytes().len()
                )));
            }
            let (scales_ue8m0, scales_alt, br, bc) = if let Some(ref sn) = scale_name {
                let s_info = archive.tensor_info(sn).unwrap();
                let sr = s_info.shape.first().copied().unwrap_or(1).max(1);
                let sc = s_info.shape.get(1).copied().unwrap_or(1).max(1);
                let br = out_f.div_ceil(sr).max(1);
                let bc = in_f_raw.div_ceil(sc).max(1);
                let expected_scales = out_f.div_ceil(br) * in_f_raw.div_ceil(bc);
                let s_ref = archive.mmap_tensor_ref(sn)?;
                match s_info.dtype {
                    Dtype::U8 | Dtype::F8E8M0 => {
                        if s_ref.raw_bytes().len() != expected_scales {
                            return Err(LlmError::WeightLoad(format!(
                                "Mmap FP8 scale byte length {} != {expected_scales} for {sn}",
                                s_ref.raw_bytes().len()
                            )));
                        }
                        (Some(s_ref), None, br, bc)
                    }
                    _ => (None, Some(s_ref), br, bc),
                }
            } else {
                let br = default_block[0].max(1);
                let bc = default_block[1].max(1);
                (None, None, br, bc)
            };
            Ok(QuantLinear::MmapFp8(MmapFp8Weight {
                data,
                scales_ue8m0,
                scales_alt,
                scales_f32: None,
                out_features: out_f,
                in_features: in_f_raw,
                block_r: br,
                block_c: bc,
            }))
        }
        Dtype::BF16 => {
            let data = archive.mmap_tensor_ref(name)?;
            let expected = out_f
                .checked_mul(in_f_raw)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| LlmError::WeightLoad("Mmap BF16 shape overflow".into()))?;
            if data.raw_bytes().len() != expected {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap BF16 byte length {} != {expected}",
                    data.raw_bytes().len()
                )));
            }
            Ok(QuantLinear::MmapBf16(MmapBf16Weight {
                data,
                out_features: out_f,
                in_features: in_f_raw,
            }))
        }
        Dtype::F16 => {
            let data = archive.mmap_tensor_ref(name)?;
            let expected = out_f
                .checked_mul(in_f_raw)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| LlmError::WeightLoad("Mmap F16 shape overflow".into()))?;
            if data.raw_bytes().len() != expected {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap F16 byte length {} != {expected}",
                    data.raw_bytes().len()
                )));
            }
            Ok(QuantLinear::MmapF16(MmapF16Weight {
                data,
                out_features: out_f,
                in_features: in_f_raw,
            }))
        }
        Dtype::I8 => {
            let data = archive.mmap_tensor_ref(name)?;
            let expected = out_f
                .checked_mul(in_f_raw)
                .ok_or_else(|| LlmError::WeightLoad("Mmap I8 shape overflow".into()))?;
            if data.raw_bytes().len() != expected {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap I8 byte length {} != {expected}",
                    data.raw_bytes().len()
                )));
            }
            let scales = scale_name
                .as_deref()
                .and_then(|sn| archive.mmap_tensor_ref(sn).ok());
            Ok(QuantLinear::MmapI8(MmapI8Weight {
                data,
                scales,
                out_features: out_f,
                in_features: in_f_raw,
            }))
        }
        Dtype::F32 => {
            let data = archive.mmap_tensor_ref(name)?;
            let expected = out_f
                .checked_mul(in_f_raw)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| LlmError::WeightLoad("Mmap F32 shape overflow".into()))?;
            if data.raw_bytes().len() != expected {
                return Err(LlmError::WeightLoad(format!(
                    "Mmap F32 byte length {} != {expected}",
                    data.raw_bytes().len()
                )));
            }
            Ok(QuantLinear::MmapF32(MmapF32Weight {
                data,
                out_features: out_f,
                in_features: in_f_raw,
            }))
        }
        other => {
            // Hard safety rail: never silently upcast a huge tensor of an unexpected dtype
            // (e.g., packed U32/I32 or F8_E5M2) into 4-byte FP32 heap RAM!
            if info.data_len > 16 * 1024 * 1024 {
                return Err(LlmError::WeightLoad(format!(
                    "Refusing to materialize large tensor `{name}` (dtype={other:?}, shape={:?}, {} MB) into heap FP32",
                    info.shape,
                    info.data_len / (1024 * 1024)
                )));
            }
            load_quant_linear_from_archive(archive, name, default_block, keep_bf16)
        }
    }
}

#[cfg(feature = "native-io")]
fn resolve_mmap_experts_from_env(total_archive_bytes: u64) -> bool {
    let threshold_gb: u64 = std::env::var("KLEARU_MMAP_EXPERTS_THRESHOLD_GB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(8);
    match std::env::var("KLEARU_MMAP_EXPERTS")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes") => true,
        Some("0" | "false" | "no") => false,
        _ => total_archive_bytes >= threshold_gb.saturating_mul(1024 * 1024 * 1024),
    }
}

/// Load a complete `DeepSeek-V4.1-Flash` model from a HuggingFace checkpoint directory.
///
/// Honors environment variables:
/// - `KLEARU_MMAP_EXPERTS` (`"1"` / `"0"` / `"auto"`, threshold `KLEARU_MMAP_EXPERTS_THRESHOLD_GB`, default 16 GB)
/// - `KLEARU_EXPERT_CACHE_MB` (default `4096` MB; `0` = direct zero-copy mmap streaming)
/// - `KLEARU_DS41_LEECH_BITS` (`"1.5"` / `"2.5"` / `"mixed"`)
/// - `KLEARU_CATS_KEEP_RATIO` (default `1.0`)
#[cfg(feature = "native-io")]
pub fn load_deepseek_v41_from_dir(
    model_dir: &Path,
    config: LlmConfig,
    keep_bf16: bool,
) -> Result<DeepseekV41Model> {
    let archive = SafeTensorsArchive::open_dir(model_dir)?;
    let total_archive_bytes: u64 = archive
        .tensor_names()
        .filter_map(|n| archive.tensor_info(n))
        .map(|info| info.data_len as u64)
        .sum();
    let mmap_routed_experts = resolve_mmap_experts_from_env(total_archive_bytes);
    let host_cache_mb: usize = std::env::var("KLEARU_EXPERT_CACHE_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(4096);

    let kds41_path = model_dir.join("experts.kds41");
    let mut kds41_reader = if kds41_path.exists() {
        let reader = Ds41CompressedReader::open(&kds41_path)?;
        tracing::info!(
            path = %kds41_path.display(),
            mode = ?reader.header().mode,
            layers = reader.num_layers(),
            backbone_leech_bits = ?reader.header().backbone_leech_bits,
            "detected .kds41 compressed MoE archive; auto-loading compressed routed experts"
        );
        Some(reader)
    } else {
        None
    };
    let header_backbone_leech = kds41_reader
        .as_ref()
        .and_then(|r| r.header().backbone_leech_bits);

    let mut model = load_deepseek_v41_from_archive(
        &archive,
        config,
        keep_bf16,
        mmap_routed_experts,
        host_cache_mb.saturating_mul(1024 * 1024),
        kds41_reader.as_mut(),
    )?;

    // Optional automatic zero-LUT Leech lattice quantization (`KLEARU_DS41_LEECH_BITS`
    // or `.kds41` header `backbone_leech_bits` hint).
    let env_leech = std::env::var("KLEARU_DS41_LEECH_BITS")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    match env_leech.as_deref() {
        Some("none" | "0" | "false" | "off") => {
            // Explicitly disabled; override `.kds41` header hint.
        }
        Some("backbone-2.5" | "backbone_2.5" | "backbone") => {
            let summary = model.quantize_backbone_to_leech(LeechBits::Bit2_5, 256);
            tracing::info!(
                mode = "backbone-2.5",
                attn_tensors = summary.attn_tensors_quantized,
                ratio = format!("{:.2}x", summary.compression_ratio()),
                mb_after = summary.bytes_after / (1024 * 1024),
                "quantized DeepSeek-V4.1 backbone to zero-LUT Leech lattice"
            );
        }
        Some("backbone-1.5" | "backbone_1.5") => {
            let summary = model.quantize_backbone_to_leech(LeechBits::Bit1_5, 256);
            tracing::info!(
                mode = "backbone-1.5",
                attn_tensors = summary.attn_tensors_quantized,
                ratio = format!("{:.2}x", summary.compression_ratio()),
                mb_after = summary.bytes_after / (1024 * 1024),
                "quantized DeepSeek-V4.1 backbone to zero-LUT Leech lattice"
            );
        }
        Some(spec) => {
            let pair = match spec {
                "1.5" | "1_5" | "bit1_5" => Some((Some(LeechBits::Bit1_5), Some(LeechBits::Bit1_5))),
                "2.5" | "2_5" | "bit2_5" => Some((Some(LeechBits::Bit2_5), Some(LeechBits::Bit2_5))),
                "mixed" => Some((Some(LeechBits::Bit2_5), Some(LeechBits::Bit1_5))),
                _ => None,
            };
            if let Some((attn_bits, expert_bits)) = pair {
                let summary = model.quantize_to_leech(attn_bits, expert_bits, 256);
                tracing::info!(
                    mode = %spec,
                    attn_tensors = summary.attn_tensors_quantized,
                    expert_tensors = summary.expert_tensors_quantized,
                    ratio = format!("{:.2}x", summary.compression_ratio()),
                    mb_after = summary.bytes_after / (1024 * 1024),
                    "quantized DeepSeek-V4.1 weights to zero-LUT Leech lattice"
                );
            } else if let Some(bits) = header_backbone_leech {
                let summary = model.quantize_backbone_to_leech(bits, 256);
                tracing::info!(
                    bits = ?bits,
                    attn_tensors = summary.attn_tensors_quantized,
                    ratio = format!("{:.2}x", summary.compression_ratio()),
                    mb_after = summary.bytes_after / (1024 * 1024),
                    "auto-quantized DeepSeek-V4.1 backbone from .kds41 header hint"
                );
            }
        }
        None => {
            if let Some(bits) = header_backbone_leech {
                let summary = model.quantize_backbone_to_leech(bits, 256);
                tracing::info!(
                    bits = ?bits,
                    attn_tensors = summary.attn_tensors_quantized,
                    ratio = format!("{:.2}x", summary.compression_ratio()),
                    mb_after = summary.bytes_after / (1024 * 1024),
                    "auto-quantized DeepSeek-V4.1 backbone from .kds41 header hint"
                );
            }
        }
    }

    Ok(model)
}

/// Load a `DeepSeek-V4.1-Flash` model with explicit disk-mmap routed expert and host LRU cache
/// configuration (bypassing process environment variables; still auto-loads `experts.kds41` if present).
#[cfg(feature = "native-io")]
pub fn load_deepseek_v41_from_dir_with_options(
    model_dir: &Path,
    config: LlmConfig,
    keep_bf16: bool,
    mmap_routed_experts: bool,
    host_cache_bytes: usize,
) -> Result<DeepseekV41Model> {
    let archive = SafeTensorsArchive::open_dir(model_dir)?;
    let kds41_path = model_dir.join("experts.kds41");
    let mut kds41_reader = if kds41_path.exists() {
        Some(Ds41CompressedReader::open(&kds41_path)?)
    } else {
        None
    };
    let header_backbone_leech = kds41_reader
        .as_ref()
        .and_then(|r| r.header().backbone_leech_bits);
    let mut model = load_deepseek_v41_from_archive(
        &archive,
        config,
        keep_bf16,
        mmap_routed_experts,
        host_cache_bytes,
        kds41_reader.as_mut(),
    )?;
    if let Some(bits) = header_backbone_leech {
        let disabled = std::env::var("KLEARU_DS41_LEECH_BITS")
            .ok()
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "0" | "false" | "off"));
        if !disabled {
            let _ = model.quantize_backbone_to_leech(bits, 256);
        }
    }
    Ok(model)
}

#[cfg(feature = "native-io")]
fn load_deepseek_v41_from_archive(
    archive: &SafeTensorsArchive,
    config: LlmConfig,
    keep_bf16: bool,
    mmap_routed_experts: bool,
    host_cache_bytes: usize,
    mut kds41_reader: Option<&mut Ds41CompressedReader>,
) -> Result<DeepseekV41Model> {
    let mut model = DeepseekV41Model::new_with_options(config, mmap_routed_experts);
    model.set_host_expert_cache(Arc::new(HostExpertLruCache::new(host_cache_bytes)));
    let default_block = model
        .ds_config
        .quantization
        .as_ref()
        .map_or([32, 32], |q| q.weight_block_size);
    let swiglu_limit = model.ds_config.swiglu_limit;

    // Collect sorted tensor names + dtype histogram so deterministic loading and auditing are guaranteed.
    let mut names: Vec<String> = archive.tensor_names().map(String::from).collect();
    names.sort();
    let mut total_archive_bytes: u64 = 0;
    let mut dtype_counts: HashMap<&'static str, usize> = HashMap::new();
    for n in &names {
        if let Some(info) = archive.tensor_info(n) {
            total_archive_bytes = total_archive_bytes.saturating_add(info.data_len as u64);
            let tag = match info.dtype {
                Dtype::F64 => "F64",
                Dtype::F32 => "F32",
                Dtype::F16 => "F16",
                Dtype::BF16 => "BF16",
                Dtype::F8E4M3 => "F8_E4M3",
                Dtype::F8E5M2 => "F8_E5M2",
                Dtype::F8E8M0 => "F8_E8M0",
                Dtype::F4E2M1 => "F4_E2M1",
                Dtype::Bool => "BOOL",
                Dtype::U8 => "U8",
                Dtype::I8 => "I8",
                Dtype::U16 => "U16",
                Dtype::I16 => "I16",
                Dtype::I32 => "I32",
                Dtype::I64 => "I64",
                Dtype::U32 => "U32",
                Dtype::U64 => "U64",
            };
            *dtype_counts.entry(tag).or_insert(0) += 1;
        }
    }

    // Deferred maps for assembling multi-tensor modules (`wo_a`+`wo_b`, experts, Engram, DSpark MTP).
    let mut wo_a_map: HashMap<usize, QuantLinear> = HashMap::new();
    let mut wo_b_map: HashMap<usize, QuantLinear> = HashMap::new();
    let mut expert_parts: HashMap<(usize, isize), (Option<QuantLinear>, Option<QuantLinear>, Option<QuantLinear>, Option<QuantLinear>)> = HashMap::new();
    let mut mtp_wo_a_map: HashMap<usize, QuantLinear> = HashMap::new();
    let mut mtp_wo_b_map: HashMap<usize, QuantLinear> = HashMap::new();
    let mut mtp_expert_parts: HashMap<(usize, isize), (Option<QuantLinear>, Option<QuantLinear>, Option<QuantLinear>, Option<QuantLinear>)> = HashMap::new();
    // expert_key: -1 = shared_expert, -2 = dense_mlp, >= 0 = routed expert id

    let mut fp8_count = 0usize;
    let mut mxfp4_count = 0usize;
    let mut mmap_expert_count = 0usize;
    let mut bf16_count = 0usize;
    let mut f32_count = 0usize;
    let mut engram_tables = 0usize;
    let mut has_mtp_tensors = false;
    let mut skipped_count = 0usize;
    let mut sample_skipped_names: Vec<String> = Vec::new();
    let mut record_skip = |n: &str| {
        skipped_count += 1;
        if sample_skipped_names.len() < 12 {
            sample_skipped_names.push(n.to_string());
        }
    };

    let tally_lin = |ql: &QuantLinear,
                     fp8: &mut usize,
                     fp4: &mut usize,
                     mm: &mut usize,
                     bf: &mut usize,
                     f32c: &mut usize| match ql {
        QuantLinear::Fp8Block(_) => *fp8 += 1,
        QuantLinear::MxFp4(_) => *fp4 += 1,
        QuantLinear::MmapMxFp4(_)
        | QuantLinear::MmapFp8(_)
        | QuantLinear::MmapBf16(_)
        | QuantLinear::MmapF16(_)
        | QuantLinear::MmapI8(_)
        | QuantLinear::MmapF32(_) => *mm += 1,
        QuantLinear::Bf16(_) => *bf += 1,
        QuantLinear::F32(_) => *f32c += 1,
        QuantLinear::Leech(_) => {}
    };
    let load_backbone_linear = |name: &str| -> Result<QuantLinear> {
        if mmap_routed_experts {
            load_quant_linear_mmap_from_archive(archive, name, default_block, keep_bf16)
        } else {
            load_quant_linear_from_archive(archive, name, default_block, keep_bf16)
        }
    };

    for name in &names {
        // Scale / auxiliary quantization metadata tensors are consumed with their parent weight tensor.
        if is_auxiliary_scale_tensor_name(name) {
            continue;
        }

        let norm = strip_ds41_prefix(name);

        if norm == "embed_tokens.weight" || norm == "embed.weight" {
            let info = archive.tensor_info(name).unwrap();
            if info.shape.len() == 2 {
                if mmap_routed_experts {
                    model.embedding_mmap = Some(archive.mmap_tensor_ref(name)?);
                    model.embedding_scales_mmap = find_scale_tensor_name(archive, name)
                        .and_then(|sn| archive.mmap_tensor_ref(&sn).ok());
                } else {
                    let data = archive.tensor_to_f32(name)?;
                    model.embedding.weights =
                        ContiguousWeightStore::from_row_major(info.shape[0], info.shape[1], &data);
                }
            }
            continue;
        }
        if name == "lm_head.weight" || norm == "lm_head.weight" || norm == "head.weight" {
            let ql = load_backbone_linear(name)?;
            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
            model.lm_head = Some(ql);
            continue;
        }
        if norm == "norm.weight" {
            let data = archive.tensor_to_f32(name)?;
            model.final_norm.weight = data;
            continue;
        }

        if let Some(mtp_rest) = norm.strip_prefix("mtp.") {
            has_mtp_tensors = true;
            if let Some(dot) = mtp_rest.find('.') {
                if let Ok(stage_idx) = mtp_rest[..dot].parse::<usize>() {
                    let msuf = &mtp_rest[dot + 1..];
                    let main_n = model.layers.len();
                    let min_stages = model
                        .ds_config
                        .num_nextn_predict_layers
                        .max(stage_idx + 1);
                    let mtp = model.dspark_mtp.get_or_insert_with(|| {
                        DeepseekDsparkMtp::new_skeleton(
                            &model.config,
                            &model.ds_config,
                            min_stages,
                            main_n,
                            &model.host_expert_cache,
                        )
                    });
                    while mtp.layers.len() <= stage_idx {
                        let s = mtp.layers.len();
                        mtp.layers.push(DeepseekDsparkMtp::build_stage_layer(
                            &model.config,
                            &model.ds_config,
                            s,
                            main_n,
                            &model.host_expert_cache,
                        ));
                    }

                    // Stage-0 / final-stage DSpark head tensors
                    match msuf {
                        "main_proj.weight" => {
                            mtp.main_proj = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        "main_norm.weight" => {
                            mtp.main_norm.weight = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "norm.weight" => {
                            mtp.final_norm.weight = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "markov_head.embed.weight" => {
                            mtp.markov_embed = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        "markov_head.head.weight" => {
                            mtp.markov_head = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        "confidence_head.proj.weight" => {
                            mtp.confidence_proj = Some(archive.tensor_to_f32(name)?);
                            continue;
                        }
                        "input_layernorm.weight" | "attn_norm.weight" => {
                            mtp.layers[stage_idx].attn_norm.weight = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "post_attention_layernorm.weight" | "ffn_norm.weight" => {
                            mtp.layers[stage_idx].mlp_norm.weight = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "hc_attn_fn" | "hc_attn_fn.weight" | "attn_hc.fn.weight" => {
                            mtp.layers[stage_idx].attn_mhc.fn_weight = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        "hc_attn_base" | "attn_hc.base" => {
                            mtp.layers[stage_idx].attn_mhc.base = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "hc_attn_scale" | "attn_hc.scale" => {
                            mtp.layers[stage_idx].attn_mhc.scale = Some(archive.tensor_to_f32(name)?);
                            continue;
                        }
                        "hc_ffn_fn" | "hc_ffn_fn.weight" | "hc_mlp_fn" | "hc_mlp_fn.weight" | "ffn_hc.fn.weight" => {
                            mtp.layers[stage_idx].ffn_mhc.fn_weight = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        "hc_ffn_base" | "hc_mlp_base" | "ffn_hc.base" => {
                            mtp.layers[stage_idx].ffn_mhc.base = archive.tensor_to_f32(name)?;
                            continue;
                        }
                        "hc_ffn_scale" | "hc_mlp_scale" | "ffn_hc.scale" => {
                            mtp.layers[stage_idx].ffn_mhc.scale = Some(archive.tensor_to_f32(name)?);
                            continue;
                        }
                        _ => {}
                    }

                    if let Some(attn_suf) = msuf
                        .strip_prefix("self_attn.")
                        .or_else(|| msuf.strip_prefix("attn."))
                    {
                        let attn = &mut mtp.layers[stage_idx].attention;
                        match attn_suf {
                            "attn_sink" | "attn_sink.weight" => {
                                attn.attn_sink = Some(archive.tensor_to_f32(name)?);
                            }
                            "wq_a.weight" | "q_a_proj.weight" => {
                                attn.wq_a = Some(load_backbone_linear(name)?);
                            }
                            "q_norm.weight" | "q_a_layernorm.weight" => {
                                let w = archive.tensor_to_f32(name)?;
                                let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                                rn.weight = w;
                                attn.q_norm = Some(rn);
                            }
                            "wq_b.weight" | "q_b_proj.weight" => {
                                attn.wq_b = Some(load_backbone_linear(name)?);
                            }
                            "wkv.weight" | "wkv_a.weight" => {
                                attn.wkv = Some(load_backbone_linear(name)?);
                            }
                            "kv_norm.weight" | "kv_a_layernorm.weight" => {
                                let w = archive.tensor_to_f32(name)?;
                                let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                                rn.weight = w;
                                attn.kv_norm = Some(rn);
                            }
                            "wo_a.weight" | "o_a_proj.weight" => {
                                mtp_wo_a_map.insert(stage_idx, load_backbone_linear(name)?);
                            }
                            "wo_b.weight" | "o_b_proj.weight" => {
                                mtp_wo_b_map.insert(stage_idx, load_backbone_linear(name)?);
                            }
                            "wo.weight" | "o_proj.weight" => {
                                attn.out_proj = DeepseekOutProj::Dense(load_backbone_linear(name)?);
                            }
                            _ => {}
                        }
                        continue;
                    }

                    if let Some(mlp_suf) = msuf
                        .strip_prefix("mlp.")
                        .or_else(|| msuf.strip_prefix("ffn."))
                    {
                        if mlp_suf == "gate.weight" || mlp_suf == "router.weight" {
                            mtp.layers[stage_idx].moe.router_gate = Some(load_backbone_linear(name)?);
                            continue;
                        }
                        if mlp_suf == "gate.bias" || mlp_suf == "gate.e_score_correction_bias" {
                            mtp.layers[stage_idx].moe.e_score_correction_bias =
                                Some(archive.tensor_to_f32(name)?);
                            continue;
                        }
                        if mlp_suf == "gate.bias_vl" {
                            continue;
                        }
                        if let Some(sh_suf) = mlp_suf
                            .strip_prefix("shared_experts.")
                            .or_else(|| mlp_suf.strip_prefix("shared_expert."))
                        {
                            let entry = mtp_expert_parts.entry((stage_idx, -1)).or_default();
                            match sh_suf {
                                "gate_proj.weight" | "w1.weight" => {
                                    entry.0 = Some(load_backbone_linear(name)?);
                                }
                                "up_proj.weight" | "w3.weight" => {
                                    entry.1 = Some(load_backbone_linear(name)?);
                                }
                                "gate_up_proj.weight" => {
                                    entry.2 = Some(load_backbone_linear(name)?);
                                }
                                "down_proj.weight" | "w2.weight" => {
                                    entry.3 = Some(load_backbone_linear(name)?);
                                }
                                _ => {}
                            }
                            continue;
                        }
                        if let Some(exp_rest) = mlp_suf.strip_prefix("experts.") {
                            if let Some(edot) = exp_rest.find('.') {
                                if let Ok(exp_id) = exp_rest[..edot].parse::<usize>() {
                                    let esuf = &exp_rest[edot + 1..];
                                    if matches!(
                                        esuf,
                                        "gate_proj.weight"
                                            | "w1.weight"
                                            | "up_proj.weight"
                                            | "w3.weight"
                                            | "gate_up_proj.weight"
                                            | "down_proj.weight"
                                            | "w2.weight"
                                    ) {
                                        let entry = mtp_expert_parts
                                            .entry((stage_idx, exp_id as isize))
                                            .or_default();
                                        let ql = if mmap_routed_experts {
                                            load_quant_linear_mmap_from_archive(
                                                archive,
                                                name,
                                                default_block,
                                                keep_bf16,
                                            )?
                                        } else {
                                            load_quant_linear_from_archive(
                                                archive,
                                                name,
                                                default_block,
                                                keep_bf16,
                                            )?
                                        };
                                        match esuf {
                                            "gate_proj.weight" | "w1.weight" => entry.0 = Some(ql),
                                            "up_proj.weight" | "w3.weight" => entry.1 = Some(ql),
                                            "gate_up_proj.weight" => entry.2 = Some(ql),
                                            "down_proj.weight" | "w2.weight" => entry.3 = Some(ql),
                                            _ => {}
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }
        if norm.contains(".mtp.") {
            has_mtp_tensors = true;
            continue;
        }
        // Intentionally ignore vision-encoder / aligner / VL image delimiter tensors in text-only runtime.
        if norm.starts_with("vision.")
            || norm.starts_with("aligner.")
            || norm == "image_start"
            || norm == "image_end"
            || norm == "image_newline"
        {
            continue;
        }

        let Some(rest) = norm.strip_prefix("layers.") else {
            record_skip(name);
            continue;
        };
        let Some(dot) = rest.find('.') else {
            continue;
        };
        let Ok(layer_idx) = rest[..dot].parse::<usize>() else {
            continue;
        };
        if layer_idx >= model.layers.len() {
            // DeepSeek V3/V4 stores native Multi-Token Prediction (MTP) layers at `layers.{num_layers}.*`.
            has_mtp_tensors = true;
            continue;
        }
        let suffix = &rest[dot + 1..];

        // --- Layer Norms ---
        if suffix == "input_layernorm.weight" || suffix == "attn_norm.weight" {
            model.layers[layer_idx].attn_norm.weight = archive.tensor_to_f32(name)?;
            continue;
        }
        if suffix == "post_attention_layernorm.weight" || suffix == "ffn_norm.weight" {
            model.layers[layer_idx].mlp_norm.weight = archive.tensor_to_f32(name)?;
            continue;
        }

        // --- mHC Hyper-Connections ---
        if suffix == "hc_attn_fn" || suffix == "hc_attn_fn.weight" || suffix == "attn_hc.fn.weight" {
            let ql = load_backbone_linear(name)?;
            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
            model.layers[layer_idx].attn_mhc.fn_weight = Some(ql);
            continue;
        }
        if suffix == "hc_attn_base" || suffix == "attn_hc.base" {
            model.layers[layer_idx].attn_mhc.base = archive.tensor_to_f32(name)?;
            continue;
        }
        if suffix == "hc_attn_scale" || suffix == "attn_hc.scale" {
            model.layers[layer_idx].attn_mhc.scale = Some(archive.tensor_to_f32(name)?);
            continue;
        }
        if suffix == "hc_ffn_fn"
            || suffix == "hc_ffn_fn.weight"
            || suffix == "hc_mlp_fn"
            || suffix == "hc_mlp_fn.weight"
            || suffix == "ffn_hc.fn.weight"
        {
            let ql = load_backbone_linear(name)?;
            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
            model.layers[layer_idx].ffn_mhc.fn_weight = Some(ql);
            continue;
        }
        if suffix == "hc_ffn_base" || suffix == "hc_mlp_base" || suffix == "ffn_hc.base" {
            model.layers[layer_idx].ffn_mhc.base = archive.tensor_to_f32(name)?;
            continue;
        }
        if suffix == "hc_ffn_scale" || suffix == "hc_mlp_scale" || suffix == "ffn_hc.scale" {
            model.layers[layer_idx].ffn_mhc.scale = Some(archive.tensor_to_f32(name)?);
            continue;
        }

        // --- Engram Conditional Memory (Zero-Copy Mmap!) ---
        if let Some(eg_suf) = suffix.strip_prefix("engram.") {
            let eg = model.layers[layer_idx].engram.get_or_insert_with(|| {
                let init_vocab = if model.ds_config.engram_compressed_vocab_size > 0 {
                    model.ds_config.engram_compressed_vocab_size
                } else {
                    model.config.vocab_size.max(1)
                };
                DeepseekEngramModule::new(
                    layer_idx,
                    model.ds_config.hc_mult.max(1),
                    model.ds_config.engram_max_ngram_size,
                    model.ds_config.engram_n_heads_per_ngram,
                    model.ds_config.engram_pad_token_id,
                    init_vocab,
                    model.ds_config.engram_clamp_value,
                    model.config.rms_norm_eps,
                    None,
                    None,
                )
            });
            match eg_suf {
                "embed.weight" | "embed" | "embedding.weight" | "table.weight" => {
                    let weights = archive.mmap_tensor_ref(name)?;
                    let scales = find_scale_tensor_name(archive, name)
                        .and_then(|sn| archive.mmap_tensor_ref(&sn).ok());
                    eg.set_table(EngramTableBacking::Mmap { weights, scales });
                    engram_tables += 1;
                }
                "wkv.weight" | "wkv" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    eg.wkv = Some(ql);
                }
                "wk.weight" | "k_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    eg.wk = Some(ql);
                }
                "wv.weight" | "v_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    eg.wv = Some(ql);
                }
                "q_weight" | "q_weight.weight" => {
                    eg.q_weight = Some(archive.tensor_to_f32(name)?);
                }
                "k_weight" | "k_weight.weight" => {
                    eg.k_weight = Some(archive.tensor_to_f32(name)?);
                }
                "norm_h.weight" | "h_norm.weight" => {
                    let w = archive.tensor_to_f32(name)?;
                    let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                    rn.weight = w;
                    eg.norm_h = Some(rn);
                }
                "norm_k.weight" | "k_norm.weight" => {
                    let w = archive.tensor_to_f32(name)?;
                    let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                    rn.weight = w;
                    eg.norm_k = Some(rn);
                }
                "short_conv.weight" | "conv.weight" => {
                    let info = archive.tensor_info(name).unwrap();
                    let w = archive.tensor_to_f32(name)?;
                    let ksz = info.shape.last().copied().unwrap_or(4);
                    eg.short_conv_kernel = ksz;
                    eg.short_conv_weight = Some(w);
                }
                _ => {
                    record_skip(name);
                }
            }
            continue;
        }

        // --- CSA2 Attention (`self_attn.*` or `attn.*`) ---
        if let Some(attn_suf) = suffix
            .strip_prefix("self_attn.")
            .or_else(|| suffix.strip_prefix("attn."))
        {
            let attn = &mut model.layers[layer_idx].attention;
            match attn_suf {
                "attn_sink" | "attn_sink.weight" => {
                    attn.attn_sink = Some(archive.tensor_to_f32(name)?);
                }
                "wq_a.weight" | "q_a_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    attn.wq_a = Some(ql);
                }
                "q_norm.weight" | "q_a_layernorm.weight" => {
                    let w = archive.tensor_to_f32(name)?;
                    let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                    rn.weight = w;
                    attn.q_norm = Some(rn);
                }
                "wq_b.weight" | "q_b_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    attn.wq_b = Some(ql);
                }
                "wqkv_a.weight" | "qkv_a_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    attn.wqkv_a = Some(ql);
                }
                "wkv.weight" | "wkv_a.weight" | "kv_a_proj_with_mqa.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    attn.wkv = Some(ql);
                }
                "kv_norm.weight" | "kv_a_layernorm.weight" => {
                    let w = archive.tensor_to_f32(name)?;
                    let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                    rn.weight = w;
                    attn.kv_norm = Some(rn);
                }
                "wo_a.weight" | "o_a_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    wo_a_map.insert(layer_idx, ql);
                }
                "wo_b.weight" | "o_b_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    wo_b_map.insert(layer_idx, ql);
                }
                "wo.weight" | "o_proj.weight" => {
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    attn.out_proj = DeepseekOutProj::Dense(ql);
                }
                comp_suf if comp_suf.starts_with("compressor.") => {
                    let sub = comp_suf.strip_prefix("compressor.").unwrap();
                    let ratio = attn.compress_ratio.max(1);
                    let hd = attn.head_dim;
                    let comp = attn.compressor.get_or_insert_with(|| DeepseekCompressor {
                        compress_ratio: ratio,
                        head_dim: hd,
                        wkv: None,
                        wgate: None,
                        norm: None,
                    });
                    match sub {
                        "wkv.weight" => {
                            let ql = load_backbone_linear(name)?;
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            comp.wkv = Some(ql);
                        }
                        "wgate.weight" => {
                            let ql = load_backbone_linear(name)?;
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            comp.wgate = Some(ql);
                        }
                        "norm.weight" => {
                            let w = archive.tensor_to_f32(name)?;
                            let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                            rn.weight = w;
                            comp.norm = Some(rn);
                        }
                        _ => record_skip(name),
                    }
                }
                idx_suf if idx_suf.starts_with("indexer.") => {
                    let sub = idx_suf.strip_prefix("indexer.").unwrap();
                    let idx = attn.indexer.get_or_insert_with(|| DeepseekSparseIndexer {
                        wq_b: None,
                        wk: None,
                        weights: None,
                        k_norm: None,
                        n_heads: model.ds_config.index_n_heads,
                        head_dim: model.ds_config.index_head_dim,
                        topk: model.ds_config.index_topk,
                    });
                    match sub {
                        "wq_b.weight" | "wq.weight" => {
                            let ql = load_backbone_linear(name)?;
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            idx.wq_b = Some(ql);
                        }
                        "wk.weight" | "wkv.weight" => {
                            let ql = load_backbone_linear(name)?;
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            idx.wk = Some(ql);
                        }
                        "weights_proj.weight" | "weights.weight" => {
                            let ql = load_backbone_linear(name)?;
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            idx.weights = Some(ql);
                        }
                        "k_norm.weight" => {
                            let w = archive.tensor_to_f32(name)?;
                            let mut rn = RmsNorm::new(w.len(), model.config.rms_norm_eps);
                            rn.weight = w;
                            idx.k_norm = Some(rn);
                        }
                        _ => record_skip(name),
                    }
                }
                _ => record_skip(name),
            }
            continue;
        }

        // --- MoE / FFN (`mlp.*` or `ffn.*`) ---
        if let Some(mlp_suf) = suffix
            .strip_prefix("mlp.")
            .or_else(|| suffix.strip_prefix("ffn."))
        {
            if mlp_suf == "gate.weight" || mlp_suf == "router.weight" {
                let ql = load_backbone_linear(name)?;
                tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                model.layers[layer_idx].moe.router_gate = Some(ql);
                continue;
            }
            if mlp_suf == "gate.bias"
                || mlp_suf == "gate.e_score_correction_bias"
                || mlp_suf == "e_score_correction_bias"
                || mlp_suf == "router.e_score_correction_bias"
                || mlp_suf == "router.bias"
            {
                model.layers[layer_idx].moe.e_score_correction_bias =
                    Some(archive.tensor_to_f32(name)?);
                continue;
            }
            if mlp_suf == "gate.bias_vl" {
                // Vision-language image-span routing bias (unused for text-only decoding).
                continue;
            }
            if let Some(sh_suf) = mlp_suf
                .strip_prefix("shared_experts.")
                .or_else(|| mlp_suf.strip_prefix("shared_expert."))
            {
                if matches!(
                    sh_suf,
                    "gate_proj.weight"
                        | "w1.weight"
                        | "up_proj.weight"
                        | "w3.weight"
                        | "gate_up_proj.weight"
                        | "down_proj.weight"
                        | "w2.weight"
                ) {
                    let entry = expert_parts.entry((layer_idx, -1)).or_default();
                    let ql = load_backbone_linear(name)?;
                    tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                    match sh_suf {
                        "gate_proj.weight" | "w1.weight" => entry.0 = Some(ql),
                        "up_proj.weight" | "w3.weight" => entry.1 = Some(ql),
                        "gate_up_proj.weight" => entry.2 = Some(ql),
                        "down_proj.weight" | "w2.weight" => entry.3 = Some(ql),
                        _ => {}
                    }
                } else {
                    record_skip(name);
                }
                continue;
            }
            if let Some(exp_rest) = mlp_suf.strip_prefix("experts.") {
                if kds41_reader
                    .as_deref()
                    .is_some_and(|r| r.contains_layer(layer_idx))
                {
                    // Routed experts for this layer are loaded directly from `experts.kds41`.
                    continue;
                }
                if let Some(edot) = exp_rest.find('.') {
                    if let Ok(exp_id) = exp_rest[..edot].parse::<usize>() {
                        let esuf = &exp_rest[edot + 1..];
                        if matches!(
                            esuf,
                            "gate_proj.weight"
                                | "w1.weight"
                                | "up_proj.weight"
                                | "w3.weight"
                                | "gate_up_proj.weight"
                                | "down_proj.weight"
                                | "w2.weight"
                        ) {
                            let entry = expert_parts.entry((layer_idx, exp_id as isize)).or_default();
                            let ql = if mmap_routed_experts {
                                load_quant_linear_mmap_from_archive(
                                    archive,
                                    name,
                                    default_block,
                                    keep_bf16,
                                )?
                            } else {
                                load_quant_linear_from_archive(
                                    archive,
                                    name,
                                    default_block,
                                    keep_bf16,
                                )?
                            };
                            tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                            match esuf {
                                "gate_proj.weight" | "w1.weight" => entry.0 = Some(ql),
                                "up_proj.weight" | "w3.weight" => entry.1 = Some(ql),
                                "gate_up_proj.weight" => entry.2 = Some(ql),
                                "down_proj.weight" | "w2.weight" => entry.3 = Some(ql),
                                _ => {}
                            }
                        } else {
                            record_skip(name);
                        }
                        continue;
                    }
                }
            }
            // Dense MLP fallback (`mlp.gate_proj.weight`, etc.)
            if matches!(
                mlp_suf,
                "gate_proj.weight"
                    | "up_proj.weight"
                    | "gate_up_proj.weight"
                    | "down_proj.weight"
                    | "w1.weight"
                    | "w2.weight"
                    | "w3.weight"
            ) {
                let entry = expert_parts.entry((layer_idx, -2)).or_default();
                let ql = load_backbone_linear(name)?;
                tally_lin(&ql, &mut fp8_count, &mut mxfp4_count, &mut mmap_expert_count, &mut bf16_count, &mut f32_count);
                match mlp_suf {
                    "gate_proj.weight" | "w1.weight" => entry.0 = Some(ql),
                    "up_proj.weight" | "w3.weight" => entry.1 = Some(ql),
                    "gate_up_proj.weight" => entry.2 = Some(ql),
                    "down_proj.weight" | "w2.weight" => entry.3 = Some(ql),
                    _ => {}
                }
                continue;
            }
        }

        record_skip(name);
    }

    // Finalize factorized `(wo_a, wo_b)` output projections.
    for (layer_idx, wo_a) in wo_a_map {
        if let Some(wo_b) = wo_b_map.remove(&layer_idx) {
            let attn = &mut model.layers[layer_idx].attention;
            // Official DeepSeek-V4.1 grouped `wo_a` has `in_features == (num_heads / o_groups) * head_dim`
            // (e.g., `(64 / 8) * 512 = 4096`), keeping `v_dim = head_dim = 512`!
            let o_groups = model.ds_config.o_groups.max(1);
            let grouped_in = (attn.num_heads / o_groups) * attn.head_dim;
            if o_groups > 1
                && attn.num_heads.is_multiple_of(o_groups)
                && wo_a.in_features() == grouped_in
            {
                attn.v_dim = attn.head_dim;
            } else if wo_a.in_features() > 0 && wo_a.in_features().is_multiple_of(attn.num_heads) {
                let vd = wo_a.in_features() / attn.num_heads;
                if vd <= attn.head_dim {
                    attn.v_dim = vd;
                }
            } else if wo_a.in_features() * o_groups > 0
                && (wo_a.in_features() * o_groups).is_multiple_of(attn.num_heads)
            {
                let vd = (wo_a.in_features() * o_groups) / attn.num_heads;
                if vd <= attn.head_dim {
                    attn.v_dim = vd;
                }
            }
            attn.out_proj = DeepseekOutProj::Factorized {
                wo_a,
                wo_b,
                o_groups: model.ds_config.o_groups,
                o_lora_rank: model.ds_config.o_lora_rank,
            };
        }
    }

    // Optional predictor-free CATS keep ratio (`KLEARU_CATS_KEEP_RATIO`, default `1.0` = exact dense).
    let cats_keep_ratio: f32 = std::env::var("KLEARU_CATS_KEEP_RATIO")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(1.0);

    // Finalize routed, shared, and dense experts.
    for ((layer_idx, kind), (gate_proj, up_proj, gate_up_proj, down_opt)) in expert_parts {
        let Some(down_proj) = down_opt else {
            continue;
        };
        let is_shared_or_dense = kind < 0;
        let expert = DeepseekExpertMlp {
            gate_proj,
            up_proj,
            gate_up_proj,
            down_proj,
            swiglu_limit,
            cats_keep_ratio: if is_shared_or_dense { cats_keep_ratio } else { 1.0 },
        };
        let moe = &mut model.layers[layer_idx].moe;
        if kind == -1 {
            moe.shared_expert = Some(expert);
        } else if kind == -2 {
            moe.dense_mlp = Some(expert);
        } else {
            let e_idx = kind as usize;
            if e_idx >= moe.routed_experts.len() {
                moe.routed_experts.resize(e_idx + 1, None);
                moe.freq_tracker.ensure_len(e_idx + 1);
            }
            moe.routed_experts[e_idx] = Some(expert);
        }
    }

    // Finalize DSpark MTP factorized `(wo_a, wo_b)` and routed/shared experts.
    if let Some(ref mut mtp) = model.dspark_mtp {
        let o_groups = model.ds_config.o_groups.max(1);
        for (stage_idx, wo_a) in mtp_wo_a_map {
            if let Some(wo_b) = mtp_wo_b_map.remove(&stage_idx) {
                if let Some(layer) = mtp.layers.get_mut(stage_idx) {
                    let attn = &mut layer.attention;
                    let grouped_in = (attn.num_heads / o_groups) * attn.head_dim;
                    if o_groups > 1
                        && attn.num_heads.is_multiple_of(o_groups)
                        && wo_a.in_features() == grouped_in
                    {
                        attn.v_dim = attn.head_dim;
                    }
                    attn.out_proj = DeepseekOutProj::Factorized {
                        wo_a,
                        wo_b,
                        o_groups: model.ds_config.o_groups,
                        o_lora_rank: model.ds_config.o_lora_rank,
                    };
                }
            }
        }
        for ((stage_idx, kind), (gate_proj, up_proj, gate_up_proj, down_opt)) in mtp_expert_parts {
            let Some(down_proj) = down_opt else {
                continue;
            };
            let Some(layer) = mtp.layers.get_mut(stage_idx) else {
                continue;
            };
            let expert = DeepseekExpertMlp {
                gate_proj,
                up_proj,
                gate_up_proj,
                down_proj,
                swiglu_limit,
                cats_keep_ratio: 1.0,
            };
            let moe = &mut layer.moe;
            if kind == -1 {
                moe.shared_expert = Some(expert);
            } else if kind >= 0 {
                let e_idx = kind as usize;
                if e_idx >= moe.routed_experts.len() {
                    moe.routed_experts.resize(e_idx + 1, None);
                    moe.freq_tracker.ensure_len(e_idx + 1);
                }
                moe.routed_experts[e_idx] = Some(expert);
            }
        }
        if !mtp.is_complete() {
            model.dspark_mtp = None;
        }
    }

    // Populate compressed routed experts from `.kds41` for any layer present in the archive.
    if let Some(reader) = kds41_reader.as_deref_mut() {
        for layer_idx in 0..model.layers.len() {
            if reader.contains_layer(layer_idx) {
                let comp = reader.load_layer(layer_idx)?;
                let moe = &mut model.layers[layer_idx].moe;
                moe.routed_experts.clear();
                moe.delta_compressed = None;
                moe.grassmann_compressed = None;
                moe.hybrid_compressed = None;
                match comp.payload {
                    Ds41CompressedLayerPayload::GrassmannTucker(gt) => {
                        moe.freq_tracker.ensure_len(gt.num_experts);
                        moe.grassmann_compressed = Some(gt);
                    }
                    Ds41CompressedLayerPayload::DeltaMoe(dm) => {
                        moe.freq_tracker.ensure_len(dm.num_experts);
                        moe.delta_compressed = Some(dm);
                    }
                    Ds41CompressedLayerPayload::HybridHotDelta(hhd) => {
                        moe.freq_tracker.ensure_len(hhd.num_experts);
                        moe.hybrid_compressed = Some(hhd);
                    }
                }
            }
        }
    }

    let mut dtype_histogram: Vec<(String, usize)> = dtype_counts
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    dtype_histogram.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let embed_mmap_bytes = model
        .embedding_mmap
        .as_ref()
        .map_or(0, |m| m.raw_bytes().len());
    let embed_ram_bytes = model.embedding.weights.num_neurons()
        * model.embedding.weights.neuron_dim()
        * 4;
    let routed_mmap_bytes = model.routed_expert_mmap_bytes();
    let routed_ram_bytes = model.routed_expert_ram_bytes();
    let compressed_routed_bytes = model.compressed_routed_bytes();
    let backbone_ram_bytes = model
        .weight_memory_bytes()
        .saturating_sub(routed_ram_bytes)
        .saturating_sub(compressed_routed_bytes);
    let engram_mmap_bytes = model.engram_mmap_bytes();

    model.load_summary = Some(DeepseekV41LoadSummary {
        shards: archive.shard_count(),
        total_tensors: archive.tensor_count(),
        total_archive_bytes,
        mmap_mode: mmap_routed_experts,
        dtype_histogram,
        mmap_linears: mmap_expert_count,
        fp8_ram_linears: fp8_count,
        mxfp4_ram_linears: mxfp4_count,
        bf16_ram_linears: bf16_count,
        f32_ram_linears: f32_count,
        embed_mmap_bytes,
        embed_ram_bytes,
        routed_mmap_bytes,
        routed_ram_bytes,
        backbone_ram_bytes,
        engram_mmap_tables: engram_tables,
        engram_mmap_bytes,
        compressed_routed_bytes,
        has_mtp_tensors,
        skipped_count,
        sample_skipped_names,
    });

    tracing::info!(
        layers = model.layers.len(),
        hidden = model.config.hidden_size,
        shards = archive.shard_count(),
        total_tensors = archive.tensor_count(),
        mmap_mode = mmap_routed_experts,
        fp8_linears = fp8_count,
        mxfp4_linears = mxfp4_count,
        mmap_linears = mmap_expert_count,
        bf16_linears = bf16_count,
        f32_linears = f32_count,
        embed_mmap_mb = embed_mmap_bytes / (1024 * 1024),
        embed_ram_mb = embed_ram_bytes / (1024 * 1024),
        backbone_ram_mb = backbone_ram_bytes / (1024 * 1024),
        routed_mmap_mb = routed_mmap_bytes / (1024 * 1024),
        routed_ram_mb = routed_ram_bytes / (1024 * 1024),
        compressed_routed_mb = compressed_routed_bytes / (1024 * 1024),
        has_mtp_tensors,
        engram_mmap_tables = engram_tables,
        engram_mmap_mb = engram_mmap_bytes / (1024 * 1024),
        skipped_tensors = skipped_count,
        "loaded DeepSeek-V4.1-Flash checkpoint"
    );

    Ok(model)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::DeepseekV41QuantConfig;

    /// Build a compact synthetic 4-layer DeepSeek-V4.1-Flash model exercising EVERY official component:
    /// - Layer 0: SlidingWindow (`compress_ratio=0`) + `attn_sink` + grouped `wo_a` + inverse RoPE + mHC (4 streams) + MXFP4 MoE
    /// - Layer 1: SlidingWindow + Engram (`(hc_mult+1)*dim` `wkv`, `q_weight`/`k_weight`, per-stream signed-sqrt gate) + mHC + MXFP4 MoE
    /// - Layer 2: Full CSA2 (`compress_ratio=2`, `Compressor` with `wkv`+`wgate`+`norm`, YaRN RoPE, `Indexer` on pre-RoPE latent) + mHC + MXFP4 MoE
    /// - Layer 3: Reuse CSA2 (`compress_ratio=2`, own sliding-window KV + borrows layer 2 compressed KV & sparse indices!) + mHC + MXFP4 MoE
    pub(crate) fn build_synthetic_deepseek_v41() -> DeepseekV41Model {
        let ds = DeepseekV41Config {
            moe_intermediate_size: 32,
            qk_rope_head_dim: 8,
            q_lora_rank: 16,
            kv_lora_rank: 24,
            o_lora_rank: 16,
            o_groups: 2,
            swiglu_limit: 10.0,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            routed_scaling_factor: 1.5,
            norm_topk_prob: true,
            scoring_func: "sqrtsoftplus".into(),
            n_group: 1,
            topk_group: 1,
            first_k_dense_replace: 0,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            sliding_window: 4,
            index_topk: 3,
            index_n_heads: 2,
            index_head_dim: 16,
            compress_ratios: vec![0, 0, 2, 2],
            compress_rope_theta: 160_000.0,
            rope_scaling: Some(DeepseekRopeScalingConfig {
                rope_type: Some("yarn".into()),
                factor: 16.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                original_max_position_embeddings: 65_536,
            }),
            kv_source_layer_ids: vec![2],
            index_source_layer_ids: vec![2],
            candidate_source_layer_id: None,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            engram_layer_ids: vec![1],
            engram_max_ngram_size: 3,
            engram_n_heads_per_ngram: 2,
            engram_embed_dim: 16,
            engram_vocab_size: 0,
            engram_num_embeddings: Vec::new(),
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 64,
            engram_clamp_value: 1e-6,
            image_token_id: 60,
            quantization: Some(DeepseekV41QuantConfig::default()),
            ..DeepseekV41Config::default()
        };
        let cfg = LlmConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 1,
            head_dim: 32,
            intermediate_size: 32,
            num_layers: 4,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            model_type: Some("deepseek_v41_text".into()),
            deepseek_v41: Some(ds),
            ..LlmConfig::default()
        };

        let make_mat = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i as f32 + seed) * 0.17).sin()) * 0.25)
                .collect()
        };
        let make_fp8 = |rows: usize, cols: usize, seed: f32| -> QuantLinear {
            let m = make_mat(rows, cols, seed);
            QuantLinear::Fp8Block(Fp8BlockWeightStore::quantize_from_f32(&m, rows, cols, 32, 32, true))
        };
        let make_fp4 = |rows: usize, cols: usize, seed: f32| -> QuantLinear {
            let m = make_mat(rows, cols, seed);
            QuantLinear::MxFp4(MxFp4WeightStore::quantize_from_f32(&m, rows, cols))
        };

        let mut model = DeepseekV41Model::new(cfg);
        model.embedding.weights =
            ContiguousWeightStore::from_row_major(64, 32, &make_mat(64, 32, 1.0));
        model.lm_head = Some(make_fp8(64, 32, 2.0));

        for l in 0..4 {
            let lf = (l + 1) as f32;
            let layer = &mut model.layers[l];
            layer.attn_mhc.fn_weight = Some(QuantLinear::from_f32(24, 128, &make_mat(24, 128, lf * 3.0)));
            layer.ffn_mhc.fn_weight = Some(QuantLinear::from_f32(24, 128, &make_mat(24, 128, lf * 5.0)));

            layer.attention.attn_sink = Some(vec![0.1 * lf, -0.05 * lf, 0.2, -0.1]);
            layer.attention.wq_a = Some(make_fp8(16, 32, lf * 7.0));
            layer.attention.q_norm = Some(RmsNorm::new_ones(16, 1e-6));
            layer.attention.wq_b = Some(make_fp8(4 * 32, 16, lf * 11.0));
            // ALL layers have their own sliding-window `wkv` + `kv_norm` (full `head_dim = 32`)
            layer.attention.wkv = Some(make_fp8(32, 32, lf * 13.0));
            layer.attention.kv_norm = Some(RmsNorm::new_ones(32, 1e-6));
            if let Some(ref mut comp) = layer.attention.compressor {
                comp.wkv = Some(QuantLinear::from_f32(32, 32, &make_mat(32, 32, lf * 14.0)));
                comp.wgate = Some(QuantLinear::from_f32(32, 32, &make_mat(32, 32, lf * 15.0)));
                comp.norm = Some(RmsNorm::new_ones(32, 1e-6));
            }
            if let Some(ref mut idx) = layer.attention.indexer {
                idx.wq_b = Some(make_fp8(32, 16, lf * 17.0));
                // `wk` reads `head_dim = 32` pre-RoPE compressed latent!
                idx.wk = Some(QuantLinear::from_f32(16, 32, &make_mat(16, 32, lf * 19.0)));
                idx.k_norm = Some(RmsNorm::new_ones(16, 1e-6));
                idx.weights = Some(QuantLinear::from_f32(2, 32, &make_mat(2, 32, lf * 23.0)));
            }
            // Official grouped block-diagonal `wo_a`: `o_groups=2`, `o_lora_rank=16`, `v_dim=32`,
            // per-group input = `(4/2)*32 = 64` -> `wo_a` `[32, 64]`, `wo_b` `[32, 32]`!
            layer.attention.out_proj = DeepseekOutProj::Factorized {
                wo_a: make_fp8(32, 2 * 32, lf * 29.0),
                wo_b: make_fp8(32, 32, lf * 31.0),
                o_groups: 2,
                o_lora_rank: 16,
            };

            if let Some(ref mut eg) = layer.engram {
                let table_data = make_mat(128, 16, lf * 37.0);
                eg.set_table(EngramTableBacking::InMemory {
                    data: table_data,
                    num_rows: 128,
                    row_dim: 16,
                });
                // Official DeepSeek-V4.1 multi-stream Engram:
                // 2 orders (2, 3) * 2 heads = 4 heads * 16 dim = 64 feat_dim -> `(hc_mult + 1) * 32 = 160`!
                eg.wkv = Some(make_fp8((4 + 1) * 32, 64, lf * 41.0));
                eg.q_weight = Some((0..4 * 32).map(|i| 0.9 + (i as f32 * 0.01).sin() * 0.2).collect());
                eg.k_weight = Some((0..4 * 32).map(|i| 1.1 + (i as f32 * 0.02).cos() * 0.2).collect());
            }

            layer.moe.router_gate = Some(QuantLinear::from_f32(4, 32, &make_mat(4, 32, lf * 43.0)));
            layer.moe.e_score_correction_bias = Some(vec![0.05, -0.02, 0.03, -0.01]);
            layer.moe.shared_expert = Some(DeepseekExpertMlp {
                gate_proj: Some(make_fp8(32, 32, lf * 47.0)),
                up_proj: Some(make_fp8(32, 32, lf * 53.0)),
                gate_up_proj: None,
                down_proj: make_fp8(32, 32, lf * 59.0),
                swiglu_limit: 10.0,
                cats_keep_ratio: 1.0,
            });
            for e in 0..4 {
                let ef = lf * 61.0 + e as f32 * 3.0;
                layer.moe.routed_experts[e] = Some(DeepseekExpertMlp {
                    gate_proj: Some(make_fp4(32, 32, ef + 1.0)),
                    up_proj: Some(make_fp4(32, 32, ef + 2.0)),
                    gate_up_proj: None,
                    down_proj: make_fp4(32, 32, ef + 3.0),
                    swiglu_limit: 10.0,
                    cats_keep_ratio: 1.0,
                });
            }
        }
        model
    }

    #[test]
    fn test_deepseek_v41_prefill_matches_incremental_decode_exact() {
        let mut model = build_synthetic_deepseek_v41();
        let tokens = [3u32, 11, 25, 7, 19];

        // Full prefill of all 5 tokens
        let logits_full = model.forward_prefill(&tokens);
        assert_eq!(logits_full.len(), 64);
        assert!(logits_full.iter().all(|v| v.is_finite()));

        // Prefill first 3 tokens, then incrementally decode tokens 4 and 5
        let _ = model.forward_prefill(&tokens[..3]);
        let _ = model.forward_decode(tokens[3]);
        let logits_inc = model.forward_decode(tokens[4]);

        let max_diff = logits_full
            .iter()
            .zip(logits_inc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "DeepSeek-V4.1 prefill vs incremental decode mismatch: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_deepseek_v41_hidden_states_and_prefix_embeds() {
        let mut model = build_synthetic_deepseek_v41();
        let h = model.forward_hidden_states_at_layer(&[1, 2, 3], Some(2));
        assert_eq!(h.len(), 3 * 32);
        assert!(h.iter().all(|v| v.is_finite()));

        let prefix = vec![0.1f32; 2 * 32];
        let hidden = model.forward_prefill_hidden_with_prefix_embeds(&prefix, 2, &[4, 5]);
        assert_eq!(hidden.len(), 32);
        assert!(hidden.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_deepseek_v41_cats_sparsity_and_tropical_long_context_indexer() {
        let mut model = build_synthetic_deepseek_v41();
        // Long sequence (> 4 * index_topk = 12) triggers the multiplier-free Tropical (max, +) CSA2 prefilter!
        let long_tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 64).collect();
        let logits_dense = model.forward_prefill(&long_tokens);
        assert_eq!(logits_dense.len(), 64);
        assert!(logits_dense.iter().all(|v| v.is_finite()));

        // Enable CATS 50% activation sparsity on shared experts & verify clean finite output.
        model.set_cats_keep_ratio(0.5);
        let logits_cats = model.forward_prefill(&long_tokens[..6]);
        assert_eq!(logits_cats.len(), 64);
        assert!(logits_cats.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "native-io")]
    fn write_test_safetensors(path: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        for &(_, _, _, bytes) in tensors {
            file_bytes.extend_from_slice(bytes);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn test_deepseek_v41_zero_copy_mmap_mxfp4_and_fp8_exact_parity() {
        let dir = std::env::temp_dir().join(format!(
            "klearu_ds41_mmap_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (out_f, in_f, seq) = (48usize, 64usize, 6usize);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.2)
            .collect();
        let x: Vec<f32> = (0..seq * in_f)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.7)
            .collect();
        let active_rows = [0usize, 5, 17, 33, 47];
        let active_cols: Vec<usize> = (0..in_f).filter(|c| c % 3 == 0).collect();

        let fp4_ram = MxFp4WeightStore::quantize_from_f32(&w, out_f, in_f);
        let fp8_ue8 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, true);
        let fp8_f32 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, false);
        let fp8_ue8_scales = match &fp8_ue8.scales {
            Fp8BlockScales::Ue8m0(v) => v.clone(),
            _ => unreachable!(),
        };
        let fp8_f32_scales_bytes = fp8_f32.scales.as_le_bytes();

        let shard = dir.join("model.safetensors");
        write_test_safetensors(
            &shard,
            &[
                ("exp.mxfp4.weight", "U8", &[out_f, in_f / 2], &fp4_ram.packed),
                ("exp.mxfp4.weight_scale_inv", "U8", &[out_f, in_f / 32], &fp4_ram.scales),
                // PyTorch `float4_e2m1fn_x2` exported as `I8` + `F8_E8M0` scales (exact DeepSeek-V4.1 checkpoint layout!)
                ("exp.mxfp4_i8.weight", "I8", &[out_f, in_f / 2], &fp4_ram.packed),
                ("exp.mxfp4_i8.scale", "F8_E8M0", &[out_f, in_f / 32], &fp4_ram.scales),
                ("exp.fp8u.weight", "F8_E4M3", &[out_f, in_f], &fp8_ue8.data),
                ("exp.fp8u.weight_scale_inv", "U8", &[2, 2], &fp8_ue8_scales),
                ("exp.fp8f.weight", "F8_E4M3", &[out_f, in_f], &fp8_f32.data),
                ("exp.fp8f.weight_scale_inv", "F32", &[2, 2], &fp8_f32_scales_bytes),
            ],
        );

        let archive = SafeTensorsArchive::open_dir(&dir).unwrap();
        // Verify I8-typed packed MXFP4 matches U8 MXFP4 bit-for-bit in both RAM and MMAP paths!
        let u8_ram = load_quant_linear_from_archive(&archive, "exp.mxfp4.weight", [32, 32], true).unwrap();
        let i8_ram = load_quant_linear_from_archive(&archive, "exp.mxfp4_i8.weight", [32, 32], true).unwrap();
        let i8_mmap = load_quant_linear_mmap_from_archive(&archive, "exp.mxfp4_i8.weight", [32, 32], true).unwrap();
        assert!(matches!(i8_ram, QuantLinear::MxFp4(_)));
        assert!(matches!(i8_mmap, QuantLinear::MmapMxFp4(_)));
        assert_eq!(i8_ram.in_features(), in_f);
        assert_eq!(i8_mmap.in_features(), in_f);
        assert_eq!(u8_ram.to_f32_row_major(), i8_ram.to_f32_row_major());
        assert_eq!(u8_ram.to_f32_row_major(), i8_mmap.to_f32_row_major());

        for (name, expect_zero_ram) in [
            ("exp.mxfp4.weight", true),
            ("exp.mxfp4_i8.weight", true),
            ("exp.fp8u.weight", true),
            ("exp.fp8f.weight", false),
        ] {
            let ram_ql = load_quant_linear_from_archive(&archive, name, [32, 32], true).unwrap();
            let mmap_ql =
                load_quant_linear_mmap_from_archive(&archive, name, [32, 32], true).unwrap();
            assert!(mmap_ql.is_mmap());
            assert!(mmap_ql.disk_bytes() > 0);
            if expect_zero_ram {
                assert_eq!(mmap_ql.memory_bytes(), 0, "{name} should use 0 heap RAM bytes");
            }

            // 1. forward_row
            let mut y_ram = vec![0.0f32; out_f];
            let mut y_mmap = vec![0.0f32; out_f];
            ram_ql.forward_row(&x[..in_f], &mut y_ram);
            mmap_ql.forward_row(&x[..in_f], &mut y_mmap);
            let diff_row = y_ram
                .iter()
                .zip(y_mmap.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_row < 1e-5, "{name} forward_row diff={diff_row}");

            // 2. forward_row_subset
            let mut sub_ram = vec![0.0f32; active_rows.len()];
            let mut sub_mmap = vec![0.0f32; active_rows.len()];
            ram_ql.forward_row_subset(&x[..in_f], &active_rows, &mut sub_ram);
            mmap_ql.forward_row_subset(&x[..in_f], &active_rows, &mut sub_mmap);
            let diff_sub = sub_ram
                .iter()
                .zip(sub_mmap.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_sub < 1e-5, "{name} forward_row_subset diff={diff_sub}");

            // 3. forward_row_sparse_cols
            let mut sp_ram = vec![0.0f32; out_f];
            let mut sp_mmap = vec![0.0f32; out_f];
            ram_ql.forward_row_sparse_cols(&x[..in_f], &active_cols, &mut sp_ram);
            mmap_ql.forward_row_sparse_cols(&x[..in_f], &active_cols, &mut sp_mmap);
            let diff_sp = sp_ram
                .iter()
                .zip(sp_mmap.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_sp < 1e-5, "{name} sparse_cols diff={diff_sp}");

            // 4. forward_batch (seq = 6 -> hits AMX BLAS path!)
            let mut mm_ram = vec![0.0f32; seq * out_f];
            let mut mm_mmap = vec![0.0f32; seq * out_f];
            ram_ql.forward_batch(&x, seq, &mut mm_ram, false);
            mmap_ql.forward_batch(&x, seq, &mut mm_mmap, false);
            let diff_mm = mm_ram
                .iter()
                .zip(mm_mmap.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_mm < 1e-5, "{name} forward_batch diff={diff_mm}");

            // 5. materialize_to_ram + to_f32_row_major
            let mat = mmap_ql.materialize_to_ram();
            assert!(!mat.is_mmap());
            assert_eq!(ram_ql.to_f32_row_major(), mmap_ql.to_f32_row_major());
            assert_eq!(ram_ql.to_f32_row_major(), mat.to_f32_row_major());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_deepseek_v41_host_expert_lru_cache_budget_and_zipfian_eviction() {
        let model = build_synthetic_deepseek_v41();
        let e0 = model.layers[0].moe.routed_experts[0].as_ref().unwrap();
        let e1 = model.layers[0].moe.routed_experts[1].as_ref().unwrap();
        let e2 = model.layers[0].moe.routed_experts[2].as_ref().unwrap();
        let e3 = model.layers[0].moe.routed_experts[3].as_ref().unwrap();
        let exp_bytes = e0.memory_bytes();
        assert!(exp_bytes > 0);

        // Zero budget disables RAM copying (direct mmap streaming).
        let zero_cache = HostExpertLruCache::new(0);
        assert!(zero_cache.get_or_materialize(0, 0, e0).is_none());

        // Strict budget fitting exactly 2 experts (2.5 * exp_bytes).
        let cache = HostExpertLruCache::new(exp_bytes * 2 + exp_bytes / 2);
        let _ = cache.get_or_materialize(0, 0, e0).unwrap(); // miss (resident: 0)
        for _ in 0..5 {
            let _ = cache.get_or_materialize(0, 0, e0).unwrap(); // 5 hits -> e0 is HOT!
        }
        let _ = cache.get_or_materialize(0, 1, e1).unwrap(); // miss (resident: 0, 1)
        let s1 = cache.stats();
        assert_eq!(s1.misses, 2);
        assert_eq!(s1.hits, 5);
        assert_eq!(s1.resident_experts, 2);
        assert_eq!(s1.evictions, 0);

        // Inserting e2 must evict cold e1 rather than hot e0!
        let _ = cache.get_or_materialize(0, 2, e2).unwrap();
        let s2 = cache.stats();
        assert_eq!(s2.evictions, 1);
        assert_eq!(s2.resident_experts, 2);
        assert!(s2.resident_bytes <= s2.budget_bytes);

        // e0 must STILL be a cache HIT!
        let _ = cache.get_or_materialize(0, 0, e0).unwrap();
        assert_eq!(cache.stats().hits, 6);

        // Inserting e3 triggers another eviction while respecting strict byte cap.
        let _ = cache.get_or_materialize(1, 3, e3).unwrap();
        let s3 = cache.stats();
        assert_eq!(s3.evictions, 2);
        assert!(s3.resident_bytes <= s3.budget_bytes);
    }

    /// Build a wider synthetic model (`hidden=192, inter=192`) so Leech 96-weight groups
    /// achieve their true asymptotic compression ratio (`>2.3x` vs MXFP4, `>4.5x` vs FP8)!
    pub(crate) fn build_wide_synthetic_deepseek_v41(
        n_experts: usize,
        correlated: bool,
    ) -> DeepseekV41Model {
        let (hidden, inter) = (192usize, 192usize);
        let ds = DeepseekV41Config {
            moe_intermediate_size: inter,
            qk_rope_head_dim: 16,
            q_lora_rank: 96,
            kv_lora_rank: 48,
            o_lora_rank: 96,
            o_groups: 2,
            swiglu_limit: 10.0,
            n_routed_experts: n_experts,
            num_experts_per_tok: 2,
            n_shared_experts: 1,
            routed_scaling_factor: 1.5,
            scoring_func: "sqrtsoftplus".into(),
            n_group: 1,
            topk_group: 1,
            first_k_dense_replace: 0,
            hc_mult: 2,
            hc_sinkhorn_iters: 10,
            sliding_window: 4,
            index_topk: 4,
            index_n_heads: 2,
            index_head_dim: 32,
            compress_ratios: vec![0, 1],
            kv_source_layer_ids: vec![1],
            index_source_layer_ids: vec![1],
            engram_layer_ids: vec![],
            engram_max_ngram_size: 3,
            engram_n_heads_per_ngram: 2,
            engram_embed_dim: 32,
            engram_clamp_value: 1e-6,
            image_token_id: 30,
            quantization: Some(crate::config::DeepseekV41QuantConfig::default()),
            ..DeepseekV41Config::default()
        };
        let cfg = LlmConfig {
            vocab_size: 32,
            hidden_size: hidden,
            num_heads: 3,
            num_kv_heads: 1,
            head_dim: 64,
            intermediate_size: inter,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            model_type: Some("deepseek_v41_text".into()),
            deepseek_v41: Some(ds),
            ..LlmConfig::default()
        };
        let make_mat = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i as f32 + seed) * 0.13).sin()) * 0.18)
                .collect()
        };
        let make_fp8 = |rows: usize, cols: usize, seed: f32| -> QuantLinear {
            let m = make_mat(rows, cols, seed);
            QuantLinear::Fp8Block(Fp8BlockWeightStore::quantize_from_f32(&m, rows, cols, 32, 32, true))
        };
        let mut model = DeepseekV41Model::new(cfg);
        model.embedding.weights =
            ContiguousWeightStore::from_row_major(32, hidden, &make_mat(32, hidden, 1.0));
        model.lm_head = Some(make_fp8(32, hidden, 2.0));

        for l in 0..2 {
            let lf = (l + 1) as f32;
            let layer = &mut model.layers[l];
            layer.attention.wq_a = Some(make_fp8(96, hidden, lf * 3.0));
            layer.attention.q_norm = Some(RmsNorm::new_ones(96, 1e-6));
            layer.attention.wq_b = Some(make_fp8(3 * 64, 96, lf * 5.0));
            layer.attention.wkv = Some(make_fp8(64, hidden, lf * 7.0));
            layer.attention.kv_norm = Some(RmsNorm::new_ones(64, 1e-6));
            if let Some(ref mut comp) = layer.attention.compressor {
                comp.wkv = Some(make_fp8(64, hidden, lf * 8.0));
                comp.norm = Some(RmsNorm::new_ones(64, 1e-6));
            }
            layer.attention.out_proj = DeepseekOutProj::Dense(make_fp8(hidden, 3 * 64, lf * 11.0));

            layer.moe.router_gate =
                Some(QuantLinear::from_f32(n_experts, hidden, &make_mat(n_experts, hidden, lf * 13.0)));
            layer.moe.shared_expert = Some(DeepseekExpertMlp {
                gate_proj: Some(make_fp8(inter, hidden, lf * 17.0)),
                up_proj: Some(make_fp8(inter, hidden, lf * 19.0)),
                gate_up_proj: None,
                down_proj: make_fp8(hidden, inter, lf * 23.0),
                swiglu_limit: 10.0,
                cats_keep_ratio: 1.0,
            });

            let base_g = make_mat(inter, hidden, lf * 29.0);
            let base_u = make_mat(inter, hidden, lf * 31.0);
            let base_d = make_mat(hidden, inter, lf * 37.0);

            for e in 0..n_experts {
                let (gm, um, dm) = if correlated {
                    // Shared base + rank-4 expert specialization
                    let add_lr = |base: &[f32], rows: usize, cols: usize, tag: f32| -> Vec<f32> {
                        let mut w = base.to_vec();
                        for r in 0..4usize {
                            let rf = (r + 1) as f32;
                            for i in 0..rows {
                                let a = ((i as f32 * 0.11 + tag + rf) * 0.7).sin() * 0.12;
                                for j in 0..cols {
                                    let b = ((j as f32 * 0.17 + tag * 1.3 + rf) * 0.5).cos() * 0.12;
                                    w[i * cols + j] += a * b;
                                }
                            }
                        }
                        w
                    };
                    let tag = lf * 50.0 + (e as f32) * 3.7;
                    (
                        add_lr(&base_g, inter, hidden, tag + 1.0),
                        add_lr(&base_u, inter, hidden, tag + 2.0),
                        add_lr(&base_d, hidden, inter, tag + 3.0),
                    )
                } else {
                    let ef = lf * 61.0 + (e as f32) * 3.0;
                    (
                        make_mat(inter, hidden, ef + 1.0),
                        make_mat(inter, hidden, ef + 2.0),
                        make_mat(hidden, inter, ef + 3.0),
                    )
                };
                layer.moe.routed_experts[e] = Some(DeepseekExpertMlp {
                    gate_proj: Some(QuantLinear::MxFp4(MxFp4WeightStore::quantize_from_f32(&gm, inter, hidden))),
                    up_proj: Some(QuantLinear::MxFp4(MxFp4WeightStore::quantize_from_f32(&um, inter, hidden))),
                    gate_up_proj: None,
                    down_proj: QuantLinear::MxFp4(MxFp4WeightStore::quantize_from_f32(&dm, hidden, inter)),
                    swiglu_limit: 10.0,
                    cats_keep_ratio: 1.0,
                });
            }
        }
        model
    }

    #[test]
    fn test_deepseek_v41_quantize_to_leech_modes_and_compression() {
        let tokens = [2u32, 7, 13, 21];
        for (label, attn_b, exp_b, min_ratio) in [
            ("1.5", Some(LeechBits::Bit1_5), Some(LeechBits::Bit1_5), 2.5),
            ("2.5", Some(LeechBits::Bit2_5), Some(LeechBits::Bit2_5), 1.6),
            ("mixed", Some(LeechBits::Bit2_5), Some(LeechBits::Bit1_5), 2.0),
        ] {
            let mut model = build_wide_synthetic_deepseek_v41(4, false);
            let summary = model.quantize_to_leech(attn_b, exp_b, 256);
            assert!(summary.attn_tensors_quantized > 0, "{label}: attn_tensors == 0");
            assert!(summary.expert_tensors_quantized > 0, "{label}: expert_tensors == 0");
            assert!(
                summary.compression_ratio() > min_ratio,
                "{label}: expected compression > {min_ratio}x, got {:.2}x ({} -> {} B)",
                summary.compression_ratio(),
                summary.bytes_before,
                summary.bytes_after
            );
            assert!(model.lm_head.as_ref().unwrap().is_leech());
            assert!(model.layers[0].moe.routed_experts[0]
                .as_ref()
                .unwrap()
                .down_proj
                .is_leech());

            // Verify both prefill (AMX BLAS panel path) and incremental decode stay finite and consistent.
            let logits_full = model.forward_prefill(&tokens);
            assert_eq!(logits_full.len(), 32);
            assert!(logits_full.iter().all(|v| v.is_finite()));

            let _ = model.forward_prefill(&tokens[..3]);
            let logits_inc = model.forward_decode(tokens[3]);
            let max_diff = logits_full
                .iter()
                .zip(logits_inc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "Leech ({label}) prefill vs incremental decode drift: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn test_deepseek_v41_zipfian_frequency_tracking_and_cold_expert_pruning() {
        let mut model = build_wide_synthetic_deepseek_v41(8, false);
        // Bias router strongly toward experts 0, 1, 2, 3 so experts 4..8 are cold tail.
        for layer in &mut model.layers {
            layer.moe.e_score_correction_bias =
                Some(vec![4.0, 3.5, 2.0, 1.5, -2.0, -3.0, -4.0, -5.0]);
        }

        let tokens = [1u32, 3, 5, 7, 9, 11];
        let _ = model.forward_prefill(&tokens);
        let _ = model.forward_decode(13);

        let report = model.expert_usage_report();
        assert_eq!(report.len(), 2);
        for st in &report {
            assert_eq!(st.total_experts, 8);
            assert_eq!(st.live_experts, 8);
            assert_eq!(st.total_routes, (tokens.len() as u64 + 1) * 2);
            // Experts 0 and 1 must dominate top-2
            assert!(st.top_experts[0].1 > 0);
            assert!(st.top_experts[0].0 < 4);
        }

        let mem_before = model.weight_memory_bytes();
        let pruned = model.prune_cold_experts(0.5);
        assert_eq!(pruned, 8); // 4 pruned per layer * 2 layers
        let mem_after = model.weight_memory_bytes();
        assert!(
            mem_after < mem_before,
            "pruning cold experts must free memory ({mem_after} < {mem_before})"
        );

        // Verify live-only routing NEVER selects a pruned expert AND preserves exact routed_scaling_factor!
        let probe = vec![0.3f32; model.config.hidden_size];
        for layer in &model.layers {
            let live_count = layer.moe.routed_experts.iter().filter(|e| e.is_some()).count();
            assert_eq!(live_count, 4);
            let routed = layer.moe.route_token(&probe);
            assert_eq!(routed.len(), layer.moe.num_experts_per_tok);
            let weight_sum: f32 = routed.iter().map(|&(_, w)| w).sum();
            assert!(
                (weight_sum - layer.moe.routed_scaling_factor).abs() < 1e-4,
                "pruned routing dropped probability mass: sum={weight_sum} vs {}",
                layer.moe.routed_scaling_factor
            );
            for &(eid, _) in &routed {
                assert!(
                    layer.moe.routed_experts[eid].is_some(),
                    "router selected pruned expert {eid}!"
                );
            }
        }

        // Forward pass after pruning must remain completely finite and clean.
        let logits_pruned = model.forward_prefill(&tokens);
        assert!(logits_pruned.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_deepseek_v41_compress_moe_delta_ratio_and_cosine_parity() {
        let mut model = build_wide_synthetic_deepseek_v41(16, true);
        // Avoid accidental `192 * 0.13 ~= 8*pi` row resonance in synthetic router_gate weights.
        for (l, layer) in model.layers.iter_mut().enumerate() {
            let mut g_w = Vec::with_capacity(16 * model.config.hidden_size);
            for r in 0..16usize {
                for c in 0..model.config.hidden_size {
                    let v = (((r * 73 + c * 19 + (l + 1) * 31) as f32) * 0.37).sin() * 0.18;
                    g_w.push(v);
                }
            }
            layer.moe.router_gate =
                Some(QuantLinear::from_f32(16, model.config.hidden_size, &g_w));
        }
        let tokens = [2u32, 5, 9, 14];
        let logits_before = model.forward_prefill(&tokens);

        let stats = model.compress_moe_delta(6).expect("Delta-MoE compression");
        assert_eq!(stats.layers_compressed, 2);
        assert_eq!(stats.experts_compressed, 32);
        assert!(
            stats.compression_ratio() > 1.5,
            "Delta-MoE compression vs MXFP4 too low: {:.2}x ({} -> {} B)",
            stats.compression_ratio(),
            stats.bytes_before,
            stats.bytes_after
        );
        for layer in &model.layers {
            assert!(layer.moe.routed_experts.is_empty());
            assert!(layer.moe.delta_compressed.is_some());
        }

        let logits_after = model.forward_prefill(&tokens);
        assert!(logits_after.iter().all(|v| v.is_finite()));

        let dot: f64 = logits_before
            .iter()
            .zip(logits_after.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = logits_before
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = logits_after
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(
            cos > 0.99,
            "Delta-MoE compressed model logits cosine similarity too low: {cos}"
        );
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn test_zero_heap_mmap_f16_i8_f32_unit_mxfp4_and_embedding() {
        let dir = std::env::temp_dir().join(format!(
            "klearu_ds41_zero_heap_mmap_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut blob: Vec<u8> = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut push_t = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = blob.len();
            blob.extend_from_slice(bytes);
            let end = blob.len();
            hdr.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };

        // 1. BF16 embed_tokens [8, 32]
        let mut emb_bf16 = Vec::new();
        for r in 0..8 {
            for c in 0..32 {
                let v = ((r * 32 + c) as f32 - 64.0) * 0.01;
                emb_bf16.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
        }
        push_t("model.embed_tokens.weight", "BF16", &[8, 32], &emb_bf16);

        // 2. F16 linear [4, 32]
        let mut f16_bytes = Vec::new();
        for r in 0..4 {
            for c in 0..32 {
                let v = ((r * 32 + c) as f32) * 0.02 - 1.0;
                f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
        }
        push_t("model.layers.0.mlp.experts.0.w1.weight", "F16", &[4, 32], &f16_bytes);

        // 3. I8 linear [4, 32] + F32 per-row scale [4, 1]
        let i8_bytes: Vec<u8> = (0..128u8).map(|i| ((i as i8).wrapping_sub(64)) as u8).collect();
        let mut i8_scale_bytes = Vec::new();
        for s in [0.01f32, 0.02, 0.03, 0.04] {
            i8_scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
        push_t("model.layers.0.mlp.experts.0.w3.weight", "I8", &[4, 32], &i8_bytes);
        push_t("model.layers.0.mlp.experts.0.w3.weight_scale", "F32", &[4, 1], &i8_scale_bytes);

        // 4. F32 linear [32, 4]
        let mut f32_bytes = Vec::new();
        for i in 0..128 {
            f32_bytes.extend_from_slice(&((i as f32) * 0.005).to_le_bytes());
        }
        push_t("model.layers.0.mlp.experts.0.w2.weight", "F32", &[32, 4], &f32_bytes);

        // 5. U8 MXFP4 without scale tensor (must allocate 0 heap bytes!)
        let mxfp4_bytes = vec![0x22u8; 4 * 16]; // [4, 32] packed -> [4, 16]
        push_t("model.layers.0.mlp.experts.1.w1.weight", "U8", &[4, 16], &mxfp4_bytes);
        push_t("model.layers.0.mlp.experts.1.w3.weight", "U8", &[4, 16], &mxfp4_bytes);
        push_t("model.layers.0.mlp.experts.1.w2.weight", "U8", &[32, 16], &vec![0x22u8; 32 * 16]);

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut st_file = Vec::new();
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&blob);
        std::fs::write(dir.join("model.safetensors"), &st_file).unwrap();

        let cfg = LlmConfig {
            vocab_size: 8,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            intermediate_size: 4,
            num_layers: 1,
            max_seq_len: 128,
            model_type: Some("deepseek_v41_text".into()),
            deepseek_v41: Some(DeepseekV41Config {
                n_routed_experts: 2,
                num_experts_per_tok: 1,
                moe_intermediate_size: 4,
                qk_rope_head_dim: 4,
                engram_layer_ids: Vec::new(),
                ..DeepseekV41Config::default()
            }),
            ..LlmConfig::default()
        };

        let model = load_deepseek_v41_from_dir_with_options(&dir, cfg, true, true, 0).unwrap();
        assert!(model.embedding_mmap.is_some());
        assert_eq!(model.embedding.weights.num_neurons(), 0);
        assert_eq!(model.routed_expert_ram_bytes(), 0);
        assert!(model.routed_expert_mmap_bytes() > 0);
        assert!(model.has_mmap_routed_experts());

        let summary = model.load_summary.as_ref().unwrap();
        assert_eq!(summary.embed_ram_bytes, 0);
        assert_eq!(summary.embed_mmap_bytes, 8 * 32 * 2);
        assert_eq!(summary.f32_ram_linears, 0);
        assert_eq!(summary.routed_ram_bytes, 0);

        // Verify F16, I8+scale, F32, and unit-scale MXFP4 mmap matvecs are finite & accurate!
        let x = vec![0.5f32; 32];
        let exp0 = model.layers[0].moe.routed_experts[0].as_ref().unwrap();
        let mut y_f16 = vec![0.0f32; 4];
        exp0.gate_proj.as_ref().unwrap().forward_row(&x, &mut y_f16);
        assert!(y_f16.iter().all(|v| v.is_finite()));
        let mut y_i8 = vec![0.0f32; 4];
        exp0.up_proj.as_ref().unwrap().forward_row(&x, &mut y_i8);
        assert!(y_i8.iter().all(|v| v.is_finite()) && y_i8[0].abs() > 0.0);

        let exp1 = model.layers[0].moe.routed_experts[1].as_ref().unwrap();
        assert_eq!(exp1.memory_bytes(), 0);
        let mut y_fp4 = vec![0.0f32; 4];
        exp1.gate_proj.as_ref().unwrap().forward_row(&x, &mut y_fp4);
        assert!((y_fp4[0] - 16.0).abs() < 1e-3, "unit MXFP4 0x22=1.0 dot 0.5*32 = 16, got {}", y_fp4[0]);

        // Verify mmap embedding row read matches BF16 values!
        let mut row0 = vec![0.0f32; 32];
        model.read_embedding_row(0, &mut row0);
        assert!((row0[0] - (-0.64)).abs() < 0.01);
        assert!(model.embedding_rms(8) > 0.1);

        // Verify MmapTensorRef::advise_willneed() executes cleanly without error.
        model.embedding_mmap.as_ref().unwrap().advise_willneed();
        exp0.advise_willneed();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn test_kds41_auto_loading_backbone_leech_and_mtp_detection() {
        use crate::ds41_compress::{
            Ds41ArchiveHeader, Ds41CompressedArchive, Ds41CompressedLayer, Ds41CompressedMode,
        };
        use klearu_accel::moe_compress::{GrassmannTuckerSwiGluConfig, GrassmannTuckerSwiGluMoe};

        let dir = std::env::temp_dir().join(format!(
            "klearu_ds41_kds41_autoload_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base_model = build_wide_synthetic_deepseek_v41(4, true);
        let hidden = base_model.config.hidden_size;
        let inter = base_model.config.intermediate_size;
        let n_exp = 4usize;

        // Write a minimal safetensors checkpoint containing backbone + raw experts + MTP tensor!
        let to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&half::bf16::from_f32(x).to_le_bytes());
            }
            b
        };
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };

        let mut raw_blobs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut emb_flat = vec![0.0f32; base_model.config.vocab_size * hidden];
        for r in 0..base_model.config.vocab_size {
            base_model.read_embedding_row(r, &mut emb_flat[r * hidden..(r + 1) * hidden]);
        }
        raw_blobs.push((
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![base_model.config.vocab_size, hidden],
            to_bf16_bytes(&emb_flat),
        ));
        raw_blobs.push((
            "model.norm.weight".into(),
            "F32",
            vec![hidden],
            to_f32_bytes(&base_model.final_norm.weight),
        ));
        let lm_f32 = base_model.lm_head.as_ref().unwrap().to_f32_row_major();
        raw_blobs.push((
            "lm_head.weight".into(),
            "BF16",
            vec![base_model.config.vocab_size, hidden],
            to_bf16_bytes(&lm_f32),
        ));
        // Native DeepSeek MTP tensor at `model.layers.{num_layers}.eh_proj.weight`!
        raw_blobs.push((
            format!("model.layers.{}.eh_proj.weight", base_model.layers.len()),
            "BF16",
            vec![hidden, hidden],
            to_bf16_bytes(&vec![0.01f32; hidden * hidden]),
        ));

        let mut kds41_layers = Vec::new();
        for (l_idx, layer) in base_model.layers.iter().enumerate() {
            raw_blobs.push((
                format!("model.layers.{l_idx}.input_layernorm.weight"),
                "F32",
                vec![hidden],
                to_f32_bytes(&layer.attn_norm.weight),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.post_attention_layernorm.weight"),
                "F32",
                vec![hidden],
                to_f32_bytes(&layer.mlp_norm.weight),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.self_attn.wq_a.weight"),
                "BF16",
                vec![96, hidden],
                to_bf16_bytes(&layer.attention.wq_a.as_ref().unwrap().to_f32_row_major()),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.self_attn.wq_b.weight"),
                "BF16",
                vec![3 * 64, 96],
                to_bf16_bytes(&layer.attention.wq_b.as_ref().unwrap().to_f32_row_major()),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.self_attn.wkv.weight"),
                "BF16",
                vec![64, hidden],
                to_bf16_bytes(&layer.attention.wkv.as_ref().unwrap().to_f32_row_major()),
            ));
            if let DeepseekOutProj::Dense(ref op) = layer.attention.out_proj {
                raw_blobs.push((
                    format!("model.layers.{l_idx}.self_attn.o_proj.weight"),
                    "BF16",
                    vec![op.out_features(), op.in_features()],
                    to_bf16_bytes(&op.to_f32_row_major()),
                ));
            }
            raw_blobs.push((
                format!("model.layers.{l_idx}.mlp.gate.weight"),
                "F32",
                vec![n_exp, hidden],
                to_f32_bytes(&layer.moe.router_gate.as_ref().unwrap().to_f32_row_major()),
            ));
            let sh = layer.moe.shared_expert.as_ref().unwrap();
            raw_blobs.push((
                format!("model.layers.{l_idx}.mlp.shared_expert.gate_proj.weight"),
                "BF16",
                vec![inter, hidden],
                to_bf16_bytes(&sh.gate_proj.as_ref().unwrap().to_f32_row_major()),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.mlp.shared_expert.up_proj.weight"),
                "BF16",
                vec![inter, hidden],
                to_bf16_bytes(&sh.up_proj.as_ref().unwrap().to_f32_row_major()),
            ));
            raw_blobs.push((
                format!("model.layers.{l_idx}.mlp.shared_expert.down_proj.weight"),
                "BF16",
                vec![hidden, inter],
                to_bf16_bytes(&sh.down_proj.to_f32_row_major()),
            ));

            let mut gs = Vec::new();
            let mut us = Vec::new();
            let mut ds = Vec::new();
            for e in 0..n_exp {
                let exp = layer.moe.routed_experts[e].as_ref().unwrap();
                let gf = exp.gate_proj.as_ref().unwrap().to_f32_row_major();
                let uf = exp.up_proj.as_ref().unwrap().to_f32_row_major();
                let df = exp.down_proj.to_f32_row_major();
                // Also write raw experts to safetensors to verify `.kds41` skips them cleanly!
                raw_blobs.push((
                    format!("model.layers.{l_idx}.mlp.experts.{e}.gate_proj.weight"),
                    "BF16",
                    vec![inter, hidden],
                    to_bf16_bytes(&gf),
                ));
                raw_blobs.push((
                    format!("model.layers.{l_idx}.mlp.experts.{e}.up_proj.weight"),
                    "BF16",
                    vec![inter, hidden],
                    to_bf16_bytes(&uf),
                ));
                raw_blobs.push((
                    format!("model.layers.{l_idx}.mlp.experts.{e}.down_proj.weight"),
                    "BF16",
                    vec![hidden, inter],
                    to_bf16_bytes(&df),
                ));
                gs.push(gf);
                us.push(uf);
                ds.push(df);
            }
            let grefs: Vec<&[f32]> = gs.iter().map(Vec::as_slice).collect();
            let urefs: Vec<&[f32]> = us.iter().map(Vec::as_slice).collect();
            let drefs: Vec<&[f32]> = ds.iter().map(Vec::as_slice).collect();
            let gt = GrassmannTuckerSwiGluMoe::fit(
                &grefs,
                &urefs,
                &drefs,
                hidden,
                inter,
                GrassmannTuckerSwiGluConfig::uniform(32, 8, 1234 + l_idx as u64),
            );
            kds41_layers.push(Ds41CompressedLayer::grassmann_tucker(l_idx, gt));
        }

        let tensor_refs: Vec<(&str, &str, &[usize], &[u8])> = raw_blobs
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        write_test_safetensors(&dir.join("model.safetensors"), &tensor_refs);

        let kds_archive = Ds41CompressedArchive {
            header: Ds41ArchiveHeader {
                format_version: 1,
                mode: Ds41CompressedMode::GrassmannTucker {
                    r_in: 32,
                    r_mid: 32,
                    r_out_down: 32,
                    r_mid_down: 32,
                    core_bits: 8,
                },
                hidden_size: hidden,
                intermediate_size: inter,
                num_experts: n_exp,
                num_layers: base_model.layers.len(),
                swiglu_limit: 10.0,
                backbone_leech_bits: Some(LeechBits::Bit2_5),
                source_model_dir: None,
            },
            layers: kds41_layers,
        };
        kds_archive.save(&dir.join("experts.kds41")).unwrap();

        let mut loaded =
            load_deepseek_v41_from_dir_with_options(&dir, base_model.config.clone(), true, false, 0)
                .unwrap();
        assert!(loaded.has_compressed_routed_experts());
        assert!(loaded.compressed_routed_bytes() > 0);
        assert!(loaded
            .compressed_mode_label()
            .as_deref()
            .is_some_and(|s| s.contains("Grassmann-Tucker")));
        // Raw experts must have been skipped, and backbone auto-quantized to Leech 2.5-bit!
        assert!(loaded.layers.iter().all(|l| l.moe.routed_experts.is_empty()));
        assert!(loaded.layers.iter().all(|l| l.moe.grassmann_compressed.is_some()));
        assert!(loaded.lm_head.as_ref().unwrap().is_leech());
        assert!(loaded.layers[0]
            .moe
            .shared_expert
            .as_ref()
            .unwrap()
            .down_proj
            .is_leech());
        let summary = loaded.load_summary.as_ref().unwrap();
        assert!(summary.has_mtp_tensors);
        assert_eq!(summary.compressed_routed_bytes, loaded.compressed_routed_bytes());

        // Forward pass with Grassmann-Tucker + Leech backbone produces finite logits.
        let logits = loaded.forward_prefill(&[1, 3, 7, 11]);
        assert_eq!(logits.len(), loaded.config.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Verify Model wrapper methods too!
        let wrapped = crate::model::Model::from_deepseek_v41(loaded);
        assert!(wrapped.is_kds41_compressed());
        assert!(wrapped.deepseek_compressed_mode_label().is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_engram_numpy_pcg64_primes_and_real_tokenizer_vocab_size() {
        // 1. Exact NumPy SeedSequence(0) & PCG64(0) test vectors
        let ss0 = NumpySeedSequence::new_from_u64(0);
        assert_eq!(
            ss0.generate_state_u32(4),
            vec![2968811710u32, 3677149159, 745650761, 2884920346]
        );
        let mut pcg0 = NumpyPcg64::from_seed_u64(0);
        assert_eq!(pcg0.next64(), 11749869230777074271u64);

        // 2. Exact DeepSeek-V4.1 disjoint prime bucket sums match config.json!
        let buckets = compute_engram_head_buckets(&[1, 14], 16_000_000, 4, 8);
        let l1 = &buckets[&1];
        let l14 = &buckets[&14];
        assert_eq!(l1.len(), 24);
        assert_eq!(l14.len(), 24);
        let l1_total: u64 = l1.iter().map(|&(p, _)| p).sum();
        let l14_total: u64 = l14.iter().map(|&(p, _)| p).sum();
        assert_eq!(l1_total, 384_006_168, "layer 1 engram_num_embeddings mismatch");
        assert_eq!(l14_total, 384_016_682, "layer 14 engram_num_embeddings mismatch");
        // Strictly disjoint primes across both layers
        let all_primes: HashSet<u64> = l1.iter().chain(l14.iter()).map(|&(p, _)| p).collect();
        assert_eq!(all_primes.len(), 48);

        // 3. Odd positive multipliers bounded against i64 overflow
        let mults = compute_engram_hash_multipliers(1, 4, 99092);
        assert_eq!(mults.len(), 4);
        for &m in &mults {
            assert!(m > 0 && (m & 1) == 1);
            assert!(m.checked_mul(99092).is_some());
        }

        // 4. Real DeepSeek-V4.1 tokenizer exact compressed vocab size check (99092!)
        #[cfg(feature = "native-io")]
        {
            let tok_path = Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214/tokenizer.json");
            if tok_path.exists() {
                let tok = Tokenizer::from_file(tok_path).expect("load real DeepSeek tokenizer");
                let comp = EngramVocabCompressor::from_tokenizer(&tok, 129280);
                assert_eq!(
                    comp.compressed_vocab_size(),
                    99092,
                    "EngramVocabCompressor must match official engram_compressed_vocab_size = 99092"
                );
            }
        }
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn test_is_auxiliary_scale_preserves_mhc_scale_params() {
        // Learnable mHC dynamic scale parameters MUST NOT be skipped as quantization scales!
        for param in [
            "layers.0.hc_attn_scale",
            "layers.39.hc_ffn_scale",
            "model.layers.5.hc_mlp_scale",
            "layers.1.attn_hc.scale",
            "layers.1.ffn_hc.scale",
            "hc_attn_scale",
            "hc_ffn_scale",
        ] {
            assert!(
                !is_auxiliary_scale_tensor_name(param),
                "mHC scale parameter {param:?} must NOT be classified as an auxiliary quantization scale"
            );
        }
        // Actual quantization scale metadata tensors MUST still be skipped in the outer loop!
        for aux in [
            "layers.0.attn.wq_a.scale",
            "layers.0.attn.wo_a.scale",
            "layers.0.ffn.experts.0.w1.scale",
            "layers.1.engram.embed.scale",
            "layers.0.self_attn.wq_a.weight_scale_inv",
            "layers.0.ffn.experts.0.w1.input_scale",
        ] {
            assert!(
                is_auxiliary_scale_tensor_name(aux),
                "quantization scale tensor {aux:?} should be classified as auxiliary"
            );
        }
    }
}
