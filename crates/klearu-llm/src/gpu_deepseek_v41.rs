//! Native GPU execution engine for `DeepSeek-V4.1-Flash` across **Apple Metal**,
//! **NVIDIA CUDA**, and **AMD ROCm HIP** via [`klearu_accel::gpu::ComputeDevice`].
//!
//! Design highlights:
//! - **Native OCP FP8 (`E4M3FN`, `[32, 32]` `UE8M0` / `[128, 128]` `F32`) & OCP MXFP4 (`E2M1`,
//!   block-32 `UE8M0`) GPU weights**: zero BF16 upcasting on upload!
//! - **Optional MoE host offload (`KLEARU_MOE_HOST_OFFLOAD=1`)**: keeps routed MXFP4 experts in
//!   host RAM and uploads only the `num_experts_per_tok` active experts per token when VRAM is tight.
//! - **Zero-copy mmap host-offloaded Engram**: never copies the ~475 GiB n-gram table into VRAM;
//!   CPU gathers $O(1)$ rows per token and uploads only the tiny `[seq, feat_dim]` BF16 tensor to GPU.
//! - **Single-pass 4-stream mHC** (`mhc_sinkhorn_read_bf16` + `mhc_write_back_bf16`), **CSA2**
//!   (`csa2_sparse_attention_bf16` with cross-layer shared KV caches & sparse top-K indices),
//!   **clamped SwiGLU** (`swiglu_clamped_bf16`), and full layer-0 soft-prompt parity.
//! - Full DeepSeek-V4.1 GPU inference (`GpuDeepseekV41Model`: CSA2, mHC, MoE, Engram, DSpark MTP).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use half::bf16;
use klearu_accel::bf16::{bf16_axpy_f32_simd, bf16_dot_f32_simd, ContiguousBf16WeightStore};
use klearu_accel::gpu::{ComputeBuffer, ComputeDevice, GpuError};
use klearu_accel::moe_compress::{
    DeltaFactorBank, GrassmannTuckerSwiGluMoe, SharedBaseDeltaSwiGluMoe, TuckerCoreBank,
};
use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::config::{DeepseekV41Config, ExpertCacheMode, LlmConfig};
use crate::ds41_sidecar::{
    CompiledExpertPruneMask, Ds41SidecarEntry, Ds41SidecarReader, ExpertPruneMask, HotExpertEntry,
    HotExpertManifest, SidecarFormat,
};
use crate::gpu::GpuLlmWeight;
use crate::model::deepseek_v41::{
    apply_rope_tail_interleaved_inplace, precompute_deepseek_rope_cos_sin,
    select_candidate_blocks_row, zipfian_lru_eviction_score, DeepseekCompressor,
    DeepseekCsa2Attention, DeepseekDsparkMtp, DeepseekEngramModule, DeepseekExpertMlp, DeepseekMhc,
    DeepseekMoeLayer, DeepseekOutProj, DeepseekV41Layer, DeepseekV41Model, EngramTableBacking,
    EngramVocabCompressor, ExpertFrequencyTracker, LayerExpertUsageStats, QuantLinear,
};
use crate::model::rms_norm::RmsNorm;

#[inline]
fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .ok_or_else(|| GpuError::InvalidArgument(format!("{label} overflow ({a} * {b})")))
}

// ============================================================================
// GPU DeepSeek-V4.1 Sequence Cache (`GpuDeepseekV41Cache`)
// ============================================================================

const KDSKV_MAGIC: &[u8; 8] = b"KDSKV003";

/// Pre-allocated per-layer on-device dual-source CSA2 KV cache + compressor state + rolling
/// Engram state for [`GpuDeepseekV41Model`].
///
/// - Every layer allocates its own sliding-window KV cache `[max_seq, head_dim]` BF16.
/// - Only `kv_source_layers` (`[2, 8, 14, 20]`) allocate shared compressed KV storage
///   `[max_seq / compress_ratio, head_dim]` BF16 and maintain compressor partial state + indexer keys.
#[derive(Debug)]
pub struct GpuDeepseekV41Cache {
    /// Per-layer own sliding-window KV cache `[max_seq, head_dim]` BF16 (ALL layers).
    pub window_kv_caches: Vec<ComputeBuffer>,
    /// Per-layer shared compressed KV cache `[max_seq / ratio, head_dim]` BF16 (`is_kv_source` layers).
    pub compress_kv_caches: Vec<Option<ComputeBuffer>>,
    /// Capacity in compressed positions for each layer's `compress_kv_caches` (`0` when absent).
    pub compress_kv_caps: Vec<usize>,
    /// Per-layer compression ratio (`0`, `1`, or `2`).
    pub compress_ratios: Vec<usize>,
    /// Per-layer partial compressor raw `wkv(x)` state `[group][slot][head_dim]` for exact arbitrary `truncate`.
    pub compressor_partial_kv: Vec<Vec<Vec<Vec<f32>>>>,
    /// Per-layer partial compressor raw `wgate(x)` state `[group][slot][head_dim]`.
    pub compressor_partial_score: Vec<Vec<Vec<Vec<f32>>>>,
    /// Per-layer compact host-side indexer keys `[(current_len / ratio) * index_head_dim]` (`is_kv_source` layers).
    pub indexer_keys_host: Vec<Vec<f32>>,
    /// Level-1 candidate block keep mask published by `candidate_source_layer_id` for the current step.
    pub candidates_host: Vec<Vec<bool>>,
    /// Per-layer cached `[seq, topk_len]` `i32` sparse compressed indices on GPU (`is_index_source` layers).
    pub last_topk_gpu: Vec<Option<(ComputeBuffer, usize)>>,
    /// Per-layer rolling Engram token history for exact prefill vs incremental decode hashing.
    pub engram_recent_tokens: Vec<Vec<u32>>,
    /// Per-layer rolling Engram `short_conv` state.
    pub engram_conv_states: Vec<Vec<f32>>,
    /// Per-stage native DSpark MTP sliding-window KV caches `[max_seq, head_dim]` BF16 (linearly
    /// indexed by sequence position so `truncate()` rolls back DSpark KV cleanly with zero loss!).
    pub mtp_window_kv_caches: Vec<ComputeBuffer>,
    /// Number of valid positions currently populated in `mtp_window_kv_caches`.
    pub mtp_kv_valid_len: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub index_head_dim: usize,
    pub current_len: usize,
    /// Persistent zero-alloc per-forward GPU workspace arena (grown lazily only when `seq` grows).
    scratch: Option<GpuDs41Scratch>,
}

fn kv_io_err(ctx: &str, err: std::io::Error) -> GpuError {
    GpuError::InvalidArgument(format!("KV prefix snapshot {ctx}: {err}"))
}

fn read_u32_le_kv<R: Read>(r: &mut R) -> Result<u32, GpuError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| kv_io_err("read u32", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le_kv<R: Read>(r: &mut R) -> Result<u64, GpuError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| kv_io_err("read u64", e))?;
    Ok(u64::from_le_bytes(b))
}

impl GpuDeepseekV41Cache {
    pub fn new(
        dev: &ComputeDevice,
        model: &GpuDeepseekV41Model,
        max_seq: usize,
    ) -> Result<Self, GpuError> {
        let num_layers = model.layers.len();
        let hd = model.config.head_dim;
        let index_head_dim = model
            .layers
            .iter()
            .filter_map(|l| l.attention.indexer.as_ref())
            .find_map(|idx| idx.wk.as_ref().map(GpuLlmWeight::out_features))
            .unwrap_or(model.ds_config.index_head_dim);
        let win_kv_bytes =
            checked_mul(checked_mul(max_seq, hd, "csa2 win kv elems")?, 2, "csa2 win kv bytes")?;
        let mut window_kv_caches = Vec::with_capacity(num_layers);
        let mut compress_kv_caches = Vec::with_capacity(num_layers);
        let mut compress_kv_caps = Vec::with_capacity(num_layers);
        let mut compress_ratios = Vec::with_capacity(num_layers);
        for layer in &model.layers {
            window_kv_caches.push(dev.alloc_wired(win_kv_bytes)?);
            let ratio = layer.attention.compress_ratio;
            compress_ratios.push(ratio);
            if layer.attention.is_kv_source && ratio > 0 {
                let comp_cap = max_seq / ratio;
                compress_kv_caps.push(comp_cap);
                if comp_cap > 0 {
                    let comp_bytes = checked_mul(
                        checked_mul(comp_cap, hd, "csa2 comp kv elems")?,
                        2,
                        "csa2 comp kv bytes",
                    )?;
                    compress_kv_caches.push(Some(dev.alloc_wired(comp_bytes)?));
                } else {
                    compress_kv_caches.push(None);
                }
            } else {
                compress_kv_caps.push(0);
                compress_kv_caches.push(None);
            }
        }
        let mut mtp_window_kv_caches = Vec::new();
        if let Some(ref mtp) = model.dspark_mtp {
            mtp_window_kv_caches.reserve(mtp.layers.len());
            for _ in &mtp.layers {
                mtp_window_kv_caches.push(dev.alloc_wired(win_kv_bytes)?);
            }
        }
        dev.commit_wired_residency();
        Ok(Self {
            window_kv_caches,
            compress_kv_caches,
            compress_kv_caps,
            compress_ratios,
            compressor_partial_kv: vec![Vec::new(); num_layers],
            compressor_partial_score: vec![Vec::new(); num_layers],
            indexer_keys_host: vec![Vec::new(); num_layers],
            candidates_host: Vec::new(),
            last_topk_gpu: (0..num_layers).map(|_| None).collect(),
            engram_recent_tokens: vec![Vec::new(); num_layers],
            engram_conv_states: vec![Vec::new(); num_layers],
            mtp_window_kv_caches,
            mtp_kv_valid_len: 0,
            max_seq,
            head_dim: hd,
            index_head_dim,
            current_len: 0,
            scratch: None,
        })
    }

    fn take_or_alloc_scratch(
        &mut self,
        dev: &ComputeDevice,
        model: &GpuDeepseekV41Model,
        seq: usize,
    ) -> Result<GpuDs41Scratch, GpuError> {
        let need_seq = seq.max(1);
        if let Some(sc) = self.scratch.take() {
            if sc.cap_seq >= need_seq {
                return Ok(sc);
            }
        }
        let d = model.config.hidden_size;
        let m = model.ds_config.hc_mult.max(1);
        let hd = model.config.head_dim;
        let max_inter = model
            .layers
            .iter()
            .map(|l| l.moe.max_intermediate_size())
            .max()
            .unwrap_or(1)
            .max(1);
        let max_q_rank = model
            .layers
            .iter()
            .filter_map(|l| {
                l.attention
                    .wq_a
                    .as_ref()
                    .map(GpuLlmWeight::out_features)
                    .or_else(|| {
                        l.attention
                            .wqkv_a
                            .as_ref()
                            .map(|w| w.out_features().saturating_sub(hd))
                    })
            })
            .max()
            .unwrap_or(d)
            .max(d);
        let max_q_total = model
            .layers
            .iter()
            .map(|l| l.attention.num_heads * l.attention.head_dim)
            .max()
            .unwrap_or(hd)
            .max(1);
        let max_attn_out = model
            .layers
            .iter()
            .map(|l| l.attention.num_heads * l.attention.v_dim)
            .max()
            .unwrap_or(hd)
            .max(1);
        let max_o_mid = model
            .layers
            .iter()
            .map(|l| match &l.attention.out_proj {
                GpuDeepseekOutProj::FactorizedGroupedFp8 {
                    o_groups,
                    o_lora_rank,
                    ..
                }
                | GpuDeepseekOutProj::FactorizedGrouped {
                    o_groups,
                    o_lora_rank,
                    ..
                }
                | GpuDeepseekOutProj::Factorized {
                    o_groups,
                    o_lora_rank,
                    ..
                } => o_groups.saturating_mul(*o_lora_rank),
                GpuDeepseekOutProj::Dense(_) => 0,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let max_n_exp = model
            .layers
            .iter()
            .filter_map(|l| l.moe.router_gate.as_ref().map(GpuLlmWeight::out_features))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_engram_feat = model
            .layers
            .iter()
            .filter_map(|l| l.engram.as_ref())
            .filter_map(|e| e.wkv.as_ref().map(GpuLlmWeight::in_features))
            .max()
            .unwrap_or(1)
            .max(1);
        let max_engram_kv = model
            .layers
            .iter()
            .filter_map(|l| l.engram.as_ref())
            .filter_map(|e| e.wkv.as_ref().map(GpuLlmWeight::out_features))
            .max()
            .unwrap_or(1)
            .max(1);
        GpuDs41Scratch::new(
            dev,
            need_seq,
            d,
            m,
            hd,
            max_inter,
            max_q_rank,
            max_q_total,
            max_attn_out,
            max_o_mid,
            max_n_exp,
            max_engram_feat,
            max_engram_kv,
        )
    }

    fn return_scratch(&mut self, scratch: GpuDs41Scratch) {
        self.scratch = Some(scratch);
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
        self.mtp_kv_valid_len = 0;
        for v in &mut self.compressor_partial_kv {
            v.clear();
        }
        for v in &mut self.compressor_partial_score {
            v.clear();
        }
        for v in &mut self.indexer_keys_host {
            v.clear();
        }
        self.candidates_host.clear();
        for slot in &mut self.last_topk_gpu {
            *slot = None;
        }
        for v in &mut self.engram_recent_tokens {
            v.clear();
        }
        for v in &mut self.engram_conv_states {
            v.clear();
        }
    }

    /// Rewind the cached sequence position to `new_len` (`<= self.current_len`) for incremental
    /// multi-turn prefix reuse and lossless speculative decoding rollbacks.
    ///
    /// Restores each layer's rolling Engram token history to the trailing `<= 8` tokens of
    /// `recent_tokens[..new_len]` and rewinds partial compressor & indexer state cleanly so
    /// resuming from `new_len` is bit-identical to a fresh forward pass.
    pub fn truncate(&mut self, new_len: usize, recent_tokens: &[u32]) {
        let clamped = new_len.min(self.current_len);
        self.current_len = clamped;
        self.mtp_kv_valid_len = self.mtp_kv_valid_len.min(clamped);
        let num_layers = self.window_kv_caches.len();
        for l in 0..num_layers {
            let ratio = self.compress_ratios.get(l).copied().unwrap_or(0);
            if ratio > 0 {
                let comp_len = clamped / ratio;
                let ik_target = comp_len.saturating_mul(self.index_head_dim);
                if self.indexer_keys_host[l].len() > ik_target {
                    self.indexer_keys_host[l].truncate(ik_target);
                }
                if ratio > 1 {
                    let keep_groups = clamped.div_ceil(ratio);
                    self.compressor_partial_kv[l].truncate(keep_groups);
                    self.compressor_partial_score[l].truncate(keep_groups);
                    let rem = clamped % ratio;
                    if rem > 0 && keep_groups > 0 {
                        let g = keep_groups - 1;
                        if let Some(slots) = self.compressor_partial_kv[l].get_mut(g) {
                            for s in rem..slots.len() {
                                slots[s].fill(0.0);
                            }
                        }
                        if let Some(slots) = self.compressor_partial_score[l].get_mut(g) {
                            for s in rem..slots.len() {
                                slots[s].fill(f32::NEG_INFINITY);
                            }
                        }
                    }
                }
            } else {
                self.indexer_keys_host[l].clear();
            }
        }
        self.candidates_host.clear();
        for slot in &mut self.last_topk_gpu {
            *slot = None;
        }
        let valid_prefix = &recent_tokens[..recent_tokens.len().min(clamped)];
        let tail_start = valid_prefix.len().saturating_sub(8);
        let tail = &valid_prefix[tail_start..];
        for rec in &mut self.engram_recent_tokens {
            rec.clear();
            rec.extend_from_slice(tail);
        }
        for conv in &mut self.engram_conv_states {
            conv.clear();
        }
    }

    /// Persist the active KV cache prefix (`0..self.current_len`), compressor state, rolling
    /// Engram/indexer state, and native DSpark MTP sliding-window KV (`0..self.mtp_kv_valid_len`)
    /// to a compact binary `KDSKV003` snapshot on disk.
    pub fn save_prefix(
        &self,
        dev: &ComputeDevice,
        path: &Path,
        tokens: &[u32],
    ) -> Result<(), GpuError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| kv_io_err("create parent dir", e))?;
            }
        }
        let file = File::create(path).map_err(|e| kv_io_err("create file", e))?;
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, file);
        let num_layers = self.window_kv_caches.len();
        let active_win_bytes = checked_mul(
            checked_mul(self.current_len, self.head_dim, "save_prefix win kv elems")?,
            2,
            "save_prefix win kv bytes",
        )?;

        w.write_all(KDSKV_MAGIC)
            .map_err(|e| kv_io_err("write magic", e))?;
        w.write_all(&(tokens.len() as u64).to_le_bytes())
            .map_err(|e| kv_io_err("write tokens_len", e))?;
        for &tok in tokens {
            w.write_all(&tok.to_le_bytes())
                .map_err(|e| kv_io_err("write token", e))?;
        }
        w.write_all(&(num_layers as u32).to_le_bytes())
            .map_err(|e| kv_io_err("write num_layers", e))?;
        w.write_all(&(self.head_dim as u32).to_le_bytes())
            .map_err(|e| kv_io_err("write head_dim", e))?;
        w.write_all(&(self.index_head_dim as u32).to_le_bytes())
            .map_err(|e| kv_io_err("write index_head_dim", e))?;
        w.write_all(&(self.current_len as u64).to_le_bytes())
            .map_err(|e| kv_io_err("write current_len", e))?;

        for l in 0..num_layers {
            let ratio = self.compress_ratios[l];
            w.write_all(&(ratio as u32).to_le_bytes())
                .map_err(|e| kv_io_err("write ratio", e))?;
            if active_win_bytes > 0 {
                let raw = dev.download_bytes(&self.window_kv_caches[l], active_win_bytes)?;
                w.write_all(&raw)
                    .map_err(|e| kv_io_err("write win_kv bytes", e))?;
            }
            let has_comp: u8 = u8::from(self.compress_kv_caches[l].is_some());
            w.write_all(&[has_comp])
                .map_err(|e| kv_io_err("write has_comp", e))?;
            if let Some(ref cbuf) = self.compress_kv_caches[l] {
                let comp_len = if ratio > 0 { self.current_len / ratio } else { 0 };
                let active_comp_bytes = checked_mul(
                    checked_mul(comp_len, self.head_dim, "save_prefix comp elems")?,
                    2,
                    "save_prefix comp bytes",
                )?;
                if active_comp_bytes > 0 {
                    let raw = dev.download_bytes(cbuf, active_comp_bytes)?;
                    w.write_all(&raw)
                        .map_err(|e| kv_io_err("write comp_kv bytes", e))?;
                }
            }
            // Partial compressor state (only populated when ratio > 1 on kv_source layers).
            let p_kv = &self.compressor_partial_kv[l];
            let p_sc = &self.compressor_partial_score[l];
            w.write_all(&(p_kv.len() as u64).to_le_bytes())
                .map_err(|e| kv_io_err("write partial groups", e))?;
            for (g_kv, g_sc) in p_kv.iter().zip(p_sc.iter()) {
                w.write_all(&(g_kv.len() as u32).to_le_bytes())
                    .map_err(|e| kv_io_err("write partial slots", e))?;
                for (s_kv, s_sc) in g_kv.iter().zip(g_sc.iter()) {
                    for &v in s_kv {
                        w.write_all(&v.to_le_bytes())
                            .map_err(|e| kv_io_err("write partial kv", e))?;
                    }
                    for &v in s_sc {
                        w.write_all(&v.to_le_bytes())
                            .map_err(|e| kv_io_err("write partial score", e))?;
                    }
                }
            }
            let ik = &self.indexer_keys_host[l];
            w.write_all(&(ik.len() as u64).to_le_bytes())
                .map_err(|e| kv_io_err("write ik_len", e))?;
            for &v in ik {
                w.write_all(&v.to_le_bytes())
                    .map_err(|e| kv_io_err("write ik", e))?;
            }
            let eg_toks = &self.engram_recent_tokens[l];
            w.write_all(&(eg_toks.len() as u64).to_le_bytes())
                .map_err(|e| kv_io_err("write engram_toks_len", e))?;
            for &tok in eg_toks {
                w.write_all(&tok.to_le_bytes())
                    .map_err(|e| kv_io_err("write engram_tok", e))?;
            }
            let eg_conv = &self.engram_conv_states[l];
            w.write_all(&(eg_conv.len() as u64).to_le_bytes())
                .map_err(|e| kv_io_err("write engram_conv_len", e))?;
            for &v in eg_conv {
                w.write_all(&v.to_le_bytes())
                    .map_err(|e| kv_io_err("write engram_conv", e))?;
            }
        }
        // Native DSpark MTP sliding-window KV caches (keeps `can_dspark_draft()` active after reload!).
        let mtp_layers = self.mtp_window_kv_caches.len();
        let mtp_valid_len = self.mtp_kv_valid_len.min(self.current_len);
        w.write_all(&(mtp_layers as u32).to_le_bytes())
            .map_err(|e| kv_io_err("write mtp_layers", e))?;
        w.write_all(&(mtp_valid_len as u64).to_le_bytes())
            .map_err(|e| kv_io_err("write mtp_kv_valid_len", e))?;
        if mtp_layers > 0 && mtp_valid_len > 0 {
            let active_mtp_bytes = checked_mul(
                checked_mul(mtp_valid_len, self.head_dim, "save_prefix mtp kv elems")?,
                2,
                "save_prefix mtp kv bytes",
            )?;
            for buf in &self.mtp_window_kv_caches {
                let raw = dev.download_bytes(buf, active_mtp_bytes)?;
                w.write_all(&raw)
                    .map_err(|e| kv_io_err("write mtp_kv bytes", e))?;
            }
        }
        w.flush().map_err(|e| kv_io_err("flush", e))?;
        Ok(())
    }

    /// Restore a `KDSKV003` prefix snapshot from disk (including DSpark MTP KV caches),
    /// validating all model/layer dimensions before mutating `self`. Returns the saved token
    /// prefix on success, or `Err` on mismatch.
    pub fn load_prefix(
        &mut self,
        dev: &ComputeDevice,
        path: &Path,
    ) -> Result<Vec<u32>, GpuError> {
        let file = File::open(path).map_err(|e| kv_io_err("open file", e))?;
        let mut r = BufReader::with_capacity(2 * 1024 * 1024, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| kv_io_err("read magic", e))?;
        if &magic != KDSKV_MAGIC {
            return Err(GpuError::InvalidArgument(format!(
                "invalid DeepSeek-V4.1 KV snapshot magic in {}",
                path.display()
            )));
        }
        let tokens_len = read_u64_le_kv(&mut r)? as usize;
        if tokens_len > self.max_seq.saturating_mul(2).max(1_048_576) {
            return Err(GpuError::InvalidArgument(format!(
                "unreasonable KV snapshot token length {tokens_len}"
            )));
        }
        let mut tok_raw = vec![0u8; checked_mul(tokens_len, 4, "load_prefix tokens bytes")?];
        r.read_exact(&mut tok_raw)
            .map_err(|e| kv_io_err("read tokens", e))?;
        let tokens: Vec<u32> = tok_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let num_layers = read_u32_le_kv(&mut r)? as usize;
        let head_dim = read_u32_le_kv(&mut r)? as usize;
        let index_head_dim = read_u32_le_kv(&mut r)? as usize;
        let current_len = read_u64_le_kv(&mut r)? as usize;

        if num_layers != self.window_kv_caches.len()
            || head_dim != self.head_dim
            || index_head_dim != self.index_head_dim
            || current_len > self.max_seq
        {
            return Err(GpuError::InvalidArgument(format!(
                "DeepSeek-V4.1 KV snapshot dimension mismatch: file(layers={num_layers}, hd={head_dim}, ihd={index_head_dim}, len={current_len}) vs cache(layers={}, hd={}, ihd={}, max_seq={})",
                self.window_kv_caches.len(),
                self.head_dim,
                self.index_head_dim,
                self.max_seq
            )));
        }

        let active_win_bytes = checked_mul(
            checked_mul(current_len, head_dim, "load_prefix win kv elems")?,
            2,
            "load_prefix win kv bytes",
        )?;

        let mut win_payloads: Vec<Vec<u8>> = Vec::with_capacity(num_layers);
        let mut comp_payloads: Vec<Option<Vec<u8>>> = Vec::with_capacity(num_layers);
        let mut pkv_payloads: Vec<Vec<Vec<Vec<f32>>>> = Vec::with_capacity(num_layers);
        let mut psc_payloads: Vec<Vec<Vec<Vec<f32>>>> = Vec::with_capacity(num_layers);
        let mut ik_payloads: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
        let mut eg_tok_payloads: Vec<Vec<u32>> = Vec::with_capacity(num_layers);
        let mut eg_conv_payloads: Vec<Vec<f32>> = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let file_ratio = read_u32_le_kv(&mut r)? as usize;
            if file_ratio != self.compress_ratios[l] {
                return Err(GpuError::InvalidArgument(format!(
                    "DeepSeek-V4.1 KV snapshot layer {l} compress_ratio mismatch (file={file_ratio}, cache={})",
                    self.compress_ratios[l]
                )));
            }
            let mut w_raw = vec![0u8; active_win_bytes];
            if active_win_bytes > 0 {
                r.read_exact(&mut w_raw)
                    .map_err(|e| kv_io_err("read win_kv bytes", e))?;
            }
            win_payloads.push(w_raw);

            let mut flag = [0u8; 1];
            r.read_exact(&mut flag)
                .map_err(|e| kv_io_err("read has_comp", e))?;
            let file_has_comp = flag[0] != 0;
            if file_has_comp {
                let comp_len = if file_ratio > 0 { current_len / file_ratio } else { 0 };
                if comp_len > 0 && (self.compress_kv_caches[l].is_none() || comp_len > self.compress_kv_caps[l]) {
                    return Err(GpuError::InvalidArgument(format!(
                        "DeepSeek-V4.1 KV snapshot layer {l} compress capacity mismatch (comp_len={comp_len}, cap={})",
                        self.compress_kv_caps[l]
                    )));
                }
                let active_comp_bytes = checked_mul(
                    checked_mul(comp_len, head_dim, "load_prefix comp kv elems")?,
                    2,
                    "load_prefix comp kv bytes",
                )?;
                let mut c_raw = vec![0u8; active_comp_bytes];
                if active_comp_bytes > 0 {
                    r.read_exact(&mut c_raw)
                        .map_err(|e| kv_io_err("read comp_kv bytes", e))?;
                }
                comp_payloads.push(Some(c_raw));
            } else {
                comp_payloads.push(None);
            }

            let n_groups = read_u64_le_kv(&mut r)? as usize;
            let mut l_pkv = Vec::with_capacity(n_groups);
            let mut l_psc = Vec::with_capacity(n_groups);
            let slot_bytes = checked_mul(head_dim, 4, "load_prefix partial slot bytes")?;
            let mut f32_buf = vec![0u8; slot_bytes];
            for _ in 0..n_groups {
                let n_slots = read_u32_le_kv(&mut r)? as usize;
                let mut g_kv = Vec::with_capacity(n_slots);
                let mut g_sc = Vec::with_capacity(n_slots);
                for _ in 0..n_slots {
                    r.read_exact(&mut f32_buf)
                        .map_err(|e| kv_io_err("read partial kv", e))?;
                    g_kv.push(
                        f32_buf
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect(),
                    );
                    r.read_exact(&mut f32_buf)
                        .map_err(|e| kv_io_err("read partial score", e))?;
                    g_sc.push(
                        f32_buf
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect(),
                    );
                }
                l_pkv.push(g_kv);
                l_psc.push(g_sc);
            }
            pkv_payloads.push(l_pkv);
            psc_payloads.push(l_psc);

            let ik_len = read_u64_le_kv(&mut r)? as usize;
            let mut ik_raw = vec![0u8; checked_mul(ik_len, 4, "load_prefix ik bytes")?];
            if !ik_raw.is_empty() {
                r.read_exact(&mut ik_raw)
                    .map_err(|e| kv_io_err("read ik", e))?;
            }
            ik_payloads.push(
                ik_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );

            let eg_tok_len = read_u64_le_kv(&mut r)? as usize;
            let mut eg_tok_raw = vec![0u8; checked_mul(eg_tok_len, 4, "load_prefix eg_tok bytes")?];
            if !eg_tok_raw.is_empty() {
                r.read_exact(&mut eg_tok_raw)
                    .map_err(|e| kv_io_err("read eg_toks", e))?;
            }
            eg_tok_payloads.push(
                eg_tok_raw
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );

            let eg_conv_len = read_u64_le_kv(&mut r)? as usize;
            let mut eg_conv_raw =
                vec![0u8; checked_mul(eg_conv_len, 4, "load_prefix eg_conv bytes")?];
            if !eg_conv_raw.is_empty() {
                r.read_exact(&mut eg_conv_raw)
                    .map_err(|e| kv_io_err("read eg_conv", e))?;
            }
            eg_conv_payloads.push(
                eg_conv_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );
        }

        let mtp_layers = read_u32_le_kv(&mut r)? as usize;
        let mtp_kv_valid_len = read_u64_le_kv(&mut r)? as usize;
        if mtp_layers != self.mtp_window_kv_caches.len()
            || mtp_kv_valid_len > current_len
            || mtp_kv_valid_len > self.max_seq
        {
            return Err(GpuError::InvalidArgument(format!(
                "DeepSeek-V4.1 KV snapshot MTP mismatch: file(mtp_layers={mtp_layers}, mtp_valid={mtp_kv_valid_len}) vs cache(mtp_layers={}, current_len={current_len}, max_seq={})",
                self.mtp_window_kv_caches.len(),
                self.max_seq
            )));
        }
        let active_mtp_bytes = checked_mul(
            checked_mul(mtp_kv_valid_len, head_dim, "load_prefix mtp kv elems")?,
            2,
            "load_prefix mtp kv bytes",
        )?;
        let mut mtp_payloads: Vec<Vec<u8>> = Vec::with_capacity(mtp_layers);
        for _ in 0..mtp_layers {
            let mut m_raw = vec![0u8; active_mtp_bytes];
            if active_mtp_bytes > 0 {
                r.read_exact(&mut m_raw)
                    .map_err(|e| kv_io_err("read mtp_kv bytes", e))?;
            }
            mtp_payloads.push(m_raw);
        }

        // All validation passed; atomically populate GPU buffers and host state.
        self.reset();
        for l in 0..num_layers {
            if !win_payloads[l].is_empty() {
                dev.write_bytes(&self.window_kv_caches[l], &win_payloads[l])?;
            }
            if let (Some(ref cbuf), Some(ref raw)) = (&self.compress_kv_caches[l], &comp_payloads[l]) {
                if !raw.is_empty() {
                    dev.write_bytes(cbuf, raw)?;
                }
            }
        }
        for (s, raw) in mtp_payloads.iter().enumerate() {
            if !raw.is_empty() {
                dev.write_bytes(&self.mtp_window_kv_caches[s], raw)?;
            }
        }
        self.compressor_partial_kv = pkv_payloads;
        self.compressor_partial_score = psc_payloads;
        self.indexer_keys_host = ik_payloads;
        self.engram_recent_tokens = eg_tok_payloads;
        self.engram_conv_states = eg_conv_payloads;
        self.current_len = current_len;
        self.mtp_kv_valid_len = mtp_kv_valid_len;
        Ok(tokens)
    }

    pub fn memory_bytes(&self) -> usize {
        let win_b: usize = self
            .window_kv_caches
            .iter()
            .map(ComputeBuffer::len_bytes)
            .sum();
        let comp_b: usize = self
            .compress_kv_caches
            .iter()
            .filter_map(|b| b.as_ref().map(ComputeBuffer::len_bytes))
            .sum();
        let idx_b: usize = self
            .last_topk_gpu
            .iter()
            .filter_map(|s| s.as_ref().map(|(b, _)| b.len_bytes()))
            .sum();
        let mtp_b: usize = self
            .mtp_window_kv_caches
            .iter()
            .map(ComputeBuffer::len_bytes)
            .sum();
        win_b + comp_b + idx_b + mtp_b
    }
}

// ============================================================================
// Reusable Zero-Alloc Per-Forward Scratch Arena (`GpuDs41Scratch`)
// ============================================================================

/// Pre-allocated persistent per-forward workspace buffers shared across all layers and reused
/// across every decode/verify step so the inner 40-layer DeepSeek-V4.1 loop performs ZERO
/// `cudaMalloc`/`hipMalloc`/Metal buffer allocations during mHC, CSA2, Engram, and MoE execution.
#[derive(Debug)]
struct GpuDs41Scratch {
    cap_seq: usize,
    streams_a: ComputeBuffer,
    streams_b: ComputeBuffer,
    norm_buf: ComputeBuffer,
    mhc_norm_flat: ComputeBuffer,
    mhc_raw_bf16: ComputeBuffer,
    mhc_raw_f32: ComputeBuffer,
    pre_mix_a: ComputeBuffer,
    pre_mix_b: ComputeBuffer,
    h_in: ComputeBuffer,
    h_post: ComputeBuffer,
    h_res: ComputeBuffer,
    csa2_q_latent: ComputeBuffer,
    csa2_kvl: ComputeBuffer,
    csa2_q_buf: ComputeBuffer,
    csa2_attn_out: ComputeBuffer,
    csa2_o_mid: ComputeBuffer,
    csa2_o_out: ComputeBuffer,
    csa2_comp_lat: ComputeBuffer,
    engram_feats: ComputeBuffer,
    engram_kv: ComputeBuffer,
    router_logits: ComputeBuffer,
    next_router_logits: ComputeBuffer,
    expert_act: ComputeBuffer,
    expert_buf_a: ComputeBuffer,
    expert_buf_b: ComputeBuffer,
    moe_out: ComputeBuffer,
    moe_x_grp: ComputeBuffer,
    moe_y_grp: ComputeBuffer,
    moe_row_a: ComputeBuffer,
}

impl GpuDs41Scratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        dev: &ComputeDevice,
        seq: usize,
        hidden_size: usize,
        hc_mult: usize,
        head_dim: usize,
        max_inter: usize,
        max_q_rank: usize,
        max_q_total: usize,
        max_attn_out: usize,
        max_o_mid: usize,
        max_n_exp: usize,
        max_engram_feat: usize,
        max_engram_kv: usize,
    ) -> Result<Self, GpuError> {
        let mix_dim = 2 * hc_mult + hc_mult * hc_mult;
        let flat_dim = checked_mul(hc_mult, hidden_size, "scratch flat_dim")?;
        let seq_d_b = checked_mul(checked_mul(seq, hidden_size, "scratch seq*d")?, 2, "scratch seq*d b")?;
        let streams_b = checked_mul(checked_mul(seq, flat_dim, "scratch streams")?, 2, "scratch streams b")?;
        let inter_cap = max_inter.max(1);
        let seq_inter_b = checked_mul(checked_mul(seq, inter_cap, "scratch seq*inter")?, 2, "scratch seq*inter b")?;
        let row_b = checked_mul(hidden_size, 2, "scratch row b")?;
        let pre_mix_b = checked_mul(checked_mul(seq, hc_mult, "scratch pre_mix")?, 4, "scratch pre_mix b")?;
        Ok(Self {
            cap_seq: seq,
            streams_a: dev.alloc(streams_b)?,
            streams_b: dev.alloc(streams_b)?,
            norm_buf: dev.alloc(seq_d_b)?,
            mhc_norm_flat: dev.alloc(streams_b)?,
            mhc_raw_bf16: dev.alloc(checked_mul(checked_mul(seq, mix_dim, "scratch mhc raw")?, 2, "b")?)?,
            mhc_raw_f32: dev.alloc(checked_mul(checked_mul(seq, mix_dim, "scratch mhc f32")?, 4, "b")?)?,
            pre_mix_a: dev.alloc(pre_mix_b)?,
            pre_mix_b: dev.alloc(pre_mix_b)?,
            h_in: dev.alloc(seq_d_b)?,
            h_post: dev.alloc(checked_mul(checked_mul(seq, hc_mult, "scratch h_post")?, 4, "b")?)?,
            h_res: dev.alloc(checked_mul(checked_mul(seq, hc_mult * hc_mult, "scratch h_res")?, 4, "b")?)?,
            csa2_q_latent: dev.alloc(checked_mul(checked_mul(seq, max_q_rank.max(1), "scratch ql")?, 2, "b")?)?,
            csa2_kvl: dev.alloc(checked_mul(checked_mul(seq, head_dim.max(1), "scratch kvl")?, 2, "b")?)?,
            csa2_q_buf: dev.alloc(checked_mul(checked_mul(seq, max_q_total.max(1), "scratch q")?, 2, "b")?)?,
            csa2_attn_out: dev.alloc(checked_mul(checked_mul(seq, max_attn_out.max(1), "scratch ao")?, 2, "b")?)?,
            csa2_o_mid: dev.alloc(checked_mul(checked_mul(seq, max_o_mid.max(1), "scratch omid")?, 2, "b")?)?,
            csa2_o_out: dev.alloc(seq_d_b)?,
            csa2_comp_lat: dev.alloc(checked_mul(checked_mul(seq, head_dim.max(1), "scratch clat")?, 2, "b")?)?,
            engram_feats: dev.alloc(checked_mul(checked_mul(seq, max_engram_feat.max(1), "scratch ef")?, 2, "b")?)?,
            engram_kv: dev.alloc(checked_mul(checked_mul(seq, max_engram_kv.max(1), "scratch ekv")?, 2, "b")?)?,
            router_logits: dev.alloc(checked_mul(checked_mul(seq, max_n_exp.max(1), "scratch rlog")?, 2, "b")?)?,
            next_router_logits: dev.alloc(checked_mul(checked_mul(seq, max_n_exp.max(1), "scratch nrlog")?, 2, "b")?)?,
            expert_act: dev.alloc(seq_inter_b)?,
            expert_buf_a: dev.alloc(checked_mul(seq_inter_b, 2, "scratch gate_up b")?)?,
            expert_buf_b: dev.alloc(seq_inter_b)?,
            moe_out: dev.alloc(seq_d_b)?,
            moe_x_grp: dev.alloc(seq_d_b)?,
            moe_y_grp: dev.alloc(seq_d_b)?,
            moe_row_a: dev.alloc(row_b)?,
        })
    }
}

// ============================================================================
// GPU Submodules (mHC, Engram, CSA2, MoE)
// ============================================================================

#[derive(Debug)]
struct GpuDeepseekMhc {
    fn_weight: Option<GpuLlmWeight>,
    base_gpu: Option<ComputeBuffer>,
    base_len: usize,
    scale_gpu: Option<ComputeBuffer>,
    scale_mode: u32,
    hc_mult: usize,
    sinkhorn_iters: usize,
    rms_norm_eps: f32,
    hc_eps: f32,
}

impl GpuDeepseekMhc {
    fn from_cpu(dev: &ComputeDevice, mhc: &DeepseekMhc) -> Result<Self, GpuError> {
        let fn_weight = match mhc.fn_weight {
            Some(ref ql) => Some(GpuLlmWeight::from_quant_linear(dev, ql)?),
            None => None,
        };
        let mix_dim = 2 * mhc.hc_mult + mhc.hc_mult * mhc.hc_mult;
        let (scale_gpu, scale_mode) = match mhc.scale {
            Some(ref sc) if sc.len() == mix_dim => (Some(dev.upload_f32(sc)?), 3u32),
            Some(ref sc) if sc.len() == 3 => (Some(dev.upload_f32(sc)?), 2u32),
            Some(ref sc) if sc.len() == 1 => (Some(dev.upload_f32(sc)?), 1u32),
            _ => (None, 0u32),
        };
        let base_gpu = if mhc.base.is_empty() {
            None
        } else {
            Some(dev.upload_f32(&mhc.base)?)
        };
        Ok(Self {
            fn_weight,
            base_len: mhc.base.len(),
            base_gpu,
            scale_gpu,
            scale_mode,
            hc_mult: mhc.hc_mult,
            sinkhorn_iters: mhc.sinkhorn_iters,
            rms_norm_eps: mhc.rms_norm_eps,
            hc_eps: mhc.hc_eps,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.fn_weight.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.base_gpu.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.scale_gpu.as_ref().map_or(0, ComputeBuffer::len_bytes)
    }

    fn mix_dim(&self) -> usize {
        2 * self.hc_mult + self.hc_mult * self.hc_mult
    }

    /// Run Single-Pass mHC Sinkhorn read 100% on GPU with ZERO host syncs and ZERO allocations!
    /// Collapses `streams` using the shifted incoming `pre_mix_in`, writes this sublayer's newly
    /// computed `pre` into `pre_mix_out` (for the NEXT sublayer), and populates `scratch.h_in`,
    /// `scratch.h_post`, and `scratch.h_res`.
    #[allow(clippy::too_many_arguments)]
    fn compute_read_gpu_scratch(
        &self,
        dev: &ComputeDevice,
        streams: &ComputeBuffer,
        pre_mix_in: &ComputeBuffer,
        pre_mix_out: &ComputeBuffer,
        seq: usize,
        dim: usize,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let m = self.hc_mult;
        let flat_dim = checked_mul(m, dim, "mhc flat_dim")?;
        let mix_dim = self.mix_dim();

        if m == 1 && self.fn_weight.is_none() {
            let ones = vec![1.0f32; seq];
            dev.write_bytes(pre_mix_out, bytemuck::cast_slice(&ones))?;
            return dev.copy_d2d(&scratch.h_in, 0, streams, 0, seq * dim * 2);
        }

        let has_raw = if let Some(ref w) = self.fn_weight {
            if w.out_features() == mix_dim && w.in_features() == flat_dim {
                dev.rms_norm_bf16(streams, None, &scratch.mhc_norm_flat, seq, flat_dim, self.rms_norm_eps)?;
                w.forward_into(dev, &scratch.mhc_norm_flat, &scratch.mhc_raw_bf16, seq, None, false)?;
                true
            } else {
                false
            }
        } else {
            false
        };

        dev.mhc_scale_bias_bf16_to_f32(
            if has_raw { Some(&scratch.mhc_raw_bf16) } else { None },
            self.scale_gpu.as_ref(),
            self.base_gpu.as_ref(),
            &scratch.mhc_raw_f32,
            seq,
            m,
            self.scale_mode,
            self.base_len,
        )?;
        dev.mhc_sinkhorn_read_bf16(
            streams,
            &scratch.mhc_raw_f32,
            Some(pre_mix_in),
            &scratch.h_in,
            Some(pre_mix_out),
            &scratch.h_post,
            &scratch.h_res,
            seq,
            m,
            dim,
            self.sinkhorn_iters,
            self.hc_eps,
        )
    }

    fn write_back_gpu(
        &self,
        dev: &ComputeDevice,
        streams_in: &ComputeBuffer,
        sublayer_y: &ComputeBuffer,
        h_post: &ComputeBuffer,
        h_res: &ComputeBuffer,
        streams_out: &ComputeBuffer,
        seq: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if self.hc_mult == 1 && self.fn_weight.is_none() {
            dev.copy_d2d(streams_out, 0, streams_in, 0, seq * dim * 2)?;
            dev.eadd_bf16(streams_out, sublayer_y, seq * dim)
        } else {
            dev.mhc_write_back_bf16(
                streams_in,
                sublayer_y,
                h_post,
                h_res,
                streams_out,
                seq,
                self.hc_mult,
                dim,
            )
        }
    }
}

/// Host-offloaded mmap Engram module paired with on-device FP8/BF16 `wkv` projections.
#[derive(Debug)]
struct GpuDeepseekEngram {
    hc_mult: usize,
    max_ngram_size: usize,
    n_heads_per_ngram: usize,
    pad_token_id: u32,
    clamp_value: f32,
    rms_norm_eps: f32,
    /// Zero-copy mmap table kept strictly in host memory (cloned cheaply via `Arc<SafeTensorsFile>`).
    table: Option<EngramTableBacking>,
    multipliers: Vec<i64>,
    head_buckets: Vec<(u64, u64)>,
    /// Pre-multiplied `q_weight * k_weight` (`[hc_mult * hidden_size]`).
    qk_weight: Vec<f32>,
    /// On-device FP32 copy of `qk_weight` for zero-sync 1-launch GPU Engram gating.
    qk_weight_gpu: ComputeBuffer,
    wkv: Option<GpuLlmWeight>,
    wk: Option<GpuLlmWeight>,
    wv: Option<GpuLlmWeight>,
    norm_h: Option<RmsNorm>,
    norm_k: Option<RmsNorm>,
    short_conv_weight: Option<Vec<f32>>,
    short_conv_kernel: usize,
}

impl GpuDeepseekEngram {
    fn from_cpu(
        dev: &ComputeDevice,
        eg: &DeepseekEngramModule,
        hidden_size: usize,
    ) -> Result<Self, GpuError> {
        let qk_weight = eg.combined_qk_weight(hidden_size);
        let qk_weight_gpu = dev.upload_f32(&qk_weight)?;
        Ok(Self {
            hc_mult: eg.hc_mult,
            max_ngram_size: eg.max_ngram_size,
            n_heads_per_ngram: eg.n_heads_per_ngram,
            pad_token_id: eg.pad_token_id,
            clamp_value: eg.clamp_value,
            rms_norm_eps: eg.rms_norm_eps,
            table: eg.table.clone(),
            multipliers: eg.multipliers().to_vec(),
            head_buckets: eg.head_buckets().to_vec(),
            qk_weight,
            qk_weight_gpu,
            wkv: eg
                .wkv
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            wk: eg
                .wk
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            wv: eg
                .wv
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            norm_h: eg.norm_h.clone(),
            norm_k: eg.norm_k.clone(),
            short_conv_weight: eg.short_conv_weight.clone(),
            short_conv_kernel: eg.short_conv_kernel,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.wkv.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wk.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wv.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
    }

    fn mmap_bytes(&self) -> usize {
        self.table.as_ref().map_or(0, EngramTableBacking::mmap_bytes)
    }

    /// Gather $O(1)$ host-offloaded n-gram features via exact official DeepSeek-V4.1 XOR rolling
    /// hash, project `wkv` on GPU, compute per-HC-stream signed-sqrt gates (`q_weight * k_weight`),
    /// and apply directly to `streams[seq, hc_mult, hidden_size]` on GPU via 1-launch mode-5
    /// `mhc_stream_ops_bf16`!
    #[allow(clippy::too_many_arguments)]
    fn forward_streams_gpu(
        &self,
        dev: &ComputeDevice,
        streams: &ComputeBuffer,
        token_ids: &[u32],
        compressor: &EngramVocabCompressor,
        recent_tokens: &mut Vec<u32>,
        conv_state: &mut Vec<f32>,
        hidden_size: usize,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let Some(ref table) = self.table else {
            return Ok(());
        };
        if table.num_rows() == 0 || self.head_buckets.is_empty() {
            return Ok(());
        }

        let row_dim = table.row_dim();
        let total_heads = self.head_buckets.len();
        let expected_in = self
            .wkv
            .as_ref()
            .map(GpuLlmWeight::in_features)
            .or_else(|| self.wk.as_ref().map(GpuLlmWeight::in_features))
            .unwrap_or(row_dim);
        let concat_heads = expected_in >= total_heads * row_dim;
        let feat_dim = if concat_heads {
            total_heads * row_dim
        } else {
            row_dim
        };

        // 1. O(1) per-token host mmap row gather with exact XOR rolling hash (`engram.py`).
        //    For `seq > 1` (prefill / DSpark verify), parallelize across Rayon threads to cut
        //    random mmap Engram lookup latency by ~8x!
        let pad_compressed = compressor.compress(self.pad_token_id);
        let seq = token_ids.len();
        let mut feats = vec![0.0f32; seq * feat_dim];
        let max_n = self.max_ngram_size.min(16);

        let prev_len = recent_tokens.len();
        let mut full_hist = Vec::with_capacity(prev_len + seq);
        full_hist.extend_from_slice(recent_tokens);
        full_hist.extend_from_slice(token_ids);

        let compute_tok_feats = |t: usize, dst_t: &mut [f32], row_tmp: &mut [f32]| {
            let hist_len = prev_len + t + 1;
            let mut products = [0i64; 16];
            for shift in 0..max_n {
                let c_tok = if shift < hist_len {
                    compressor.compress(full_hist[hist_len - 1 - shift])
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
                    table.read_row(hash_id as usize, row_tmp);
                    if concat_heads {
                        let base = head_flat * row_dim;
                        dst_t[base..base + row_dim].copy_from_slice(row_tmp);
                    } else {
                        let scale = 1.0 / (total_heads as f32);
                        for (d, &v) in dst_t.iter_mut().zip(row_tmp.iter()) {
                            *d += v * scale;
                        }
                    }
                    head_flat += 1;
                }
            }
        };

        #[cfg(feature = "parallel")]
        if seq > 1 {
            feats
                .par_chunks_mut(feat_dim)
                .enumerate()
                .for_each_init(|| vec![0.0f32; row_dim], |row_tmp, (t, dst_t)| {
                    compute_tok_feats(t, dst_t, row_tmp);
                });
        } else if seq == 1 {
            let mut row_tmp = vec![0.0f32; row_dim];
            compute_tok_feats(0, &mut feats[..feat_dim], &mut row_tmp);
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut row_tmp = vec![0.0f32; row_dim];
            for t in 0..seq {
                compute_tok_feats(t, &mut feats[t * feat_dim..(t + 1) * feat_dim], &mut row_tmp);
            }
        }

        // Update rolling `recent_tokens` identically to sequential execution.
        recent_tokens.extend_from_slice(token_ids);
        if recent_tokens.len() > self.max_ngram_size * 2 {
            let drop_n = recent_tokens.len() - self.max_ngram_size;
            recent_tokens.drain(0..drop_n);
        }

        let m = self.hc_mult.max(1);
        let inv_sqrt_d = (hidden_size as f32).sqrt().recip();

        // 2. Official DeepSeek-V4.1 per-HC-stream Engram path (`wkv`: `[(hc_mult + 1) * dim, feat_dim]`).
        if let Some(ref wkv) = self.wkv {
            let out_f = wkv.out_features();
            if wkv.in_features() == feat_dim && out_f == (m + 1) * hidden_size {
                // Pack BF16 features directly into pre-allocated scratch (zero alloc!).
                let mut feats_bf16 = Vec::with_capacity(feats.len() * 2);
                for &v in &feats {
                    feats_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                let use_scratch = scratch.engram_feats.len_bytes() >= feats_bf16.len()
                    && scratch.engram_kv.len_bytes() >= seq * out_f * 2;
                let (feats_owned, kv_owned);
                let (feats_ref, kv_ref) = if use_scratch {
                    dev.write_bytes(&scratch.engram_feats, &feats_bf16)?;
                    (&scratch.engram_feats, &scratch.engram_kv)
                } else {
                    feats_owned = dev.upload_bytes(&feats_bf16)?;
                    kv_owned = dev.alloc(seq * out_f * 2)?;
                    (&feats_owned, &kv_owned)
                };
                wkv.forward_into(dev, feats_ref, kv_ref, seq, None, false)?;

                // Zero-sync 1-launch GPU Engram signed-sqrt gate + residual add on Metal!
                if dev.try_engram_gate_apply_bf16(
                    streams,
                    kv_ref,
                    &self.qk_weight_gpu,
                    seq,
                    m,
                    hidden_size,
                    self.clamp_value,
                    self.rms_norm_eps,
                )? {
                    return Ok(());
                }

                // Fallback for CUDA/HIP: host gate calculation + mode-5 stream apply.
                let kv_host = dev.download_bf16_as_f32(kv_ref, seq * out_f)?;
                let streams_host = dev.download_bf16_as_f32(streams, seq * m * hidden_size)?;
                let mut gates = vec![0.0f32; seq * m];
                for t in 0..seq {
                    let keys_t = &kv_host[t * out_f..t * out_f + m * hidden_size];
                    for c in 0..m {
                        let h_c =
                            &streams_host[(t * m + c) * hidden_size..(t * m + c + 1) * hidden_size];
                        let k_c = &keys_t[c * hidden_size..(c + 1) * hidden_size];
                        let w_c = &self.qk_weight[c * hidden_size..(c + 1) * hidden_size];
                        let h_ss: f32 = h_c.iter().map(|&v| v * v).sum();
                        let k_ss: f32 = k_c.iter().map(|&v| v * v).sum();
                        let rstd_h = (h_ss / (hidden_size as f32) + self.rms_norm_eps)
                            .sqrt()
                            .recip();
                        let rstd_k = (k_ss / (hidden_size as f32) + self.rms_norm_eps)
                            .sqrt()
                            .recip();
                        let mut dot = 0.0f32;
                        for d in 0..hidden_size {
                            dot += h_c[d] * w_c[d] * k_c[d];
                        }
                        dot *= rstd_h * rstd_k * inv_sqrt_d;
                        let signed_sqrt = dot.abs().max(self.clamp_value).sqrt().copysign(dot);
                        gates[t * m + c] = 1.0 / (1.0 + (-signed_sqrt).exp());
                    }
                }
                let val_gpu = dev.slice_cols_bf16(kv_ref, seq, out_f, m * hidden_size, hidden_size)?;
                let gates_gpu = dev.upload_f32(&gates)?;
                return dev.mhc_stream_ops_bf16(
                    streams,
                    &val_gpu,
                    Some(&gates_gpu),
                    seq,
                    m,
                    hidden_size,
                    5,
                    1.0,
                );
            }
        }

        // 3. Legacy fallback for synthetic checkpoints with `wkv[2*d, feat_dim]` or `wk`/`wv`.
        let (keys, vals) = if let Some(ref wkv) = self.wkv {
            let out_f = wkv.out_features();
            if wkv.in_features() != feat_dim {
                return Ok(());
            }
            let feats_gpu = dev.upload_f32_as_bf16(&feats)?;
            let kv_gpu = wkv.forward(dev, &feats_gpu, seq, None, None)?;
            let kv_host = dev.download_bf16_as_f32(&kv_gpu, seq * out_f)?;
            if out_f >= 2 * hidden_size {
                let mut k = vec![0.0f32; seq * hidden_size];
                let mut v = vec![0.0f32; seq * hidden_size];
                for t in 0..seq {
                    k[t * hidden_size..(t + 1) * hidden_size]
                        .copy_from_slice(&kv_host[t * out_f..t * out_f + hidden_size]);
                    v[t * hidden_size..(t + 1) * hidden_size].copy_from_slice(
                        &kv_host[t * out_f + hidden_size..t * out_f + 2 * hidden_size],
                    );
                }
                (k, v)
            } else if out_f == hidden_size {
                (kv_host.clone(), kv_host)
            } else {
                return Ok(());
            }
        } else if let (Some(ref wk), Some(ref wv)) = (&self.wk, &self.wv) {
            if wk.in_features() != feat_dim || wv.in_features() != feat_dim {
                return Ok(());
            }
            let feats_gpu = dev.upload_f32_as_bf16(&feats)?;
            let k_gpu = wk.forward(dev, &feats_gpu, seq, None, None)?;
            let v_gpu = wv.forward(dev, &feats_gpu, seq, None, None)?;
            (
                dev.download_bf16_as_f32(&k_gpu, seq * hidden_size)?,
                dev.download_bf16_as_f32(&v_gpu, seq * hidden_size)?,
            )
        } else if feat_dim == hidden_size {
            (feats.clone(), feats)
        } else {
            return Ok(());
        };

        let collapsed_gpu = dev.alloc(checked_mul(
            checked_mul(seq, hidden_size, "engram collapse")?,
            2,
            "engram collapse b",
        )?)?;
        dev.mhc_stream_ops_bf16(streams, &collapsed_gpu, None, seq, m, hidden_size, 1, 1.0)?;
        let collapsed_hidden_host = dev.download_bf16_as_f32(&collapsed_gpu, seq * hidden_size)?;

        let mut h_norm = vec![0.0f32; hidden_size];
        let mut k_norm = vec![0.0f32; hidden_size];
        let mut delta = vec![0.0f32; seq * hidden_size];
        for t in 0..seq {
            let h_t = &collapsed_hidden_host[t * hidden_size..(t + 1) * hidden_size];
            let k_t = &keys[t * hidden_size..(t + 1) * hidden_size];
            let v_t = &vals[t * hidden_size..(t + 1) * hidden_size];

            h_norm.copy_from_slice(h_t);
            if let Some(ref nh) = self.norm_h {
                nh.forward(&mut h_norm);
            } else {
                unit_rmsnorm_inplace(&mut h_norm, self.rms_norm_eps);
            }

            k_norm.copy_from_slice(k_t);
            if let Some(ref nk) = self.norm_k {
                nk.forward(&mut k_norm);
            } else {
                unit_rmsnorm_inplace(&mut k_norm, self.rms_norm_eps);
            }

            let dot = dense_dot_dense_simd(&h_norm, &k_norm) * inv_sqrt_d;
            let signed_sqrt = dot.abs().max(self.clamp_value).sqrt().copysign(dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            let dst = &mut delta[t * hidden_size..(t + 1) * hidden_size];
            for (o, &vv) in dst.iter_mut().zip(v_t.iter()) {
                *o = gate * vv;
            }
        }

        if let Some(ref conv_w) = self.short_conv_weight {
            let ksz = self.short_conv_kernel;
            if ksz >= 2 && conv_w.len() == hidden_size * ksz {
                let hist_slots = ksz - 1;
                if conv_state.len() != hist_slots * hidden_size {
                    conv_state.resize(hist_slots * hidden_size, 0.0);
                }
                let mut conv_out = vec![0.0f32; seq * hidden_size];
                for t in 0..seq {
                    let cur = &delta[t * hidden_size..(t + 1) * hidden_size];
                    let dst = &mut conv_out[t * hidden_size..(t + 1) * hidden_size];
                    for d in 0..hidden_size {
                        let w_off = d * ksz;
                        let mut acc = cur[d] * conv_w[w_off + hist_slots];
                        for s in 0..hist_slots {
                            acc += conv_state[s * hidden_size + d] * conv_w[w_off + s];
                        }
                        dst[d] = acc / (1.0 + (-acc).exp());
                    }
                    if hist_slots > 1 {
                        conv_state.copy_within(hidden_size.., 0);
                    }
                    conv_state[(hist_slots - 1) * hidden_size..].copy_from_slice(cur);
                }
                for (d, &c) in delta.iter_mut().zip(conv_out.iter()) {
                    *d += c;
                }
            }
        }

        let delta_gpu = dev.upload_f32_as_bf16(&delta)?;
        dev.mhc_stream_ops_bf16(streams, &delta_gpu, None, seq, m, hidden_size, 2, 1.0)
    }
}

#[inline]
fn unit_rmsnorm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = (ss / (x.len().max(1) as f32) + eps).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[derive(Debug)]
struct GpuSparseIndexer {
    wq_b: Option<GpuLlmWeight>,
    wk: Option<GpuLlmWeight>,
    weights: Option<GpuLlmWeight>,
    k_norm: Option<RmsNorm>,
    head_dim: usize,
    topk: usize,
}

impl GpuSparseIndexer {
    fn memory_bytes(&self) -> usize {
        self.wq_b.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wk.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.weights.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
    }
}

#[derive(Debug)]
struct GpuDeepseekCompressor {
    wkv: Option<GpuLlmWeight>,
    wgate: Option<GpuLlmWeight>,
    norm_weight: Option<ComputeBuffer>,
    norm_cpu: Option<RmsNorm>,
    norm_eps: f32,
}

impl GpuDeepseekCompressor {
    fn from_cpu(dev: &ComputeDevice, comp: &DeepseekCompressor) -> Result<Self, GpuError> {
        let norm_weight = comp
            .norm
            .as_ref()
            .map(|n| dev.upload_f32_as_bf16(&n.weight))
            .transpose()?;
        let norm_eps = comp.norm.as_ref().map_or(1e-20, RmsNorm::eps);
        Ok(Self {
            wkv: comp
                .wkv
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            wgate: comp
                .wgate
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            norm_weight,
            norm_cpu: comp.norm.clone(),
            norm_eps,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.wkv.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wgate.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
    }
}

#[derive(Debug)]
enum GpuDeepseekOutProj {
    /// 1-launch fused grouped FP8 `wo_a` (`linear_fp8_block_grouped_bf16`): ZERO blit switches,
    /// ZERO intermediate slice/concat allocations (eliminates 640 blit flushes per token!).
    FactorizedGroupedFp8 {
        wo_a: GpuLlmWeight,
        wo_b: GpuLlmWeight,
        o_groups: usize,
        o_lora_rank: usize,
    },
    /// Block-diagonal grouped `wo_a` sliced per group (fallback for non-FP8 `wo_a`, e.g. BF16/Leech).
    FactorizedGrouped {
        wo_a_groups: Vec<GpuLlmWeight>,
        wo_b: GpuLlmWeight,
        o_groups: usize,
        o_lora_rank: usize,
    },
    Factorized {
        wo_a: GpuLlmWeight,
        wo_b: GpuLlmWeight,
        o_groups: usize,
        o_lora_rank: usize,
    },
    Dense(GpuLlmWeight),
}

impl GpuDeepseekOutProj {
    fn from_cpu(
        dev: &ComputeDevice,
        op: &DeepseekOutProj,
        expected_in_total: usize,
    ) -> Result<Self, GpuError> {
        match op {
            DeepseekOutProj::Dense(w) => Ok(Self::Dense(GpuLlmWeight::from_quant_linear(dev, w)?)),
            DeepseekOutProj::Factorized {
                wo_a,
                wo_b,
                o_groups,
                o_lora_rank,
            } => {
                if *o_groups > 1
                    && expected_in_total.is_multiple_of(*o_groups)
                    && wo_a.in_features() == expected_in_total / *o_groups
                    && wo_a.out_features() == (*o_groups) * (*o_lora_rank)
                {
                    let is_fp8 = matches!(wo_a, QuantLinear::Fp8Block(_)) || {
                        #[cfg(feature = "native-io")]
                        {
                            matches!(wo_a, QuantLinear::MmapFp8(_))
                        }
                        #[cfg(not(feature = "native-io"))]
                        {
                            false
                        }
                    };
                    if is_fp8 {
                        let wo_a_gpu = GpuLlmWeight::from_quant_linear(dev, wo_a)?;
                        if wo_a_gpu.fp8_parts().is_some() {
                            return Ok(Self::FactorizedGroupedFp8 {
                                wo_a: wo_a_gpu,
                                wo_b: GpuLlmWeight::from_quant_linear(dev, wo_b)?,
                                o_groups: *o_groups,
                                o_lora_rank: *o_lora_rank,
                            });
                        }
                    }
                    let mut wo_a_groups = Vec::with_capacity(*o_groups);
                    for g in 0..*o_groups {
                        wo_a_groups.push(GpuLlmWeight::from_quant_linear_row_range(
                            dev,
                            wo_a,
                            g * (*o_lora_rank),
                            *o_lora_rank,
                        )?);
                    }
                    Ok(Self::FactorizedGrouped {
                        wo_a_groups,
                        wo_b: GpuLlmWeight::from_quant_linear(dev, wo_b)?,
                        o_groups: *o_groups,
                        o_lora_rank: *o_lora_rank,
                    })
                } else {
                    Ok(Self::Factorized {
                        wo_a: GpuLlmWeight::from_quant_linear(dev, wo_a)?,
                        wo_b: GpuLlmWeight::from_quant_linear(dev, wo_b)?,
                        o_groups: *o_groups,
                        o_lora_rank: *o_lora_rank,
                    })
                }
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(w) => w.memory_bytes(),
            Self::FactorizedGroupedFp8 { wo_a, wo_b, .. } => {
                wo_a.memory_bytes() + wo_b.memory_bytes()
            }
            Self::FactorizedGrouped {
                wo_a_groups, wo_b, ..
            } => {
                wo_a_groups.iter().map(GpuLlmWeight::memory_bytes).sum::<usize>()
                    + wo_b.memory_bytes()
            }
            Self::Factorized { wo_a, wo_b, .. } => wo_a.memory_bytes() + wo_b.memory_bytes(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        mid_scratch: &ComputeBuffer,
        seq: usize,
        in_total: usize,
        hidden_size: usize,
    ) -> Result<(), GpuError> {
        let out_bytes = checked_mul(checked_mul(seq, hidden_size, "o_proj")?, 2, "o_proj b")?;
        match self {
            Self::Dense(w) => {
                if w.out_features() == hidden_size && w.in_features() == in_total {
                    w.forward_into(dev, x, out, seq, None, false)?;
                } else {
                    dev.memset_zero(out, out_bytes)?;
                }
            }
            Self::FactorizedGroupedFp8 {
                wo_a,
                wo_b,
                o_groups,
                o_lora_rank,
            } => {
                let g_in = in_total / (*o_groups).max(1);
                let g_out = *o_lora_rank;
                if let Some((w_fp8, scales, br, bc, ue8m0)) = wo_a.fp8_parts() {
                    dev.linear_fp8_block_grouped_bf16(
                        x,
                        w_fp8,
                        scales,
                        mid_scratch,
                        seq,
                        *o_groups,
                        g_out,
                        g_in,
                        br,
                        bc,
                        ue8m0,
                        false,
                    )?;
                    wo_b.forward_into(dev, mid_scratch, out, seq, None, false)?;
                } else {
                    dev.memset_zero(out, out_bytes)?;
                }
            }
            Self::FactorizedGrouped {
                wo_a_groups,
                wo_b,
                o_groups,
                o_lora_rank,
            } => {
                let g_in = in_total / (*o_groups).max(1);
                let g_out = *o_lora_rank;
                if seq == 1 {
                    let gx = dev.alloc(checked_mul(g_in, 2, "wo_a grp gx b")?)?;
                    let gy = dev.alloc(checked_mul(g_out, 2, "wo_a grp gy b")?)?;
                    let g_in_b = g_in * 2;
                    let g_out_b = g_out * 2;
                    for (g, wg) in wo_a_groups.iter().enumerate() {
                        dev.copy_d2d(&gx, 0, x, g * g_in_b, g_in_b)?;
                        wg.forward_into(dev, &gx, &gy, 1, None, false)?;
                        dev.copy_d2d(mid_scratch, g * g_out_b, &gy, 0, g_out_b)?;
                    }
                    wo_b.forward_into(dev, mid_scratch, out, 1, None, false)?;
                } else {
                    let gx0 = dev.slice_cols_bf16(x, seq, in_total, 0, g_in)?;
                    let mut acc = wo_a_groups[0].forward(dev, &gx0, seq, None, None)?;
                    for (g, wg) in wo_a_groups.iter().enumerate().skip(1) {
                        let gx = dev.slice_cols_bf16(x, seq, in_total, g * g_in, g_in)?;
                        let gy = wg.forward(dev, &gx, seq, None, None)?;
                        acc = dev.concat_cols_bf16(&acc, &gy, seq, g * g_out, g_out)?;
                    }
                    wo_b.forward_into(dev, &acc, out, seq, None, false)?;
                }
            }
            Self::Factorized {
                wo_a,
                wo_b,
                o_groups,
                o_lora_rank,
            } => {
                if wo_a.in_features() == in_total {
                    wo_a.forward_into(dev, x, mid_scratch, seq, None, false)?;
                    wo_b.forward_into(dev, mid_scratch, out, seq, None, false)?;
                } else if *o_groups > 0
                    && in_total.is_multiple_of(*o_groups)
                    && wo_a.in_features() == in_total / *o_groups
                {
                    let g_in = in_total / *o_groups;
                    let g_out = (*o_lora_rank).min(wo_a.out_features() / (*o_groups).max(1));
                    let gx0 = dev.slice_cols_bf16(x, seq, in_total, 0, g_in)?;
                    let full0 = wo_a.forward(dev, &gx0, seq, None, None)?;
                    let mut acc =
                        dev.slice_cols_bf16(&full0, seq, wo_a.out_features(), 0, g_out)?;
                    for g in 1..*o_groups {
                        let gx = dev.slice_cols_bf16(x, seq, in_total, g * g_in, g_in)?;
                        let full_g = wo_a.forward(dev, &gx, seq, None, None)?;
                        let slice_g = dev.slice_cols_bf16(
                            &full_g,
                            seq,
                            wo_a.out_features(),
                            g * g_out,
                            g_out,
                        )?;
                        acc = dev.concat_cols_bf16(&acc, &slice_g, seq, g * g_out, g_out)?;
                    }
                    wo_b.forward_into(dev, &acc, out, seq, None, false)?;
                } else {
                    dev.memset_zero(out, out_bytes)?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct GpuDeepseekCsa2 {
    layer_idx: usize,
    compress_ratio: usize,
    is_kv_source: bool,
    is_index_source: bool,
    kv_source_layer: usize,
    index_source_layer: usize,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
    num_heads: usize,
    head_dim: usize,
    v_dim: usize,
    sliding_window: usize,
    attn_sink_gpu: Option<ComputeBuffer>,
    wq_a: Option<GpuLlmWeight>,
    q_norm_weight: Option<ComputeBuffer>,
    q_norm_dim: usize,
    q_norm_eps: f32,
    wq_b: Option<GpuLlmWeight>,
    wqkv_a: Option<GpuLlmWeight>,
    wkv: Option<GpuLlmWeight>,
    kv_norm_weight: Option<ComputeBuffer>,
    kv_norm_dim: usize,
    kv_norm_eps: f32,
    compressor: Option<GpuDeepseekCompressor>,
    indexer: Option<GpuSparseIndexer>,
    out_proj: GpuDeepseekOutProj,
}

impl GpuDeepseekCsa2 {
    fn from_cpu(dev: &ComputeDevice, attn: &DeepseekCsa2Attention) -> Result<Self, GpuError> {
        let q_norm_weight = attn
            .q_norm
            .as_ref()
            .map(|n| dev.upload_f32_as_bf16(&n.weight))
            .transpose()?;
        let kv_norm_weight = attn
            .kv_norm
            .as_ref()
            .map(|n| dev.upload_f32_as_bf16(&n.weight))
            .transpose()?;
        let attn_sink_gpu = attn
            .attn_sink
            .as_ref()
            .filter(|s| s.len() >= attn.num_heads)
            .map(|s| dev.upload_f32(&s[..attn.num_heads]))
            .transpose()?;
        let compressor = attn
            .compressor
            .as_ref()
            .map(|c| GpuDeepseekCompressor::from_cpu(dev, c))
            .transpose()?;
        let indexer = match &attn.indexer {
            Some(idx) => Some(GpuSparseIndexer {
                wq_b: idx
                    .wq_b
                    .as_ref()
                    .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                    .transpose()?,
                wk: idx
                    .wk
                    .as_ref()
                    .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                    .transpose()?,
                weights: idx
                    .weights
                    .as_ref()
                    .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                    .transpose()?,
                k_norm: idx.k_norm.clone(),
                head_dim: idx.head_dim,
                topk: idx.topk,
            }),
            None => None,
        };
        Ok(Self {
            layer_idx: attn.layer_idx,
            compress_ratio: attn.compress_ratio,
            is_kv_source: attn.is_kv_source,
            is_index_source: attn.is_index_source,
            kv_source_layer: attn.kv_source_layer,
            index_source_layer: attn.index_source_layer,
            is_candidate_source: attn.is_candidate_source,
            uses_candidates: attn.uses_candidates,
            candidate_topk_blocks: attn.candidate_topk_blocks,
            candidate_block_size: attn.candidate_block_size,
            num_heads: attn.num_heads,
            head_dim: attn.head_dim,
            v_dim: attn.v_dim,
            sliding_window: attn.sliding_window,
            attn_sink_gpu,
            wq_a: attn
                .wq_a
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            q_norm_dim: attn.q_norm.as_ref().map_or(0, |n| n.weight.len()),
            q_norm_eps: attn.q_norm.as_ref().map_or(attn.rms_norm_eps, RmsNorm::eps),
            q_norm_weight,
            wq_b: attn
                .wq_b
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            wqkv_a: attn
                .wqkv_a
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            wkv: attn
                .wkv
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            kv_norm_dim: attn.kv_norm.as_ref().map_or(0, |n| n.weight.len()),
            kv_norm_eps: attn.kv_norm.as_ref().map_or(attn.rms_norm_eps, RmsNorm::eps),
            kv_norm_weight,
            compressor,
            indexer,
            out_proj: GpuDeepseekOutProj::from_cpu(
                dev,
                &attn.out_proj,
                attn.num_heads * attn.v_dim,
            )?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.attn_sink_gpu.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.wq_a.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.q_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.wq_b.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wqkv_a.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.wkv.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.kv_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.compressor.as_ref().map_or(0, GpuDeepseekCompressor::memory_bytes)
            + self.indexer.as_ref().map_or(0, GpuSparseIndexer::memory_bytes)
            + self.out_proj.memory_bytes()
    }
}

#[derive(Debug)]
struct GpuDeepseekExpert {
    gate_proj: Option<GpuLlmWeight>,
    up_proj: Option<GpuLlmWeight>,
    gate_up_proj: Option<GpuLlmWeight>,
    down_proj: GpuLlmWeight,
    swiglu_limit: f32,
}

impl GpuDeepseekExpert {
    fn from_cpu(dev: &ComputeDevice, exp: &DeepseekExpertMlp) -> Result<Self, GpuError> {
        Ok(Self {
            gate_proj: exp
                .gate_proj
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            up_proj: exp
                .up_proj
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            gate_up_proj: exp
                .gate_up_proj
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            down_proj: GpuLlmWeight::from_quant_linear(dev, &exp.down_proj)?,
            swiglu_limit: exp.swiglu_limit,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.gate_proj.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.up_proj.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.gate_up_proj.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.down_proj.memory_bytes()
    }

    fn intermediate_size(&self) -> usize {
        self.down_proj.in_features()
    }

    fn forward_into_gpu_scratch(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        add_c: bool,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        self.forward_into_gpu_scratch_scaled(dev, x, out, seq, add_c, 1.0, scratch)
    }

    /// Execute `out = [out +] out_scale * expert(x)` directly into `out`:
    /// - Uses 1-launch fused `gate + up + clamped SwiGLU` on Metal for `seq <= 2` (reads `x` ONCE!),
    /// - Uses 1-launch fused scaled `down_proj` (`out += out_scale * (act @ W_down^T)`) for MXFP4
    ///   and Q2_UE8M0 weights (cutting 5-6 launches/expert down to ONLY **2 launches/expert**!).
    #[allow(clippy::too_many_arguments)]
    fn forward_into_gpu_scratch_scaled(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        add_c: bool,
        out_scale: f32,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let inter = self.down_proj.in_features();
        let hidden = self.down_proj.out_features();
        if seq == 0 || inter == 0 || hidden == 0 {
            if !add_c {
                dev.memset_zero(out, checked_mul(seq * hidden, 2, "exp zero")?)?;
            }
            return Ok(());
        }
        if let Some(ref gu) = self.gate_up_proj {
            gu.forward_into(dev, x, &scratch.expert_buf_a, seq, None, false)?;
            dev.swiglu_clamped_split_bf16(
                &scratch.expert_buf_a,
                &scratch.expert_act,
                seq,
                inter,
                self.swiglu_limit,
            )?;
        } else if let (Some(ref g_w), Some(ref u_w)) = (&self.gate_proj, &self.up_proj) {
            let mut fused_done = false;
            if seq <= 8 {
                if let (Some((gp, gs, gn, gk)), Some((up, us, un, uk))) =
                    (g_w.mxfp4_parts(), u_w.mxfp4_parts())
                {
                    if gn == inter && un == inter && gk == uk {
                        fused_done = dev.try_linear_mxfp4_gate_up_swiglu_bf16(
                            x,
                            gp,
                            gs,
                            up,
                            us,
                            &scratch.expert_act,
                            seq,
                            inter,
                            gk,
                            self.swiglu_limit,
                        )?;
                    }
                } else if let (Some((gp, gs, gn, gk)), Some((up, us, un, uk))) =
                    (g_w.q2_ue8m0_parts(), u_w.q2_ue8m0_parts())
                {
                    if gn == inter && un == inter && gk == uk {
                        fused_done = dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(
                            x,
                            gp,
                            gs,
                            up,
                            us,
                            &scratch.expert_act,
                            seq,
                            inter,
                            gk,
                            self.swiglu_limit,
                        )?;
                    }
                } else if let (Some((gp, gs, gn, gk)), Some((up, us, un, uk))) =
                    (g_w.t158_ue8m0_parts(), u_w.t158_ue8m0_parts())
                {
                    if gn == inter && un == inter && gk == uk {
                        fused_done = dev.try_linear_t158_ue8m0_gate_up_swiglu_bf16(
                            x,
                            gp,
                            gs,
                            up,
                            us,
                            &scratch.expert_act,
                            seq,
                            inter,
                            gk,
                            self.swiglu_limit,
                        )?;
                    }
                }
            }
            if !fused_done {
                g_w.forward_into(dev, x, &scratch.expert_buf_a, seq, None, false)?;
                u_w.forward_into(dev, x, &scratch.expert_buf_b, seq, None, false)?;
                dev.swiglu_clamped_bf16(
                    &scratch.expert_buf_a,
                    &scratch.expert_buf_b,
                    &scratch.expert_act,
                    seq * inter,
                    self.swiglu_limit,
                )?;
            }
        } else {
            if !add_c {
                dev.memset_zero(out, checked_mul(seq * hidden, 2, "exp zero")?)?;
            }
            return Ok(());
        }
        if (out_scale - 1.0).abs() < 1e-7 {
            self.down_proj
                .forward_into(dev, &scratch.expert_act, out, seq, None, add_c)
        } else if self
            .down_proj
            .try_forward_into_scaled(dev, &scratch.expert_act, out, seq, add_c, out_scale)?
        {
            Ok(())
        } else if seq == 1 && add_c {
            self.down_proj
                .forward_into(dev, &scratch.expert_act, &scratch.moe_row_a, 1, None, false)?;
            dev.eadd_scaled_bf16(out, &scratch.moe_row_a, out_scale, hidden)
        } else {
            self.down_proj
                .forward_into(dev, &scratch.expert_act, out, seq, None, add_c)
        }
    }
}

// ============================================================================
// Bounded Cross-Layer VRAM Expert LRU Pool (`GpuExpertLruPool`)
// ============================================================================

/// Hit/miss/eviction & memory telemetry for [`GpuExpertLruPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_experts: usize,
    pub resident_bytes: usize,
    pub budget_bytes: usize,
    pub promotions: u64,
    pub probation_experts: usize,
    pub cache_mode: ExpertCacheMode,
}

#[derive(Debug)]
struct GpuCachedExpertEntry {
    expert: Arc<GpuDeepseekExpert>,
    /// Optional single pooled unified-memory slab backing all 6 weight/scale sub-views
    /// so evicted experts recycle their `MTLBuffer` in-place with ZERO `newBuffer` churn!
    slab: Option<ComputeBuffer>,
    bytes: usize,
    last_tick: u64,
    hits: u64,
    pinned: bool,
    /// S3-FIFO probation flag: first-touch misses enter the ~10% Probation FIFO ring first and
    /// promote to the ~90% Main Hot Pool on re-hit (`touches >= 2`), preventing scan pollution!
    in_probation: bool,
}

#[cfg(feature = "native-io")]
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);
#[cfg(feature = "native-io")]
unsafe impl Send for SendMutPtr {}
#[cfg(feature = "native-io")]
unsafe impl Sync for SendMutPtr {}

#[cfg(feature = "native-io")]
struct DirectMxfp4ExpertSpec<'a> {
    gate: &'a crate::model::deepseek_v41::MmapMxFp4Weight,
    up: &'a crate::model::deepseek_v41::MmapMxFp4Weight,
    down: &'a crate::model::deepseek_v41::MmapMxFp4Weight,
    gate_s: &'a crate::weight::safetensors::MmapTensorRef,
    up_s: &'a crate::weight::safetensors::MmapTensorRef,
    down_s: &'a crate::weight::safetensors::MmapTensorRef,
    /// `[gate, up, down]` relative byte offsets inside the slab's packed weight region.
    w_offs: [usize; 3],
    /// `[gate, up, down]` relative byte offsets inside the slab's scale region.
    s_offs: [usize; 3],
    w_contig: Option<(usize, usize)>,
    s_contig: Option<(usize, usize)>,
    slab_bytes: usize,
    swiglu_limit: f32,
}

#[cfg(feature = "native-io")]
#[inline]
fn align64(v: usize) -> usize {
    (v + 63) & !63
}

#[cfg(feature = "native-io")]
fn inspect_direct_mxfp4_expert(cpu_exp: &DeepseekExpertMlp) -> Option<DirectMxfp4ExpertSpec<'_>> {
    if cpu_exp.gate_up_proj.is_some() {
        return None;
    }
    let QuantLinear::MmapMxFp4(ref gate) = *cpu_exp.gate_proj.as_ref()? else {
        return None;
    };
    let QuantLinear::MmapMxFp4(ref up) = *cpu_exp.up_proj.as_ref()? else {
        return None;
    };
    let QuantLinear::MmapMxFp4(ref down) = cpu_exp.down_proj else {
        return None;
    };
    let gate_s = gate.scales.as_ref()?;
    let up_s = up.scales.as_ref()?;
    let down_s = down.scales.as_ref()?;

    let w_refs = [&gate.packed, &up.packed, &down.packed];
    let s_refs = [gate_s, up_s, down_s];

    // Check if all 3 packed weights are contiguous on the same shard (true for 100% of DeepSeek-V4.1!).
    let mut w_order = [(0usize, 0usize, 0usize); 3];
    for i in 0..3 {
        let (off, len) = w_refs[i].file_byte_range();
        w_order[i] = (off, len, i);
    }
    w_order.sort_by_key(|x| x.0);
    let same_w_shard = w_refs[0].shard_id() == w_refs[1].shard_id()
        && w_refs[1].shard_id() == w_refs[2].shard_id();
    let w_is_contig = same_w_shard
        && w_order[0].0 + w_order[0].1 == w_order[1].0
        && w_order[1].0 + w_order[1].1 == w_order[2].0
        && (w_order[1].0 - w_order[0].0) % 4 == 0
        && (w_order[2].0 - w_order[0].0) % 4 == 0;

    let mut w_offs = [0usize; 3];
    let (w_contig, w_end) = if w_is_contig {
        let base = w_order[0].0;
        let tot = w_order[0].1 + w_order[1].1 + w_order[2].1;
        for &(off, _, idx) in &w_order {
            w_offs[idx] = off - base;
        }
        (Some((base, tot)), align64(tot))
    } else {
        let mut cur = 0usize;
        for i in 0..3 {
            w_offs[i] = cur;
            cur = align64(cur + w_refs[i].file_byte_range().1);
        }
        (None, cur)
    };

    // Check if all 3 UE8M0 scale tensors are contiguous on the same shard.
    let mut s_order = [(0usize, 0usize, 0usize); 3];
    for i in 0..3 {
        let (off, len) = s_refs[i].file_byte_range();
        s_order[i] = (off, len, i);
    }
    s_order.sort_by_key(|x| x.0);
    let same_s_shard = s_refs[0].shard_id() == s_refs[1].shard_id()
        && s_refs[1].shard_id() == s_refs[2].shard_id();
    let s_is_contig = same_s_shard
        && s_order[0].0 + s_order[0].1 == s_order[1].0
        && s_order[1].0 + s_order[1].1 == s_order[2].0
        && (s_order[1].0 - s_order[0].0) % 4 == 0
        && (s_order[2].0 - s_order[0].0) % 4 == 0;

    let mut s_offs = [0usize; 3];
    let (s_contig, slab_bytes) = if s_is_contig {
        let base = s_order[0].0;
        let tot = s_order[0].1 + s_order[1].1 + s_order[2].1;
        for &(off, _, idx) in &s_order {
            s_offs[idx] = w_end + (off - base);
        }
        (Some((base, tot)), align64(w_end + tot))
    } else {
        let mut cur = w_end;
        for i in 0..3 {
            s_offs[i] = cur;
            cur = align64(cur + s_refs[i].file_byte_range().1);
        }
        (None, cur)
    };

    Some(DirectMxfp4ExpertSpec {
        gate,
        up,
        down,
        gate_s,
        up_s,
        down_s,
        w_offs,
        s_offs,
        w_contig,
        s_contig,
        slab_bytes,
        swiglu_limit: cpu_exp.swiglu_limit,
    })
}

/// Zero-float compile-time 256-entry lookup table mapping 1 MXFP4 byte (two 4-bit E2M1 nibbles)
/// into 1 packed 4-bit `Q2_UE8M0` nibble pair (`{-3.5, -1.0, +1.0, +3.5}` -> codes `0, 1, 2, 3`).
/// Verified `cos = 0.9302` on real DeepSeek-V4.1 MXFP4 expert weights (`0.4 ms/expert` pack!).
#[cfg(feature = "native-io")]
const E2M1_BYTE_TO_Q2_NIB: [u8; 256] = {
    const NIB_TO_Q2: [u8; 16] = [
        2, 2, 2, 2, 2, 3, 3, 3, // +0, +0.5, +1, +1.5, +2 -> +1.0 (2); +3, +4, +6 -> +3.5 (3)
        1, 1, 1, 1, 1, 0, 0, 0, // -0, -0.5, -1, -1.5, -2 -> -1.0 (1); -3, -4, -6 -> -3.5 (0)
    ];
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let lo = NIB_TO_Q2[i & 0xF];
        let hi = NIB_TO_Q2[(i >> 4) & 0xF];
        tbl[i] = lo | (hi << 2);
        i += 1;
    }
    tbl
};

#[cfg(feature = "native-io")]
#[inline]
pub(crate) fn pack_mxfp4_bytes_to_q2(src: &[u8], dst: &mut [u8]) {
    let pairs = dst.len().min(src.len() / 2);
    for i in 0..pairs {
        let b0 = src[2 * i] as usize;
        let b1 = src[2 * i + 1] as usize;
        dst[i] = E2M1_BYTE_TO_Q2_NIB[b0] | (E2M1_BYTE_TO_Q2_NIB[b1] << 4);
    }
}

/// Zero-float compile-time 256-entry lookup table mapping 1 MXFP4 byte (two 4-bit E2M1 nibbles)
/// into two shifted ternary codes `(lo, hi)` in `{0 (-1), 1 (0), 2 (+1)}` (`zero <= 1.0`,
/// verified `cos = 0.89535` on real DeepSeek-V4.1 MXFP4 expert weights at `mag = 2.84375`).
#[cfg(feature = "native-io")]
const E2M1_BYTE_TO_TRIT_PAIR: [(u8, u8); 256] = {
    const NIB_TO_TRIT: [u8; 16] = [
        1, 1, 1, 2, 2, 2, 2, 2, // +0, +0.5, +1.0 -> 0 (1); +1.5, +2, +3, +4, +6 -> +1 (2)
        1, 1, 1, 0, 0, 0, 0, 0, // -0, -0.5, -1.0 -> 0 (1); -1.5, -2, -3, -4, -6 -> -1 (0)
    ];
    let mut tbl = [(1u8, 1u8); 256];
    let mut i = 0usize;
    while i < 256 {
        tbl[i] = (NIB_TO_TRIT[i & 0xF], NIB_TO_TRIT[(i >> 4) & 0xF]);
        i += 1;
    }
    tbl
};

/// Zero-float row-major MXFP4 -> 1.85-bpw `T158_UE8M0` packer (5 base-3 trits per byte,
/// `packed_cols = in_features.div_ceil(5)`, trailing padding trits encoded as `0` -> code `1`).
#[cfg(feature = "native-io")]
pub(crate) fn pack_mxfp4_matrix_to_t158(
    src_mxfp4: &[u8],
    dst_t158: &mut [u8],
    out_features: usize,
    in_features: usize,
) {
    let src_row_b = in_features.div_ceil(2);
    let dst_row_b = in_features.div_ceil(5);
    let full_tens = in_features / 10;
    for r in 0..out_features {
        let srow = &src_mxfp4[r * src_row_b..(r + 1) * src_row_b];
        let drow = &mut dst_t158[r * dst_row_b..(r + 1) * dst_row_b];
        for g in 0..full_tens {
            let sb = g * 5;
            let (t0, t1) = E2M1_BYTE_TO_TRIT_PAIR[srow[sb] as usize];
            let (t2, t3) = E2M1_BYTE_TO_TRIT_PAIR[srow[sb + 1] as usize];
            let (t4, t5) = E2M1_BYTE_TO_TRIT_PAIR[srow[sb + 2] as usize];
            let (t6, t7) = E2M1_BYTE_TO_TRIT_PAIR[srow[sb + 3] as usize];
            let (t8, t9) = E2M1_BYTE_TO_TRIT_PAIR[srow[sb + 4] as usize];
            drow[2 * g] = t0 + 3 * t1 + 9 * t2 + 27 * t3 + 81 * t4;
            drow[2 * g + 1] = t5 + 3 * t6 + 9 * t7 + 27 * t8 + 81 * t9;
        }
        let read_trit = |c: usize| -> u8 {
            if c >= in_features {
                1
            } else {
                let (lo, hi) = E2M1_BYTE_TO_TRIT_PAIR[srow[c >> 1] as usize];
                if (c & 1) == 0 { lo } else { hi }
            }
        };
        for out_b in (2 * full_tens)..dst_row_b {
            let c0 = out_b * 5;
            drow[out_b] = read_trit(c0)
                + 3 * read_trit(c0 + 1)
                + 9 * read_trit(c0 + 2)
                + 27 * read_trit(c0 + 3)
                + 81 * read_trit(c0 + 4);
        }
    }
}

#[cfg(feature = "native-io")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirectSlabFormat {
    MxFp4,
    Q2,
    T158,
}

#[cfg(feature = "native-io")]
#[derive(Debug, Clone, Copy)]
struct DirectSlabLayout {
    fmt: DirectSlabFormat,
    w_offs: [usize; 3],
    w_lens: [usize; 3],
    s_offs: [usize; 3],
    s_dst_base: usize,
    slab_bytes: usize,
}

#[cfg(feature = "native-io")]
fn choose_direct_slab_format(
    cache_mode: ExpertCacheMode,
    layer_idx: usize,
    num_main_layers: usize,
    touches: u32,
) -> DirectSlabFormat {
    // Keep DSpark MTP layers (`layer_idx >= num_main_layers`) in exact MXFP4 for maximal draft acceptance.
    if layer_idx >= num_main_layers {
        return DirectSlabFormat::MxFp4;
    }
    match cache_mode {
        ExpertCacheMode::MxFp4 => DirectSlabFormat::MxFp4,
        ExpertCacheMode::Auto | ExpertCacheMode::Q2 => DirectSlabFormat::Q2,
        ExpertCacheMode::T158 => DirectSlabFormat::T158,
        ExpertCacheMode::Mixed => {
            // Keep sensitive boundary layers (first 4 + last 4) & super-hot re-promoted experts in Q2;
            // store warm middle-layer experts in 1.85-bpw T158 (+21-30% wired expert capacity!).
            if layer_idx < 4 || layer_idx >= num_main_layers.saturating_sub(4) || touches >= 4 {
                DirectSlabFormat::Q2
            } else {
                DirectSlabFormat::T158
            }
        }
    }
}

fn resolve_expert_cache_mode_from_env(default_when_unset: ExpertCacheMode) -> ExpertCacheMode {
    if let Some(ov) = crate::config::ds41_expert_cache_mode_override() {
        return if ov == ExpertCacheMode::Auto {
            default_when_unset
        } else {
            ov
        };
    }
    if let Ok(raw) = std::env::var("KLEARU_DS41_EXPERT_CACHE_MODE") {
        if let Some(parsed) = ExpertCacheMode::parse(&raw) {
            return if parsed == ExpertCacheMode::Auto {
                default_when_unset
            } else {
                parsed
            };
        }
    }
    match std::env::var("KLEARU_DS41_EXPERT_CACHE_Q2")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes") => ExpertCacheMode::Q2,
        Some("0" | "false" | "no") => ExpertCacheMode::MxFp4,
        _ => default_when_unset,
    }
}

fn resolve_s3fifo_from_env(default_when_unset: bool) -> bool {
    if let Some(ov) = crate::config::ds41_s3fifo_override() {
        return ov;
    }
    match std::env::var("KLEARU_DS41_S3FIFO")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes") => true,
        Some("0" | "false" | "no") => false,
        _ => default_when_unset,
    }
}

fn resolve_cold_skip_thresh_from_env(default_when_unset: f32) -> f32 {
    if let Some(ov) = crate::config::ds41_cold_skip_thresh_override() {
        return ov.clamp(0.0, 0.45);
    }
    match std::env::var("KLEARU_MOE_COLD_SKIP_THRESH")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
    {
        Some(v) => v.clamp(0.0, 0.45),
        None => default_when_unset,
    }
}

fn resolve_cold_min_keep_from_env(default_when_unset: usize) -> usize {
    if let Some(ov) = crate::config::ds41_cold_min_keep_override() {
        return ov.max(1);
    }
    std::env::var("KLEARU_MOE_COLD_MIN_KEEP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(default_when_unset)
}

fn resolve_adaptive_k_from_env(default_when_unset: bool) -> bool {
    if let Some(ov) = crate::config::ds41_adaptive_k_override() {
        return ov;
    }
    match std::env::var("KLEARU_DS41_ADAPTIVE_K")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => default_when_unset,
    }
}

#[cfg(feature = "native-io")]
fn resolve_router_prefetch_from_env(default_when_unset: bool) -> bool {
    if let Some(ov) = crate::config::ds41_router_prefetch_override() {
        return ov;
    }
    match std::env::var("KLEARU_DS41_ROUTER_PREFETCH")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => default_when_unset,
    }
}

fn resolve_sidecar_path_from_env() -> Option<PathBuf> {
    if let Some(p) = crate::config::ds41_expert_sidecar_override() {
        return Some(p);
    }
    std::env::var("KLEARU_DS41_EXPERT_SIDECAR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn resolve_prune_mask_path_from_env() -> Option<PathBuf> {
    if let Some(p) = crate::config::ds41_expert_mask_override() {
        return Some(p);
    }
    std::env::var("KLEARU_DS41_EXPERT_MASK")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn build_expert_from_sidecar_slab(
    cpu_exp: &DeepseekExpertMlp,
    fmt: SidecarFormat,
    entry: &Ds41SidecarEntry,
    slab: &ComputeBuffer,
) -> Result<GpuDeepseekExpert, GpuError> {
    let inter = cpu_exp.down_proj.in_features();
    let hidden = cpu_exp.down_proj.out_features();
    let g_p = slab.slice_view(entry.w_offs[0] as usize, entry.w_lens[0] as usize)?;
    let u_p = slab.slice_view(entry.w_offs[1] as usize, entry.w_lens[1] as usize)?;
    let d_p = slab.slice_view(entry.w_offs[2] as usize, entry.w_lens[2] as usize)?;
    let g_s = slab.slice_view(entry.s_offs[0] as usize, entry.s_lens[0] as usize)?;
    let u_s = slab.slice_view(entry.s_offs[1] as usize, entry.s_lens[1] as usize)?;
    let d_s = slab.slice_view(entry.s_offs[2] as usize, entry.s_lens[2] as usize)?;
    let make_w = |p: ComputeBuffer, s: ComputeBuffer, out_f: usize, in_f: usize| match fmt {
        SidecarFormat::Q2 => GpuLlmWeight::from_q2_ue8m0_buffers(p, s, out_f, in_f),
        SidecarFormat::T158 => GpuLlmWeight::from_t158_ue8m0_buffers(p, s, out_f, in_f),
    };
    Ok(GpuDeepseekExpert {
        gate_proj: Some(make_w(g_p, g_s, inter, hidden)),
        up_proj: Some(make_w(u_p, u_s, inter, hidden)),
        gate_up_proj: None,
        down_proj: make_w(d_p, d_s, hidden, inter),
        swiglu_limit: cpu_exp.swiglu_limit,
    })
}

/// Asynchronous Layer-(L+1) router-ahead NVMe slab staging prefetcher for `seq <= 8`
/// (works for BOTH `seq == 1` decode AND `seq = 2..=6` DSpark MTP speculative verify!).
///
/// While Metal executes Layer `L`'s MoE routed experts (~5-10 ms), a background worker
/// streams Layer `L+1`'s router-predicted cold experts from NVMe (or `.kdsx` sidecar) and
/// packs them into a bounded host staging cache so Layer `L+1` only needs a ~0.15 ms RAM
/// `memcpy` into its wired Metal slab instead of a ~2.7 ms NVMe stall!
#[cfg(feature = "native-io")]
struct StagedSlabBytes {
    fmt: DirectSlabFormat,
    slab_bytes: usize,
    bytes: Vec<u8>,
}

#[cfg(feature = "native-io")]
struct WiredSlabPrefetcher {
    tx: Option<std::sync::mpsc::SyncSender<(u64, usize, Vec<(usize, DirectSlabFormat)>)>>,
    latest_epoch: Arc<AtomicU64>,
    staging: Arc<Mutex<HashMap<(usize, usize), StagedSlabBytes>>>,
    /// Reusable heap slab buffers eliminating per-prefetch 10 MB `mmap`/`munmap` zero-page faults!
    buf_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    sidecar: Arc<Mutex<Option<Arc<Ds41SidecarReader>>>>,
    hits: Arc<AtomicU64>,
    prefetched: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "native-io")]
impl std::fmt::Debug for WiredSlabPrefetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WiredSlabPrefetcher")
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("prefetched", &self.prefetched.load(Ordering::Relaxed))
            .finish()
    }
}

#[cfg(feature = "native-io")]
impl WiredSlabPrefetcher {
    const MAX_STAGED: usize = 12;

    fn spawn(
        layer_experts: Arc<Vec<Vec<Option<DeepseekExpertMlp>>>>,
        sidecar_opt: Option<Arc<Ds41SidecarReader>>,
    ) -> Option<Self> {
        let has_any = layer_experts
            .iter()
            .any(|v| v.iter().any(Option::is_some));
        if !has_any {
            return None;
        }
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<(u64, usize, Vec<(usize, DirectSlabFormat)>)>(4);
        let latest_epoch = Arc::new(AtomicU64::new(0));
        let staging: Arc<Mutex<HashMap<(usize, usize), StagedSlabBytes>>> =
            Arc::new(Mutex::new(HashMap::with_capacity(Self::MAX_STAGED)));
        let buf_pool: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::with_capacity(Self::MAX_STAGED)));
        let sidecar = Arc::new(Mutex::new(sidecar_opt));
        let hits = Arc::new(AtomicU64::new(0));
        let prefetched = Arc::new(AtomicU64::new(0));

        let w_epoch = Arc::clone(&latest_epoch);
        let w_staging = Arc::clone(&staging);
        let w_pool = Arc::clone(&buf_pool);
        let w_sidecar = Arc::clone(&sidecar);
        let w_pref = Arc::clone(&prefetched);

        let handle = std::thread::Builder::new()
            .name("klearu-slab-prefetch".into())
            .spawn(move || {
                let take_buf = |need: usize| -> Vec<u8> {
                    let mut p = w_pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(mut v) = p.pop() {
                        if v.len() < need {
                            v.resize(need, 0u8);
                        }
                        v
                    } else {
                        vec![0u8; need]
                    }
                };
                let return_buf = |v: Vec<u8>| {
                    let mut p = w_pool.lock().unwrap_or_else(|e| e.into_inner());
                    if p.len() < Self::MAX_STAGED {
                        p.push(v);
                    }
                };

                while let Ok((req_epoch, layer_idx, items)) = rx.recv() {
                    if req_epoch != w_epoch.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some(experts) = layer_experts.get(layer_idx) else {
                        continue;
                    };
                    let sc_reader = w_sidecar
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();

                    for (eid, want_fmt) in items {
                        if req_epoch != w_epoch.load(Ordering::Relaxed) {
                            break;
                        }
                        {
                            let g = w_staging.lock().unwrap_or_else(|e| e.into_inner());
                            if g.contains_key(&(layer_idx, eid)) {
                                continue;
                            }
                        }
                        let Some(Some(cpu_exp)) = experts.get(eid) else {
                            continue;
                        };
                        let staged_opt: Option<StagedSlabBytes> = if let Some(ref sc) = sc_reader {
                            if let Some(entry) = sc.get_entry(layer_idx, eid) {
                                let sb = entry.slab_bytes as usize;
                                let mut buf = take_buf(sb);
                                if sc.pread_slab_into(&entry, &mut buf[..sb]).is_ok() {
                                    let fmt = match sc.format() {
                                        SidecarFormat::Q2 => DirectSlabFormat::Q2,
                                        SidecarFormat::T158 => DirectSlabFormat::T158,
                                    };
                                    Some(StagedSlabBytes {
                                        fmt,
                                        slab_bytes: sb,
                                        bytes: buf,
                                    })
                                } else {
                                    return_buf(buf);
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        let staged_opt = staged_opt.or_else(|| {
                            let spec = inspect_direct_mxfp4_expert(cpu_exp)?;
                            let lay = resolve_direct_slab_layout(&spec, want_fmt);
                            let mut buf = take_buf(lay.slab_bytes);
                            let res = match lay.fmt {
                                DirectSlabFormat::T158 => unsafe {
                                    fill_direct_t158_slab(&spec, &lay, buf.as_mut_ptr())
                                },
                                DirectSlabFormat::Q2 => unsafe {
                                    fill_direct_q2_slab(&spec, lay.s_dst_base, buf.as_mut_ptr())
                                },
                                DirectSlabFormat::MxFp4 => unsafe {
                                    fill_direct_mxfp4_slab(&spec, buf.as_mut_ptr())
                                },
                            };
                            if res.is_ok() {
                                Some(StagedSlabBytes {
                                    fmt: lay.fmt,
                                    slab_bytes: lay.slab_bytes,
                                    bytes: buf,
                                })
                            } else {
                                return_buf(buf);
                                None
                            }
                        });

                        if let Some(staged) = staged_opt {
                            let evicted = {
                                let mut g = w_staging.lock().unwrap_or_else(|e| e.into_inner());
                                let ev = if g.len() >= Self::MAX_STAGED {
                                    g.keys()
                                        .find(|&&(l, _)| l != layer_idx)
                                        .or_else(|| g.keys().next())
                                        .copied()
                                        .and_then(|vk| g.remove(&vk))
                                } else {
                                    None
                                };
                                g.insert((layer_idx, eid), staged);
                                ev
                            };
                            if let Some(old) = evicted {
                                return_buf(old.bytes);
                            }
                            w_pref.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            })
            .ok()?;

        Some(Self {
            tx: Some(tx),
            latest_epoch,
            staging,
            buf_pool,
            sidecar,
            hits,
            prefetched,
            handle: Some(handle),
        })
    }

    fn recycle_staged(&self, staged: StagedSlabBytes) {
        let mut p = self.buf_pool.lock().unwrap_or_else(|e| e.into_inner());
        if p.len() < Self::MAX_STAGED {
            p.push(staged.bytes);
        }
    }

    fn set_sidecar(&self, sc: Option<Arc<Ds41SidecarReader>>) {
        *self.sidecar.lock().unwrap_or_else(|e| e.into_inner()) = sc;
        self.staging.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    #[inline]
    fn enqueue(&self, next_layer_idx: usize, items: Vec<(usize, DirectSlabFormat)>) {
        if items.is_empty() {
            return;
        }
        let epoch = self.latest_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send((epoch, next_layer_idx, items));
        }
    }

    fn take_staged(
        &self,
        layer_idx: usize,
        eid: usize,
        expected_fmt: DirectSlabFormat,
        expected_bytes: usize,
    ) -> Option<StagedSlabBytes> {
        let mut g = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        let entry = g.remove(&(layer_idx, eid))?;
        if entry.fmt == expected_fmt && entry.slab_bytes == expected_bytes {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(entry)
        } else {
            None
        }
    }

    fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.prefetched.load(Ordering::Relaxed),
        )
    }
}

#[cfg(feature = "native-io")]
impl Drop for WiredSlabPrefetcher {
    fn drop(&mut self) {
        self.latest_epoch.fetch_add(1, Ordering::Relaxed);
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Lock-free handle allowing background pre-warming of the wired expert pool from a
/// [`HotExpertManifest`] without holding any mutex on the parent model/engine!
/// Supports cooperative pause during live generation and instant cancel on unload.
#[derive(Clone)]
pub struct Ds41PrewarmHandle {
    dev: Arc<ComputeDevice>,
    pool: Arc<Mutex<GpuExpertLruPool>>,
    layer_experts: Arc<Vec<Vec<Option<DeepseekExpertMlp>>>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
}

impl std::fmt::Debug for Ds41PrewarmHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ds41PrewarmHandle")
            .field("layers", &self.layer_experts.len())
            .field("cancelled", &self.cancel.load(Ordering::Relaxed))
            .finish()
    }
}

impl Ds41PrewarmHandle {
    #[inline]
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::SeqCst);
    }

    #[inline]
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    #[inline]
    pub fn pause_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.pause)
    }

    /// Pre-warm wired expert slabs in balanced round-robin order across all layers, stopping at
    /// ~85% of the wired pool budget (so ~15% stays free for S3-FIFO probation & novel experts!).
    /// Returns the number of experts loaded into the wired pool.
    pub fn prewarm_from_manifest(
        &self,
        manifest: &HotExpertManifest,
        max_experts: Option<usize>,
    ) -> Result<usize, GpuError> {
        let (budget_bytes, cache_mode) = {
            let g = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            (g.budget_bytes, g.cache_mode)
        };
        if budget_bytes == 0 {
            return Ok(0);
        }
        // Target 85% of wired budget so ~15% remains available for live probation without churn.
        let target_bytes = (budget_bytes as u128 * 85 / 100) as usize;
        let est_exp_bytes = match cache_mode {
            ExpertCacheMode::T158 => 8_300_000usize,
            ExpertCacheMode::Mixed => 8_800_000usize,
            ExpertCacheMode::Q2 | ExpertCacheMode::Auto => 10_500_000usize,
            ExpertCacheMode::MxFp4 => 19_800_000usize,
        };
        let n_layers = self.layer_experts.len().max(1);
        let auto_cap = (target_bytes / est_exp_bytes).max(n_layers);
        let cap = max_experts.unwrap_or(auto_cap).min(auto_cap.max(max_experts.unwrap_or(0)));
        let max_per_layer = (cap / n_layers).saturating_add(4).max(4);
        let order = manifest.balanced_prewarm_order(cap, max_per_layer);
        if order.is_empty() {
            return Ok(0);
        }

        let mut loaded = 0usize;
        const BATCH: usize = 16;
        for chunk in order.chunks(BATCH) {
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }
            while self.pause.load(Ordering::SeqCst) && !self.cancel.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            if self.cancel.load(Ordering::SeqCst) {
                break;
            }
            let cur_res = self
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .resident_bytes;
            if cur_res >= target_bytes {
                break;
            }
            let n = GpuExpertLruPool::prewarm_batch(
                &self.pool,
                &self.dev,
                &self.layer_experts,
                chunk,
                target_bytes,
            )?;
            loaded += n;
        }
        if loaded > 0 {
            self.dev.commit_wired_residency();
        }
        Ok(loaded)
    }
}

#[cfg(feature = "native-io")]
fn t158_slab_layout(spec: &DirectMxfp4ExpertSpec<'_>) -> Option<DirectSlabLayout> {
    let (_, _) = spec.w_contig?;
    let (_, s_tot) = spec.s_contig?;
    if (spec.gate.in_features & 1) != 0
        || (spec.up.in_features & 1) != 0
        || (spec.down.in_features & 1) != 0
    {
        return None;
    }
    let g_len = spec.gate.out_features * spec.gate.in_features.div_ceil(5);
    let u_len = spec.up.out_features * spec.up.in_features.div_ceil(5);
    let d_len = spec.down.out_features * spec.down.in_features.div_ceil(5);
    let w_off0 = 0usize;
    let w_off1 = align64(g_len);
    let w_off2 = align64(w_off1 + u_len);
    let w_end = align64(w_off2 + d_len);
    let s_base_old = spec.s_offs[0].min(spec.s_offs[1]).min(spec.s_offs[2]);
    let s_offs = [
        w_end + (spec.s_offs[0] - s_base_old),
        w_end + (spec.s_offs[1] - s_base_old),
        w_end + (spec.s_offs[2] - s_base_old),
    ];
    let slab_bytes = align64(w_end + s_tot);
    Some(DirectSlabLayout {
        fmt: DirectSlabFormat::T158,
        w_offs: [w_off0, w_off1, w_off2],
        w_lens: [g_len, u_len, d_len],
        s_offs,
        s_dst_base: w_end,
        slab_bytes,
    })
}

#[cfg(feature = "native-io")]
fn resolve_direct_slab_layout(
    spec: &DirectMxfp4ExpertSpec<'_>,
    want: DirectSlabFormat,
) -> DirectSlabLayout {
    match want {
        DirectSlabFormat::T158 => {
            if let Some(lay) = t158_slab_layout(spec) {
                return lay;
            }
        }
        DirectSlabFormat::Q2 => {
            if let Some((w_offs, s_offs, s_dst_base, slab_bytes)) = q2_slab_layout(spec) {
                return DirectSlabLayout {
                    fmt: DirectSlabFormat::Q2,
                    w_offs,
                    w_lens: [
                        spec.gate.packed.file_byte_range().1 / 2,
                        spec.up.packed.file_byte_range().1 / 2,
                        spec.down.packed.file_byte_range().1 / 2,
                    ],
                    s_offs,
                    s_dst_base,
                    slab_bytes,
                };
            }
        }
        DirectSlabFormat::MxFp4 => {}
    }
    DirectSlabLayout {
        fmt: DirectSlabFormat::MxFp4,
        w_offs: spec.w_offs,
        w_lens: [
            spec.gate.packed.file_byte_range().1,
            spec.up.packed.file_byte_range().1,
            spec.down.packed.file_byte_range().1,
        ],
        s_offs: spec.s_offs,
        s_dst_base: spec.s_offs[0].min(spec.s_offs[1]).min(spec.s_offs[2]),
        slab_bytes: spec.slab_bytes,
    }
}

#[cfg(feature = "native-io")]
unsafe fn fill_direct_t158_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    lay: &DirectSlabLayout,
    slab_ptr: *mut u8,
) -> Result<(), GpuError> {
    let io_err = |ctx: &str, e: std::io::Error| {
        GpuError::InvalidArgument(format!("direct-DMA T158 expert pread {ctx}: {e}"))
    };
    let (w_base, w_tot) = spec.w_contig.expect("t158 requires contiguous weights");
    let (s_base, s_tot) = spec.s_contig.expect("t158 requires contiguous scales");

    let mats = [
        (spec.w_offs[0], spec.gate.packed.file_byte_range().1, spec.gate.out_features, spec.gate.in_features),
        (spec.w_offs[1], spec.up.packed.file_byte_range().1, spec.up.out_features, spec.up.in_features),
        (spec.w_offs[2], spec.down.packed.file_byte_range().1, spec.down.out_features, spec.down.in_features),
    ];

    let pack_all = |raw: &[u8]| {
        for (i, &(src_off, src_len, out_f, in_f)) in mats.iter().enumerate() {
            let dst = std::slice::from_raw_parts_mut(slab_ptr.add(lay.w_offs[i]), lay.w_lens[i]);
            pack_mxfp4_matrix_to_t158(&raw[src_off..src_off + src_len], dst, out_f, in_f);
        }
    };

    if spec.gate.packed.is_range_resident_in_ram(w_base, w_tot) {
        let (raw_base, _) = spec.gate.packed.mmap_file_base_and_len();
        let src = std::slice::from_raw_parts(raw_base.add(w_base), w_tot);
        pack_all(src);
    } else {
        use std::cell::RefCell;
        thread_local! {
            static T158_PREAD_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        T158_PREAD_BUF.with(|cell| -> Result<(), GpuError> {
            let mut tmp = cell.borrow_mut();
            if tmp.len() < w_tot {
                tmp.resize(w_tot, 0u8);
            }
            spec.gate
                .packed
                .pread_direct_range_into(w_base, &mut tmp[..w_tot])
                .map_err(|e| io_err("weights", e))?;
            pack_all(&tmp[..w_tot]);
            Ok(())
        })?;
    }

    if spec.gate_s.is_range_resident_in_ram(s_base, s_tot) {
        let (raw_base, _) = spec.gate_s.mmap_file_base_and_len();
        std::ptr::copy_nonoverlapping(raw_base.add(s_base), slab_ptr.add(lay.s_dst_base), s_tot);
    } else {
        let dst = std::slice::from_raw_parts_mut(slab_ptr.add(lay.s_dst_base), s_tot);
        spec.gate_s
            .pread_direct_range_into(s_base, dst)
            .map_err(|e| io_err("scales", e))?;
    }
    Ok(())
}

#[cfg(feature = "native-io")]
fn build_t158_expert_from_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    lay: &DirectSlabLayout,
    slab: &ComputeBuffer,
) -> Result<GpuDeepseekExpert, GpuError> {
    let g_p = slab.slice_view(lay.w_offs[0], lay.w_lens[0])?;
    let g_s = slab.slice_view(lay.s_offs[0], spec.gate_s.file_byte_range().1)?;
    let u_p = slab.slice_view(lay.w_offs[1], lay.w_lens[1])?;
    let u_s = slab.slice_view(lay.s_offs[1], spec.up_s.file_byte_range().1)?;
    let d_p = slab.slice_view(lay.w_offs[2], lay.w_lens[2])?;
    let d_s = slab.slice_view(lay.s_offs[2], spec.down_s.file_byte_range().1)?;
    Ok(GpuDeepseekExpert {
        gate_proj: Some(GpuLlmWeight::from_t158_ue8m0_buffers(
            g_p,
            g_s,
            spec.gate.out_features,
            spec.gate.in_features,
        )),
        up_proj: Some(GpuLlmWeight::from_t158_ue8m0_buffers(
            u_p,
            u_s,
            spec.up.out_features,
            spec.up.in_features,
        )),
        gate_up_proj: None,
        down_proj: GpuLlmWeight::from_t158_ue8m0_buffers(
            d_p,
            d_s,
            spec.down.out_features,
            spec.down.in_features,
        ),
        swiglu_limit: spec.swiglu_limit,
    })
}

#[cfg(feature = "native-io")]
fn q2_slab_layout(spec: &DirectMxfp4ExpertSpec<'_>) -> Option<([usize; 3], [usize; 3], usize, usize)> {
    let (_, w_tot) = spec.w_contig?;
    let (_, s_tot) = spec.s_contig?;
    if (w_tot & 1) != 0
        || (spec.w_offs[0] & 7) != 0
        || (spec.w_offs[1] & 7) != 0
        || (spec.w_offs[2] & 7) != 0
        || (spec.gate.in_features & 3) != 0
        || (spec.up.in_features & 3) != 0
        || (spec.down.in_features & 3) != 0
    {
        return None;
    }
    let w_q2_tot = w_tot / 2;
    let w_q2_end = align64(w_q2_tot);
    let w_offs_q2 = [spec.w_offs[0] / 2, spec.w_offs[1] / 2, spec.w_offs[2] / 2];
    let s_base_old = spec.s_offs[0].min(spec.s_offs[1]).min(spec.s_offs[2]);
    let s_offs_q2 = [
        w_q2_end + (spec.s_offs[0] - s_base_old),
        w_q2_end + (spec.s_offs[1] - s_base_old),
        w_q2_end + (spec.s_offs[2] - s_base_old),
    ];
    let slab_bytes = align64(w_q2_end + s_tot);
    Some((w_offs_q2, s_offs_q2, w_q2_end, slab_bytes))
}

#[cfg(feature = "native-io")]
unsafe fn fill_direct_q2_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    s_dst_base: usize,
    slab_ptr: *mut u8,
) -> Result<(), GpuError> {
    let io_err = |ctx: &str, e: std::io::Error| {
        GpuError::InvalidArgument(format!("direct-DMA Q2 expert pread {ctx}: {e}"))
    };
    let (w_base, w_tot) = spec.w_contig.expect("q2 requires contiguous weights");
    let (s_base, s_tot) = spec.s_contig.expect("q2 requires contiguous scales");

    let w_dst = std::slice::from_raw_parts_mut(slab_ptr, w_tot / 2);
    if spec.gate.packed.is_range_resident_in_ram(w_base, w_tot) {
        let (raw_base, _) = spec.gate.packed.mmap_file_base_and_len();
        let src = std::slice::from_raw_parts(raw_base.add(w_base), w_tot);
        pack_mxfp4_bytes_to_q2(src, w_dst);
    } else {
        use std::cell::RefCell;
        thread_local! {
            static Q2_PREAD_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        Q2_PREAD_BUF.with(|cell| -> Result<(), GpuError> {
            let mut tmp = cell.borrow_mut();
            if tmp.len() < w_tot {
                tmp.resize(w_tot, 0u8);
            }
            spec.gate
                .packed
                .pread_direct_range_into(w_base, &mut tmp[..w_tot])
                .map_err(|e| io_err("weights", e))?;
            pack_mxfp4_bytes_to_q2(&tmp[..w_tot], w_dst);
            Ok(())
        })?;
    }

    if spec.gate_s.is_range_resident_in_ram(s_base, s_tot) {
        let (raw_base, _) = spec.gate_s.mmap_file_base_and_len();
        std::ptr::copy_nonoverlapping(raw_base.add(s_base), slab_ptr.add(s_dst_base), s_tot);
    } else {
        let dst = std::slice::from_raw_parts_mut(slab_ptr.add(s_dst_base), s_tot);
        spec.gate_s
            .pread_direct_range_into(s_base, dst)
            .map_err(|e| io_err("scales", e))?;
    }
    Ok(())
}

#[cfg(feature = "native-io")]
fn build_q2_expert_from_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    w_offs_q2: [usize; 3],
    s_offs_q2: [usize; 3],
    slab: &ComputeBuffer,
) -> Result<GpuDeepseekExpert, GpuError> {
    let g_p = slab.slice_view(w_offs_q2[0], spec.gate.packed.file_byte_range().1 / 2)?;
    let g_s = slab.slice_view(s_offs_q2[0], spec.gate_s.file_byte_range().1)?;
    let u_p = slab.slice_view(w_offs_q2[1], spec.up.packed.file_byte_range().1 / 2)?;
    let u_s = slab.slice_view(s_offs_q2[1], spec.up_s.file_byte_range().1)?;
    let d_p = slab.slice_view(w_offs_q2[2], spec.down.packed.file_byte_range().1 / 2)?;
    let d_s = slab.slice_view(s_offs_q2[2], spec.down_s.file_byte_range().1)?;
    Ok(GpuDeepseekExpert {
        gate_proj: Some(GpuLlmWeight::from_q2_ue8m0_buffers(
            g_p,
            g_s,
            spec.gate.out_features,
            spec.gate.in_features,
        )),
        up_proj: Some(GpuLlmWeight::from_q2_ue8m0_buffers(
            u_p,
            u_s,
            spec.up.out_features,
            spec.up.in_features,
        )),
        gate_up_proj: None,
        down_proj: GpuLlmWeight::from_q2_ue8m0_buffers(
            d_p,
            d_s,
            spec.down.out_features,
            spec.down.in_features,
        ),
        swiglu_limit: spec.swiglu_limit,
    })
}

#[cfg(feature = "native-io")]
unsafe fn fill_direct_mxfp4_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    slab_ptr: *mut u8,
) -> Result<(), GpuError> {
    let io_err = |ctx: &str, e: std::io::Error| {
        GpuError::InvalidArgument(format!("direct-DMA expert pread {ctx}: {e}"))
    };
    if let Some((base_off, tot_len)) = spec.w_contig {
        if spec.gate.packed.is_range_resident_in_ram(base_off, tot_len) {
            let (raw_base, _) = spec.gate.packed.mmap_file_base_and_len();
            std::ptr::copy_nonoverlapping(raw_base.add(base_off), slab_ptr, tot_len);
        } else {
            let dst = std::slice::from_raw_parts_mut(slab_ptr, tot_len);
            spec.gate
                .packed
                .pread_direct_range_into(base_off, dst)
                .map_err(|e| io_err("weights", e))?;
        }
    } else {
        let refs = [&spec.gate.packed, &spec.up.packed, &spec.down.packed];
        for i in 0..3 {
            let len = refs[i].file_byte_range().1;
            let dst = std::slice::from_raw_parts_mut(slab_ptr.add(spec.w_offs[i]), len);
            refs[i]
                .pread_direct_into(dst)
                .map_err(|e| io_err("weight", e))?;
        }
    }

    if let Some((base_off, tot_len)) = spec.s_contig {
        let s_base = spec.s_offs[0].min(spec.s_offs[1]).min(spec.s_offs[2]);
        if spec.gate_s.is_range_resident_in_ram(base_off, tot_len) {
            let (raw_base, _) = spec.gate_s.mmap_file_base_and_len();
            std::ptr::copy_nonoverlapping(raw_base.add(base_off), slab_ptr.add(s_base), tot_len);
        } else {
            let dst = std::slice::from_raw_parts_mut(slab_ptr.add(s_base), tot_len);
            spec.gate_s
                .pread_direct_range_into(base_off, dst)
                .map_err(|e| io_err("scales", e))?;
        }
    } else {
        let refs = [spec.gate_s, spec.up_s, spec.down_s];
        for i in 0..3 {
            let len = refs[i].file_byte_range().1;
            let dst = std::slice::from_raw_parts_mut(slab_ptr.add(spec.s_offs[i]), len);
            refs[i]
                .pread_direct_into(dst)
                .map_err(|e| io_err("scale", e))?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-io")]
fn build_expert_from_slab(
    spec: &DirectMxfp4ExpertSpec<'_>,
    slab: &ComputeBuffer,
) -> Result<GpuDeepseekExpert, GpuError> {
    let g_p = slab.slice_view(spec.w_offs[0], spec.gate.packed.file_byte_range().1)?;
    let g_s = slab.slice_view(spec.s_offs[0], spec.gate_s.file_byte_range().1)?;
    let u_p = slab.slice_view(spec.w_offs[1], spec.up.packed.file_byte_range().1)?;
    let u_s = slab.slice_view(spec.s_offs[1], spec.up_s.file_byte_range().1)?;
    let d_p = slab.slice_view(spec.w_offs[2], spec.down.packed.file_byte_range().1)?;
    let d_s = slab.slice_view(spec.s_offs[2], spec.down_s.file_byte_range().1)?;
    Ok(GpuDeepseekExpert {
        gate_proj: Some(GpuLlmWeight::from_mxfp4_buffers(
            g_p,
            g_s,
            spec.gate.out_features,
            spec.gate.in_features,
        )),
        up_proj: Some(GpuLlmWeight::from_mxfp4_buffers(
            u_p,
            u_s,
            spec.up.out_features,
            spec.up.in_features,
        )),
        gate_up_proj: None,
        down_proj: GpuLlmWeight::from_mxfp4_buffers(
            d_p,
            d_s,
            spec.down.out_features,
            spec.down.in_features,
        ),
        swiglu_limit: spec.swiglu_limit,
    })
}

#[derive(Debug, Default)]
struct GpuExpertPoolProfile {
    alloc_ns: u64,
    idle_ns: u64,
    pread_ns: u64,
    build_ns: u64,
    fallback_ns: u64,
    direct_hits: u64,
    direct_misses: u64,
    recycled_slabs: u64,
    fresh_slabs: u64,
    fallback_misses: u64,
    pread_bytes: u64,
}

fn ds41_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("KLEARU_DS41_PROFILE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    })
}

#[cfg(feature = "native-io")]
fn ds41_nocopy_mmap_enabled(dev: &ComputeDevice) -> bool {
    // When Apple Metal 3.2+ `MTLResidencySet` wired memory is available, permanently wired
    // `alloc_wired` slabs (`0.25 ms/expert`, 0 ms XNU wire/unwire, 0 MB VM compression,
    // ~36 GiB wired expert pool + 7.09 GB/s F_NOCACHE NVMe!) strictly outperform file-backed
    // `newBufferWithBytesNoCopy` (`1.75 ms/expert` wire/unwire). Allow explicit override via
    // `KLEARU_DS41_NOCOPY_MMAP=1`.
    match std::env::var("KLEARU_DS41_NOCOPY_MMAP")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes") => true,
        Some("0" | "false" | "no") => false,
        _ => !dev.supports_wired_residency(),
    }
}

#[cfg(feature = "native-io")]
fn wrap_direct_mxfp4_expert_nocopy(
    dev: &ComputeDevice,
    spec: &DirectMxfp4ExpertSpec<'_>,
) -> Option<GpuDeepseekExpert> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    const PAGE_SIZE: usize = 16384;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    const PAGE_SIZE: usize = 4096;

    let (w_base, w_tot) = spec.w_contig?;
    let (s_base, s_tot) = spec.s_contig?;
    let (w_raw_ptr, w_file_len) = spec.gate.packed.mmap_file_base_and_len();
    let (s_raw_ptr, s_file_len) = spec.gate_s.mmap_file_base_and_len();

    let w_pstart = w_base & !(PAGE_SIZE - 1);
    let w_pend = (w_base + w_tot + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let s_pstart = s_base & !(PAGE_SIZE - 1);
    let s_pend = (s_base + s_tot + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    if w_pend > w_file_len || s_pend > s_file_len {
        return None;
    }

    let g_p_range = spec.gate.packed.file_byte_range();
    let u_p_range = spec.up.packed.file_byte_range();
    let d_p_range = spec.down.packed.file_byte_range();
    let g_s_range = spec.gate_s.file_byte_range();
    let u_s_range = spec.up_s.file_byte_range();
    let d_s_range = spec.down_s.file_byte_range();

    let same_shard = spec.gate.packed.shard_id() == spec.gate_s.shard_id();
    let comb_start = w_pstart.min(s_pstart);
    let comb_end = w_pend.max(s_pend);
    let can_coalesce = same_shard && comb_end.saturating_sub(comb_start) <= (w_pend - w_pstart) + (s_pend - s_pstart) + 2 * 1024 * 1024;

    let (g_p, u_p, d_p, g_s, u_s, d_s) = if can_coalesce {
        let slices = [
            (g_p_range.0 - comb_start, g_p_range.1),
            (u_p_range.0 - comb_start, u_p_range.1),
            (d_p_range.0 - comb_start, d_p_range.1),
            (g_s_range.0 - comb_start, g_s_range.1),
            (u_s_range.0 - comb_start, u_s_range.1),
            (d_s_range.0 - comb_start, d_s_range.1),
        ];
        let mut bufs = unsafe {
            dev.wrap_page_aligned_no_copy_multi(
                w_raw_ptr.add(comb_start),
                comb_end - comb_start,
                &slices,
                spec.gate.packed.owner_arc(),
            )
            .ok()?
        };
        let d_s = bufs.pop()?;
        let u_s = bufs.pop()?;
        let g_s = bufs.pop()?;
        let d_p = bufs.pop()?;
        let u_p = bufs.pop()?;
        let g_p = bufs.pop()?;
        (g_p, u_p, d_p, g_s, u_s, d_s)
    } else {
        let w_slices = [
            (g_p_range.0 - w_pstart, g_p_range.1),
            (u_p_range.0 - w_pstart, u_p_range.1),
            (d_p_range.0 - w_pstart, d_p_range.1),
        ];
        let s_slices = [
            (g_s_range.0 - s_pstart, g_s_range.1),
            (u_s_range.0 - s_pstart, u_s_range.1),
            (d_s_range.0 - s_pstart, d_s_range.1),
        ];
        let mut w_bufs = unsafe {
            dev.wrap_page_aligned_no_copy_multi(
                w_raw_ptr.add(w_pstart),
                w_pend - w_pstart,
                &w_slices,
                spec.gate.packed.owner_arc(),
            )
            .ok()?
        };
        let mut s_bufs = unsafe {
            dev.wrap_page_aligned_no_copy_multi(
                s_raw_ptr.add(s_pstart),
                s_pend - s_pstart,
                &s_slices,
                spec.gate_s.owner_arc(),
            )
            .ok()?
        };
        let d_p = w_bufs.pop()?;
        let u_p = w_bufs.pop()?;
        let g_p = w_bufs.pop()?;
        let d_s = s_bufs.pop()?;
        let u_s = s_bufs.pop()?;
        let g_s = s_bufs.pop()?;
        (g_p, u_p, d_p, g_s, u_s, d_s)
    };

    Some(GpuDeepseekExpert {
        gate_proj: Some(GpuLlmWeight::from_mxfp4_buffers(
            g_p,
            g_s,
            spec.gate.out_features,
            spec.gate.in_features,
        )),
        up_proj: Some(GpuLlmWeight::from_mxfp4_buffers(
            u_p,
            u_s,
            spec.up.out_features,
            spec.up.in_features,
        )),
        gate_up_proj: None,
        down_proj: GpuLlmWeight::from_mxfp4_buffers(
            d_p,
            d_s,
            spec.down.out_features,
            spec.down.in_features,
        ),
        swiglu_limit: spec.swiglu_limit,
    })
}

/// Bounded cross-layer GPU VRAM expert cache keyed by `(layer_idx, expert_id)`.
///
/// On Apple Silicon unified memory, read-only `MmapMxFp4` experts execute ZERO-COPY directly
/// from macOS's clean File-backed Unified Buffer Cache via `MTLDevice::newBufferWithBytesNoCopy`
/// (0 bytes anonymous RAM, zero double-buffering, zero VM compressor, 400 GB/s GPU bandwidth!).
/// Cold SSD misses are detected via `mincore()` and warmed concurrently into UBC at ~7 GB/s
/// while GPU runs `shared_expert`.
#[derive(Debug)]
pub struct GpuExpertLruPool {
    entries: HashMap<(usize, usize), GpuCachedExpertEntry>,
    /// Lightweight zero-copy VA descriptors pointing directly at clean mmap pages (0 anonymous RAM).
    nocopy_entries: HashMap<(usize, usize), (Arc<GpuDeepseekExpert>, u64)>,
    /// Per-expert routing frequency counter driving S3-FIFO ghost admission & Mixed-precision tiering.
    touch_counts: HashMap<(usize, usize), u32>,
    free_slabs: Vec<ComputeBuffer>,
    resident_bytes: usize,
    probation_bytes: usize,
    budget_bytes: usize,
    cache_mode: ExpertCacheMode,
    num_main_layers: usize,
    s3fifo_enabled: bool,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    promotions: u64,
    /// Rolling window of recent expert cache hits (`true`) / misses (`false`) for adaptive `K`.
    recent_events: VecDeque<bool>,
    recent_hits: usize,
    /// Optional pre-packed `KDSX0001` `.kdsq2`/`.kdst158` sidecar for 1-syscall slab loads.
    sidecar: Option<Arc<Ds41SidecarReader>>,
    sidecar_hits: u64,
    prof: GpuExpertPoolProfile,
}

impl GpuExpertLruPool {
    const RECENT_WINDOW: usize = 512;

    pub fn new(budget_bytes: usize) -> Self {
        Self::with_config(budget_bytes, ExpertCacheMode::MxFp4, 40, true)
    }

    pub fn with_q2_cache(budget_bytes: usize, use_q2_cache: bool) -> Self {
        let mode = if use_q2_cache {
            ExpertCacheMode::Q2
        } else {
            ExpertCacheMode::MxFp4
        };
        Self::with_config(budget_bytes, mode, 40, true)
    }

    pub fn with_config(
        budget_bytes: usize,
        cache_mode: ExpertCacheMode,
        num_main_layers: usize,
        s3fifo_enabled: bool,
    ) -> Self {
        Self {
            entries: HashMap::new(),
            nocopy_entries: HashMap::new(),
            touch_counts: HashMap::new(),
            free_slabs: Vec::new(),
            resident_bytes: 0,
            probation_bytes: 0,
            budget_bytes,
            cache_mode,
            num_main_layers,
            s3fifo_enabled,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            promotions: 0,
            recent_events: VecDeque::with_capacity(Self::RECENT_WINDOW),
            recent_hits: 0,
            sidecar: None,
            sidecar_hits: 0,
            prof: GpuExpertPoolProfile::default(),
        }
    }

    pub fn set_sidecar(&mut self, sidecar: Option<Arc<Ds41SidecarReader>>) {
        self.sidecar = sidecar;
    }

    #[inline]
    pub fn sidecar_hits(&self) -> u64 {
        self.sidecar_hits
    }

    /// Construct from `KLEARU_VRAM_EXPERT_CACHE_MB` (default `4096` MB; `0` = upload-and-drop).
    pub fn from_env() -> Self {
        let mb: usize = std::env::var("KLEARU_VRAM_EXPERT_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4096);
        Self::new(mb.saturating_mul(1024 * 1024))
    }

    #[inline]
    fn record_recent_event(&mut self, is_hit: bool) {
        if self.recent_events.len() >= Self::RECENT_WINDOW {
            if let Some(old) = self.recent_events.pop_front() {
                if old {
                    self.recent_hits = self.recent_hits.saturating_sub(1);
                }
            }
        }
        self.recent_events.push_back(is_hit);
        if is_hit {
            self.recent_hits += 1;
        }
    }

    /// Rolling expert cache hit rate over the last up to 512 lookups (`None` until >= 24 samples).
    #[inline]
    pub fn recent_hit_rate(&self) -> Option<f32> {
        if self.recent_events.len() < 24 {
            None
        } else {
            Some(self.recent_hits as f32 / self.recent_events.len() as f32)
        }
    }

    #[inline]
    fn bump_touch(&mut self, key: (usize, usize)) -> u32 {
        let c = self.touch_counts.entry(key).or_insert(0);
        *c = c.saturating_add(1);
        *c
    }

    #[inline]
    fn free_slab_bytes(&self) -> usize {
        self.free_slabs.iter().map(ComputeBuffer::len_bytes).sum()
    }

    /// Drop excess recycled slabs when allocating a differently-sized slab (e.g. `Mixed` Q2/T158)
    /// so total wired Metal buffers (`resident_bytes + free_slabs + incoming`) never exceed `budget_bytes`.
    fn trim_free_slabs_for_budget(&mut self, incoming_bytes: usize) {
        if self.budget_bytes == 0 {
            self.free_slabs.clear();
            return;
        }
        let mut free_b = self.free_slab_bytes();
        while !self.free_slabs.is_empty()
            && self.resident_bytes.saturating_add(free_b).saturating_add(incoming_bytes)
                > self.budget_bytes
        {
            if let Some(dropped) = self.free_slabs.pop() {
                free_b = free_b.saturating_sub(dropped.len_bytes());
            }
        }
    }

    fn evict_for_bytes_protected(
        &mut self,
        needed_bytes: usize,
        protected: &HashSet<(usize, usize)>,
    ) {
        self.evict_for_bytes_with_pref(needed_bytes, None, protected);
    }

    /// Evict entries until `resident_bytes + needed_bytes <= budget_bytes`, preferring victims of
    /// `preferred_slab_bytes` (within 4096 B) so evicted Metal wired slabs recycle in-place with
    /// ZERO `alloc_wired()` / `commit_wired_residency()` stalls in `Q2`, `T158`, and `Mixed` modes!
    fn evict_for_bytes_with_pref(
        &mut self,
        needed_bytes: usize,
        preferred_slab_bytes: Option<usize>,
        protected: &HashSet<(usize, usize)>,
    ) {
        let cur_tick = self.tick;
        let probation_cap = (self.budget_bytes / 10).max(needed_bytes);
        let size_matches = |entry_bytes: usize| -> bool {
            match preferred_slab_bytes {
                Some(pref) => entry_bytes >= pref && entry_bytes <= pref + 4096,
                None => true,
            }
        };
        while self.resident_bytes + needed_bytes > self.budget_bytes {
            let mut victim: Option<(usize, usize)> = None;
            // Pass 1: S3-FIFO Probation ring (prefer same slab size first for 100% zero-alloc reuse!).
            if self.s3fifo_enabled && self.probation_bytes > probation_cap {
                if preferred_slab_bytes.is_some() {
                    victim = self
                        .entries
                        .iter()
                        .filter(|(k, e)| {
                            e.in_probation && !e.pinned && !protected.contains(k) && size_matches(e.bytes)
                        })
                        .min_by(|(ka, ea), (kb, eb)| {
                            ea.last_tick.cmp(&eb.last_tick).then_with(|| ka.cmp(kb))
                        })
                        .map(|(&k, _)| k);
                }
                if victim.is_none() {
                    victim = self
                        .entries
                        .iter()
                        .filter(|(k, e)| e.in_probation && !e.pinned && !protected.contains(k))
                        .min_by(|(ka, ea), (kb, eb)| {
                            ea.last_tick.cmp(&eb.last_tick).then_with(|| ka.cmp(kb))
                        })
                        .map(|(&k, _)| k);
                }
            }
            // Pass 2: Main Hot Pool Zipfian LRU (prefer same slab size first!).
            if victim.is_none() && preferred_slab_bytes.is_some() {
                victim = self
                    .entries
                    .iter()
                    .filter(|(k, e)| {
                        !e.in_probation && !e.pinned && !protected.contains(k) && size_matches(e.bytes)
                    })
                    .min_by(|(ka, ea), (kb, eb)| {
                        let sa = zipfian_lru_eviction_score(ea.hits, ea.last_tick, cur_tick);
                        let sb = zipfian_lru_eviction_score(eb.hits, eb.last_tick, cur_tick);
                        sa.total_cmp(&sb)
                            .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                            .then_with(|| ka.cmp(kb))
                    })
                    .map(|(&k, _)| k);
            }
            if victim.is_none() {
                victim = self
                    .entries
                    .iter()
                    .filter(|(k, e)| !e.in_probation && !e.pinned && !protected.contains(k))
                    .min_by(|(ka, ea), (kb, eb)| {
                        let sa = zipfian_lru_eviction_score(ea.hits, ea.last_tick, cur_tick);
                        let sb = zipfian_lru_eviction_score(eb.hits, eb.last_tick, cur_tick);
                        sa.total_cmp(&sb)
                            .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                            .then_with(|| ka.cmp(kb))
                    })
                    .map(|(&k, _)| k);
            }
            if victim.is_none() {
                victim = self
                    .entries
                    .iter()
                    .filter(|(k, e)| !e.pinned && !protected.contains(k))
                    .min_by(|(ka, ea), (kb, eb)| {
                        let sa = zipfian_lru_eviction_score(ea.hits, ea.last_tick, cur_tick);
                        let sb = zipfian_lru_eviction_score(eb.hits, eb.last_tick, cur_tick);
                        sa.total_cmp(&sb)
                            .then_with(|| ea.last_tick.cmp(&eb.last_tick))
                            .then_with(|| ka.cmp(kb))
                    })
                    .map(|(&k, _)| k);
            }
            let Some(vk) = victim else {
                break;
            };
            if let Some(mut evicted) = self.entries.remove(&vk) {
                self.resident_bytes = self.resident_bytes.saturating_sub(evicted.bytes);
                if evicted.in_probation {
                    self.probation_bytes = self.probation_bytes.saturating_sub(evicted.bytes);
                }
                self.evictions += 1;
                if let Some(slab) = evicted.slab.take() {
                    if Arc::strong_count(&evicted.expert) == 1 {
                        drop(evicted.expert);
                        self.free_slabs.push(slab);
                    }
                }
            }
        }
    }

    fn insert_entry_s3fifo(
        &mut self,
        key: (usize, usize),
        expert: Arc<GpuDeepseekExpert>,
        slab: Option<ComputeBuffer>,
        bytes: usize,
        cur_tick: u64,
        pinned: bool,
        force_main: bool,
        protected: &HashSet<(usize, usize)>,
    ) -> bool {
        if self.budget_bytes == 0 || bytes > self.budget_bytes {
            return false;
        }
        self.evict_for_bytes_protected(bytes, protected);
        if self.resident_bytes + bytes > self.budget_bytes {
            return false;
        }
        // Auto-pin up to 160 DSpark MTP experts (`layer_idx >= num_main_layers`) so MTP never
        // gets evicted by main-layer churn and never triggers 18.8MB vs 10.4MB slab thrashing!
        let auto_pin_mtp = key.0 >= self.num_main_layers
            && self
                .entries
                .iter()
                .filter(|(&(l, _), e)| l >= self.num_main_layers && e.pinned)
                .count()
                < 160;
        let eff_pinned = pinned || auto_pin_mtp;
        let prior_touches = self.touch_counts.get(&key).copied().unwrap_or(0);
        // S3-FIFO admission: first-touch misses (`prior_touches <= 1`) enter the ~10% Probation ring;
        // ghost re-accesses (`prior_touches >= 2`), pinned/prewarmed entries, or DSpark MTP experts
        // (`layer_idx >= num_main_layers`) go straight into the ~90% Main Hot Pool!
        let in_probation = self.s3fifo_enabled
            && !eff_pinned
            && !force_main
            && key.0 < self.num_main_layers
            && prior_touches <= 1;
        let init_hits = if in_probation {
            1
        } else {
            (prior_touches as u64).max(2)
        };
        if in_probation {
            self.probation_bytes = self.probation_bytes.saturating_add(bytes);
        }
        self.entries.insert(
            key,
            GpuCachedExpertEntry {
                expert,
                slab,
                bytes,
                last_tick: cur_tick,
                hits: init_hits,
                pinned: eff_pinned,
                in_probation,
            },
        );
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        true
    }

    #[inline]
    fn record_entry_hit(&mut self, key: (usize, usize)) -> Option<Arc<GpuDeepseekExpert>> {
        if !self.entries.contains_key(&key) {
            return None;
        }
        self.tick += 1;
        let cur_tick = self.tick;
        self.hits += 1;
        self.record_recent_event(true);
        self.bump_touch(key);
        let entry = self.entries.get_mut(&key).unwrap();
        entry.hits += 1;
        entry.last_tick = cur_tick;
        if entry.in_probation {
            entry.in_probation = false;
            self.probation_bytes = self.probation_bytes.saturating_sub(entry.bytes);
            self.promotions += 1;
        }
        Some(Arc::clone(&entry.expert))
    }

    fn pop_free_slab(&mut self, exact_bytes: usize) -> Option<ComputeBuffer> {
        if let Some(pos) = self
            .free_slabs
            .iter()
            .position(|b| b.len_bytes() >= exact_bytes && b.len_bytes() <= exact_bytes + 4096)
        {
            Some(self.free_slabs.swap_remove(pos))
        } else {
            None
        }
    }

    /// Fetch `(layer_idx, expert_id)` from VRAM cache or upload `cpu_exp` on miss, enforcing
    /// `resident_bytes <= budget_bytes` via S3-FIFO + Zipfian frequency-weighted LRU eviction.
    fn get_or_upload(
        &mut self,
        dev: &ComputeDevice,
        layer_idx: usize,
        expert_id: usize,
        cpu_exp: &DeepseekExpertMlp,
    ) -> Result<Arc<GpuDeepseekExpert>, GpuError> {
        if self.budget_bytes == 0 {
            self.misses += 1;
            self.record_recent_event(false);
            return Ok(Arc::new(GpuDeepseekExpert::from_cpu(dev, cpu_exp)?));
        }

        let key = (layer_idx, expert_id);
        if let Some(hit) = self.record_entry_hit(key) {
            return Ok(hit);
        }

        self.misses += 1;
        self.record_recent_event(false);
        self.bump_touch(key);
        self.tick += 1;
        let cur_tick = self.tick;
        let gpu_exp = Arc::new(GpuDeepseekExpert::from_cpu(dev, cpu_exp)?);
        let bytes = gpu_exp.memory_bytes().max(1);
        let empty = HashSet::new();
        self.insert_entry_s3fifo(
            key,
            Arc::clone(&gpu_exp),
            None,
            bytes,
            cur_tick,
            false,
            false,
            &empty,
        );

        Ok(gpu_exp)
    }

    /// Batch-prepare all deduplicated `needed_ids` for `layer_idx`:
    /// - Hits resolve in O(1) under a single lock (and promote S3-FIFO probation entries to Main!).
    /// - Misses check the optional `.kdsx` pre-packed sidecar AND Layer-(L-1) staged prefetch
    ///   bytes first, then fall back to parallel Rayon `F_NOCACHE` `pread` (~7 GB/s NVMe!),
    ///   packing on the fly to `MXFP4`, `Q2_UE8M0`, `T158_UE8M0`, or `Mixed`!
    fn prepare_experts_parallel(
        pool: &Mutex<Self>,
        dev: &ComputeDevice,
        layer_idx: usize,
        experts: &[Option<DeepseekExpertMlp>],
        needed_ids: &[usize],
        #[cfg(feature = "native-io")] slab_prefetcher: Option<&WiredSlabPrefetcher>,
    ) -> Result<HashMap<usize, Arc<GpuDeepseekExpert>>, GpuError> {
        let mut resolved: HashMap<usize, Arc<GpuDeepseekExpert>> =
            HashMap::with_capacity(needed_ids.len());
        let mut misses: Vec<usize> = Vec::new();
        let mut protected: HashSet<(usize, usize)> = HashSet::with_capacity(needed_ids.len());

        let (sidecar_opt, num_main_layers) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            for &eid in needed_ids {
                if resolved.contains_key(&eid) {
                    continue;
                }
                if experts.get(eid).and_then(Option::as_ref).is_none() {
                    continue;
                }
                let key = (layer_idx, eid);
                protected.insert(key);
                if guard.budget_bytes > 0 {
                    if let Some(hit) = guard.record_entry_hit(key) {
                        resolved.insert(eid, hit);
                        continue;
                    }
                }
                misses.push(eid);
            }
            (guard.sidecar.clone(), guard.num_main_layers)
        };

        if misses.is_empty() {
            return Ok(resolved);
        }

        // Fast Path A: Pre-packed `KDSX0001` `.kdsq2`/`.kdst158` sidecar (`1` single `F_NOCACHE`
        // `pread` syscall directly into Metal slab with zero CPU repacking!).
        if layer_idx < num_main_layers {
            if let Some(ref sc) = sidecar_opt {
                let mut sc_items: Vec<(usize, Ds41SidecarEntry)> = Vec::new();
                let mut remaining: Vec<usize> = Vec::new();
                for &eid in &misses {
                    if let Some(entry) = sc.get_entry(layer_idx, eid) {
                        sc_items.push((eid, entry));
                    } else {
                        remaining.push(eid);
                    }
                }
                if !sc_items.is_empty() {
                    let sc_fmt = sc.format();
                    let sc_slab_fmt = match sc_fmt {
                        SidecarFormat::Q2 => DirectSlabFormat::Q2,
                        SidecarFormat::T158 => DirectSlabFormat::T158,
                    };
                    let total_needed: usize = sc_items.iter().map(|(_, e)| e.slab_bytes as usize).sum();
                    let unified = dev.has_unified_host_memory();
                    let mut slabs: Vec<(usize, ComputeBuffer, bool)> = Vec::with_capacity(sc_items.len());
                    let mut n_fresh = 0u64;
                    let cur_tick = {
                        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                        for &(eid, _) in &sc_items {
                            guard.bump_touch((layer_idx, eid));
                        }
                        guard.misses += sc_items.len() as u64;
                        guard.sidecar_hits += sc_items.len() as u64;
                        for _ in 0..sc_items.len() {
                            guard.record_recent_event(false);
                        }
                        guard.tick += 1;
                        if guard.budget_bytes > 0 && total_needed <= guard.budget_bytes {
                            guard.evict_for_bytes_protected(total_needed, &protected);
                        }
                        for &(eid, ref entry) in &sc_items {
                            let sb = entry.slab_bytes as usize;
                            if unified {
                                if let Some(rec) = guard.pop_free_slab(sb) {
                                    slabs.push((eid, rec, true));
                                } else {
                                    guard.trim_free_slabs_for_budget(sb);
                                    let fresh = dev.alloc_wired(sb)?;
                                    slabs.push((eid, fresh, false));
                                    n_fresh += 1;
                                }
                            } else {
                                let fresh = dev.alloc(sb)?;
                                slabs.push((eid, fresh, false));
                            }
                        }
                        guard.tick
                    };
                    if n_fresh > 0 {
                        dev.commit_wired_residency();
                    }
                    let recycled_refs: Vec<&ComputeBuffer> = slabs
                        .iter()
                        .filter(|(_, _, is_rec)| *is_rec)
                        .map(|(_, b, _)| b)
                        .collect();
                    if !recycled_refs.is_empty() {
                        dev.ensure_buffers_idle(&recycled_refs)?;
                    }
                    dev.flush_async();

                    if unified {
                        let ptrs: Vec<SendMutPtr> = slabs
                            .iter()
                            .map(|(_, b, _)| {
                                SendMutPtr(
                                    b.unified_host_ptr()
                                        .expect("unified host memory buffer must expose host ptr"),
                                )
                            })
                            .collect();
                        let fill_sc = |(&(eid, ref entry), &ptr): (&(usize, Ds41SidecarEntry), &SendMutPtr)| -> Result<(), GpuError> {
                            let sb = entry.slab_bytes as usize;
                            #[cfg(feature = "native-io")]
                            if let Some(pf) = slab_prefetcher {
                                if let Some(staged) = pf.take_staged(layer_idx, eid, sc_slab_fmt, sb) {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(staged.bytes.as_ptr(), ptr.0, sb);
                                    }
                                    pf.recycle_staged(staged);
                                    return Ok(());
                                }
                            }
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0, sb) };
                            sc.pread_slab_into(entry, dst).map_err(|e| {
                                GpuError::InvalidArgument(format!("sidecar pread: {e}"))
                            })
                        };
                        #[cfg(feature = "parallel")]
                        if sc_items.len() > 1 {
                            sc_items
                                .par_iter()
                                .zip(ptrs.par_iter())
                                .try_for_each(fill_sc)?;
                        } else {
                            fill_sc((&sc_items[0], &ptrs[0]))?;
                        }
                        #[cfg(not(feature = "parallel"))]
                        for item in sc_items.iter().zip(ptrs.iter()) {
                            fill_sc(item)?;
                        }
                    } else {
                        for ((_, entry), (_, slab, _)) in sc_items.iter().zip(slabs.iter()) {
                            let mut tmp = vec![0u8; entry.slab_bytes as usize];
                            sc.pread_slab_into(entry, &mut tmp).map_err(|e| {
                                GpuError::InvalidArgument(format!("sidecar pread: {e}"))
                            })?;
                            dev.write_bytes(slab, &tmp)?;
                        }
                    }

                    let mut built = Vec::with_capacity(sc_items.len());
                    for ((eid, entry), (_, slab, _)) in sc_items.into_iter().zip(slabs.into_iter()) {
                        let cpu_exp = experts[eid].as_ref().unwrap();
                        let gpu_exp = Arc::new(build_expert_from_sidecar_slab(
                            cpu_exp, sc_fmt, &entry, &slab,
                        )?);
                        let bytes = slab.len_bytes().max(1);
                        built.push((eid, gpu_exp, slab, bytes));
                    }
                    {
                        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                        for (eid, gpu_exp, slab, bytes) in built {
                            resolved.insert(eid, Arc::clone(&gpu_exp));
                            guard.insert_entry_s3fifo(
                                (layer_idx, eid),
                                gpu_exp,
                                Some(slab),
                                bytes,
                                cur_tick,
                                false,
                                false,
                                &protected,
                            );
                        }
                    }
                    if remaining.is_empty() {
                        return Ok(resolved);
                    }
                    misses = remaining;
                }
            }
        }

        // Two-Tier Apple Silicon unified-memory execution:
        // - Tier 1 (Hot Pinned `dev.alloc` Slabs, `budget_bytes`): experts routed `>= 2` times
        //   (or DSpark MTP experts `layer_idx >= 40`) are promoted into pre-wired `MTLBuffer` slabs
        //   (`0.25 ms/expert`, 0 ms I/O, 0 ms XNU wire/unwire!).
        // - Tier 2 (Zero-Copy `newBufferWithBytesNoCopy`, capped at 256 descriptors): first-touch &
        //   long-tail experts read straight from macOS's clean File-backed UBC with ZERO slab churn
        //   and ZERO VM compression!
        #[cfg(feature = "native-io")]
        if dev.has_unified_host_memory() && ds41_nocopy_mmap_enabled(dev) {
            let prof = ds41_profile_enabled();
            let t_wrap = if prof { Some(std::time::Instant::now()) } else { None };
            let mut nocopy_ready: Vec<(usize, DirectMxfp4ExpertSpec<'_>, Arc<GpuDeepseekExpert>)> =
                Vec::new();
            let mut slab_or_fallback: Vec<usize> = Vec::new();
            let mut n_wrapped = 0u64;

            {
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                let allow_tier1_promote = guard.budget_bytes > 0;
                for &eid in &misses {
                    let cpu_exp = experts[eid].as_ref().unwrap();
                    let Some(spec) = inspect_direct_mxfp4_expert(cpu_exp) else {
                        slab_or_fallback.push(eid);
                        continue;
                    };
                    let key = (layer_idx, eid);
                    let touches = {
                        let c = guard.touch_counts.entry(key).or_insert(0);
                        *c = c.saturating_add(1);
                        *c
                    };
                    // Promote hot repeated experts (or DSpark MTP experts) into Tier-1 pre-wired slabs!
                    if allow_tier1_promote && (touches >= 2 || layer_idx >= 40) {
                        guard.nocopy_entries.remove(&key);
                        slab_or_fallback.push(eid);
                        continue;
                    }
                    guard.tick += 1;
                    let cur_tick = guard.tick;
                    if let Some((exp, last_t)) = guard.nocopy_entries.get_mut(&key) {
                        *last_t = cur_tick;
                        nocopy_ready.push((eid, spec, Arc::clone(exp)));
                    } else if let Some(wrapped) = wrap_direct_mxfp4_expert_nocopy(dev, &spec) {
                        let exp = Arc::new(wrapped);
                        n_wrapped += 1;
                        // Keep at most 256 lightweight VA descriptors (<= 4.8 GB VA span) so IOKit
                        // never accumulates tens of GB of pinned IOMemoryDescriptors!
                        const MAX_NOCOPY_DESC: usize = 256;
                        if guard.nocopy_entries.len() >= MAX_NOCOPY_DESC {
                            if let Some(&vk) = guard
                                .nocopy_entries
                                .iter()
                                .filter(|(k, _)| !protected.contains(k))
                                .min_by_key(|(_, (_, lt))| *lt)
                                .map(|(k, _)| k)
                            {
                                guard.nocopy_entries.remove(&vk);
                            }
                        }
                        guard.nocopy_entries.insert(key, (Arc::clone(&exp), cur_tick));
                        nocopy_ready.push((eid, spec, exp));
                    } else {
                        slab_or_fallback.push(eid);
                    }
                }
            }
            let wrap_ns = t_wrap.map_or(0, |t| t.elapsed().as_nanos() as u64);

            if !nocopy_ready.is_empty() {
                // Check via ~1 µs `mincore()` which experts are already resident in OS UBC RAM vs cold on NVMe.
                let mut cold_specs: Vec<&DirectMxfp4ExpertSpec<'_>> = Vec::new();
                let mut cold_bytes: u64 = 0;
                for &(_, ref spec, _) in &nocopy_ready {
                    let w_in = spec
                        .w_contig
                        .is_none_or(|(off, len)| spec.gate.packed.is_range_resident_in_ram(off, len));
                    let s_in = spec
                        .s_contig
                        .is_none_or(|(off, len)| spec.gate_s.is_range_resident_in_ram(off, len));
                    if !w_in || !s_in {
                        cold_specs.push(spec);
                        if !w_in {
                            cold_bytes += spec.w_contig.map_or(0, |(_, l)| l as u64);
                        }
                        if !s_in {
                            cold_bytes += spec.s_contig.map_or(0, |(_, l)| l as u64);
                        }
                    }
                }

                let n_ram_hits = (nocopy_ready.len() - cold_specs.len()) as u64;
                let n_cold = cold_specs.len() as u64;
                let mut warm_ns = 0u64;

                if !cold_specs.is_empty() {
                    // Kick GPU `shared_expert` asynchronously NOW so it overlaps with parallel NVMe -> UBC fill!
                    dev.flush_async();
                    let t_warm = if prof { Some(std::time::Instant::now()) } else { None };
                    let warm_one = |spec: &DirectMxfp4ExpertSpec<'_>| -> Result<(), GpuError> {
                        if let Some((off, len)) = spec.w_contig {
                            spec.gate.packed.warm_ubc_range(off, len).map_err(|e| {
                                GpuError::InvalidArgument(format!("warm_ubc weights: {e}"))
                            })?;
                        }
                        if let Some((off, len)) = spec.s_contig {
                            spec.gate_s.warm_ubc_range(off, len).map_err(|e| {
                                GpuError::InvalidArgument(format!("warm_ubc scales: {e}"))
                            })?;
                        }
                        Ok(())
                    };
                    #[cfg(feature = "parallel")]
                    if cold_specs.len() > 1 {
                        cold_specs.par_iter().try_for_each(|s| warm_one(s))?;
                    } else {
                        warm_one(cold_specs[0])?;
                    }
                    #[cfg(not(feature = "parallel"))]
                    for s in &cold_specs {
                        warm_one(s)?;
                    }
                    warm_ns = t_warm.map_or(0, |t| t.elapsed().as_nanos() as u64);
                }

                for (eid, _, exp) in nocopy_ready {
                    resolved.insert(eid, exp);
                }
                {
                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    guard.hits += n_ram_hits;
                    guard.misses += n_cold;
                    if prof {
                        guard.prof.alloc_ns += wrap_ns;
                        guard.prof.pread_ns += warm_ns;
                        guard.prof.direct_hits += n_ram_hits;
                        guard.prof.direct_misses += n_cold;
                        guard.prof.fresh_slabs += n_wrapped;
                        guard.prof.pread_bytes += cold_bytes;
                    }
                }
            }

            if slab_or_fallback.is_empty() {
                return Ok(resolved);
            }
            misses = slab_or_fallback;
        }

        // Fast unified-memory direct-DMA parallel `pread` slab path (fallback when `KLEARU_DS41_NOCOPY_MMAP=0`).
        #[cfg(feature = "native-io")]
        if dev.has_unified_host_memory() {
            let mut direct_specs: Vec<(usize, DirectMxfp4ExpertSpec<'_>)> = Vec::new();
            let mut fallback_ids: Vec<usize> = Vec::new();
            for &eid in &misses {
                let cpu_exp = experts[eid].as_ref().unwrap();
                if let Some(spec) = inspect_direct_mxfp4_expert(cpu_exp) {
                    direct_specs.push((eid, spec));
                } else {
                    fallback_ids.push(eid);
                }
            }

            if !direct_specs.is_empty() {
                let prof = ds41_profile_enabled();
                // Select per-expert slab format (`MXFP4`, `Q2`, `T158`, or `Mixed`) and bump
                // touch counters under one lock.
                let t_alloc = if prof { Some(std::time::Instant::now()) } else { None };
                let mut slabs: Vec<(usize, ComputeBuffer, bool)> =
                    Vec::with_capacity(direct_specs.len());
                let mut slab_layouts: Vec<DirectSlabLayout> =
                    Vec::with_capacity(direct_specs.len());
                let mut total_needed: usize = 0;

                let mut n_rec = 0u64;
                let mut n_fresh = 0u64;
                let cur_tick = {
                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let cmode = guard.cache_mode;
                    let n_main = guard.num_main_layers;
                    for &(eid, ref spec) in &direct_specs {
                        let touches = guard.bump_touch((layer_idx, eid));
                        let want_fmt = choose_direct_slab_format(cmode, layer_idx, n_main, touches);
                        let lay = resolve_direct_slab_layout(spec, want_fmt);
                        total_needed = total_needed.saturating_add(lay.slab_bytes);
                        slab_layouts.push(lay);
                    }
                    guard.misses += direct_specs.len() as u64;
                    for _ in 0..direct_specs.len() {
                        guard.record_recent_event(false);
                    }
                    guard.tick += 1;
                    let first_sb = slab_layouts.first().map(|l| l.slab_bytes);
                    if guard.budget_bytes > 0 && total_needed <= guard.budget_bytes {
                        guard.evict_for_bytes_with_pref(total_needed, first_sb, &protected);
                    }
                    for (&(eid, _), lay) in direct_specs.iter().zip(slab_layouts.iter()) {
                        let sb = lay.slab_bytes;
                        if let Some(recycled) = guard.pop_free_slab(sb) {
                            slabs.push((eid, recycled, true));
                            n_rec += 1;
                        } else {
                            // Try one targeted same-size eviction before allocating a fresh wired slab!
                            if guard.budget_bytes > 0
                                && guard.resident_bytes.saturating_add(sb) > guard.budget_bytes
                            {
                                guard.evict_for_bytes_with_pref(sb, Some(sb), &protected);
                            }
                            if let Some(recycled) = guard.pop_free_slab(sb) {
                                slabs.push((eid, recycled, true));
                                n_rec += 1;
                            } else {
                                guard.trim_free_slabs_for_budget(sb);
                                let fresh = dev.alloc_wired(sb)?;
                                slabs.push((eid, fresh, false));
                                n_fresh += 1;
                            }
                        }
                    }
                    guard.tick
                };
                if n_fresh > 0 {
                    dev.commit_wired_residency();
                }
                let alloc_ns = t_alloc.map_or(0, |t| t.elapsed().as_nanos() as u64);

                // 2. Ensure any recycled slabs are no longer referenced by in-flight GPU work.
                let t_idle = if prof { Some(std::time::Instant::now()) } else { None };
                let recycled_refs: Vec<&ComputeBuffer> = slabs
                    .iter()
                    .filter(|(_, _, is_rec)| *is_rec)
                    .map(|(_, b, _)| b)
                    .collect();
                if !recycled_refs.is_empty() {
                    dev.ensure_buffers_idle(&recycled_refs)?;
                }
                let idle_ns = t_idle.map_or(0, |t| t.elapsed().as_nanos() as u64);

                // 3. Parallel direct-DMA `F_NOCACHE` `pread` directly into Metal slabs (~7 GB/s!).
                dev.flush_async();
                let t_pread = if prof { Some(std::time::Instant::now()) } else { None };
                let ptrs: Vec<SendMutPtr> = slabs
                    .iter()
                    .map(|(_, b, _)| {
                        SendMutPtr(
                            b.unified_host_ptr()
                                .expect("unified host memory buffer must expose host ptr"),
                        )
                    })
                    .collect();

                let fill_one = |(&(eid, ref spec), (lay, &ptr)): (
                    &(usize, DirectMxfp4ExpertSpec<'_>),
                    (&DirectSlabLayout, &SendMutPtr),
                )| -> Result<(), GpuError> {
                    if let Some(pf) = slab_prefetcher {
                        if let Some(staged) = pf.take_staged(layer_idx, eid, lay.fmt, lay.slab_bytes) {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    staged.bytes.as_ptr(),
                                    ptr.0,
                                    lay.slab_bytes,
                                );
                            }
                            pf.recycle_staged(staged);
                            return Ok(());
                        }
                    }
                    match lay.fmt {
                        DirectSlabFormat::T158 => unsafe { fill_direct_t158_slab(spec, lay, ptr.0) },
                        DirectSlabFormat::Q2 => unsafe {
                            fill_direct_q2_slab(spec, lay.s_dst_base, ptr.0)
                        },
                        DirectSlabFormat::MxFp4 => unsafe { fill_direct_mxfp4_slab(spec, ptr.0) },
                    }
                };

                #[cfg(feature = "parallel")]
                let io_res: Result<(), GpuError> = if direct_specs.len() > 1 {
                    direct_specs
                        .par_iter()
                        .zip(slab_layouts.par_iter().zip(ptrs.par_iter()))
                        .try_for_each(fill_one)
                } else {
                    fill_one((&direct_specs[0], (&slab_layouts[0], &ptrs[0])))
                };
                #[cfg(not(feature = "parallel"))]
                let io_res: Result<(), GpuError> = {
                    let mut r = Ok(());
                    for item in direct_specs.iter().zip(slab_layouts.iter().zip(ptrs.iter())) {
                        if let Err(e) = fill_one(item) {
                            r = Err(e);
                            break;
                        }
                    }
                    r
                };
                io_res?;
                let pread_ns = t_pread.map_or(0, |t| t.elapsed().as_nanos() as u64);

                // 4. Slice zero-copy sub-buffer views and insert into S3-FIFO / Zipfian LRU pool.
                let t_build = if prof { Some(std::time::Instant::now()) } else { None };
                let n_direct = direct_specs.len() as u64;
                let mut built: Vec<(usize, Arc<GpuDeepseekExpert>, ComputeBuffer, usize)> =
                    Vec::with_capacity(direct_specs.len());
                for (((eid, spec), lay), (_, slab, _)) in direct_specs
                    .into_iter()
                    .zip(slab_layouts.into_iter())
                    .zip(slabs.into_iter())
                {
                    let gpu_exp = match lay.fmt {
                        DirectSlabFormat::T158 => {
                            Arc::new(build_t158_expert_from_slab(&spec, &lay, &slab)?)
                        }
                        DirectSlabFormat::Q2 => {
                            Arc::new(build_q2_expert_from_slab(&spec, lay.w_offs, lay.s_offs, &slab)?)
                        }
                        DirectSlabFormat::MxFp4 => Arc::new(build_expert_from_slab(&spec, &slab)?),
                    };
                    let bytes = slab.len_bytes().max(1);
                    built.push((eid, gpu_exp, slab, bytes));
                }
                let build_ns = t_build.map_or(0, |t| t.elapsed().as_nanos() as u64);

                {
                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    if prof {
                        guard.prof.alloc_ns += alloc_ns;
                        guard.prof.idle_ns += idle_ns;
                        guard.prof.pread_ns += pread_ns;
                        guard.prof.build_ns += build_ns;
                        guard.prof.direct_misses += n_direct;
                        guard.prof.recycled_slabs += n_rec;
                        guard.prof.fresh_slabs += n_fresh;
                        guard.prof.pread_bytes += total_needed as u64;
                    }
                    for (eid, gpu_exp, slab, bytes) in built {
                        resolved.insert(eid, Arc::clone(&gpu_exp));
                        guard.insert_entry_s3fifo(
                            (layer_idx, eid),
                            gpu_exp,
                            Some(slab),
                            bytes,
                            cur_tick,
                            false,
                            false,
                            &protected,
                        );
                    }
                }
            }

            if !fallback_ids.is_empty() {
                let t_fb = if ds41_profile_enabled() {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                let n_fb = fallback_ids.len() as u64;
                for eid in fallback_ids {
                    if let Some(Some(ref cpu_exp)) = experts.get(eid) {
                        let exp = guard.get_or_upload(dev, layer_idx, eid, cpu_exp)?;
                        resolved.insert(eid, exp);
                    }
                }
                if let Some(t) = t_fb {
                    guard.prof.fallback_ns += t.elapsed().as_nanos() as u64;
                    guard.prof.fallback_misses += n_fb;
                }
            }
            if ds41_profile_enabled() {
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                guard.prof.direct_hits += (resolved.len().saturating_sub(misses.len())) as u64;
            }
            return Ok(resolved);
        }

        // Standard non-unified fallback.
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        for eid in misses {
            if let Some(Some(ref cpu_exp)) = experts.get(eid) {
                let exp = guard.get_or_upload(dev, layer_idx, eid, cpu_exp)?;
                resolved.insert(eid, exp);
            }
        }
        Ok(resolved)
    }

    /// Batch pre-warm up to `entries.len()` hot experts into the Main Hot Pool (`force_main = true`)
    /// without exceeding `target_bytes`, using parallel Rayon `F_NOCACHE` `pread` (or `.kdsx` sidecar).
    fn prewarm_batch(
        pool: &Mutex<Self>,
        dev: &ComputeDevice,
        layer_experts: &[Vec<Option<DeepseekExpertMlp>>],
        entries: &[(usize, usize, u64, usize)],
        target_bytes: usize,
    ) -> Result<usize, GpuError> {
        let mut to_load: Vec<(usize, usize, usize)> = Vec::with_capacity(entries.len());
        let (cache_mode, num_main_layers, sidecar_opt) = {
            let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            if guard.resident_bytes >= target_bytes {
                return Ok(0);
            }
            for &(l_idx, eid, _hits, rank) in entries {
                if guard.entries.contains_key(&(l_idx, eid)) {
                    continue;
                }
                if layer_experts
                    .get(l_idx)
                    .and_then(|v| v.get(eid))
                    .and_then(Option::as_ref)
                    .is_some()
                {
                    to_load.push((l_idx, eid, rank));
                }
            }
            (guard.cache_mode, guard.num_main_layers, guard.sidecar.clone())
        };
        if to_load.is_empty() {
            return Ok(0);
        }

        // Unified-memory direct-DMA / sidecar parallel prewarm path!
        #[cfg(feature = "native-io")]
        if dev.has_unified_host_memory() {
            enum PrewarmItem<'a> {
                Sidecar {
                    l_idx: usize,
                    eid: usize,
                    entry: Ds41SidecarEntry,
                    fmt: SidecarFormat,
                    cpu_exp: &'a DeepseekExpertMlp,
                },
                Direct {
                    l_idx: usize,
                    eid: usize,
                    spec: DirectMxfp4ExpertSpec<'a>,
                    lay: DirectSlabLayout,
                },
            }

            let mut items: Vec<PrewarmItem<'_>> = Vec::with_capacity(to_load.len());
            let mut fallback: Vec<(usize, usize)> = Vec::new();
            for &(l_idx, eid, rank) in &to_load {
                let cpu_exp = layer_experts[l_idx][eid].as_ref().unwrap();
                if l_idx < num_main_layers {
                    if let Some(ref sc) = sidecar_opt {
                        if let Some(entry) = sc.get_entry(l_idx, eid) {
                            items.push(PrewarmItem::Sidecar {
                                l_idx,
                                eid,
                                entry,
                                fmt: sc.format(),
                                cpu_exp,
                            });
                            continue;
                        }
                    }
                }
                if let Some(spec) = inspect_direct_mxfp4_expert(cpu_exp) {
                    // In Mixed mode, top-16 hottest experts per middle layer get Q2 (`touches=4`),
                    // ranks 16+ get compact T158 (`touches=1`) -> automatic hot=Q2 / warm=T158!
                    let synthetic_touches = if rank < 16 { 4 } else { 1 };
                    let want = choose_direct_slab_format(
                        cache_mode,
                        l_idx,
                        num_main_layers,
                        synthetic_touches,
                    );
                    let lay = resolve_direct_slab_layout(&spec, want);
                    items.push(PrewarmItem::Direct {
                        l_idx,
                        eid,
                        spec,
                        lay,
                    });
                } else {
                    fallback.push((l_idx, eid));
                }
            }

            let mut loaded_count = 0usize;
            if !items.is_empty() {
                let mut slabs: Vec<ComputeBuffer> = Vec::with_capacity(items.len());
                let mut kept_items: Vec<PrewarmItem<'_>> = Vec::with_capacity(items.len());
                let mut n_fresh = 0u64;
                let cur_tick = {
                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let mut projected = guard.resident_bytes;
                    guard.tick += 1;
                    for item in items {
                        let sb = match &item {
                            PrewarmItem::Sidecar { entry, .. } => entry.slab_bytes as usize,
                            PrewarmItem::Direct { lay, .. } => lay.slab_bytes,
                        };
                        if projected.saturating_add(sb) > target_bytes {
                            break;
                        }
                        if let Some(rec) = guard.pop_free_slab(sb) {
                            slabs.push(rec);
                        } else {
                            guard.trim_free_slabs_for_budget(sb);
                            slabs.push(dev.alloc_wired(sb)?);
                            n_fresh += 1;
                        }
                        projected = projected.saturating_add(sb);
                        kept_items.push(item);
                    }
                    guard.tick
                };
                if n_fresh > 0 {
                    dev.commit_wired_residency();
                }

                if !kept_items.is_empty() {
                    let ptrs: Vec<SendMutPtr> = slabs
                        .iter()
                        .map(|b| {
                            SendMutPtr(
                                b.unified_host_ptr()
                                    .expect("unified host memory buffer must expose host ptr"),
                            )
                        })
                        .collect();

                    let fill_item = |(item, &ptr): (&PrewarmItem<'_>, &SendMutPtr)| -> Result<(), GpuError> {
                        match item {
                            PrewarmItem::Sidecar { entry, .. } => {
                                let sc = sidecar_opt.as_ref().unwrap();
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(ptr.0, entry.slab_bytes as usize)
                                };
                                sc.pread_slab_into(entry, dst).map_err(|e| {
                                    GpuError::InvalidArgument(format!("prewarm sidecar pread: {e}"))
                                })
                            }
                            PrewarmItem::Direct { spec, lay, .. } => match lay.fmt {
                                DirectSlabFormat::T158 => unsafe {
                                    fill_direct_t158_slab(spec, lay, ptr.0)
                                },
                                DirectSlabFormat::Q2 => unsafe {
                                    fill_direct_q2_slab(spec, lay.s_dst_base, ptr.0)
                                },
                                DirectSlabFormat::MxFp4 => unsafe {
                                    fill_direct_mxfp4_slab(spec, ptr.0)
                                },
                            },
                        }
                    };

                    #[cfg(feature = "parallel")]
                    if kept_items.len() > 1 {
                        kept_items
                            .par_iter()
                            .zip(ptrs.par_iter())
                            .try_for_each(fill_item)?;
                    } else {
                        fill_item((&kept_items[0], &ptrs[0]))?;
                    }
                    #[cfg(not(feature = "parallel"))]
                    for pair in kept_items.iter().zip(ptrs.iter()) {
                        fill_item(pair)?;
                    }

                    let mut built = Vec::with_capacity(kept_items.len());
                    for (item, slab) in kept_items.into_iter().zip(slabs.into_iter()) {
                        let (l_idx, eid, gpu_exp) = match item {
                            PrewarmItem::Sidecar {
                                l_idx,
                                eid,
                                entry,
                                fmt,
                                cpu_exp,
                            } => (
                                l_idx,
                                eid,
                                Arc::new(build_expert_from_sidecar_slab(cpu_exp, fmt, &entry, &slab)?),
                            ),
                            PrewarmItem::Direct {
                                l_idx,
                                eid,
                                spec,
                                lay,
                            } => {
                                let e = match lay.fmt {
                                    DirectSlabFormat::T158 => {
                                        Arc::new(build_t158_expert_from_slab(&spec, &lay, &slab)?)
                                    }
                                    DirectSlabFormat::Q2 => Arc::new(build_q2_expert_from_slab(
                                        &spec, lay.w_offs, lay.s_offs, &slab,
                                    )?),
                                    DirectSlabFormat::MxFp4 => {
                                        Arc::new(build_expert_from_slab(&spec, &slab)?)
                                    }
                                };
                                (l_idx, eid, e)
                            }
                        };
                        let bytes = slab.len_bytes().max(1);
                        built.push((l_idx, eid, gpu_exp, slab, bytes));
                    }

                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let empty = HashSet::new();
                    for (l_idx, eid, gpu_exp, slab, bytes) in built {
                        if guard.entries.contains_key(&(l_idx, eid)) {
                            continue;
                        }
                        if guard.resident_bytes.saturating_add(bytes) > target_bytes {
                            break;
                        }
                        if guard.insert_entry_s3fifo(
                            (l_idx, eid),
                            gpu_exp,
                            Some(slab),
                            bytes,
                            cur_tick,
                            false,
                            true,
                            &empty,
                        ) {
                            loaded_count += 1;
                        }
                    }
                }
            }

            if !fallback.is_empty() {
                let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                let empty = HashSet::new();
                for (l_idx, eid) in fallback {
                    if guard.entries.contains_key(&(l_idx, eid))
                        || guard.resident_bytes >= target_bytes
                    {
                        continue;
                    }
                    let cpu_exp = layer_experts[l_idx][eid].as_ref().unwrap();
                    let gpu_exp = Arc::new(GpuDeepseekExpert::from_cpu(dev, cpu_exp)?);
                    let bytes = gpu_exp.memory_bytes().max(1);
                    if guard.resident_bytes.saturating_add(bytes) > target_bytes {
                        break;
                    }
                    guard.tick += 1;
                    let cur_tick = guard.tick;
                    if guard.insert_entry_s3fifo(
                        (l_idx, eid),
                        gpu_exp,
                        None,
                        bytes,
                        cur_tick,
                        false,
                        true,
                        &empty,
                    ) {
                        loaded_count += 1;
                    }
                }
            }
            return Ok(loaded_count);
        }

        // Standard non-unified fallback prewarm.
        let mut loaded_count = 0usize;
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let empty = HashSet::new();
        for (l_idx, eid, _) in to_load {
            if guard.entries.contains_key(&(l_idx, eid)) || guard.resident_bytes >= target_bytes {
                continue;
            }
            let cpu_exp = layer_experts[l_idx][eid].as_ref().unwrap();
            let gpu_exp = Arc::new(GpuDeepseekExpert::from_cpu(dev, cpu_exp)?);
            let bytes = gpu_exp.memory_bytes().max(1);
            if guard.resident_bytes.saturating_add(bytes) > target_bytes {
                break;
            }
            guard.tick += 1;
            let cur_tick = guard.tick;
            if guard.insert_entry_s3fifo(
                (l_idx, eid),
                gpu_exp,
                None,
                bytes,
                cur_tick,
                false,
                true,
                &empty,
            ) {
                loaded_count += 1;
            }
        }
        Ok(loaded_count)
    }

    /// Ensure `(layer_idx, expert_id)` is resident in VRAM and pinned against eviction.
    /// Returns `true` if successfully pinned within `budget_bytes`.
    fn pin_expert(
        &mut self,
        dev: &ComputeDevice,
        layer_idx: usize,
        expert_id: usize,
        cpu_exp: &DeepseekExpertMlp,
    ) -> Result<bool, GpuError> {
        if self.budget_bytes == 0 {
            return Ok(false);
        }
        let key = (layer_idx, expert_id);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.pinned = true;
            if entry.in_probation {
                entry.in_probation = false;
                self.probation_bytes = self.probation_bytes.saturating_sub(entry.bytes);
            }
            return Ok(true);
        }
        let gpu_exp = Arc::new(GpuDeepseekExpert::from_cpu(dev, cpu_exp)?);
        let bytes = gpu_exp.memory_bytes().max(1);
        if bytes > self.budget_bytes {
            return Ok(false);
        }
        self.tick += 1;
        let cur_tick = self.tick;
        let empty = HashSet::new();
        Ok(self.insert_entry_s3fifo(key, gpu_exp, None, bytes, cur_tick, true, true, &empty))
    }

    pub fn unpin_all(&mut self) {
        for entry in self.entries.values_mut() {
            entry.pinned = false;
        }
    }

    /// Returns `true` when `(layer_idx, expert_id)` is currently resident in GPU VRAM.
    #[inline]
    pub fn contains(&self, layer_idx: usize, expert_id: usize) -> bool {
        self.entries.contains_key(&(layer_idx, expert_id))
    }

    /// Return the set of currently VRAM-resident expert IDs for `layer_idx`.
    pub fn resident_expert_ids_for_layer(&self, layer_idx: usize) -> HashSet<usize> {
        self.entries
            .keys()
            .filter_map(|&(l, e)| if l == layer_idx { Some(e) } else { None })
            .collect()
    }

    /// Fetch `(layer_idx, expert_id)` ONLY if already resident in VRAM (zero SSD I/O / upload).
    fn get_if_resident(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
    ) -> Option<Arc<GpuDeepseekExpert>> {
        self.record_entry_hit((layer_idx, expert_id))
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.free_slabs.clear();
        self.resident_bytes = 0;
        self.probation_bytes = 0;
        self.recent_events.clear();
        self.recent_hits = 0;
    }

    pub fn stats(&self) -> GpuExpertCacheStats {
        let probation_experts = self.entries.values().filter(|e| e.in_probation).count();
        GpuExpertCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            resident_experts: self.entries.len(),
            resident_bytes: self.resident_bytes,
            budget_bytes: self.budget_bytes,
            promotions: self.promotions,
            probation_experts,
            cache_mode: self.cache_mode,
        }
    }
}

fn upload_bf16_slice(dev: &ComputeDevice, slice: &[bf16]) -> Result<ComputeBuffer, GpuError> {
    let mut raw = Vec::with_capacity(checked_mul(slice.len(), 2, "bf16 slice bytes")?);
    for &v in slice {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    dev.upload_bytes(&raw)
}

fn upload_bf16_store(
    dev: &ComputeDevice,
    store: &ContiguousBf16WeightStore,
) -> Result<ComputeBuffer, GpuError> {
    let rows = store.num_rows();
    let cols = store.row_dim();
    let mut raw = Vec::with_capacity(checked_mul(
        checked_mul(rows, cols, "bf16 store elems")?,
        2,
        "bf16 store bytes",
    )?);
    for r in 0..rows {
        for &v in store.row(r) {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    dev.upload_bytes(&raw)
}

#[allow(clippy::too_many_arguments)]
fn add_delta_factors(
    a_bank: &DeltaFactorBank,
    b_bank: &DeltaFactorBank,
    num_experts: usize,
    rank: usize,
    out_f: usize,
    in_f: usize,
    expert_id: usize,
    x: &[f32],
    alpha: f32,
    out: &mut [f32],
) {
    if rank == 0 || alpha == 0.0 || expert_id >= num_experts {
        return;
    }
    let col_base = expert_id * rank;
    for j in 0..rank {
        let col_idx = col_base + j;
        let coeff = alpha
            * match b_bank {
                DeltaFactorBank::Bf16(v) => {
                    bf16_dot_f32_simd(&v[col_idx * in_f..(col_idx + 1) * in_f], x)
                }
                DeltaFactorBank::Int8 { data, scales } => {
                    let sc = scales[col_idx];
                    if sc == 0.0 {
                        0.0
                    } else {
                        let slice = &data[col_idx * in_f..(col_idx + 1) * in_f];
                        let mut sum = 0.0f32;
                        for (&q, &xv) in slice.iter().zip(x.iter()) {
                            sum += (q as f32) * xv;
                        }
                        sum * sc
                    }
                }
            };
        if coeff != 0.0 {
            match a_bank {
                DeltaFactorBank::Bf16(v) => {
                    bf16_axpy_f32_simd(out, &v[col_idx * out_f..(col_idx + 1) * out_f], coeff);
                }
                DeltaFactorBank::Int8 { data, scales } => {
                    let eff = coeff * scales[col_idx];
                    if eff != 0.0 {
                        let slice = &data[col_idx * out_f..(col_idx + 1) * out_f];
                        for (dst, &q) in out.iter_mut().zip(slice.iter()) {
                            *dst += eff * (q as f32);
                        }
                    }
                }
            }
        }
    }
}

/// Native GPU Tier-C Grassmann-Tucker SwiGLU MoE layer:
/// 5 shared orthonormal BF16 bases live on GPU (`v_in`, `u_gate`, `u_up`, `v_mid`, `u_down`),
/// paired with compact INT8/BF16 per-expert [`TuckerCoreBank`]s with ZERO 2× duplication!
#[derive(Debug)]
struct GpuGrassmannTuckerMoe {
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    r_in: usize,
    r_mid: usize,
    r_mid_down: usize,
    r_out_down: usize,
    swiglu_limit: f32,
    v_in: ComputeBuffer,
    u_gate: ComputeBuffer,
    u_up: ComputeBuffer,
    v_mid: ComputeBuffer,
    u_down: ComputeBuffer,
    gate_cores: TuckerCoreBank,
    up_cores: TuckerCoreBank,
    down_cores: TuckerCoreBank,
}

impl GpuGrassmannTuckerMoe {
    fn from_cpu(
        dev: &ComputeDevice,
        gt: &GrassmannTuckerSwiGluMoe,
        swiglu_limit: f32,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            hidden_size: gt.hidden_size,
            intermediate_size: gt.intermediate_size,
            num_experts: gt.num_experts,
            r_in: gt.r_in,
            r_mid: gt.r_mid,
            r_mid_down: gt.r_mid_down,
            r_out_down: gt.r_out_down,
            swiglu_limit,
            v_in: upload_bf16_slice(dev, gt.v_in())?,
            u_gate: upload_bf16_slice(dev, gt.u_gate())?,
            u_up: upload_bf16_slice(dev, gt.u_up())?,
            v_mid: upload_bf16_slice(dev, gt.v_mid())?,
            u_down: upload_bf16_slice(dev, gt.u_down())?,
            gate_cores: gt.gate_cores().clone(),
            up_cores: gt.up_cores().clone(),
            down_cores: gt.down_cores().clone(),
        })
    }

    fn memory_bytes(&self) -> usize {
        self.v_in.len_bytes()
            + self.u_gate.len_bytes()
            + self.u_up.len_bytes()
            + self.v_mid.len_bytes()
            + self.u_down.len_bytes()
            + self.gate_cores.memory_bytes()
            + self.up_cores.memory_bytes()
            + self.down_cores.memory_bytes()
    }

    /// Accumulate Grassmann-Tucker routed SwiGLU output directly into `out[seq, hidden_size]`
    /// (`add_c = true`), executing `v_in` and `u_down` ONCE per sequence on GPU!
    fn forward_into_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        routed_per_tok: &[Vec<(usize, f32)>],
    ) -> Result<(), GpuError> {
        let d = self.hidden_size;
        let m = self.intermediate_size;
        if seq == 0
            || d == 0
            || m == 0
            || self.r_in == 0
            || self.r_mid == 0
            || self.r_mid_down == 0
            || self.r_out_down == 0
        {
            return Ok(());
        }

        let mut assignments: Vec<(usize, usize, f32)> = Vec::new();
        for (t, routed) in routed_per_tok.iter().enumerate().take(seq) {
            for &(exp_id, alpha) in routed {
                if exp_id < self.num_experts && alpha != 0.0 {
                    assignments.push((t, exp_id, alpha));
                }
            }
        }
        if assignments.is_empty() {
            return Ok(());
        }

        // 1. Project x into shared input subspace ONCE on GPU: z_in[seq, r_in] = x @ v_in^T.
        let z_in_gpu = dev.alloc(checked_mul(
            checked_mul(seq, self.r_in, "gt z_in elems")?,
            2,
            "gt z_in bytes",
        )?)?;
        dev.sgemm_bf16_nt(x, &self.v_in, &z_in_gpu, seq, self.r_in, d, None, false)?;
        let z_in_host = dev.download_bf16_as_f32(&z_in_gpu, seq * self.r_in)?;

        // 2. Active expert core contractions + GPU shared basis lifting & clamped SwiGLU.
        const CHUNK_ACT: usize = 256;
        let max_cnt = assignments.len().min(CHUNK_ACT);
        let g_gpu = dev.alloc(checked_mul(checked_mul(max_cnt, m, "gt g elems")?, 2, "gt g b")?)?;
        let u_gpu = dev.alloc(checked_mul(checked_mul(max_cnt, m, "gt u elems")?, 2, "gt u b")?)?;
        let h_gpu = dev.alloc(checked_mul(checked_mul(max_cnt, m, "gt h elems")?, 2, "gt h b")?)?;
        let z_mid_gpu = dev.alloc(checked_mul(
            checked_mul(max_cnt, self.r_mid_down, "gt z_mid elems")?,
            2,
            "gt z_mid b",
        )?)?;

        let mut c_down_host = vec![0.0f32; seq * self.r_out_down];
        let r_in = self.r_in;
        let r_mid = self.r_mid;
        let r_mid_down = self.r_mid_down;
        let r_out_down = self.r_out_down;

        for chunk in assignments.chunks(CHUNK_ACT) {
            let cnt = chunk.len();
            let mut c_gate_host = vec![0.0f32; cnt * r_mid];
            let mut c_up_host = vec![0.0f32; cnt * r_mid];

            #[cfg(feature = "parallel")]
            if cnt >= 4 {
                c_gate_host
                    .par_chunks_mut(r_mid)
                    .zip(c_up_host.par_chunks_mut(r_mid))
                    .enumerate()
                    .for_each(|(j, (cg, cu))| {
                        let (t, exp_id, _) = chunk[j];
                        let z_t = &z_in_host[t * r_in..(t + 1) * r_in];
                        self.gate_cores.matvec(exp_id, z_t, cg);
                        self.up_cores.matvec(exp_id, z_t, cu);
                    });
            } else {
                for (j, &(t, exp_id, _)) in chunk.iter().enumerate() {
                    let z_t = &z_in_host[t * r_in..(t + 1) * r_in];
                    self.gate_cores
                        .matvec(exp_id, z_t, &mut c_gate_host[j * r_mid..(j + 1) * r_mid]);
                    self.up_cores
                        .matvec(exp_id, z_t, &mut c_up_host[j * r_mid..(j + 1) * r_mid]);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (j, &(t, exp_id, _)) in chunk.iter().enumerate() {
                let z_t = &z_in_host[t * r_in..(t + 1) * r_in];
                self.gate_cores
                    .matvec(exp_id, z_t, &mut c_gate_host[j * r_mid..(j + 1) * r_mid]);
                self.up_cores
                    .matvec(exp_id, z_t, &mut c_up_host[j * r_mid..(j + 1) * r_mid]);
            }

            let c_gate_gpu = dev.upload_f32_as_bf16(&c_gate_host)?;
            let c_up_gpu = dev.upload_f32_as_bf16(&c_up_host)?;
            dev.sgemm_bf16_nt(&c_gate_gpu, &self.u_gate, &g_gpu, cnt, m, r_mid, None, false)?;
            dev.sgemm_bf16_nt(&c_up_gpu, &self.u_up, &u_gpu, cnt, m, r_mid, None, false)?;
            dev.swiglu_clamped_bf16(&g_gpu, &u_gpu, &h_gpu, cnt * m, self.swiglu_limit)?;
            dev.sgemm_bf16_nt(&h_gpu, &self.v_mid, &z_mid_gpu, cnt, r_mid_down, m, None, false)?;
            let z_mid_host = dev.download_bf16_as_f32(&z_mid_gpu, cnt * r_mid_down)?;

            for (j, &(t, exp_id, alpha)) in chunk.iter().enumerate() {
                self.down_cores.matvec_add_scaled(
                    exp_id,
                    &z_mid_host[j * r_mid_down..(j + 1) * r_mid_down],
                    alpha,
                    &mut c_down_host[t * r_out_down..(t + 1) * r_out_down],
                );
            }
        }

        // 3. Lift accumulated down-core projections ONCE on GPU directly into `out` (`add_c = true`).
        let c_down_gpu = dev.upload_f32_as_bf16(&c_down_host)?;
        dev.sgemm_bf16_nt(&c_down_gpu, &self.u_down, out, seq, d, r_out_down, None, true)
    }
}

/// Native GPU Tier-C Shared-Centroid + Low-Rank Delta-MoE layer:
/// 3 shared BF16 centroids live on GPU (`base_gate`, `base_up`, `base_down`), paired with
/// compact INT8/BF16 low-rank per-expert delta factors (`DeltaFactorBank`) with ZERO centroid duplication!
#[derive(Debug)]
struct GpuSharedBaseDeltaMoe {
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    rank: usize,
    swiglu_limit: f32,
    base_gate: ComputeBuffer,
    base_up: ComputeBuffer,
    base_down: ComputeBuffer,
    gate_a: DeltaFactorBank,
    gate_b: DeltaFactorBank,
    up_a: DeltaFactorBank,
    up_b: DeltaFactorBank,
    down_a: DeltaFactorBank,
    down_b: DeltaFactorBank,
}

impl GpuSharedBaseDeltaMoe {
    fn from_cpu(
        dev: &ComputeDevice,
        dm: &SharedBaseDeltaSwiGluMoe,
        swiglu_limit: f32,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            hidden_size: dm.hidden_size,
            intermediate_size: dm.intermediate_size,
            num_experts: dm.num_experts,
            rank: dm.rank,
            swiglu_limit,
            base_gate: upload_bf16_store(dev, dm.gate.base())?,
            base_up: upload_bf16_store(dev, dm.up.base())?,
            base_down: upload_bf16_store(dev, dm.down.base())?,
            gate_a: dm.gate.a_factors().clone(),
            gate_b: dm.gate.b_factors().clone(),
            up_a: dm.up.a_factors().clone(),
            up_b: dm.up.b_factors().clone(),
            down_a: dm.down.a_factors().clone(),
            down_b: dm.down.b_factors().clone(),
        })
    }

    fn memory_bytes(&self) -> usize {
        self.base_gate.len_bytes()
            + self.base_up.len_bytes()
            + self.base_down.len_bytes()
            + self.gate_a.memory_bytes()
            + self.gate_b.memory_bytes()
            + self.up_a.memory_bytes()
            + self.up_b.memory_bytes()
            + self.down_a.memory_bytes()
            + self.down_b.memory_bytes()
    }

    /// Compute the 3 shared centroids ONCE on GPU, add compact rank-`r` expert deltas,
    /// apply GPU `swiglu_clamped_bf16`, and accumulate directly into `out[seq, hidden_size]`.
    fn forward_into_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        routed_per_tok: &[Vec<(usize, f32)>],
    ) -> Result<(), GpuError> {
        let d = self.hidden_size;
        let m = self.intermediate_size;
        if seq == 0 || d == 0 || m == 0 {
            return Ok(());
        }

        let mut assignments: Vec<(usize, usize, f32)> = Vec::new();
        for (t, routed) in routed_per_tok.iter().enumerate().take(seq) {
            for &(exp_id, alpha) in routed {
                if exp_id < self.num_experts && alpha != 0.0 {
                    assignments.push((t, exp_id, alpha));
                }
            }
        }
        if assignments.is_empty() {
            return Ok(());
        }

        // 1. Shared base gate & up projections ONCE on GPU: [seq, inter].
        let base_bytes = checked_mul(checked_mul(seq, m, "delta base elems")?, 2, "delta base b")?;
        let g_bar_gpu = dev.alloc(base_bytes)?;
        let u_bar_gpu = dev.alloc(base_bytes)?;
        dev.sgemm_bf16_nt(x, &self.base_gate, &g_bar_gpu, seq, m, d, None, false)?;
        dev.sgemm_bf16_nt(x, &self.base_up, &u_bar_gpu, seq, m, d, None, false)?;

        let x_host = dev.download_bf16_as_f32(x, seq * d)?;
        let g_bar_host = dev.download_bf16_as_f32(&g_bar_gpu, seq * m)?;
        let u_bar_host = dev.download_bf16_as_f32(&u_bar_gpu, seq * m)?;

        const CHUNK_ACT: usize = 256;
        let max_cnt = assignments.len().min(CHUNK_ACT);
        let h_gpu = dev.alloc(checked_mul(checked_mul(max_cnt, m, "delta h elems")?, 2, "delta h b")?)?;

        let mut h_weighted_sum = vec![0.0f32; seq * m];
        let mut delta_down = vec![0.0f32; seq * d];

        for chunk in assignments.chunks(CHUNK_ACT) {
            let cnt = chunk.len();
            let mut g_chunk = vec![0.0f32; cnt * m];
            let mut u_chunk = vec![0.0f32; cnt * m];

            for (j, &(t, exp_id, _)) in chunk.iter().enumerate() {
                let x_t = &x_host[t * d..(t + 1) * d];
                let gk = &mut g_chunk[j * m..(j + 1) * m];
                let uk = &mut u_chunk[j * m..(j + 1) * m];
                gk.copy_from_slice(&g_bar_host[t * m..(t + 1) * m]);
                uk.copy_from_slice(&u_bar_host[t * m..(t + 1) * m]);
                add_delta_factors(
                    &self.gate_a,
                    &self.gate_b,
                    self.num_experts,
                    self.rank,
                    m,
                    d,
                    exp_id,
                    x_t,
                    1.0,
                    gk,
                );
                add_delta_factors(
                    &self.up_a,
                    &self.up_b,
                    self.num_experts,
                    self.rank,
                    m,
                    d,
                    exp_id,
                    x_t,
                    1.0,
                    uk,
                );
            }

            let g_gpu = dev.upload_f32_as_bf16(&g_chunk)?;
            let u_gpu = dev.upload_f32_as_bf16(&u_chunk)?;
            dev.swiglu_clamped_bf16(&g_gpu, &u_gpu, &h_gpu, cnt * m, self.swiglu_limit)?;
            let h_chunk = dev.download_bf16_as_f32(&h_gpu, cnt * m)?;

            for (j, &(t, exp_id, alpha)) in chunk.iter().enumerate() {
                let hk = &h_chunk[j * m..(j + 1) * m];
                axpy_simd(&mut h_weighted_sum[t * m..(t + 1) * m], hk, alpha);
                add_delta_factors(
                    &self.down_a,
                    &self.down_b,
                    self.num_experts,
                    self.rank,
                    d,
                    m,
                    exp_id,
                    hk,
                    alpha,
                    &mut delta_down[t * d..(t + 1) * d],
                );
            }
        }

        // 2. Shared base down projection ONCE on GPU (`add_c = true`) + rank-r down delta!
        let h_wsum_gpu = dev.upload_f32_as_bf16(&h_weighted_sum)?;
        dev.sgemm_bf16_nt(&h_wsum_gpu, &self.base_down, out, seq, d, m, None, true)?;
        let delta_down_gpu = dev.upload_f32_as_bf16(&delta_down)?;
        dev.eadd_bf16(out, &delta_down_gpu, seq * d)
    }
}

/// Native GPU Tier-C Hybrid Full-Rank Hot-`Q2_UE8M0` + Low-Rank Cold-`DeltaMoe` layer
/// (100% RAM-resident with zero SSD I/O!).
#[derive(Debug)]
struct GpuHybridHotDeltaMoe {
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    hot_experts: HashMap<usize, GpuDeepseekExpert>,
    cold_index: HashMap<usize, usize>,
    cold_delta: GpuSharedBaseDeltaMoe,
}

impl GpuHybridHotDeltaMoe {
    fn from_cpu(
        dev: &ComputeDevice,
        hhd: &crate::ds41_compress::HybridHotDeltaSwiGluMoe,
        swiglu_limit: f32,
    ) -> Result<Self, GpuError> {
        let mut hot_experts = HashMap::with_capacity(hhd.hot_experts.len());
        let d = hhd.hidden_size;
        let m = hhd.intermediate_size;
        for h in &hhd.hot_experts {
            let gp = dev.upload_bytes(&h.gate_packed)?;
            let gs = dev.upload_bytes(&h.gate_scales)?;
            let up = dev.upload_bytes(&h.up_packed)?;
            let us = dev.upload_bytes(&h.up_scales)?;
            let dp = dev.upload_bytes(&h.down_packed)?;
            let ds = dev.upload_bytes(&h.down_scales)?;
            hot_experts.insert(
                h.expert_id,
                GpuDeepseekExpert {
                    gate_proj: Some(GpuLlmWeight::from_q2_ue8m0_buffers(gp, gs, m, d)),
                    up_proj: Some(GpuLlmWeight::from_q2_ue8m0_buffers(up, us, m, d)),
                    gate_up_proj: None,
                    down_proj: GpuLlmWeight::from_q2_ue8m0_buffers(dp, ds, d, m),
                    swiglu_limit,
                },
            );
        }
        let cold_delta = GpuSharedBaseDeltaMoe::from_cpu(dev, &hhd.cold_delta, swiglu_limit)?;
        Ok(Self {
            hidden_size: d,
            intermediate_size: m,
            num_experts: hhd.num_experts,
            hot_experts,
            cold_index: hhd.cold_index.clone(),
            cold_delta,
        })
    }

    fn memory_bytes(&self) -> usize {
        let hot_b: usize = self.hot_experts.values().map(GpuDeepseekExpert::memory_bytes).sum();
        hot_b + self.cold_delta.memory_bytes()
    }

    fn forward_into_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        routed_per_tok: &[Vec<(usize, f32)>],
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let d = self.hidden_size;
        let mut hot_groups: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        let mut cold_per_tok: Vec<Vec<(usize, f32)>> = vec![Vec::new(); seq];
        let mut any_cold = false;
        for (t, routed) in routed_per_tok.iter().enumerate().take(seq) {
            for &(eid, alpha) in routed {
                if alpha == 0.0 {
                    continue;
                }
                if self.hot_experts.contains_key(&eid) {
                    hot_groups.entry(eid).or_default().push((t, alpha));
                } else if let Some(&c_idx) = self.cold_index.get(&eid) {
                    cold_per_tok[t].push((c_idx, alpha));
                    any_cold = true;
                }
            }
        }
        if any_cold {
            self.cold_delta.forward_into_gpu(dev, x, out, seq, &cold_per_tok)?;
        }
        for (eid, assigns) in hot_groups {
            let Some(exp) = self.hot_experts.get(&eid) else {
                continue;
            };
            if seq == 1 {
                exp.forward_into_gpu_scratch_scaled(dev, x, out, 1, true, assigns[0].1, scratch)?;
            } else {
                let count = assigns.len();
                let idxs: Vec<u32> = assigns.iter().map(|&(t, _)| t as u32).collect();
                let ws: Vec<f32> = assigns.iter().map(|&(_, w)| w).collect();
                let idx_buf = dev.upload_u32(&idxs)?;
                let w_buf = dev.upload_f32(&ws)?;
                dev.moe_gather_rows_bf16(x, &idx_buf, &scratch.moe_x_grp, count, d)?;
                exp.forward_into_gpu_scratch(
                    dev,
                    &scratch.moe_x_grp,
                    &scratch.moe_y_grp,
                    count,
                    false,
                    scratch,
                )?;
                dev.moe_scatter_add_rows_bf16(&scratch.moe_y_grp, &idx_buf, &w_buf, out, count, d)?;
            }
        }
        Ok(())
    }
}

/// Lightweight background NVMe prefetch thread calling `madvise(MADV_WILLNEED)` on
/// Layer `L + 1`'s upcoming routed experts while Layer `L` runs GPU MoE compute.
#[cfg(feature = "native-io")]
struct MoePrefetchWorker {
    tx: Option<std::sync::mpsc::SyncSender<(usize, Vec<usize>)>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "native-io")]
impl std::fmt::Debug for MoePrefetchWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoePrefetchWorker")
            .field("active", &self.tx.is_some())
            .finish()
    }
}

#[cfg(feature = "native-io")]
impl MoePrefetchWorker {
    fn spawn(
        layer_expert_mmaps: Vec<Vec<Vec<crate::weight::safetensors::MmapTensorRef>>>,
    ) -> Option<Self> {
        let has_any = layer_expert_mmaps
            .iter()
            .any(|exps| exps.iter().any(|refs| !refs.is_empty()));
        if !has_any {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<usize>)>(16);
        let handle = std::thread::Builder::new()
            .name("klearu-moe-prefetch".into())
            .spawn(move || {
                while let Ok((layer_idx, expert_ids)) = rx.recv() {
                    if let Some(experts) = layer_expert_mmaps.get(layer_idx) {
                        for eid in expert_ids {
                            if let Some(refs) = experts.get(eid) {
                                for r in refs {
                                    r.advise_willneed();
                                }
                            }
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    #[inline]
    fn enqueue(&self, next_layer_idx: usize, expert_ids: Vec<usize>) {
        if expert_ids.is_empty() {
            return;
        }
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send((next_layer_idx, expert_ids));
        }
    }
}

#[cfg(feature = "native-io")]
impl Drop for MoePrefetchWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Debug)]
enum GpuRoutedExperts {
    /// All routed experts live resident on GPU (MXFP4, FP8, Leech, or BF16).
    Resident(Vec<Option<GpuDeepseekExpert>>),
    /// Routed experts stay in compact host RAM / disk-mmap (`KLEARU_MOE_HOST_OFFLOAD=1`);
    /// active experts promote into a bounded cross-layer VRAM LRU pool (`GpuExpertLruPool`)!
    HostOffload {
        layer_idx: usize,
        experts: Vec<Option<DeepseekExpertMlp>>,
        pool: Arc<Mutex<GpuExpertLruPool>>,
    },
    /// Tier-C `.kds41` Grassmann-Tucker shared Stiefel frames on GPU + compact INT8/BF16 Tucker cores.
    GrassmannTucker(Box<GpuGrassmannTuckerMoe>),
    /// Tier-C `.kds41` Shared-Centroid BF16 bases on GPU + compact low-rank Delta-MoE factors.
    DeltaMoe(Box<GpuSharedBaseDeltaMoe>),
    /// Tier-C `.kds41` Hybrid Full-Rank Hot-Q2 + Low-Rank Cold-DeltaMoe (100% RAM-resident!).
    HybridHotDelta(Box<GpuHybridHotDeltaMoe>),
}

#[derive(Debug)]
struct GpuDeepseekMoe {
    layer_idx: usize,
    router_gate: Option<GpuLlmWeight>,
    e_score_correction_bias: Option<Vec<f32>>,
    routed_experts: GpuRoutedExperts,
    shared_expert: Option<GpuDeepseekExpert>,
    dense_mlp: Option<GpuDeepseekExpert>,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring_func: String,
    n_group: usize,
    topk_group: usize,
    sticky_bonus: f32,
    adaptive_topk_mass: f32,
    cold_skip_thresh: f32,
    cold_min_keep: usize,
    cold_skips: AtomicU64,
    /// Optional domain-specialized per-layer keep mask (`live_mask[eid] == false` => never routed!).
    live_mask: Option<Vec<bool>>,
    freq_tracker: ExpertFrequencyTracker,
    last_routed: Mutex<Vec<usize>>,
}

impl GpuDeepseekMoe {
    #[allow(clippy::too_many_arguments)]
    fn from_cpu(
        dev: &ComputeDevice,
        moe: &DeepseekMoeLayer,
        layer_idx: usize,
        host_offload_pool: Option<Arc<Mutex<GpuExpertLruPool>>>,
        sticky_bonus: f32,
        adaptive_topk_mass: f32,
        cold_skip_thresh: f32,
        cold_min_keep: usize,
    ) -> Result<Self, GpuError> {
        let mut freq_tracker = moe.freq_tracker.clone();
        freq_tracker.ensure_len(moe.routed_experts.len());

        let routed_experts = if let Some(ref gt) = moe.grassmann_compressed {
            freq_tracker.ensure_len(gt.num_experts);
            GpuRoutedExperts::GrassmannTucker(Box::new(GpuGrassmannTuckerMoe::from_cpu(
                dev,
                gt,
                moe.swiglu_limit,
            )?))
        } else if let Some(ref dm) = moe.delta_compressed {
            freq_tracker.ensure_len(dm.num_experts);
            GpuRoutedExperts::DeltaMoe(Box::new(GpuSharedBaseDeltaMoe::from_cpu(
                dev,
                dm,
                moe.swiglu_limit,
            )?))
        } else if let Some(ref hhd) = moe.hybrid_compressed {
            freq_tracker.ensure_len(hhd.num_experts);
            GpuRoutedExperts::HybridHotDelta(Box::new(GpuHybridHotDeltaMoe::from_cpu(
                dev,
                hhd,
                moe.swiglu_limit,
            )?))
        } else if let Some(pool) = host_offload_pool {
            GpuRoutedExperts::HostOffload {
                layer_idx,
                experts: moe.routed_experts.clone(),
                pool,
            }
        } else {
            let mut gpu_exps = Vec::with_capacity(moe.routed_experts.len());
            for opt in &moe.routed_experts {
                gpu_exps.push(
                    opt.as_ref()
                        .map(|e| GpuDeepseekExpert::from_cpu(dev, e))
                        .transpose()?,
                );
            }
            GpuRoutedExperts::Resident(gpu_exps)
        };
        let is_offload = matches!(routed_experts, GpuRoutedExperts::HostOffload { .. });
        let eff_sticky = if is_offload { sticky_bonus.max(0.0) } else { 0.0 };
        let eff_cold_skip = if is_offload {
            cold_skip_thresh.clamp(0.0, 0.45)
        } else {
            0.0
        };
        Ok(Self {
            layer_idx,
            router_gate: moe
                .router_gate
                .as_ref()
                .map(|w| GpuLlmWeight::from_quant_linear(dev, w))
                .transpose()?,
            e_score_correction_bias: moe.e_score_correction_bias.clone(),
            routed_experts,
            shared_expert: moe
                .shared_expert
                .as_ref()
                .map(|e| GpuDeepseekExpert::from_cpu(dev, e))
                .transpose()?,
            dense_mlp: moe
                .dense_mlp
                .as_ref()
                .map(|e| GpuDeepseekExpert::from_cpu(dev, e))
                .transpose()?,
            num_experts_per_tok: moe.num_experts_per_tok,
            routed_scaling_factor: moe.routed_scaling_factor,
            norm_topk_prob: moe.norm_topk_prob,
            scoring_func: moe.scoring_func.clone(),
            n_group: moe.n_group,
            topk_group: moe.topk_group,
            sticky_bonus: eff_sticky,
            adaptive_topk_mass,
            cold_skip_thresh: eff_cold_skip,
            cold_min_keep: cold_min_keep.max(1),
            cold_skips: AtomicU64::new(0),
            live_mask: None,
            freq_tracker,
            last_routed: Mutex::new(Vec::new()),
        })
    }

    fn memory_bytes(&self) -> usize {
        let routed_b = match &self.routed_experts {
            GpuRoutedExperts::Resident(v) => v
                .iter()
                .filter_map(|e| e.as_ref().map(GpuDeepseekExpert::memory_bytes))
                .sum(),
            GpuRoutedExperts::HostOffload { .. } => 0,
            GpuRoutedExperts::GrassmannTucker(gt) => gt.memory_bytes(),
            GpuRoutedExperts::DeltaMoe(dm) => dm.memory_bytes(),
            GpuRoutedExperts::HybridHotDelta(hhd) => hhd.memory_bytes(),
        };
        self.router_gate.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.shared_expert.as_ref().map_or(0, GpuDeepseekExpert::memory_bytes)
            + self.dense_mlp.as_ref().map_or(0, GpuDeepseekExpert::memory_bytes)
            + routed_b
    }

    #[inline]
    fn is_compressed(&self) -> bool {
        matches!(
            self.routed_experts,
            GpuRoutedExperts::GrassmannTucker(_)
                | GpuRoutedExperts::DeltaMoe(_)
                | GpuRoutedExperts::HybridHotDelta(_)
        )
    }

    #[inline]
    fn is_expert_live(&self, exp_id: usize) -> bool {
        if let Some(ref mask) = self.live_mask {
            if !mask.get(exp_id).copied().unwrap_or(false) {
                return false;
            }
        }
        match &self.routed_experts {
            GpuRoutedExperts::Resident(exps) => {
                exps.is_empty() || exps.get(exp_id).is_some_and(Option::is_some)
            }
            GpuRoutedExperts::HostOffload { experts, .. } => {
                experts.is_empty() || experts.get(exp_id).is_some_and(Option::is_some)
            }
            GpuRoutedExperts::GrassmannTucker(gt) => exp_id < gt.num_experts,
            GpuRoutedExperts::DeltaMoe(dm) => exp_id < dm.num_experts,
            GpuRoutedExperts::HybridHotDelta(hhd) => exp_id < hhd.num_experts,
        }
    }

    /// Snapshot resident expert IDs for this layer once (1 fast lock) when soft-sticky routing
    /// or cold-miss weight-thresholded skipping is active under `HostOffload`.
    fn snapshot_sticky_resident(&self) -> Option<HashSet<usize>> {
        if self.sticky_bonus <= 0.0 && self.cold_skip_thresh <= 0.0 {
            return None;
        }
        if let GpuRoutedExperts::HostOffload {
            layer_idx,
            ref pool,
            ..
        } = self.routed_experts
        {
            let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let set = guard.resident_expert_ids_for_layer(layer_idx);
            if set.is_empty() && self.cold_skip_thresh <= 0.0 {
                None
            } else {
                Some(set)
            }
        } else {
            None
        }
    }

    /// Pick up to `max_count` cold (non-VRAM-resident) candidate expert IDs for async NVMe
    /// router-ahead prefetch on this layer (`last_routed` -> hottest Zipfian -> highest bias prior).
    #[cfg(feature = "native-io")]
    fn predict_prefetch_candidates(&self, max_count: usize) -> Vec<usize> {
        let GpuRoutedExperts::HostOffload {
            layer_idx,
            ref experts,
            ref pool,
        } = self.routed_experts
        else {
            return Vec::new();
        };
        if experts.is_empty() || max_count == 0 {
            return Vec::new();
        }
        let resident = {
            let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.resident_expert_ids_for_layer(layer_idx)
        };
        let mut chosen: Vec<usize> = Vec::with_capacity(max_count);
        let mut seen: HashSet<usize> = HashSet::with_capacity(max_count * 2);

        if let Ok(lr) = self.last_routed.lock() {
            for &eid in lr.iter() {
                if chosen.len() >= max_count {
                    break;
                }
                if !resident.contains(&eid) && seen.insert(eid) {
                    chosen.push(eid);
                }
            }
        }
        if chosen.len() < max_count && self.freq_tracker.total_routes() > 0 {
            for (eid, hits) in self.freq_tracker.ranked_hot_experts() {
                if hits == 0 || chosen.len() >= max_count {
                    break;
                }
                if !resident.contains(&eid) && seen.insert(eid) {
                    chosen.push(eid);
                }
            }
        }
        if chosen.len() < max_count {
            if let Some(ref bias) = self.e_score_correction_bias {
                let mut by_bias: Vec<(usize, f32)> = bias
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(e, _)| e < experts.len() && experts[e].is_some())
                    .collect();
                by_bias.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (eid, _) in by_bias {
                    if chosen.len() >= max_count {
                        break;
                    }
                    if !resident.contains(&eid) && seen.insert(eid) {
                        chosen.push(eid);
                    }
                }
            }
        }
        chosen
    }

    /// Exact FP32 DeepSeek-V4.1 routing (`sqrt(softplus(logit))` + auxiliary-loss-free bias),
    /// with optional cache-aware soft-sticky selection bonus (selection ONLY — weights remain exact!)
    /// and optional adaptive top-K cumulative-mass pruning.
    fn route_from_logits(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let resident_opt = self.snapshot_sticky_resident();
        self.route_from_logits_with_resident(logits, resident_opt.as_ref())
    }

    fn route_from_logits_with_resident(
        &self,
        logits: &[f32],
        resident_ids: Option<&HashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        self.route_from_logits_inner(logits, resident_ids, true)
    }

    fn route_from_logits_inner(
        &self,
        logits: &[f32],
        resident_ids: Option<&HashSet<usize>>,
        record_stats: bool,
    ) -> Vec<(usize, f32)> {
        let n_exp = logits.len();
        if n_exp == 0 || self.num_experts_per_tok == 0 {
            return Vec::new();
        }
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
                for (s, &l) in scores.iter_mut().zip(logits.iter()) {
                    let sp = if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
                    *s = sp.max(0.0).sqrt();
                }
            }
        }
        let mut sel_scores = scores.clone();
        if let Some(ref bias) = self.e_score_correction_bias {
            for (s, &b) in sel_scores.iter_mut().zip(bias.iter()) {
                *s += b;
            }
        }
        // Cache-aware soft-sticky bonus applied ONLY to selection score (output weights stay exact).
        if self.sticky_bonus > 0.0 {
            if let Some(res_set) = resident_ids {
                for &e in res_set {
                    if e < sel_scores.len() {
                        sel_scores[e] += self.sticky_bonus;
                    }
                }
            }
        }
        let mut candidates: Vec<(usize, f32)> =
            if self.n_group > 1 && n_exp.is_multiple_of(self.n_group) {
                let per_g = n_exp / self.n_group;
                let mut g_scores: Vec<(usize, f32)> = (0..self.n_group)
                    .map(|g| {
                        let mut gs: Vec<f32> = (g * per_g..(g + 1) * per_g)
                            .filter(|&e| self.is_expert_live(e))
                            .map(|e| sel_scores[e])
                            .collect();
                        if gs.is_empty() {
                            (g, f32::NEG_INFINITY)
                        } else {
                            gs.sort_by(|a, b| b.total_cmp(a));
                            (g, gs.iter().take(2).sum())
                        }
                    })
                    .collect();
                g_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let keep_g = self.topk_group.clamp(1, self.n_group);
                let mut cands = Vec::with_capacity(keep_g * per_g);
                for &(g, gs) in g_scores.iter().take(keep_g) {
                    if gs.is_finite() {
                        for e in g * per_g..(g + 1) * per_g {
                            if self.is_expert_live(e) {
                                cands.push((e, sel_scores[e]));
                            }
                        }
                    }
                }
                if cands.len() < self.num_experts_per_tok {
                    cands = sel_scores
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(e, _)| self.is_expert_live(e))
                        .collect();
                }
                cands
            } else {
                sel_scores
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(e, _)| self.is_expert_live(e))
                    .collect()
            };

        let k = self.num_experts_per_tok.min(candidates.len());
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(k);

        // Optional adaptive top-K cumulative-mass truncation (min_keep = 4.min(k)).
        if self.adaptive_topk_mass > 0.5 && self.adaptive_topk_mass < 1.0 {
            let min_keep = 4usize.min(k);
            if candidates.len() > min_keep {
                let total_topk_score: f32 = candidates.iter().map(|&(e, _)| scores[e]).sum();
                if total_topk_score > 0.0 {
                    let target = self.adaptive_topk_mass * total_topk_score;
                    let mut cum = 0.0f32;
                    let mut keep_n = candidates.len();
                    for (idx, &(e, _)) in candidates.iter().enumerate() {
                        cum += scores[e];
                        let count = idx + 1;
                        if count >= min_keep && cum >= target {
                            keep_n = count;
                            break;
                        }
                    }
                    candidates.truncate(keep_n);
                }
            }
        }

        // Optional cold-miss weight-thresholded skipping: always keep ALL resident experts,
        // skip only cold SSD misses whose normalized router share `< cold_skip_thresh`, while
        // keeping at least `cold_min_keep` experts per token and renormalizing weights below!
        if self.cold_skip_thresh > 0.0 {
            if let Some(res_set) = resident_ids {
                let min_keep = self.cold_min_keep.clamp(1, candidates.len());
                if candidates.len() > min_keep {
                    let total_sc: f32 = candidates.iter().map(|&(e, _)| scores[e]).sum();
                    if total_sc > 0.0 {
                        let inv_tot = 1.0 / total_sc;
                        let mut order: Vec<usize> = (0..candidates.len()).collect();
                        order.sort_by(|&a, &b| {
                            scores[candidates[a].0].total_cmp(&scores[candidates[b].0])
                        });
                        let mut drop_flags = vec![false; candidates.len()];
                        let mut kept = candidates.len();
                        let mut skipped_here = 0u64;
                        for idx in order {
                            if kept <= min_keep {
                                break;
                            }
                            let eid = candidates[idx].0;
                            if res_set.contains(&eid) {
                                continue;
                            }
                            if scores[eid] * inv_tot < self.cold_skip_thresh {
                                drop_flags[idx] = true;
                                kept -= 1;
                                skipped_here += 1;
                            }
                        }
                        if skipped_here > 0 {
                            let mut filtered = Vec::with_capacity(kept);
                            for (idx, item) in candidates.into_iter().enumerate() {
                                if !drop_flags[idx] {
                                    filtered.push(item);
                                }
                            }
                            candidates = filtered;
                            if record_stats {
                                self.cold_skips.fetch_add(skipped_here, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }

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

    fn max_intermediate_size(&self) -> usize {
        let mut mx = 0usize;
        if let Some(ref d) = self.dense_mlp {
            mx = mx.max(d.intermediate_size());
        }
        if let Some(ref s) = self.shared_expert {
            mx = mx.max(s.intermediate_size());
        }
        match &self.routed_experts {
            GpuRoutedExperts::Resident(exps) => {
                for e in exps.iter().flatten() {
                    mx = mx.max(e.intermediate_size());
                }
            }
            GpuRoutedExperts::HostOffload { experts, .. } => {
                for e in experts.iter().flatten() {
                    mx = mx.max(e.down_proj.in_features());
                }
            }
            GpuRoutedExperts::GrassmannTucker(gt) => {
                mx = mx.max(gt.intermediate_size);
            }
            GpuRoutedExperts::DeltaMoe(dm) => {
                mx = mx.max(dm.intermediate_size);
            }
            GpuRoutedExperts::HybridHotDelta(hhd) => {
                mx = mx.max(hhd.intermediate_size);
            }
        }
        mx
    }

    fn usage_stats(&self) -> LayerExpertUsageStats {
        let (total_experts, live_experts) = match &self.routed_experts {
            GpuRoutedExperts::Resident(exps) => {
                (exps.len(), exps.iter().filter(|e| e.is_some()).count())
            }
            GpuRoutedExperts::HostOffload { experts, .. } => {
                (experts.len(), experts.iter().filter(|e| e.is_some()).count())
            }
            GpuRoutedExperts::GrassmannTucker(gt) => (gt.num_experts, gt.num_experts),
            GpuRoutedExperts::DeltaMoe(dm) => (dm.num_experts, dm.num_experts),
            GpuRoutedExperts::HybridHotDelta(hhd) => (hhd.num_experts, hhd.num_experts),
        };
        let ranked = self.freq_tracker.ranked_hot_experts();
        let active_experts_seen = ranked.iter().filter(|&&(_, c)| c > 0).count();
        LayerExpertUsageStats {
            layer_idx: self.layer_idx,
            total_experts,
            live_experts,
            total_routes: self.freq_tracker.total_routes(),
            active_experts_seen,
            top_experts: ranked.into_iter().take(8).collect(),
        }
    }

    /// Fast zero-SSD-miss draft MoE pass for single-token self-speculative decoding:
    /// runs `shared_expert` + top-1 ALREADY-VRAM-RESIDENT routed expert (for `HostOffload`)
    /// or top-1 routed expert (for `Resident`/`GrassmannTucker`/`DeltaMoe`).
    fn forward_draft_into_scratch_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        hidden_size: usize,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let out = &scratch.moe_out;
        let out_bytes = checked_mul(hidden_size, 2, "moe draft out b")?;

        if let Some(ref dense) = self.dense_mlp {
            return dense.forward_into_gpu_scratch(dev, x, out, 1, false, scratch);
        }

        if let Some(ref shared) = self.shared_expert {
            shared.forward_into_gpu_scratch(dev, x, out, 1, false, scratch)?;
        } else {
            dev.memset_zero(out, out_bytes)?;
        }

        let Some(ref gate) = self.router_gate else {
            return Ok(());
        };
        let n_exp = gate.out_features();
        if n_exp == 0 {
            return Ok(());
        }

        gate.forward_into(dev, x, &scratch.router_logits, 1, None, false)?;
        let logits_host = dev.download_bf16_as_f32(&scratch.router_logits, n_exp)?;
        let routed = self.route_from_logits(&logits_host[..n_exp]);
        if routed.is_empty() {
            return Ok(());
        }

        let draft_scale = self.routed_scaling_factor;
        match &self.routed_experts {
            GpuRoutedExperts::HostOffload {
                layer_idx, pool, ..
            } => {
                // Zero SSD misses: execute at most 1 ALREADY-VRAM-RESIDENT routed expert!
                let mut chosen: Option<Arc<GpuDeepseekExpert>> = None;
                {
                    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
                    for &(exp_id, _) in &routed {
                        if let Some(exp) = guard.get_if_resident(*layer_idx, exp_id) {
                            chosen = Some(exp);
                            break;
                        }
                    }
                }
                if let Some(gpu_exp) = chosen {
                    gpu_exp.forward_into_gpu_scratch(
                        dev,
                        x,
                        &scratch.moe_row_a,
                        1,
                        false,
                        scratch,
                    )?;
                    dev.eadd_scaled_bf16(out, &scratch.moe_row_a, draft_scale, hidden_size)?;
                }
            }
            GpuRoutedExperts::Resident(exps) => {
                for &(exp_id, _) in &routed {
                    if let Some(Some(ref exp)) = exps.get(exp_id) {
                        exp.forward_into_gpu_scratch(
                            dev,
                            x,
                            &scratch.moe_row_a,
                            1,
                            false,
                            scratch,
                        )?;
                        dev.eadd_scaled_bf16(out, &scratch.moe_row_a, draft_scale, hidden_size)?;
                        break;
                    }
                }
            }
            GpuRoutedExperts::GrassmannTucker(gt) => {
                let (exp_id, _) = routed[0];
                let one = [vec![(exp_id, draft_scale)]];
                gt.forward_into_gpu(dev, x, out, 1, &one)?;
            }
            GpuRoutedExperts::DeltaMoe(dm) => {
                let (exp_id, _) = routed[0];
                let one = [vec![(exp_id, draft_scale)]];
                dm.forward_into_gpu(dev, x, out, 1, &one)?;
            }
            GpuRoutedExperts::HybridHotDelta(hhd) => {
                let (exp_id, _) = routed[0];
                let one = [vec![(exp_id, draft_scale)]];
                hhd.forward_into_gpu(dev, x, out, 1, &one, scratch)?;
            }
        }
        Ok(())
    }

    /// Zero-alloc MoE forward pass into `scratch.moe_out`:
    /// - Runs `router_gate` FIRST into persistent `scratch.router_logits`, then overlaps GPU
    ///   `shared_expert` execution (`dev.flush_async()`) with parallel Rayon `F_NOCACHE` NVMe
    ///   expert fills (`~7 GB/s`) into recycled unified-memory Metal slabs!
    /// - `seq == 1` (decode): zero `copy_d2d` / zero alloc direct accumulation.
    /// - `seq > 1` (prefill / speculative verify): **Expert-Grouped Batched GEMM** with
    ///   1-launch GPU `moe_gather_rows_bf16` & `moe_scatter_add_rows_bf16`.
    #[cfg(feature = "native-io")]
    fn schedule_next_layer_slab_prefetch(
        dev: &ComputeDevice,
        seq: usize,
        slab_prefetch_next: Option<(&WiredSlabPrefetcher, usize, &GpuDeepseekMoe)>,
        next_logits_host: Option<&[f32]>,
        next_n_exp: usize,
    ) {
        let (Some((pf, next_l, next_moe)), Some(n_logits)) = (slab_prefetch_next, next_logits_host)
        else {
            return;
        };
        let GpuRoutedExperts::HostOffload { pool, .. } = &next_moe.routed_experts else {
            return;
        };
        let next_res_opt = next_moe.snapshot_sticky_resident();
        let mut weight_by_eid: HashMap<usize, f32> = HashMap::new();
        for t in 0..seq {
            let routed = next_moe.route_from_logits_inner(
                &n_logits[t * next_n_exp..(t + 1) * next_n_exp],
                next_res_opt.as_ref(),
                false,
            );
            for (eid, w) in routed {
                *weight_by_eid.entry(eid).or_insert(0.0) += w;
            }
        }
        if weight_by_eid.is_empty() {
            return;
        }
        let (cmode, n_main, mut ranked_cold): (ExpertCacheMode, usize, Vec<(usize, f32, u32)>) = {
            let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::new();
            for (eid, w) in weight_by_eid {
                if !guard.contains(next_l, eid) {
                    let touches = guard.touch_counts.get(&(next_l, eid)).copied().unwrap_or(0);
                    v.push((eid, w, touches));
                }
            }
            (guard.cache_mode, guard.num_main_layers, v)
        };
        if ranked_cold.is_empty() {
            return;
        }
        ranked_cold.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Only prefetch top-2 highest-confidence cold experts (`w >= 0.25`) so speculative NVMe
        // reads never saturate SSD queues or steal bandwidth from Layer L+1's critical path!
        let items: Vec<(usize, DirectSlabFormat)> = ranked_cold
            .into_iter()
            .filter(|&(_, w, _)| w >= 0.25)
            .take(2)
            .map(|(eid, _, touches)| {
                let fmt = choose_direct_slab_format(cmode, next_l, n_main, touches.saturating_add(1));
                (eid, fmt)
            })
            .collect();
        if !items.is_empty() {
            dev.flush_async();
            pf.enqueue(next_l, items);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into_scratch_gpu(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        seq: usize,
        hidden_size: usize,
        scratch: &GpuDs41Scratch,
        #[cfg(feature = "native-io")] prefetch_next: Option<(&MoePrefetchWorker, usize, &GpuDeepseekMoe)>,
        #[cfg(feature = "native-io")] slab_prefetch_next: Option<(&WiredSlabPrefetcher, usize, &GpuDeepseekMoe)>,
        #[cfg(feature = "native-io")] slab_prefetcher_cur: Option<&WiredSlabPrefetcher>,
    ) -> Result<(), GpuError> {
        let out = &scratch.moe_out;
        let out_bytes = checked_mul(checked_mul(seq, hidden_size, "moe out")?, 2, "moe out b")?;

        if let Some(ref dense) = self.dense_mlp {
            return dense.forward_into_gpu_scratch(dev, x, out, seq, false, scratch);
        }

        let Some(ref gate) = self.router_gate else {
            if let Some(ref shared) = self.shared_expert {
                shared.forward_into_gpu_scratch(dev, x, out, seq, false, scratch)?;
            } else {
                dev.memset_zero(out, out_bytes)?;
            }
            return Ok(());
        };
        let n_exp = gate.out_features();
        if n_exp == 0 {
            if let Some(ref shared) = self.shared_expert {
                shared.forward_into_gpu_scratch(dev, x, out, seq, false, scratch)?;
            } else {
                dev.memset_zero(out, out_bytes)?;
            }
            return Ok(());
        }

        // 1. Run tiny router gate FIRST into persistent scratch (plus optional Layer-(L+1)
        //    lookahead router for `seq <= 8` in the SAME GPU sync — 0 extra syncs!).
        gate.forward_into(dev, x, &scratch.router_logits, seq, None, false)?;
        #[cfg(feature = "native-io")]
        let next_router_n_exp = if seq <= 8 {
            if let Some((_, _, next_moe)) = slab_prefetch_next {
                if let Some(ref ng) = next_moe.router_gate {
                    let nn = ng.out_features();
                    if nn > 0 && nn == n_exp {
                        ng.forward_into(dev, x, &scratch.next_router_logits, seq, None, false)?;
                        nn
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };
        let logits_host = dev.download_bf16_as_f32(&scratch.router_logits, seq * n_exp)?;
        #[cfg(feature = "native-io")]
        let next_logits_host = if next_router_n_exp > 0 {
            Some(dev.download_bf16_as_f32(&scratch.next_router_logits, seq * next_router_n_exp)?)
        } else {
            None
        };

        // 2. Immediately enqueue `shared_expert` on GPU (and flush_async on HostOffload so GPU
        //    computes `shared_expert` IN PARALLEL with CPU Rayon `F_NOCACHE` NVMe expert fills!).
        if let Some(ref shared) = self.shared_expert {
            shared.forward_into_gpu_scratch(dev, x, out, seq, false, scratch)?;
        } else {
            dev.memset_zero(out, out_bytes)?;
        }

        // Tier-C `.kds41` compressed routed experts (100% resident, zero SSD I/O, seq >= 1).
        match &self.routed_experts {
            GpuRoutedExperts::GrassmannTucker(gt) => {
                let mut routed_per_tok = Vec::with_capacity(seq);
                for t in 0..seq {
                    let routed =
                        self.route_from_logits_with_resident(&logits_host[t * n_exp..(t + 1) * n_exp], None);
                    self.freq_tracker.record_hits(&routed);
                    routed_per_tok.push(routed);
                }
                return gt.forward_into_gpu(dev, x, out, seq, &routed_per_tok);
            }
            GpuRoutedExperts::DeltaMoe(dm) => {
                let mut routed_per_tok = Vec::with_capacity(seq);
                for t in 0..seq {
                    let routed =
                        self.route_from_logits_with_resident(&logits_host[t * n_exp..(t + 1) * n_exp], None);
                    self.freq_tracker.record_hits(&routed);
                    routed_per_tok.push(routed);
                }
                return dm.forward_into_gpu(dev, x, out, seq, &routed_per_tok);
            }
            GpuRoutedExperts::HybridHotDelta(hhd) => {
                let mut routed_per_tok = Vec::with_capacity(seq);
                for t in 0..seq {
                    let routed =
                        self.route_from_logits_with_resident(&logits_host[t * n_exp..(t + 1) * n_exp], None);
                    self.freq_tracker.record_hits(&routed);
                    routed_per_tok.push(routed);
                }
                return hhd.forward_into_gpu(dev, x, out, seq, &routed_per_tok, scratch);
            }
            _ => {}
        }

        let resident_opt = self.snapshot_sticky_resident();

        // Fast zero-copy single-token decode path (`seq == 1`).
        if seq == 1 {
            let routed = self.route_from_logits_with_resident(&logits_host[..n_exp], resident_opt.as_ref());
            self.freq_tracker.record_hits(&routed);
            if let Ok(mut lr) = self.last_routed.lock() {
                lr.clear();
                lr.extend(routed.iter().map(|&(e, _)| e));
            }
            // Overlap Layer L+1 async OS NVMe prefetch on discrete GPU backends.
            #[cfg(feature = "native-io")]
            if let Some((worker, next_layer_idx, next_moe)) = prefetch_next {
                let want = next_moe.num_experts_per_tok.max(6);
                let cands = next_moe.predict_prefetch_candidates(want);
                worker.enqueue(next_layer_idx, cands);
            }
            match &self.routed_experts {
                GpuRoutedExperts::Resident(exps) => {
                    for (exp_id, weight) in routed {
                        if let Some(Some(ref exp)) = exps.get(exp_id) {
                            exp.forward_into_gpu_scratch_scaled(
                                dev,
                                x,
                                out,
                                1,
                                true,
                                weight,
                                scratch,
                            )?;
                        }
                    }
                }
                GpuRoutedExperts::HostOffload {
                    layer_idx,
                    experts,
                    pool,
                } => {
                    let needed_ids: Vec<usize> = routed.iter().map(|&(e, _)| e).collect();
                    let prepared = GpuExpertLruPool::prepare_experts_parallel(
                        pool,
                        dev,
                        *layer_idx,
                        experts,
                        &needed_ids,
                        #[cfg(feature = "native-io")]
                        slab_prefetcher_cur,
                    )?;
                    for (exp_id, weight) in routed {
                        if let Some(gpu_exp) = prepared.get(&exp_id) {
                            gpu_exp.forward_into_gpu_scratch_scaled(
                                dev,
                                x,
                                out,
                                1,
                                true,
                                weight,
                                scratch,
                            )?;
                        }
                    }
                    #[cfg(feature = "native-io")]
                    Self::schedule_next_layer_slab_prefetch(
                        dev,
                        1,
                        slab_prefetch_next,
                        next_logits_host.as_deref(),
                        next_router_n_exp,
                    );
                }
                GpuRoutedExperts::GrassmannTucker(_)
                | GpuRoutedExperts::DeltaMoe(_)
                | GpuRoutedExperts::HybridHotDelta(_) => {
                    unreachable!()
                }
            }
            return Ok(());
        }

        // Prefill / Speculative Verify (`seq > 1`): group `(token_idx, weight)` assignments by `expert_id`
        // so each active expert executes ONE batched GEMM, with ALL missed experts loaded concurrently!
        let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        let mut active_expert_ids: Vec<usize> = Vec::new();
        for t in 0..seq {
            let routed = self.route_from_logits_with_resident(
                &logits_host[t * n_exp..(t + 1) * n_exp],
                resident_opt.as_ref(),
            );
            self.freq_tracker.record_hits(&routed);
            for (exp_id, weight) in routed {
                if exp_id < n_exp {
                    if groups[exp_id].is_empty() {
                        active_expert_ids.push(exp_id);
                    }
                    groups[exp_id].push((t, weight));
                }
            }
        }
        active_expert_ids.sort_unstable();

        // Batch-prepare ALL missed experts for this layer in parallel across Rayon threads
        // while `shared_expert` executes concurrently on GPU!
        let prepared_offload = match &self.routed_experts {
            GpuRoutedExperts::HostOffload {
                layer_idx,
                experts,
                pool,
            } => Some(GpuExpertLruPool::prepare_experts_parallel(
                pool,
                dev,
                *layer_idx,
                experts,
                &active_expert_ids,
                #[cfg(feature = "native-io")]
                slab_prefetcher_cur,
            )?),
            _ => None,
        };

        // Pack ALL active experts' row indices & routing weights ONCE per layer into contiguous
        // GPU buffers (zero per-expert `write_bytes` GPU synchronize stalls — eliminates ~2,000
        // full GPU pipeline drains on every `m = 6` speculative verify step!).
        let total_assigns: usize = active_expert_ids.iter().map(|&eid| groups[eid].len()).sum();
        if total_assigns == 0 {
            return Ok(());
        }
        let mut all_indices: Vec<u32> = Vec::with_capacity(total_assigns);
        let mut all_weights: Vec<f32> = Vec::with_capacity(total_assigns);
        let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(active_expert_ids.len());
        for &exp_id in &active_expert_ids {
            let assignments = &groups[exp_id];
            if assignments.is_empty() {
                continue;
            }
            let off = all_indices.len();
            for &(t, weight) in assignments {
                all_indices.push(t as u32);
                all_weights.push(weight);
            }
            spans.push((exp_id, off, assignments.len()));
        }

        let unified_slice = dev.has_unified_host_memory();
        let all_idx_gpu = if unified_slice {
            Some(dev.upload_u32(&all_indices)?)
        } else {
            None
        };
        let all_w_gpu = if unified_slice {
            Some(dev.upload_f32(&all_weights)?)
        } else {
            None
        };

        let row_bytes = checked_mul(hidden_size, 2, "moe row bytes")?;
        for (exp_id, off, count) in spans {
            // Fast 2-launch zero-gather / zero-scatter path on unified Metal when `count == 1`
            // (~75% of all active experts during `m = 6` DSpark verify!):
            // Reads `x[tok]` directly and fused scaled-adds directly into `out[tok]` (2 launches vs 6!).
            if unified_slice && count == 1 {
                let tok = all_indices[off] as usize;
                let weight = all_weights[off];
                let x_tok = x.slice_view(tok * row_bytes, row_bytes)?;
                let out_tok = out.slice_view(tok * row_bytes, row_bytes)?;
                match &self.routed_experts {
                    GpuRoutedExperts::Resident(exps) => {
                        if let Some(Some(ref exp)) = exps.get(exp_id) {
                            exp.forward_into_gpu_scratch_scaled(
                                dev,
                                &x_tok,
                                &out_tok,
                                1,
                                true,
                                weight,
                                scratch,
                            )?;
                        }
                    }
                    GpuRoutedExperts::HostOffload { .. } => {
                        if let Some(gpu_exp) = prepared_offload.as_ref().and_then(|m| m.get(&exp_id))
                        {
                            gpu_exp.forward_into_gpu_scratch_scaled(
                                dev,
                                &x_tok,
                                &out_tok,
                                1,
                                true,
                                weight,
                                scratch,
                            )?;
                        }
                    }
                    GpuRoutedExperts::GrassmannTucker(_)
                    | GpuRoutedExperts::DeltaMoe(_)
                    | GpuRoutedExperts::HybridHotDelta(_) => {
                        unreachable!()
                    }
                }
                continue;
            }

            let idx_buf = if let Some(ref base) = all_idx_gpu {
                base.slice_view(off * 4, count * 4)?
            } else {
                dev.upload_u32(&all_indices[off..off + count])?
            };
            let w_buf = if let Some(ref base) = all_w_gpu {
                base.slice_view(off * 4, count * 4)?
            } else {
                dev.upload_f32(&all_weights[off..off + count])?
            };

            // 1-launch GPU gather into `scratch.moe_x_grp[0..count]` (ZERO GPU syncs!).
            dev.moe_gather_rows_bf16(x, &idx_buf, &scratch.moe_x_grp, count, hidden_size)?;

            let ran = match &self.routed_experts {
                GpuRoutedExperts::Resident(exps) => {
                    if let Some(Some(ref exp)) = exps.get(exp_id) {
                        exp.forward_into_gpu_scratch(
                            dev,
                            &scratch.moe_x_grp,
                            &scratch.moe_y_grp,
                            count,
                            false,
                            scratch,
                        )?;
                        true
                    } else {
                        false
                    }
                }
                GpuRoutedExperts::HostOffload { .. } => {
                    if let Some(gpu_exp) = prepared_offload.as_ref().and_then(|m| m.get(&exp_id)) {
                        gpu_exp.forward_into_gpu_scratch(
                            dev,
                            &scratch.moe_x_grp,
                            &scratch.moe_y_grp,
                            count,
                            false,
                            scratch,
                        )?;
                        true
                    } else {
                        false
                    }
                }
                GpuRoutedExperts::GrassmannTucker(_)
                | GpuRoutedExperts::DeltaMoe(_)
                | GpuRoutedExperts::HybridHotDelta(_) => {
                    unreachable!()
                }
            };

            if ran {
                // 1-launch GPU weighted scatter-add directly into `out` (ZERO GPU syncs!).
                dev.moe_scatter_add_rows_bf16(
                    &scratch.moe_y_grp,
                    &idx_buf,
                    &w_buf,
                    out,
                    count,
                    hidden_size,
                )?;
            }
        }

        // Now that Layer L's GPU MoE kernels are enqueued, kick Layer L+1's async NVMe
        // slab prefetcher so it overlaps cleanly with Metal executing Layer L's experts!
        #[cfg(feature = "native-io")]
        Self::schedule_next_layer_slab_prefetch(
            dev,
            seq,
            slab_prefetch_next,
            next_logits_host.as_deref(),
            next_router_n_exp,
        );

        Ok(())
    }
}

#[derive(Debug)]
struct GpuDeepseekV41Layer {
    attn_norm_weight: ComputeBuffer,
    attn_norm_eps: f32,
    attn_mhc: GpuDeepseekMhc,
    attention: GpuDeepseekCsa2,
    engram: Option<GpuDeepseekEngram>,
    mlp_norm_weight: ComputeBuffer,
    mlp_norm_eps: f32,
    ffn_mhc: GpuDeepseekMhc,
    moe: GpuDeepseekMoe,
}

impl GpuDeepseekV41Layer {
    #[allow(clippy::too_many_arguments)]
    fn from_cpu(
        dev: &ComputeDevice,
        layer: &DeepseekV41Layer,
        hidden_size: usize,
        host_offload_pool: Option<Arc<Mutex<GpuExpertLruPool>>>,
        sticky_bonus: f32,
        adaptive_topk_mass: f32,
        cold_skip_thresh: f32,
        cold_min_keep: usize,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            attn_norm_weight: dev.upload_f32_as_bf16(&layer.attn_norm.weight)?,
            attn_norm_eps: layer.attn_norm.eps(),
            attn_mhc: GpuDeepseekMhc::from_cpu(dev, &layer.attn_mhc)?,
            attention: GpuDeepseekCsa2::from_cpu(dev, &layer.attention)?,
            engram: layer
                .engram
                .as_ref()
                .map(|e| GpuDeepseekEngram::from_cpu(dev, e, hidden_size))
                .transpose()?,
            mlp_norm_weight: dev.upload_f32_as_bf16(&layer.mlp_norm.weight)?,
            mlp_norm_eps: layer.mlp_norm.eps(),
            ffn_mhc: GpuDeepseekMhc::from_cpu(dev, &layer.ffn_mhc)?,
            moe: GpuDeepseekMoe::from_cpu(
                dev,
                &layer.moe,
                layer.layer_idx,
                host_offload_pool,
                sticky_bonus,
                adaptive_topk_mass,
                cold_skip_thresh,
                cold_min_keep,
            )?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.attn_norm_weight.len_bytes()
            + self.attn_mhc.memory_bytes()
            + self.attention.memory_bytes()
            + self.engram.as_ref().map_or(0, GpuDeepseekEngram::memory_bytes)
            + self.mlp_norm_weight.len_bytes()
            + self.ffn_mhc.memory_bytes()
            + self.moe.memory_bytes()
    }
}

/// Estimate the uploaded GPU memory footprint of non-routed backbone tensors in `model`
/// (embedding, attention, mHC, shared expert, dense MLP, lm_head, excluding routed experts
/// and host-offloaded Engram tables).
fn estimate_quant_linear_gpu_bytes(ql: &QuantLinear) -> usize {
    match ql {
        QuantLinear::Fp8Block(_) | QuantLinear::MxFp4(_) | QuantLinear::Leech(_) => {
            ql.memory_bytes()
        }
        #[cfg(feature = "native-io")]
        QuantLinear::MmapFp8(_) | QuantLinear::MmapMxFp4(_) => ql.memory_bytes() + ql.disk_bytes(),
        _ => ql.out_features().saturating_mul(ql.in_features()).saturating_mul(2),
    }
}

fn estimate_expert_gpu_bytes(exp: &DeepseekExpertMlp) -> usize {
    exp.gate_proj
        .as_ref()
        .map_or(0, estimate_quant_linear_gpu_bytes)
        .saturating_add(
            exp.up_proj
                .as_ref()
                .map_or(0, estimate_quant_linear_gpu_bytes),
        )
        .saturating_add(
            exp.gate_up_proj
                .as_ref()
                .map_or(0, estimate_quant_linear_gpu_bytes),
        )
        .saturating_add(estimate_quant_linear_gpu_bytes(&exp.down_proj))
}

fn estimate_backbone_gpu_bytes(model: &DeepseekV41Model) -> usize {
    let mut total = model
        .config
        .vocab_size
        .saturating_mul(model.config.hidden_size)
        .saturating_mul(2);
    if let Some(ref head) = model.lm_head {
        total = total.saturating_add(estimate_quant_linear_gpu_bytes(head));
    }
    for layer in &model.layers {
        if let Some(ref w) = layer.attn_mhc.fn_weight {
            total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
        }
        if let Some(ref w) = layer.ffn_mhc.fn_weight {
            total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
        }
        let attn = &layer.attention;
        for opt in [&attn.wq_a, &attn.wq_b, &attn.wqkv_a, &attn.wkv] {
            if let Some(ref w) = opt {
                total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
            }
        }
        total = total.saturating_add(match &attn.out_proj {
            DeepseekOutProj::Dense(w) => estimate_quant_linear_gpu_bytes(w),
            DeepseekOutProj::Factorized { wo_a, wo_b, .. } => {
                estimate_quant_linear_gpu_bytes(wo_a)
                    .saturating_add(estimate_quant_linear_gpu_bytes(wo_b))
            }
        });
        if let Some(ref comp) = attn.compressor {
            for opt in [&comp.wkv, &comp.wgate] {
                if let Some(ref w) = opt {
                    total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
                }
            }
        }
        if let Some(ref idx) = attn.indexer {
            for opt in [&idx.wq_b, &idx.wk, &idx.weights] {
                if let Some(ref w) = opt {
                    total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
                }
            }
        }
        if let Some(ref eg) = layer.engram {
            for opt in [&eg.wkv, &eg.wk, &eg.wv] {
                if let Some(ref w) = opt {
                    total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
                }
            }
        }
        if let Some(ref w) = layer.moe.router_gate {
            total = total.saturating_add(estimate_quant_linear_gpu_bytes(w));
        }
        if let Some(ref sh) = layer.moe.shared_expert {
            total = total.saturating_add(estimate_expert_gpu_bytes(sh));
        }
        if let Some(ref dm) = layer.moe.dense_mlp {
            total = total.saturating_add(estimate_expert_gpu_bytes(dm));
        }
    }
    total
}

/// Automatically compute a safe unified-RAM / VRAM expert LRU pool budget in MB from
/// physical system memory and estimated backbone GPU memory.
fn auto_vram_expert_cache_mb(model: &DeepseekV41Model) -> usize {
    let phys_mb = (ComputeDevice::physical_memory_bytes() / (1024 * 1024)) as usize;
    if phys_mb == 0 {
        return 4_096;
    }
    let backbone_est_mb = estimate_backbone_gpu_bytes(model) / (1024 * 1024);
    let os_and_headroom_mb = (phys_mb / 4)
        .max(12_288)
        .saturating_add(backbone_est_mb)
        .saturating_add(2_048);
    phys_mb.saturating_sub(os_and_headroom_mb).clamp(4_096, 65_536)
}

/// Device-aware unified-RAM expert LRU pool budget honoring Apple Metal's
/// `recommendedMaxWorkingSetSize` so wired Metal slabs NEVER trigger macOS swap/compression!
fn auto_vram_expert_cache_mb_for_device(dev: &ComputeDevice, model: &DeepseekV41Model) -> usize {
    // Primary Apple Silicon Metal 3.2+ wired residency path:
    // Use the full wired `MTLResidencySet` budget minus backbone + MTP + KV headroom so up to
    // ~36 GiB (~1,900 hot experts!) stay permanently wired in physical RAM with 0 MB VM compression!
    let max_wired_bytes = dev.max_wired_memory_bytes();
    if max_wired_bytes > 0 {
        let max_wired_mb = max_wired_bytes / (1024 * 1024);
        let raw_backbone_mb = estimate_backbone_gpu_bytes(model) / (1024 * 1024);
        // Subtract saved VRAM from mmap embeddings (~1.26 GB) & FP8 lm_head (~0.66 GB),
        // add DSpark MTP backbone (~0.62 GB) & KV/scratch headroom (~1.5 GB).
        let eff_backbone_mb = raw_backbone_mb
            .saturating_sub(1_900)
            .max(raw_backbone_mb / 2)
            .saturating_add(2_200);
        return max_wired_mb
            .saturating_sub(eff_backbone_mb)
            .clamp(4_096, 65_536);
    }
    #[cfg(feature = "native-io")]
    if dev.has_unified_host_memory() && ds41_nocopy_mmap_enabled(dev) && model.has_mmap_routed_experts() {
        return 6_144;
    }
    let wm_bytes = dev.recommended_max_working_set_size();
    if wm_bytes > 0 {
        let wm_mb = (wm_bytes / (1024 * 1024)) as usize;
        if dev.has_unified_host_memory() {
            return (wm_mb / 6).clamp(2_048, 8_192);
        }
        let raw_backbone_mb = estimate_backbone_gpu_bytes(model) / (1024 * 1024);
        let eff_backbone_mb = raw_backbone_mb.saturating_sub(1_900).max(raw_backbone_mb / 2);
        let kv_and_headroom_mb = (wm_mb / 8).max(6_144).saturating_add(2_048);
        return wm_mb
            .saturating_sub(eff_backbone_mb.saturating_add(kv_and_headroom_mb))
            .clamp(4_096, 65_536);
    }
    auto_vram_expert_cache_mb(model)
}

fn resolve_adaptive_topk_mass_from_env(default_when_unset: f32) -> f32 {
    match std::env::var("KLEARU_MOE_ADAPTIVE_TOPK_MASS")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
    {
        Some(v) if v > 0.5 && v < 1.0 => v,
        Some(_) => 0.0,
        None => default_when_unset,
    }
}

fn resolve_sticky_bonus_from_env(default_when_unset: f32) -> f32 {
    match std::env::var("KLEARU_MOE_STICKY_BONUS")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
    {
        Some(v) => v.max(0.0),
        None => default_when_unset,
    }
}

fn resolve_dspark_min_margin_from_env(default_when_unset: f32) -> f32 {
    match std::env::var("KLEARU_DS41_DSPARK_MIN_MARGIN")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
    {
        Some(v) => v.max(0.0),
        None => default_when_unset,
    }
}

// ============================================================================
// GPU Native DeepSeek-V4.1 DSpark MTP Speculative Head (`GpuDeepseekDsparkMtp`)
// ============================================================================

#[derive(Debug)]
enum GpuMarkovEmbed {
    #[cfg(feature = "native-io")]
    MmapBf16 {
        data: crate::weight::safetensors::MmapTensorRef,
        num_rows: usize,
        rank: usize,
    },
    HostBf16 {
        bytes: Vec<u8>,
        num_rows: usize,
        rank: usize,
    },
}

impl GpuMarkovEmbed {
    fn from_quant_linear(ql: &QuantLinear) -> Result<Self, GpuError> {
        let num_rows = ql.out_features();
        let rank = ql.in_features();
        #[cfg(feature = "native-io")]
        if let QuantLinear::MmapBf16(w) = ql {
            return Ok(Self::MmapBf16 {
                data: w.data.clone(),
                num_rows,
                rank,
            });
        }
        let mut bytes = Vec::with_capacity(checked_mul(checked_mul(num_rows, rank, "markov emb")?, 2, "b")?);
        match ql {
            QuantLinear::Bf16(bf) => {
                for r in 0..num_rows {
                    for &v in bf.row(r) {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            QuantLinear::F32(store) => {
                for r in 0..num_rows {
                    for &v in store.get_weights(r) {
                        bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
            }
            _ => {
                let mut row_f32 = vec![0.0f32; rank];
                let mut one = vec![0.0f32; rank];
                // Fallback for non-BF16 synthetic linear weights
                for r in 0..num_rows {
                    row_f32.fill(0.0);
                    let _ = &mut one;
                    if r == 0 {
                        // Prefer direct dequantize via standard path if needed; zero fallback
                    }
                    for &v in &row_f32 {
                        bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
            }
        }
        Ok(Self::HostBf16 {
            bytes,
            num_rows,
            rank,
        })
    }

    #[inline]
    fn row_bf16_bytes(&self, tok: u32) -> &[u8] {
        match self {
            #[cfg(feature = "native-io")]
            Self::MmapBf16 { data, num_rows, rank } => {
                let r = (tok as usize).min(num_rows.saturating_sub(1));
                let row_b = rank * 2;
                let off = r * row_b;
                &data.raw_bytes()[off..off + row_b]
            }
            Self::HostBf16 { bytes, num_rows, rank } => {
                let r = (tok as usize).min(num_rows.saturating_sub(1));
                let row_b = rank * 2;
                let off = r * row_b;
                &bytes[off..off + row_b]
            }
        }
    }
}

#[derive(Debug)]
struct GpuDeepseekDsparkMtp {
    block_size: usize,
    noise_token_id: u32,
    target_layer_ids: Vec<usize>,
    main_proj: GpuLlmWeight,
    main_norm_weight: ComputeBuffer,
    main_norm_eps: f32,
    layers: Vec<GpuDeepseekV41Layer>,
    final_norm_weight: ComputeBuffer,
    final_norm_eps: f32,
    markov_embed: GpuMarkovEmbed,
    markov_head: GpuLlmWeight,
    #[allow(dead_code)]
    confidence_proj: Option<Vec<f32>>,
    /// Pre-uploaded `[block_size, block_size]` `i32` table where every row is `[0, 1, ..., block_size-1]`,
    /// driving full bidirectional self-attention over all `block_size` draft slots via `csa2_sparse_attention_bf16`!
    draft_topk_idx_gpu: ComputeBuffer,
    /// Persistent `[1, markov_rank]` BF16 GPU input buffer for zero-alloc `markov_head` steps.
    markov_emb_buf: ComputeBuffer,
    /// Persistent `[1, vocab_size]` BF16 GPU output buffer for zero-alloc `markov_head` steps.
    markov_logits_buf: ComputeBuffer,
    /// Minimum top-1 vs top-2 logit margin to continue proposing subsequent draft positions (`0.0` = disabled).
    min_margin: f32,
}

impl GpuDeepseekDsparkMtp {
    fn from_cpu(
        dev: &ComputeDevice,
        cpu_mtp: &DeepseekDsparkMtp,
        hidden_size: usize,
        vocab_size: usize,
        vram_expert_pool: Option<Arc<Mutex<GpuExpertLruPool>>>,
        min_margin: f32,
    ) -> Result<Self, GpuError> {
        let main_proj_cpu = cpu_mtp.main_proj.as_ref().ok_or_else(|| {
            GpuError::InvalidArgument("DSpark MTP missing main_proj".into())
        })?;
        let markov_embed_cpu = cpu_mtp.markov_embed.as_ref().ok_or_else(|| {
            GpuError::InvalidArgument("DSpark MTP missing markov_head.embed".into())
        })?;
        let markov_head_cpu = cpu_mtp.markov_head.as_ref().ok_or_else(|| {
            GpuError::InvalidArgument("DSpark MTP missing markov_head.head".into())
        })?;
        let main_proj = GpuLlmWeight::from_quant_linear(dev, main_proj_cpu)?;
        let main_norm_weight = dev.upload_f32_as_bf16(&cpu_mtp.main_norm.weight)?;
        let final_norm_weight = dev.upload_f32_as_bf16(&cpu_mtp.final_norm.weight)?;
        let markov_embed = GpuMarkovEmbed::from_quant_linear(markov_embed_cpu)?;
        let markov_head = GpuLlmWeight::from_quant_linear_as_fp8(dev, markov_head_cpu)?;

        let mut layers = Vec::with_capacity(cpu_mtp.layers.len());
        for layer in &cpu_mtp.layers {
            layers.push(GpuDeepseekV41Layer::from_cpu(
                dev,
                layer,
                hidden_size,
                vram_expert_pool.as_ref().map(Arc::clone),
                0.0,
                0.0,
                0.0,
                1,
            )?);
        }

        let bs = cpu_mtp.block_size.max(1);
        let mut idx_i32 = Vec::with_capacity(bs * bs);
        for _ in 0..bs {
            for j in 0..bs {
                idx_i32.push(j as i32);
            }
        }
        let draft_topk_idx_gpu = dev.upload_bytes(bytemuck::cast_slice(&idx_i32))?;
        let markov_rank = markov_head.in_features().max(1);
        let markov_emb_buf = dev.alloc(checked_mul(markov_rank, 2, "markov emb buf")?)?;
        let markov_logits_buf = dev.alloc(checked_mul(vocab_size, 2, "markov logits buf")?)?;

        Ok(Self {
            block_size: bs,
            noise_token_id: cpu_mtp.noise_token_id,
            target_layer_ids: cpu_mtp.target_layer_ids.clone(),
            main_proj,
            main_norm_weight,
            main_norm_eps: cpu_mtp.main_norm.eps(),
            layers,
            final_norm_weight,
            final_norm_eps: cpu_mtp.final_norm.eps(),
            markov_embed,
            markov_head,
            confidence_proj: cpu_mtp.confidence_proj.clone(),
            draft_topk_idx_gpu,
            markov_emb_buf,
            markov_logits_buf,
            min_margin,
        })
    }

    fn memory_bytes(&self) -> usize {
        let l_b: usize = self.layers.iter().map(GpuDeepseekV41Layer::memory_bytes).sum();
        self.main_proj.memory_bytes()
            + self.main_norm_weight.len_bytes()
            + l_b
            + self.final_norm_weight.len_bytes()
            + self.markov_head.memory_bytes()
            + self.draft_topk_idx_gpu.len_bytes()
            + self.markov_emb_buf.len_bytes()
            + self.markov_logits_buf.len_bytes()
    }
}

// ============================================================================
// Top-Level GPU DeepSeek-V4.1 Model (`GpuDeepseekV41Model`)
// ============================================================================

/// Full native `DeepSeek-V4.1-Flash` model resident on Apple Metal, NVIDIA CUDA, or AMD HIP.
#[derive(Debug)]
pub struct GpuDeepseekV41Model {
    dev: Arc<ComputeDevice>,
    pub config: LlmConfig,
    pub ds_config: DeepseekV41Config,
    /// Resident GPU BF16 embedding table (`None` when zero-copy `embedding_mmap` is active,
    /// freeing 1.26 GiB of wired Metal VRAM for +67 hot routed experts!).
    embedding_table: Option<ComputeBuffer>,
    #[cfg(feature = "native-io")]
    embedding_mmap: Option<crate::weight::safetensors::MmapTensorRef>,
    embedding_rms_cached: f32,
    layers: Vec<GpuDeepseekV41Layer>,
    /// Optional native DeepSeek-V4.1 DSpark MTP speculative draft stages (`mtp.0..2`).
    dspark_mtp: Option<GpuDeepseekDsparkMtp>,
    final_norm_weight: ComputeBuffer,
    final_norm_eps: f32,
    lm_head: Option<GpuLlmWeight>,
    /// Base RoPE cos/sin tables (`config.rope_theta`, NO YaRN) for pure sliding-window layers.
    window_rope_cos: ComputeBuffer,
    window_rope_sin: ComputeBuffer,
    /// Compressed RoPE cos/sin tables (`ds_config.compress_rope_theta`, WITH YaRN) for compressed layers.
    compress_rope_cos: ComputeBuffer,
    compress_rope_sin: ComputeBuffer,
    /// Host copies of compressed RoPE cos/sin tables for fast Indexer key RoPE.
    compress_rope_cos_host: Vec<f32>,
    compress_rope_sin_host: Vec<f32>,
    rope_dim: usize,
    rope_max_seq: usize,
    engram_compressor: EngramVocabCompressor,
    vram_expert_pool: Option<Arc<Mutex<GpuExpertLruPool>>>,
    #[cfg(feature = "native-io")]
    prefetch_worker: Option<MoePrefetchWorker>,
    #[cfg(feature = "native-io")]
    slab_prefetcher: Option<WiredSlabPrefetcher>,
    adaptive_k_enabled: bool,
}

impl GpuDeepseekV41Model {
    pub fn from_model(
        dev: Arc<ComputeDevice>,
        model: &DeepseekV41Model,
    ) -> Result<Self, GpuError> {
        let routed_mmap_bytes = model.routed_expert_mmap_bytes();
        let routed_ram_bytes = model.routed_expert_ram_bytes();
        let routed_total_bytes = routed_mmap_bytes.saturating_add(routed_ram_bytes);
        let resident_threshold_gb: usize = std::env::var("KLEARU_MOE_RESIDENT_THRESHOLD_GB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(8);
        let resident_threshold_bytes = resident_threshold_gb.saturating_mul(1024 * 1024 * 1024);

        // Default `"auto"` mode: automatically keep uncompressed routed experts host/disk-offloaded
        // inside the auto-sized unified-RAM VRAM LRU pool whenever routed experts are disk-mmap'd
        // or exceed `KLEARU_MOE_RESIDENT_THRESHOLD_GB` (8 GB). Compressed `.kds41` layers always
        // run 100% resident!
        let moe_host_offload = match std::env::var("KLEARU_MOE_HOST_OFFLOAD")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "true" | "yes") => true,
            Some("0" | "false" | "no") => false,
            _ => {
                model.has_mmap_routed_experts()
                    || routed_total_bytes >= resident_threshold_bytes
            }
        };
        let vram_cache_mb: usize = if let Ok(val) = std::env::var("KLEARU_VRAM_EXPERT_CACHE_MB") {
            val.trim().parse::<usize>().unwrap_or(4096)
        } else if let Some(ov_mb) = crate::config::vram_expert_cache_mb_override() {
            ov_mb
        } else {
            auto_vram_expert_cache_mb_for_device(&dev, model)
        };
        let vram_cache_bytes = vram_cache_mb.saturating_mul(1024 * 1024);
        // For huge disk-offloaded checkpoints on Apple Metal 3.2+ wired residency (e.g. 269 GiB
        // MXFP4 routed experts streamed into ~37 GiB wired unified RAM), automatically enable
        // the verified 11+ tok/s wired fast profile:
        //   - 2.25-bpw Q2_UE8M0 wired expert cache (~3,766 wired experts = 94/layer) + S3-FIFO
        //   - gentle cache-aware sticky routing (0.15) & adaptive top-K mass (0.75)
        //   - hit-rate-driven Adaptive K (2..5) with full K=5 DSpark blocks (`dspark_min_margin=0`)
        // Every parameter remains 100% overridable via its `KLEARU_*` env var (`=0` restores exact MXFP4).
        let auto_wired_disk_offload = moe_host_offload
            && dev.supports_wired_residency()
            && routed_mmap_bytes > vram_cache_bytes.saturating_mul(2);
        let default_cache_mode = if auto_wired_disk_offload {
            ExpertCacheMode::Q2
        } else {
            ExpertCacheMode::MxFp4
        };
        let expert_cache_mode = resolve_expert_cache_mode_from_env(default_cache_mode);
        let s3fifo_enabled = resolve_s3fifo_from_env(true);
        let sticky_bonus = resolve_sticky_bonus_from_env(if auto_wired_disk_offload { 0.15 } else { 0.0 });
        let adaptive_topk_mass =
            resolve_adaptive_topk_mass_from_env(if auto_wired_disk_offload { 0.75 } else { 0.0 });
        let cold_skip_thresh = resolve_cold_skip_thresh_from_env(0.0);
        let cold_min_keep = resolve_cold_min_keep_from_env(3);
        let dspark_min_margin = resolve_dspark_min_margin_from_env(0.0);
        let adaptive_k_enabled = resolve_adaptive_k_from_env(auto_wired_disk_offload);
        tracing::info!(
            moe_host_offload,
            vram_expert_cache_mb = vram_cache_mb,
            expert_cache_mode = expert_cache_mode.as_str(),
            s3fifo_enabled,
            adaptive_k_enabled,
            sticky_bonus,
            adaptive_topk_mass,
            cold_skip_thresh,
            cold_min_keep,
            dspark_min_margin,
            kds41_compressed = model.has_compressed_routed_experts(),
            routed_mmap_gb = format!("{:.2}", routed_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            routed_ram_gb = format!("{:.2}", routed_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "configuring DeepSeek-V4.1 GPU MoE memory policy"
        );
        Self::from_cpu_with_options(
            dev,
            model,
            moe_host_offload,
            vram_cache_bytes,
            expert_cache_mode,
            s3fifo_enabled,
            adaptive_k_enabled,
            sticky_bonus,
            adaptive_topk_mass,
            cold_skip_thresh,
            cold_min_keep,
            dspark_min_margin,
        )
    }

    /// Upload a CPU [`DeepseekV41Model`] to GPU with explicit MoE host-offload toggle and
    /// bounded cross-layer VRAM LRU cache budget (`vram_cache_bytes`; `0` = upload-and-drop).
    ///
    /// Defaults soft-sticky routing & cold-skip to `0.0` (exact parity with resident routing)
    /// unless overridden via `KLEARU_MOE_*` env vars or runtime overrides.
    pub fn from_cpu_with_vram_budget(
        dev: Arc<ComputeDevice>,
        cpu_model: &DeepseekV41Model,
        host_offload: bool,
        vram_cache_bytes: usize,
    ) -> Result<Self, GpuError> {
        let expert_cache_mode = resolve_expert_cache_mode_from_env(ExpertCacheMode::MxFp4);
        let s3fifo_enabled = resolve_s3fifo_from_env(true);
        let adaptive_k_enabled = resolve_adaptive_k_from_env(false);
        let sticky_bonus = resolve_sticky_bonus_from_env(0.0);
        let adaptive_topk_mass = resolve_adaptive_topk_mass_from_env(0.0);
        let cold_skip_thresh = resolve_cold_skip_thresh_from_env(0.0);
        let cold_min_keep = resolve_cold_min_keep_from_env(3);
        let dspark_min_margin = resolve_dspark_min_margin_from_env(0.0);
        Self::from_cpu_with_options(
            dev,
            cpu_model,
            host_offload,
            vram_cache_bytes,
            expert_cache_mode,
            s3fifo_enabled,
            adaptive_k_enabled,
            sticky_bonus,
            adaptive_topk_mass,
            cold_skip_thresh,
            cold_min_keep,
            dspark_min_margin,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_cpu_with_options(
        dev: Arc<ComputeDevice>,
        cpu_model: &DeepseekV41Model,
        host_offload: bool,
        vram_cache_bytes: usize,
        expert_cache_mode: ExpertCacheMode,
        s3fifo_enabled: bool,
        adaptive_k_enabled: bool,
        sticky_bonus: f32,
        adaptive_topk_mass: f32,
        cold_skip_thresh: f32,
        cold_min_keep: usize,
        dspark_min_margin: f32,
    ) -> Result<Self, GpuError> {
        struct AutoWireReset(Arc<ComputeDevice>);
        impl Drop for AutoWireReset {
            fn drop(&mut self) {
                self.0.set_auto_wire(false);
                self.0.commit_wired_residency();
            }
        }
        dev.set_auto_wire(true);
        let _auto_wire_guard = AutoWireReset(Arc::clone(&dev));

        let config = cpu_model.config.clone();
        let ds_config = cpu_model.ds_config.clone();
        let kv_row_bytes = config.head_dim.saturating_mul(2);
        let win_per_tok = cpu_model.layers.len().saturating_mul(kv_row_bytes);
        let comp_per_tok: usize = cpu_model
            .layers
            .iter()
            .filter(|l| l.attention.is_kv_source && l.attention.compress_ratio > 0)
            .map(|l| kv_row_bytes / l.attention.compress_ratio.max(1))
            .sum();
        let kv_per_tok = win_per_tok.saturating_add(comp_per_tok);
        let kv_owning_layers = cpu_model.layers.len();
        let default_kv_budget_mb: usize = std::env::var("KLEARU_LLM_GPU_KV_BUDGET_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2048);
        let explicit_gpu_max_seq = std::env::var("KLEARU_LLM_GPU_MAX_SEQ")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        let rope_cap_from_budget = if let Some(explicit) = explicit_gpu_max_seq {
            explicit
        } else if default_kv_budget_mb > 0 && kv_per_tok > 0 {
            ((default_kv_budget_mb.saturating_mul(1024 * 1024)) / kv_per_tok).max(256)
        } else {
            cpu_model.allocated_max_seq
        };
        let rope_max_seq = cpu_model
            .allocated_max_seq
            .min(rope_cap_from_budget)
            .max(1);
        let rope_dim = (ds_config.qk_rope_head_dim.min(config.head_dim)) & !1;

        // Optional pre-packed `KDSX0001` `.kdsq2`/`.kdst158` sidecar for 1-syscall slab loads!
        let sidecar_reader: Option<Arc<Ds41SidecarReader>> =
            resolve_sidecar_path_from_env().and_then(|p| match Ds41SidecarReader::open(&p) {
                Ok(r) => {
                    tracing::info!(
                        path = %p.display(),
                        format = r.format().as_str(),
                        layers = r.header().num_layers,
                        experts = r.header().num_experts,
                        "attached DeepSeek-V4.1 pre-packed expert sidecar"
                    );
                    Some(Arc::new(r))
                }
                Err(e) => {
                    tracing::warn!(path = %p.display(), error = %e, "failed to open DeepSeek-V4.1 expert sidecar; falling back to safetensors");
                    None
                }
            });

        let vram_expert_pool = if host_offload {
            let mut pool = GpuExpertLruPool::with_config(
                vram_cache_bytes,
                expert_cache_mode,
                cpu_model.layers.len(),
                s3fifo_enabled,
            );
            pool.set_sidecar(sidecar_reader.clone());
            Some(Arc::new(Mutex::new(pool)))
        } else {
            None
        };

        // Zero-copy mmap embeddings for untied large models (>= 256 MB): keeps 1.26 GiB out of
        // wired Metal VRAM so 67 MORE routed experts fit in RAM, gathering only 10 KB/tok on CPU!
        #[cfg(feature = "native-io")]
        let direct_bf16_mmap = cpu_model.embedding_mmap.as_ref().and_then(|em| {
            if em.dtype == crate::weight::safetensors::Dtype::BF16
                && cpu_model.embedding_scales_mmap.is_none()
                && em.num_rows() == config.vocab_size
                && em.row_elems() == config.hidden_size
            {
                Some(em)
            } else {
                None
            }
        });
        #[cfg(not(feature = "native-io"))]
        let direct_bf16_mmap: Option<()> = None;

        #[cfg(feature = "native-io")]
        let use_mmap_embed = cpu_model.lm_head.is_some()
            && direct_bf16_mmap.is_some_and(|em| em.raw_bytes().len() >= 256 * 1024 * 1024);
        #[cfg(not(feature = "native-io"))]
        let use_mmap_embed = false;

        let embedding_table: Option<ComputeBuffer>;
        #[cfg(feature = "native-io")]
        let embedding_mmap: Option<crate::weight::safetensors::MmapTensorRef>;
        if use_mmap_embed {
            embedding_table = None;
            #[cfg(feature = "native-io")]
            {
                embedding_mmap = direct_bf16_mmap.cloned();
            }
        } else {
            let tbl = if let Some(em) = direct_bf16_mmap {
                #[cfg(feature = "native-io")]
                {
                    let t = dev.upload_bytes(em.raw_bytes())?;
                    em.advise_dontneed();
                    t
                }
                #[cfg(not(feature = "native-io"))]
                {
                    let _ = em;
                    unreachable!()
                }
            } else {
                let emb_elems = checked_mul(config.vocab_size, config.hidden_size, "ds41 emb elems")?;
                let mut emb_bytes = Vec::with_capacity(checked_mul(emb_elems, 2, "ds41 emb bytes")?);
                let mut row_buf = vec![0.0f32; config.hidden_size];
                for tok in 0..config.vocab_size {
                    cpu_model.read_embedding_row(tok, &mut row_buf);
                    for &v in &row_buf {
                        emb_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
                let t = dev.upload_bytes(&emb_bytes)?;
                drop(emb_bytes);
                #[cfg(feature = "native-io")]
                if let Some(ref em) = cpu_model.embedding_mmap {
                    em.advise_dontneed();
                }
                t
            };
            embedding_table = Some(tbl);
            #[cfg(feature = "native-io")]
            {
                embedding_mmap = None;
            }
        }
        let embedding_rms_cached = cpu_model.embedding_rms(4096);

        // Precompute BOTH official DeepSeek-V4.1 RoPE tables (`window` = base theta, no YaRN;
        // `compress` = compress_rope_theta + YaRN scaling).
        let (win_cos, win_sin) = if rope_dim > 0 {
            precompute_deepseek_rope_cos_sin(rope_dim, rope_max_seq, config.rope_theta, None)
        } else {
            (vec![1.0f32; rope_max_seq], vec![0.0f32; rope_max_seq])
        };
        let (comp_cos, comp_sin) = if rope_dim > 0 {
            precompute_deepseek_rope_cos_sin(
                rope_dim,
                rope_max_seq,
                ds_config.compress_rope_theta,
                ds_config.rope_scaling.as_ref(),
            )
        } else {
            (vec![1.0f32; rope_max_seq], vec![0.0f32; rope_max_seq])
        };
        let window_rope_cos = dev.upload_f32(&win_cos)?;
        let window_rope_sin = dev.upload_f32(&win_sin)?;
        let compress_rope_cos = dev.upload_f32(&comp_cos)?;
        let compress_rope_sin = dev.upload_f32(&comp_sin)?;
        drop(win_cos);
        drop(win_sin);

        let mut layers = Vec::with_capacity(cpu_model.layers.len());
        for layer in &cpu_model.layers {
            layers.push(GpuDeepseekV41Layer::from_cpu(
                &dev,
                layer,
                config.hidden_size,
                vram_expert_pool.as_ref().map(Arc::clone),
                sticky_bonus,
                adaptive_topk_mass,
                cold_skip_thresh,
                cold_min_keep,
            )?);
        }

        // Optional runtime domain-specialized ExpertPruneMask (zero checkpoint duplication).
        if let Some(mask_path) = resolve_prune_mask_path_from_env() {
            match ExpertPruneMask::load(&mask_path) {
                Ok(mask) => {
                    let compiled = mask.compile();
                    for (l_idx, layer) in layers.iter_mut().enumerate() {
                        if let Some(flags) = compiled.layer_flags(l_idx) {
                            layer.moe.live_mask = Some(flags.to_vec());
                        }
                    }
                    tracing::info!(
                        path = %mask_path.display(),
                        live_pct = format!("{:.1}%", compiled.live_fraction() * 100.0),
                        "applied DeepSeek-V4.1 runtime expert prune mask"
                    );
                }
                Err(e) => {
                    tracing::warn!(path = %mask_path.display(), error = %e, "failed to load DeepSeek-V4.1 expert prune mask");
                }
            }
        }

        // Layer-(L+1) router-ahead async NVMe slab staging prefetcher:
        // Default ON when a pre-packed `.kdsx` sidecar is attached (1-syscall ~1 ms slabs!),
        // opt-in via `KLEARU_DS41_ROUTER_PREFETCH=1` on raw safetensors so speculative misses
        // never saturate NVMe queues during hot/warm decode!
        #[cfg(feature = "native-io")]
        let slab_prefetcher = if host_offload
            && dev.has_unified_host_memory()
            && resolve_router_prefetch_from_env(sidecar_reader.is_some())
        {
            let layer_exps: Arc<Vec<Vec<Option<DeepseekExpertMlp>>>> = Arc::new(
                layers
                    .iter()
                    .map(|l| match &l.moe.routed_experts {
                        GpuRoutedExperts::HostOffload { experts, .. } => experts.clone(),
                        _ => Vec::new(),
                    })
                    .collect(),
            );
            WiredSlabPrefetcher::spawn(layer_exps, sidecar_reader.clone())
        } else {
            None
        };

        // On unified-memory Metal, we stream missed experts via direct-DMA `F_NOCACHE` `pread`
        // (~7 GB/s across Rayon threads, zero OS page cache pollution), so disable `MADV_WILLNEED`
        // background page-cache prefetch there to avoid competing for SSD bandwidth.
        #[cfg(feature = "native-io")]
        let prefetch_worker = if host_offload
            && !dev.has_unified_host_memory()
            && std::env::var("KLEARU_MOE_PREFETCH")
                .ok()
                .map(|s| s.trim().to_string())
                .as_deref()
                != Some("0")
        {
            let layer_mmaps: Vec<Vec<Vec<crate::weight::safetensors::MmapTensorRef>>> = layers
                .iter()
                .map(|l| match &l.moe.routed_experts {
                    GpuRoutedExperts::HostOffload { experts, .. } => experts
                        .iter()
                        .map(|opt| {
                            opt.as_ref()
                                .map(DeepseekExpertMlp::collect_mmap_refs)
                                .unwrap_or_default()
                        })
                        .collect(),
                    _ => Vec::new(),
                })
                .collect();
            MoePrefetchWorker::spawn(layer_mmaps)
        } else {
            None
        };

        let final_norm_weight = dev.upload_f32_as_bf16(&cpu_model.final_norm.weight)?;
        let fp8_lm_head_enabled = std::env::var("KLEARU_DS41_LM_HEAD_FP8")
            .ok()
            .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let lm_head = cpu_model
            .lm_head
            .as_ref()
            .map(|w| {
                let raw_bf16_bytes = w.out_features().saturating_mul(w.in_features()).saturating_mul(2);
                if fp8_lm_head_enabled && raw_bf16_bytes >= 512 * 1024 * 1024 {
                    GpuLlmWeight::from_quant_linear_as_fp8(&dev, w)
                } else {
                    GpuLlmWeight::from_quant_linear(&dev, w)
                }
            })
            .transpose()?;

        let dspark_mtp_enabled = std::env::var("KLEARU_DS41_DSPARK_MTP")
            .ok()
            .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let dspark_mtp = if dspark_mtp_enabled {
            match cpu_model.dspark_mtp.as_ref() {
                Some(cpu_mtp) if cpu_mtp.is_complete() => Some(GpuDeepseekDsparkMtp::from_cpu(
                    &dev,
                    cpu_mtp,
                    config.hidden_size,
                    config.vocab_size,
                    vram_expert_pool.as_ref().map(Arc::clone),
                    dspark_min_margin,
                )?),
                _ => None,
            }
        } else {
            None
        };

        let emb_mb = embedding_table.as_ref().map_or(0, ComputeBuffer::len_bytes) / (1024 * 1024);
        let rope_mb = (window_rope_cos.len_bytes()
            + window_rope_sin.len_bytes()
            + compress_rope_cos.len_bytes()
            + compress_rope_sin.len_bytes())
            / (1024 * 1024);
        let vram_mb = layers.iter().map(GpuDeepseekV41Layer::memory_bytes).sum::<usize>()
            / (1024 * 1024);
        let mtp_mb = dspark_mtp.as_ref().map_or(0, GpuDeepseekDsparkMtp::memory_bytes)
            / (1024 * 1024);
        let lm_head_mb = lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes) / (1024 * 1024);
        let engram_mmap_mb = layers
            .iter()
            .filter_map(|l| l.engram.as_ref())
            .map(GpuDeepseekEngram::mmap_bytes)
            .sum::<usize>()
            / (1024 * 1024);
        tracing::info!(
            device = dev.device_name(),
            layers = layers.len(),
            kv_owning_layers,
            rope_max_seq,
            emb_vram_mb = emb_mb,
            rope_vram_mb = rope_mb,
            vram_layer_mb = vram_mb,
            dspark_mtp_vram_mb = mtp_mb,
            lm_head_vram_mb = lm_head_mb,
            engram_mmap_mb,
            moe_host_offload = host_offload,
            vram_expert_cache_mb = vram_cache_bytes / (1024 * 1024),
            "uploaded DeepSeek-V4.1-Flash model to GPU"
        );

        Ok(Self {
            dev,
            config,
            ds_config,
            embedding_table,
            #[cfg(feature = "native-io")]
            embedding_mmap,
            embedding_rms_cached,
            layers,
            dspark_mtp,
            final_norm_weight,
            final_norm_eps: cpu_model.final_norm.eps(),
            lm_head,
            window_rope_cos,
            window_rope_sin,
            compress_rope_cos,
            compress_rope_sin,
            compress_rope_cos_host: comp_cos,
            compress_rope_sin_host: comp_sin,
            rope_dim,
            rope_max_seq,
            engram_compressor: cpu_model.engram_compressor.clone(),
            vram_expert_pool,
            #[cfg(feature = "native-io")]
            prefetch_worker,
            #[cfg(feature = "native-io")]
            slab_prefetcher,
            adaptive_k_enabled,
        })
    }

    /// Returns `true` when at least one MoE layer executes native Tier-C `.kds41` compressed
    /// routed experts (`GrassmannTucker` or `DeltaMoe`).
    #[inline]
    pub fn is_kds41_compressed(&self) -> bool {
        self.layers.iter().any(|l| l.moe.is_compressed())
    }

    /// Update the cache-aware soft-sticky routing selection bonus on all host-offloaded MoE layers.
    pub fn set_sticky_routing_bonus(&mut self, bonus: f32) {
        let clamped = if bonus.is_finite() { bonus.max(0.0) } else { 0.0 };
        for layer in &mut self.layers {
            if matches!(
                layer.moe.routed_experts,
                GpuRoutedExperts::HostOffload { .. }
            ) {
                layer.moe.sticky_bonus = clamped;
            }
        }
    }

    /// Update the adaptive top-K cumulative-mass threshold (`0.0` = disabled/exact; `(0.5, 1.0)` = active).
    pub fn set_adaptive_topk_mass(&mut self, mass: f32) {
        let clamped = if mass.is_finite() && mass > 0.5 && mass < 1.0 {
            mass
        } else {
            0.0
        };
        for layer in &mut self.layers {
            layer.moe.adaptive_topk_mass = clamped;
        }
    }

    /// Snapshot hit/miss/eviction telemetry from the shared cross-layer VRAM expert LRU pool
    /// (`Some(...)` when host-offload is enabled, `None` when all experts are static resident).
    pub fn vram_expert_cache_stats(&self) -> Option<GpuExpertCacheStats> {
        self.vram_expert_pool
            .as_ref()
            .map(|p| p.lock().unwrap_or_else(|e| e.into_inner()).stats())
    }

    /// Pin the top-`k` hottest experts (ranked by online Zipfian frequency across all layers)
    /// permanently inside the bounded VRAM expert LRU pool. Returns number of experts pinned.
    pub fn pin_top_k_hot_experts(&self, k: usize) -> Result<usize, GpuError> {
        let Some(ref pool) = self.vram_expert_pool else {
            return Ok(0);
        };
        let mut ranked: Vec<(u64, usize, usize)> = Vec::new();
        for layer in &self.layers {
            if let GpuRoutedExperts::HostOffload {
                layer_idx,
                ref experts,
                ..
            } = layer.moe.routed_experts
            {
                for (exp_id, opt) in experts.iter().enumerate() {
                    if opt.is_some() {
                        ranked.push((layer.moe.freq_tracker.hit_count(exp_id), layer_idx, exp_id));
                    }
                }
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

        let mut pinned_count = 0usize;
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        for &(_, layer_idx, exp_id) in ranked.iter().take(k) {
            if let GpuRoutedExperts::HostOffload { ref experts, .. } =
                self.layers[layer_idx].moe.routed_experts
            {
                if let Some(Some(ref cpu_exp)) = experts.get(exp_id) {
                    if guard.pin_expert(&self.dev, layer_idx, exp_id, cpu_exp)? {
                        pinned_count += 1;
                    }
                }
            }
        }
        Ok(pinned_count)
    }

    /// Per-layer Zipfian expert activation usage report across all GPU MoE layers.
    pub fn expert_usage_report(&self) -> Vec<LayerExpertUsageStats> {
        self.layers
            .iter()
            .map(|l| l.moe.usage_stats())
            .collect()
    }

    pub fn rope_max_seq(&self) -> usize {
        self.rope_max_seq
    }

    pub fn embedding_rms_cached(&self) -> f32 {
        self.embedding_rms_cached
    }

    pub fn kv_owning_layers(&self) -> usize {
        self.layers.len()
    }

    /// Exact dual-source CSA2 GPU KV-cache bytes per sequence token position (sliding window
    /// across all layers + shared compressed KV on `kv_source_layers`).
    pub fn kv_bytes_per_token(&self) -> usize {
        let kv_row = self.config.head_dim.saturating_mul(2);
        let win_b = self.layers.len().saturating_mul(kv_row);
        let comp_b: usize = self
            .layers
            .iter()
            .filter(|l| l.attention.is_kv_source && l.attention.compress_ratio > 0)
            .map(|l| kv_row / l.attention.compress_ratio.max(1))
            .sum();
        win_b.saturating_add(comp_b)
    }

    /// Returns `true` when Apple Metal 3.2+ `MTLResidencySet` wired memory is active on this GPU.
    #[inline]
    pub fn is_wired_residency(&self) -> bool {
        self.dev.supports_wired_residency()
    }

    /// Returns `(wired_mb, max_wired_mb)` for this GPU's wired residency set (`(0, 0)` if unsupported).
    #[inline]
    pub fn wired_memory_mb(&self) -> (usize, usize) {
        const MB: usize = 1024 * 1024;
        (
            self.dev.wired_memory_bytes() / MB,
            self.dev.max_wired_memory_bytes() / MB,
        )
    }

    /// Update the cold-miss weight-thresholded skip threshold (`0.0` = disabled) and min-keep floor.
    pub fn set_cold_skip_thresh(&mut self, thresh: f32, min_keep: usize) {
        let clamped = if thresh.is_finite() {
            thresh.clamp(0.0, 0.45)
        } else {
            0.0
        };
        let mk = min_keep.max(1);
        for layer in &mut self.layers {
            if matches!(
                layer.moe.routed_experts,
                GpuRoutedExperts::HostOffload { .. }
            ) {
                layer.moe.cold_skip_thresh = clamped;
                layer.moe.cold_min_keep = mk;
            }
        }
    }

    /// Total cold-miss routed experts skipped across all layers due to `cold_skip_thresh`.
    pub fn cold_skip_count(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.moe.cold_skips.load(Ordering::Relaxed))
            .sum()
    }

    /// Rolling expert cache hit rate over the last 512 lookups (`None` until >= 24 samples).
    pub fn recent_expert_hit_rate(&self) -> Option<f32> {
        self.vram_expert_pool
            .as_ref()
            .and_then(|p| p.lock().unwrap_or_else(|e| e.into_inner()).recent_hit_rate())
    }

    /// Active wired/VRAM expert cache quantization mode (`MxFp4`, `Q2`, `T158`, or `Mixed`).
    #[inline]
    pub fn expert_cache_mode(&self) -> ExpertCacheMode {
        self.vram_expert_pool
            .as_ref()
            .map_or(ExpertCacheMode::MxFp4, |p| {
                p.lock().unwrap_or_else(|e| e.into_inner()).cache_mode
            })
    }

    /// Returns `true` when the bounded wired expert LRU pool packs routed experts into sub-4-bit
    /// (`Q2`, `T158`, or `Mixed`) slabs for expanded wired capacity.
    #[inline]
    pub fn uses_q2_expert_cache(&self) -> bool {
        matches!(
            self.expert_cache_mode(),
            ExpertCacheMode::Q2 | ExpertCacheMode::T158 | ExpertCacheMode::Mixed
        )
    }

    /// Adaptive speculative draft length `k` scaled by live MoE expert cache hit rate.
    pub fn adaptive_speculative_draft_k(&self, base_k: usize) -> usize {
        if !self.adaptive_k_enabled || base_k <= 2 {
            return base_k;
        }
        let Some(ref pool) = self.vram_expert_pool else {
            return base_k;
        };
        let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let warm_floor = self.layers.len().saturating_mul(16);
        match guard.recent_hit_rate() {
            None => {
                if guard.entries.len() < warm_floor {
                    base_k.min(2)
                } else {
                    base_k
                }
            }
            Some(hr) if hr < 0.50 => base_k.min(2),
            Some(hr) if hr < 0.72 => base_k.min(3),
            Some(_) => base_k,
        }
    }

    /// Router-ahead async NVMe slab prefetcher stats `(staged_hits, total_prefetched)`.
    #[inline]
    pub fn slab_prefetch_stats(&self) -> (u64, u64) {
        #[cfg(feature = "native-io")]
        {
            self.slab_prefetcher
                .as_ref()
                .map_or((0, 0), WiredSlabPrefetcher::stats)
        }
        #[cfg(not(feature = "native-io"))]
        {
            (0, 0)
        }
    }

    /// Number of cold misses served directly from an attached `.kdsx` pre-packed expert sidecar.
    #[inline]
    pub fn sidecar_hits(&self) -> u64 {
        self.vram_expert_pool
            .as_ref()
            .map_or(0, |p| p.lock().unwrap_or_else(|e| e.into_inner()).sidecar_hits())
    }

    /// Attach or replace a pre-packed `.kdsx` expert sidecar reader at runtime.
    pub fn set_sidecar_reader(&self, reader: Option<Arc<Ds41SidecarReader>>) {
        if let Some(ref pool) = self.vram_expert_pool {
            pool.lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_sidecar(reader.clone());
        }
        #[cfg(feature = "native-io")]
        if let Some(ref pf) = self.slab_prefetcher {
            pf.set_sidecar(reader);
        }
    }

    /// Apply a compiled domain-specialized [`ExpertPruneMask`] to all MoE layers.
    pub fn apply_expert_prune_mask(&mut self, mask: &CompiledExpertPruneMask) {
        for (l_idx, layer) in self.layers.iter_mut().enumerate() {
            layer.moe.live_mask = mask.layer_flags(l_idx).map(|f| f.to_vec());
        }
    }

    /// Export a compact [`HotExpertManifest`] of the top `max_per_layer` hottest routed experts
    /// per layer (combining `freq_tracker` + `pool.touch_counts`).
    pub fn export_hot_expert_manifest(&self, max_per_layer: usize) -> HotExpertManifest {
        let touch_snap: HashMap<(usize, usize), u32> = self
            .vram_expert_pool
            .as_ref()
            .map(|p| p.lock().unwrap_or_else(|e| e.into_inner()).touch_counts.clone())
            .unwrap_or_default();
        let mut entries = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let mut per_layer: HashMap<usize, u64> = HashMap::new();
            for (eid, hits) in layer.moe.freq_tracker.ranked_hot_experts() {
                if hits > 0 {
                    per_layer.insert(eid, hits);
                }
            }
            for (&(tl, te), &tc) in &touch_snap {
                if tl == l_idx && tc > 0 {
                    let e = per_layer.entry(te).or_insert(0);
                    *e = (*e).max(tc as u64);
                }
            }
            let mut ranked: Vec<(usize, u64)> = per_layer.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(max_per_layer.max(1));
            for (eid, hits) in ranked {
                entries.push(HotExpertEntry {
                    layer_idx: l_idx,
                    expert_id: eid,
                    hits,
                });
            }
        }
        HotExpertManifest::new(self.layers.len(), entries)
    }

    /// Build a fallback [`HotExpertManifest`] ranked by checkpoint `e_score_correction_bias` prior
    /// per layer (used to pre-warm on first run before any session manifest has been saved).
    pub fn default_bias_hot_expert_manifest(&self, per_layer: usize) -> HotExpertManifest {
        let mut entries = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ref bias) = layer.moe.e_score_correction_bias {
                let mut scored: Vec<(usize, f32)> = bias
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(e, _)| layer.moe.is_expert_live(e))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let keep = per_layer.min(scored.len());
                for (rank, (eid, _)) in scored.into_iter().take(keep).enumerate() {
                    entries.push(HotExpertEntry {
                        layer_idx: l_idx,
                        expert_id: eid,
                        hits: (keep - rank) as u64,
                    });
                }
            }
        }
        HotExpertManifest::new(self.layers.len(), entries)
    }

    /// Create a lock-free [`Ds41PrewarmHandle`] for background wired-pool pre-warming.
    pub fn create_prewarm_handle(&self) -> Option<Ds41PrewarmHandle> {
        let pool = self.vram_expert_pool.as_ref().map(Arc::clone)?;
        let layer_experts: Arc<Vec<Vec<Option<DeepseekExpertMlp>>>> = Arc::new(
            self.layers
                .iter()
                .map(|l| match &l.moe.routed_experts {
                    GpuRoutedExperts::HostOffload { experts, .. } => experts.clone(),
                    _ => Vec::new(),
                })
                .collect(),
        );
        if !layer_experts.iter().any(|v| v.iter().any(Option::is_some)) {
            return None;
        }
        Some(Ds41PrewarmHandle {
            dev: Arc::clone(&self.dev),
            pool,
            layer_experts,
            cancel: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Synchronously pre-warm hot experts from `manifest` into the wired pool (CLI / benchmarks).
    pub fn prewarm_experts_blocking(
        &self,
        manifest: &HotExpertManifest,
        max_experts: Option<usize>,
    ) -> Result<usize, GpuError> {
        let Some(handle) = self.create_prewarm_handle() else {
            return Ok(0);
        };
        handle.prewarm_from_manifest(manifest, max_experts)
    }

    /// Returns `true` when native DeepSeek-V4.1 DSpark MTP (`mtp.0..2`) stages are loaded on GPU.
    #[inline]
    pub fn has_dspark_mtp(&self) -> bool {
        self.dspark_mtp.is_some()
    }

    /// Official DSpark parallel draft block size (`5` on DeepSeek-V4.1-Flash, `0` when absent).
    #[inline]
    pub fn dspark_block_size(&self) -> usize {
        self.dspark_mtp.as_ref().map_or(0, |m| m.block_size)
    }

    pub fn vram_breakdown_mb(&self) -> (usize, usize, usize, usize) {
        const MB: usize = 1024 * 1024;
        let layer_b: usize = self.layers.iter().map(GpuDeepseekV41Layer::memory_bytes).sum::<usize>()
            + self.dspark_mtp.as_ref().map_or(0, GpuDeepseekDsparkMtp::memory_bytes);
        let rope_b = self.window_rope_cos.len_bytes()
            + self.window_rope_sin.len_bytes()
            + self.compress_rope_cos.len_bytes()
            + self.compress_rope_sin.len_bytes();
        (
            self.embedding_table.as_ref().map_or(0, ComputeBuffer::len_bytes) / MB,
            rope_b / MB,
            layer_b / MB,
            self.lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes) / MB,
        )
    }

    pub fn vram_weight_bytes(&self) -> usize {
        let layer_b: usize = self.layers.iter().map(GpuDeepseekV41Layer::memory_bytes).sum::<usize>()
            + self.dspark_mtp.as_ref().map_or(0, GpuDeepseekDsparkMtp::memory_bytes);
        self.embedding_table.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + layer_b
            + self.final_norm_weight.len_bytes()
            + self.lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.window_rope_cos.len_bytes()
            + self.window_rope_sin.len_bytes()
            + self.compress_rope_cos.len_bytes()
            + self.compress_rope_sin.len_bytes()
    }

    pub fn engram_mmap_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.engram.as_ref())
            .map(GpuDeepseekEngram::mmap_bytes)
            .sum()
    }

    pub fn new_cache(&self, max_seq: usize) -> Result<GpuDeepseekV41Cache, GpuError> {
        let cap = max_seq.min(self.rope_max_seq);
        if cap == 0 {
            return Err(GpuError::InvalidArgument(
                "GpuDeepseekV41Cache max_seq must be >= 1".into(),
            ));
        }
        GpuDeepseekV41Cache::new(&self.dev, self, cap)
    }

    /// Zero-alloc in-place interleaved trailing 1D RoPE on trailing `self.rope_dim` elements of
    /// `x[seq, n_heads, dim]` (supporting both window & YaRN-compressed tables, forward & inverse,
    /// and arbitrary `pos_step` for compressed KV).
    #[allow(clippy::too_many_arguments)]
    fn apply_rope_tail_gpu(
        &self,
        x: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        dim: usize,
        pos_offset: usize,
        use_compress_rope: bool,
        inverse: bool,
        pos_step: usize,
    ) -> Result<(), GpuError> {
        let rdim = self.rope_dim;
        if rdim == 0 || rdim > dim {
            return Ok(());
        }
        let (cos_tab, sin_tab) = if use_compress_rope {
            (&self.compress_rope_cos, &self.compress_rope_sin)
        } else {
            (&self.window_rope_cos, &self.window_rope_sin)
        };
        // Bit 0 = interleaved adjacent pairs (DeepSeek-V4.1), Bit 1 = inverse (`-sin`).
        let flags = if inverse { 3u32 } else { 1u32 };
        self.dev.rope_1d_tail_bf16(
            x,
            cos_tab,
            sin_tab,
            seq,
            n_heads,
            dim,
            rdim,
            pos_offset,
            flags,
            pos_step,
        )
    }

    /// Lookup BF16 embeddings for `tokens` into a GPU buffer (using O(1) zero-copy mmap row
    /// gather when `embedding_mmap` is active, or on-device `embedding_lookup_bf16` otherwise).
    fn embed_tokens_into_gpu(
        &self,
        tokens: &[u32],
        dst: &ComputeBuffer,
    ) -> Result<(), GpuError> {
        let seq = tokens.len();
        let d = self.config.hidden_size;
        #[cfg(feature = "native-io")]
        if let Some(ref em) = self.embedding_mmap {
            let row_b = checked_mul(d, 2, "embed mmap row b")?;
            let raw = em.raw_bytes();
            let mut gathered = Vec::with_capacity(checked_mul(seq, row_b, "embed gather b")?);
            for &tok in tokens {
                let off = (tok as usize) * row_b;
                gathered.extend_from_slice(&raw[off..off + row_b]);
            }
            return self.dev.write_bytes(dst, &gathered);
        }
        let tbl = self.embedding_table.as_ref().ok_or_else(|| {
            GpuError::InvalidArgument("missing DeepSeek-V4.1 embedding table".into())
        })?;
        let tok_buf = self.dev.upload_u32(tokens)?;
        self.dev.embedding_lookup_bf16(tbl, &tok_buf, dst, seq, d)
    }

    fn embed_tokens_alloc_gpu(&self, tokens: &[u32]) -> Result<ComputeBuffer, GpuError> {
        let seq = tokens.len();
        let d = self.config.hidden_size;
        let embeds = self
            .dev
            .alloc(checked_mul(checked_mul(seq, d, "ds41 emb")?, 2, "ds41 emb b")?)?;
        self.embed_tokens_into_gpu(tokens, &embeds)?;
        Ok(embeds)
    }

    /// 1-launch GPU expand of `[seq, dim]` embeddings into `[seq, M, dim]` parallel mHC streams.
    fn expand_streams_into_gpu(
        &self,
        embeds: &ComputeBuffer,
        streams: &ComputeBuffer,
        seq: usize,
    ) -> Result<(), GpuError> {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        self.dev
            .mhc_stream_ops_bf16(streams, embeds, None, seq, m, d, 0, 1.0)
    }

    /// 1-launch GPU weighted collapse of `[seq, M, dim]` parallel mHC streams using `pre_mix[seq, M]` (`hc_pre`).
    fn collapse_streams_weighted_gpu(
        &self,
        streams: &ComputeBuffer,
        pre_mix: &ComputeBuffer,
        seq: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let out = self.dev.alloc(checked_mul(
            checked_mul(seq, d, "mhc collapse")?,
            2,
            "mhc collapse bytes",
        )?)?;
        self.dev
            .mhc_stream_ops_bf16(streams, &out, Some(pre_mix), seq, m, d, 4, 1.0)?;
        Ok(out)
    }

    /// Execute official DeepSeek-V4.1 dual-source CSA2 attention layer on GPU into `scratch.csa2_o_out`:
    /// - Zero per-layer `MTLDevice::newBuffer` allocations (uses persistent `scratch`!)
    /// - Zero blit switches for KV append (`csa2_kv_append_bf16`) and grouped `wo_a` (`FactorizedGroupedFp8`)!
    #[allow(clippy::too_many_arguments)]
    fn run_csa2_into_scratch_gpu(
        &self,
        attn: &GpuDeepseekCsa2,
        x: &ComputeBuffer,
        seq: usize,
        start_pos: usize,
        cache: &mut GpuDeepseekV41Cache,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let hidden_size = self.config.hidden_size;
        let hd = attn.head_dim;
        let end_pos = start_pos + seq;
        let has_compress = attn.compress_ratio > 0;
        let half_rot = self.rope_dim / 2;

        // 1. Query latent + own sliding-window KV latent (`wqkv_a` or `wq_a` + `wkv` on ALL layers!).
        let q_latent_owned: Option<ComputeBuffer>;
        let kvl_owned: Option<ComputeBuffer>;
        let (q_latent_ref, q_rank, kv_win_opt): (&ComputeBuffer, usize, Option<(&ComputeBuffer, usize)>) =
            if let Some(ref wqkv) = attn.wqkv_a {
                let total_out = wqkv.out_features();
                let q_r = total_out.saturating_sub(hd);
                let fused = wqkv.forward(&self.dev, x, seq, None, None)?;
                q_latent_owned = Some(self.dev.slice_cols_bf16(&fused, seq, total_out, 0, q_r)?);
                kvl_owned = Some(self.dev.slice_cols_bf16(&fused, seq, total_out, q_r, hd)?);
                (
                    q_latent_owned.as_ref().unwrap(),
                    q_r,
                    Some((kvl_owned.as_ref().unwrap(), hd)),
                )
            } else {
                let (ql_ref, qr) = if let Some(ref wqa) = attn.wq_a {
                    wqa.forward_into(&self.dev, x, &scratch.csa2_q_latent, seq, None, false)?;
                    (&scratch.csa2_q_latent, wqa.out_features())
                } else {
                    self.dev
                        .csa2_kv_append_bf16(x, &scratch.csa2_q_latent, seq, hidden_size, hidden_size, 0)?;
                    (&scratch.csa2_q_latent, hidden_size)
                };
                let kvl = if let Some(ref wkv) = attn.wkv {
                    let kv_out = wkv.out_features();
                    wkv.forward_into(&self.dev, x, &scratch.csa2_kvl, seq, None, false)?;
                    Some((&scratch.csa2_kvl, kv_out))
                } else {
                    None
                };
                (ql_ref, qr, kvl)
            };

        // 2. q_norm + `wq_b` -> `[seq, num_heads, head_dim]` + interleaved tail RoPE on GPU.
        if let Some(ref qnw) = attn.q_norm_weight {
            if attn.q_norm_dim == q_rank {
                self.dev.rms_norm_bf16(
                    q_latent_ref,
                    Some(qnw),
                    q_latent_ref,
                    seq,
                    q_rank,
                    attn.q_norm_eps,
                )?;
            }
        }
        let q_total_dim = checked_mul(attn.num_heads, hd, "csa2 q_total_dim")?;
        if let Some(ref wqb) = attn.wq_b {
            if wqb.out_features() == q_total_dim && wqb.in_features() == q_rank {
                wqb.forward_into(&self.dev, q_latent_ref, &scratch.csa2_q_buf, seq, None, false)?;
            } else {
                self.dev
                    .memset_zero(&scratch.csa2_q_buf, checked_mul(seq * q_total_dim, 2, "q zero")?)?;
            }
        } else {
            self.dev
                .memset_zero(&scratch.csa2_q_buf, checked_mul(seq * q_total_dim, 2, "q zero")?)?;
        }
        self.apply_rope_tail_gpu(
            &scratch.csa2_q_buf,
            seq,
            attn.num_heads,
            hd,
            start_pos,
            has_compress,
            false,
            1,
        )?;

        // 3. Own sliding-window KV (`kv_norm -> interleaved tail RoPE -> compute-encoder KV append`).
        if let Some((kvl, kv_raw_dim)) = kv_win_opt {
            if let Some(ref kvnw) = attn.kv_norm_weight {
                let nd = attn.kv_norm_dim;
                if nd > 0 && nd <= kv_raw_dim {
                    if nd == kv_raw_dim {
                        self.dev.rms_norm_bf16(
                            kvl,
                            Some(kvnw),
                            kvl,
                            seq,
                            kv_raw_dim,
                            attn.kv_norm_eps,
                        )?;
                    } else {
                        let prefix = self.dev.slice_cols_bf16(kvl, seq, kv_raw_dim, 0, nd)?;
                        self.dev.rms_norm_bf16(
                            &prefix,
                            Some(kvnw),
                            &prefix,
                            seq,
                            nd,
                            attn.kv_norm_eps,
                        )?;
                        let suffix = self.dev.slice_cols_bf16(
                            kvl,
                            seq,
                            kv_raw_dim,
                            nd,
                            kv_raw_dim - nd,
                        )?;
                        let merged = self
                            .dev
                            .concat_cols_bf16(&prefix, &suffix, seq, nd, kv_raw_dim - nd)?;
                        self.dev.copy_d2d(kvl, 0, &merged, 0, seq * kv_raw_dim * 2)?;
                    }
                }
            }
            self.apply_rope_tail_gpu(kvl, seq, 1, kv_raw_dim, start_pos, has_compress, false, 1)?;

            let kv_dst = &cache.window_kv_caches[attn.layer_idx];
            self.dev
                .csa2_kv_append_bf16(kvl, kv_dst, seq, kv_raw_dim, hd, start_pos)?;
        }

        // 4. Shared compressed KV + Compressor + Two-Level Sparse Indexer (`compress_ratio > 0`).
        let kv_src = attn.kv_source_layer;
        let l_comp = if has_compress {
            end_pos / attn.compress_ratio
        } else {
            0
        };
        if has_compress {
            let ratio = attn.compress_ratio;

            // 4a. `is_kv_source`: run Compressor -> pre-RoPE `indexer.wk` -> RoPE + `compress_kv_caches`.
            if attn.is_kv_source {
                if let Some(ref comp) = attn.compressor {
                    if let Some(ref c_wkv) = comp.wkv {
                        if ratio == 1 {
                            c_wkv.forward_into(
                                &self.dev,
                                x,
                                &scratch.csa2_comp_lat,
                                seq,
                                None,
                                false,
                            )?;
                            if let Some(ref nw) = comp.norm_weight {
                                self.dev.rms_norm_bf16(
                                    &scratch.csa2_comp_lat,
                                    Some(nw),
                                    &scratch.csa2_comp_lat,
                                    seq,
                                    hd,
                                    comp.norm_eps,
                                )?;
                            }
                            // Pre-RoPE compressed latent -> `indexer.wk` -> `k_norm` -> RoPE -> `indexer_keys_host`
                            if let Some(ref idx) = attn.indexer {
                                if let Some(ref wk) = idx.wk {
                                    let kdim = wk.out_features();
                                    if wk.in_features() == hd {
                                        let ik_gpu =
                                            wk.forward(&self.dev, &scratch.csa2_comp_lat, seq, None, None)?;
                                        let mut ik_host =
                                            self.dev.download_bf16_as_f32(&ik_gpu, seq * kdim)?;
                                        let ik_store = &mut cache.indexer_keys_host[attn.layer_idx];
                                        if ik_store.len() < end_pos * kdim {
                                            ik_store.resize(end_pos * kdim, 0.0);
                                        }
                                        for t in 0..seq {
                                            let pos = start_pos + t;
                                            let row = &mut ik_host[t * kdim..(t + 1) * kdim];
                                            if let Some(ref kn) = idx.k_norm {
                                                if kn.weight.len() == kdim {
                                                    kn.forward(row);
                                                }
                                            }
                                            if half_rot > 0 {
                                                let c_row = &self.compress_rope_cos_host
                                                    [pos * half_rot..(pos + 1) * half_rot];
                                                let s_row = &self.compress_rope_sin_host
                                                    [pos * half_rot..(pos + 1) * half_rot];
                                                apply_rope_tail_interleaved_inplace(
                                                    row,
                                                    self.rope_dim.min(kdim),
                                                    c_row,
                                                    s_row,
                                                    false,
                                                );
                                            }
                                            ik_store[pos * kdim..(pos + 1) * kdim]
                                                .copy_from_slice(row);
                                        }
                                    }
                                }
                            }
                            // RoPE compressed latent in-place on GPU and append via compute encoder!
                            self.apply_rope_tail_gpu(
                                &scratch.csa2_comp_lat,
                                seq,
                                1,
                                hd,
                                start_pos,
                                true,
                                false,
                                1,
                            )?;
                            if let Some(ref cbuf) = cache.compress_kv_caches[attn.layer_idx] {
                                self.dev.csa2_kv_append_bf16(
                                    &scratch.csa2_comp_lat,
                                    cbuf,
                                    seq,
                                    hd,
                                    hd,
                                    start_pos,
                                )?;
                            }
                        } else {
                            // `ratio > 1`: GPU `wkv` + `wgate`, FP32 softmax pooling over partial state.
                            let raw_kv_gpu = c_wkv.forward(&self.dev, x, seq, None, None)?;
                            let raw_kv = self.dev.download_bf16_as_f32(&raw_kv_gpu, seq * hd)?;
                            let raw_score = if let Some(ref c_wgate) = comp.wgate {
                                let sg = c_wgate.forward(&self.dev, x, seq, None, None)?;
                                self.dev.download_bf16_as_f32(&sg, seq * hd)?
                            } else {
                                vec![0.0f32; seq * hd]
                            };

                            let partial_kv = &mut cache.compressor_partial_kv[attn.layer_idx];
                            let partial_score = &mut cache.compressor_partial_score[attn.layer_idx];
                            let mut completed_groups: Vec<usize> = Vec::new();
                            let mut completed_flat: Vec<f32> = Vec::new();

                            for t in 0..seq {
                                let pos = start_pos + t;
                                let g = pos / ratio;
                                let slot = pos % ratio;
                                if partial_kv.len() <= g {
                                    partial_kv.resize_with(g + 1, || vec![vec![0.0f32; hd]; ratio]);
                                    partial_score.resize_with(g + 1, || {
                                        vec![vec![f32::NEG_INFINITY; hd]; ratio]
                                    });
                                }
                                partial_kv[g][slot].copy_from_slice(&raw_kv[t * hd..(t + 1) * hd]);
                                partial_score[g][slot]
                                    .copy_from_slice(&raw_score[t * hd..(t + 1) * hd]);

                                if slot + 1 == ratio {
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
                                    if let Some(ref norm) = comp.norm_cpu {
                                        if norm.weight.len() == hd {
                                            norm.forward(&mut lat);
                                        }
                                    }
                                    completed_groups.push(g);
                                    completed_flat.extend_from_slice(&lat);
                                }
                            }

                            if !completed_groups.is_empty() {
                                let n_comp = completed_groups.len();
                                let g0 = completed_groups[0];
                                let lat_gpu = self.dev.upload_f32_as_bf16(&completed_flat)?;

                                // Pre-RoPE compressed latent -> `indexer.wk` -> `k_norm` -> RoPE at `g * ratio`
                                if let Some(ref idx) = attn.indexer {
                                    if let Some(ref wk) = idx.wk {
                                        let kdim = wk.out_features();
                                        if wk.in_features() == hd {
                                            let ik_gpu =
                                                wk.forward(&self.dev, &lat_gpu, n_comp, None, None)?;
                                            let mut ik_host =
                                                self.dev.download_bf16_as_f32(&ik_gpu, n_comp * kdim)?;
                                            let ik_store =
                                                &mut cache.indexer_keys_host[attn.layer_idx];
                                            let last_g = completed_groups[n_comp - 1];
                                            if ik_store.len() < (last_g + 1) * kdim {
                                                ik_store.resize((last_g + 1) * kdim, 0.0);
                                            }
                                            for (j, &g) in completed_groups.iter().enumerate() {
                                                let gpos = g * ratio;
                                                let row = &mut ik_host[j * kdim..(j + 1) * kdim];
                                                if let Some(ref kn) = idx.k_norm {
                                                    if kn.weight.len() == kdim {
                                                        kn.forward(row);
                                                    }
                                                }
                                                if half_rot > 0 {
                                                    let c_row = &self.compress_rope_cos_host
                                                        [gpos * half_rot..(gpos + 1) * half_rot];
                                                    let s_row = &self.compress_rope_sin_host
                                                        [gpos * half_rot..(gpos + 1) * half_rot];
                                                    apply_rope_tail_interleaved_inplace(
                                                        row,
                                                        self.rope_dim.min(kdim),
                                                        c_row,
                                                        s_row,
                                                        false,
                                                    );
                                                }
                                                ik_store[g * kdim..(g + 1) * kdim]
                                                    .copy_from_slice(row);
                                            }
                                        }
                                    }
                                }

                                // RoPE compressed latents at `g * ratio` (`pos_step = ratio`) and store in `compress_kv_caches`
                                self.apply_rope_tail_gpu(
                                    &lat_gpu,
                                    n_comp,
                                    1,
                                    hd,
                                    g0 * ratio,
                                    true,
                                    false,
                                    ratio,
                                )?;
                                if let Some(ref cbuf) = cache.compress_kv_caches[attn.layer_idx] {
                                    self.dev.csa2_kv_append_bf16(&lat_gpu, cbuf, n_comp, hd, hd, g0)?;
                                }
                            }
                        }
                    }
                }
            }

            // 4b. `is_index_source`: exact two-level sparse top-K indexer over compressed KV.
            if attn.is_index_source {
                if l_comp == 0 {
                    cache.last_topk_gpu[attn.layer_idx] = None;
                    if attn.is_candidate_source {
                        cache.candidates_host = vec![Vec::new(); seq];
                    }
                } else if let Some(ref idx) = attn.indexer {
                    let ik_buf = &cache.indexer_keys_host[kv_src];
                    let kdim = idx.head_dim.max(1);
                    let n_ik = (ik_buf.len() / kdim).min(l_comp);
                    let cand_limit = attn
                        .candidate_topk_blocks
                        .saturating_mul(attn.candidate_block_size);
                    let cand_all_pass = if attn.is_candidate_source {
                        cand_limit == 0 || n_ik <= cand_limit
                    } else if attn.uses_candidates {
                        cache.candidates_host.len() >= seq
                            && cache
                                .candidates_host
                                .iter()
                                .take(seq)
                                .all(|row| row.iter().all(|&b| b))
                    } else {
                        true
                    };
                    // Exact 0-sync fast path: when `n_ik <= idx.topk` (e.g., <= 512 compressed keys
                    // = 512..1024 tokens!) and all candidate blocks pass, EVERY causal compressed key
                    // `[0..q_comp_len]` is selected with 100% mathematical identity — skipping `wq_b`,
                    // `weights`, and 2 full GPU synchronizations per indexer layer (16 syncs/step!).
                    if n_ik > 0 && n_ik <= idx.topk && cand_all_pass {
                        let mut actual_cols = 0usize;
                        for t in 0..seq {
                            let q_comp_len = ((start_pos + t + 1) / ratio).min(n_ik);
                            actual_cols = actual_cols.max(q_comp_len);
                        }
                        if attn.is_candidate_source {
                            cache.candidates_host = (0..seq)
                                .map(|t| {
                                    let q_comp_len = ((start_pos + t + 1) / ratio).min(n_ik);
                                    vec![true; q_comp_len]
                                })
                                .collect();
                        }
                        if actual_cols > 0 {
                            let mut idx_i32 = vec![-1i32; seq * actual_cols];
                            for t in 0..seq {
                                let q_comp_len = ((start_pos + t + 1) / ratio).min(n_ik);
                                for ki in 0..q_comp_len {
                                    idx_i32[t * actual_cols + ki] = ki as i32;
                                }
                            }
                            let idx_gpu = self.dev.upload_bytes(bytemuck::cast_slice(&idx_i32))?;
                            cache.last_topk_gpu[attn.layer_idx] = Some((idx_gpu, actual_cols));
                        } else {
                            cache.last_topk_gpu[attn.layer_idx] = None;
                        }
                    } else if let Some(ref wqb_idx) = idx.wq_b {
                        if n_ik > 0 && wqb_idx.in_features() == q_rank {
                            let iq_out = wqb_idx.out_features();
                            let ih_count = (iq_out / kdim).max(1);
                            let iq_gpu = wqb_idx.forward(&self.dev, q_latent_ref, seq, None, None)?;
                            let rope_on_gpu = self.rope_dim > 0 && self.rope_dim <= kdim;
                            if rope_on_gpu {
                                self.apply_rope_tail_gpu(
                                    &iq_gpu,
                                    seq,
                                    ih_count,
                                    kdim,
                                    start_pos,
                                    true,
                                    false,
                                    1,
                                )?;
                            }
                            let mut iq_host = self.dev.download_bf16_as_f32(&iq_gpu, seq * iq_out)?;
                            if !rope_on_gpu && half_rot > 0 {
                                for t in 0..seq {
                                    let pos = start_pos + t;
                                    let c_row = &self.compress_rope_cos_host
                                        [pos * half_rot..(pos + 1) * half_rot];
                                    let s_row = &self.compress_rope_sin_host
                                        [pos * half_rot..(pos + 1) * half_rot];
                                    for h in 0..ih_count {
                                        let qv = &mut iq_host
                                            [t * iq_out + h * kdim..t * iq_out + (h + 1) * kdim];
                                        apply_rope_tail_interleaved_inplace(
                                            qv,
                                            self.rope_dim.min(kdim),
                                            c_row,
                                            s_row,
                                            false,
                                        );
                                    }
                                }
                            }

                            let w_scale = (kdim as f32).sqrt().recip()
                                * (ih_count as f32).sqrt().recip();
                            let hw_host = if let Some(ref ww) = idx.weights {
                                if ww.in_features() == hidden_size && ww.out_features() == ih_count {
                                    let hw_gpu = ww.forward(&self.dev, x, seq, None, None)?;
                                    let mut hw =
                                        self.dev.download_bf16_as_f32(&hw_gpu, seq * ih_count)?;
                                    for w in &mut hw {
                                        *w *= w_scale;
                                    }
                                    hw
                                } else {
                                    vec![w_scale; seq * ih_count]
                                }
                            } else {
                                vec![w_scale; seq * ih_count]
                            };

                            let mut actual_cols = 0usize;
                            let mut per_q: Vec<Vec<usize>> = Vec::with_capacity(seq);
                            let mut next_candidates = if attn.is_candidate_source {
                                Vec::with_capacity(seq)
                            } else {
                                Vec::new()
                            };

                            for t in 0..seq {
                                let q_pos = start_pos + t;
                                let q_comp_len = ((q_pos + 1) / ratio).min(n_ik);
                                let mut scores = vec![f32::NEG_INFINITY; n_ik];
                                let iq_t = &iq_host[t * iq_out..(t + 1) * iq_out];
                                let hw_t = &hw_host[t * ih_count..(t + 1) * ih_count];

                                #[cfg(feature = "parallel")]
                                if q_comp_len >= 256 {
                                    scores[..q_comp_len]
                                        .par_iter_mut()
                                        .enumerate()
                                        .for_each(|(ki, sc)| {
                                            let kv = &ik_buf[ki * kdim..(ki + 1) * kdim];
                                            let mut total_s = 0.0f32;
                                            for h in 0..ih_count {
                                                let qv = &iq_t[h * kdim..(h + 1) * kdim];
                                                let dot = dense_dot_dense_simd(qv, kv).max(0.0);
                                                total_s += hw_t[h] * dot;
                                            }
                                            *sc = total_s;
                                        });
                                } else {
                                    for (ki, sc) in scores.iter_mut().enumerate().take(q_comp_len) {
                                        let kv = &ik_buf[ki * kdim..(ki + 1) * kdim];
                                        let mut total_s = 0.0f32;
                                        for h in 0..ih_count {
                                            let qv = &iq_t[h * kdim..(h + 1) * kdim];
                                            let dot = dense_dot_dense_simd(qv, kv).max(0.0);
                                            total_s += hw_t[h] * dot;
                                        }
                                        *sc = total_s;
                                    }
                                }
                                #[cfg(not(feature = "parallel"))]
                                for (ki, sc) in scores.iter_mut().enumerate().take(q_comp_len) {
                                    let kv = &ik_buf[ki * kdim..(ki + 1) * kdim];
                                    let mut total_s = 0.0f32;
                                    for h in 0..ih_count {
                                        let qv = &iq_t[h * kdim..(h + 1) * kdim];
                                        let dot = dense_dot_dense_simd(qv, kv).max(0.0);
                                        total_s += hw_t[h] * dot;
                                    }
                                    *sc = total_s;
                                }

                                if attn.is_candidate_source {
                                    let keep = select_candidate_blocks_row(
                                        &scores,
                                        q_comp_len,
                                        attn.candidate_topk_blocks,
                                        attn.candidate_block_size,
                                    );
                                    next_candidates.push(keep);
                                } else if attn.uses_candidates {
                                    if let Some(keep) = cache.candidates_host.get(t) {
                                        for (ki, sc) in scores.iter_mut().enumerate() {
                                            if !keep.get(ki).copied().unwrap_or(false) {
                                                *sc = f32::NEG_INFINITY;
                                            }
                                        }
                                    }
                                }

                                if q_comp_len == 0 {
                                    per_q.push(Vec::new());
                                } else {
                                    let topk = idx.topk.min(n_ik);
                                    let mut indexed: Vec<(usize, f32)> =
                                        scores.iter().copied().enumerate().collect();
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
                                    actual_cols = actual_cols.max(chosen.len());
                                    per_q.push(chosen);
                                }
                            }

                            if attn.is_candidate_source {
                                cache.candidates_host = next_candidates;
                            }
                            if actual_cols > 0 {
                                let mut idx_i32 = vec![-1i32; seq * actual_cols];
                                for (t, chosen) in per_q.iter().enumerate() {
                                    for (j, &ki) in chosen.iter().enumerate() {
                                        idx_i32[t * actual_cols + j] = ki as i32;
                                    }
                                }
                                let idx_gpu = self.dev.upload_bytes(bytemuck::cast_slice(&idx_i32))?;
                                cache.last_topk_gpu[attn.layer_idx] = Some((idx_gpu, actual_cols));
                            } else {
                                cache.last_topk_gpu[attn.layer_idx] = None;
                            }
                        } else {
                            cache.last_topk_gpu[attn.layer_idx] = None;
                        }
                    } else {
                        cache.last_topk_gpu[attn.layer_idx] = None;
                    }
                }
            }
        }

        // 5. Execute dual-source `csa2_sparse_attention_bf16` into persistent `scratch.csa2_attn_out`!
        let attn_out_dim = checked_mul(attn.num_heads, attn.v_dim, "csa2 attn_out_dim")?;
        let scale = (hd as f32).sqrt().recip();
        let compress_kv_avail = if has_compress && l_comp > 0 {
            cache.compress_kv_caches[kv_src].as_ref()
        } else {
            None
        };
        let (compress_kv_opt, sparse_opt, topk_len, l_comp_eff) = if let Some(ckv) = compress_kv_avail {
            if let Some((ref idx_buf, cols)) = cache.last_topk_gpu[attn.index_source_layer] {
                if cols > 0 {
                    (Some(ckv), Some(idx_buf), cols, l_comp)
                } else {
                    (None, None, 0usize, 0usize)
                }
            } else {
                (None, None, 0usize, 0usize)
            }
        } else {
            (None, None, 0usize, 0usize)
        };
        self.dev.csa2_sparse_attention_bf16(
            &scratch.csa2_q_buf,
            &cache.window_kv_caches[attn.layer_idx],
            compress_kv_opt,
            sparse_opt,
            attn.attn_sink_gpu.as_ref(),
            &scratch.csa2_attn_out,
            seq,
            end_pos,
            l_comp_eff,
            attn.num_heads,
            hd,
            attn.v_dim,
            start_pos,
            attn.sliding_window,
            topk_len,
            scale,
        )?;

        // 6. Apply INVERSE interleaved tail RoPE on `attn_out[..., -qk_rope_head_dim:]`!
        if attn.v_dim == hd && self.rope_dim > 0 {
            self.apply_rope_tail_gpu(
                &scratch.csa2_attn_out,
                seq,
                attn.num_heads,
                hd,
                start_pos,
                has_compress,
                true,
                1,
            )?;
        }

        // 7. 1-launch fused grouped FP8 `wo_a -> wo_b` directly into `scratch.csa2_o_out` (ZERO allocs/blits!).
        attn.out_proj.forward_into_gpu(
            &self.dev,
            &scratch.csa2_attn_out,
            &scratch.csa2_o_out,
            &scratch.csa2_o_mid,
            seq,
            attn_out_dim,
            hidden_size,
        )
    }

    /// Core GPU forward pass on BF16 embeddings `[seq, hidden_size]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_gpu(
        &self,
        embeds: &ComputeBuffer,
        seq: usize,
        engram_tokens: Option<&[u32]>,
        cache: &mut GpuDeepseekV41Cache,
        extract_layer: Option<usize>,
        return_all_tokens: bool,
        draft_mode: bool,
        on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<ComputeBuffer, GpuError> {
        let pos_offset = cache.current_len;
        let total_seq = pos_offset
            .checked_add(seq)
            .ok_or_else(|| GpuError::InvalidArgument("ds41 sequence overflow".into()))?;
        if total_seq > cache.max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "DeepSeek-V4.1 KV cache capacity exceeded: pos_offset({pos_offset}) + {seq} > {}",
                cache.max_seq
            )));
        }
        if total_seq > self.rope_max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "DeepSeek-V4.1 RoPE capacity exceeded: {total_seq} > {}",
                self.rope_max_seq
            )));
        }

        // Borrow persistent zero-alloc scratch arena from `cache` (restored before returning!).
        let mut scratch = cache.take_or_alloc_scratch(&self.dev, self, seq)?;
        let res = self.forward_embeds_with_scratch_gpu(
            embeds,
            seq,
            engram_tokens,
            cache,
            &mut scratch,
            extract_layer,
            return_all_tokens,
            draft_mode,
            on_progress,
        );
        cache.return_scratch(scratch);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_with_scratch_gpu(
        &self,
        embeds: &ComputeBuffer,
        seq: usize,
        engram_tokens: Option<&[u32]>,
        cache: &mut GpuDeepseekV41Cache,
        scratch: &mut GpuDs41Scratch,
        extract_layer: Option<usize>,
        return_all_tokens: bool,
        draft_mode: bool,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<ComputeBuffer, GpuError> {
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let pos_offset = cache.current_len;
        let total_seq = pos_offset + seq;

        // Official `make_identity_pre_mix`: one-hot `[1.0, 0.0, ..., 0.0]` per token before layer 0!
        let mut init_pre_mix = vec![0.0f32; seq * m];
        for t in 0..seq {
            init_pre_mix[t * m] = 1.0;
        }
        self.dev
            .write_bytes(&scratch.pre_mix_a, bytemuck::cast_slice(&init_pre_mix))?;

        self.expand_streams_into_gpu(embeds, &scratch.streams_a, seq)?;
        let mut cur_is_a = true;

        let num_layers = self.layers.len();
        let prof = ds41_profile_enabled();
        let mut t_engram_ns = 0u64;
        let mut t_attn_mhc_ns = 0u64;
        let mut t_csa2_ns = 0u64;
        let mut t_ffn_mhc_ns = 0u64;
        let mut t_moe_ns = 0u64;
        let mut t_other_ns = 0u64;

        // When native DSpark MTP is present, capture unweighted stream means `h.mean(dim=2)`
        // at the attention INPUT of `mtp.target_layer_ids` (`[37, 38, 39]`) to keep MTP KV in sync!
        let mut dspark_target_bufs: Vec<Option<ComputeBuffer>> =
            if !draft_mode && extract_layer.is_none() {
                if let Some(ref mtp) = self.dspark_mtp {
                    if cache.mtp_window_kv_caches.len() == mtp.layers.len() {
                        (0..mtp.target_layer_ids.len()).map(|_| None).collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (streams_cur, streams_nxt) = if cur_is_a {
                (&scratch.streams_a, &scratch.streams_b)
            } else {
                (&scratch.streams_b, &scratch.streams_a)
            };

            // 1. Optional Engram conditional memory (host-offloaded mmap gather -> GPU wkv -> 1-launch GPU gate!)
            if let (Some(toks), Some(ref eg)) = (engram_tokens, &layer.engram) {
                let t0 = if prof {
                    let _ = self.dev.synchronize();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                eg.forward_streams_gpu(
                    &self.dev,
                    streams_cur,
                    toks,
                    &self.engram_compressor,
                    &mut cache.engram_recent_tokens[l_idx],
                    &mut cache.engram_conv_states[l_idx],
                    d,
                    scratch,
                )?;
                if let Some(t) = t0 {
                    let _ = self.dev.synchronize();
                    t_engram_ns += t.elapsed().as_nanos() as u64;
                }
            }

            // Capture DSpark target layer stream mean BEFORE attention (official `model.py` line 1272!).
            if !dspark_target_bufs.is_empty() {
                if let Some(ref mtp) = self.dspark_mtp {
                    if let Some(slot) = mtp.target_layer_ids.iter().position(|&id| id == l_idx) {
                        let mean_buf = self.dev.alloc(checked_mul(
                            checked_mul(seq, d, "dspark target mean elems")?,
                            2,
                            "dspark target mean bytes",
                        )?)?;
                        // mode 1 = exact unweighted `h.mean(dim=2)` across `hc_mult` streams!
                        self.dev.mhc_stream_ops_bf16(
                            streams_cur,
                            &mean_buf,
                            None,
                            seq,
                            m,
                            d,
                            1,
                            1.0,
                        )?;
                        dspark_target_bufs[slot] = Some(mean_buf);
                    }
                }
            }

            // 2. CSA2 Attention wrapped in shifted Single-Pass mHC (`pre_mix_a` -> `pre_mix_b`)
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            layer.attn_mhc.compute_read_gpu_scratch(
                &self.dev,
                streams_cur,
                &scratch.pre_mix_a,
                &scratch.pre_mix_b,
                seq,
                d,
                scratch,
            )?;
            self.dev.rms_norm_bf16(
                &scratch.h_in,
                Some(&layer.attn_norm_weight),
                &scratch.norm_buf,
                seq,
                d,
                layer.attn_norm_eps,
            )?;
            if let Some(t) = t0 {
                let _ = self.dev.synchronize();
                t_attn_mhc_ns += t.elapsed().as_nanos() as u64;
            }
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            self.run_csa2_into_scratch_gpu(
                &layer.attention,
                &scratch.norm_buf,
                seq,
                pos_offset,
                cache,
                scratch,
            )?;
            if let Some(t) = t0 {
                let _ = self.dev.synchronize();
                t_csa2_ns += t.elapsed().as_nanos() as u64;
            }
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            layer.attn_mhc.write_back_gpu(
                &self.dev,
                streams_cur,
                &scratch.csa2_o_out,
                &scratch.h_post,
                &scratch.h_res,
                streams_nxt,
                seq,
                d,
            )?;
            cur_is_a = !cur_is_a;

            let (streams_cur, streams_nxt) = if cur_is_a {
                (&scratch.streams_a, &scratch.streams_b)
            } else {
                (&scratch.streams_b, &scratch.streams_a)
            };

            // 3. Sparse MXFP4 MoE / FFN wrapped in shifted Single-Pass mHC (`pre_mix_b` -> `pre_mix_a`)
            layer.ffn_mhc.compute_read_gpu_scratch(
                &self.dev,
                streams_cur,
                &scratch.pre_mix_b,
                &scratch.pre_mix_a,
                seq,
                d,
                scratch,
            )?;
            self.dev.rms_norm_bf16(
                &scratch.h_in,
                Some(&layer.mlp_norm_weight),
                &scratch.norm_buf,
                seq,
                d,
                layer.mlp_norm_eps,
            )?;
            if let Some(t) = t0 {
                let _ = self.dev.synchronize();
                t_ffn_mhc_ns += t.elapsed().as_nanos() as u64;
            }
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            if draft_mode && seq == 1 {
                layer
                    .moe
                    .forward_draft_into_scratch_gpu(&self.dev, &scratch.norm_buf, d, scratch)?;
            } else {
                #[cfg(feature = "native-io")]
                let prefetch_next = if seq == 1 {
                    self.prefetch_worker.as_ref().and_then(|worker| {
                        self.layers
                            .get(l_idx + 1)
                            .map(|next_l| (worker, l_idx + 1, &next_l.moe))
                    })
                } else {
                    None
                };
                #[cfg(feature = "native-io")]
                let slab_prefetch_next = if seq <= 8 {
                    self.slab_prefetcher.as_ref().and_then(|pf| {
                        self.layers
                            .get(l_idx + 1)
                            .map(|next_l| (pf, l_idx + 1, &next_l.moe))
                    })
                } else {
                    None
                };
                layer.moe.forward_into_scratch_gpu(
                    &self.dev,
                    &scratch.norm_buf,
                    seq,
                    d,
                    scratch,
                    #[cfg(feature = "native-io")]
                    prefetch_next,
                    #[cfg(feature = "native-io")]
                    slab_prefetch_next,
                    #[cfg(feature = "native-io")]
                    self.slab_prefetcher.as_ref(),
                )?;
            }
            if let Some(t) = t0 {
                let _ = self.dev.synchronize();
                t_moe_ns += t.elapsed().as_nanos() as u64;
            }
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            layer.ffn_mhc.write_back_gpu(
                &self.dev,
                streams_cur,
                &scratch.moe_out,
                &scratch.h_post,
                &scratch.h_res,
                streams_nxt,
                seq,
                d,
            )?;
            if let Some(t) = t0 {
                let _ = self.dev.synchronize();
                t_other_ns += t.elapsed().as_nanos() as u64;
            }
            cur_is_a = !cur_is_a;

            let streams_after = if cur_is_a {
                &scratch.streams_a
            } else {
                &scratch.streams_b
            };

            if seq > 1 {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(l_idx + 1, num_layers);
                }
            }

            if extract_layer == Some(l_idx) {
                cache.current_len = total_seq;
                let collapsed =
                    self.collapse_streams_weighted_gpu(streams_after, &scratch.pre_mix_a, seq)?;
                return if return_all_tokens || seq == 1 {
                    Ok(collapsed)
                } else {
                    let row_bytes = d * 2;
                    let last = self.dev.alloc(row_bytes)?;
                    self.dev
                        .copy_d2d(&last, 0, &collapsed, (seq - 1) * row_bytes, row_bytes)?;
                    Ok(last)
                };
            }
        }

        let streams_final = if cur_is_a {
            &scratch.streams_a
        } else {
            &scratch.streams_b
        };
        cache.current_len = total_seq;
        // Synchronize native DSpark MTP sliding-window KV caches with `[pos_offset .. total_seq]`.
        if !dspark_target_bufs.is_empty() && dspark_target_bufs.iter().all(Option::is_some) {
            if let Some(ref mtp) = self.dspark_mtp {
                let mut main_hidden = dspark_target_bufs[0].take().unwrap();
                let mut cur_cols = d;
                for slot in dspark_target_bufs.iter_mut().skip(1) {
                    let next_b = slot.take().unwrap();
                    main_hidden = self.dev.concat_cols_bf16(&main_hidden, &next_b, seq, cur_cols, d)?;
                    cur_cols += d;
                }
                self.dspark_update_window_kv_gpu(mtp, &main_hidden, seq, pos_offset, cache, scratch)?;
            }
        }
        // Official final collapse: `h = hc_pre(h, pre_mix)` -> `final_norm` -> `head`!
        let collapsed =
            self.collapse_streams_weighted_gpu(streams_final, &scratch.pre_mix_a, seq)?;
        let out_buf = if return_all_tokens {
            self.dev.rms_norm_bf16(
                &collapsed,
                Some(&self.final_norm_weight),
                &collapsed,
                seq,
                d,
                self.final_norm_eps,
            )?;
            collapsed
        } else if seq == 1 {
            self.dev.rms_norm_bf16(
                &collapsed,
                Some(&self.final_norm_weight),
                &collapsed,
                1,
                d,
                self.final_norm_eps,
            )?;
            collapsed
        } else {
            let row_bytes = d * 2;
            let last = self.dev.alloc(row_bytes)?;
            self.dev
                .copy_d2d(&last, 0, &collapsed, (seq - 1) * row_bytes, row_bytes)?;
            self.dev.rms_norm_bf16(
                &last,
                Some(&self.final_norm_weight),
                &last,
                1,
                d,
                self.final_norm_eps,
            )?;
            last
        };

        if prof {
            eprintln!(
                "  [layer-prof seq={seq}] engram={:.1}ms attn_mhc={:.1}ms csa2={:.1}ms ffn_mhc={:.1}ms moe_total={:.1}ms wb={:.1}ms",
                t_engram_ns as f64 / 1e6,
                t_attn_mhc_ns as f64 / 1e6,
                t_csa2_ns as f64 / 1e6,
                t_ffn_mhc_ns as f64 / 1e6,
                t_moe_ns as f64 / 1e6,
                t_other_ns as f64 / 1e6,
            );
        }

        Ok(out_buf)
    }

    pub fn forward_last_hidden_device(
        &self,
        tokens: &[u32],
        cache: &mut GpuDeepseekV41Cache,
    ) -> Result<ComputeBuffer, GpuError> {
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_tokens requires at least one token".into(),
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(GpuError::InvalidArgument(format!(
                    "token[{i}]={tok} out of range for vocab_size={}",
                    self.config.vocab_size
                )));
            }
        }
        let embeds = self.embed_tokens_alloc_gpu(tokens)?;
        self.forward_embeds_gpu(&embeds, seq, Some(tokens), cache, None, false, false, None)
    }

    /// Prefill (or continue) `tokens` on GPU and return the post-final-norm hidden state of the
    /// final token, firing `on_progress(layer_done, num_layers)` after each layer when `seq > 1`.
    pub fn forward_tokens_hidden_with_progress(
        &self,
        tokens: &[u32],
        cache: &mut GpuDeepseekV41Cache,
        on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<Vec<f32>, GpuError> {
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_tokens_hidden_with_progress requires at least one token".into(),
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(GpuError::InvalidArgument(format!(
                    "token[{i}]={tok} out of range for vocab_size={}",
                    self.config.vocab_size
                )));
            }
        }
        let d = self.config.hidden_size;
        let embeds = self.embed_tokens_alloc_gpu(tokens)?;
        let last_h = self.forward_embeds_gpu(
            &embeds,
            seq,
            Some(tokens),
            cache,
            None,
            false,
            false,
            on_progress,
        )?;
        self.dev.download_bf16_as_f32(&last_h, d)
    }

    /// Append `main_hidden[seq, n_targets * hidden_size]` into all DSpark MTP stages' linear
    /// sliding-window KV caches at positions `[pos_offset .. pos_offset + seq]`.
    fn dspark_update_window_kv_gpu(
        &self,
        mtp: &GpuDeepseekDsparkMtp,
        main_hidden: &ComputeBuffer,
        seq: usize,
        pos_offset: usize,
        cache: &mut GpuDeepseekV41Cache,
        scratch: &GpuDs41Scratch,
    ) -> Result<(), GpuError> {
        let d = self.config.hidden_size;
        let hd = self.config.head_dim;
        let main_x = mtp.main_proj.forward(&self.dev, main_hidden, seq, None, None)?;
        self.dev.rms_norm_bf16(
            &main_x,
            Some(&mtp.main_norm_weight),
            &main_x,
            seq,
            d,
            mtp.main_norm_eps,
        )?;
        for (s, mtp_layer) in mtp.layers.iter().enumerate() {
            let Some(ref wkv) = mtp_layer.attention.wkv else {
                continue;
            };
            wkv.forward_into(&self.dev, &main_x, &scratch.csa2_kvl, seq, None, false)?;
            if let Some(ref knw) = mtp_layer.attention.kv_norm_weight {
                if mtp_layer.attention.kv_norm_dim == hd {
                    self.dev.rms_norm_bf16(
                        &scratch.csa2_kvl,
                        Some(knw),
                        &scratch.csa2_kvl,
                        seq,
                        hd,
                        mtp_layer.attention.kv_norm_eps,
                    )?;
                }
            }
            if self.rope_dim > 0 {
                self.apply_rope_tail_gpu(
                    &scratch.csa2_kvl,
                    seq,
                    1,
                    hd,
                    pos_offset,
                    false,
                    false,
                    1,
                )?;
            }
            self.dev.csa2_kv_append_bf16(
                &scratch.csa2_kvl,
                &cache.mtp_window_kv_caches[s],
                seq,
                hd,
                hd,
                pos_offset,
            )?;
        }
        if pos_offset == 0 || cache.mtp_kv_valid_len == pos_offset {
            cache.mtp_kv_valid_len = pos_offset + seq;
        }
        Ok(())
    }

    /// Returns `true` when native DSpark MTP can draft right now for `cache` (requires loaded MTP
    /// stages and at least 1 populated position in `cache.mtp_window_kv_caches`).
    #[inline]
    pub fn can_dspark_draft(&self, cache: &GpuDeepseekV41Cache) -> bool {
        let Some(ref mtp) = self.dspark_mtp else {
            return false;
        };
        cache.current_len >= 1
            && cache.mtp_kv_valid_len == cache.current_len
            && cache.mtp_window_kv_caches.len() == mtp.layers.len()
            && cache.current_len + mtp.block_size <= self.rope_max_seq
    }

    /// Execute ONE native DeepSeek-V4.1 **DSpark MTP** forward pass (`mtp.0..2`, 3 lightweight
    /// 128-expert top-3 stages!) to propose up to `max_draft` (`<= 5`) lossless speculative draft
    /// tokens in parallel, refined sequentially by `mtp.2.markov_head`!
    ///
    /// Does NOT mutate `cache`'s KV caches or `cache.current_len`, so no rollback is required
    /// before running `forward_verify_tokens_logits`.
    pub fn forward_dspark_draft_block<F>(
        &self,
        seed_token: u32,
        cache: &mut GpuDeepseekV41Cache,
        max_draft: usize,
        mut pick_next: F,
    ) -> Result<(), GpuError>
    where
        F: FnMut(usize, &mut [f32]) -> Result<Option<u32>, GpuError>,
    {
        let Some(ref mtp) = self.dspark_mtp else {
            return Err(GpuError::InvalidArgument("DSpark MTP not loaded".into()));
        };
        if !self.can_dspark_draft(cache) || max_draft == 0 {
            return Ok(());
        }
        let bs = mtp.block_size;
        let effective_k = max_draft.min(bs);
        let d = self.config.hidden_size;
        let m = self.ds_config.hc_mult.max(1);
        let hd = self.config.head_dim;
        let v = self.config.vocab_size;
        let base_len = cache.current_len;

        // 1. Official `DSparkBlock::forward_embed`: `[seed_token, NOISE, NOISE, NOISE, NOISE]`.
        let mut draft_input_ids = vec![mtp.noise_token_id; bs];
        draft_input_ids[0] = seed_token;
        let embeds = self.embed_tokens_alloc_gpu(&draft_input_ids)?;

        let scratch = cache.take_or_alloc_scratch(&self.dev, self, bs)?;
        let res = (|| -> Result<(), GpuError> {
            let mut init_pre_mix = vec![0.0f32; bs * m];
            for t in 0..bs {
                init_pre_mix[t * m] = 1.0;
            }
            self.dev
                .write_bytes(&scratch.pre_mix_a, bytemuck::cast_slice(&init_pre_mix))?;
            self.expand_streams_into_gpu(&embeds, &scratch.streams_a, bs)?;
            let mut cur_is_a = true;

            // 2. Run all 3 DSpark stages (`mtp.0..2`) at RoPE positions `[base_len .. base_len + bs]`.
            for (s, layer) in mtp.layers.iter().enumerate() {
                let (streams_cur, streams_nxt) = if cur_is_a {
                    (&scratch.streams_a, &scratch.streams_b)
                } else {
                    (&scratch.streams_b, &scratch.streams_a)
                };

                // 2a. Shifted mHC read + attn_norm
                layer.attn_mhc.compute_read_gpu_scratch(
                    &self.dev,
                    streams_cur,
                    &scratch.pre_mix_a,
                    &scratch.pre_mix_b,
                    bs,
                    d,
                    &scratch,
                )?;
                self.dev.rms_norm_bf16(
                    &scratch.h_in,
                    Some(&layer.attn_norm_weight),
                    &scratch.norm_buf,
                    bs,
                    d,
                    layer.attn_norm_eps,
                )?;

                // 2b. `DSparkAttention`: attend to `mtp_window_kv_caches[s][max(0, base_len-win)..base_len]`
                //     UNION all `bs` bidirectional `draft_kv` slots!
                let attn = &layer.attention;
                let q_rank = if let Some(ref wqa) = attn.wq_a {
                    wqa.forward_into(&self.dev, &scratch.norm_buf, &scratch.csa2_q_latent, bs, None, false)?;
                    wqa.out_features()
                } else {
                    return Err(GpuError::InvalidArgument("DSpark attn missing wq_a".into()));
                };
                if let Some(ref qnw) = attn.q_norm_weight {
                    if attn.q_norm_dim == q_rank {
                        self.dev.rms_norm_bf16(
                            &scratch.csa2_q_latent,
                            Some(qnw),
                            &scratch.csa2_q_latent,
                            bs,
                            q_rank,
                            attn.q_norm_eps,
                        )?;
                    }
                }
                let wqb = attn.wq_b.as_ref().ok_or_else(|| {
                    GpuError::InvalidArgument("DSpark attn missing wq_b".into())
                })?;
                wqb.forward_into(&self.dev, &scratch.csa2_q_latent, &scratch.csa2_q_buf, bs, None, false)?;
                if self.rope_dim > 0 {
                    self.apply_rope_tail_gpu(
                        &scratch.csa2_q_buf,
                        bs,
                        attn.num_heads,
                        hd,
                        base_len,
                        false,
                        false,
                        1,
                    )?;
                }

                let wkv = attn.wkv.as_ref().ok_or_else(|| {
                    GpuError::InvalidArgument("DSpark attn missing wkv".into())
                })?;
                wkv.forward_into(&self.dev, &scratch.norm_buf, &scratch.csa2_kvl, bs, None, false)?;
                if let Some(ref knw) = attn.kv_norm_weight {
                    if attn.kv_norm_dim == hd {
                        self.dev.rms_norm_bf16(
                            &scratch.csa2_kvl,
                            Some(knw),
                            &scratch.csa2_kvl,
                            bs,
                            hd,
                            attn.kv_norm_eps,
                        )?;
                    }
                }
                if self.rope_dim > 0 {
                    self.apply_rope_tail_gpu(
                        &scratch.csa2_kvl,
                        bs,
                        1,
                        hd,
                        base_len,
                        false,
                        false,
                        1,
                    )?;
                }

                // Exact dual-source attention:
                // - Source A (`kv_cache` = `mtp_window_kv_caches[s]`, `l_kv = base_len`, `causal_offset = base_len`):
                //   attends to `[max(0, base_len - sliding_window) .. base_len]` for EVERY draft query!
                // - Source B (`compress_kv` = `scratch.csa2_kvl`, `l_compress = bs`, `sparse_idx = [[0..bs]; bs]`):
                //   attends bidirectionally to ALL `bs` draft slots!
                let scale = (hd as f32).sqrt().recip();
                self.dev.csa2_sparse_attention_bf16(
                    &scratch.csa2_q_buf,
                    &cache.mtp_window_kv_caches[s],
                    Some(&scratch.csa2_kvl),
                    Some(&mtp.draft_topk_idx_gpu),
                    attn.attn_sink_gpu.as_ref(),
                    &scratch.csa2_attn_out,
                    bs,
                    base_len,
                    bs,
                    attn.num_heads,
                    hd,
                    attn.v_dim,
                    base_len,
                    attn.sliding_window,
                    bs,
                    scale,
                )?;
                if attn.v_dim == hd && self.rope_dim > 0 {
                    self.apply_rope_tail_gpu(
                        &scratch.csa2_attn_out,
                        bs,
                        attn.num_heads,
                        hd,
                        base_len,
                        false,
                        true,
                        1,
                    )?;
                }
                let attn_out_dim = checked_mul(attn.num_heads, attn.v_dim, "dspark attn_out_dim")?;
                attn.out_proj.forward_into_gpu(
                    &self.dev,
                    &scratch.csa2_attn_out,
                    &scratch.csa2_o_out,
                    &scratch.csa2_o_mid,
                    bs,
                    attn_out_dim,
                    d,
                )?;

                // 2c. Attention write-back + FFN mHC + MoE (128 experts, top-3!)
                layer.attn_mhc.write_back_gpu(
                    &self.dev,
                    streams_cur,
                    &scratch.csa2_o_out,
                    &scratch.h_post,
                    &scratch.h_res,
                    streams_nxt,
                    bs,
                    d,
                )?;
                cur_is_a = !cur_is_a;

                let (streams_cur, streams_nxt) = if cur_is_a {
                    (&scratch.streams_a, &scratch.streams_b)
                } else {
                    (&scratch.streams_b, &scratch.streams_a)
                };
                layer.ffn_mhc.compute_read_gpu_scratch(
                    &self.dev,
                    streams_cur,
                    &scratch.pre_mix_b,
                    &scratch.pre_mix_a,
                    bs,
                    d,
                    &scratch,
                )?;
                self.dev.rms_norm_bf16(
                    &scratch.h_in,
                    Some(&layer.mlp_norm_weight),
                    &scratch.norm_buf,
                    bs,
                    d,
                    layer.mlp_norm_eps,
                )?;
                layer.moe.forward_into_scratch_gpu(
                    &self.dev,
                    &scratch.norm_buf,
                    bs,
                    d,
                    &scratch,
                    #[cfg(feature = "native-io")]
                    None,
                    #[cfg(feature = "native-io")]
                    None,
                    #[cfg(feature = "native-io")]
                    None,
                )?;
                layer.ffn_mhc.write_back_gpu(
                    &self.dev,
                    streams_cur,
                    &scratch.moe_out,
                    &scratch.h_post,
                    &scratch.h_res,
                    streams_nxt,
                    bs,
                    d,
                )?;
                cur_is_a = !cur_is_a;
            }

            // 3. Official `DSparkBlock::forward_head`:
            //    `x = hc_pre(h, pre_mix)` -> `logits = main_head(mtp.last.norm(x))` (`[bs, V]`)
            //    followed by sequential `markov_head` refinement for `i = 0..effective_k`!
            let streams_final = if cur_is_a {
                &scratch.streams_a
            } else {
                &scratch.streams_b
            };
            let collapsed =
                self.collapse_streams_weighted_gpu(streams_final, &scratch.pre_mix_a, bs)?;
            self.dev.rms_norm_bf16(
                &collapsed,
                Some(&mtp.final_norm_weight),
                &collapsed,
                bs,
                d,
                mtp.final_norm_eps,
            )?;
            let base_logits_gpu = self.run_lm_head_batch_device(&collapsed, bs)?;
            let mut base_logits_flat = self.dev.download_bf16_as_f32(&base_logits_gpu, bs * v)?;

            let min_margin = mtp.min_margin;

            let mut cur_tok = seed_token;
            for i in 0..effective_k {
                let row_bf16 = mtp.markov_embed.row_bf16_bytes(cur_tok);
                self.dev.write_bytes(&mtp.markov_emb_buf, row_bf16)?;
                mtp.markov_head.forward_into(
                    &self.dev,
                    &mtp.markov_emb_buf,
                    &mtp.markov_logits_buf,
                    1,
                    None,
                    false,
                )?;
                let bias = self.dev.download_bf16_as_f32(&mtp.markov_logits_buf, v)?;
                let row_logits = &mut base_logits_flat[i * v..(i + 1) * v];
                for (dst, &b) in row_logits.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
                let stop_low_conf = if min_margin > 0.0 && i > 0 {
                    let mut top1 = f32::NEG_INFINITY;
                    let mut top2 = f32::NEG_INFINITY;
                    for &lv in row_logits.iter() {
                        if lv > top1 {
                            top2 = top1;
                            top1 = lv;
                        } else if lv > top2 {
                            top2 = lv;
                        }
                    }
                    (top1 - top2) < min_margin
                } else {
                    false
                };
                if stop_low_conf {
                    break;
                }
                match pick_next(i, row_logits)? {
                    Some(next_tok) => cur_tok = next_tok,
                    None => break,
                }
            }
            Ok(())
        })();
        cache.return_scratch(scratch);
        res
    }

    /// Fast single-token draft pass for self-speculative decoding: runs ALL layers using ONLY
    /// always-resident weights (`shared_expert` + top-1 already-VRAM-resident routed expert under
    /// `HostOffload`, or top-1 routed expert under `GrassmannTucker`/`DeltaMoe`/`Resident` — ZERO
    /// SSD misses!), updates `cache` cleanly, and returns vocabulary logits `[vocab_size]`.
    pub fn forward_draft_token_logits(
        &self,
        token_id: u32,
        cache: &mut GpuDeepseekV41Cache,
    ) -> Result<Vec<f32>, GpuError> {
        if (token_id as usize) >= self.config.vocab_size {
            return Err(GpuError::InvalidArgument(format!(
                "draft token_id={token_id} out of range for vocab_size={}",
                self.config.vocab_size
            )));
        }
        let toks = [token_id];
        let embeds = self.embed_tokens_alloc_gpu(&toks)?;
        let last_h = self.forward_embeds_gpu(
            &embeds,
            1,
            Some(&toks),
            cache,
            None,
            false,
            true,
            None,
        )?;
        let logits_gpu = self.run_lm_head_device(&last_h)?;
        self.dev
            .download_bf16_as_f32(&logits_gpu, self.config.vocab_size)
    }

    /// Batched full-MoE verification pass for self-speculative decoding: runs ONE batched forward
    /// pass over `tokens[0..seq]` with `return_all_tokens = true` and batched `lm_head`, returning
    /// `(logits_per_pos[seq][vocab_size], hiddens_per_pos[seq][hidden_size])`.
    pub fn forward_verify_tokens_logits(
        &self,
        tokens: &[u32],
        cache: &mut GpuDeepseekV41Cache,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), GpuError> {
        self.forward_verify_tokens_logits_with_steering(tokens, cache, None)
    }

    /// Batched full-MoE verification pass with optional post-final-norm residual steering
    /// (`h += alpha * steering_vec`).
    pub fn forward_verify_tokens_logits_with_steering(
        &self,
        tokens: &[u32],
        cache: &mut GpuDeepseekV41Cache,
        steering: Option<(&[f32], f32)>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), GpuError> {
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_verify_tokens_logits requires at least one token".into(),
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(GpuError::InvalidArgument(format!(
                    "verify token[{i}]={tok} out of range for vocab_size={}",
                    self.config.vocab_size
                )));
            }
        }
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;
        let embeds = self.embed_tokens_alloc_gpu(tokens)?;
        let all_h_gpu = self.forward_embeds_gpu(
            &embeds,
            seq,
            Some(tokens),
            cache,
            None,
            true,
            false,
            None,
        )?;
        // Download unsteered post-final-norm hidden states first (matches single-token contract
        // where `last_hidden` is the unsteered model representation for feedback Welford updates).
        let all_h_flat = self.dev.download_bf16_as_f32(&all_h_gpu, seq * d)?;

        let logits_input_gpu = if let Some((vec, alpha)) = steering {
            if alpha != 0.0 && vec.len() == d {
                let scaled: Vec<f32> = vec.iter().map(|&x| x * alpha).collect();
                let bias_gpu = self.dev.upload_f32_as_bf16(&scaled)?;
                self.dev.add_bias_rows_bf16(&all_h_gpu, &bias_gpu, seq, d)?;
                &all_h_gpu
            } else {
                &all_h_gpu
            }
        } else {
            &all_h_gpu
        };

        let all_logits_gpu = self.run_lm_head_batch_device(logits_input_gpu, seq)?;
        let all_logits_flat = self.dev.download_bf16_as_f32(&all_logits_gpu, seq * v)?;

        let mut logits_per_pos = Vec::with_capacity(seq);
        let mut hiddens_per_pos = Vec::with_capacity(seq);
        for t in 0..seq {
            logits_per_pos.push(all_logits_flat[t * v..(t + 1) * v].to_vec());
            hiddens_per_pos.push(all_h_flat[t * d..(t + 1) * d].to_vec());
        }
        Ok((logits_per_pos, hiddens_per_pos))
    }

    pub fn run_lm_head_device(&self, last_h: &ComputeBuffer) -> Result<ComputeBuffer, GpuError> {
        self.run_lm_head_batch_device(last_h, 1)
    }

    pub fn run_lm_head_batch_device(
        &self,
        h_buf: &ComputeBuffer,
        seq: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref head) = self.lm_head {
            head.forward(&self.dev, h_buf, seq, None, None)
        } else {
            let tbl = self.embedding_table.as_ref().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "tied lm_head requires GPU-resident embedding_table".into(),
                )
            })?;
            let logits = self.dev.alloc(checked_mul(
                checked_mul(seq, self.config.vocab_size, "ds41 logits elems")?,
                2,
                "ds41 logits bytes",
            )?)?;
            self.dev.sgemm_bf16_nt(
                h_buf,
                tbl,
                &logits,
                seq,
                self.config.vocab_size,
                self.config.hidden_size,
                None,
                false,
            )?;
            Ok(logits)
        }
    }

    /// Stateless teacher hidden-state sequence `[seq_len * hidden_size]` at optional intermediate layer.
    pub fn encode_text_embedding_sequence(
        &self,
        tokens: &[u32],
        extract_layer: Option<usize>,
    ) -> Result<Vec<f32>, GpuError> {
        let seq = tokens.len();
        let d = self.config.hidden_size;
        if seq == 0 || d == 0 {
            return Ok(Vec::new());
        }
        let mut tmp_cache = self.new_cache(seq)?;
        let embeds = self.embed_tokens_alloc_gpu(tokens)?;
        let out_gpu = self.forward_embeds_gpu(
            &embeds,
            seq,
            Some(tokens),
            &mut tmp_cache,
            extract_layer,
            true,
            false,
            None,
        )?;
        self.dev.download_bf16_as_f32(&out_gpu, seq * d)
    }

    pub fn embed_token_ids_mean(&self, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        let d = self.config.hidden_size;
        if tokens.is_empty() || d == 0 {
            return Ok(vec![0.0f32; d]);
        }
        let valid: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&t| (t as usize) < self.config.vocab_size)
            .collect();
        if valid.is_empty() {
            return Ok(vec![0.0f32; d]);
        }
        let embeds = self.embed_tokens_alloc_gpu(&valid)?;
        let flat = self.dev.download_bf16_as_f32(&embeds, valid.len() * d)?;
        let mut acc = vec![0.0f64; d];
        for t in 0..valid.len() {
            for (a, &v) in acc.iter_mut().zip(flat[t * d..(t + 1) * d].iter()) {
                *a += v as f64;
            }
        }
        let inv = 1.0 / (valid.len() as f64);
        Ok(acc.into_iter().map(|v| (v * inv) as f32).collect())
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;
    use crate::gpu::GpuLlmBackend;
    use klearu_accel::leech::LeechBits;

    #[test]
    fn test_metal_deepseek_v41_vram_expert_lru_pool_eviction_and_exact_parity() {
        let cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");

        let gpu_res = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            false,
            0,
        )
        .expect("resident upload");
        assert!(gpu_res.vram_expert_cache_stats().is_none());

        // Measure 1 expert's GPU size and enforce a bounded cross-layer budget fitting 10 of 16
        // experts across all 4 layers (larger than a single token's 8-expert working set so decode
        // hits cached hot experts, while smaller than total experts so prefill forces evictions!).
        let sample_exp = GpuDeepseekExpert::from_cpu(
            &dev,
            cpu_model.layers[0].moe.routed_experts[0].as_ref().unwrap(),
        )
        .unwrap();
        let one_exp_bytes = sample_exp.memory_bytes();
        assert!(one_exp_bytes > 0);
        let bounded_budget = one_exp_bytes * 10 + one_exp_bytes / 2;

        let gpu_lru = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            bounded_budget,
        )
        .expect("host offload LRU upload");
        assert!(gpu_lru.vram_weight_bytes() < gpu_res.vram_weight_bytes());

        let tokens = [3u32, 11, 25, 7, 19];
        let mut cache_res = gpu_res.new_cache(32).unwrap();
        let mut cache_lru = gpu_lru.new_cache(32).unwrap();

        // Prefill + 3 decode steps across repeated tokens to exercise misses, evictions, and hits!
        let h_res = gpu_res
            .forward_last_hidden_device(&tokens, &mut cache_res)
            .unwrap();
        let logits_res = dev
            .download_bf16_as_f32(&gpu_res.run_lm_head_device(&h_res).unwrap(), 64)
            .unwrap();

        let h_lru = gpu_lru
            .forward_last_hidden_device(&tokens, &mut cache_lru)
            .unwrap();
        let logits_lru = dev
            .download_bf16_as_f32(&gpu_lru.run_lm_head_device(&h_lru).unwrap(), 64)
            .unwrap();

        let max_diff = logits_res
            .iter()
            .zip(logits_lru.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "VRAM LRU host-offload vs Resident prefill mismatch: max_diff={max_diff}"
        );

        for &tok in &[3u32, 11, 7] {
            let hr = gpu_res
                .forward_last_hidden_device(&[tok], &mut cache_res)
                .unwrap();
            let lr = dev
                .download_bf16_as_f32(&gpu_res.run_lm_head_device(&hr).unwrap(), 64)
                .unwrap();
            let hl = gpu_lru
                .forward_last_hidden_device(&[tok], &mut cache_lru)
                .unwrap();
            let ll = dev
                .download_bf16_as_f32(&gpu_lru.run_lm_head_device(&hl).unwrap(), 64)
                .unwrap();
            let d = lr
                .iter()
                .zip(ll.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d < 1e-4, "VRAM LRU vs Resident decode mismatch: max_diff={d}");
        }

        let stats = gpu_lru.vram_expert_cache_stats().unwrap();
        assert!(stats.misses > 0, "expected cache misses, got {stats:?}");
        assert!(stats.hits > 0, "expected cache hits across decode steps, got {stats:?}");
        assert!(
            stats.evictions > 0,
            "expected cross-layer evictions under tight budget, got {stats:?}"
        );
        assert!(
            stats.resident_bytes <= stats.budget_bytes,
            "resident_bytes {} exceeded budget {}",
            stats.resident_bytes,
            stats.budget_bytes
        );

        // Pin top-2 hot experts and verify usage telemetry across layers.
        let pinned = gpu_lru.pin_top_k_hot_experts(2).unwrap();
        assert_eq!(pinned, 2);
        let usage = gpu_lru.expert_usage_report();
        assert_eq!(usage.len(), 4);
        assert!(usage.iter().all(|u| u.total_routes == (tokens.len() as u64 + 3) * 2));

        // Zero-budget upload-and-drop mode must also match Resident exactly.
        let gpu_zero = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            0,
        )
        .unwrap();
        let mut cache_z = gpu_zero.new_cache(32).unwrap();
        let hz = gpu_zero
            .forward_last_hidden_device(&tokens, &mut cache_z)
            .unwrap();
        let lz = dev
            .download_bf16_as_f32(&gpu_zero.run_lm_head_device(&hz).unwrap(), 64)
            .unwrap();
        let dz = logits_res
            .iter()
            .zip(lz.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dz < 1e-4, "Zero-budget offload vs Resident mismatch: max_diff={dz}");
        assert_eq!(gpu_zero.vram_expert_cache_stats().unwrap().resident_experts, 0);
    }

    #[test]
    fn test_metal_deepseek_v41_leech_gpu_native_execution_and_pruned_routing() {
        let mut cpu_model =
            crate::model::deepseek_v41::tests::build_wide_synthetic_deepseek_v41(4, false);
        let summary =
            cpu_model.quantize_to_leech(Some(LeechBits::Bit2_5), Some(LeechBits::Bit1_5), 256);
        assert!(summary.compression_ratio() > 2.0);

        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model = GpuDeepseekV41Model::from_model(Arc::clone(&dev), &cpu_model)
            .expect("Leech DeepSeek-V4.1 GPU upload");
        assert!(gpu_model.lm_head.as_ref().unwrap().is_leech());
        if let GpuRoutedExperts::Resident(ref exps) = gpu_model.layers[0].moe.routed_experts {
            assert!(exps[0].as_ref().unwrap().down_proj.is_leech());
        } else {
            panic!("expected resident GPU experts");
        }

        let tokens = [2u32, 7, 13, 21, 5];
        let cpu_logits = cpu_model.forward_prefill(&tokens);
        let mut gpu_cache = gpu_model.new_cache(32).unwrap();
        let h_gpu = gpu_model
            .forward_last_hidden_device(&tokens, &mut gpu_cache)
            .unwrap();
        let gpu_logits = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_gpu).unwrap(), 32)
            .unwrap();

        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 8e-2,
            "Metal Leech DeepSeek-V4.1 vs CPU Leech drift: max_diff={max_diff}"
        );

        // Verify pruned expert masking parity on GPU!
        let pruned = cpu_model.prune_cold_experts(0.5);
        assert!(pruned > 0);
        let cpu_pruned = cpu_model.forward_prefill(&tokens);
        let gpu_pruned = GpuDeepseekV41Model::from_model(Arc::clone(&dev), &cpu_model).unwrap();
        let mut cache_p = gpu_pruned.new_cache(32).unwrap();
        let hp = gpu_pruned
            .forward_last_hidden_device(&tokens, &mut cache_p)
            .unwrap();
        let lp = dev
            .download_bf16_as_f32(&gpu_pruned.run_lm_head_device(&hp).unwrap(), 32)
            .unwrap();
        let diff_p = cpu_pruned
            .iter()
            .zip(lp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_p < 8e-2,
            "Metal pruned Leech DeepSeek-V4.1 vs CPU pruned drift: max_diff={diff_p}"
        );
    }

    #[test]
    fn test_metal_leech_native_bit15_and_bit25_exact_parity_including_tail_k() {
        use crate::model::deepseek_v41::QuantLinear;
        use klearu_accel::memory::ContiguousWeightStore;

        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");

        // Cover exact-block24 multiples (192 with FWHT-64) AND non-24-multiple tails (32, 100)
        // for both Bit1_5 (36-bit) and Bit2_5 (60-bit) and both GEMV (M=1) and batched GEMM (M=5).
        let cases: &[(usize, usize, usize, usize, LeechBits)] = &[
            (24, 192, 64, 1, LeechBits::Bit1_5),
            (24, 192, 64, 5, LeechBits::Bit2_5),
            (19, 32, 32, 1, LeechBits::Bit1_5),
            (19, 32, 32, 4, LeechBits::Bit2_5),
            (17, 100, 1, 1, LeechBits::Bit1_5),
            (17, 100, 1, 3, LeechBits::Bit2_5),
        ];

        for &(out_f, in_f, hblock, seq, bits) in cases {
            let mut store = ContiguousWeightStore::new(out_f, in_f);
            for r in 0..out_f {
                let row: Vec<f32> = (0..in_f)
                    .map(|c| {
                        let s = ((r * 131 + c * 37 + 11) as f32) * 0.173;
                        s.sin() * 0.6 + (s * 0.31).cos() * 0.25
                    })
                    .collect();
                store.set_weights(r, &row);
            }
            let ql = QuantLinear::F32(store).quantize_to_leech(bits, hblock);
            let gpu_w = GpuLlmWeight::from_quant_linear(&dev, &ql).expect("upload Leech weight");
            assert!(
                gpu_w.is_leech(),
                "expected native Metal GpuLlmWeight::Leech for ({out_f}x{in_f}, hblock={hblock}, {bits:?})"
            );

            let x: Vec<f32> = (0..seq * in_f)
                .map(|i| ((i as f32 * 0.23 + 0.5).sin()) * 0.8)
                .collect();
            let mut cpu_out = vec![0.0f32; seq * out_f];
            ql.forward_batch(&x, seq, &mut cpu_out, false);

            let x_gpu = dev.upload_f32_as_bf16(&x).unwrap();
            let y_gpu = dev.alloc(seq * out_f * 2).unwrap();
            gpu_w
                .forward_into(&dev, &x_gpu, &y_gpu, seq, None, false)
                .unwrap();
            let gpu_out = dev.download_bf16_as_f32(&y_gpu, seq * out_f).unwrap();

            let max_diff = cpu_out
                .iter()
                .zip(gpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "Metal native Leech parity failed for ({out_f}x{in_f}, hblock={hblock}, seq={seq}, {bits:?}): max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn test_metal_deepseek_v41_prefill_seq12_1launch_moe_gather_scatter_and_progress() {
        let mut cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            false,
            0,
        )
        .expect("GPU upload");

        let tokens: Vec<u32> = vec![1, 5, 11, 23, 7, 19, 3, 29, 13, 41, 2, 17];
        assert_eq!(tokens.len(), 12);
        let cpu_hidden = cpu_model.forward_prefill_hidden(&tokens);
        let cpu_logits = cpu_model.apply_lm_head(&cpu_hidden);

        let mut cache = gpu_model.new_cache(64).unwrap();
        let mut progress_steps: Vec<(usize, usize)> = Vec::new();
        let gpu_hidden = gpu_model
            .forward_tokens_hidden_with_progress(
                &tokens,
                &mut cache,
                Some(&mut |done, total| progress_steps.push((done, total))),
            )
            .expect("Metal seq=12 prefill with 1-launch MoE gather/scatter");
        assert_eq!(progress_steps, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
        assert_eq!(cache.current_len, 12);

        let h_gpu = dev.upload_f32_as_bf16(&gpu_hidden).unwrap();
        let gpu_logits = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_gpu).unwrap(), 64)
            .unwrap();
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 8e-2,
            "Metal seq=12 1-launch MoE gather/scatter prefill drift vs CPU: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_metal_deepseek_v41_cache_truncate_and_prefix_reuse_bit_exact() {
        let cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            false,
            0,
        )
        .unwrap();

        let prefix = [3u32, 11, 25, 7, 19];
        let old_suffix = [4u32, 8, 12];
        let new_suffix = [9u32, 15];

        // 1. Fresh full prefill of [prefix + new_suffix]
        let mut full_tokens = prefix.to_vec();
        full_tokens.extend_from_slice(&new_suffix);
        let mut cache_fresh = gpu_model.new_cache(64).unwrap();
        let _ = gpu_model
            .forward_last_hidden_device(&prefix, &mut cache_fresh)
            .unwrap();
        let h_fresh = gpu_model
            .forward_last_hidden_device(&new_suffix, &mut cache_fresh)
            .unwrap();
        let logits_fresh = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_fresh).unwrap(), 64)
            .unwrap();

        // 2. Prefill prefix, advance through old_suffix, truncate back to prefix.len(), then run new_suffix!
        let mut cache_trunc = gpu_model.new_cache(64).unwrap();
        let _ = gpu_model
            .forward_last_hidden_device(&prefix, &mut cache_trunc)
            .unwrap();
        let _ = gpu_model
            .forward_last_hidden_device(&old_suffix, &mut cache_trunc)
            .unwrap();
        assert_eq!(cache_trunc.current_len, prefix.len() + old_suffix.len());
        cache_trunc.truncate(prefix.len(), &prefix);
        assert_eq!(cache_trunc.current_len, prefix.len());
        let h_trunc = gpu_model
            .forward_last_hidden_device(&new_suffix, &mut cache_trunc)
            .unwrap();
        let logits_trunc = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_trunc).unwrap(), 64)
            .unwrap();

        assert_eq!(
            logits_fresh, logits_trunc,
            "GpuDeepseekV41Cache::truncate + incremental reuse must match fresh prefill bit-for-bit!"
        );
    }

    #[test]
    fn test_metal_deepseek_v41_cache_save_and_load_prefix_bit_exact() {
        let cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            false,
            0,
        )
        .unwrap();

        let prefix = [3u32, 11, 25, 7, 19];
        let next_toks = [2u32, 14];
        let snap_path = std::env::temp_dir().join(format!(
            "klearu_ds41_kv_snap_{}.kdskv",
            std::process::id()
        ));

        let mut cache_src = gpu_model.new_cache(64).unwrap();
        let _ = gpu_model
            .forward_last_hidden_device(&prefix, &mut cache_src)
            .unwrap();
        cache_src.save_prefix(&dev, &snap_path, &prefix).unwrap();

        // Advance original cache on next_toks.
        let h_orig = gpu_model
            .forward_last_hidden_device(&next_toks, &mut cache_src)
            .unwrap();
        let logits_orig = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_orig).unwrap(), 64)
            .unwrap();

        // Restore snapshot into a brand-new cache and advance on next_toks.
        let mut cache_dst = gpu_model.new_cache(48).unwrap(); // Different max_seq >= prefix.len()!
        let restored_toks = cache_dst.load_prefix(&dev, &snap_path).unwrap();
        assert_eq!(restored_toks, prefix);
        assert_eq!(cache_dst.current_len, prefix.len());

        let h_rest = gpu_model
            .forward_last_hidden_device(&next_toks, &mut cache_dst)
            .unwrap();
        let logits_rest = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_rest).unwrap(), 64)
            .unwrap();

        assert_eq!(
            logits_orig, logits_rest,
            "GpuDeepseekV41Cache save_prefix/load_prefix roundtrip must match bit-for-bit!"
        );

        // Verify dimension mismatch cleanly returns Err without panicking.
        let mut tiny_cache = gpu_model.new_cache(2).unwrap();
        assert!(tiny_cache.load_prefix(&dev, &snap_path).is_err());

        let _ = std::fs::remove_file(&snap_path);
    }

    #[test]
    fn test_metal_deepseek_v41_tier_c_grassmann_tucker_and_delta_moe_from_kds41() {
        use crate::ds41_compress::{
            Ds41ArchiveHeader, Ds41CompressedArchive, Ds41CompressedLayer, Ds41CompressedMode,
            Ds41CompressedReader,
        };
        use klearu_accel::moe_compress::{
            GrassmannTuckerSwiGluConfig, GrassmannTuckerSwiGluMoe, SharedBaseDeltaSwiGluMoe,
        };

        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");

        let base = crate::model::deepseek_v41::tests::build_wide_synthetic_deepseek_v41(8, true);
        let hidden = base.config.hidden_size;
        let inter = base.config.intermediate_size;
        let n_exp = 8usize;
        let tokens = [2u32, 7, 13, 21, 5];

        let dir = std::env::temp_dir().join(format!(
            "klearu_metal_tier_c_kds41_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Grassmann-Tucker (INT8 cores) roundtrip via `.kds41` -> CPU & Metal GPU parity!
        let mut gt_layers = Vec::new();
        for (l_idx, layer) in base.layers.iter().enumerate() {
            let mut gs = Vec::new();
            let mut us = Vec::new();
            let mut ds = Vec::new();
            for e in 0..n_exp {
                let exp = layer.moe.routed_experts[e].as_ref().unwrap();
                gs.push(exp.gate_proj.as_ref().unwrap().to_f32_row_major());
                us.push(exp.up_proj.as_ref().unwrap().to_f32_row_major());
                ds.push(exp.down_proj.to_f32_row_major());
            }
            let gr: Vec<&[f32]> = gs.iter().map(Vec::as_slice).collect();
            let ur: Vec<&[f32]> = us.iter().map(Vec::as_slice).collect();
            let dr: Vec<&[f32]> = ds.iter().map(Vec::as_slice).collect();
            let gt = GrassmannTuckerSwiGluMoe::fit(
                &gr,
                &ur,
                &dr,
                hidden,
                inter,
                GrassmannTuckerSwiGluConfig::uniform(32, 8, 99 + l_idx as u64),
            );
            gt_layers.push(Ds41CompressedLayer::grassmann_tucker(l_idx, gt));
        }
        let gt_path = dir.join("gt.kds41");
        Ds41CompressedArchive {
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
                num_layers: base.layers.len(),
                swiglu_limit: 10.0,
                backbone_leech_bits: None,
                source_model_dir: None,
            },
            layers: gt_layers,
        }
        .save(&gt_path)
        .unwrap();

        let mut cpu_gt =
            crate::model::deepseek_v41::tests::build_wide_synthetic_deepseek_v41(8, true);
        let mut reader = Ds41CompressedReader::open(&gt_path).unwrap();
        for l_idx in 0..cpu_gt.layers.len() {
            let loaded = reader.load_layer(l_idx).unwrap();
            cpu_gt.layers[l_idx].moe.routed_experts.clear();
            cpu_gt.layers[l_idx].moe.grassmann_compressed =
                loaded.as_grassmann_tucker().cloned();
        }
        assert!(cpu_gt.has_compressed_routed_experts());

        let cpu_gt_logits = cpu_gt.forward_prefill(&tokens);
        let cpu_gt_dec = cpu_gt.forward_decode(9);

        let gpu_gt = GpuDeepseekV41Model::from_model(Arc::clone(&dev), &cpu_gt).unwrap();
        assert!(gpu_gt.is_kds41_compressed());
        assert!(gpu_gt.vram_weight_bytes() > 0);
        let mut cache_gt = gpu_gt.new_cache(32).unwrap();
        let h_gt = gpu_gt
            .forward_last_hidden_device(&tokens, &mut cache_gt)
            .unwrap();
        let gpu_gt_logits = dev
            .download_bf16_as_f32(&gpu_gt.run_lm_head_device(&h_gt).unwrap(), 32)
            .unwrap();
        let max_diff_gt = cpu_gt_logits
            .iter()
            .zip(gpu_gt_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_gt < 5e-2,
            "Metal GrassmannTucker prefill drift vs CPU: max_diff={max_diff_gt}"
        );
        let h_gt_dec = gpu_gt
            .forward_last_hidden_device(&[9], &mut cache_gt)
            .unwrap();
        let gpu_gt_dec = dev
            .download_bf16_as_f32(&gpu_gt.run_lm_head_device(&h_gt_dec).unwrap(), 32)
            .unwrap();
        let max_diff_gt_dec = cpu_gt_dec
            .iter()
            .zip(gpu_gt_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs_gt_dec = cpu_gt_dec.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let dot_gt_dec: f64 = cpu_gt_dec
            .iter()
            .zip(gpu_gt_dec.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na_gt_dec = cpu_gt_dec
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let nb_gt_dec = gpu_gt_dec
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let cos_gt_dec = (dot_gt_dec / (na_gt_dec * nb_gt_dec).max(1e-12)) as f32;
        assert!(
            cos_gt_dec > 0.999 && max_diff_gt_dec < (max_abs_gt_dec * 0.05).max(5e-2),
            "Metal GrassmannTucker decode drift vs CPU: max_diff={max_diff_gt_dec}, max_abs={max_abs_gt_dec}, cos_sim={cos_gt_dec}"
        );

        // 2. Delta-MoE (INT8 factors) roundtrip via `.kds41` -> CPU & Metal GPU parity!
        let mut dm_layers = Vec::new();
        for (l_idx, layer) in base.layers.iter().enumerate() {
            let mut gs = Vec::new();
            let mut us = Vec::new();
            let mut ds = Vec::new();
            for e in 0..n_exp {
                let exp = layer.moe.routed_experts[e].as_ref().unwrap();
                gs.push(exp.gate_proj.as_ref().unwrap().to_f32_row_major());
                us.push(exp.up_proj.as_ref().unwrap().to_f32_row_major());
                ds.push(exp.down_proj.to_f32_row_major());
            }
            let gr: Vec<&[f32]> = gs.iter().map(Vec::as_slice).collect();
            let ur: Vec<&[f32]> = us.iter().map(Vec::as_slice).collect();
            let dr: Vec<&[f32]> = ds.iter().map(Vec::as_slice).collect();
            let dm = SharedBaseDeltaSwiGluMoe::fit_with_bits(
                &gr,
                &ur,
                &dr,
                hidden,
                inter,
                8,
                8,
                77 + l_idx as u64,
            );
            dm_layers.push(Ds41CompressedLayer::delta_moe(l_idx, dm));
        }
        let dm_path = dir.join("dm.kds41");
        Ds41CompressedArchive {
            header: Ds41ArchiveHeader {
                format_version: 1,
                mode: Ds41CompressedMode::DeltaMoe {
                    rank: 8,
                    core_bits: 8,
                },
                hidden_size: hidden,
                intermediate_size: inter,
                num_experts: n_exp,
                num_layers: base.layers.len(),
                swiglu_limit: 10.0,
                backbone_leech_bits: None,
                source_model_dir: None,
            },
            layers: dm_layers,
        }
        .save(&dm_path)
        .unwrap();

        let mut cpu_dm =
            crate::model::deepseek_v41::tests::build_wide_synthetic_deepseek_v41(8, true);
        let mut dm_reader = Ds41CompressedReader::open(&dm_path).unwrap();
        for l_idx in 0..cpu_dm.layers.len() {
            let loaded = dm_reader.load_layer(l_idx).unwrap();
            cpu_dm.layers[l_idx].moe.routed_experts.clear();
            cpu_dm.layers[l_idx].moe.delta_compressed = loaded.as_delta_moe().cloned();
        }

        let cpu_dm_logits = cpu_dm.forward_prefill(&tokens);
        let cpu_dm_dec = cpu_dm.forward_decode(9);

        let gpu_dm = GpuDeepseekV41Model::from_model(Arc::clone(&dev), &cpu_dm).unwrap();
        assert!(gpu_dm.is_kds41_compressed());
        let mut cache_dm = gpu_dm.new_cache(32).unwrap();
        let h_dm = gpu_dm
            .forward_last_hidden_device(&tokens, &mut cache_dm)
            .unwrap();
        let gpu_dm_logits = dev
            .download_bf16_as_f32(&gpu_dm.run_lm_head_device(&h_dm).unwrap(), 32)
            .unwrap();
        let max_diff_dm = cpu_dm_logits
            .iter()
            .zip(gpu_dm_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_dm < 5e-2,
            "Metal DeltaMoe prefill drift vs CPU: max_diff={max_diff_dm}"
        );
        let h_dm_dec = gpu_dm
            .forward_last_hidden_device(&[9], &mut cache_dm)
            .unwrap();
        let gpu_dm_dec = dev
            .download_bf16_as_f32(&gpu_dm.run_lm_head_device(&h_dm_dec).unwrap(), 32)
            .unwrap();
        let max_diff_dm_dec = cpu_dm_dec
            .iter()
            .zip(gpu_dm_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_dm_dec < 5e-2,
            "Metal DeltaMoe decode drift vs CPU: max_diff={max_diff_dm_dec}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_soft_sticky_routing_adaptive_topk_and_auto_vram_budget() {
        let cpu_model = crate::model::deepseek_v41::tests::build_wide_synthetic_deepseek_v41(8, false);
        let auto_mb = auto_vram_expert_cache_mb(&cpu_model);
        assert!((4_096..=65_536).contains(&auto_mb), "auto_mb={auto_mb}");

        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let mut gpu = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            128 * 1024 * 1024,
        )
        .unwrap();
        // Verify soft-sticky routing flips a near-tie toward an already-resident expert
        // WITHOUT biasing the returned normalized weights!
        gpu.layers[0].moe.num_experts_per_tok = 2;
        gpu.layers[0].moe.e_score_correction_bias = None;
        let logits = [0.50f32, 0.49, 0.48, 0.10, 0.10, 0.10, 0.10, 0.10];

        // Without sticky bonus -> selects [0, 1]
        let base_r = gpu.layers[0].moe.route_from_logits(&logits);
        assert_eq!(base_r[0].0, 0);
        assert_eq!(base_r[1].0, 1);

        // With sticky bonus = 0.05 and expert 2 resident -> selects [2, 0], while weight(2) < weight(0)!
        gpu.set_sticky_routing_bonus(0.05);
        let mut res_set = HashSet::new();
        res_set.insert(2usize);
        let sticky_r = gpu.layers[0]
            .moe
            .route_from_logits_with_resident(&logits, Some(&res_set));
        assert_eq!(sticky_r[0].0, 2);
        assert_eq!(sticky_r[1].0, 0);
        assert!(
            sticky_r[0].1 < sticky_r[1].1,
            "sticky bonus must NOT bias output weights: got {sticky_r:?}"
        );
        let w_sum: f32 = sticky_r.iter().map(|&(_, w)| w).sum();
        assert!((w_sum - gpu.layers[0].moe.routed_scaling_factor).abs() < 1e-4);

        // Adaptive top-K: k=6 with sharp scores, mass=0.75 should truncate to min_keep=4 and renormalize!
        gpu.set_sticky_routing_bonus(0.0);
        gpu.layers[0].moe.num_experts_per_tok = 6;
        gpu.set_adaptive_topk_mass(0.75);
        let sharp_logits = [10.0f32, 8.0, 6.0, 4.0, -5.0, -6.0, -7.0, -8.0];
        let adap = gpu.layers[0].moe.route_from_logits(&sharp_logits);
        assert_eq!(adap.len(), 4);
        let adap_sum: f32 = adap.iter().map(|&(_, w)| w).sum();
        assert!((adap_sum - gpu.layers[0].moe.routed_scaling_factor).abs() < 1e-4);
    }

    #[test]
    fn test_metal_deepseek_v41_dspark_mtp_kv_sync_truncate_and_lossless_spec_parity() {
        use crate::generate::sampler::SamplerConfig;
        use crate::gpu::GpuLlmModel;
        use crate::model::deepseek_v41::{DeepseekDsparkMtp, QuantLinear};
        use crate::model::Model;
        use klearu_accel::fp8_mxfp4::Fp8BlockWeightStore;
        use rand::SeedableRng;

        let mut cpu_ds = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let d = cpu_ds.config.hidden_size;
        let v = cpu_ds.config.vocab_size;
        let n_targets = cpu_ds.layers.len().min(2);
        let markov_rank = 32usize;
        let block_size = 3usize;

        // Build a complete 1-stage synthetic DSpark MTP head from layer 0's weights.
        let mut mtp_layer = cpu_ds.layers[0].clone();
        mtp_layer.layer_idx = cpu_ds.layers.len();
        mtp_layer.engram = None;
        mtp_layer.attention.layer_idx = 0;
        mtp_layer.attention.compress_ratio = 0;
        mtp_layer.attention.is_kv_source = false;
        mtp_layer.attention.is_index_source = false;
        mtp_layer.attention.compressor = None;
        mtp_layer.attention.indexer = None;
        mtp_layer.moe.layer_idx = cpu_ds.layers.len();

        let main_proj_f32: Vec<f32> = (0..d * (n_targets * d))
            .map(|i| ((i * 7 + 3) as f32 * 0.017).sin() * 0.08)
            .collect();
        let markov_emb_f32: Vec<f32> = (0..v * markov_rank)
            .map(|i| ((i * 11 + 5) as f32 * 0.023).cos() * 0.12)
            .collect();
        let markov_head_f32: Vec<f32> = (0..v * markov_rank)
            .map(|i| ((i * 13 + 2) as f32 * 0.019).sin() * 0.12)
            .collect();

        let target_layer_ids: Vec<usize> = (0..n_targets).collect();
        cpu_ds.dspark_mtp = Some(DeepseekDsparkMtp {
            block_size,
            noise_token_id: (v - 1) as u32,
            target_layer_ids,
            markov_rank,
            main_proj: Some(QuantLinear::Fp8Block(Fp8BlockWeightStore::quantize_from_f32(
                &main_proj_f32,
                d,
                n_targets * d,
                32,
                32,
                true,
            ))),
            main_norm: cpu_ds.final_norm.clone(),
            layers: vec![mtp_layer],
            final_norm: cpu_ds.final_norm.clone(),
            markov_embed: Some(QuantLinear::Fp8Block(Fp8BlockWeightStore::quantize_from_f32(
                &markov_emb_f32,
                v,
                markov_rank,
                32,
                32,
                true,
            ))),
            markov_head: Some(QuantLinear::Fp8Block(Fp8BlockWeightStore::quantize_from_f32(
                &markov_head_f32,
                v,
                markov_rank,
                32,
                32,
                true,
            ))),
            confidence_proj: None,
        });
        assert!(cpu_ds.dspark_mtp.as_ref().unwrap().is_complete());

        let llm_cpu = Model::from_deepseek_v41(cpu_ds);
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal device");
        let gpu_model = GpuLlmModel::from_model(Arc::clone(&dev), &llm_cpu).unwrap();
        assert!(gpu_model.has_dspark_mtp(), "GPU model must detect native DSpark MTP");
        assert_eq!(gpu_model.recommended_speculative_draft_k(), block_size);

        // 1. Verify MTP KV sync & truncate rollback!
        let prompt = [2u32, 7, 13, 5];
        let mut kv_ref = gpu_model.new_kv_cache(48).unwrap();
        let mut kv_spec = gpu_model.new_kv_cache(48).unwrap();
        let logits_ref0 = gpu_model.forward_tokens(&prompt, &mut kv_ref).unwrap();
        let logits_spec0 = gpu_model.forward_tokens(&prompt, &mut kv_spec).unwrap();
        assert_eq!(logits_ref0, logits_spec0);
        assert_eq!(kv_spec.len(), prompt.len());

        // Advance 2 extra tokens then truncate back and confirm identical KV length & logits.
        let _ = gpu_model.decode_token(9, &mut kv_spec).unwrap();
        let _ = gpu_model.decode_token(11, &mut kv_spec).unwrap();
        assert_eq!(kv_spec.len(), prompt.len() + 2);
        kv_spec.truncate(prompt.len(), &prompt);
        assert_eq!(kv_spec.len(), prompt.len());

        // 2. Verify 8 greedy tokens via native DSpark `speculative_decode_step` match standard
        //    sequential `decode_token` BIT-FOR-BIT!
        let sampler = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
        };
        let first_tok = logits_ref0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;

        let mut ref_gen = vec![first_tok];
        let mut cur = first_tok;
        for _ in 0..7 {
            let l = gpu_model.decode_token(cur, &mut kv_ref).unwrap();
            cur = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            ref_gen.push(cur);
        }

        let mut spec_gen = vec![first_tok];
        let mut all_ids = prompt.to_vec();
        all_ids.push(first_tok);
        let mut pending = first_tok;
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut total_proposed = 0usize;
        while spec_gen.len() < ref_gen.len() {
            let remain = ref_gen.len() - spec_gen.len();
            let k = gpu_model
                .recommended_speculative_draft_k()
                .min(remain.saturating_sub(1));
            if k >= 1 {
                let out = gpu_model
                    .speculative_decode_step(pending, &mut kv_spec, k, &sampler, &all_ids, &[], &mut rng)
                    .unwrap();
                total_proposed += out.draft_proposed;
                for &tok in &out.accepted_tokens {
                    if spec_gen.len() >= ref_gen.len() {
                        break;
                    }
                    spec_gen.push(tok);
                    all_ids.push(tok);
                }
                pending = *spec_gen.last().unwrap();
            } else {
                let l = gpu_model.decode_token(pending, &mut kv_spec).unwrap();
                let next_tok = l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                spec_gen.push(next_tok);
                all_ids.push(next_tok);
                pending = next_tok;
            }
        }
        assert!(total_proposed > 0, "DSpark MTP must have proposed draft tokens");
        assert_eq!(
            spec_gen, ref_gen,
            "Native DSpark MTP greedy speculative decode must match sequential decode bit-for-bit!"
        );

        // 3. Verify `KDSKV003` save_prefix / load_prefix preserves DSpark MTP KV so
        //    `can_dspark_draft()` stays TRUE and speculative decode stays bit-exact after reload!
        let snap_path = std::env::temp_dir().join(format!(
            "klearu_ds41_dspark_kv_snap_{}.kdskv",
            std::process::id()
        ));
        let mut kv_save = gpu_model.new_kv_cache(48).unwrap();
        let _ = gpu_model.forward_tokens(&prompt[..2], &mut kv_save).unwrap();
        assert!(gpu_model.can_dspark_draft(&kv_save));
        gpu_model
            .kv_save_prefix(&kv_save, &snap_path, &prompt[..2])
            .unwrap();

        let mut kv_loaded = gpu_model.new_kv_cache(48).unwrap();
        let restored = gpu_model.kv_load_prefix(&mut kv_loaded, &snap_path).unwrap();
        assert_eq!(restored, prompt[..2]);
        assert!(
            gpu_model.can_dspark_draft(&kv_loaded),
            "KDSKV003 reload must restore mtp_kv_valid_len so DSpark MTP stays active!"
        );
        let logits_save_cont = gpu_model
            .forward_tokens(&prompt[2..], &mut kv_save)
            .unwrap();
        let logits_after_reload = gpu_model
            .forward_tokens(&prompt[2..], &mut kv_loaded)
            .unwrap();
        assert_eq!(
            logits_after_reload, logits_save_cont,
            "KDSKV003 save_prefix/load_prefix continuation must be bit-for-bit identical!"
        );
        assert!(gpu_model.can_dspark_draft(&kv_loaded));
        let mut rng_save = rand::rngs::StdRng::seed_from_u64(7);
        let mut rng_reload = rand::rngs::StdRng::seed_from_u64(7);
        let step_save = gpu_model
            .speculative_decode_step(
                first_tok,
                &mut kv_save,
                gpu_model.recommended_speculative_draft_k(),
                &sampler,
                &[prompt.as_slice(), &[first_tok]].concat(),
                &[],
                &mut rng_save,
            )
            .unwrap();
        let step_after_reload = gpu_model
            .speculative_decode_step(
                first_tok,
                &mut kv_loaded,
                gpu_model.recommended_speculative_draft_k(),
                &sampler,
                &[prompt.as_slice(), &[first_tok]].concat(),
                &[],
                &mut rng_reload,
            )
            .unwrap();
        assert!(
            step_after_reload.used_dspark_mtp,
            "speculative_decode_step after KDSKV003 reload must run native DSpark MTP!"
        );
        assert_eq!(
            step_after_reload.accepted_tokens, step_save.accepted_tokens,
            "reloaded DSpark MTP step must match in-memory continuation bit-for-bit!"
        );
        let _ = std::fs::remove_file(&snap_path);
    }

    #[test]
    #[ignore = "requires local 510GB /Users/cassie/src/DeepSeek-V4.1-Flash-1214 checkpoint"]
    fn test_metal_real_deepseek_v41_flash_checkpoint_load_and_generate() {
        use crate::generate::chat_template::{ChatMessage, ChatTemplate};
        use crate::generate::pipeline::{detect_eos_tokens, top_k_softmax_from_logits, Pipeline};
        use std::time::Instant;

        let model_dir = Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214");
        assert!(model_dir.exists(), "checkpoint dir missing: {}", model_dir.display());

        let t0 = Instant::now();
        let pipeline = Pipeline::from_dir(model_dir).expect("Pipeline::from_dir must load DeepSeek-V4.1-Flash");
        let load_secs = t0.elapsed().as_secs_f64();
        let ds = pipeline
            .model
            .deepseek_v41
            .as_ref()
            .expect("must dispatch to DeepseekV41Model");
        assert_eq!(ds.engram_compressor.compressed_vocab_size(), 99_092);
        let s = ds.load_summary.as_ref().expect("load_summary populated");
        eprintln!(
            "[real-ds41] CPU mmap load in {load_secs:.2}s: shards={} tensors={} archive={:.2}GB mmap_lin={} backbone_ram={}MB routed_ram={}MB routed_mmap={:.2}GB engram(tables={}, mmap={:.2}GB) skipped={} sample_skipped={:?}",
            s.shards,
            s.total_tensors,
            s.total_archive_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            s.mmap_linears,
            s.backbone_ram_bytes / (1024 * 1024),
            s.routed_ram_bytes / (1024 * 1024),
            s.routed_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            s.engram_mmap_tables,
            s.engram_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            s.skipped_count,
            s.sample_skipped_names,
        );
        assert_eq!(s.skipped_count, 0, "unexpected skipped tensors: {:?}", s.sample_skipped_names);
        assert_eq!(s.routed_ram_bytes, 0, "routed experts must not occupy heap RAM");
        assert!(s.routed_mmap_bytes > 100 * 1024 * 1024 * 1024, "expected >100GB MXFP4 routed experts");
        assert_eq!(s.engram_mmap_tables, 2, "expected 2 Engram tables (layers 1 & 14)");
        assert!(s.engram_mmap_bytes > 100 * 1024 * 1024 * 1024, "expected >100GB Engram tables");

        // Verify critical tensors on layers 0, 1, 2, 20, 24 are loaded!
        for l in [0usize, 1, 2, 8, 14, 20, 24, 39] {
            assert!(ds.layers[l].attn_mhc.scale.is_some(), "layer {l} missing hc_attn_scale");
            assert!(ds.layers[l].ffn_mhc.scale.is_some(), "layer {l} missing hc_ffn_scale");
            assert!(ds.layers[l].attention.attn_sink.is_some(), "layer {l} missing attn_sink");
            assert!(ds.layers[l].attention.wkv.is_some(), "layer {l} missing own window wkv");
            assert!(ds.layers[l].moe.e_score_correction_bias.is_some(), "layer {l} missing gate.bias");
            assert_eq!(ds.layers[l].moe.routed_experts.iter().flatten().count(), 384, "layer {l} missing routed experts");
        }
        for l in [1usize, 14] {
            let eg = ds.layers[l].engram.as_ref().expect("engram layer");
            assert!(eg.q_weight.is_some() && eg.k_weight.is_some() && eg.wkv.is_some(), "layer {l} engram incomplete");
        }
        for l in [2usize, 8, 14, 20] {
            let comp = ds.layers[l].attention.compressor.as_ref().expect("compressor layer");
            assert!(comp.wkv.is_some() && comp.norm.is_some(), "layer {l} compressor incomplete");
            if l != 20 {
                assert!(comp.wgate.is_some(), "layer {l} compressor missing wgate");
            }
        }

        let t_up = Instant::now();
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal device");
        let gpu_model = GpuDeepseekV41Model::from_model(Arc::clone(&dev), ds).expect("Metal upload");
        let tokenizer = pipeline.tokenizer;
        drop(pipeline.model);
        let (emb_mb, rope_mb, layers_mb, head_mb) = gpu_model.vram_breakdown_mb();
        eprintln!(
            "[real-ds41] Metal upload in {:.2}s: total={}MB (emb={}MB, rope={}MB, layers={}MB, head={}MB)",
            t_up.elapsed().as_secs_f64(),
            gpu_model.vram_weight_bytes() / (1024 * 1024),
            emb_mb,
            rope_mb,
            layers_mb,
            head_mb,
        );

        let eos = detect_eos_tokens(model_dir);
        eprintln!("[real-ds41] EOS tokens: {eos:?}");
        let mut cache = gpu_model.new_cache(2048).expect("alloc KV cache");
        eprintln!("[real-ds41] KV cache allocated: {}MB", cache.memory_bytes() / (1024 * 1024));

        let run_greedy = |cache: &mut GpuDeepseekV41Cache, prompt: &str, max_new: usize| -> (Vec<u32>, String, bool) {
            cache.reset();
            let ids = tokenizer.encode(prompt).expect("encode prompt");
            let tp = Instant::now();
            let h = gpu_model
                .forward_last_hidden_device(&ids, cache)
                .expect("prefill");
            let mut logits = dev
                .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h).expect("lm_head"), gpu_model.config.vocab_size)
                .expect("download logits");
            let prefill_s = tp.elapsed().as_secs_f64();
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits on prefill!");
            let top5 = top_k_softmax_from_logits(&logits, 5);
            let top5_fmt: Vec<String> = top5
                .iter()
                .map(|&(id, p)| format!("{id}({:?}:{p:.3})", tokenizer.decode_raw(&[id]).unwrap_or_default()))
                .collect();
            eprintln!("[real-ds41] prefill {} toks in {prefill_s:.2}s | step0 top5: {}", ids.len(), top5_fmt.join(", "));

            let mut out_ids = Vec::new();
            let mut hit_eos = false;
            let td = Instant::now();
            for step in 0..max_new {
                let next_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                if eos.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                out_ids.push(next_tok);
                if step + 1 < max_new {
                    let hd = gpu_model
                        .forward_last_hidden_device(&[next_tok], cache)
                        .expect("decode");
                    logits = dev
                        .download_bf16_as_f32(
                            &gpu_model.run_lm_head_device(&hd).expect("lm_head"),
                            gpu_model.config.vocab_size,
                        )
                        .expect("download decode logits");
                    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits at decode step {step}");
                }
            }
            let dec_s = td.elapsed().as_secs_f64();
            let text = tokenizer.decode(&out_ids).unwrap_or_default();
            let tps = if dec_s > 0.0 { out_ids.len() as f64 / dec_s } else { 0.0 };
            eprintln!(
                "[real-ds41] generated {} toks in {dec_s:.2}s ({tps:.2} tok/s, eos={hit_eos}): {:?}",
                out_ids.len(),
                text
            );
            (out_ids, text, hit_eos)
        };

        // 1. Direct chat arithmetic sanity
        let p_math = ChatTemplate::format_deepseek_v41_with_thinking(
            &[ChatMessage::user("What is 2 + 2? Answer with just the number.")],
            false,
            0,
        );
        let (math_ids, math_text, math_eos) = run_greedy(&mut cache, &p_math, 24);
        assert!(math_text.contains('4'), "expected '4' in arithmetic answer, got {math_text:?}");
        assert!(math_eos, "expected clean EOS after arithmetic answer, got {math_text:?}");

        // 2. Direct chat factual knowledge (tests Engram + MoE + CSA2 together!)
        let p_cap = ChatTemplate::format_deepseek_v41_with_thinking(
            &[ChatMessage::user("What is the capital of France? Answer in one short sentence.")],
            false,
            0,
        );
        let (_, cap_text, cap_eos) = run_greedy(&mut cache, &p_cap, 32);
        assert!(cap_text.contains("Paris"), "expected 'Paris' in answer, got {cap_text:?}");
        assert!(cap_eos, "expected clean EOS after capital answer, got {cap_text:?}");

        // 3. Thinking mode sanity
        let p_think = ChatTemplate::format_deepseek_v41_with_thinking(
            &[ChatMessage::user("What is 15 * 17? Think briefly and give the final number.")],
            true,
            50,
        );
        let (_, think_text, _) = run_greedy(&mut cache, &p_think, 48);
        assert!(!think_text.trim().is_empty(), "thinking output should be non-empty");

        // 4. Verify `truncate()` + self-speculative verify matches greedy `math_ids`!
        cache.reset();
        let prompt_ids = tokenizer.encode(&p_math).unwrap();
        let h0 = gpu_model.forward_last_hidden_device(&prompt_ids, &mut cache).unwrap();
        let l0 = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h0).unwrap(), gpu_model.config.vocab_size)
            .unwrap();
        let first_tok = l0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        assert_eq!(first_tok, math_ids[0], "first greedy token mismatch on repeat");

        if math_ids.len() >= 2 {
            // Draft 2 tokens, rollback with truncate(), verify batched!
            let d1_logits = gpu_model.forward_draft_token_logits(first_tok, &mut cache).unwrap();
            let d1 = d1_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let _ = gpu_model.forward_draft_token_logits(d1, &mut cache).unwrap();
            cache.truncate(prompt_ids.len(), &prompt_ids);
            let (ver_logits, _) = gpu_model
                .forward_verify_tokens_logits(&[first_tok, d1], &mut cache)
                .unwrap();
            let v1 = ver_logits[0].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            assert_eq!(v1, math_ids[1], "post-truncate batched verify must match greedy token[1]!");
        }
        eprintln!("[real-ds41] VRAM expert LRU stats: {:?}", gpu_model.vram_expert_cache_stats());
    }

    #[test]
    #[ignore = "real DeepSeek-V4.1-Flash decode latency & IO breakdown benchmark"]
    fn bench_metal_real_deepseek_v41_decode_profile() {
        use std::path::Path;
        use std::time::Instant;
        use crate::generate::chat_template::{ChatMessage, ChatTemplate};
        use crate::generate::pipeline::{detect_eos_tokens, Pipeline};

        let model_dir = Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214");
        if !model_dir.exists() {
            eprintln!("Skipping: {:?} not present", model_dir);
            return;
        }
        let pipeline = Pipeline::from_dir(model_dir).expect("CPU mmap load");
        let ds = pipeline.model.deepseek_v41.as_ref().expect("DeepseekV41Model");
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
        let gpu_model = GpuDeepseekV41Model::from_model(Arc::clone(&dev), ds).expect("Metal upload");
        let tokenizer = pipeline.tokenizer;
        drop(pipeline.model);
        let eos = detect_eos_tokens(model_dir);
        let mut cache = gpu_model.new_cache(2048).expect("KV cache");
        let init_stats = gpu_model.vram_expert_cache_stats();
        eprintln!(
            "[prof] model_vram={}MB budget={}MB",
            gpu_model.vram_weight_bytes() / (1024 * 1024),
            init_stats.as_ref().map_or(0, |s| s.budget_bytes / (1024 * 1024)),
        );

        let dump_pool_prof = |label: &str, elapsed_ms: f64| {
            if let Some(ref pool) = gpu_model.vram_expert_pool {
                let mut g = pool.lock().unwrap();
                let p = &g.prof;
                let gb = p.pread_bytes as f64 / 1e9;
                let pread_s = p.pread_ns as f64 / 1e9;
                let gbps = if pread_s > 0.0 { gb / pread_s } else { 0.0 };
                eprintln!(
                    "[prof {label}] total={elapsed_ms:.1}ms | resident={}MB/{}MB evict={} hits={} misses={} (direct={} fb={} rec={} fresh={}) | alloc={:.1}ms idle={:.1}ms pread={:.1}ms ({:.2}GB @ {:.2}GB/s) build={:.1}ms fb={:.1}ms",
                    g.resident_bytes / (1024 * 1024),
                    g.budget_bytes / (1024 * 1024),
                    g.evictions,
                    g.hits,
                    g.misses,
                    p.direct_misses,
                    p.fallback_misses,
                    p.recycled_slabs,
                    p.fresh_slabs,
                    p.alloc_ns as f64 / 1e6,
                    p.idle_ns as f64 / 1e6,
                    p.pread_ns as f64 / 1e6,
                    gb,
                    gbps,
                    p.build_ns as f64 / 1e6,
                    p.fallback_ns as f64 / 1e6,
                );
                g.prof = GpuExpertPoolProfile::default();
            }
        };

        // Run prompt 1: "What is the capital of France? Answer in one short sentence."
        let prompt = ChatTemplate::format_deepseek_v41_with_thinking(
            &[ChatMessage::user("What is the capital of France? Answer in one short sentence.")],
            false,
            0,
        );
        let ids = tokenizer.encode(&prompt).expect("encode");

        for pass in 0..2 {
            cache.reset();
            let tp = Instant::now();
            let h = gpu_model.forward_last_hidden_device(&ids, &mut cache).expect("prefill");
            let mut logits = dev
                .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h).unwrap(), gpu_model.config.vocab_size)
                .unwrap();
            dump_pool_prof(&format!("pass{pass}_prefill_{}tok", ids.len()), tp.elapsed().as_secs_f64() * 1e3);

            let mut out = Vec::new();
            let td = Instant::now();
            for step in 0..3 {
                let tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                if eos.contains(&tok) {
                    break;
                }
                out.push(tok);
                let ts = Instant::now();
                let hd = gpu_model.forward_last_hidden_device(&[tok], &mut cache).expect("decode");
                let lbuf = gpu_model.run_lm_head_device(&hd).unwrap();
                logits = dev.download_bf16_as_f32(&lbuf, gpu_model.config.vocab_size).unwrap();
                dump_pool_prof(&format!("pass{pass}_dec{step}"), ts.elapsed().as_secs_f64() * 1e3);
            }
            let dec_s = td.elapsed().as_secs_f64();
            let txt = tokenizer.decode(&out).unwrap_or_default();
            eprintln!(
                "[prof pass{pass}] {} toks in {:.2}s ({:.2} tok/s): {:?}",
                out.len(),
                dec_s,
                out.len() as f64 / dec_s.max(1e-6),
                txt
            );
        }
    }

    #[test]
    #[ignore = "real DeepSeek-V4.1-Flash native DSpark MTP speculative decoding accuracy & tok/s benchmark"]
    fn bench_metal_real_deepseek_v41_dspark_speculative() {
        use std::path::Path;
        use std::time::Instant;
        use rand::SeedableRng;
        use crate::generate::chat_template::{ChatMessage, ChatTemplate};
        use crate::generate::pipeline::{detect_eos_tokens, Pipeline};
        use crate::generate::sampler::SamplerConfig;
        use crate::gpu::GpuLlmModel;

        let model_dir = Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214");
        if !model_dir.exists() {
            eprintln!("Skipping: {:?} not present", model_dir);
            return;
        }
        let t_load = Instant::now();
        let pipeline = Pipeline::from_dir(model_dir).expect("CPU mmap load");
        eprintln!("[dspark] CPU mmap load in {:.2}s", t_load.elapsed().as_secs_f64());
        let ds = pipeline.model.deepseek_v41.as_ref().expect("DeepseekV41Model");
        assert!(ds.dspark_mtp.is_some(), "expected native DSpark MTP stages loaded from checkpoint!");
        let mtp_cpu = ds.dspark_mtp.as_ref().unwrap();
        eprintln!(
            "[dspark] CPU MTP loaded: stages={} block_size={} targets={:?} noise_id={} markov_rank={} experts_per_stage={}",
            mtp_cpu.layers.len(),
            mtp_cpu.block_size,
            mtp_cpu.target_layer_ids,
            mtp_cpu.noise_token_id,
            mtp_cpu.markov_rank,
            mtp_cpu.layers[0].moe.routed_experts.iter().flatten().count(),
        );

        let t_up = Instant::now();
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
        let gpu_model = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("Metal upload");
        let tokenizer = pipeline.tokenizer;
        drop(pipeline.model);
        assert!(gpu_model.has_dspark_mtp(), "GPU model must expose native DSpark MTP");
        dev.commit_wired_residency();
        eprintln!(
            "[dspark] Metal upload in {:.2}s: total={}MB wired={}MB/{}MB draft_k={}",
            t_up.elapsed().as_secs_f64(),
            gpu_model.vram_weight_bytes() / (1024 * 1024),
            dev.wired_memory_bytes() / (1024 * 1024),
            dev.max_wired_memory_bytes() / (1024 * 1024),
            gpu_model.recommended_speculative_draft_k(),
        );

        let eos = detect_eos_tokens(model_dir);
        let mut kv = gpu_model.new_kv_cache(2048).expect("KV cache");
        let sampler = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let prompts = [
            ("capital", ChatTemplate::format_deepseek_v41_with_thinking(
                &[ChatMessage::user("What is the capital of France? Answer in one short sentence.")],
                false,
                0,
            ), 24usize),
            ("explain", ChatTemplate::format_deepseek_v41_with_thinking(
                &[ChatMessage::user("Explain how TCP three-way handshake works in 3 concise sentences.")],
                false,
                0,
            ), 64usize),
        ];

        for pass in 0..2 {
            for (tag, prompt, max_new) in &prompts {
                kv.reset();
                let ids = tokenizer.encode(prompt).expect("encode");
                let tp = Instant::now();
                let logits = gpu_model.forward_tokens(&ids, &mut kv).expect("prefill");
                let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;
                let first_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;

                let mut all_ids = ids.clone();
                let mut gen = Vec::new();
                let mut total_prop = 0usize;
                let mut total_acc = 0usize;
                let mut steps = 0usize;

                let td = Instant::now();
                if !eos.contains(&first_tok) {
                    all_ids.push(first_tok);
                    gen.push(first_tok);
                    let mut pending = first_tok;
                    while gen.len() < *max_new {
                        let remain = *max_new - gen.len();
                        let k = gpu_model
                            .recommended_speculative_draft_k()
                            .min(remain.saturating_sub(1));
                        if k >= 1 {
                            let outcome = gpu_model
                                .speculative_decode_step(
                                    pending,
                                    &mut kv,
                                    k,
                                    &sampler,
                                    &all_ids,
                                    &eos,
                                    &mut rng,
                                )
                                .expect("dspark speculative step");
                            total_prop += outcome.draft_proposed;
                            total_acc += outcome.draft_accepted;
                            steps += 1;
                            let mut stop = false;
                            for &tok in &outcome.accepted_tokens {
                                if eos.contains(&tok) {
                                    stop = true;
                                    break;
                                }
                                all_ids.push(tok);
                                gen.push(tok);
                                if gen.len() >= *max_new {
                                    stop = true;
                                    break;
                                }
                            }
                            if stop || outcome.accepted_tokens.is_empty() {
                                break;
                            }
                            pending = *outcome.accepted_tokens.last().unwrap();
                        } else {
                            let next_logits = gpu_model.decode_token(pending, &mut kv).expect("decode");
                            let next_tok = next_logits
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .unwrap()
                                .0 as u32;
                            if eos.contains(&next_tok) {
                                break;
                            }
                            all_ids.push(next_tok);
                            gen.push(next_tok);
                            pending = next_tok;
                        }
                    }
                }
                let dec_s = td.elapsed().as_secs_f64();
                let txt = tokenizer.decode(&gen).unwrap_or_default();
                let tps = gen.len() as f64 / dec_s.max(1e-6);
                let acc_rate = if total_prop > 0 {
                    100.0 * total_acc as f64 / total_prop as f64
                } else {
                    0.0
                };
                let avg_tok_step = if steps > 0 {
                    (gen.len().saturating_sub(1)) as f64 / steps as f64
                } else {
                    1.0
                };
                eprintln!(
                    "[dspark pass{pass} {tag}] prefill={prefill_ms:.0}ms | gen={} toks in {:.2}s => {:.2} tok/s | steps={steps} avg={avg_tok_step:.2} tok/step accept={total_acc}/{total_prop} ({acc_rate:.1}%) | wired={}MB/{}MB\n  text: {:?}",
                    gen.len(),
                    dec_s,
                    tps,
                    dev.wired_memory_bytes() / (1024 * 1024),
                    dev.max_wired_memory_bytes() / (1024 * 1024),
                    txt,
                );
                if *tag == "capital" {
                    assert!(txt.contains("Paris"), "expected Paris in capital response, got {txt:?}");
                }
            }
        }
    }

    #[test]
    fn test_t158_packer_s3fifo_admission_and_cold_miss_skip() {
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");

        // 1. Verify zero-float row-major MXFP4 -> T158_UE8M0 packer on both divisible-by-5 (40)
        //    and non-divisible-by-5 (64, like 2304 -> 461 bytes/row) shapes, plus Metal execution!
        #[cfg(feature = "native-io")]
        for &(out_f, in_f) in &[(16usize, 40usize), (19usize, 64usize)] {
            let src_row_b = in_f / 2;
            let dst_row_b = in_f.div_ceil(5);
            let scale_cols = in_f.div_ceil(32);
            let mut mxfp4 = vec![0u8; out_f * src_row_b];
            for (i, b) in mxfp4.iter_mut().enumerate() {
                *b = ((i * 37 + 13) & 0xFF) as u8;
            }
            let scales = vec![127u8; out_f * scale_cols]; // 2^0 = 1.0
            let mut packed = vec![0u8; out_f * dst_row_b];
            pack_mxfp4_matrix_to_t158(&mxfp4, &mut packed, out_f, in_f);

            // Reference CPU dequantization from MXFP4 nibbles with zero <= 1.0 & mag = 2.84375.
            const NIB_TRIT: [f32; 16] = [
                0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            ];
            let x_f32: Vec<f32> = (0..in_f).map(|c| ((c as f32 * 0.19).sin()) * 0.5).collect();
            let mut ref_y = vec![0.0f32; out_f];
            for r in 0..out_f {
                let mut acc = 0.0f32;
                for c in 0..in_f {
                    let b = mxfp4[r * src_row_b + (c >> 1)];
                    let nib = if (c & 1) == 0 { b & 0xF } else { (b >> 4) & 0xF } as usize;
                    acc += x_f32[c] * NIB_TRIT[nib] * 2.84375f32;
                }
                ref_y[r] = acc;
            }

            let x_gpu = dev.upload_f32_as_bf16(&x_f32).unwrap();
            let p_gpu = dev.upload_bytes(&packed).unwrap();
            let s_gpu = dev.upload_bytes(&scales).unwrap();
            let w = GpuLlmWeight::from_t158_ue8m0_buffers(p_gpu, s_gpu, out_f, in_f);
            let y_gpu = w.forward(&dev, &x_gpu, 1, None, None).unwrap();
            let y_got = dev.download_bf16_as_f32(&y_gpu, out_f).unwrap();
            let max_err = ref_y
                .iter()
                .zip(y_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.25,
                "T158 Metal parity failed for ({out_f}x{in_f}): max_err={max_err}"
            );
        }

        // 2. Verify S3-FIFO probation protection & promotion + cold-miss skipping on synthetic model.
        let cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let sample_exp = GpuDeepseekExpert::from_cpu(
            &dev,
            cpu_model.layers[0].moe.routed_experts[0].as_ref().unwrap(),
        )
        .unwrap();
        let one_b = sample_exp.memory_bytes();
        // Pool holds 6 experts; S3-FIFO puts first-touch scans in probation and promotes 2nd hits!
        let mut pool = GpuExpertLruPool::with_config(one_b * 6, ExpertCacheMode::MxFp4, 4, true);
        let cpu_e = cpu_model.layers[0].moe.routed_experts[0].as_ref().unwrap();
        // Insert 3 hot experts and hit each a second time so they promote to Main.
        for e in 0..3 {
            let _ = pool.get_or_upload(&dev, 0, e, cpu_e).unwrap();
            let _ = pool.get_or_upload(&dev, 0, e, cpu_e).unwrap();
        }
        assert_eq!(pool.stats().promotions, 3, "3 experts should promote to Main");
        assert_eq!(pool.stats().probation_experts, 0);
        // Stream 8 one-off scan misses — probation should absorb evictions and NEVER evict hot 0..3!
        for scan_e in 0..8 {
            let _ = pool.get_or_upload(&dev, 1 + (scan_e / 4), scan_e % 4, cpu_e).unwrap();
        }
        for hot_e in 0..3 {
            assert!(
                pool.contains(0, hot_e),
                "S3-FIFO violated: one-off scan evicted promoted hot expert (0, {hot_e})"
            );
        }

        // 3. Verify cold-miss weight-thresholded skipping keeps resident experts, skips weak cold
        //    misses down to `cold_min_keep`, and preserves normalized weight sum!
        let mut gpu_m = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            one_b * 16,
        )
        .unwrap();
        gpu_m.set_cold_skip_thresh(0.45, 1);
        let moe = &gpu_m.layers[0].moe;
        // Expert 0 has strong logit (resident), expert 1 has weak logit (cold): expert 1 skipped!
        let logits = vec![4.0f32, -3.0, -5.0, -5.0];
        let mut res = HashSet::new();
        res.insert(0usize);
        let routed = moe.route_from_logits_with_resident(&logits, Some(&res));
        assert_eq!(routed.len(), 1, "weak cold miss should be skipped when resident covers mass");
        assert_eq!(routed[0].0, 0);
        assert!((routed[0].1 - moe.routed_scaling_factor).abs() < 1e-4);
        assert!(gpu_m.cold_skip_count() >= 1);
    }

    #[test]
    fn test_metal_prewarm_adaptive_k_sidecar_and_prune_mask_end_to_end() {
        use crate::ds41_sidecar::{
            pack_mxfp4_to_q2_vec, Ds41SidecarReader, Ds41SidecarWriter, ExpertPruneMask,
            SidecarFormat,
        };
        use klearu_accel::fp8_mxfp4::MxFp4WeightStore;

        let cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
        let sample_exp = GpuDeepseekExpert::from_cpu(
            &dev,
            cpu_model.layers[0].moe.routed_experts[0].as_ref().unwrap(),
        )
        .unwrap();
        let one_b = sample_exp.memory_bytes();

        // 1. Hot-expert manifest export + prewarm + adaptive K transition!
        crate::config::set_ds41_adaptive_k_override(Some(true));
        let mut gpu_m = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            one_b * 32,
        )
        .unwrap();
        crate::config::set_ds41_adaptive_k_override(None);

        // Cold cache starts at throttled K=2.
        assert_eq!(gpu_m.adaptive_speculative_draft_k(5), 2);

        let tokens = [3u32, 11, 25, 7, 19];
        let mut cache = gpu_m.new_cache(32).unwrap();
        let _ = gpu_m.forward_last_hidden_device(&tokens, &mut cache).unwrap();
        let manifest = gpu_m.export_hot_expert_manifest(4);
        assert!(!manifest.entries.is_empty(), "manifest must record active routed experts");

        // Fresh model pre-warmed from exported manifest -> instant high hit rate!
        let gpu_warm = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            one_b * 32,
        )
        .unwrap();
        let loaded = gpu_warm.prewarm_experts_blocking(&manifest, Some(16)).unwrap();
        assert!(loaded > 0, "prewarm must load experts into wired pool");
        let mut cache_w = gpu_warm.new_cache(32).unwrap();
        let _ = gpu_warm.forward_last_hidden_device(&tokens, &mut cache_w).unwrap();
        let st = gpu_warm.vram_expert_cache_stats().unwrap();
        assert!(st.hits > 0, "pre-warmed model must record cache hits immediately: {st:?}");

        // 2. Runtime domain-specialized ExpertPruneMask -> masked experts NEVER routed!
        let mask = ExpertPruneMask {
            version: 1,
            num_layers: cpu_model.layers.len(),
            num_experts_per_layer: 4,
            keep_ratio: 0.5,
            source_manifest: None,
            layers: vec![vec![0, 2]; cpu_model.layers.len()],
        };
        let compiled = mask.compile();
        gpu_m.apply_expert_prune_mask(&compiled);
        for l in 0..gpu_m.layers.len() {
            assert!(gpu_m.layers[l].moe.is_expert_live(0));
            assert!(!gpu_m.layers[l].moe.is_expert_live(1));
            assert!(gpu_m.layers[l].moe.is_expert_live(2));
            assert!(!gpu_m.layers[l].moe.is_expert_live(3));
        }
        let mut cache_mask = gpu_m.new_cache(32).unwrap();
        let _ = gpu_m
            .forward_last_hidden_device(&[3, 11], &mut cache_mask)
            .unwrap();

        // 3. Pre-packed `.kdsx` Q2 sidecar write -> attach -> Metal GPU forward execution!
        let dir = std::env::temp_dir().join(format!("klearu_gpu_sidecar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sc_path = dir.join("experts.kdsq2");
        let hidden = cpu_model.config.hidden_size;
        let inter = cpu_model.layers[0].moe.routed_experts[0]
            .as_ref()
            .unwrap()
            .down_proj
            .in_features();
        let mut sw = Ds41SidecarWriter::create(
            &sc_path,
            SidecarFormat::Q2,
            cpu_model.layers.len(),
            4,
            hidden,
            inter,
        )
        .unwrap();
        for (l_idx, layer) in cpu_model.layers.iter().enumerate() {
            for (eid, exp_opt) in layer.moe.routed_experts.iter().enumerate() {
                if let Some(exp) = exp_opt {
                    let g_st = MxFp4WeightStore::quantize_from_f32(
                        &exp.gate_proj.as_ref().unwrap().to_f32_row_major(),
                        inter,
                        hidden,
                    );
                    let u_st = MxFp4WeightStore::quantize_from_f32(
                        &exp.up_proj.as_ref().unwrap().to_f32_row_major(),
                        inter,
                        hidden,
                    );
                    let d_st = MxFp4WeightStore::quantize_from_f32(
                        &exp.down_proj.to_f32_row_major(),
                        hidden,
                        inter,
                    );
                    let gp = pack_mxfp4_to_q2_vec(&g_st.packed);
                    let up = pack_mxfp4_to_q2_vec(&u_st.packed);
                    let dp = pack_mxfp4_to_q2_vec(&d_st.packed);
                    sw.write_expert(
                        l_idx,
                        eid,
                        [&gp, &up, &dp],
                        [&g_st.scales, &u_st.scales, &d_st.scales],
                    )
                    .unwrap();
                }
            }
        }
        sw.finish().unwrap();

        let reader = Arc::new(Ds41SidecarReader::open(&sc_path).unwrap());
        let gpu_sc = GpuDeepseekV41Model::from_cpu_with_vram_budget(
            Arc::clone(&dev),
            &cpu_model,
            true,
            one_b * 32,
        )
        .unwrap();
        gpu_sc.set_sidecar_reader(Some(reader));
        let mut cache_sc = gpu_sc.new_cache(32).unwrap();
        let h_sc = gpu_sc
            .forward_last_hidden_device(&tokens, &mut cache_sc)
            .unwrap();
        let logits_sc = dev
            .download_bf16_as_f32(&gpu_sc.run_lm_head_device(&h_sc).unwrap(), 64)
            .unwrap();
        assert!(
            gpu_sc.sidecar_hits() > 0,
            "expected cold misses to be served directly from .kdsx sidecar"
        );
        assert!(
            logits_sc.iter().all(|v| v.is_finite()),
            "sidecar Q2 Metal forward must produce finite logits"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_metal_hybrid_hot_q2_delta_moe_gpu_vs_cpu_parity() {
        use crate::ds41_compress::{HotQ2ExpertBlob, HybridHotDeltaSwiGluMoe};
        use klearu_accel::moe_compress::SharedBaseDeltaSwiGluMoe;

        let mut cpu_model = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let hidden = cpu_model.config.hidden_size;
        let inter = cpu_model.layers[0].moe.routed_experts[0]
            .as_ref()
            .unwrap()
            .down_proj
            .in_features();

        // Replace every layer's routed experts with HybridHotDelta (experts 0,1 full-rank Q2; 2,3 DeltaMoe).
        for (l_idx, layer) in cpu_model.layers.iter_mut().enumerate() {
            let mut hot_blobs = Vec::new();
            let mut cold_g = Vec::new();
            let mut cold_u = Vec::new();
            let mut cold_d = Vec::new();
            let cold_ids = vec![2usize, 3usize];
            for (eid, exp_opt) in layer.moe.routed_experts.iter().enumerate() {
                let exp = exp_opt.as_ref().unwrap();
                let g = exp.gate_proj.as_ref().unwrap().to_f32_row_major();
                let u = exp.up_proj.as_ref().unwrap().to_f32_row_major();
                let d = exp.down_proj.to_f32_row_major();
                if eid < 2 {
                    hot_blobs.push(HotQ2ExpertBlob::from_f32(eid, &g, &u, &d, hidden, inter));
                } else {
                    cold_g.push(g);
                    cold_u.push(u);
                    cold_d.push(d);
                }
            }
            let gr: Vec<&[f32]> = cold_g.iter().map(Vec::as_slice).collect();
            let ur: Vec<&[f32]> = cold_u.iter().map(Vec::as_slice).collect();
            let dr: Vec<&[f32]> = cold_d.iter().map(Vec::as_slice).collect();
            let cold_delta =
                SharedBaseDeltaSwiGluMoe::fit(&gr, &ur, &dr, hidden, inter, 8, 1234 + l_idx as u64);
            let hhd = HybridHotDeltaSwiGluMoe::from_parts(
                hidden,
                inter,
                4,
                hot_blobs,
                cold_ids,
                cold_delta,
            )
            .unwrap();
            layer.moe.routed_experts.clear();
            layer.moe.hybrid_compressed = Some(hhd);
        }

        let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
        let gpu_model = GpuDeepseekV41Model::from_model(Arc::clone(&dev), &cpu_model)
            .expect("upload HybridHotDelta model to Metal");
        assert!(gpu_model.is_kds41_compressed());

        let tokens = [3u32, 11, 25, 7];
        let cpu_logits = cpu_model.forward_prefill(&tokens);
        let mut gpu_cache = gpu_model.new_cache(32).unwrap();
        let h_gpu = gpu_model
            .forward_last_hidden_device(&tokens, &mut gpu_cache)
            .unwrap();
        let gpu_logits = dev
            .download_bf16_as_f32(&gpu_model.run_lm_head_device(&h_gpu).unwrap(), 64)
            .unwrap();
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-1,
            "Metal HybridHotDelta vs CPU parity drift: max_diff={max_diff}"
        );
    }

    #[test]
    #[ignore = "live M1 Max proof benchmark across all DeepSeek-V4.1 optimizations (Q2/Mixed/T158, S3-FIFO, Router Prefetch, Adaptive K, Cold-Skip, Pre-warm, Prune Mask)"]
    fn bench_metal_real_deepseek_v41_all_optimizations() {
        use std::path::Path;
        use std::time::Instant;
        use rand::SeedableRng;
        use crate::ds41_sidecar::{ExpertPruneMask, HotExpertManifest};
        use crate::generate::chat_template::{ChatMessage, ChatTemplate};
        use crate::generate::pipeline::{detect_eos_tokens, Pipeline};
        use crate::generate::sampler::SamplerConfig;
        use crate::gpu::GpuLlmModel;

        let model_dir = Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214");
        if !model_dir.exists() {
            eprintln!("Skipping: {:?} not present", model_dir);
            return;
        }
        let suite = std::env::var("KLEARU_BENCH_SUITE").unwrap_or_else(|_| "all".to_string());
        let suite_wants = |name: &str| {
            suite == "all" || suite.split(',').any(|s| s.trim() == name)
        };

        let t_load = Instant::now();
        let pipeline = Pipeline::from_dir(model_dir).expect("CPU mmap load");
        eprintln!("[bench] CPU mmap load in {:.2}s", t_load.elapsed().as_secs_f64());
        let eos = detect_eos_tokens(model_dir);
        let tokenizer = &pipeline.tokenizer;

        let prompts: &[(&str, &str)] = &[
            ("capital", "What is the capital of France? Answer in one short sentence."),
            ("explain", "Explain in two sentences why neural networks use residual connections."),
            ("code", "Write a concise Python function to check if a number is prime."),
            ("math", "If a train travels 180 kilometers in 2.5 hours, what is its average speed in km/h? Show the brief calculation."),
        ];
        let novel_prompt = (
            "novel_jupiter",
            "Name three moons of Jupiter and give one short fact about each.",
        );

        let sampler = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
        };

        let run_prompts = |label: &str,
                           gpu_model: &GpuLlmModel,
                           dev: &ComputeDevice,
                           kv: &mut crate::gpu::GpuLlmKvCache,
                           list: &[(&str, &str)],
                           max_new: usize| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(42);
            let mut sum_tps = 0.0f64;
            for &(tag, user_msg) in list {
                kv.reset();
                let prompt = ChatTemplate::format_deepseek_v41_with_thinking(
                    &[ChatMessage::user(user_msg)],
                    false,
                    0,
                );
                let ids = tokenizer.encode(&prompt).expect("encode");
                let st_before = gpu_model.vram_expert_cache_stats().unwrap_or_default();
                let pf_before = gpu_model.slab_prefetch_stats();
                let skip_before = gpu_model.cold_skip_count();

                let tp = Instant::now();
                let logits = gpu_model.forward_tokens(&ids, kv).expect("prefill");
                let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;

                let mut all_ids = ids.clone();
                let mut gen: Vec<u32> = Vec::new();
                let mut total_prop = 0usize;
                let mut total_acc = 0usize;
                let mut steps = 0usize;

                let td = Instant::now();
                let first_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                if !eos.contains(&first_tok) {
                    all_ids.push(first_tok);
                    gen.push(first_tok);
                    let mut pending = first_tok;
                    let base_k = gpu_model.recommended_speculative_draft_k();
                    while gen.len() < max_new {
                        let remain = max_new - gen.len();
                        let kv_room = kv.max_seq().saturating_sub(kv.len() + 2);
                        let eff_k = gpu_model.adaptive_speculative_draft_k(base_k);
                        let k = eff_k.min(remain.saturating_sub(1)).min(kv_room);
                        if k >= 1 {
                            let outcome = gpu_model
                                .speculative_decode_step(
                                    pending, kv, k, &sampler, &all_ids, &eos, &mut rng,
                                )
                                .expect("spec decode");
                            total_prop += outcome.draft_proposed;
                            total_acc += outcome.draft_accepted;
                            steps += 1;
                            let mut stop = false;
                            for &t in &outcome.accepted_tokens {
                                if eos.contains(&t) {
                                    stop = true;
                                    break;
                                }
                                all_ids.push(t);
                                gen.push(t);
                                if gen.len() >= max_new {
                                    stop = true;
                                    break;
                                }
                            }
                            if stop || outcome.accepted_tokens.is_empty() {
                                break;
                            }
                            pending = *outcome.accepted_tokens.last().unwrap();
                        } else {
                            let nl = gpu_model.decode_token(pending, kv).expect("decode");
                            let nt = nl
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .unwrap()
                                .0 as u32;
                            if eos.contains(&nt) {
                                break;
                            }
                            all_ids.push(nt);
                            gen.push(nt);
                            pending = nt;
                        }
                    }
                }
                let dec_s = td.elapsed().as_secs_f64();
                let tps = gen.len() as f64 / dec_s.max(1e-6);
                sum_tps += tps;
                let st_after = gpu_model.vram_expert_cache_stats().unwrap_or_default();
                let pf_after = gpu_model.slab_prefetch_stats();
                let skip_after = gpu_model.cold_skip_count();
                let dhits = st_after.hits.saturating_sub(st_before.hits);
                let dmiss = st_after.misses.saturating_sub(st_before.misses);
                let hit_pct = if dhits + dmiss > 0 {
                    100.0 * dhits as f64 / (dhits + dmiss) as f64
                } else {
                    0.0
                };
                let dpf = pf_after.0.saturating_sub(pf_before.0);
                let dskip = skip_after.saturating_sub(skip_before);
                let acc_pct = if total_prop > 0 {
                    100.0 * total_acc as f64 / total_prop as f64
                } else {
                    0.0
                };
                let avg_step = if steps > 0 {
                    (gen.len().saturating_sub(1)) as f64 / steps as f64
                } else {
                    1.0
                };
                let txt = tokenizer.decode(&gen).unwrap_or_default();
                eprintln!(
                    "[{label} {tag}] prefill={prefill_ms:.0}ms | {} tok in {:.2}s => {:.2} tok/s | avg={avg_step:.2} acc={acc_pct:.1}% | hit={hit_pct:.1}% ({dhits}/{} res={} ev={} prom={}) pf={dpf} skip={dskip} | wired={}MB/{}MB\n  out: {:?}",
                    gen.len(),
                    dec_s,
                    tps,
                    dhits + dmiss,
                    st_after.resident_experts,
                    st_after.evictions,
                    st_after.promotions,
                    dev.wired_memory_bytes() / (1024 * 1024),
                    dev.max_wired_memory_bytes() / (1024 * 1024),
                    txt
                );
            }
            sum_tps / (list.len().max(1) as f64)
        };

        let mut saved_manifest: Option<HotExpertManifest> = None;

        // 1. Q2 + S3-FIFO + Adaptive K (zero-quality-loss default, cold_skip=0.0)
        if suite_wants("q2_opt") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::Q2));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.0));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            // First measure apples-to-apples 2-prompt warm speed (fits 100% in wired Q2),
            // then measure 4-prompt multi-topic cold & warm speed!
            let _ = run_prompts("q2_2p_cold", &gpu, &dev, &mut kv, &prompts[..2], 48);
            let avg_2p_warm = run_prompts("q2_2p_warm", &gpu, &dev, &mut kv, &prompts[..2], 48);
            let _ = run_prompts("q2_4p_cold_extra", &gpu, &dev, &mut kv, &prompts[2..], 48);
            let avg_4p_warm = run_prompts("q2_4p_warm", &gpu, &dev, &mut kv, prompts, 48);
            eprintln!("==> SUMMARY q2_opt: 2p_warm={avg_2p_warm:.2} tok/s | 4p_warm={avg_4p_warm:.2} tok/s");
            saved_manifest = gpu.export_hot_expert_manifest(128);
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // 2. Q2 Pre-warmed from exported hot manifest (simulates session 2 cold start!) + unseen prompt
        if suite_wants("q2_prewarm") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::Q2));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.0));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let manifest = saved_manifest
                .clone()
                .unwrap_or_else(|| gpu.default_bias_hot_expert_manifest(96).unwrap());
            let t_pw = Instant::now();
            let n_pw = gpu.prewarm_experts_blocking(&manifest, None).expect("prewarm");
            eprintln!(
                "[q2_prewarm] pre-warmed {n_pw} experts in {:.2}s (wired={}MB/{}MB)",
                t_pw.elapsed().as_secs_f64(),
                dev.wired_memory_bytes() / (1024 * 1024),
                dev.max_wired_memory_bytes() / (1024 * 1024),
            );
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            let avg_seen = run_prompts("q2_prewarm_seen", &gpu, &dev, &mut kv, prompts, 48);
            let avg_novel = run_prompts("q2_prewarm_novel", &gpu, &dev, &mut kv, &[novel_prompt], 48);
            eprintln!(
                "==> SUMMARY q2_prewarm: seen_first_turn={avg_seen:.2} tok/s | novel_unseen={avg_novel:.2} tok/s"
            );
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // 3. Q2 + Cold-Miss Skip (0.12, min_keep=3) + A/B Router Prefetch (take 2, zero-alloc!)
        if suite_wants("q2_cold_skip") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::Q2));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.12));
            crate::config::set_ds41_cold_min_keep_override(Some(3));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            let avg0 = run_prompts("q2_skip12_cold", &gpu, &dev, &mut kv, prompts, 48);
            let avg1 = run_prompts("q2_skip12_warm", &gpu, &dev, &mut kv, prompts, 48);
            let avg_novel = run_prompts("q2_skip12_novel", &gpu, &dev, &mut kv, &[novel_prompt], 48);
            eprintln!(
                "==> SUMMARY q2_skip12: cold={avg0:.2} | warm={avg1:.2} | novel={avg_novel:.2} tok/s"
            );
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // 4. Mixed Precision (Edge/Hot Q2 + Middle T158, +20-30% wired capacity!)
        if suite_wants("mixed") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::Mixed));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.0));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            let avg0 = run_prompts("mixed_cold", &gpu, &dev, &mut kv, prompts, 48);
            let avg1 = run_prompts("mixed_warm", &gpu, &dev, &mut kv, prompts, 48);
            let avg_novel = run_prompts("mixed_novel", &gpu, &dev, &mut kv, &[novel_prompt], 48);
            eprintln!(
                "==> SUMMARY mixed: cold={avg0:.2} | warm={avg1:.2} | novel={avg_novel:.2} tok/s"
            );
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // 5. Pure 1.58-bit Ternary T158_UE8M0 (4,800+ wired experts!)
        if suite_wants("t158") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::T158));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.0));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            let avg0 = run_prompts("t158_cold", &gpu, &dev, &mut kv, prompts, 48);
            let avg1 = run_prompts("t158_warm", &gpu, &dev, &mut kv, prompts, 48);
            eprintln!("==> SUMMARY t158: cold={avg0:.2} | warm={avg1:.2} tok/s");
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // 6. Optional Runtime 50% Domain ExpertPruneMask (0 extra disk!)
        if suite_wants("prune50") {
            crate::config::set_ds41_expert_cache_mode_override(Some(ExpertCacheMode::Q2));
            crate::config::set_ds41_s3fifo_override(Some(true));
            crate::config::set_ds41_adaptive_k_override(Some(true));
            crate::config::set_ds41_router_prefetch_override(Some(false));
            crate::config::set_ds41_cold_skip_thresh_override(Some(0.0));
            let dev = GpuLlmBackend::Metal(0).open().expect("open Metal");
            let mut gpu = GpuLlmModel::from_model(Arc::clone(&dev), &pipeline.model).expect("upload");
            let ds_cpu = pipeline.model.deepseek_v41.as_ref().unwrap();
            let biases: Vec<Option<Vec<f32>>> = ds_cpu
                .layers
                .iter()
                .map(|l| l.moe.e_score_correction_bias.clone())
                .collect();
            let mask = ExpertPruneMask::build_from_manifest_and_biases(
                ds_cpu.layers.len(),
                ds_cpu.ds_config.n_routed_experts,
                0.5,
                16,
                saved_manifest.as_ref(),
                &biases,
                None,
            );
            let compiled = mask.compile();
            gpu.apply_expert_prune_mask(&compiled);
            let mut kv = gpu.new_kv_cache(1024).expect("kv");
            let avg0 = run_prompts("prune50_cold", &gpu, &dev, &mut kv, prompts, 48);
            let avg1 = run_prompts("prune50_warm", &gpu, &dev, &mut kv, prompts, 48);
            let avg_novel = run_prompts("prune50_novel", &gpu, &dev, &mut kv, &[novel_prompt], 48);
            eprintln!(
                "==> SUMMARY prune50: cold={avg0:.2} | warm={avg1:.2} | novel={avg_novel:.2} tok/s"
            );
            drop(kv);
            drop(gpu);
            drop(dev);
        }

        // Clean up global overrides.
        crate::config::set_ds41_expert_cache_mode_override(None);
        crate::config::set_ds41_s3fifo_override(None);
        crate::config::set_ds41_adaptive_k_override(None);
        crate::config::set_ds41_router_prefetch_override(None);
        crate::config::set_ds41_cold_skip_thresh_override(None);
        crate::config::set_ds41_cold_min_keep_override(None);
    }
}
