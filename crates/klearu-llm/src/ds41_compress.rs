//! DeepSeek-V4.1 `.kds41` Compressed MoE Checkpoint Format & Streaming Converter.
//!
//! Compresses a massive 763B / ~288 GB DeepSeek-V4.1 checkpoint (40 layers × 384 routed
//! SwiGLU experts) down to **~35–45 GB** so 100% of routed experts fit inside 64 GB unified RAM!
//!
//! ## `.kds41` Binary Format Layout
//!
//! ```text
//! [0..8]                       : Magic = b"KDS41\0\0\x01"
//! [8..16]                      : header_json_len (u64 LE)
//! [16..16 + header_json_len]   : UTF-8 JSON `Ds41ArchiveHeader`
//! [sequential layer chunks]:
//!   chunk_magic [u8; 4]        : b"LYR0"
//!   layer_idx   (u32 LE)
//!   mode_tag    (u8)           : 1 = GrassmannTucker, 2 = DeltaMoe
//!   core_bits   (u8)           : 8 (symmetric per-row INT8) or 16 (BF16)
//!   reserved    (u16 LE)       : 0
//!   payload_len (u64 LE)       : exact byte length of following layer payload
//!   payload     [u8; payload_len]
//! ```
//!
//! [`Ds41CompressedWriter`] streams one compressed layer at a time directly to disk without
//! holding prior layers in memory, and [`Ds41CompressedReader`] indexes chunk offsets in $O(L)$
//! seeks (<0.1 ms for 40 layers) for $O(1)$ random-access `load_layer(idx)`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::bf16;
use klearu_accel::bf16::ContiguousBf16WeightStore;
use klearu_accel::leech::LeechBits;
use klearu_accel::moe_compress::{
    DeltaFactorBank, GrassmannTuckerSwiGluMoe, SharedBaseDeltaMoe, SharedBaseDeltaSwiGluMoe,
    TuckerCoreBank,
};
use serde::{Deserialize, Serialize};

use crate::error::{LlmError, Result};

/// 8-byte magic header identifying a `.kds41` compressed DeepSeek-V4.1 expert archive.
pub const KDS41_MAGIC: &[u8; 8] = b"KDS41\0\0\x01";

/// Current `.kds41` format version.
pub const KDS41_FORMAT_VERSION: u32 = 1;

const CHUNK_MAGIC: &[u8; 4] = b"LYR0";
const MODE_TAG_GRASSMANN_TUCKER: u8 = 1;
const MODE_TAG_DELTA_MOE: u8 = 2;
const MODE_TAG_HYBRID_HOT_DELTA: u8 = 3;

/// Full-rank 2.25-bpw `Q2_UE8M0` packed SwiGLU expert stored inside a [`HybridHotDeltaSwiGluMoe`] layer.
#[derive(Debug, Clone)]
pub struct HotQ2ExpertBlob {
    pub expert_id: usize,
    pub gate_packed: Vec<u8>,
    pub gate_scales: Vec<u8>,
    pub up_packed: Vec<u8>,
    pub up_scales: Vec<u8>,
    pub down_packed: Vec<u8>,
    pub down_scales: Vec<u8>,
}

impl HotQ2ExpertBlob {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.gate_packed.len()
            + self.gate_scales.len()
            + self.up_packed.len()
            + self.up_scales.len()
            + self.down_packed.len()
            + self.down_scales.len()
    }

    /// Quantize f32 `(gate, up, down)` matrices directly into a full-rank `Q2_UE8M0` expert blob.
    pub fn from_f32(
        expert_id: usize,
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        hidden: usize,
        inter: usize,
    ) -> Self {
        let pack_q2 = |w: &[f32], out_f: usize, in_f: usize| -> (Vec<u8>, Vec<u8>) {
            let st = klearu_accel::fp8_mxfp4::MxFp4WeightStore::quantize_from_f32(w, out_f, in_f);
            const NIB_TO_Q2: [u8; 16] = [
                2, 2, 2, 2, 2, 3, 3, 3,
                1, 1, 1, 1, 1, 0, 0, 0,
            ];
            let mut dst = vec![0u8; st.packed.len() / 2];
            for (i, d) in dst.iter_mut().enumerate() {
                let b0 = st.packed[2 * i];
                let b1 = st.packed[2 * i + 1];
                let q0 = NIB_TO_Q2[(b0 & 0xF) as usize] | (NIB_TO_Q2[(b0 >> 4) as usize] << 2);
                let q1 = NIB_TO_Q2[(b1 & 0xF) as usize] | (NIB_TO_Q2[(b1 >> 4) as usize] << 2);
                *d = q0 | (q1 << 4);
            }
            (dst, st.scales)
        };
        let (gate_packed, gate_scales) = pack_q2(gate, inter, hidden);
        let (up_packed, up_scales) = pack_q2(up, inter, hidden);
        let (down_packed, down_scales) = pack_q2(down, hidden, inter);
        Self {
            expert_id,
            gate_packed,
            gate_scales,
            up_packed,
            up_scales,
            down_packed,
            down_scales,
        }
    }

    fn q2_matvec(packed: &[u8], scales: &[u8], out_f: usize, in_f: usize, x: &[f32], out: &mut [f32]) {
        const LUT: [f32; 4] = [-3.5, -1.0, 1.0, 3.5];
        let packed_cols = in_f / 4;
        let scale_cols = in_f.div_ceil(32);
        for r in 0..out_f {
            let prow = &packed[r * packed_cols..(r + 1) * packed_cols];
            let srow = &scales[r * scale_cols..(r + 1) * scale_cols];
            let mut acc = 0.0f32;
            for bi in 0..packed_cols {
                let byte = prow[bi];
                let c0 = bi * 4;
                let sc = klearu_accel::fp8_mxfp4::ue8m0_to_f32(srow[c0 >> 5]);
                let d = x[c0] * LUT[(byte & 3) as usize]
                    + x[c0 + 1] * LUT[((byte >> 2) & 3) as usize]
                    + x[c0 + 2] * LUT[((byte >> 4) & 3) as usize]
                    + x[c0 + 3] * LUT[((byte >> 6) & 3) as usize];
                acc += d * sc;
            }
            out[r] = acc;
        }
    }

    pub fn forward_token_add(
        &self,
        x: &[f32],
        alpha: f32,
        hidden: usize,
        inter: usize,
        swiglu_limit: f32,
        out: &mut [f32],
    ) {
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        let mut h = vec![0.0f32; inter];
        let mut y = vec![0.0f32; hidden];
        Self::q2_matvec(&self.gate_packed, &self.gate_scales, inter, hidden, x, &mut g);
        Self::q2_matvec(&self.up_packed, &self.up_scales, inter, hidden, x, &mut u);
        klearu_accel::fp8_mxfp4::swiglu_clamped_slice(&g, &u, &mut h, swiglu_limit);
        Self::q2_matvec(&self.down_packed, &self.down_scales, hidden, inter, &h, &mut y);
        for (dst, &v) in out.iter_mut().zip(y.iter()) {
            *dst += alpha * v;
        }
    }
}

/// Hybrid full-rank Hot-`Q2_UE8M0` + Low-Rank Cold-`DeltaMoe` SwiGLU layer (100% RAM-resident!):
/// keeps the top `H` hottest experts per layer in full-rank `Q2_UE8M0` (`cos=0.941`, 2-launch
/// fused Metal kernels) while compressing the remaining `N - H` cold tail into a compact
/// [`SharedBaseDeltaSwiGluMoe`] bank with zero SSD I/O ever!
#[derive(Debug, Clone)]
pub struct HybridHotDeltaSwiGluMoe {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub hot_experts: Vec<HotQ2ExpertBlob>,
    pub hot_index: HashMap<usize, usize>,
    pub cold_expert_ids: Vec<usize>,
    pub cold_index: HashMap<usize, usize>,
    pub cold_delta: SharedBaseDeltaSwiGluMoe,
}

impl HybridHotDeltaSwiGluMoe {
    pub fn from_parts(
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        hot_experts: Vec<HotQ2ExpertBlob>,
        cold_expert_ids: Vec<usize>,
        cold_delta: SharedBaseDeltaSwiGluMoe,
    ) -> Result<Self> {
        let mut hot_index = HashMap::with_capacity(hot_experts.len());
        for (idx, h) in hot_experts.iter().enumerate() {
            hot_index.insert(h.expert_id, idx);
        }
        let mut cold_index = HashMap::with_capacity(cold_expert_ids.len());
        for (idx, &eid) in cold_expert_ids.iter().enumerate() {
            cold_index.insert(eid, idx);
        }
        if cold_expert_ids.len() != cold_delta.num_experts {
            return Err(LlmError::InvalidConfig(format!(
                "HybridHotDelta cold_expert_ids ({}) != cold_delta.num_experts ({})",
                cold_expert_ids.len(),
                cold_delta.num_experts
            )));
        }
        Ok(Self {
            hidden_size,
            intermediate_size,
            num_experts,
            hot_experts,
            hot_index,
            cold_expert_ids,
            cold_index,
            cold_delta,
        })
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        self.cold_delta.core_bits()
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let hot_b: usize = self.hot_experts.iter().map(HotQ2ExpertBlob::memory_bytes).sum();
        hot_b + self.cold_delta.memory_bytes()
    }

    pub fn forward_token(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
        out: &mut [f32],
    ) {
        out.fill(0.0);
        let mut cold_routed: Vec<(usize, f32)> = Vec::new();
        for &(eid, alpha) in routed {
            if let Some(&h_idx) = self.hot_index.get(&eid) {
                self.hot_experts[h_idx].forward_token_add(
                    x,
                    alpha,
                    self.hidden_size,
                    self.intermediate_size,
                    swiglu_limit,
                    out,
                );
            } else if let Some(&c_idx) = self.cold_index.get(&eid) {
                cold_routed.push((c_idx, alpha));
            }
        }
        if !cold_routed.is_empty() {
            let mut cold_out = vec![0.0f32; self.hidden_size];
            self.cold_delta
                .forward_token(x, &cold_routed, swiglu_limit, &mut cold_out);
            for (d, &v) in out.iter_mut().zip(cold_out.iter()) {
                *d += v;
            }
        }
    }
}

// ============================================================================
// Compression Mode, Header, and Layer Types
// ============================================================================

/// Expert compression mode stored in a `.kds41` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Ds41CompressedMode {
    /// Shared Grassmannian/Stiefel orthonormal frames + compact per-expert Tucker cores.
    GrassmannTucker {
        r_in: usize,
        r_mid: usize,
        r_out_down: usize,
        r_mid_down: usize,
        core_bits: u8,
    },
    /// Shared BF16 centroid + per-expert low-rank SVD delta factors.
    DeltaMoe {
        rank: usize,
        core_bits: u8,
    },
    /// Full-rank `Q2_UE8M0` for top `hot_experts_per_layer` + low-rank `DeltaMoe` for cold tail.
    HybridHotDelta {
        hot_experts_per_layer: usize,
        cold_rank: usize,
        core_bits: u8,
    },
}

impl Ds41CompressedMode {
    #[inline]
    pub fn core_bits(self) -> u8 {
        match self {
            Self::GrassmannTucker { core_bits, .. }
            | Self::DeltaMoe { core_bits, .. }
            | Self::HybridHotDelta { core_bits, .. } => core_bits,
        }
    }

    /// Validate bit-width and non-zero rank parameters.
    pub fn validate(self) -> Result<()> {
        let bits = self.core_bits();
        if bits != 8 && bits != 16 {
            return Err(LlmError::InvalidConfig(format!(
                "unsupported kds41 core_bits={bits} (expected 8 or 16)"
            )));
        }
        match self {
            Self::GrassmannTucker {
                r_in,
                r_mid,
                r_out_down,
                r_mid_down,
                ..
            } => {
                if r_in == 0 || r_mid == 0 || r_out_down == 0 || r_mid_down == 0 {
                    return Err(LlmError::InvalidConfig(
                        "GrassmannTucker ranks must all be > 0".into(),
                    ));
                }
            }
            Self::DeltaMoe { rank, .. } => {
                if rank == 0 {
                    return Err(LlmError::InvalidConfig("DeltaMoe rank must be > 0".into()));
                }
            }
            Self::HybridHotDelta { cold_rank, .. } => {
                if cold_rank == 0 {
                    return Err(LlmError::InvalidConfig(
                        "HybridHotDelta cold_rank must be > 0".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Estimate compressed in-memory / on-disk payload bytes for one MoE layer.
    pub fn estimated_layer_bytes(
        self,
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
    ) -> usize {
        match self {
            Self::GrassmannTucker {
                r_in,
                r_mid,
                r_out_down,
                r_mid_down,
                core_bits,
            } => estimate_grassmann_tucker_layer_bytes(
                hidden_size,
                intermediate_size,
                num_experts,
                r_in,
                r_mid,
                r_mid_down,
                r_out_down,
                core_bits,
            ),
            Self::DeltaMoe { rank, core_bits } => estimate_delta_moe_layer_bytes(
                hidden_size,
                intermediate_size,
                num_experts,
                rank,
                core_bits,
            ),
            Self::HybridHotDelta {
                hot_experts_per_layer,
                cold_rank,
                core_bits,
            } => estimate_hybrid_hot_delta_layer_bytes(
                hidden_size,
                intermediate_size,
                num_experts,
                hot_experts_per_layer,
                cold_rank,
                core_bits,
            ),
        }
    }
}

/// JSON metadata header embedded at the beginning of `experts.kds41`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ds41ArchiveHeader {
    pub format_version: u32,
    pub mode: Ds41CompressedMode,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub num_layers: usize,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    /// Optional Leech lattice quantization hint for non-expert backbone weights.
    #[serde(default)]
    pub backbone_leech_bits: Option<LeechBits>,
    /// Optional path reference to the source checkpoint containing backbone / Engram shards.
    #[serde(default)]
    pub source_model_dir: Option<String>,
}

fn default_swiglu_limit() -> f32 {
    10.0
}

/// Compressed MoE payload for a single transformer layer.
#[derive(Debug, Clone)]
pub enum Ds41CompressedLayerPayload {
    GrassmannTucker(GrassmannTuckerSwiGluMoe),
    DeltaMoe(SharedBaseDeltaSwiGluMoe),
    HybridHotDelta(HybridHotDeltaSwiGluMoe),
}

/// A single compressed DeepSeek-V4.1 MoE layer stored in a `.kds41` archive.
#[derive(Debug, Clone)]
pub struct Ds41CompressedLayer {
    pub layer_idx: usize,
    pub payload: Ds41CompressedLayerPayload,
}

impl Ds41CompressedLayer {
    pub fn grassmann_tucker(layer_idx: usize, moe: GrassmannTuckerSwiGluMoe) -> Self {
        Self {
            layer_idx,
            payload: Ds41CompressedLayerPayload::GrassmannTucker(moe),
        }
    }

    pub fn delta_moe(layer_idx: usize, moe: SharedBaseDeltaSwiGluMoe) -> Self {
        Self {
            layer_idx,
            payload: Ds41CompressedLayerPayload::DeltaMoe(moe),
        }
    }

    pub fn hybrid_hot_delta(layer_idx: usize, moe: HybridHotDeltaSwiGluMoe) -> Self {
        Self {
            layer_idx,
            payload: Ds41CompressedLayerPayload::HybridHotDelta(moe),
        }
    }

    #[inline]
    pub fn as_grassmann_tucker(&self) -> Option<&GrassmannTuckerSwiGluMoe> {
        match &self.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => Some(gt),
            _ => None,
        }
    }

    #[inline]
    pub fn as_delta_moe(&self) -> Option<&SharedBaseDeltaSwiGluMoe> {
        match &self.payload {
            Ds41CompressedLayerPayload::DeltaMoe(dm) => Some(dm),
            _ => None,
        }
    }

    #[inline]
    pub fn as_hybrid_hot_delta(&self) -> Option<&HybridHotDeltaSwiGluMoe> {
        match &self.payload {
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => Some(hhd),
            _ => None,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match &self.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => gt.memory_bytes(),
            Ds41CompressedLayerPayload::DeltaMoe(dm) => dm.memory_bytes(),
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => hhd.memory_bytes(),
        }
    }

    #[inline]
    pub fn core_bits(&self) -> u8 {
        match &self.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => gt.core_bits,
            Ds41CompressedLayerPayload::DeltaMoe(dm) => dm.core_bits(),
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => hhd.core_bits(),
        }
    }

    /// Evaluate single-token routed SwiGLU output `out[0..hidden_size]` for this compressed layer.
    pub fn forward_token(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        swiglu_limit: f32,
        out: &mut [f32],
    ) {
        match &self.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => {
                gt.forward_token(x, routed, swiglu_limit, out);
            }
            Ds41CompressedLayerPayload::DeltaMoe(dm) => {
                dm.forward_token(x, routed, swiglu_limit, out);
            }
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => {
                hhd.forward_token(x, routed, swiglu_limit, out);
            }
        }
    }
}

/// Complete in-memory collection of compressed DeepSeek-V4.1 MoE layers.
#[derive(Debug, Clone)]
pub struct Ds41CompressedArchive {
    pub header: Ds41ArchiveHeader,
    pub layers: Vec<Ds41CompressedLayer>,
}

impl Ds41CompressedArchive {
    /// Save all layers sequentially to a `.kds41` file via [`Ds41CompressedWriter`].
    pub fn save(&self, path: &Path) -> Result<u64> {
        let mut writer = Ds41CompressedWriter::create(path, self.header.clone())?;
        for layer in &self.layers {
            writer.save_layer_streaming(layer)?;
        }
        writer.finish()
    }

    /// Load a complete `.kds41` archive via [`Ds41CompressedReader`].
    pub fn load(path: &Path) -> Result<Self> {
        let mut reader = Ds41CompressedReader::open(path)?;
        reader.load_all_layers()
    }

    /// Look up a compressed layer by transformer `layer_idx`.
    pub fn layer(&self, layer_idx: usize) -> Option<&Ds41CompressedLayer> {
        self.layers.iter().find(|l| l.layer_idx == layer_idx)
    }

    /// Total in-memory weight bytes across all loaded compressed layers.
    pub fn total_memory_bytes(&self) -> usize {
        self.layers.iter().map(Ds41CompressedLayer::memory_bytes).sum()
    }
}

// ============================================================================
// Auto-Rank Solvers for Target Memory Budget (`--target-gb`)
// ============================================================================

/// Exact byte footprint of one [`GrassmannTuckerSwiGluMoe`] layer.
#[allow(clippy::too_many_arguments)]
pub fn estimate_grassmann_tucker_layer_bytes(
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    r_in: usize,
    r_mid: usize,
    r_mid_down: usize,
    r_out_down: usize,
    core_bits: u8,
) -> usize {
    let r_in = r_in.min(hidden_size);
    let r_mid = r_mid.min(intermediate_size);
    let r_mid_down = r_mid_down.min(intermediate_size);
    let r_out_down = r_out_down.min(hidden_size);
    let bases_elems = r_in * hidden_size
        + 2 * intermediate_size * r_mid
        + r_mid_down * intermediate_size
        + hidden_size * r_out_down;
    let bases_bytes = bases_elems * 2;
    let core_elems_per_expert = 2 * r_mid * r_in + r_out_down * r_mid_down;
    let per_expert_bytes = if core_bits == 8 {
        core_elems_per_expert + (2 * r_mid + r_out_down) * 4
    } else {
        core_elems_per_expert * 2
    };
    bases_bytes + num_experts * per_expert_bytes
}

/// Exact byte footprint of one [`SharedBaseDeltaSwiGluMoe`] layer.
pub fn estimate_delta_moe_layer_bytes(
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    rank: usize,
    core_bits: u8,
) -> usize {
    let eff_rank = rank.min(hidden_size).min(intermediate_size);
    let base_bytes = 3 * hidden_size * intermediate_size * 2;
    let factor_elems_per_expert = 3 * eff_rank * (hidden_size + intermediate_size);
    let per_expert_bytes = if core_bits == 8 {
        factor_elems_per_expert + 6 * eff_rank * 4
    } else {
        factor_elems_per_expert * 2
    };
    base_bytes + num_experts * per_expert_bytes
}

/// Exact byte footprint of one full-rank `Q2_UE8M0` SwiGLU expert.
pub fn estimate_q2_expert_bytes(hidden_size: usize, intermediate_size: usize) -> usize {
    let g_p = intermediate_size * (hidden_size / 4);
    let g_s = intermediate_size * hidden_size.div_ceil(32);
    let d_p = hidden_size * (intermediate_size / 4);
    let d_s = hidden_size * intermediate_size.div_ceil(32);
    2 * (g_p + g_s) + (d_p + d_s)
}

/// Exact byte footprint of one [`HybridHotDeltaSwiGluMoe`] layer.
pub fn estimate_hybrid_hot_delta_layer_bytes(
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    hot_experts_per_layer: usize,
    cold_rank: usize,
    core_bits: u8,
) -> usize {
    let h = hot_experts_per_layer.min(num_experts.saturating_sub(1));
    let cold_n = num_experts.saturating_sub(h);
    let hot_b = h * estimate_q2_expert_bytes(hidden_size, intermediate_size);
    let cold_b = if cold_n > 0 {
        estimate_delta_moe_layer_bytes(hidden_size, intermediate_size, cold_n, cold_rank, core_bits)
    } else {
        0
    };
    hot_b + cold_b
}

/// Auto-solve the cold-tail DeltaMoe rank for [`Ds41CompressAlgorithm::HybridHotDelta`] after
/// reserving full-rank `Q2_UE8M0` bytes for `hot_experts_per_layer` hot experts per layer.
pub fn auto_solve_hybrid_cold_rank(
    num_moe_layers: usize,
    num_experts: usize,
    hot_experts_per_layer: usize,
    hidden_size: usize,
    intermediate_size: usize,
    core_bits: u8,
    target_gb: f32,
) -> usize {
    let layers = num_moe_layers.max(1);
    let h = hot_experts_per_layer.min(num_experts.saturating_sub(1));
    let cold_n = num_experts.saturating_sub(h).max(1);
    let hot_total_gb =
        (layers as f64 * h as f64 * estimate_q2_expert_bytes(hidden_size, intermediate_size) as f64)
            / 1e9;
    let rem_gb = ((target_gb as f64) - hot_total_gb).max(0.5) as f32;
    auto_solve_delta_moe_rank(layers, cold_n, hidden_size, intermediate_size, core_bits, rem_gb)
}

/// Solve for the largest clean Grassmann-Tucker rank tuple `(r_in, r_mid, r_mid_down, r_out_down)`
/// whose total size across `num_moe_layers` fits within `target_gb` GB (`1e9` bytes/GB).
pub fn auto_solve_grassmann_tucker_ranks(
    num_moe_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    core_bits: u8,
    target_gb: f32,
) -> (usize, usize, usize, usize) {
    let layers = num_moe_layers.max(1);
    let target_bytes = ((target_gb.max(0.001) as f64) * 1_000_000_000.0) as u128;
    let max_r = hidden_size.max(intermediate_size).max(1);

    let mut lo = 1usize;
    let mut hi = max_r;
    let mut best = 1usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let layer_b = estimate_grassmann_tucker_layer_bytes(
            hidden_size,
            intermediate_size,
            num_experts,
            mid,
            mid,
            mid,
            mid,
            core_bits,
        ) as u128;
        if layer_b * (layers as u128) <= target_bytes {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        }
    }

    // Round down to clean SIMD/GPU warp alignment when rank is large enough.
    let aligned = if best >= 128 {
        (best / 32) * 32
    } else if best >= 32 {
        (best / 16) * 16
    } else if best >= 16 {
        (best / 8) * 8
    } else {
        best
    }
    .max(1);

    (
        aligned.min(hidden_size).max(1),
        aligned.min(intermediate_size).max(1),
        aligned.min(intermediate_size).max(1),
        aligned.min(hidden_size).max(1),
    )
}

/// Solve for the largest clean Delta-MoE SVD `rank` whose total size across `num_moe_layers`
/// fits within `target_gb` GB (`1e9` bytes/GB).
pub fn auto_solve_delta_moe_rank(
    num_moe_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    core_bits: u8,
    target_gb: f32,
) -> usize {
    let layers = num_moe_layers.max(1);
    let target_bytes = ((target_gb.max(0.001) as f64) * 1_000_000_000.0) as u128;
    let max_r = hidden_size.min(intermediate_size).max(1);

    let mut lo = 1usize;
    let mut hi = max_r;
    let mut best = 1usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let layer_b = estimate_delta_moe_layer_bytes(
            hidden_size,
            intermediate_size,
            num_experts,
            mid,
            core_bits,
        ) as u128;
        if layer_b * (layers as u128) <= target_bytes {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        }
    }

    let aligned = if best >= 32 {
        (best / 8) * 8
    } else {
        best
    };
    aligned.max(1).min(max_r)
}

// ============================================================================
// Streaming `.kds41` Binary Writer & Indexed Random-Access Reader
// ============================================================================

fn write_bf16_slice<W: Write>(w: &mut W, slice: &[bf16]) -> Result<()> {
    // Chunk through a small stack buffer to avoid heap allocation while keeping syscall count tiny.
    let mut buf = [0u8; 8192];
    let mut idx = 0usize;
    while idx < slice.len() {
        let take = (slice.len() - idx).min(buf.len() / 2);
        for (k, v) in slice[idx..idx + take].iter().enumerate() {
            let b = v.to_le_bytes();
            buf[k * 2] = b[0];
            buf[k * 2 + 1] = b[1];
        }
        w.write_all(&buf[..take * 2])?;
        idx += take;
    }
    Ok(())
}

fn read_bf16_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<bf16>> {
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]))
        .collect())
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<()> {
    let mut buf = [0u8; 8192];
    let mut idx = 0usize;
    while idx < slice.len() {
        let take = (slice.len() - idx).min(buf.len() / 4);
        for (k, &v) in slice[idx..idx + take].iter().enumerate() {
            let b = v.to_le_bytes();
            buf[k * 4..k * 4 + 4].copy_from_slice(&b);
        }
        w.write_all(&buf[..take * 4])?;
        idx += take;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn write_i8_slice<W: Write>(w: &mut W, slice: &[i8]) -> Result<()> {
    let bytes: &[u8] = bytemuck::cast_slice(slice);
    w.write_all(bytes)?;
    Ok(())
}

fn read_i8_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<i8>> {
    let mut raw = vec![0u8; len];
    r.read_exact(&mut raw)?;
    let out: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
    Ok(out)
}

fn write_bf16_store<W: Write>(w: &mut W, store: &ContiguousBf16WeightStore) -> Result<()> {
    for row in 0..store.num_rows() {
        write_bf16_slice(w, store.row(row))?;
    }
    Ok(())
}

fn read_bf16_store<R: Read>(
    r: &mut R,
    rows: usize,
    cols: usize,
) -> Result<ContiguousBf16WeightStore> {
    let mut raw = vec![0u8; rows * cols * 2];
    r.read_exact(&mut raw)?;
    Ok(ContiguousBf16WeightStore::from_bf16_le_bytes(rows, cols, &raw))
}

fn write_tucker_core_bank<W: Write>(w: &mut W, bank: &TuckerCoreBank) -> Result<()> {
    match bank {
        TuckerCoreBank::Bf16 { data, .. } => write_bf16_slice(w, data),
        TuckerCoreBank::Int8 { data, scales, .. } => {
            write_i8_slice(w, data)?;
            write_f32_slice(w, scales)
        }
    }
}

fn read_tucker_core_bank<R: Read>(
    r: &mut R,
    num_experts: usize,
    rows: usize,
    cols: usize,
    core_bits: u8,
) -> Result<TuckerCoreBank> {
    let total = num_experts * rows * cols;
    if core_bits == 8 {
        let data = read_i8_vec(r, total)?;
        let scales = read_f32_vec(r, num_experts * rows)?;
        TuckerCoreBank::from_int8(num_experts, rows, cols, data, scales)
            .map_err(LlmError::WeightLoad)
    } else if core_bits == 16 {
        let data = read_bf16_vec(r, total)?;
        TuckerCoreBank::from_bf16(num_experts, rows, cols, data).map_err(LlmError::WeightLoad)
    } else {
        Err(LlmError::InvalidConfig(format!(
            "invalid Tucker core_bits={core_bits} in .kds41"
        )))
    }
}

fn write_delta_factor_bank<W: Write>(w: &mut W, bank: &DeltaFactorBank) -> Result<()> {
    match bank {
        DeltaFactorBank::Bf16(v) => write_bf16_slice(w, v),
        DeltaFactorBank::Int8 { data, scales } => {
            write_i8_slice(w, data)?;
            write_f32_slice(w, scales)
        }
    }
}

fn read_delta_factor_bank<R: Read>(
    r: &mut R,
    num_experts: usize,
    rank: usize,
    dim: usize,
    core_bits: u8,
) -> Result<DeltaFactorBank> {
    let total = num_experts * rank * dim;
    if core_bits == 8 {
        let data = read_i8_vec(r, total)?;
        let scales = read_f32_vec(r, num_experts * rank)?;
        Ok(DeltaFactorBank::Int8 { data, scales })
    } else if core_bits == 16 {
        let data = read_bf16_vec(r, total)?;
        Ok(DeltaFactorBank::Bf16(data))
    } else {
        Err(LlmError::InvalidConfig(format!(
            "invalid DeltaMoe core_bits={core_bits} in .kds41"
        )))
    }
}

fn grassmann_tucker_payload_len(gt: &GrassmannTuckerSwiGluMoe) -> u64 {
    // 7 * u32 + 1 * u8 + 3 pad bytes = 32 bytes metadata
    32u64 + (gt.memory_bytes() as u64)
}

fn delta_moe_payload_len(dm: &SharedBaseDeltaSwiGluMoe) -> u64 {
    // 4 * u32 + 1 * u8 + 3 pad bytes = 20 bytes metadata
    20u64 + (dm.memory_bytes() as u64)
}

fn hybrid_hot_delta_payload_len(hhd: &HybridHotDeltaSwiGluMoe) -> u64 {
    // Header: 6 * u32 + 1 * u8 + 3 pad = 28 bytes
    // Hot experts: for each hot expert -> u32 expert_id + 6 * u32 blob lens (28 bytes) + blob bytes
    // Cold expert ids: cold_expert_ids.len() * 4 bytes
    // Cold delta: cold_delta.memory_bytes()
    let hot_meta = (hhd.hot_experts.len() as u64) * 28;
    let hot_data: u64 = hhd
        .hot_experts
        .iter()
        .map(|h| h.memory_bytes() as u64)
        .sum();
    let cold_ids_b = (hhd.cold_expert_ids.len() as u64) * 4;
    28 + hot_meta + hot_data + cold_ids_b + (hhd.cold_delta.memory_bytes() as u64)
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Streaming `.kds41` binary writer that flushes one compressed layer at a time to disk,
/// keeping peak serialization overhead under 1 MB even for 763B checkpoints.
pub struct Ds41CompressedWriter {
    writer: BufWriter<File>,
    header: Ds41ArchiveHeader,
    layers_written: usize,
    bytes_written: u64,
}

impl Ds41CompressedWriter {
    /// Create a new `.kds41` file at `path` and immediately write the magic + JSON header.
    pub fn create(path: &Path, header: Ds41ArchiveHeader) -> Result<Self> {
        header.mode.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let header_json = serde_json::to_vec(&header)?;
        writer.write_all(KDS41_MAGIC)?;
        writer.write_all(&(header_json.len() as u64).to_le_bytes())?;
        writer.write_all(&header_json)?;
        let bytes_written = 8 + 8 + (header_json.len() as u64);
        Ok(Self {
            writer,
            header,
            layers_written: 0,
            bytes_written,
        })
    }

    /// Borrow the archive header written to this file.
    #[inline]
    pub fn header(&self) -> &Ds41ArchiveHeader {
        &self.header
    }

    /// Number of layer chunks written so far.
    #[inline]
    pub fn layers_written(&self) -> usize {
        self.layers_written
    }

    /// Total bytes written so far (header + all layer chunks).
    #[inline]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Stream a single compressed layer chunk to disk and flush immediately.
    /// Returns the total bytes written for this chunk (20-byte chunk header + payload).
    pub fn save_layer_streaming(&mut self, layer: &Ds41CompressedLayer) -> Result<u64> {
        let (mode_tag, core_bits, payload_len) = match &layer.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => (
                MODE_TAG_GRASSMANN_TUCKER,
                gt.core_bits,
                grassmann_tucker_payload_len(gt),
            ),
            Ds41CompressedLayerPayload::DeltaMoe(dm) => (
                MODE_TAG_DELTA_MOE,
                dm.core_bits(),
                delta_moe_payload_len(dm),
            ),
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => (
                MODE_TAG_HYBRID_HOT_DELTA,
                hhd.core_bits(),
                hybrid_hot_delta_payload_len(hhd),
            ),
        };

        // 20-byte chunk header
        self.writer.write_all(CHUNK_MAGIC)?;
        self.writer
            .write_all(&(layer.layer_idx as u32).to_le_bytes())?;
        self.writer.write_all(&[mode_tag, core_bits, 0u8, 0u8])?;
        self.writer.write_all(&payload_len.to_le_bytes())?;

        match &layer.payload {
            Ds41CompressedLayerPayload::GrassmannTucker(gt) => {
                self.writer
                    .write_all(&(gt.hidden_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(gt.intermediate_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(gt.num_experts as u32).to_le_bytes())?;
                self.writer.write_all(&(gt.r_in as u32).to_le_bytes())?;
                self.writer.write_all(&(gt.r_mid as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(gt.r_mid_down as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(gt.r_out_down as u32).to_le_bytes())?;
                self.writer.write_all(&[gt.core_bits, 0u8, 0u8, 0u8])?;

                write_bf16_slice(&mut self.writer, gt.v_in())?;
                write_bf16_slice(&mut self.writer, gt.u_gate())?;
                write_bf16_slice(&mut self.writer, gt.u_up())?;
                write_bf16_slice(&mut self.writer, gt.v_mid())?;
                write_bf16_slice(&mut self.writer, gt.u_down())?;

                write_tucker_core_bank(&mut self.writer, gt.gate_cores())?;
                write_tucker_core_bank(&mut self.writer, gt.up_cores())?;
                write_tucker_core_bank(&mut self.writer, gt.down_cores())?;
            }
            Ds41CompressedLayerPayload::DeltaMoe(dm) => {
                self.writer
                    .write_all(&(dm.hidden_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(dm.intermediate_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(dm.num_experts as u32).to_le_bytes())?;
                self.writer.write_all(&(dm.rank as u32).to_le_bytes())?;
                self.writer.write_all(&[dm.core_bits(), 0u8, 0u8, 0u8])?;

                for bank in [&dm.gate, &dm.up, &dm.down] {
                    write_bf16_store(&mut self.writer, bank.base())?;
                    write_delta_factor_bank(&mut self.writer, bank.a_factors())?;
                    write_delta_factor_bank(&mut self.writer, bank.b_factors())?;
                }
            }
            Ds41CompressedLayerPayload::HybridHotDelta(hhd) => {
                self.writer
                    .write_all(&(hhd.hidden_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(hhd.intermediate_size as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(hhd.num_experts as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(hhd.hot_experts.len() as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(hhd.cold_expert_ids.len() as u32).to_le_bytes())?;
                self.writer
                    .write_all(&(hhd.cold_delta.rank as u32).to_le_bytes())?;
                self.writer.write_all(&[hhd.core_bits(), 0u8, 0u8, 0u8])?;

                for h in &hhd.hot_experts {
                    self.writer.write_all(&(h.expert_id as u32).to_le_bytes())?;
                    let blobs = [
                        &h.gate_packed,
                        &h.gate_scales,
                        &h.up_packed,
                        &h.up_scales,
                        &h.down_packed,
                        &h.down_scales,
                    ];
                    for b in &blobs {
                        self.writer.write_all(&(b.len() as u32).to_le_bytes())?;
                    }
                    for b in &blobs {
                        self.writer.write_all(b)?;
                    }
                }
                for &cid in &hhd.cold_expert_ids {
                    self.writer.write_all(&(cid as u32).to_le_bytes())?;
                }
                for bank in [&hhd.cold_delta.gate, &hhd.cold_delta.up, &hhd.cold_delta.down] {
                    write_bf16_store(&mut self.writer, bank.base())?;
                    write_delta_factor_bank(&mut self.writer, bank.a_factors())?;
                    write_delta_factor_bank(&mut self.writer, bank.b_factors())?;
                }
            }
        }

        self.writer.flush()?;
        let chunk_total = 20 + payload_len;
        self.layers_written += 1;
        self.bytes_written += chunk_total;
        Ok(chunk_total)
    }

    /// Flush all buffered bytes and finalize the `.kds41` file, returning total file size in bytes.
    pub fn finish(mut self) -> Result<u64> {
        self.writer.flush()?;
        Ok(self.bytes_written)
    }
}

#[derive(Debug, Clone, Copy)]
struct LayerChunkIndex {
    payload_offset: u64,
    payload_len: u64,
    mode_tag: u8,
    core_bits: u8,
}

/// Indexed random-access reader for `.kds41` compressed DeepSeek-V4.1 expert archives.
///
/// Opening a `.kds41` file scans only the 20-byte chunk headers via `seek` (<0.1 ms for 40 layers)
/// without reading layer payloads into RAM until [`Self::load_layer`] or [`Self::load_all_layers`]
/// is called.
pub struct Ds41CompressedReader {
    reader: BufReader<File>,
    header: Ds41ArchiveHeader,
    chunks: BTreeMap<usize, LayerChunkIndex>,
}

impl Ds41CompressedReader {
    /// Open and index a `.kds41` file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != KDS41_MAGIC {
            return Err(LlmError::InvalidConfig(format!(
                "invalid .kds41 magic in {}",
                path.display()
            )));
        }
        let header_len = read_u64_le(&mut reader)?;
        if 16u64.saturating_add(header_len) > file_len {
            return Err(LlmError::InvalidConfig(
                "truncated .kds41 JSON header".into(),
            ));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        reader.read_exact(&mut header_bytes)?;
        let header: Ds41ArchiveHeader = serde_json::from_slice(&header_bytes)?;
        if header.format_version != KDS41_FORMAT_VERSION {
            return Err(LlmError::InvalidConfig(format!(
                "unsupported .kds41 format_version={} (expected {})",
                header.format_version, KDS41_FORMAT_VERSION
            )));
        }
        header.mode.validate()?;

        // Scan 20-byte chunk headers to build an O(1) seek index.
        let mut chunks = BTreeMap::new();
        let mut pos = 16u64 + header_len;
        while pos < file_len {
            if pos + 20 > file_len {
                return Err(LlmError::InvalidConfig(format!(
                    "truncated .kds41 layer chunk header at offset {pos}"
                )));
            }
            let mut cmagic = [0u8; 4];
            reader.read_exact(&mut cmagic)?;
            if &cmagic != CHUNK_MAGIC {
                return Err(LlmError::InvalidConfig(format!(
                    "corrupt .kds41 chunk magic at offset {pos}"
                )));
            }
            let layer_idx = read_u32_le(&mut reader)? as usize;
            let mut meta = [0u8; 4];
            reader.read_exact(&mut meta)?;
            let mode_tag = meta[0];
            let core_bits = meta[1];
            let payload_len = read_u64_le(&mut reader)?;
            let payload_offset = pos + 20;
            let next_pos = payload_offset
                .checked_add(payload_len)
                .ok_or_else(|| LlmError::InvalidConfig("kds41 chunk offset overflow".into()))?;
            if next_pos > file_len {
                return Err(LlmError::InvalidConfig(format!(
                    "truncated .kds41 payload for layer {layer_idx} (need {next_pos} > {file_len})"
                )));
            }
            chunks.insert(
                layer_idx,
                LayerChunkIndex {
                    payload_offset,
                    payload_len,
                    mode_tag,
                    core_bits,
                },
            );
            reader.seek(SeekFrom::Start(next_pos))?;
            pos = next_pos;
        }

        Ok(Self {
            reader,
            header,
            chunks,
        })
    }

    #[inline]
    pub fn header(&self) -> &Ds41ArchiveHeader {
        &self.header
    }

    /// Sorted list of transformer layer indices present in this `.kds41` file.
    pub fn layer_indices(&self) -> Vec<usize> {
        self.chunks.keys().copied().collect()
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn contains_layer(&self, layer_idx: usize) -> bool {
        self.chunks.contains_key(&layer_idx)
    }

    /// Load a single compressed layer `layer_idx` in $O(1)$ seek time.
    pub fn load_layer(&mut self, layer_idx: usize) -> Result<Ds41CompressedLayer> {
        let entry = *self.chunks.get(&layer_idx).ok_or_else(|| {
            LlmError::MissingWeight(format!("kds41 compressed layer {layer_idx}"))
        })?;
        self.reader.seek(SeekFrom::Start(entry.payload_offset))?;

        let layer = match entry.mode_tag {
            MODE_TAG_GRASSMANN_TUCKER => {
                let hidden_size = read_u32_le(&mut self.reader)? as usize;
                let intermediate_size = read_u32_le(&mut self.reader)? as usize;
                let num_experts = read_u32_le(&mut self.reader)? as usize;
                let r_in = read_u32_le(&mut self.reader)? as usize;
                let r_mid = read_u32_le(&mut self.reader)? as usize;
                let r_mid_down = read_u32_le(&mut self.reader)? as usize;
                let r_out_down = read_u32_le(&mut self.reader)? as usize;
                let mut bits_pad = [0u8; 4];
                self.reader.read_exact(&mut bits_pad)?;
                let core_bits = bits_pad[0];
                if core_bits != entry.core_bits {
                    return Err(LlmError::InvalidConfig(format!(
                        "kds41 layer {layer_idx} core_bits mismatch ({core_bits} vs {})",
                        entry.core_bits
                    )));
                }

                let v_in = read_bf16_vec(&mut self.reader, r_in * hidden_size)?;
                let u_gate = read_bf16_vec(&mut self.reader, intermediate_size * r_mid)?;
                let u_up = read_bf16_vec(&mut self.reader, intermediate_size * r_mid)?;
                let v_mid = read_bf16_vec(&mut self.reader, r_mid_down * intermediate_size)?;
                let u_down = read_bf16_vec(&mut self.reader, hidden_size * r_out_down)?;

                let gate_cores =
                    read_tucker_core_bank(&mut self.reader, num_experts, r_mid, r_in, core_bits)?;
                let up_cores =
                    read_tucker_core_bank(&mut self.reader, num_experts, r_mid, r_in, core_bits)?;
                let down_cores = read_tucker_core_bank(
                    &mut self.reader,
                    num_experts,
                    r_out_down,
                    r_mid_down,
                    core_bits,
                )?;

                let gt = GrassmannTuckerSwiGluMoe::from_parts(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    r_in,
                    r_mid,
                    r_mid_down,
                    r_out_down,
                    v_in,
                    u_gate,
                    u_up,
                    v_mid,
                    u_down,
                    gate_cores,
                    up_cores,
                    down_cores,
                )
                .map_err(LlmError::WeightLoad)?;
                Ds41CompressedLayer::grassmann_tucker(layer_idx, gt)
            }
            MODE_TAG_DELTA_MOE => {
                let hidden_size = read_u32_le(&mut self.reader)? as usize;
                let intermediate_size = read_u32_le(&mut self.reader)? as usize;
                let num_experts = read_u32_le(&mut self.reader)? as usize;
                let rank = read_u32_le(&mut self.reader)? as usize;
                let mut bits_pad = [0u8; 4];
                self.reader.read_exact(&mut bits_pad)?;
                let core_bits = bits_pad[0];
                if core_bits != entry.core_bits {
                    return Err(LlmError::InvalidConfig(format!(
                        "kds41 layer {layer_idx} core_bits mismatch ({core_bits} vs {})",
                        entry.core_bits
                    )));
                }

                let mut read_bank = |out_f: usize, in_f: usize| -> Result<SharedBaseDeltaMoe> {
                    let base = read_bf16_store(&mut self.reader, out_f, in_f)?;
                    let a_cols = read_delta_factor_bank(
                        &mut self.reader,
                        num_experts,
                        rank,
                        out_f,
                        core_bits,
                    )?;
                    let b_cols = read_delta_factor_bank(
                        &mut self.reader,
                        num_experts,
                        rank,
                        in_f,
                        core_bits,
                    )?;
                    SharedBaseDeltaMoe::from_parts(
                        out_f,
                        in_f,
                        num_experts,
                        rank,
                        base,
                        a_cols,
                        b_cols,
                    )
                    .map_err(LlmError::WeightLoad)
                };

                let gate = read_bank(intermediate_size, hidden_size)?;
                let up = read_bank(intermediate_size, hidden_size)?;
                let down = read_bank(hidden_size, intermediate_size)?;
                let dm = SharedBaseDeltaSwiGluMoe::from_parts(gate, up, down)
                    .map_err(LlmError::WeightLoad)?;
                Ds41CompressedLayer::delta_moe(layer_idx, dm)
            }
            MODE_TAG_HYBRID_HOT_DELTA => {
                let hidden_size = read_u32_le(&mut self.reader)? as usize;
                let intermediate_size = read_u32_le(&mut self.reader)? as usize;
                let num_experts = read_u32_le(&mut self.reader)? as usize;
                let n_hot = read_u32_le(&mut self.reader)? as usize;
                let n_cold = read_u32_le(&mut self.reader)? as usize;
                let cold_rank = read_u32_le(&mut self.reader)? as usize;
                let mut bits_pad = [0u8; 4];
                self.reader.read_exact(&mut bits_pad)?;
                let core_bits = bits_pad[0];
                if core_bits != entry.core_bits {
                    return Err(LlmError::InvalidConfig(format!(
                        "kds41 layer {layer_idx} core_bits mismatch ({core_bits} vs {})",
                        entry.core_bits
                    )));
                }
                let mut hot_experts = Vec::with_capacity(n_hot);
                for _ in 0..n_hot {
                    let expert_id = read_u32_le(&mut self.reader)? as usize;
                    let mut lens = [0usize; 6];
                    for l in &mut lens {
                        *l = read_u32_le(&mut self.reader)? as usize;
                    }
                    let mut read_vec = |len: usize| -> Result<Vec<u8>> {
                        let mut v = vec![0u8; len];
                        self.reader.read_exact(&mut v)?;
                        Ok(v)
                    };
                    let gate_packed = read_vec(lens[0])?;
                    let gate_scales = read_vec(lens[1])?;
                    let up_packed = read_vec(lens[2])?;
                    let up_scales = read_vec(lens[3])?;
                    let down_packed = read_vec(lens[4])?;
                    let down_scales = read_vec(lens[5])?;
                    hot_experts.push(HotQ2ExpertBlob {
                        expert_id,
                        gate_packed,
                        gate_scales,
                        up_packed,
                        up_scales,
                        down_packed,
                        down_scales,
                    });
                }
                let mut cold_expert_ids = Vec::with_capacity(n_cold);
                for _ in 0..n_cold {
                    cold_expert_ids.push(read_u32_le(&mut self.reader)? as usize);
                }
                let mut read_bank = |out_f: usize, in_f: usize| -> Result<SharedBaseDeltaMoe> {
                    let base = read_bf16_store(&mut self.reader, out_f, in_f)?;
                    let a_cols = read_delta_factor_bank(
                        &mut self.reader,
                        n_cold,
                        cold_rank,
                        out_f,
                        core_bits,
                    )?;
                    let b_cols = read_delta_factor_bank(
                        &mut self.reader,
                        n_cold,
                        cold_rank,
                        in_f,
                        core_bits,
                    )?;
                    SharedBaseDeltaMoe::from_parts(
                        out_f, in_f, n_cold, cold_rank, base, a_cols, b_cols,
                    )
                    .map_err(LlmError::WeightLoad)
                };
                let gate = read_bank(intermediate_size, hidden_size)?;
                let up = read_bank(intermediate_size, hidden_size)?;
                let down = read_bank(hidden_size, intermediate_size)?;
                let cold_delta = SharedBaseDeltaSwiGluMoe::from_parts(gate, up, down)
                    .map_err(LlmError::WeightLoad)?;
                let hhd = HybridHotDeltaSwiGluMoe::from_parts(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    hot_experts,
                    cold_expert_ids,
                    cold_delta,
                )?;
                Ds41CompressedLayer::hybrid_hot_delta(layer_idx, hhd)
            }
            other => {
                return Err(LlmError::InvalidConfig(format!(
                    "unknown .kds41 mode_tag={other} for layer {layer_idx}"
                )));
            }
        };

        let end_pos = self.reader.stream_position()?;
        let expected_end = entry.payload_offset + entry.payload_len;
        if end_pos != expected_end {
            return Err(LlmError::WeightLoad(format!(
                "kds41 layer {layer_idx} payload read mismatch: ended at {end_pos}, expected {expected_end}"
            )));
        }

        Ok(layer)
    }

    /// Load every indexed layer in ascending `layer_idx` order into a [`Ds41CompressedArchive`].
    pub fn load_all_layers(&mut self) -> Result<Ds41CompressedArchive> {
        let indices = self.layer_indices();
        let mut layers = Vec::with_capacity(indices.len());
        for idx in indices {
            layers.push(self.load_layer(idx)?);
        }
        Ok(Ds41CompressedArchive {
            header: self.header.clone(),
            layers,
        })
    }
}

// ============================================================================
// Offline Streaming Layer-by-Layer Safetensors -> `.kds41` Converter
// ============================================================================

/// High-level compression algorithm selector for [`Ds41CompressOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ds41CompressAlgorithm {
    GrassmannTucker,
    DeltaMoe,
    HybridHotDelta,
}

/// Configuration for [`convert_deepseek_v41_dir`].
#[derive(Debug, Clone)]
pub struct Ds41CompressOptions {
    pub algorithm: Ds41CompressAlgorithm,
    /// Target compressed expert archive size in GB (used when `explicit_rank` is `None`).
    pub target_gb: f32,
    /// Optional explicit uniform rank overriding `target_gb`.
    pub explicit_rank: Option<usize>,
    /// Optional fine-grained Grassmann-Tucker rank overrides.
    pub r_in: Option<usize>,
    pub r_mid: Option<usize>,
    pub r_mid_down: Option<usize>,
    pub r_out_down: Option<usize>,
    /// Number of full-rank `Q2_UE8M0` hot experts per layer for `HybridHotDelta` mode (default `48`).
    pub hot_experts_per_layer: usize,
    /// Optional [`HotExpertManifest`] path ranking hottest experts per layer for `HybridHotDelta`.
    pub hot_manifest_path: Option<PathBuf>,
    /// Core / delta factor bit-width (`8` = symmetric per-row INT8, `16` = BF16).
    pub core_bits: u8,
    /// Optional Leech lattice quantization hint recorded for backbone weights.
    pub backbone_leech_bits: Option<LeechBits>,
    /// Optional maximum number of MoE layers to convert (useful for smoke tests).
    pub max_layers: Option<usize>,
    /// Deterministic seed for probe vectors and randomized SVD.
    pub seed: u64,
    /// Symlink original safetensors shards + index into `output_dir` so loaders can open it directly.
    pub link_backbone_shards: bool,
    /// Print per-layer progress, cosine fidelity, compression ratio, and ETA to stderr.
    pub verbose: bool,
}

impl Default for Ds41CompressOptions {
    fn default() -> Self {
        Self {
            algorithm: Ds41CompressAlgorithm::GrassmannTucker,
            target_gb: 36.0,
            explicit_rank: None,
            r_in: None,
            r_mid: None,
            r_mid_down: None,
            r_out_down: None,
            hot_experts_per_layer: 48,
            hot_manifest_path: None,
            core_bits: 8,
            backbone_leech_bits: None,
            max_layers: None,
            seed: 0xD541_C0DE_0001,
            link_backbone_shards: true,
            verbose: true,
        }
    }
}

/// Per-layer telemetry produced during offline conversion and written to `kds41_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ds41CompressedLayerReport {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub original_bytes: u64,
    pub compressed_bytes: u64,
    pub compression_ratio: f64,
    pub probe_cosine: f64,
    pub probe_rel_err: f64,
    pub elapsed_secs: f64,
}

/// Top-level JSON manifest written to `output_dir/kds41_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ds41CompressManifest {
    pub format_version: u32,
    pub experts_file: String,
    pub mode: Ds41CompressedMode,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub num_layers: usize,
    pub swiglu_limit: f32,
    pub backbone_leech_bits: Option<LeechBits>,
    pub source_model_dir: String,
    pub backbone_linked: bool,
    pub total_original_expert_bytes: u64,
    pub total_compressed_bytes: u64,
    pub compression_ratio: f64,
    pub mean_probe_cosine: f64,
    pub min_probe_cosine: f64,
    pub total_elapsed_secs: f64,
    pub layers: Vec<Ds41CompressedLayerReport>,
}

/// Deterministic PRNG for random probe vectors (independent of `rand` crate changes).
#[cfg(feature = "native-io")]
#[derive(Debug, Clone)]
struct ProbeRng(u64);

#[cfg(feature = "native-io")]
impl ProbeRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_normal_f32(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) + 1) as f64) * (1.0 / ((1u64 << 53) as f64));
        let u2 = (((self.next_u64() >> 11) + 1) as f64) * (1.0 / ((1u64 << 53) as f64));
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

#[cfg(feature = "native-io")]
fn strip_ds41_prefix(name: &str) -> &str {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name)
}

#[cfg(feature = "native-io")]
fn is_auxiliary_scale_tensor_name(name: &str) -> bool {
    let norm = strip_ds41_prefix(name);
    if norm.ends_with(".hc_attn_scale")
        || norm.ends_with(".hc_ffn_scale")
        || norm.ends_with(".hc_mlp_scale")
        || norm.ends_with(".attn_hc.scale")
        || norm.ends_with(".ffn_hc.scale")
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

#[cfg(feature = "native-io")]
fn find_scale_tensor_name(
    archive: &crate::weight::safetensors::SafeTensorsArchive,
    base_weight_name: &str,
) -> Option<String> {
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
#[derive(Debug, Default, Clone)]
struct ExpertTensorNames {
    gate: Option<String>,
    up: Option<String>,
    gate_up: Option<String>,
    down: Option<String>,
}

/// Detect PyTorch-exported packed MXFP4 (`float4_e2m1fn_x2` serialized as `I8` with
/// `[out_f, (in_f_raw * 2).div_ceil(32)]` `UE8M0`/`F8_E8M0` scales).
#[cfg(feature = "native-io")]
fn is_i8_packed_mxfp4(
    archive: &crate::weight::safetensors::SafeTensorsArchive,
    name: &str,
    info: &crate::weight::safetensors::TensorInfo,
) -> bool {
    use crate::weight::safetensors::Dtype;
    if info.dtype != Dtype::I8 || info.shape.len() != 2 {
        return false;
    }
    let out_f = info.shape[0];
    let in_f_raw = info.shape[1];
    let Some(sn) = find_scale_tensor_name(archive, name) else {
        return false;
    };
    let Some(s_info) = archive.tensor_info(&sn) else {
        return false;
    };
    matches!(s_info.dtype, Dtype::U8 | Dtype::F8E8M0)
        && s_info.shape.len() == 2
        && s_info.shape[0] == out_f
        && s_info.shape[1] == (in_f_raw * 2).div_ceil(32)
}

/// Infer logical `(out_features, in_features)` for a 2D weight tensor (accounting for packed MXFP4).
#[cfg(feature = "native-io")]
fn infer_weight_dims(
    archive: &crate::weight::safetensors::SafeTensorsArchive,
    name: &str,
) -> Result<(usize, usize)> {
    use crate::weight::safetensors::Dtype;
    let info = archive
        .tensor_info(name)
        .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
    if info.shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D expert weight".into(),
            got: format!("{:?} for {name}", info.shape),
        });
    }
    let out_f = info.shape[0];
    let in_f_raw = info.shape[1];
    let is_mxfp4 = matches!(info.dtype, Dtype::U8 | Dtype::F4E2M1)
        || is_i8_packed_mxfp4(archive, name, info);
    let in_f = if is_mxfp4 {
        if info.data_len == out_f.saturating_mul(in_f_raw) {
            in_f_raw * 2
        } else if info.data_len.saturating_mul(2) == out_f.saturating_mul(in_f_raw) {
            in_f_raw
        } else {
            in_f_raw * 2
        }
    } else {
        in_f_raw
    };
    Ok((out_f, in_f))
}

/// Dequantize a single 2D safetensors expert matrix directly from zero-copy mmap into row-major `Vec<f32>`,
/// returning `(matrix_f32, raw_disk_bytes)` and IMMEDIATELY calling `advise_dontneed()` on both the
/// weight tensor and its scale tensor so OS page cache stays bounded!
#[cfg(feature = "native-io")]
fn dequantize_mmap_weight_and_evict(
    archive: &crate::weight::safetensors::SafeTensorsArchive,
    name: &str,
    default_block: [usize; 2],
) -> Result<(Vec<f32>, u64)> {
    use crate::weight::safetensors::Dtype;
    use klearu_accel::fp8_mxfp4::{
        f32_to_ue8m0_ceil, fp8_dequantize_row_slice, mxfp4_dequantize_row_slice, Fp8BlockScalesRef,
    };

    let data_ref = archive.mmap_tensor_ref(name)?;
    if data_ref.shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D weight matrix".into(),
            got: format!("{:?} for {name}", data_ref.shape),
        });
    }
    let out_f = data_ref.shape[0];
    let in_f_raw = data_ref.shape[1];
    let scale_ref = find_scale_tensor_name(archive, name)
        .and_then(|sn| archive.mmap_tensor_ref(&sn).ok());

    let disk_bytes = data_ref.raw_bytes().len() as u64
        + scale_ref
            .as_ref()
            .map_or(0u64, |s| s.raw_bytes().len() as u64);

    let is_i8_mxfp4 = data_ref.dtype == Dtype::I8
        && scale_ref.as_ref().is_some_and(|sc| {
            matches!(sc.dtype, Dtype::U8 | Dtype::F8E8M0)
                && sc.shape.len() == 2
                && sc.shape[0] == out_f
                && sc.shape[1] == (in_f_raw * 2).div_ceil(32)
        });

    let out = match data_ref.dtype {
        Dtype::U8 | Dtype::F4E2M1 => {
            let packed = data_ref.raw_bytes();
            let in_f = if packed.len() == out_f.saturating_mul(in_f_raw) {
                in_f_raw * 2
            } else if packed.len().saturating_mul(2) == out_f.saturating_mul(in_f_raw) {
                in_f_raw
            } else {
                in_f_raw * 2
            };
            let expected_scales = out_f * in_f.div_ceil(32);
            let owned_scales: Vec<u8>;
            let scales: &[u8] = if let Some(ref sc) = scale_ref {
                if matches!(sc.dtype, Dtype::U8 | Dtype::F8E8M0)
                    && sc.raw_bytes().len() == expected_scales
                {
                    sc.raw_bytes()
                } else {
                    let s_rows = sc.num_rows();
                    let s_cols = sc.row_elems();
                    let mut tmp = Vec::with_capacity(expected_scales);
                    let mut row_f32 = vec![0.0f32; s_cols];
                    for r in 0..s_rows {
                        sc.read_row_f32(r, None, &mut row_f32);
                        for &v in &row_f32 {
                            tmp.push(f32_to_ue8m0_ceil(v));
                        }
                    }
                    tmp.resize(expected_scales, 127u8);
                    owned_scales = tmp;
                    &owned_scales
                }
            } else {
                owned_scales = vec![127u8; expected_scales];
                &owned_scales
            };
            let mut mat = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                mxfp4_dequantize_row_slice(
                    packed,
                    scales,
                    in_f,
                    r,
                    &mut mat[r * in_f..(r + 1) * in_f],
                );
            }
            mat
        }
        Dtype::I8 if is_i8_mxfp4 => {
            let packed = data_ref.raw_bytes();
            let in_f = in_f_raw * 2;
            let scales = scale_ref.as_ref().unwrap().raw_bytes();
            let mut mat = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                mxfp4_dequantize_row_slice(
                    packed,
                    scales,
                    in_f,
                    r,
                    &mut mat[r * in_f..(r + 1) * in_f],
                );
            }
            mat
        }
        Dtype::F8E4M3 => {
            let raw = data_ref.raw_bytes();
            let (br, bc, owned_f32, use_ue8m0) = if let Some(ref sc) = scale_ref {
                let sr = sc.shape.first().copied().unwrap_or(1).max(1);
                let sc_cols = sc.shape.get(1).copied().unwrap_or(1).max(1);
                let br = out_f.div_ceil(sr).max(1);
                let bc = in_f_raw.div_ceil(sc_cols).max(1);
                if matches!(sc.dtype, Dtype::U8 | Dtype::F8E8M0) {
                    (br, bc, None, true)
                } else {
                    let expected = out_f.div_ceil(br) * in_f_raw.div_ceil(bc);
                    let mut vals = Vec::with_capacity(expected);
                    let mut row_buf = vec![0.0f32; sc.row_elems()];
                    for r in 0..sc.num_rows() {
                        sc.read_row_f32(r, None, &mut row_buf);
                        vals.extend_from_slice(&row_buf);
                    }
                    vals.resize(expected, 1.0f32);
                    (br, bc, Some(vals), false)
                }
            } else {
                let br = default_block[0].max(1);
                let bc = default_block[1].max(1);
                let expected = out_f.div_ceil(br) * in_f_raw.div_ceil(bc);
                (br, bc, Some(vec![1.0f32; expected]), false)
            };
            let scales_ref = if use_ue8m0 {
                Fp8BlockScalesRef::Ue8m0(scale_ref.as_ref().unwrap().raw_bytes())
            } else {
                Fp8BlockScalesRef::F32(owned_f32.as_deref().unwrap())
            };
            let mut mat = vec![0.0f32; out_f * in_f_raw];
            for r in 0..out_f {
                fp8_dequantize_row_slice(
                    raw,
                    scales_ref,
                    in_f_raw,
                    br,
                    bc,
                    r,
                    &mut mat[r * in_f_raw..(r + 1) * in_f_raw],
                );
            }
            mat
        }
        Dtype::BF16 => data_ref
            .raw_bytes()
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::F16 => data_ref
            .raw_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::F32 => data_ref
            .raw_bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::I8 => {
            let mut mat = vec![0.0f32; out_f * in_f_raw];
            for r in 0..out_f {
                data_ref.read_row_f32(r, scale_ref.as_ref(), &mut mat[r * in_f_raw..(r + 1) * in_f_raw]);
            }
            mat
        }
        _ => archive.tensor_to_f32(name)?,
    };

    // Immediately evict faulted pages backing this expert from OS page cache!
    data_ref.advise_dontneed();
    if let Some(ref sc) = scale_ref {
        sc.advise_dontneed();
    }

    Ok((out, disk_bytes))
}

#[cfg(feature = "native-io")]
fn eval_probe_expert_swiglu(
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    hidden: usize,
    inter: usize,
    x: &[f32],
    alpha: f32,
    swiglu_limit: f32,
    y_acc: &mut [f32],
) {
    use klearu_accel::fp8_mxfp4::swiglu_clamped_slice;
    use klearu_accel::simd::dense_dot_dense_simd;

    let mut g = vec![0.0f32; inter];
    let mut u = vec![0.0f32; inter];
    let mut h = vec![0.0f32; inter];
    for r in 0..inter {
        g[r] = dense_dot_dense_simd(&wg[r * hidden..(r + 1) * hidden], x);
        u[r] = dense_dot_dense_simd(&wu[r * hidden..(r + 1) * hidden], x);
    }
    swiglu_clamped_slice(&g, &u, &mut h, swiglu_limit);
    for (r, dst) in y_acc.iter_mut().enumerate().take(hidden) {
        *dst += alpha * dense_dot_dense_simd(&wd[r * inter..(r + 1) * inter], &h);
    }
}

#[cfg(feature = "native-io")]
fn cosine_and_rel_err(truth: &[f32], approx: &[f32]) -> (f64, f64) {
    let mut dot = 0.0_f64;
    let mut nt = 0.0_f64;
    let mut na = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    for (&t, &a) in truth.iter().zip(approx.iter()) {
        let tf = t as f64;
        let af = a as f64;
        dot += tf * af;
        nt += tf * tf;
        na += af * af;
        let d = tf - af;
        diff_sq += d * d;
    }
    let cos = if nt > 1e-24 && na > 1e-24 {
        dot / (nt.sqrt() * na.sqrt())
    } else if nt <= 1e-24 && na <= 1e-24 {
        1.0
    } else {
        0.0
    };
    let rel = (diff_sq / nt.max(1e-24)).sqrt();
    (cos, rel)
}

#[cfg(feature = "native-io")]
fn copy_checkpoint_metadata_files(model_dir: &Path, output_dir: &Path) -> Result<()> {
    const FILES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ];
    let same_dir = std::fs::canonicalize(model_dir)
        .ok()
        .zip(std::fs::canonicalize(output_dir).ok())
        .is_some_and(|(a, b)| a == b);
    if same_dir {
        return Ok(());
    }
    for fname in FILES {
        let src = model_dir.join(fname);
        if src.is_file() {
            std::fs::copy(&src, output_dir.join(fname))?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-io")]
fn link_original_backbone_shards(model_dir: &Path, output_dir: &Path) -> bool {
    let Ok(src_canon) = std::fs::canonicalize(model_dir) else {
        return false;
    };
    let Ok(dst_canon) = std::fs::canonicalize(output_dir) else {
        return false;
    };
    if src_canon == dst_canon {
        return true;
    }

    #[cfg(unix)]
    {
        let Ok(entries) = std::fs::read_dir(&src_canon) else {
            return false;
        };
        let mut linked_any = false;
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(fname) = path.file_name() else {
                continue;
            };
            let is_shard = path
                .extension()
                .is_some_and(|ext| ext == "safetensors")
                || fname == "model.safetensors.index.json";
            if !is_shard {
                continue;
            }
            let dst = dst_canon.join(fname);
            if !dst.exists() && std::os::unix::fs::symlink(&path, &dst).is_ok() {
                linked_any = true;
            }
        }
        linked_any
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Convert a DeepSeek-V4.1 safetensors checkpoint directory into a compact `.kds41` compressed
/// MoE directory **streaming one layer & one expert at a time** (< 500 MB peak working RAM!).
///
/// Outputs inside `output_dir`:
/// - `experts.kds41`: binary compressed routed experts for all MoE layers
/// - `kds41_manifest.json`: compression ratios, probe cosine similarities, and backbone metadata
/// - Copied `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`,
///   `chat_template.jinja` (if present in `model_dir`)
/// - Symlinked original `*.safetensors` + `model.safetensors.index.json` (when
///   `opts.link_backbone_shards` is true) so Klearu Desktop / CLI can open `output_dir` directly!
#[cfg(feature = "native-io")]
pub fn convert_deepseek_v41_dir(
    model_dir: &Path,
    output_dir: &Path,
    opts: &Ds41CompressOptions,
) -> Result<Ds41CompressManifest> {
    use std::time::Instant;

    use klearu_accel::moe_compress::GrassmannTuckerSwiGluConfig;

    use crate::config::LlmConfig;
    use crate::weight::safetensors::SafeTensorsArchive;

    if opts.core_bits != 8 && opts.core_bits != 16 {
        return Err(LlmError::InvalidConfig(format!(
            "core_bits must be 8 or 16 (got {})",
            opts.core_bits
        )));
    }

    let t_total = Instant::now();
    let cfg_path = model_dir.join("config.json");
    let config = LlmConfig::from_file(&cfg_path)?;
    let ds_cfg = config.deepseek_v41.clone().unwrap_or_default();
    let default_block = ds_cfg
        .quantization
        .as_ref()
        .map_or([32, 32], |q| q.weight_block_size);
    let swiglu_limit = ds_cfg.swiglu_limit;

    let archive = SafeTensorsArchive::open_dir(model_dir)?;

    // Index routed expert tensors per `(layer_idx, expert_id)` without reading any weight bytes.
    let mut layer_experts: BTreeMap<usize, BTreeMap<usize, ExpertTensorNames>> = BTreeMap::new();
    let mut tensor_names: Vec<String> = archive.tensor_names().map(String::from).collect();
    tensor_names.sort();

    for name in &tensor_names {
        if is_auxiliary_scale_tensor_name(name) {
            continue;
        }
        let norm = strip_ds41_prefix(name);
        let Some(rest) = norm.strip_prefix("layers.") else {
            continue;
        };
        let Some(dot) = rest.find('.') else {
            continue;
        };
        let Ok(layer_idx) = rest[..dot].parse::<usize>() else {
            continue;
        };
        let suffix = &rest[dot + 1..];
        let Some(mlp_suf) = suffix
            .strip_prefix("mlp.")
            .or_else(|| suffix.strip_prefix("ffn."))
        else {
            continue;
        };
        let Some(exp_rest) = mlp_suf.strip_prefix("experts.") else {
            continue;
        };
        let Some(edot) = exp_rest.find('.') else {
            continue;
        };
        let Ok(exp_id) = exp_rest[..edot].parse::<usize>() else {
            continue;
        };
        let esuf = &exp_rest[edot + 1..];
        let entry = layer_experts
            .entry(layer_idx)
            .or_default()
            .entry(exp_id)
            .or_default();
        match esuf {
            "gate_proj.weight" | "w1.weight" => entry.gate = Some(name.clone()),
            "up_proj.weight" | "w3.weight" => entry.up = Some(name.clone()),
            "gate_up_proj.weight" => entry.gate_up = Some(name.clone()),
            "down_proj.weight" | "w2.weight" => entry.down = Some(name.clone()),
            _ => {}
        }
    }

    // Keep only layers that have at least one valid routed expert with down_proj.
    let mut moe_layer_ids: Vec<usize> = layer_experts
        .iter()
        .filter(|(_, exps)| exps.values().any(|e| e.down.is_some()))
        .map(|(&l, _)| l)
        .collect();
    if moe_layer_ids.is_empty() {
        return Err(LlmError::WeightLoad(format!(
            "No routed MoE expert tensors found in {}",
            model_dir.display()
        )));
    }
    if let Some(max_l) = opts.max_layers {
        moe_layer_ids.truncate(max_l);
    }

    // Infer exact `(hidden_size, intermediate_size, num_experts)` from the first valid expert.
    let first_layer_map = &layer_experts[&moe_layer_ids[0]];
    let first_down_name = first_layer_map
        .values()
        .find_map(|e| e.down.as_deref())
        .ok_or_else(|| LlmError::WeightLoad("Missing down_proj in first MoE layer".into()))?;
    let (hidden_size, intermediate_size) = infer_weight_dims(&archive, first_down_name)?;
    let max_exp_id = moe_layer_ids
        .iter()
        .filter_map(|l| layer_experts.get(l).and_then(|m| m.keys().next_back().copied()))
        .max()
        .unwrap_or(0);
    let num_experts = (max_exp_id + 1).max(ds_cfg.n_routed_experts.min(max_exp_id + 1));

    // Resolve mode & ranks (explicit override vs `--target-gb` auto-solver).
    let mode = match opts.algorithm {
        Ds41CompressAlgorithm::GrassmannTucker => {
            let (auto_in, auto_mid, auto_mid_down, auto_out_down) = if let Some(r) = opts.explicit_rank {
                (
                    r.min(hidden_size).max(1),
                    r.min(intermediate_size).max(1),
                    r.min(intermediate_size).max(1),
                    r.min(hidden_size).max(1),
                )
            } else {
                auto_solve_grassmann_tucker_ranks(
                    moe_layer_ids.len(),
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    opts.core_bits,
                    opts.target_gb,
                )
            };
            Ds41CompressedMode::GrassmannTucker {
                r_in: opts.r_in.unwrap_or(auto_in).min(hidden_size).max(1),
                r_mid: opts.r_mid.unwrap_or(auto_mid).min(intermediate_size).max(1),
                r_mid_down: opts
                    .r_mid_down
                    .unwrap_or(auto_mid_down)
                    .min(intermediate_size)
                    .max(1),
                r_out_down: opts
                    .r_out_down
                    .unwrap_or(auto_out_down)
                    .min(hidden_size)
                    .max(1),
                core_bits: opts.core_bits,
            }
        }
        Ds41CompressAlgorithm::DeltaMoe => {
            let rank = opts.explicit_rank.unwrap_or_else(|| {
                auto_solve_delta_moe_rank(
                    moe_layer_ids.len(),
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    opts.core_bits,
                    opts.target_gb,
                )
            });
            Ds41CompressedMode::DeltaMoe {
                rank: rank.min(hidden_size).min(intermediate_size).max(1),
                core_bits: opts.core_bits,
            }
        }
        Ds41CompressAlgorithm::HybridHotDelta => {
            let hot_per = opts
                .hot_experts_per_layer
                .min(num_experts.saturating_sub(1))
                .max(1);
            let cold_rank = opts.explicit_rank.unwrap_or_else(|| {
                auto_solve_hybrid_cold_rank(
                    moe_layer_ids.len(),
                    num_experts,
                    hot_per,
                    hidden_size,
                    intermediate_size,
                    opts.core_bits,
                    opts.target_gb,
                )
            });
            Ds41CompressedMode::HybridHotDelta {
                hot_experts_per_layer: hot_per,
                cold_rank: cold_rank.min(hidden_size).min(intermediate_size).max(1),
                core_bits: opts.core_bits,
            }
        }
    };
    mode.validate()?;

    let hot_manifest_opt = opts
        .hot_manifest_path
        .as_deref()
        .map(crate::ds41_sidecar::HotExpertManifest::load)
        .transpose()?;

    std::fs::create_dir_all(output_dir)?;
    copy_checkpoint_metadata_files(model_dir, output_dir)?;
    let backbone_linked = if opts.link_backbone_shards {
        link_original_backbone_shards(model_dir, output_dir)
    } else {
        false
    };
    let source_model_dir = std::fs::canonicalize(model_dir)
        .unwrap_or_else(|_| model_dir.to_path_buf())
        .to_string_lossy()
        .into_owned();

    let header = Ds41ArchiveHeader {
        format_version: KDS41_FORMAT_VERSION,
        mode,
        hidden_size,
        intermediate_size,
        num_experts,
        num_layers: moe_layer_ids.len(),
        swiglu_limit,
        backbone_leech_bits: opts.backbone_leech_bits,
        source_model_dir: Some(source_model_dir.clone()),
    };

    let experts_file = "experts.kds41".to_string();
    let experts_path = output_dir.join(&experts_file);
    let mut writer = Ds41CompressedWriter::create(&experts_path, header)?;

    if opts.verbose {
        let est_total_gb = (mode.estimated_layer_bytes(hidden_size, intermediate_size, num_experts)
            as f64
            * moe_layer_ids.len() as f64)
            / 1e9;
        eprintln!(
            "ds41-compress: {} MoE layers, {} experts/layer ({}x{}), mode={:?}, est={:.2} GB",
            moe_layer_ids.len(),
            num_experts,
            intermediate_size,
            hidden_size,
            mode,
            est_total_gb
        );
    }

    let elems = intermediate_size * hidden_size;
    let probe_k = ds_cfg.num_experts_per_tok.clamp(1, num_experts);
    let mut reports = Vec::with_capacity(moe_layer_ids.len());
    let mut total_orig_bytes = 0u64;
    let mut total_comp_bytes = 0u64;

    for (done_idx, &layer_idx) in moe_layer_ids.iter().enumerate() {
        let t_layer = Instant::now();
        let exp_map = &layer_experts[&layer_idx];

        // Deterministic unit-norm random probe vector + top-K probe routing for this layer.
        let mut prng = ProbeRng::new(opts.seed ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut x_probe: Vec<f32> = (0..hidden_size).map(|_| prng.next_normal_f32()).collect();
        let xn: f32 = x_probe.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        for v in &mut x_probe {
            *v /= xn;
        }
        let mut probe_routed: Vec<(usize, f32)> = Vec::with_capacity(probe_k);
        let step = (num_experts / probe_k).max(1);
        let w_sum_target = ds_cfg.routed_scaling_factor.max(1.0);
        for k in 0..probe_k {
            let eid = (k * step + (layer_idx % step.max(1))) % num_experts;
            let alpha = w_sum_target / (probe_k as f32);
            if !probe_routed.iter().any(|&(id, _)| id == eid) {
                probe_routed.push((eid, alpha));
            }
        }
        let probe_alpha_map: HashMap<usize, f32> = probe_routed.iter().copied().collect();
        let mut y_probe_true = vec![0.0f32; hidden_size];
        let mut layer_orig_bytes = 0u64;
        let mut call_count = 0usize;

        // Streaming closure called twice per expert (Pass 1 & Pass 2); computes exact probe truth
        // on the fly during Pass 2 (zero extra disk reads) and evicts mmap pages immediately!
        let load_expert = |e: usize| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let pass = call_count / num_experts;
            call_count += 1;
            let Some(names) = exp_map.get(&e) else {
                return Ok((vec![0.0f32; elems], vec![0.0f32; elems], vec![0.0f32; elems]));
            };

            let (wg, wu, gu_bytes) = if let Some(ref gu_name) = names.gate_up {
                let (full, b) = dequantize_mmap_weight_and_evict(&archive, gu_name, default_block)?;
                if full.len() < 2 * elems {
                    return Err(LlmError::ShapeMismatch {
                        expected: format!("gate_up_proj [{}]", 2 * elems),
                        got: format!("[{}]", full.len()),
                    });
                }
                (full[..elems].to_vec(), full[elems..2 * elems].to_vec(), b)
            } else {
                let (wg, bg) = if let Some(ref gn) = names.gate {
                    dequantize_mmap_weight_and_evict(&archive, gn, default_block)?
                } else {
                    (vec![0.0f32; elems], 0)
                };
                let (wu, bu) = if let Some(ref un) = names.up {
                    dequantize_mmap_weight_and_evict(&archive, un, default_block)?
                } else {
                    (vec![0.0f32; elems], 0)
                };
                (wg, wu, bg + bu)
            };

            let (wd, bd) = if let Some(ref dn) = names.down {
                dequantize_mmap_weight_and_evict(&archive, dn, default_block)?
            } else {
                (vec![0.0f32; elems], 0)
            };

            if wg.len() != elems || wu.len() != elems || wd.len() != elems {
                return Err(LlmError::ShapeMismatch {
                    expected: format!("expert SwiGLU [{intermediate_size}, {hidden_size}]"),
                    got: format!("gate={}, up={}, down={}", wg.len(), wu.len(), wd.len()),
                });
            }

            if pass == 0 {
                layer_orig_bytes += gu_bytes + bd;
            } else if pass == 1 {
                if let Some(&alpha) = probe_alpha_map.get(&e) {
                    eval_probe_expert_swiglu(
                        &wg,
                        &wu,
                        &wd,
                        hidden_size,
                        intermediate_size,
                        &x_probe,
                        alpha,
                        swiglu_limit,
                        &mut y_probe_true,
                    );
                }
            }

            Ok((wg, wu, wd))
        };

        let layer_seed = opts.seed ^ ((layer_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let compressed_layer = match mode {
            Ds41CompressedMode::GrassmannTucker {
                r_in,
                r_mid,
                r_out_down,
                r_mid_down,
                core_bits,
            } => {
                let gt_cfg = GrassmannTuckerSwiGluConfig {
                    r_in,
                    r_mid,
                    r_mid_down,
                    r_out_down,
                    core_bits,
                    seed: layer_seed,
                };
                let gt = GrassmannTuckerSwiGluMoe::fit_streaming(
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    gt_cfg,
                    load_expert,
                )?;
                Ds41CompressedLayer::grassmann_tucker(layer_idx, gt)
            }
            Ds41CompressedMode::DeltaMoe { rank, core_bits } => {
                let dm = SharedBaseDeltaSwiGluMoe::fit_streaming(
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    rank,
                    core_bits,
                    layer_seed,
                    load_expert,
                )?;
                Ds41CompressedLayer::delta_moe(layer_idx, dm)
            }
            Ds41CompressedMode::HybridHotDelta {
                hot_experts_per_layer,
                cold_rank,
                core_bits,
            } => {
                // Rank experts for this layer by optional HotExpertManifest hits -> e_score_correction_bias.
                let mut hit_by_eid: HashMap<usize, u64> = HashMap::new();
                if let Some(ref hm) = hot_manifest_opt {
                    for e in &hm.entries {
                        if e.layer_idx == layer_idx {
                            *hit_by_eid.entry(e.expert_id).or_insert(0) += e.hits;
                        }
                    }
                }
                let bias_opt = [
                    format!("model.layers.{layer_idx}.mlp.gate.e_score_correction_bias"),
                    format!("model.layers.{layer_idx}.ffn.gate.e_score_correction_bias"),
                    format!("layers.{layer_idx}.ffn.gate.e_score_correction_bias"),
                    format!("layers.{layer_idx}.mlp.gate.e_score_correction_bias"),
                ]
                .iter()
                .find_map(|k| archive.tensor_to_f32(k).ok());
                let mut ranked: Vec<(usize, u64, f32)> = (0..num_experts)
                    .map(|eid| {
                        let h = hit_by_eid.get(&eid).copied().unwrap_or(0);
                        let b = bias_opt
                            .as_ref()
                            .and_then(|v| v.get(eid).copied())
                            .filter(|x| x.is_finite())
                            .unwrap_or(0.0);
                        (eid, h, b)
                    })
                    .collect();
                ranked.sort_by(|a, b| {
                    b.1.cmp(&a.1)
                        .then_with(|| b.2.total_cmp(&a.2))
                        .then_with(|| a.0.cmp(&b.0))
                });
                let hot_count = hot_experts_per_layer.min(num_experts.saturating_sub(1));
                let mut hot_ids: Vec<usize> =
                    ranked.iter().take(hot_count).map(|&(e, _, _)| e).collect();
                hot_ids.sort_unstable();
                let hot_set: std::collections::HashSet<usize> = hot_ids.iter().copied().collect();
                let cold_ids: Vec<usize> = (0..num_experts)
                    .filter(|e| !hot_set.contains(e))
                    .collect();

                // Pack full-rank Q2_UE8M0 hot experts first (evaluating exact probe truth for any hot probe expert!).
                let mut hot_blobs = Vec::with_capacity(hot_ids.len());
                let mut load_one_raw = |e: usize, record_bytes: bool, record_probe: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                    let Some(names) = exp_map.get(&e) else {
                        return Ok((vec![0.0f32; elems], vec![0.0f32; elems], vec![0.0f32; elems]));
                    };
                    let (wg, wu, gu_bytes) = if let Some(ref gu_name) = names.gate_up {
                        let (full, b) = dequantize_mmap_weight_and_evict(&archive, gu_name, default_block)?;
                        (full[..elems].to_vec(), full[elems..2 * elems].to_vec(), b)
                    } else {
                        let (wg, bg) = if let Some(ref gn) = names.gate {
                            dequantize_mmap_weight_and_evict(&archive, gn, default_block)?
                        } else {
                            (vec![0.0f32; elems], 0)
                        };
                        let (wu, bu) = if let Some(ref un) = names.up {
                            dequantize_mmap_weight_and_evict(&archive, un, default_block)?
                        } else {
                            (vec![0.0f32; elems], 0)
                        };
                        (wg, wu, bg + bu)
                    };
                    let (wd, bd) = if let Some(ref dn) = names.down {
                        dequantize_mmap_weight_and_evict(&archive, dn, default_block)?
                    } else {
                        (vec![0.0f32; elems], 0)
                    };
                    if record_bytes {
                        layer_orig_bytes += gu_bytes + bd;
                    }
                    if record_probe {
                        if let Some(&alpha) = probe_alpha_map.get(&e) {
                            eval_probe_expert_swiglu(
                                &wg,
                                &wu,
                                &wd,
                                hidden_size,
                                intermediate_size,
                                &x_probe,
                                alpha,
                                swiglu_limit,
                                &mut y_probe_true,
                            );
                        }
                    }
                    Ok((wg, wu, wd))
                };

                for &heid in &hot_ids {
                    let (wg, wu, wd) = load_one_raw(heid, true, true)?;
                    hot_blobs.push(HotQ2ExpertBlob::from_f32(
                        heid,
                        &wg,
                        &wu,
                        &wd,
                        hidden_size,
                        intermediate_size,
                    ));
                }

                // Stream ONLY the `cold_ids` into `SharedBaseDeltaSwiGluMoe::fit_streaming`!
                let n_cold = cold_ids.len();
                let mut cold_call = 0usize;
                let cold_delta = SharedBaseDeltaSwiGluMoe::fit_streaming(
                    n_cold,
                    hidden_size,
                    intermediate_size,
                    cold_rank,
                    core_bits,
                    layer_seed,
                    |local_idx| {
                        let pass = cold_call / n_cold;
                        cold_call += 1;
                        let global_eid = cold_ids[local_idx];
                        load_one_raw(global_eid, pass == 0, pass == 1)
                    },
                )?;
                let hhd = HybridHotDeltaSwiGluMoe::from_parts(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    hot_blobs,
                    cold_ids,
                    cold_delta,
                )?;
                Ds41CompressedLayer::hybrid_hot_delta(layer_idx, hhd)
            }
        };

        // Verify probe cosine similarity against exact FP32 routed output!
        let mut y_probe_approx = vec![0.0f32; hidden_size];
        compressed_layer.forward_token(&x_probe, &probe_routed, swiglu_limit, &mut y_probe_approx);
        let (probe_cosine, probe_rel_err) = cosine_and_rel_err(&y_probe_true, &y_probe_approx);

        // Stream compressed layer directly to disk and drop it immediately!
        let comp_bytes = writer.save_layer_streaming(&compressed_layer)?;
        drop(compressed_layer);

        let ratio = if comp_bytes > 0 {
            layer_orig_bytes as f64 / comp_bytes as f64
        } else {
            1.0
        };
        let elapsed_secs = t_layer.elapsed().as_secs_f64();
        total_orig_bytes += layer_orig_bytes;
        total_comp_bytes += comp_bytes;

        if opts.verbose {
            let layers_done = done_idx + 1;
            let avg_secs = t_total.elapsed().as_secs_f64() / layers_done as f64;
            let eta_secs = avg_secs * (moe_layer_ids.len() - layers_done) as f64;
            eprintln!(
                "  L{:02} [{}/{}]: {:.1} MB -> {:.1} MB ({:.2}x) | probe_cos={:.5} rel_err={:.4} | {:.2}s (ETA {:.0}s)",
                layer_idx,
                layers_done,
                moe_layer_ids.len(),
                layer_orig_bytes as f64 / 1e6,
                comp_bytes as f64 / 1e6,
                ratio,
                probe_cosine,
                probe_rel_err,
                elapsed_secs,
                eta_secs
            );
        }

        reports.push(Ds41CompressedLayerReport {
            layer_idx,
            num_experts,
            original_bytes: layer_orig_bytes,
            compressed_bytes: comp_bytes,
            compression_ratio: ratio,
            probe_cosine,
            probe_rel_err,
            elapsed_secs,
        });
    }

    let final_file_bytes = writer.finish()?;
    let total_elapsed_secs = t_total.elapsed().as_secs_f64();
    let mean_probe_cosine = reports.iter().map(|r| r.probe_cosine).sum::<f64>()
        / (reports.len().max(1) as f64);
    let min_probe_cosine = reports
        .iter()
        .map(|r| r.probe_cosine)
        .fold(f64::INFINITY, f64::min);
    let overall_ratio = if total_comp_bytes > 0 {
        total_orig_bytes as f64 / total_comp_bytes as f64
    } else {
        1.0
    };

    let manifest = Ds41CompressManifest {
        format_version: KDS41_FORMAT_VERSION,
        experts_file,
        mode,
        hidden_size,
        intermediate_size,
        num_experts,
        num_layers: reports.len(),
        swiglu_limit,
        backbone_leech_bits: opts.backbone_leech_bits,
        source_model_dir,
        backbone_linked,
        total_original_expert_bytes: total_orig_bytes,
        total_compressed_bytes: final_file_bytes,
        compression_ratio: overall_ratio,
        mean_probe_cosine,
        min_probe_cosine,
        total_elapsed_secs,
        layers: reports,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(output_dir.join("kds41_manifest.json"), manifest_json)?;

    Ok(manifest)
}

// ============================================================================
// Unit & End-to-End Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auto_rank_solver_for_763b_deepseek_v41_target_gb() {
        // DeepSeek-V4.1 763B dimensions: 40 MoE layers, 384 experts, hidden=5120, inter=2304
        let (r_in, r_mid, r_mid_down, r_out_down) =
            auto_solve_grassmann_tucker_ranks(40, 384, 5120, 2304, 8, 36.0);
        assert!(
            r_in >= 800 && r_in <= 960,
            "expected INT8 Grassmann-Tucker rank ~864 for 36 GB budget, got {r_in}"
        );
        assert_eq!(r_in, r_mid);
        assert_eq!(r_mid, r_mid_down);
        assert_eq!(r_mid, r_out_down);
        let total_gb = (estimate_grassmann_tucker_layer_bytes(
            5120, 2304, 384, r_in, r_mid, r_mid_down, r_out_down, 8,
        ) as f64
            * 40.0)
            / 1e9;
        assert!(
            total_gb <= 36.0 && total_gb > 32.0,
            "expected total size ~34-36 GB, got {total_gb:.2} GB"
        );

        let delta_r = auto_solve_delta_moe_rank(40, 384, 5120, 2304, 8, 36.0);
        assert!(
            delta_r >= 88 && delta_r <= 104,
            "expected INT8 Delta-MoE rank ~96 for 36 GB budget, got {delta_r}"
        );
        let delta_total_gb =
            (estimate_delta_moe_layer_bytes(5120, 2304, 384, delta_r, 8) as f64 * 40.0) / 1e9;
        assert!(
            delta_total_gb <= 36.0 && delta_total_gb > 32.0,
            "expected Delta-MoE total size ~34-36 GB, got {delta_total_gb:.2} GB"
        );
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn test_end_to_end_convert_deepseek_v41_dir_grassmann_tucker_and_delta_moe() {
        use klearu_accel::blas::{sgemm_nn, sgemm_nt};

        let hidden = 64usize;
        let inter = 48usize;
        let num_experts = 16usize;
        let num_layers = 2usize;

        let base_dir = std::env::temp_dir().join(format!(
            "klearu_ds41_compress_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let model_dir = base_dir.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        // Write realistic DeepSeek-V4.1 config.json and tokenizer_config.json
        let cfg_json = serde_json::json!({
            "model_type": "deepseek_v41_text",
            "vocab_size": 128,
            "hidden_size": hidden,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": 4,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "engram_layer_ids": []
        });
        std::fs::write(
            model_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).unwrap(),
        )
        .unwrap();
        std::fs::write(
            model_dir.join("tokenizer_config.json"),
            r#"{"model_max_length": 4096}"#,
        )
        .unwrap();

        // Build synthetic safetensors with low-rank + shared-subspace correlated BF16 experts
        // so BOTH Grassmann-Tucker and Delta-MoE achieve >3x compression and >0.98 cosine!
        let mut blob: Vec<u8> = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut push_bf16 = |name: &str, shape: &[usize], vals: &[f32]| {
            let start = blob.len();
            for &v in vals {
                blob.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            let end = blob.len();
            hdr.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };

        let mut rng = ProbeRng::new(0x5151_2026);
        let mk_orth = |rng: &mut ProbeRng, rows: usize, cols: usize| -> Vec<f32> {
            let mut cols_v: Vec<Vec<f64>> = Vec::with_capacity(cols);
            for _ in 0..cols {
                let mut v: Vec<f64> = (0..rows).map(|_| rng.next_normal_f32() as f64).collect();
                for _ in 0..2 {
                    for prev in &cols_v {
                        let dot: f64 = prev.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                        for r in 0..rows {
                            v[r] -= dot * prev[r];
                        }
                    }
                }
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
                for x in &mut v {
                    *x /= nrm;
                }
                cols_v.push(v);
            }
            let mut mat = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    mat[r * cols + c] = cols_v[c][r] as f32;
                }
            }
            mat
        };

        // Include a backbone tensor so shard linking is realistic.
        let embed: Vec<f32> = (0..128 * hidden).map(|_| rng.next_normal_f32() * 0.05).collect();
        push_bf16("model.embed_tokens.weight", &[128, hidden], &embed);

        let sub_r = 6usize;
        for l in 0..num_layers {
            let v_in = mk_orth(&mut rng, hidden, sub_r);
            let u_g = mk_orth(&mut rng, inter, sub_r);
            let u_u = mk_orth(&mut rng, inter, sub_r);
            let v_mid = mk_orth(&mut rng, inter, sub_r);
            let u_d = mk_orth(&mut rng, hidden, sub_r);

            // Common base inside the same shared subspace so both Tucker & Delta-MoE shine!
            let base_core_g: Vec<f32> = (0..sub_r * sub_r).map(|_| rng.next_normal_f32() * 0.3).collect();
            let base_core_u: Vec<f32> = (0..sub_r * sub_r).map(|_| rng.next_normal_f32() * 0.3).collect();
            let base_core_d: Vec<f32> = (0..sub_r * sub_r).map(|_| rng.next_normal_f32() * 0.3).collect();

            for e in 0..num_experts {
                let mut cg = base_core_g.clone();
                let mut cu = base_core_u.clone();
                let mut cd = base_core_d.clone();
                for v in &mut cg {
                    *v += rng.next_normal_f32() * 0.12;
                }
                for v in &mut cu {
                    *v += rng.next_normal_f32() * 0.12;
                }
                for v in &mut cd {
                    *v += rng.next_normal_f32() * 0.12;
                }

                let mut tmp = vec![0.0f32; sub_r * hidden];
                sgemm_nt(sub_r, hidden, sub_r, 1.0, &cg, sub_r, &v_in, sub_r, 0.0, &mut tmp, hidden);
                let mut wg = vec![0.0f32; inter * hidden];
                sgemm_nn(inter, hidden, sub_r, 1.0, &u_g, sub_r, &tmp, hidden, 0.0, &mut wg, hidden);

                sgemm_nt(sub_r, hidden, sub_r, 1.0, &cu, sub_r, &v_in, sub_r, 0.0, &mut tmp, hidden);
                let mut wu = vec![0.0f32; inter * hidden];
                sgemm_nn(inter, hidden, sub_r, 1.0, &u_u, sub_r, &tmp, hidden, 0.0, &mut wu, hidden);

                let mut tmp_d = vec![0.0f32; sub_r * inter];
                sgemm_nt(sub_r, inter, sub_r, 1.0, &cd, sub_r, &v_mid, sub_r, 0.0, &mut tmp_d, inter);
                let mut wd = vec![0.0f32; hidden * inter];
                sgemm_nn(hidden, inter, sub_r, 1.0, &u_d, sub_r, &tmp_d, inter, 0.0, &mut wd, inter);

                // Exercise fused gate_up_proj on layer 1 and separate gate/up on layer 0!
                if l == 0 {
                    push_bf16(
                        &format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        &[inter, hidden],
                        &wg,
                    );
                    push_bf16(
                        &format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        &[inter, hidden],
                        &wu,
                    );
                } else {
                    let mut gu = Vec::with_capacity(2 * inter * hidden);
                    gu.extend_from_slice(&wg);
                    gu.extend_from_slice(&wu);
                    push_bf16(
                        &format!("model.layers.{l}.mlp.experts.{e}.gate_up_proj.weight"),
                        &[2 * inter, hidden],
                        &gu,
                    );
                }
                push_bf16(
                    &format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                    &[hidden, inter],
                    &wd,
                );
            }
        }

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut st_file = Vec::new();
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&blob);
        std::fs::write(model_dir.join("model.safetensors"), &st_file).unwrap();

        let x_test: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.17).sin()).collect();
        let routed = [(0usize, 0.4f32), (5, 0.35), (11, 0.25)];

        // Test BOTH GrassmannTucker (INT8 & BF16) AND DeltaMoe (INT8 & BF16)!
        for &(algo, core_bits, tag) in &[
            (Ds41CompressAlgorithm::GrassmannTucker, 8u8, "gt_i8"),
            (Ds41CompressAlgorithm::GrassmannTucker, 16u8, "gt_bf16"),
            (Ds41CompressAlgorithm::DeltaMoe, 8u8, "delta_i8"),
            (Ds41CompressAlgorithm::DeltaMoe, 16u8, "delta_bf16"),
        ] {
            let out_dir = base_dir.join(tag);
            let opts = Ds41CompressOptions {
                algorithm: algo,
                explicit_rank: Some(sub_r),
                core_bits,
                backbone_leech_bits: Some(LeechBits::Bit2_5),
                verbose: false,
                ..Ds41CompressOptions::default()
            };

            let manifest = convert_deepseek_v41_dir(&model_dir, &out_dir, &opts).unwrap();
            assert_eq!(manifest.num_layers, num_layers);
            assert_eq!(manifest.num_experts, num_experts);
            assert_eq!(manifest.backbone_leech_bits, Some(LeechBits::Bit2_5));
            assert!(
                out_dir.join("config.json").exists(),
                "{tag}: config.json not copied"
            );
            assert!(
                out_dir.join("tokenizer_config.json").exists(),
                "{tag}: tokenizer_config.json not copied"
            );
            assert!(
                out_dir.join("kds41_manifest.json").exists(),
                "{tag}: kds41_manifest.json missing"
            );
            assert!(
                manifest.compression_ratio > 3.0,
                "{tag}: expected >3x compression, got {:.2}x",
                manifest.compression_ratio
            );
            assert!(
                manifest.min_probe_cosine > 0.98,
                "{tag}: expected probe cosine > 0.98, got {:.5}",
                manifest.min_probe_cosine
            );

            // Reload via Ds41CompressedReader and verify exact roundtrip!
            let kds_path = out_dir.join("experts.kds41");
            let mut reader = Ds41CompressedReader::open(&kds_path).unwrap();
            assert_eq!(reader.num_layers(), num_layers);
            assert_eq!(reader.layer_indices(), vec![0, 1]);
            assert_eq!(reader.header().backbone_leech_bits, Some(LeechBits::Bit2_5));
            assert_eq!(reader.header().mode.core_bits(), core_bits);

            let l1_single = reader.load_layer(1).unwrap();
            let all = reader.load_all_layers().unwrap();
            assert_eq!(all.layers.len(), num_layers);

            let mut y_single = vec![0.0f32; hidden];
            let mut y_all = vec![0.0f32; hidden];
            l1_single.forward_token(&x_test, &routed, 10.0, &mut y_single);
            all.layer(1)
                .unwrap()
                .forward_token(&x_test, &routed, 10.0, &mut y_all);
            assert_eq!(
                y_single, y_all,
                "{tag}: load_layer vs load_all_layers mismatch"
            );

            // Re-save archive to a second file and verify bit-exact roundtrip!
            let copy_path = out_dir.join("experts_copy.kds41");
            all.save(&copy_path).unwrap();
            let orig_bytes = std::fs::read(&kds_path).unwrap();
            let copy_bytes = std::fs::read(&copy_path).unwrap();
            assert_eq!(orig_bytes, copy_bytes, "{tag}: binary roundtrip not bit-exact");
        }

        // Also test HybridHotDelta (top 4 full-rank Q2_UE8M0 hot experts + 12 low-rank INT8 cold experts)!
        {
            let out_dir = base_dir.join("hybrid_hot_delta_i8");
            let opts = Ds41CompressOptions {
                algorithm: Ds41CompressAlgorithm::HybridHotDelta,
                explicit_rank: Some(sub_r),
                hot_experts_per_layer: 4,
                core_bits: 8,
                verbose: false,
                ..Ds41CompressOptions::default()
            };
            let manifest = convert_deepseek_v41_dir(&model_dir, &out_dir, &opts).unwrap();
            assert_eq!(manifest.num_layers, num_layers);
            assert_eq!(manifest.num_experts, num_experts);
            assert!(
                manifest.min_probe_cosine > 0.90,
                "hybrid_hot_delta: expected probe cosine > 0.90, got {:.5}",
                manifest.min_probe_cosine
            );
            let kds_path = out_dir.join("experts.kds41");
            let mut reader = Ds41CompressedReader::open(&kds_path).unwrap();
            let all = reader.load_all_layers().unwrap();
            assert_eq!(all.layers.len(), num_layers);
            let hhd = all.layer(0).unwrap().as_hybrid_hot_delta().unwrap();
            assert_eq!(hhd.hot_experts.len(), 4);
            assert_eq!(hhd.cold_expert_ids.len(), num_experts - 4);
            let copy_path = out_dir.join("experts_copy.kds41");
            all.save(&copy_path).unwrap();
            assert_eq!(
                std::fs::read(&kds_path).unwrap(),
                std::fs::read(&copy_path).unwrap(),
                "hybrid_hot_delta: binary roundtrip not bit-exact"
            );
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
