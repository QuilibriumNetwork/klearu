//! DeepSeek-V4.1 Hot-Expert Manifest, Domain Expert Prune Mask, and Pre-Packed `.kdsx`
//! Expert Sidecar (`Q2_UE8M0` / `T158_UE8M0`).
//!
//! Provides three complementary disk/session optimizations:
//! 1. [`HotExpertManifest`] (~50–100 KB JSON): persists Zipfian `(layer_idx, expert_id, hits)`
//!    across sessions so background pre-warming populates the wired expert pool immediately on load.
//! 2. [`ExpertPruneMask`] (~50–100 KB JSON): domain-specialized keep-list restricting routing
//!    to the top-`keep_ratio` experts per layer (`is_expert_live`), with zero checkpoint duplication.
//! 3. [`Ds41SidecarWriter`] / [`Ds41SidecarReader`] (`KDSX0001` binary format): optional
//!    4096-byte-aligned pre-packed `Q2_UE8M0` or `T158_UE8M0` contiguous expert slabs on NVMe
//!    allowing single-syscall `F_NOCACHE` `pread` directly into wired Metal slabs with zero CPU
//!    repacking and ~1.9×–2.4× less NVMe traffic per miss.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{LlmError, Result};

// ============================================================================
// 1. Hot-Expert Manifest (Cross-Session Wired Pool Pre-Warming)
// ============================================================================

/// Single hot-expert hit-count record for cross-session persistence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotExpertEntry {
    pub layer_idx: usize,
    pub expert_id: usize,
    pub hits: u64,
}

/// Compact JSON manifest of Zipfian hot experts persisted across sessions (~50–100 KB).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HotExpertManifest {
    #[serde(default = "default_manifest_version")]
    pub version: u32,
    pub num_layers: usize,
    #[serde(default)]
    pub entries: Vec<HotExpertEntry>,
}

fn default_manifest_version() -> u32 {
    1
}

impl HotExpertManifest {
    pub fn new(num_layers: usize, entries: Vec<HotExpertEntry>) -> Self {
        Self {
            version: 1,
            num_layers,
            entries,
        }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let m: Self = serde_json::from_str(&raw)
            .map_err(|e| LlmError::InvalidConfig(format!("parse hot-expert manifest: {e}")))?;
        Ok(m)
    }

    /// Atomically write the hot-expert manifest JSON to `path`.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Exponentially decay existing hit counts (`decay in [0.0, 1.0]`) and add `other`'s counts,
    /// keeping up to `max_per_layer` top entries per layer.
    pub fn merge_counts(&mut self, other: &Self, decay: f32, max_per_layer: usize) {
        self.num_layers = self.num_layers.max(other.num_layers);
        let d = decay.clamp(0.0, 1.0) as f64;
        let mut map: HashMap<(usize, usize), u64> = HashMap::with_capacity(
            self.entries.len() + other.entries.len(),
        );
        for e in &self.entries {
            let scaled = ((e.hits as f64) * d).round() as u64;
            if scaled > 0 {
                *map.entry((e.layer_idx, e.expert_id)).or_insert(0) += scaled;
            }
        }
        for e in &other.entries {
            if e.hits > 0 {
                *map.entry((e.layer_idx, e.expert_id)).or_insert(0) += e.hits;
            }
        }
        let mut by_layer: BTreeMap<usize, Vec<(usize, u64)>> = BTreeMap::new();
        for ((l, eid), hits) in map {
            by_layer.entry(l).or_default().push((eid, hits));
        }
        let mut merged = Vec::new();
        for (l, mut vec) in by_layer {
            vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            vec.truncate(max_per_layer.max(1));
            for (eid, hits) in vec {
                merged.push(HotExpertEntry {
                    layer_idx: l,
                    expert_id: eid,
                    hits,
                });
            }
        }
        self.entries = merged;
    }

    /// Select up to `max_total` hot experts balanced round-robin across layers (at most
    /// `max_per_layer` per layer), ordered hottest-rank-first across all layers so even a
    /// partially completed background prewarm improves hit rates evenly across every layer!
    pub fn balanced_prewarm_order(
        &self,
        max_total: usize,
        max_per_layer: usize,
    ) -> Vec<(usize, usize, u64, usize)> {
        if max_total == 0 || max_per_layer == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let mut by_layer: BTreeMap<usize, Vec<(usize, u64)>> = BTreeMap::new();
        for e in &self.entries {
            by_layer
                .entry(e.layer_idx)
                .or_default()
                .push((e.expert_id, e.hits));
        }
        for vec in by_layer.values_mut() {
            vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            vec.truncate(max_per_layer);
        }
        // Interleave rank 0 across all layers, then rank 1 across all layers, etc.,
        // returning `(layer_idx, expert_id, hits, rank_in_layer)`.
        let mut out = Vec::with_capacity(max_total.min(self.entries.len()));
        let max_rank = by_layer.values().map(Vec::len).max().unwrap_or(0);
        for rank in 0..max_rank {
            for (&layer_idx, vec) in &by_layer {
                if let Some(&(eid, hits)) = vec.get(rank) {
                    out.push((layer_idx, eid, hits, rank));
                    if out.len() >= max_total {
                        return out;
                    }
                }
            }
        }
        out
    }
}

// ============================================================================
// 2. Domain-Specialized Expert Prune Mask (Zero-Disk Runtime Pruning)
// ============================================================================

/// Domain-specialized per-layer keep-list restricting MoE routing to live experts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertPruneMask {
    #[serde(default = "default_manifest_version")]
    pub version: u32,
    pub num_layers: usize,
    pub num_experts_per_layer: usize,
    pub keep_ratio: f32,
    #[serde(default)]
    pub source_manifest: Option<String>,
    /// `layers[l]` holds the sorted live expert IDs for layer `l`. Empty means all live.
    pub layers: Vec<Vec<usize>>,
}

/// O(1) runtime lookup table compiled from [`ExpertPruneMask`].
#[derive(Debug, Clone)]
pub struct CompiledExpertPruneMask {
    layers: Vec<Vec<bool>>,
    total_slots: usize,
    live_slots: usize,
}

impl CompiledExpertPruneMask {
    pub fn from_mask(mask: &ExpertPruneMask) -> Self {
        let n_exp = mask.num_experts_per_layer;
        let mut layers = Vec::with_capacity(mask.layers.len());
        let mut total_slots = 0usize;
        let mut live_slots = 0usize;
        for keep_list in &mask.layers {
            if keep_list.is_empty() || n_exp == 0 {
                layers.push(Vec::new());
            } else {
                let mut flags = vec![false; n_exp];
                for &eid in keep_list {
                    if eid < n_exp && !flags[eid] {
                        flags[eid] = true;
                        live_slots += 1;
                    }
                }
                total_slots += n_exp;
                layers.push(flags);
            }
        }
        Self {
            layers,
            total_slots,
            live_slots,
        }
    }

    /// Returns `true` if `(layer_idx, expert_id)` is allowed by this mask.
    #[inline]
    pub fn is_live(&self, layer_idx: usize, expert_id: usize) -> bool {
        let Some(layer_flags) = self.layers.get(layer_idx) else {
            return true;
        };
        if layer_flags.is_empty() {
            return true;
        }
        layer_flags.get(expert_id).copied().unwrap_or(false)
    }

    #[inline]
    pub fn layer_flags(&self, layer_idx: usize) -> Option<&[bool]> {
        self.layers
            .get(layer_idx)
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }

    #[inline]
    pub fn live_fraction(&self) -> f32 {
        if self.total_slots == 0 {
            1.0
        } else {
            self.live_slots as f32 / self.total_slots as f32
        }
    }
}

impl ExpertPruneMask {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let m: Self = serde_json::from_str(&raw)
            .map_err(|e| LlmError::InvalidConfig(format!("parse expert prune mask: {e}")))?;
        Ok(m)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn compile(&self) -> CompiledExpertPruneMask {
        CompiledExpertPruneMask::from_mask(self)
    }

    /// Build a domain-specialized prune mask ranking experts per layer by observed hot-manifest
    /// frequency first and checkpoint `e_score_correction_bias` prior second.
    pub fn build_from_manifest_and_biases(
        num_layers: usize,
        num_experts_per_layer: usize,
        keep_ratio: f32,
        min_keep_per_layer: usize,
        manifest: Option<&HotExpertManifest>,
        layer_biases: &[Option<Vec<f32>>],
        source_manifest: Option<String>,
    ) -> Self {
        let ratio = keep_ratio.clamp(0.05, 1.0);
        let keep_n = ((num_experts_per_layer as f32 * ratio).ceil() as usize)
            .max(min_keep_per_layer.max(1))
            .min(num_experts_per_layer);

        let mut hit_map: HashMap<(usize, usize), u64> = HashMap::new();
        if let Some(m) = manifest {
            for e in &m.entries {
                *hit_map.entry((e.layer_idx, e.expert_id)).or_insert(0) += e.hits;
            }
        }

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let bias_opt = layer_biases.get(l).and_then(Option::as_ref);
            let mut scored: Vec<(usize, u64, f32)> = (0..num_experts_per_layer)
                .map(|eid| {
                    let hits = hit_map.get(&(l, eid)).copied().unwrap_or(0);
                    let bias = bias_opt
                        .and_then(|b| b.get(eid).copied())
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0);
                    (eid, hits, bias)
                })
                .collect();
            scored.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut keep: Vec<usize> = scored.into_iter().take(keep_n).map(|(e, _, _)| e).collect();
            keep.sort_unstable();
            layers.push(keep);
        }

        Self {
            version: 1,
            num_layers,
            num_experts_per_layer,
            keep_ratio: ratio,
            source_manifest,
            layers,
        }
    }
}

/// Build an [`ExpertPruneMask`] directly from a DeepSeek-V4.1 checkpoint's router
/// `e_score_correction_bias` tensors + optional [`HotExpertManifest`] (reads < 1 MB from disk!).
#[cfg(feature = "native-io")]
pub fn build_prune_mask_from_checkpoint(
    model_dir: &Path,
    hot_manifest_path: Option<&Path>,
    keep_ratio: f32,
    min_keep_per_layer: Option<usize>,
) -> Result<ExpertPruneMask> {
    use crate::config::LlmConfig;
    use crate::weight::safetensors::SafeTensorsArchive;

    let config = LlmConfig::from_file(&model_dir.join("config.json"))?;
    let ds_cfg = config.deepseek_v41.clone().unwrap_or_default();
    let num_layers = config.num_layers;
    let num_experts = ds_cfg.n_routed_experts;
    let min_keep = min_keep_per_layer.unwrap_or_else(|| (ds_cfg.num_experts_per_tok * 2).max(16));

    let manifest = hot_manifest_path
        .map(HotExpertManifest::load)
        .transpose()?;

    let archive = SafeTensorsArchive::open_dir(model_dir)?;
    let mut layer_biases: Vec<Option<Vec<f32>>> = vec![None; num_layers];
    for name in archive.tensor_names() {
        let norm = name
            .strip_prefix("model.")
            .or_else(|| name.strip_prefix("language_model.model."))
            .unwrap_or(name);
        let Some(rest) = norm.strip_prefix("layers.") else {
            continue;
        };
        let Some(dot) = rest.find('.') else {
            continue;
        };
        let Ok(l_idx) = rest[..dot].parse::<usize>() else {
            continue;
        };
        if l_idx >= num_layers {
            continue;
        }
        let suf = &rest[dot + 1..];
        if suf.ends_with("e_score_correction_bias") {
            if let Ok(vals) = archive.tensor_to_f32(name) {
                layer_biases[l_idx] = Some(vals);
            }
        }
    }

    Ok(ExpertPruneMask::build_from_manifest_and_biases(
        num_layers,
        num_experts,
        keep_ratio,
        min_keep,
        manifest.as_ref(),
        &layer_biases,
        hot_manifest_path.map(|p| p.to_string_lossy().into_owned()),
    ))
}

// ============================================================================
// 3. Pre-Packed Contiguous Expert Sidecar (`KDSX0001` `.kdsq2` / `.kdst158`)
// ============================================================================

/// 8-byte magic header for pre-packed contiguous DeepSeek-V4.1 expert sidecars.
pub const KDSX_MAGIC: &[u8; 8] = b"KDSX0001";
const KDSX_ENTRY_BYTES: usize = 64;
const KDSX_DATA_ALIGN: u64 = 4096;

/// Quantized slab format stored inside a `.kdsx` pre-packed expert sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarFormat {
    /// 2.25-bpw `Q2_UE8M0` (4 weights/byte + block-32 UE8M0 scales).
    Q2,
    /// 1.85-bpw 1.58-bit ternary `T158_UE8M0` (5 trits/byte + block-32 UE8M0 scales).
    T158,
}

impl SidecarFormat {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "q2" | "q2_ue8m0" | "2bit" => Some(Self::Q2),
            "t158" | "t158_ue8m0" | "ternary" | "1.58" => Some(Self::T158),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q2 => "q2",
            Self::T158 => "t158",
        }
    }
}

/// JSON metadata header at the beginning of a `KDSX0001` expert sidecar file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ds41SidecarHeader {
    pub format_version: u32,
    pub format: SidecarFormat,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub table_offset: u64,
    pub data_offset: u64,
}

/// Fixed 64-byte index entry describing one pre-packed contiguous expert slab in a `.kdsx` file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ds41SidecarEntry {
    /// 4096-byte-aligned byte offset in the `.kdsx` file (`0` = absent / pruned).
    pub file_offset: u64,
    /// Exact byte size of the contiguous slab (weights + scales, 64-byte aligned).
    pub slab_bytes: u32,
    /// `[gate, up, down]` packed weight offsets inside the slab.
    pub w_offs: [u32; 3],
    /// `[gate, up, down]` packed weight byte lengths.
    pub w_lens: [u32; 3],
    /// `[gate, up, down]` UE8M0 scale offsets inside the slab.
    pub s_offs: [u32; 3],
    /// `[gate, up, down]` UE8M0 scale byte lengths.
    pub s_lens: [u32; 3],
}

impl Ds41SidecarEntry {
    fn encode(&self) -> [u8; KDSX_ENTRY_BYTES] {
        let mut buf = [0u8; KDSX_ENTRY_BYTES];
        buf[0..8].copy_from_slice(&self.file_offset.to_le_bytes());
        buf[8..12].copy_from_slice(&self.slab_bytes.to_le_bytes());
        for i in 0..3 {
            buf[12 + i * 4..16 + i * 4].copy_from_slice(&self.w_offs[i].to_le_bytes());
            buf[24 + i * 4..28 + i * 4].copy_from_slice(&self.w_lens[i].to_le_bytes());
            buf[36 + i * 4..40 + i * 4].copy_from_slice(&self.s_offs[i].to_le_bytes());
            buf[48 + i * 4..52 + i * 4].copy_from_slice(&self.s_lens[i].to_le_bytes());
        }
        buf
    }

    fn decode(buf: &[u8; KDSX_ENTRY_BYTES]) -> Self {
        let mut e = Self {
            file_offset: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            slab_bytes: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            ..Self::default()
        };
        for i in 0..3 {
            e.w_offs[i] = u32::from_le_bytes(buf[12 + i * 4..16 + i * 4].try_into().unwrap());
            e.w_lens[i] = u32::from_le_bytes(buf[24 + i * 4..28 + i * 4].try_into().unwrap());
            e.s_offs[i] = u32::from_le_bytes(buf[36 + i * 4..40 + i * 4].try_into().unwrap());
            e.s_lens[i] = u32::from_le_bytes(buf[48 + i * 4..52 + i * 4].try_into().unwrap());
        }
        e
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Thread-safe `F_NOCACHE` pre-packed expert sidecar reader (`pread` straight into Metal slabs!).
#[derive(Debug)]
pub struct Ds41SidecarReader {
    file: File,
    header: Ds41SidecarHeader,
    entries: Vec<Ds41SidecarEntry>,
}

impl Ds41SidecarReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != KDSX_MAGIC {
            return Err(LlmError::InvalidConfig(format!(
                "invalid .kdsx sidecar magic in {}",
                path.display()
            )));
        }
        let mut len_b = [0u8; 8];
        file.read_exact(&mut len_b)?;
        let hdr_len = u64::from_le_bytes(len_b) as usize;
        if hdr_len == 0 || hdr_len > 16 * 1024 * 1024 {
            return Err(LlmError::InvalidConfig(format!(
                "invalid .kdsx header length {hdr_len}"
            )));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)?;
        let header: Ds41SidecarHeader = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| LlmError::InvalidConfig(format!("parse .kdsx header: {e}")))?;

        let total_slots = header
            .num_layers
            .checked_mul(header.num_experts)
            .ok_or_else(|| LlmError::InvalidConfig("sidecar slot count overflow".into()))?;
        file.seek(SeekFrom::Start(header.table_offset))?;
        let mut table_raw = vec![0u8; total_slots * KDSX_ENTRY_BYTES];
        file.read_exact(&mut table_raw)?;
        let mut entries = Vec::with_capacity(total_slots);
        for chunk in table_raw.chunks_exact(KDSX_ENTRY_BYTES) {
            let arr: &[u8; KDSX_ENTRY_BYTES] = chunk.try_into().unwrap();
            entries.push(Ds41SidecarEntry::decode(arr));
        }

        // Apply macOS F_NOCACHE so streaming sidecar slabs never thrash OS UBC or trigger swap!
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            const F_NOCACHE: i32 = 48;
            extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
            }
        }

        Ok(Self {
            file,
            header,
            entries,
        })
    }

    #[inline]
    pub fn header(&self) -> &Ds41SidecarHeader {
        &self.header
    }

    #[inline]
    pub fn format(&self) -> SidecarFormat {
        self.header.format
    }

    #[inline]
    pub fn get_entry(&self, layer_idx: usize, expert_id: usize) -> Option<Ds41SidecarEntry> {
        if layer_idx >= self.header.num_layers || expert_id >= self.header.num_experts {
            return None;
        }
        let e = self.entries[layer_idx * self.header.num_experts + expert_id];
        if e.file_offset == 0 || e.slab_bytes == 0 {
            None
        } else {
            Some(e)
        }
    }

    /// Thread-safe single-syscall `pread` directly into `dst[0..entry.slab_bytes]`!
    #[cfg(unix)]
    pub fn pread_slab_into(&self, entry: &Ds41SidecarEntry, dst: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let need = entry.slab_bytes as usize;
        if dst.len() < need {
            return Err(LlmError::InvalidConfig(format!(
                "sidecar pread dst too small ({} < {need})",
                dst.len()
            )));
        }
        self.file.read_exact_at(&mut dst[..need], entry.file_offset)?;
        Ok(())
    }

    #[cfg(not(unix))]
    pub fn pread_slab_into(&self, entry: &Ds41SidecarEntry, dst: &mut [u8]) -> Result<()> {
        let _ = (entry, dst);
        Err(LlmError::InvalidConfig(
            "sidecar pread is only supported on Unix platforms".into(),
        ))
    }
}

/// Streaming writer producing a 4096-byte-aligned `KDSX0001` pre-packed expert sidecar.
pub struct Ds41SidecarWriter {
    writer: BufWriter<File>,
    header: Ds41SidecarHeader,
    entries: Vec<Ds41SidecarEntry>,
    cur_offset: u64,
    written_experts: usize,
}

impl Ds41SidecarWriter {
    pub fn create(
        path: &Path,
        format: SidecarFormat,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let total_slots = num_layers
            .checked_mul(num_experts)
            .ok_or_else(|| LlmError::InvalidConfig("sidecar slot count overflow".into()))?;
        let placeholder_hdr = Ds41SidecarHeader {
            format_version: 1,
            format,
            num_layers,
            num_experts,
            hidden_size,
            intermediate_size,
            table_offset: 0,
            data_offset: 0,
        };
        let hdr_len_est = serde_json::to_vec(&placeholder_hdr)?.len() + 64;
        let table_offset = align_up_u64(16 + hdr_len_est as u64, 64);
        let table_bytes = (total_slots as u64) * (KDSX_ENTRY_BYTES as u64);
        let data_offset = align_up_u64(table_offset + table_bytes, KDSX_DATA_ALIGN);

        let header = Ds41SidecarHeader {
            format_version: 1,
            format,
            num_layers,
            num_experts,
            hidden_size,
            intermediate_size,
            table_offset,
            data_offset,
        };
        let hdr_bytes = serde_json::to_vec(&header)?;
        if 16 + hdr_bytes.len() as u64 > table_offset {
            return Err(LlmError::InvalidConfig(
                "sidecar header exceeded reserved space".into(),
            ));
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        writer.write_all(KDSX_MAGIC)?;
        writer.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&hdr_bytes)?;
        let pad_to_data = (data_offset - (16 + hdr_bytes.len() as u64)) as usize;
        // Write zeroes up to `data_offset` (reserves space for index table).
        let zeros = vec![0u8; 64 * 1024];
        let mut rem = pad_to_data;
        while rem > 0 {
            let chunk = rem.min(zeros.len());
            writer.write_all(&zeros[..chunk])?;
            rem -= chunk;
        }

        Ok(Self {
            writer,
            header,
            entries: vec![Ds41SidecarEntry::default(); total_slots],
            cur_offset: data_offset,
            written_experts: 0,
        })
    }

    /// Write one pre-packed expert's 6 contiguous blobs (`gate, up, down` packed weights + UE8M0 scales).
    pub fn write_expert(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
        w_blobs: [&[u8]; 3],
        s_blobs: [&[u8]; 3],
    ) -> Result<usize> {
        if layer_idx >= self.header.num_layers || expert_id >= self.header.num_experts {
            return Err(LlmError::InvalidConfig(format!(
                "sidecar expert ({layer_idx}, {expert_id}) out of bounds"
            )));
        }
        // Build 64-byte-aligned slab matching Metal sub-buffer alignment rules.
        let mut w_offs = [0u32; 3];
        let mut w_lens = [0u32; 3];
        let mut s_offs = [0u32; 3];
        let mut s_lens = [0u32; 3];
        let mut cursor = 0usize;
        for i in 0..3 {
            w_offs[i] = cursor as u32;
            w_lens[i] = w_blobs[i].len() as u32;
            cursor = align_up_usize(cursor + w_blobs[i].len(), 64);
        }
        for i in 0..3 {
            s_offs[i] = cursor as u32;
            s_lens[i] = s_blobs[i].len() as u32;
            cursor = align_up_usize(cursor + s_blobs[i].len(), 64);
        }
        let slab_bytes = align_up_usize(cursor, 64);
        let mut slab = vec![0u8; slab_bytes];
        for i in 0..3 {
            let wo = w_offs[i] as usize;
            slab[wo..wo + w_blobs[i].len()].copy_from_slice(w_blobs[i]);
            let so = s_offs[i] as usize;
            slab[so..so + s_blobs[i].len()].copy_from_slice(s_blobs[i]);
        }

        // Pad to 4096-byte boundary before writing slab.
        let aligned_off = align_up_u64(self.cur_offset, KDSX_DATA_ALIGN);
        if aligned_off > self.cur_offset {
            let pad = (aligned_off - self.cur_offset) as usize;
            let z = vec![0u8; pad];
            self.writer.write_all(&z)?;
            self.cur_offset = aligned_off;
        }

        let file_offset = self.cur_offset;
        self.writer.write_all(&slab)?;
        self.cur_offset += slab_bytes as u64;

        let slot = layer_idx * self.header.num_experts + expert_id;
        self.entries[slot] = Ds41SidecarEntry {
            file_offset,
            slab_bytes: slab_bytes as u32,
            w_offs,
            w_lens,
            s_offs,
            s_lens,
        };
        self.written_experts += 1;
        Ok(slab_bytes)
    }

    /// Flush all slabs and write the final index table back into `table_offset`.
    pub fn finish(mut self) -> Result<(u64, usize)> {
        self.writer.flush()?;
        let total_bytes = self.cur_offset;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| LlmError::Io(e.into_error()))?;
        file.seek(SeekFrom::Start(self.header.table_offset))?;
        let mut tbl_writer = BufWriter::new(&mut file);
        for entry in &self.entries {
            tbl_writer.write_all(&entry.encode())?;
        }
        tbl_writer.flush()?;
        drop(tbl_writer);
        file.sync_all()?;
        Ok((total_bytes, self.written_experts))
    }
}

/// Summary report returned after building a `.kdsx` pre-packed expert sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ds41SidecarBuildReport {
    pub format: SidecarFormat,
    pub num_layers: usize,
    pub num_experts_per_layer: usize,
    pub written_experts: usize,
    pub total_bytes: u64,
    pub elapsed_secs: f64,
}

/// Helper: quantize an arbitrary f32 matrix `[out_f, in_f]` into MXFP4 bytes + UE8M0 scales
/// (used when building sidecars from non-MXFP4 checkpoints or synthetic test models).
#[cfg(feature = "native-io")]
fn quantize_f32_to_mxfp4_and_scales(
    weights: &[f32],
    out_f: usize,
    in_f: usize,
) -> (Vec<u8>, Vec<u8>) {
    let store = klearu_accel::fp8_mxfp4::MxFp4WeightStore::quantize_from_f32(weights, out_f, in_f);
    (store.packed, store.scales)
}

/// Zero-float MXFP4 -> Q2 packer (reusable across CPU/GPU builds).
#[cfg(feature = "native-io")]
pub fn pack_mxfp4_to_q2_vec(src: &[u8]) -> Vec<u8> {
    const NIB_TO_Q2: [u8; 16] = [
        2, 2, 2, 2, 2, 3, 3, 3,
        1, 1, 1, 1, 1, 0, 0, 0,
    ];
    let mut dst = vec![0u8; src.len() / 2];
    for (i, d) in dst.iter_mut().enumerate() {
        let b0 = src[2 * i];
        let b1 = src[2 * i + 1];
        let q0 = NIB_TO_Q2[(b0 & 0xF) as usize] | (NIB_TO_Q2[(b0 >> 4) as usize] << 2);
        let q1 = NIB_TO_Q2[(b1 & 0xF) as usize] | (NIB_TO_Q2[(b1 >> 4) as usize] << 2);
        *d = q0 | (q1 << 4);
    }
    dst
}

/// Zero-float row-major MXFP4 -> T158 (5 trits/byte) packer (reusable across CPU/GPU builds).
#[cfg(feature = "native-io")]
pub fn pack_mxfp4_to_t158_vec(src: &[u8], out_f: usize, in_f: usize) -> Vec<u8> {
    const NIB_TO_TRIT: [u8; 16] = [
        1, 1, 1, 2, 2, 2, 2, 2,
        1, 1, 1, 0, 0, 0, 0, 0,
    ];
    let src_row_b = in_f.div_ceil(2);
    let dst_row_b = in_f.div_ceil(5);
    let mut dst = vec![0u8; out_f * dst_row_b];
    for r in 0..out_f {
        let srow = &src[r * src_row_b..(r + 1) * src_row_b];
        let drow = &mut dst[r * dst_row_b..(r + 1) * dst_row_b];
        let read_trit = |c: usize| -> u8 {
            if c >= in_f {
                1
            } else {
                let b = srow[c >> 1];
                let nib = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                NIB_TO_TRIT[nib as usize]
            }
        };
        for out_b in 0..dst_row_b {
            let c0 = out_b * 5;
            drow[out_b] = read_trit(c0)
                + 3 * read_trit(c0 + 1)
                + 9 * read_trit(c0 + 2)
                + 27 * read_trit(c0 + 3)
                + 81 * read_trit(c0 + 4);
        }
    }
    dst
}

/// Stream a DeepSeek-V4.1 safetensors checkpoint expert-by-expert into a pre-packed `KDSX0001`
/// `.kdsq2` or `.kdst158` sidecar file (< 64 MB peak RAM!).
///
/// When `prune_mask` is supplied, only live experts in the mask are written (shrinking sidecar
/// size proportionally to `keep_ratio`!).
#[cfg(feature = "native-io")]
pub fn build_ds41_expert_sidecar(
    model_dir: &Path,
    out_path: &Path,
    format: SidecarFormat,
    max_layers: Option<usize>,
    prune_mask: Option<&ExpertPruneMask>,
    verbose: bool,
) -> Result<Ds41SidecarBuildReport> {
    use std::time::Instant;

    use crate::config::LlmConfig;
    use crate::weight::safetensors::{Dtype, SafeTensorsArchive};

    let t0 = Instant::now();
    let config = LlmConfig::from_file(&model_dir.join("config.json"))?;
    let ds_cfg = config.deepseek_v41.clone().unwrap_or_default();
    let hidden = config.hidden_size;
    let inter = ds_cfg.moe_intermediate_size;
    let num_experts = ds_cfg.n_routed_experts;
    let num_layers = max_layers.map_or(config.num_layers, |m| m.min(config.num_layers));
    let compiled_mask = prune_mask.map(ExpertPruneMask::compile);

    let archive = SafeTensorsArchive::open_dir(model_dir)?;

    #[derive(Default)]
    struct ExpNames {
        gate: Option<String>,
        up: Option<String>,
        down: Option<String>,
    }

    let mut layer_map: BTreeMap<usize, BTreeMap<usize, ExpNames>> = BTreeMap::new();
    for name in archive.tensor_names() {
        if name.ends_with("_scale")
            || name.ends_with("_scale_inv")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_inv")
        {
            continue;
        }
        let norm = name
            .strip_prefix("model.")
            .or_else(|| name.strip_prefix("language_model.model."))
            .unwrap_or(name);
        let Some(rest) = norm.strip_prefix("layers.") else {
            continue;
        };
        let Some(dot) = rest.find('.') else {
            continue;
        };
        let Ok(l_idx) = rest[..dot].parse::<usize>() else {
            continue;
        };
        if l_idx >= num_layers {
            continue;
        }
        let suf = &rest[dot + 1..];
        let Some(mlp_suf) = suf.strip_prefix("mlp.").or_else(|| suf.strip_prefix("ffn.")) else {
            continue;
        };
        let Some(exp_rest) = mlp_suf.strip_prefix("experts.") else {
            continue;
        };
        let Some(edot) = exp_rest.find('.') else {
            continue;
        };
        let Ok(eid) = exp_rest[..edot].parse::<usize>() else {
            continue;
        };
        if eid >= num_experts {
            continue;
        }
        let esuf = &exp_rest[edot + 1..];
        let entry = layer_map.entry(l_idx).or_default().entry(eid).or_default();
        if esuf == "w1.weight" || esuf == "gate_proj.weight" {
            entry.gate = Some(name.to_string());
        } else if esuf == "w3.weight" || esuf == "up_proj.weight" {
            entry.up = Some(name.to_string());
        } else if esuf == "w2.weight" || esuf == "down_proj.weight" {
            entry.down = Some(name.to_string());
        }
    }

    let load_mxfp4_pair = |tensor_name: &str, out_f: usize, in_f: usize| -> Result<(Vec<u8>, Vec<u8>)> {
        let tref = archive.mmap_tensor_ref(tensor_name)?;
        let scale_candidates = [
            format!("{tensor_name}_scale"),
            format!("{tensor_name}_scale_inv"),
            tensor_name.replace(".weight", ".weight_scale"),
            tensor_name.replace(".weight", ".weight_scale_inv"),
        ];
        if matches!(tref.dtype, Dtype::U8 | Dtype::I8)
            && tref.shape.len() == 2
            && tref.shape[0] == out_f
            && tref.shape[1] == in_f / 2
        {
            // Native MXFP4 checkpoint tensor: zero float dequantization!
            let packed = tref.raw_bytes().to_vec();
            tref.advise_dontneed();
            let mut scales_opt = None;
            for sc_name in &scale_candidates {
                if let Ok(sref) = archive.mmap_tensor_ref(sc_name) {
                    let sbytes = sref.raw_bytes().to_vec();
                    sref.advise_dontneed();
                    scales_opt = Some(sbytes);
                    break;
                }
            }
            let scales = scales_opt.unwrap_or_else(|| vec![127u8; out_f * in_f.div_ceil(32)]);
            Ok((packed, scales))
        } else {
            // Non-MXFP4 (e.g. BF16/F32 synthetic test checkpoint): quantize to MXFP4 first.
            let vals = archive.tensor_to_f32(tensor_name)?;
            tref.advise_dontneed();
            Ok(quantize_f32_to_mxfp4_and_scales(&vals, out_f, in_f))
        }
    };

    let pack_mat = |mxfp4: &[u8], out_f: usize, in_f: usize| -> Vec<u8> {
        match format {
            SidecarFormat::Q2 => pack_mxfp4_to_q2_vec(mxfp4),
            SidecarFormat::T158 => pack_mxfp4_to_t158_vec(mxfp4, out_f, in_f),
        }
    };

    let mut writer = Ds41SidecarWriter::create(out_path, format, num_layers, num_experts, hidden, inter)?;

    for (&l_idx, exp_map) in &layer_map {
        let mut layer_written = 0usize;
        for (&eid, names) in exp_map {
            if let Some(ref mask) = compiled_mask {
                if !mask.is_live(l_idx, eid) {
                    continue;
                }
            }
            let (Some(ref gn), Some(ref un), Some(ref dn)) = (&names.gate, &names.up, &names.down) else {
                continue;
            };
            let (g_fp4, g_s) = load_mxfp4_pair(gn, inter, hidden)?;
            let (u_fp4, u_s) = load_mxfp4_pair(un, inter, hidden)?;
            let (d_fp4, d_s) = load_mxfp4_pair(dn, hidden, inter)?;
            let g_p = pack_mat(&g_fp4, inter, hidden);
            let u_p = pack_mat(&u_fp4, inter, hidden);
            let d_p = pack_mat(&d_fp4, hidden, inter);
            writer.write_expert(l_idx, eid, [&g_p, &u_p, &d_p], [&g_s, &u_s, &d_s])?;
            layer_written += 1;
        }
        if verbose {
            eprintln!(
                "  sidecar({}) L{:02}/{}: wrote {} experts ({:.1}s)",
                format.as_str(),
                l_idx + 1,
                num_layers,
                layer_written,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let (total_bytes, written_experts) = writer.finish()?;
    Ok(Ds41SidecarBuildReport {
        format,
        num_layers,
        num_experts_per_layer: num_experts,
        written_experts,
        total_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hot_expert_manifest_merge_and_balanced_order() {
        let dir = std::env::temp_dir().join(format!("klearu_hot_manifest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("hot.json");

        let mut m1 = HotExpertManifest::new(
            3,
            vec![
                HotExpertEntry { layer_idx: 0, expert_id: 5, hits: 100 },
                HotExpertEntry { layer_idx: 0, expert_id: 2, hits: 50 },
                HotExpertEntry { layer_idx: 1, expert_id: 7, hits: 80 },
                HotExpertEntry { layer_idx: 2, expert_id: 1, hits: 40 },
            ],
        );
        let m2 = HotExpertManifest::new(
            3,
            vec![
                HotExpertEntry { layer_idx: 0, expert_id: 2, hits: 90 },
                HotExpertEntry { layer_idx: 1, expert_id: 3, hits: 120 },
            ],
        );
        m1.merge_counts(&m2, 0.5, 8);
        m1.save(&path).unwrap();
        let loaded = HotExpertManifest::load(&path).unwrap();
        let order = loaded.balanced_prewarm_order(6, 4);
        // Rank 0 across layers 0, 1, 2 must appear first (interleaved round-robin!).
        assert_eq!(order[0].0, 0);
        assert_eq!(order[0].1, 2); // 50*0.5 + 90 = 115 > 100*0.5 = 50
        assert_eq!(order[1].0, 1);
        assert_eq!(order[1].1, 3); // 120 > 40
        assert_eq!(order[2].0, 2);
        assert_eq!(order[2].1, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_expert_prune_mask_build_and_compile() {
        let manifest = HotExpertManifest::new(
            2,
            vec![
                HotExpertEntry { layer_idx: 0, expert_id: 3, hits: 50 },
                HotExpertEntry { layer_idx: 1, expert_id: 1, hits: 20 },
            ],
        );
        let biases = vec![
            Some(vec![0.1, 0.9, 0.2, -0.5, 0.4, 0.0]),
            Some(vec![0.8, -0.2, 0.3, 0.7, 0.1, 0.0]),
        ];
        let mask = ExpertPruneMask::build_from_manifest_and_biases(
            2,
            6,
            0.5,
            2,
            Some(&manifest),
            &biases,
            None,
        );
        // 50% of 6 = 3 experts per layer; manifest hit experts (0,3) and (1,1) MUST be kept!
        assert_eq!(mask.layers[0].len(), 3);
        assert!(mask.layers[0].contains(&3));
        assert!(mask.layers[0].contains(&1)); // top bias 0.9
        assert!(mask.layers[0].contains(&4)); // 2nd bias 0.4
        let compiled = mask.compile();
        assert!(compiled.is_live(0, 3));
        assert!(!compiled.is_live(0, 5));
        assert!((compiled.live_fraction() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_sidecar_write_and_pread_roundtrip() {
        let dir = std::env::temp_dir().join(format!("klearu_kdsx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("experts.kdsq2");

        let mut w = Ds41SidecarWriter::create(&path, SidecarFormat::Q2, 2, 4, 64, 32).unwrap();
        let g = vec![0xAAu8; 512];
        let u = vec![0xBBu8; 512];
        let d = vec![0xCCu8; 512];
        let gs = vec![127u8; 64];
        let us = vec![126u8; 64];
        let ds = vec![125u8; 64];
        let sb = w.write_expert(1, 2, [&g, &u, &d], [&gs, &us, &ds]).unwrap();
        let (tot, count) = w.finish().unwrap();
        assert_eq!(count, 1);
        assert!(tot >= sb as u64);

        let r = Ds41SidecarReader::open(&path).unwrap();
        assert_eq!(r.format(), SidecarFormat::Q2);
        assert!(r.get_entry(0, 0).is_none());
        let entry = r.get_entry(1, 2).expect("written expert must exist");
        assert_eq!(entry.slab_bytes as usize, sb);
        let mut buf = vec![0u8; sb];
        r.pread_slab_into(&entry, &mut buf).unwrap();
        assert_eq!(&buf[entry.w_offs[0] as usize..entry.w_offs[0] as usize + 512], &g[..]);
        assert_eq!(&buf[entry.w_offs[2] as usize..entry.w_offs[2] as usize + 512], &d[..]);
        assert_eq!(&buf[entry.s_offs[1] as usize..entry.s_offs[1] as usize + 64], &us[..]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
