use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use klearu_accel::fp8_mxfp4::{e4m3_to_f32, ue8m0_to_f32};

use crate::error::{LlmError, Result};

/// Metadata for a single tensor in a safetensors file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data_offset: usize,
    pub data_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    /// OCP 8-bit unsigned power-of-two block scale (`UE8M0`, safetensors `"F8_E8M0"`).
    F8E8M0,
    /// Packed OCP 4-bit MXFP4 (`E2M1`, 2 elements/byte, safetensors `"F4"` / `"F4_E2M1"`).
    F4E2M1,
    Bool,
    U8,
    I8,
    U16,
    I16,
    I32,
    I64,
    U32,
    U64,
}

impl Dtype {
    #[inline]
    pub fn elem_size_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::U16 | Self::I16 => 2,
            Self::F8E4M3
            | Self::F8E5M2
            | Self::F8E8M0
            | Self::F4E2M1
            | Self::Bool
            | Self::U8
            | Self::I8 => 1,
        }
    }
}

/// Convert an OCP FP8 `E5M2` byte to `f32`.
#[inline]
pub fn e5m2_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 2) & 0x1F;
    let mant = bits & 0x03;
    if exp == 31 {
        if mant == 0 {
            return if sign != 0 { f32::NEG_INFINITY } else { f32::INFINITY };
        }
        return f32::NAN;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0 / 65536.0)
    } else {
        let frac = 1.0 + (mant as f32) * 0.25;
        let shift = (exp as i32) - 15;
        let scale = f32::from_bits(((shift + 127) as u32) << 23);
        frac * scale
    };
    if sign != 0 { -val } else { val }
}

/// A memory-mapped safetensors file with an optional `F_NOCACHE` direct-I/O file handle
/// for high-bandwidth (`~7 GB/s`) parallel NVMe `pread` streaming without polluting the OS page cache.
pub struct SafeTensorsFile {
    _mmap: memmap2::Mmap,
    #[cfg(unix)]
    cached_file: Option<std::fs::File>,
    #[cfg(unix)]
    direct_file: Option<std::fs::File>,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
    raw: *const u8,
    raw_len: usize,
}

// Safety: Mmap is Send+Sync when the underlying file is not modified.
unsafe impl Send for SafeTensorsFile {}
unsafe impl Sync for SafeTensorsFile {}

impl SafeTensorsFile {
    /// Open and memory-map a safetensors file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        // Disable speculative OS sequential readahead on multi-GB sharded checkpoints so
        // touching scattered backbone tensors never faults surrounding routed experts or
        // Engram tables into host/unified memory!
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Random);
        }
        // Keep BOTH a cached file handle (for parallel NVMe -> OS UBC warmup feeding zero-copy
        // Metal `newBufferWithBytesNoCopy`) AND a dedicated `F_NOCACHE` handle (for slab fallback).
        #[cfg(unix)]
        let cached_file = Some(file);
        #[cfg(unix)]
        let direct_file = {
            let df = std::fs::File::open(path).ok();
            #[cfg(target_os = "macos")]
            if let Some(ref f) = df {
                use std::os::unix::io::AsRawFd;
                const F_NOCACHE: i32 = 48;
                extern "C" {
                    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                }
                unsafe {
                    let _ = fcntl(f.as_raw_fd(), F_NOCACHE, 1i32);
                }
            }
            df
        };

        if mmap.len() < 8 {
            return Err(LlmError::SafeTensors("File too small".into()));
        }

        // First 8 bytes: little-endian u64 = header length
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > mmap.len() {
            return Err(LlmError::SafeTensors("Invalid header length".into()));
        }

        let header_bytes = &mmap[8..8 + header_len];
        let header: serde_json::Value =
            serde_json::from_slice(header_bytes).map_err(|e| LlmError::SafeTensors(e.to_string()))?;

        let data_start = 8 + header_len;
        let mut tensors = HashMap::new();

        let obj = header
            .as_object()
            .ok_or_else(|| LlmError::SafeTensors("Header is not an object".into()))?;

        for (name, info) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype_str = info["dtype"]
                .as_str()
                .ok_or_else(|| LlmError::SafeTensors(format!("Missing dtype for {name}")))?;

            let dtype = match dtype_str {
                "F64" => Dtype::F64,
                "F32" => Dtype::F32,
                "F16" => Dtype::F16,
                "BF16" => Dtype::BF16,
                "F8_E4M3" => Dtype::F8E4M3,
                "F8_E5M2" => Dtype::F8E5M2,
                "F8_E8M0" | "UE8M0" | "E8M0" => Dtype::F8E8M0,
                "F4" | "F4_E2M1" | "FP4" => Dtype::F4E2M1,
                "BOOL" => Dtype::Bool,
                "U8" => Dtype::U8,
                "I8" => Dtype::I8,
                "U16" => Dtype::U16,
                "I16" => Dtype::I16,
                "I32" => Dtype::I32,
                "I64" => Dtype::I64,
                "U32" => Dtype::U32,
                "U64" => Dtype::U64,
                other => return Err(LlmError::UnsupportedDtype(other.to_string())),
            };

            let shape: Vec<usize> = info["shape"]
                .as_array()
                .ok_or_else(|| LlmError::SafeTensors(format!("Missing shape for {name}")))?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();

            let offsets = info["data_offsets"]
                .as_array()
                .ok_or_else(|| LlmError::SafeTensors(format!("Missing data_offsets for {name}")))?;

            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;

            tensors.insert(
                name.clone(),
                TensorInfo {
                    name: name.clone(),
                    dtype,
                    shape,
                    data_offset: start,
                    data_len: end - start,
                },
            );
        }

        let raw = mmap.as_ptr();
        let raw_len = mmap.len();

        Ok(Self {
            _mmap: mmap,
            #[cfg(unix)]
            cached_file,
            #[cfg(unix)]
            direct_file,
            data_start,
            tensors,
            raw,
            raw_len,
        })
    }

    /// Get metadata for all tensors.
    pub fn tensors(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }

    /// Get raw bytes for a tensor.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        let start = self.data_start + info.data_offset;
        let end = start + info.data_len;
        if end > self.raw_len {
            return Err(LlmError::SafeTensors(format!(
                "Tensor {name} data out of bounds"
            )));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.raw.add(start), info.data_len) })
    }

    /// Return zero-copy little-endian BF16 bytes if the tensor is stored as `BF16`,
    /// or `None` if it is another dtype.
    pub fn tensor_bf16_bytes(&self, name: &str) -> Result<Option<&[u8]>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        if info.dtype == Dtype::BF16 {
            Ok(Some(self.tensor_data(name)?))
        } else {
            Ok(None)
        }
    }

    /// Load tensor data as f32, converting from BF16/F16/FP8/int dtypes if needed.
    pub fn tensor_to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        let data = self.tensor_data(name)?;

        match info.dtype {
            Dtype::F64 => Ok(data
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                .collect()),
            Dtype::F32 => Ok(data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()),
            Dtype::BF16 => Ok(data
                .chunks_exact(2)
                .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect()),
            Dtype::F16 => Ok(data
                .chunks_exact(2)
                .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect()),
            Dtype::F8E4M3 => Ok(data.iter().map(|&b| e4m3_to_f32(b)).collect()),
            Dtype::F8E5M2 => Ok(data.iter().map(|&b| e5m2_to_f32(b)).collect()),
            Dtype::F8E8M0 => Ok(data.iter().map(|&b| ue8m0_to_f32(b)).collect()),
            Dtype::F4E2M1 => {
                let mut out = Vec::with_capacity(data.len() * 2);
                for &b in data {
                    out.push(klearu_accel::fp8_mxfp4::e2m1_to_f32(b & 0x0F));
                    out.push(klearu_accel::fp8_mxfp4::e2m1_to_f32((b >> 4) & 0x0F));
                }
                Ok(out)
            }
            Dtype::Bool | Dtype::U8 => Ok(data.iter().map(|&b| b as f32).collect()),
            Dtype::I8 => Ok(data.iter().map(|&b| (b as i8) as f32).collect()),
            Dtype::U16 => Ok(data
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32)
                .collect()),
            Dtype::I16 => Ok(data
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32)
                .collect()),
            Dtype::I32 => Ok(data
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32)
                .collect()),
            Dtype::I64 => Ok(data
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f32)
                .collect()),
            Dtype::U32 => Ok(data
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32)
                .collect()),
            Dtype::U64 => Ok(data
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as f32)
                .collect()),
        }
    }
}

/// Zero-copy memory-mapped handle to a single tensor inside a sharded safetensors file.
///
/// Designed for massive host-offloaded tables such as DeepSeek-V4.1's Engram N-gram
/// tables (~196B parameters / ~475 GiB on disk): reading a single row touches only the
/// corresponding OS page in $O(1)$ time without copying the table into RAM or VRAM.
#[derive(Clone)]
pub struct MmapTensorRef {
    file: Arc<SafeTensorsFile>,
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    byte_offset: usize,
    byte_len: usize,
}

impl std::fmt::Debug for MmapTensorRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapTensorRef")
            .field("name", &self.name)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl MmapTensorRef {
    /// Borrow the full raw byte slice directly from the memory-mapped file.
    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        let start = self.file.data_start + self.byte_offset;
        unsafe { std::slice::from_raw_parts(self.file.raw.add(start), self.byte_len) }
    }

    /// Stable shard identity token for grouping tensors backed by the same safetensors shard.
    #[inline]
    pub fn shard_id(&self) -> usize {
        Arc::as_ptr(&self.file) as usize
    }

    /// Exact `(file_byte_offset, byte_len)` of this tensor inside its backing safetensors file.
    #[inline]
    pub fn file_byte_range(&self) -> (usize, usize) {
        (self.file.data_start + self.byte_offset, self.byte_len)
    }

    /// Raw base pointer and total byte length of the underlying memory-mapped safetensors shard.
    #[inline]
    pub fn mmap_file_base_and_len(&self) -> (*const u8, usize) {
        (self.file.raw, self.file.raw_len)
    }

    /// Type-erased `Arc` keeping the underlying memory-mapped safetensors shard alive for
    /// zero-copy Metal `newBufferWithBytesNoCopy` weight buffers.
    #[inline]
    pub fn owner_arc(&self) -> Arc<dyn std::any::Any + Send + Sync> {
        Arc::clone(&self.file) as Arc<dyn std::any::Any + Send + Sync>
    }

    /// Check in ~1 µs via POSIX `mincore()` whether EVERY OS page covering
    /// `[file_offset .. file_offset + len]` is ALREADY resident in physical RAM (OS UBC).
    #[inline]
    pub fn is_range_resident_in_ram(&self, file_offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        #[cfg(unix)]
        {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            const PAGE_SIZE: usize = 16384;
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            const PAGE_SIZE: usize = 4096;

            let end = file_offset.saturating_add(len).min(self.file.raw_len);
            if end <= file_offset {
                return true;
            }
            let p_start = file_offset & !(PAGE_SIZE - 1);
            let p_end = (end + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            let span = p_end.saturating_sub(p_start);
            let n_pages = span / PAGE_SIZE;
            if n_pages == 0 {
                return true;
            }
            let addr = unsafe { self.file.raw.add(p_start) } as *const std::ffi::c_void;
            extern "C" {
                fn mincore(addr: *const std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
            }
            if n_pages <= 2048 {
                let mut vec = [0u8; 2048];
                let rc = unsafe { mincore(addr, span, vec.as_mut_ptr()) };
                if rc == 0 {
                    return vec[..n_pages].iter().all(|&b| (b & 1) != 0);
                }
            } else {
                let mut vec = vec![0u8; n_pages];
                let rc = unsafe { mincore(addr, span, vec.as_mut_ptr()) };
                if rc == 0 {
                    return vec.iter().all(|&b| (b & 1) != 0);
                }
            }
            false
        }
        #[cfg(not(unix))]
        {
            let _ = (file_offset, len);
            true
        }
    }

    /// Populate the OS Unified Buffer Cache for `[file_offset .. file_offset + len]` using
    /// high-throughput `pread` on the cached file descriptor (thread-safe across Rayon workers,
    /// ~7 GB/s NVMe -> clean file-backed UBC pages readable directly by Metal at 400 GB/s!).
    pub fn warm_ubc_range(&self, file_offset: usize, len: usize) -> std::io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        #[cfg(unix)]
        if let Some(ref f) = self.file.cached_file {
            use std::os::unix::fs::FileExt;
            use std::cell::RefCell;
            thread_local! {
                static WARM_SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; 2 * 1024 * 1024]);
            }
            return WARM_SCRATCH.with(|cell| {
                let mut buf = cell.borrow_mut();
                let mut done = 0usize;
                while done < len {
                    let chunk = (len - done).min(buf.len());
                    f.read_exact_at(&mut buf[..chunk], (file_offset + done) as u64)?;
                    done += chunk;
                }
                Ok(())
            });
        }
        let _ = (file_offset, len);
        Ok(())
    }

    /// Thread-safe lock-free `pread` of an arbitrary byte range `[file_offset .. file_offset + dst.len()]`
    /// directly from this tensor's backing safetensors file using `F_NOCACHE` direct NVMe I/O on macOS
    /// (bypassing OS page cache double-buffering and hitting ~7 GB/s across Rayon threads!).
    #[inline]
    pub fn pread_direct_range_into(&self, file_offset: usize, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        if let Some(ref f) = self.file.direct_file {
            use std::os::unix::fs::FileExt;
            return f.read_exact_at(dst, file_offset as u64);
        }
        if file_offset.saturating_add(dst.len()) > self.file.raw_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "mmap read out of bounds",
            ));
        }
        let src = unsafe { std::slice::from_raw_parts(self.file.raw.add(file_offset), dst.len()) };
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Read this entire tensor directly into `dst` via `F_NOCACHE` `pread` (zero OS page cache pollution).
    #[inline]
    pub fn pread_direct_into(&self, dst: &mut [u8]) -> std::io::Result<()> {
        let (off, len) = self.file_byte_range();
        if dst.len() != len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("pread_direct_into len mismatch: dst={} vs tensor={len}", dst.len()),
            ));
        }
        self.pread_direct_range_into(off, dst)
    }

    /// Advise the OS virtual-memory subsystem that strictly interior page-aligned ranges
    /// backing this tensor are no longer needed in host page cache (e.g., immediately after
    /// uploading a backbone tensor to GPU unified memory). Safe on read-only file-backed
    /// mappings; subsequent accesses fault cleanly back from disk if ever needed again.
    #[inline]
    pub fn advise_dontneed(&self) {
        #[cfg(unix)]
        {
            const PAGE_ALIGN: usize = 65536; // Superset of both 4 KiB (x86/Linux) and 16 KiB (Apple Silicon) pages
            if self.byte_len < PAGE_ALIGN * 2 {
                return;
            }
            let raw_start = unsafe { self.file.raw.add(self.file.data_start + self.byte_offset) } as usize;
            let raw_end = raw_start.saturating_add(self.byte_len);
            let aligned_start = (raw_start + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
            let aligned_end = raw_end & !(PAGE_ALIGN - 1);
            if aligned_end > aligned_start {
                const MADV_DONTNEED: i32 = 4; // POSIX / Linux / macOS Darwin `MADV_DONTNEED`
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                }
                unsafe {
                    let _ = madvise(
                        aligned_start as *mut std::ffi::c_void,
                        aligned_end - aligned_start,
                        MADV_DONTNEED,
                    );
                }
            }
        }
    }

    /// Advise the OS virtual-memory subsystem to asynchronously prefetch the page-aligned
    /// range covering this tensor from NVMe/disk (`MADV_WILLNEED`) without blocking, allowing
    /// upcoming routed experts to overlap SSD I/O with current-layer GPU compute.
    #[inline]
    pub fn advise_willneed(&self) {
        #[cfg(unix)]
        {
            if self.byte_len == 0 {
                return;
            }
            #[cfg(target_os = "macos")]
            const PAGE_ALIGN: usize = 16384; // Apple Silicon 16 KiB page (also multiple of 4 KiB x86_64)
            #[cfg(not(target_os = "macos"))]
            const PAGE_ALIGN: usize = 4096;

            let file_start = self.file.raw as usize;
            let file_end = file_start.saturating_add(self.file.raw_len);
            let raw_start =
                unsafe { self.file.raw.add(self.file.data_start + self.byte_offset) } as usize;
            let raw_end = raw_start.saturating_add(self.byte_len);
            let aligned_start = (raw_start & !(PAGE_ALIGN - 1)).max(file_start);
            let aligned_end = raw_end
                .saturating_add(PAGE_ALIGN - 1)
                .saturating_sub((raw_end.saturating_add(PAGE_ALIGN - 1)) % PAGE_ALIGN)
                .min(file_end);
            if aligned_end > aligned_start {
                const MADV_WILLNEED: i32 = 3; // POSIX / Linux / macOS Darwin `MADV_WILLNEED`
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                }
                unsafe {
                    let _ = madvise(
                        aligned_start as *mut std::ffi::c_void,
                        aligned_end - aligned_start,
                        MADV_WILLNEED,
                    );
                }
            }
        }
    }

    /// Number of rows (first dimension, or `0` if rank 0).
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Row width in elements (`shape[1..]` product).
    #[inline]
    pub fn row_elems(&self) -> usize {
        if self.shape.len() <= 1 {
            1
        } else {
            self.shape[1..].iter().product()
        }
    }

    /// Read and dequantize a single row `row_idx` into `dst[0..row_elems]` in $O(1)$ time.
    ///
    /// If `scale_ref` is provided (e.g., per-row or block-wise FP8/UE8M0 scale tensor),
    /// applies the matching scale factor on the fly.
    pub fn read_row_f32(&self, row_idx: usize, scale_ref: Option<&MmapTensorRef>, dst: &mut [f32]) {
        let cols = self.row_elems();
        debug_assert!(row_idx < self.num_rows());
        debug_assert_eq!(dst.len(), cols);
        let elem_bytes = self.dtype.elem_size_bytes();
        let row_bytes = cols * elem_bytes;
        let off = row_idx * row_bytes;
        let bytes = &self.raw_bytes()[off..off + row_bytes];

        match self.dtype {
            Dtype::BF16 => {
                for (i, ch) in bytes.chunks_exact(2).enumerate() {
                    dst[i] = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                }
            }
            Dtype::F16 => {
                for (i, ch) in bytes.chunks_exact(2).enumerate() {
                    dst[i] = half::f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                }
            }
            Dtype::F32 => {
                for (i, ch) in bytes.chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            Dtype::F8E4M3 => {
                for (i, &b) in bytes.iter().enumerate() {
                    dst[i] = e4m3_to_f32(b);
                }
            }
            Dtype::F8E5M2 => {
                for (i, &b) in bytes.iter().enumerate() {
                    dst[i] = e5m2_to_f32(b);
                }
            }
            Dtype::F8E8M0 => {
                for (i, &b) in bytes.iter().enumerate() {
                    dst[i] = ue8m0_to_f32(b);
                }
            }
            Dtype::I8 => {
                for (i, &b) in bytes.iter().enumerate() {
                    dst[i] = (b as i8) as f32;
                }
            }
            Dtype::U8 => {
                for (i, &b) in bytes.iter().enumerate() {
                    dst[i] = b as f32;
                }
            }
            _ => {
                dst.fill(0.0);
            }
        }

        if let Some(sc) = scale_ref {
            let s_rows = sc.num_rows();
            let s_cols = sc.row_elems();
            if s_rows > 0 && s_cols > 0 {
                let blk_r = self.num_rows().div_ceil(s_rows).max(1);
                let blk_c = cols.div_ceil(s_cols).max(1);
                let sr = (row_idx / blk_r).min(s_rows - 1);
                let sb = sc.dtype.elem_size_bytes();
                let s_raw = sc.raw_bytes();
                let s_row_off = sr * s_cols * sb;
                for (c, v) in dst.iter_mut().enumerate() {
                    let sc_idx = (c / blk_c).min(s_cols - 1);
                    let pos = s_row_off + sc_idx * sb;
                    let scale = match sc.dtype {
                        Dtype::U8 | Dtype::F8E8M0 => ue8m0_to_f32(s_raw[pos]),
                        Dtype::F32 => f32::from_le_bytes([
                            s_raw[pos],
                            s_raw[pos + 1],
                            s_raw[pos + 2],
                            s_raw[pos + 3],
                        ]),
                        Dtype::BF16 => half::bf16::from_bits(u16::from_le_bytes([
                            s_raw[pos],
                            s_raw[pos + 1],
                        ]))
                        .to_f32(),
                        Dtype::F16 => half::f16::from_bits(u16::from_le_bytes([
                            s_raw[pos],
                            s_raw[pos + 1],
                        ]))
                        .to_f32(),
                        _ => 1.0,
                    };
                    *v *= scale;
                }
            }
        }
    }
}

/// Multi-shard safetensors archive supporting both `model.safetensors.index.json`
/// and directory-scanned `*.safetensors` checkpoints with zero-copy mmap tensor refs.
pub struct SafeTensorsArchive {
    shards: Vec<Arc<SafeTensorsFile>>,
    tensor_to_shard: HashMap<String, usize>,
}

impl SafeTensorsArchive {
    /// Open all safetensors shards in `model_dir` (honoring `model.safetensors.index.json`
    /// when present so multi-hundred-shard checkpoints map cleanly).
    pub fn open_dir(model_dir: &Path) -> Result<Self> {
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            if let Ok(text) = std::fs::read_to_string(&index_path) {
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(wmap) = json.get("weight_map").and_then(|v| v.as_object()) {
                        let mut seen = std::collections::BTreeSet::new();
                        for val in wmap.values() {
                            if let Some(fname) = val.as_str() {
                                let p = model_dir.join(fname);
                                if p.exists() {
                                    seen.insert(p);
                                }
                            }
                        }
                        shard_paths.extend(seen);
                    }
                }
            }
        }

        if shard_paths.is_empty() {
            for entry in std::fs::read_dir(model_dir)? {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "safetensors") {
                    shard_paths.push(path);
                }
            }
            shard_paths.sort();
        }

        if shard_paths.is_empty() {
            return Err(LlmError::WeightLoad(
                "No .safetensors files found in model directory".into(),
            ));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_to_shard = HashMap::new();
        for (idx, path) in shard_paths.iter().enumerate() {
            let st = Arc::new(SafeTensorsFile::open(path)?);
            for name in st.tensors().keys() {
                tensor_to_shard.insert(name.clone(), idx);
            }
            shards.push(st);
        }

        Ok(Self {
            shards,
            tensor_to_shard,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_to_shard.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_to_shard.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let idx = *self.tensor_to_shard.get(name)?;
        self.shards[idx].tensors().get(name)
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let idx = *self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        self.shards[idx].tensor_data(name)
    }

    pub fn tensor_to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let idx = *self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        self.shards[idx].tensor_to_f32(name)
    }

    pub fn mmap_tensor_ref(&self, name: &str) -> Result<MmapTensorRef> {
        let idx = *self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
        let file = Arc::clone(&self.shards[idx]);
        let (t_name, t_dtype, t_shape, byte_offset, byte_len) = {
            let info = file
                .tensors()
                .get(name)
                .ok_or_else(|| LlmError::MissingWeight(name.to_string()))?;
            let start = file.data_start + info.data_offset;
            if start + info.data_len > file.raw_len {
                return Err(LlmError::SafeTensors(format!(
                    "Tensor {name} data out of bounds"
                )));
            }
            (
                info.name.clone(),
                info.dtype,
                info.shape.clone(),
                info.data_offset,
                info.data_len,
            )
        };
        Ok(MmapTensorRef {
            file,
            name: t_name,
            dtype: t_dtype,
            shape: t_shape,
            byte_offset,
            byte_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_parsing() {
        assert_eq!(Dtype::F32, Dtype::F32);
        assert_ne!(Dtype::F32, Dtype::BF16);
        assert_ne!(Dtype::F16, Dtype::BF16);
        assert_eq!(Dtype::F8E4M3.elem_size_bytes(), 1);
        assert_eq!(Dtype::U8.elem_size_bytes(), 1);
    }

    #[test]
    fn test_bf16_to_f32_conversion() {
        let original = 3.25f32;
        let bf = half::bf16::from_f32(original);
        let back = bf.to_f32();
        assert!((back - original).abs() < 0.02);
    }

    #[test]
    fn test_f16_to_f32_conversion() {
        let original = 1.5f32;
        let f = half::f16::from_f32(original);
        let back = f.to_f32();
        assert!((back - original).abs() < 1e-3);
    }

    #[test]
    fn test_f8_e8m0_and_f4_e2m1_safetensors_loading() {
        let header = serde_json::json!({
            "scales": {
                "dtype": "F8_E8M0",
                "shape": [1, 2],
                "data_offsets": [0, 2]
            },
            "weights_fp4": {
                "dtype": "F4_E2M1",
                "shape": [1, 2],
                "data_offsets": [2, 4]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut blob = Vec::new();
        blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&header_bytes);
        // UE8M0: 127 => 2^0 = 1.0, 128 => 2^1 = 2.0
        blob.extend_from_slice(&[127u8, 128u8]);
        // E2M1: 0x2 => 1.0, 0x3 => 1.5, 0xA => -1.0, 0x0 => 0.0
        blob.extend_from_slice(&[0x32u8, 0x0Au8]);

        let path = std::env::temp_dir().join(format!(
            "klearu_test_f8_e8m0_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let st = SafeTensorsFile::open(&path).expect("open F8_E8M0 safetensors");
        let s_info = &st.tensors()["scales"];
        assert_eq!(s_info.dtype, Dtype::F8E8M0);
        let scales = st.tensor_to_f32("scales").unwrap();
        assert_eq!(scales, vec![1.0f32, 2.0f32]);

        let w_info = &st.tensors()["weights_fp4"];
        assert_eq!(w_info.dtype, Dtype::F4E2M1);
        let w = st.tensor_to_f32("weights_fp4").unwrap();
        assert_eq!(w, vec![1.0f32, 1.5f32, -1.0f32, 0.0f32]);

        let _ = std::fs::remove_file(&path);
    }
}
