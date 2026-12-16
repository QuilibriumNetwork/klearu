//! Pure-Rust GGUF (v2 / v3) binary reader and GGML tensor dequantizer.
//!
//! Supports unquantized (`F32`, `F16`, `BF16`), legacy block quants (`Q4_0`,
//! `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`), and K-quants (`Q2_K`, `Q3_K`, `Q4_K`,
//! `Q5_K`, `Q6_K`, `Q8_K`) used by Civitai / ComfyUI-GGUF diffusion checkpoints
//! (Krea 2, Flux, Wan) and Qwen3-VL text encoders.
//!
//! GGUF stores tensor `dims` in innermost-first order (`ne[0], ne[1], ...`),
//! opposite to PyTorch/safetensors row-major shape notation. This reader
//! reverses `dims` when producing `shape` while leaving the underlying flat
//! byte order untouched (which is identical to row-major).

use std::collections::HashMap;

use crate::error::{DiffusionError, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization / storage type IDs (matches `ggml_type` in llama.cpp).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            30 => Ok(Self::Bf16),
            other => Err(DiffusionError::Unsupported(format!(
                "unsupported GGML tensor type id {other}"
            ))),
        }
    }

    /// `(elements_per_block, bytes_per_block)`.
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
        }
    }

    /// Byte size required for `numel` elements.
    pub fn byte_size(self, numel: usize) -> Result<usize> {
        let (blk_elems, blk_bytes) = self.block_layout();
        if !numel.is_multiple_of(blk_elems) {
            return Err(DiffusionError::ShapeMismatch {
                expected: format!("element count divisible by {blk_elems} for {self:?}"),
                got: format!("{numel}"),
            });
        }
        Ok((numel / blk_elems) * blk_bytes)
    }
}

/// Parsed tensor directory entry inside a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Row-major (PyTorch/safetensors convention) shape.
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    /// Absolute byte range `[offset, end)` inside the file/mmap.
    pub offset: usize,
    pub end: usize,
}

/// Subset of GGUF scalar metadata useful for inferring model hyperparameters.
#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
}

/// Parsed GGUF header (zero tensor data copied).
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: usize,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

/// True if `bytes` begins with the 4-byte `GGUF` magic.
pub fn is_gguf_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == GGUF_MAGIC
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| DiffusionError::Layout("GGUF cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(DiffusionError::Layout(format!(
                "GGUF truncated at offset {} (needed {n} bytes, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| DiffusionError::Layout(format!("GGUF invalid UTF-8 string: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<Option<GgufMetaValue>> {
        match vtype {
            0 => Ok(Some(GgufMetaValue::U64(self.u8()? as u64))),
            1 => Ok(Some(GgufMetaValue::I64(self.i8()? as i64))),
            2 => Ok(Some(GgufMetaValue::U64(self.u16()? as u64))),
            3 => Ok(Some(GgufMetaValue::I64(self.i16()? as i64))),
            4 => Ok(Some(GgufMetaValue::U64(self.u32()? as u64))),
            5 => Ok(Some(GgufMetaValue::I64(self.i32()? as i64))),
            6 => Ok(Some(GgufMetaValue::F64(self.f32()? as f64))),
            7 => Ok(Some(GgufMetaValue::Bool(self.u8()? != 0))),
            8 => Ok(Some(GgufMetaValue::String(self.string()?))),
            9 => {
                // Array: elem_type (u32), len (u64), elems...
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                match elem_type {
                    0 | 1 | 7 => {
                        self.take(count)?;
                    }
                    2 | 3 => {
                        self.take(count * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.take(count * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.take(count * 8)?;
                    }
                    _ => {
                        for _ in 0..count {
                            self.read_value(elem_type)?;
                        }
                    }
                }
                Ok(None)
            }
            10 => Ok(Some(GgufMetaValue::U64(self.u64()?))),
            11 => Ok(Some(GgufMetaValue::I64(self.i64()?))),
            12 => Ok(Some(GgufMetaValue::F64(self.f64()?))),
            other => Err(DiffusionError::Layout(format!(
                "GGUF unknown metadata value type {other}"
            ))),
        }
    }
}

/// Parse a GGUF file header and tensor directory from an mmapped byte slice.
pub fn parse_gguf_header(buf: &[u8]) -> Result<GgufHeader> {
    let mut cur = Cursor::new(buf);
    let magic = cur.take(4)?;
    if magic != GGUF_MAGIC {
        return Err(DiffusionError::Layout("file is not a GGUF archive".into()));
    }
    let version = cur.u32()?;
    if version != 2 && version != 3 {
        return Err(DiffusionError::Unsupported(format!(
            "GGUF version {version} (expected 2 or 3)"
        )));
    }
    let tensor_count = cur.u64()? as usize;
    let kv_count = cur.u64()? as usize;

    let mut metadata = HashMap::new();
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = cur.string()?;
        let vtype = cur.u32()?;
        if let Some(val) = cur.read_value(vtype)? {
            if key == "general.alignment" {
                if let GgufMetaValue::U64(a) = val {
                    if a > 0 {
                        alignment = a as usize;
                    }
                }
            }
            metadata.insert(key, val);
        }
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.string()?;
        let n_dims = cur.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()? as usize);
        }
        // GGUF stores innermost dim first; reverse to match PyTorch/safetensors shape.
        dims.reverse();
        let ggml_type = GgmlType::from_u32(cur.u32()?)?;
        let rel_offset = cur.u64()? as usize;
        raw_tensors.push((name, dims, ggml_type, rel_offset));
    }

    let data_base = cur.pos.div_ceil(alignment) * alignment;
    let mut tensors = Vec::with_capacity(tensor_count);
    for (name, shape, ggml_type, rel_offset) in raw_tensors {
        let numel: usize = shape.iter().product();
        let byte_len = ggml_type.byte_size(numel)?;
        let offset = data_base
            .checked_add(rel_offset)
            .ok_or_else(|| DiffusionError::Layout("GGUF tensor offset overflow".into()))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| DiffusionError::Layout("GGUF tensor end overflow".into()))?;
        if end > buf.len() {
            return Err(DiffusionError::Layout(format!(
                "GGUF tensor {name:?} extends past EOF ({end} > {})",
                buf.len()
            )));
        }
        tensors.push(GgufTensorInfo {
            name,
            shape,
            ggml_type,
            offset,
            end,
        });
    }

    Ok(GgufHeader {
        version,
        alignment,
        metadata,
        tensors,
    })
}

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize a GGML-encoded byte slice into `expected_count` f32 elements.
pub fn dequantize_ggml_to_f32(
    bytes: &[u8],
    ggml_type: GgmlType,
    expected_count: usize,
) -> Result<Vec<f32>> {
    let want_bytes = ggml_type.byte_size(expected_count)?;
    if bytes.len() != want_bytes {
        return Err(DiffusionError::ShapeMismatch {
            expected: format!("{want_bytes} bytes ({ggml_type:?} x {expected_count})"),
            got: format!("{}", bytes.len()),
        });
    }
    let mut out = vec![0.0_f32; expected_count];
    match ggml_type {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Bf16 => {
            for (dst, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            for (blk, dst) in bytes.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    let x0 = (qs[j] & 0x0F) as i32 - 8;
                    let x1 = (qs[j] >> 4) as i32 - 8;
                    dst[j] = x0 as f32 * d;
                    dst[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk, dst) in bytes.chunks_exact(20).zip(out.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let m = f16_le(&blk[2..4]);
                let qs = &blk[4..20];
                for j in 0..16 {
                    dst[j] = (qs[j] & 0x0F) as f32 * d + m;
                    dst[j + 16] = (qs[j] >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, dst) in bytes.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = ((qs[j] & 0x0F) as u32 | xh0) as i32 - 16;
                    let x1 = ((qs[j] >> 4) as u32 | xh1) as i32 - 16;
                    dst[j] = x0 as f32 * d;
                    dst[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (blk, dst) in bytes.chunks_exact(24).zip(out.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let m = f16_le(&blk[2..4]);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                for j in 0..16 {
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (qs[j] & 0x0F) as u32 | xh0;
                    let x1 = (qs[j] >> 4) as u32 | xh1;
                    dst[j] = x0 as f32 * d + m;
                    dst[j + 16] = x1 as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk, dst) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                for j in 0..32 {
                    dst[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q2K => {
            for (blk, dst) in bytes.chunks_exact(84).zip(out.chunks_exact_mut(256)) {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_le(&blk[80..82]);
                let min = f16_le(&blk[82..84]);
                let mut is = 0usize;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for l in 0..16 {
                            dst[y] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for l in 0..16 {
                            dst[y] = dl * ((q[16 + l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            for (blk, dst) in bytes.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_le(&blk[108..110]);

                let a0 = u32::from_le_bytes(sc_raw[0..4].try_into().unwrap());
                let a1 = u32::from_le_bytes(sc_raw[4..8].try_into().unwrap());
                let tmp = u32::from_le_bytes(sc_raw[8..12].try_into().unwrap());
                let aux = [
                    (a0 & KMASK2) | ((tmp & KMASK1) << 4),
                    (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut scales = [0i8; 16];
                for (w_idx, word) in aux.iter().enumerate() {
                    let b = word.to_le_bytes();
                    for bi in 0..4 {
                        scales[w_idx * 4 + bi] = b[bi] as i8;
                    }
                }

                let mut is = 0usize;
                let mut m = 1u8;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            dst[y] = dl * qv as f32;
                            y += 1;
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[16 + l] >> shift) & 3) as i32
                                - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            dst[y] = dl * qv as f32;
                            y += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (blk, dst) in bytes.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                let d = f16_le(&blk[0..2]);
                let min = f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                let mut q_off = 0usize;
                for j in (0..256).step_by(64) {
                    let (sc1, m1_u) = get_scale_min_k4(is, scales);
                    let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let m1 = min * m1_u as f32;
                    let d2 = d * sc2 as f32;
                    let m2 = min * m2_u as f32;
                    for l in 0..32 {
                        dst[j + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
                    }
                    for l in 0..32 {
                        dst[j + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - m2;
                    }
                    q_off += 32;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for (blk, dst) in bytes.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                let d = f16_le(&blk[0..2]);
                let min = f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in (0..256).step_by(64) {
                    let (sc1, m1_u) = get_scale_min_k4(is, scales);
                    let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let m1 = min * m1_u as f32;
                    let d2 = d * sc2 as f32;
                    let m2 = min * m2_u as f32;
                    for l in 0..32 {
                        let lo = (qs[q_off + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[j + l] = d1 * lo as f32 - m1;
                    }
                    for l in 0..32 {
                        let hi = (qs[q_off + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[j + 32 + l] = d2 * hi as f32 - m2;
                    }
                    q_off += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, dst) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_le(&blk[208..210]);
                for half in 0..2 {
                    let n = half * 128;
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        dst[n + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        dst[n + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        dst[n + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        dst[n + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Q8K => {
            for (blk, dst) in bytes.chunks_exact(292).zip(out.chunks_exact_mut(256)) {
                let d = f32::from_le_bytes(blk[0..4].try_into().unwrap());
                let qs = &blk[4..260];
                for j in 0..256 {
                    dst[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid GGUF v3 binary buffer for unit tests.
    pub fn build_test_gguf(
        tensors: &[(&str, &[usize], GgmlType, &[u8])],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata kv: general.alignment
        let k = b"general.alignment";
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&32u32.to_le_bytes());

        let mut offsets = Vec::with_capacity(tensors.len());
        let mut rel = 0usize;
        for (name, shape, gtype, data) in tensors {
            let align_rel = rel.div_ceil(32) * 32;
            offsets.push(align_rel);
            rel = align_rel + data.len();
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            // GGUF writes dims reversed (innermost first).
            for &dim in shape.iter().rev() {
                buf.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            buf.extend_from_slice(&(*gtype as u32).to_le_bytes());
            buf.extend_from_slice(&(align_rel as u64).to_le_bytes());
        }

        let data_base = buf.len().div_ceil(32) * 32;
        buf.resize(data_base, 0);
        for ((_, _, _, data), off) in tensors.iter().zip(offsets) {
            let target = data_base + off;
            if buf.len() < target {
                buf.resize(target, 0);
            }
            buf.extend_from_slice(data);
        }
        buf
    }

    #[test]
    fn gguf_header_reverses_dims_and_dequantizes_q4_0_and_q8_0() {
        // Q8_0 block: d = 0.5, qs[i] = (i as i8) - 16
        let mut q8 = Vec::with_capacity(34);
        q8.extend_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        for i in 0..32 {
            q8.push((i as i8 - 16) as u8);
        }
        // Q4_0 block: d = 1.0, low nibble = 10 -> +2, high nibble = 6 -> -2
        let mut q4 = Vec::with_capacity(18);
        q4.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q4.extend(std::iter::repeat_n((6u8 << 4) | 10u8, 16));

        let raw = build_test_gguf(&[
            ("w_q8", &[2, 16], GgmlType::Q8_0, &q8),
            ("w_q4", &[32], GgmlType::Q4_0, &q4),
        ]);
        let hdr = parse_gguf_header(&raw).unwrap();
        assert_eq!(hdr.version, 3);
        assert_eq!(hdr.tensors.len(), 2);
        assert_eq!(hdr.tensors[0].shape, vec![2, 16]);
        let d8 = dequantize_ggml_to_f32(
            &raw[hdr.tensors[0].offset..hdr.tensors[0].end],
            GgmlType::Q8_0,
            32,
        )
        .unwrap();
        for i in 0..32 {
            assert!((d8[i] - (i as f32 - 16.0) * 0.5).abs() < 1e-5);
        }
        let d4 = dequantize_ggml_to_f32(
            &raw[hdr.tensors[1].offset..hdr.tensors[1].end],
            GgmlType::Q4_0,
            32,
        )
        .unwrap();
        for i in 0..16 {
            assert_eq!(d4[i], 2.0);
            assert_eq!(d4[i + 16], -2.0);
        }
    }

    #[test]
    fn ggml_k_quants_match_exact_hand_constructed_blocks() {
        // Q4_K: d=1.0, dmin=0.5, scale[0]=2, min[0]=1 -> d1=2.0, m1=0.5;
        // qs[0..32] = 0x53 -> low=3 -> 2*3 - 0.5 = 5.5; high=5, sc2=3, m2=2 -> 3*5 - 1.0 = 14.0
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q4k[4] = 2; // sc0
        q4k[5] = 3; // sc1
        q4k[8] = 1; // min0
        q4k[9] = 2; // min1
        for i in 0..32 {
            q4k[16 + i] = (5u8 << 4) | 3u8;
        }
        let out4k = dequantize_ggml_to_f32(&q4k, GgmlType::Q4K, 256).unwrap();
        assert!((out4k[0] - 5.5).abs() < 1e-4);
        assert!((out4k[31] - 5.5).abs() < 1e-4);
        assert!((out4k[32] - 14.0).abs() < 1e-4);
        assert!((out4k[63] - 14.0).abs() < 1e-4);

        // Q6_K: d=0.25, scales[0]=2, ql[0]=0x04, qh[0]=0x02 (bits0..1=2 -> 2<<4 | 4 = 36, 36-32=4)
        // => 0.25 * 2 * 4 = 2.0
        let mut q6k = vec![0u8; 210];
        q6k[0] = 0x04;
        q6k[128] = 0x02;
        q6k[192] = 2u8;
        q6k[208..210].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        let out6k = dequantize_ggml_to_f32(&q6k, GgmlType::Q6K, 256).unwrap();
        assert!((out6k[0] - 2.0).abs() < 1e-4, "got {}", out6k[0]);

        // Q5_K: d=1.0, dmin=0.0, sc0=1, qh[0]=0x01 (bit0 set -> +16), qs[0]=0x02 -> 18.0
        let mut q5k = vec![0u8; 176];
        q5k[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q5k[4] = 1;
        q5k[16] = 0x01;
        q5k[48] = 0x02;
        let out5k = dequantize_ggml_to_f32(&q5k, GgmlType::Q5K, 256).unwrap();
        assert!((out5k[0] - 18.0).abs() < 1e-4, "got {}", out5k[0]);

        // Q2_K & Q3_K & Q8_K finite smoke checks
        let mut q2k = vec![0u8; 84];
        q2k[0] = 0x12; // dl_scale=2, ml_scale=1
        q2k[16] = 0x03; // q=3
        q2k[80..82].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q2k[82..84].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        let out2k = dequantize_ggml_to_f32(&q2k, GgmlType::Q2K, 256).unwrap();
        assert!((out2k[0] - (2.0 * 3.0 - 0.5)).abs() < 1e-4, "got {}", out2k[0]);

        let mut q3k = vec![0u8; 110];
        q3k[0] = 0x01; // hmask bit0 set -> qv = 3 - 0 = 3
        q3k[32] = 0x03;
        q3k[96] = 0x01; // aux[0] low nibble=1, high bits=0 -> scale = 1 - 32 = -31
        q3k[108..110].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        let out3k = dequantize_ggml_to_f32(&q3k, GgmlType::Q3K, 256).unwrap();
        assert!((out3k[0] - (0.5 * -31.0 * 3.0)).abs() < 1e-4, "got {}", out3k[0]);

        let mut q8k = vec![0u8; 292];
        q8k[0..4].copy_from_slice(&0.25_f32.to_le_bytes());
        q8k[4] = (-8i8) as u8;
        let out8k = dequantize_ggml_to_f32(&q8k, GgmlType::Q8K, 256).unwrap();
        assert!((out8k[0] - (-2.0)).abs() < 1e-5);
    }
}
