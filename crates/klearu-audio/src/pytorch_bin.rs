//! 100% Pure-Rust Zero-Dependency PyTorch `.bin` (`ZIP_STORED` / ZIP64 + Safe Pickle Tensor
//! Table VM), Unified [`TensorArchive`] (`safetensors` + `pytorch_model.bin`), and NumPy `.npy`
//! reader.
//!
//! Enables Klearu Audio (`BarkModel` and `PretrainedAudioCodec`) to load Hugging Face
//! checkpoints such as `suno/bark-small` (~1.68 GB `pytorch_model.bin`) and full `suno/bark`
//! (~4.49 GB ZIP64 `pytorch_model.bin`) **directly** alongside `model.safetensors`, as well as
//! official Bark speaker prompt `.npy` files (`speaker_embeddings/v2/en_speaker_*.npy`), with
//! zero Python dependencies and zero arbitrary Pickle code execution.

use std::collections::HashMap;

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::error::{AudioError, Result};

// ---------------------------------------------------------------------------
// Unified Tensor Dtype & Archive Abstraction (`safetensors` + `pytorch_model.bin`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    BF16,
    F16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
}

impl TensorDtype {
    #[inline]
    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 | Self::I16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::U8 => 1,
        }
    }

    #[inline]
    fn read_f32(self, raw: &[u8], byte_off: usize) -> f32 {
        match self {
            Self::F32 => f32::from_le_bytes([
                raw[byte_off],
                raw[byte_off + 1],
                raw[byte_off + 2],
                raw[byte_off + 3],
            ]),
            Self::BF16 => bf16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]).to_f32(),
            Self::F16 => f16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]).to_f32(),
            Self::F64 => f64::from_le_bytes([
                raw[byte_off],
                raw[byte_off + 1],
                raw[byte_off + 2],
                raw[byte_off + 3],
                raw[byte_off + 4],
                raw[byte_off + 5],
                raw[byte_off + 6],
                raw[byte_off + 7],
            ]) as f32,
            Self::I64 => i64::from_le_bytes([
                raw[byte_off],
                raw[byte_off + 1],
                raw[byte_off + 2],
                raw[byte_off + 3],
                raw[byte_off + 4],
                raw[byte_off + 5],
                raw[byte_off + 6],
                raw[byte_off + 7],
            ]) as f32,
            Self::I32 => i32::from_le_bytes([
                raw[byte_off],
                raw[byte_off + 1],
                raw[byte_off + 2],
                raw[byte_off + 3],
            ]) as f32,
            Self::I16 => i16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]) as f32,
            Self::I8 => (raw[byte_off] as i8) as f32,
            Self::U8 => raw[byte_off] as f32,
        }
    }

    #[inline]
    fn read_bf16(self, raw: &[u8], byte_off: usize) -> bf16 {
        match self {
            Self::BF16 => bf16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]),
            other => bf16::from_f32(other.read_f32(raw, byte_off)),
        }
    }
}

/// Unified read-only tensor archive supporting both Hugging Face `model.safetensors` and
/// `pytorch_model.bin` (PyTorch ZIP_STORED / ZIP64 archive) without copying the full file.
pub enum TensorArchive<'a> {
    Safetensors(SafeTensors<'a>),
    PyTorch(PyTorchArchive<'a>),
}

impl<'a> TensorArchive<'a> {
    pub fn from_safetensors_bytes(bytes: &'a [u8]) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| AudioError::Safetensors(e.to_string()))?;
        Ok(Self::Safetensors(st))
    }

    pub fn from_pytorch_bytes(bytes: &'a [u8]) -> Result<Self> {
        let pt = PyTorchArchive::from_bytes(bytes)?;
        Ok(Self::PyTorch(pt))
    }

    pub fn names(&self) -> Vec<String> {
        match self {
            Self::Safetensors(st) => st.names().into_iter().cloned().collect(),
            Self::PyTorch(pt) => pt.names().into_iter().map(str::to_string).collect(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        match self {
            Self::Safetensors(st) => st.tensor(name).is_ok(),
            Self::PyTorch(pt) => pt.has(name),
        }
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Self::Safetensors(st) => {
                let view = st
                    .tensor(name)
                    .map_err(|e| AudioError::Safetensors(format!("missing tensor `{name}`: {e}")))?;
                Ok(view.shape().to_vec())
            }
            Self::PyTorch(pt) => pt.shape(name),
        }
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match self {
            Self::Safetensors(st) => {
                let view = st
                    .tensor(name)
                    .map_err(|e| AudioError::Safetensors(format!("missing tensor `{name}`: {e}")))?;
                let shape = view.shape().to_vec();
                let n_elems: usize = shape.iter().product();
                let raw = view.data();
                let dtype = map_st_dtype(name, view.dtype())?;
                let es = dtype.elem_size();
                if raw.len() != n_elems * es {
                    return Err(AudioError::Safetensors(format!(
                        "tensor `{name}` byte length mismatch (expected {}, got {})",
                        n_elems * es,
                        raw.len()
                    )));
                }
                let mut out = Vec::with_capacity(n_elems);
                for i in 0..n_elems {
                    out.push(dtype.read_f32(raw, i * es));
                }
                Ok((out, shape))
            }
            Self::PyTorch(pt) => pt.load_f32(name),
        }
    }

    pub fn load_bf16(&self, name: &str) -> Result<(Vec<bf16>, Vec<usize>)> {
        match self {
            Self::Safetensors(st) => {
                let view = st
                    .tensor(name)
                    .map_err(|e| AudioError::Safetensors(format!("missing tensor `{name}`: {e}")))?;
                let shape = view.shape().to_vec();
                let n_elems: usize = shape.iter().product();
                let raw = view.data();
                let dtype = map_st_dtype(name, view.dtype())?;
                let es = dtype.elem_size();
                if raw.len() != n_elems * es {
                    return Err(AudioError::Safetensors(format!(
                        "tensor `{name}` byte length mismatch (expected {}, got {})",
                        n_elems * es,
                        raw.len()
                    )));
                }
                let mut out = Vec::with_capacity(n_elems);
                for i in 0..n_elems {
                    out.push(dtype.read_bf16(raw, i * es));
                }
                Ok((out, shape))
            }
            Self::PyTorch(pt) => pt.load_bf16(name),
        }
    }
}

fn map_st_dtype(name: &str, dt: StDtype) -> Result<TensorDtype> {
    match dt {
        StDtype::F32 => Ok(TensorDtype::F32),
        StDtype::BF16 => Ok(TensorDtype::BF16),
        StDtype::F16 => Ok(TensorDtype::F16),
        StDtype::F64 => Ok(TensorDtype::F64),
        StDtype::I64 => Ok(TensorDtype::I64),
        StDtype::I32 => Ok(TensorDtype::I32),
        StDtype::I16 => Ok(TensorDtype::I16),
        StDtype::I8 => Ok(TensorDtype::I8),
        StDtype::U8 | StDtype::BOOL => Ok(TensorDtype::U8),
        other => Err(AudioError::Safetensors(format!(
            "tensor `{name}` unsupported dtype {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency ZIP / ZIP64 (`STORED`, method 0) Reader
// ---------------------------------------------------------------------------

#[inline]
fn le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Read-only view of uncompressed (`STORED`) entries inside a ZIP or ZIP64 archive (such as
/// PyTorch `pytorch_model.bin` or NumPy uncompressed `.npz` files).
pub struct ZipStoredArchive<'a> {
    data: &'a [u8],
    entries: HashMap<String, (usize, usize)>, // name -> (byte_offset, byte_len)
}

impl<'a> ZipStoredArchive<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        const EOCD_SIG: u32 = 0x0605_4b50;
        const ZIP64_LOC_SIG: u32 = 0x0706_4b50;
        const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
        const CD_SIG: u32 = 0x0201_4b50;
        const LFH_SIG: u32 = 0x0403_4b50;

        if data.len() < 22 {
            return Err(AudioError::Safetensors(
                "file is too small to be a valid PyTorch ZIP archive".to_string(),
            ));
        }

        let search_start = data.len().saturating_sub(22 + 65_535);
        let mut eocd_pos: Option<usize> = None;
        let mut pos = data.len() - 22;
        loop {
            if le_u32(data, pos) == EOCD_SIG {
                let comment_len = le_u16(data, pos + 20) as usize;
                if pos + 22 + comment_len == data.len() {
                    eocd_pos = Some(pos);
                    break;
                }
            }
            if pos == search_start {
                break;
            }
            pos -= 1;
        }
        let eocd_pos = eocd_pos.ok_or_else(|| {
            AudioError::Safetensors(
                "PyTorch archive missing ZIP End-of-Central-Directory record".to_string(),
            )
        })?;

        let mut total_entries = le_u16(data, eocd_pos + 10) as u64;
        let mut cd_size = le_u32(data, eocd_pos + 12) as u64;
        let mut cd_offset = le_u32(data, eocd_pos + 16) as u64;

        // Check for ZIP64 EOCD Locator immediately preceding EOCD (required for files > 4 GiB,
        // such as full `suno/bark/pytorch_model.bin` at ~4.49 GB).
        if eocd_pos >= 20 && le_u32(data, eocd_pos - 20) == ZIP64_LOC_SIG {
            let z64_off = le_u64(data, eocd_pos - 12);
            let z64_off_usize = usize::try_from(z64_off).map_err(|_| {
                AudioError::Safetensors("ZIP64 EOCD offset exceeds address space".to_string())
            })?;
            if z64_off_usize + 56 <= data.len() && le_u32(data, z64_off_usize) == ZIP64_EOCD_SIG {
                total_entries = le_u64(data, z64_off_usize + 32);
                cd_size = le_u64(data, z64_off_usize + 40);
                cd_offset = le_u64(data, z64_off_usize + 48);
            }
        }

        let cd_start = usize::try_from(cd_offset).map_err(|_| {
            AudioError::Safetensors("ZIP central directory offset exceeds usize".to_string())
        })?;
        let cd_len = usize::try_from(cd_size).map_err(|_| {
            AudioError::Safetensors("ZIP central directory size exceeds usize".to_string())
        })?;
        let cd_end = cd_start.checked_add(cd_len).ok_or_else(|| {
            AudioError::Safetensors("ZIP central directory bounds overflow".to_string())
        })?;
        if cd_end > data.len() {
            return Err(AudioError::Safetensors(format!(
                "ZIP central directory [{cd_start}..{cd_end}] exceeds file length {}",
                data.len()
            )));
        }

        let mut entries = HashMap::with_capacity(total_entries.min(65_536) as usize);
        let mut cursor = cd_start;
        for _ in 0..total_entries {
            if cursor + 46 > cd_end {
                break;
            }
            if le_u32(data, cursor) != CD_SIG {
                return Err(AudioError::Safetensors(format!(
                    "corrupt ZIP central directory signature at offset {cursor}"
                )));
            }
            let comp_method = le_u16(data, cursor + 10);
            let comp_size = le_u32(data, cursor + 20) as u64;
            let mut uncomp_size = le_u32(data, cursor + 24) as u64;
            let name_len = le_u16(data, cursor + 28) as usize;
            let extra_len = le_u16(data, cursor + 30) as usize;
            let comment_len = le_u16(data, cursor + 32) as usize;
            let mut lfh_offset = le_u32(data, cursor + 42) as u64;

            let name_start = cursor + 46;
            let extra_start = name_start + name_len;
            let next_cursor = extra_start + extra_len + comment_len;
            if next_cursor > cd_end {
                return Err(AudioError::Safetensors(
                    "ZIP central directory entry truncated".to_string(),
                ));
            }
            let name = String::from_utf8_lossy(&data[name_start..extra_start]).into_owned();

            // Parse ZIP64 Extended Information Extra Field (header ID = 0x0001).
            if uncomp_size == 0xFFFF_FFFF
                || comp_size == 0xFFFF_FFFF
                || lfh_offset == 0xFFFF_FFFF
            {
                let mut ep = extra_start;
                let extra_end = extra_start + extra_len;
                while ep + 4 <= extra_end {
                    let hdr_id = le_u16(data, ep);
                    let field_len = le_u16(data, ep + 2) as usize;
                    let field_start = ep + 4;
                    let field_end = (field_start + field_len).min(extra_end);
                    if hdr_id == 0x0001 {
                        let mut fp = field_start;
                        if uncomp_size == 0xFFFF_FFFF && fp + 8 <= field_end {
                            uncomp_size = le_u64(data, fp);
                            fp += 8;
                        }
                        if comp_size == 0xFFFF_FFFF && fp + 8 <= field_end {
                            let _ = le_u64(data, fp);
                            fp += 8;
                        }
                        if lfh_offset == 0xFFFF_FFFF && fp + 8 <= field_end {
                            lfh_offset = le_u64(data, fp);
                        }
                        break;
                    }
                    ep = field_end;
                }
            }

            if !name.ends_with('/') {
                if comp_method != 0 {
                    return Err(AudioError::Safetensors(format!(
                        "ZIP entry `{name}` uses unsupported compression method {comp_method} (PyTorch checkpoints use uncompressed STORED=0)"
                    )));
                }
                let lfh = usize::try_from(lfh_offset).map_err(|_| {
                    AudioError::Safetensors(format!("entry `{name}` offset exceeds usize"))
                })?;
                if lfh + 30 > data.len() || le_u32(data, lfh) != LFH_SIG {
                    return Err(AudioError::Safetensors(format!(
                        "corrupt ZIP local file header for `{name}` at offset {lfh}"
                    )));
                }
                let lfh_name_len = le_u16(data, lfh + 26) as usize;
                let lfh_extra_len = le_u16(data, lfh + 28) as usize;
                let payload_start = lfh + 30 + lfh_name_len + lfh_extra_len;
                let payload_len = usize::try_from(uncomp_size).map_err(|_| {
                    AudioError::Safetensors(format!("entry `{name}` size exceeds usize"))
                })?;
                let payload_end = payload_start.checked_add(payload_len).ok_or_else(|| {
                    AudioError::Safetensors(format!("entry `{name}` payload bounds overflow"))
                })?;
                if payload_end > data.len() {
                    return Err(AudioError::Safetensors(format!(
                        "ZIP entry `{name}` payload [{payload_start}..{payload_end}] exceeds file length {}",
                        data.len()
                    )));
                }
                entries.insert(name, (payload_start, payload_len));
            }
            cursor = next_cursor;
        }

        Ok(Self { data, entries })
    }

    pub fn entry_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<&'a [u8]> {
        let &(off, len) = self.entries.get(name)?;
        Some(&self.data[off..off + len])
    }
}

// ---------------------------------------------------------------------------
// Safe Pure-Rust PyTorch Pickle VM (`data.pkl` -> Tensor Metadata Map)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PyTorchTensorMeta {
    pub storage_key: String,
    pub dtype: TensorDtype,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum PickleVal {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PickleVal>),
    List(Vec<PickleVal>),
    Dict(Vec<(PickleVal, PickleVal)>),
    Global(String, String),
    Storage {
        dtype: TensorDtype,
        key: String,
    },
    Tensor(PyTorchTensorMeta),
}

impl PickleVal {
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Int(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize_vec(&self) -> Option<Vec<usize>> {
        match self {
            Self::Tuple(v) | Self::List(v) => v.iter().map(Self::as_usize).collect(),
            _ => None,
        }
    }
}

fn storage_class_to_dtype(name: &str) -> Option<TensorDtype> {
    match name {
        "FloatStorage" | "float32" => Some(TensorDtype::F32),
        "BFloat16Storage" | "bfloat16" => Some(TensorDtype::BF16),
        "HalfStorage" | "float16" => Some(TensorDtype::F16),
        "DoubleStorage" | "float64" => Some(TensorDtype::F64),
        "LongStorage" | "int64" => Some(TensorDtype::I64),
        "IntStorage" | "int32" => Some(TensorDtype::I32),
        "ShortStorage" | "int16" => Some(TensorDtype::I16),
        "CharStorage" | "int8" => Some(TensorDtype::I8),
        "ByteStorage" | "BoolStorage" | "uint8" | "bool" | "UntypedStorage" => {
            Some(TensorDtype::U8)
        }
        _ => None,
    }
}

fn decode_signed_le_bigint(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let neg = (bytes[bytes.len() - 1] & 0x80) != 0;
    let mut acc: u64 = if neg { u64::MAX } else { 0 };
    for (i, &b) in bytes.iter().take(8).enumerate() {
        let mask = !(0xFFu64 << (i * 8));
        acc = (acc & mask) | ((b as u64) << (i * 8));
    }
    acc as i64
}

fn read_line<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a str> {
    let start = *pos;
    while *pos < buf.len() && buf[*pos] != b'\n' {
        *pos += 1;
    }
    if *pos >= buf.len() {
        return Err(AudioError::Safetensors(
            "unexpected EOF reading pickle text line".to_string(),
        ));
    }
    let slice = &buf[start..*pos];
    *pos += 1; // skip '\n'
    let s = std::str::from_utf8(slice).unwrap_or("");
    Ok(s.trim_end_matches('\r'))
}

fn read_exact<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| AudioError::Safetensors("pickle read overflow".to_string()))?;
    if end > buf.len() {
        return Err(AudioError::Safetensors(format!(
            "unexpected EOF in pickle stream (need {n} bytes at offset {})",
            *pos
        )));
    }
    let s = &buf[*pos..end];
    *pos = end;
    Ok(s)
}

fn pop_to_mark(stack: &mut Vec<PickleVal>) -> Result<Vec<PickleVal>> {
    let mark_idx = stack
        .iter()
        .rposition(|v| matches!(v, PickleVal::Mark))
        .ok_or_else(|| AudioError::Safetensors("pickle stack missing MARK".to_string()))?;
    let items = stack.split_off(mark_idx + 1);
    stack.pop(); // remove Mark
    Ok(items)
}

fn eval_reduce(callable: PickleVal, args: PickleVal) -> PickleVal {
    let arg_list = match args {
        PickleVal::Tuple(v) => v,
        other => vec![other],
    };
    if let PickleVal::Global(ref module, ref name) = callable {
        match (module.as_str(), name.as_str()) {
            ("collections", "OrderedDict") => {
                if let Some(PickleVal::List(pairs)) = arg_list.first() {
                    let mut out = Vec::with_capacity(pairs.len());
                    for p in pairs {
                        if let PickleVal::Tuple(kv) | PickleVal::List(kv) = p {
                            if kv.len() == 2 {
                                out.push((kv[0].clone(), kv[1].clone()));
                            }
                        }
                    }
                    return PickleVal::Dict(out);
                }
                return PickleVal::Dict(Vec::new());
            }
            ("torch._utils", "_rebuild_tensor_v2" | "_rebuild_tensor") => {
                if arg_list.len() >= 4 {
                    if let PickleVal::Storage { dtype, ref key } = arg_list[0] {
                        let storage_offset = arg_list[1].as_usize().unwrap_or(0);
                        let shape = arg_list[2].as_usize_vec().unwrap_or_default();
                        let stride = arg_list[3].as_usize_vec().unwrap_or_default();
                        return PickleVal::Tensor(PyTorchTensorMeta {
                            storage_key: key.clone(),
                            dtype,
                            storage_offset,
                            shape,
                            stride,
                        });
                    }
                }
            }
            ("torch._utils", "_rebuild_parameter" | "_rebuild_parameter_with_state")
            | ("torch.nn.parameter", "Parameter") => {
                if let Some(first) = arg_list.into_iter().next() {
                    return first;
                }
            }
            ("torch.storage", "_TypedStorage") => {
                // `_TypedStorage(wrap_storage=..., dtype=...)`
                if arg_list.len() >= 2 {
                    if let PickleVal::Storage { ref key, .. } = arg_list[0] {
                        let dt = match &arg_list[1] {
                            PickleVal::Global(_, n) => storage_class_to_dtype(n),
                            PickleVal::Str(s) => storage_class_to_dtype(s),
                            _ => None,
                        }
                        .unwrap_or(TensorDtype::F32);
                        return PickleVal::Storage {
                            dtype: dt,
                            key: key.clone(),
                        };
                    }
                }
            }
            ("_codecs", "encode") => {
                if let Some(PickleVal::Str(s)) = arg_list.first() {
                    return PickleVal::Bytes(s.as_bytes().to_vec());
                }
            }
            _ => {}
        }
    }
    PickleVal::None
}

fn parse_pytorch_pickle(pkl: &[u8]) -> Result<HashMap<String, PyTorchTensorMeta>> {
    let mut stack: Vec<PickleVal> = Vec::with_capacity(256);
    let mut memo: HashMap<u32, PickleVal> = HashMap::with_capacity(256);
    let mut next_memo_id: u32 = 0;
    let mut pos: usize = 0;

    while pos < pkl.len() {
        let op = pkl[pos];
        pos += 1;
        match op {
            // PROTO
            0x80 => {
                let _proto = read_exact(pkl, &mut pos, 1)?[0];
            }
            // FRAME (protocol 4+ framing hint; safe to skip 8-byte frame size)
            0x95 => {
                let _ = read_exact(pkl, &mut pos, 8)?;
            }
            // STOP
            0x2e => break,
            // MARK
            0x28 => stack.push(PickleVal::Mark),
            // POP
            0x30 => {
                stack.pop();
            }
            // POP_MARK
            0x31 => {
                let _ = pop_to_mark(&mut stack)?;
            }
            // DUP
            0x32 => {
                let top = stack.last().cloned().ok_or_else(|| {
                    AudioError::Safetensors("pickle DUP on empty stack".to_string())
                })?;
                stack.push(top);
            }
            // NONE
            0x4e => stack.push(PickleVal::None),
            // NEWTRUE / NEWFALSE
            0x88 => stack.push(PickleVal::Bool(true)),
            0x89 => stack.push(PickleVal::Bool(false)),
            // BININT1
            0x4b => {
                let v = read_exact(pkl, &mut pos, 1)?[0] as i64;
                stack.push(PickleVal::Int(v));
            }
            // BININT2
            0x4d => {
                let b = read_exact(pkl, &mut pos, 2)?;
                stack.push(PickleVal::Int(u16::from_le_bytes([b[0], b[1]]) as i64));
            }
            // BININT
            0x4a => {
                let b = read_exact(pkl, &mut pos, 4)?;
                stack.push(PickleVal::Int(
                    i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64,
                ));
            }
            // LONG1
            0x8a => {
                let n = read_exact(pkl, &mut pos, 1)?[0] as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Int(decode_signed_le_bigint(b)));
            }
            // LONG4
            0x8b => {
                let lb = read_exact(pkl, &mut pos, 4)?;
                let n = i32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]).max(0) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Int(decode_signed_le_bigint(b)));
            }
            // INT (text) / LONG (text)
            0x49 | 0x4c => {
                let line = read_line(pkl, &mut pos)?;
                let trimmed = line.trim_end_matches('L');
                if trimmed == "01" {
                    stack.push(PickleVal::Bool(true));
                } else if trimmed == "00" {
                    stack.push(PickleVal::Bool(false));
                } else {
                    let v = trimmed.parse::<i64>().unwrap_or(0);
                    stack.push(PickleVal::Int(v));
                }
            }
            // BINFLOAT (IEEE-754 big-endian f64)
            0x47 => {
                let b = read_exact(pkl, &mut pos, 8)?;
                let f = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                stack.push(PickleVal::Float(f));
            }
            // SHORT_BINUNICODE
            0x8c => {
                let n = read_exact(pkl, &mut pos, 1)?[0] as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Str(String::from_utf8_lossy(b).into_owned()));
            }
            // BINUNICODE
            0x58 => {
                let lb = read_exact(pkl, &mut pos, 4)?;
                let n = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Str(String::from_utf8_lossy(b).into_owned()));
            }
            // BINUNICODE8
            0x8d => {
                let lb = read_exact(pkl, &mut pos, 8)?;
                let n = u64::from_le_bytes([
                    lb[0], lb[1], lb[2], lb[3], lb[4], lb[5], lb[6], lb[7],
                ]) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Str(String::from_utf8_lossy(b).into_owned()));
            }
            // SHORT_BINSTRING
            0x55 => {
                let n = read_exact(pkl, &mut pos, 1)?[0] as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Str(String::from_utf8_lossy(b).into_owned()));
            }
            // BINSTRING
            0x54 => {
                let lb = read_exact(pkl, &mut pos, 4)?;
                let n = i32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]).max(0) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Str(String::from_utf8_lossy(b).into_owned()));
            }
            // STRING / UNICODE (text line)
            0x53 | 0x56 => {
                let line = read_line(pkl, &mut pos)?;
                let unquoted = line
                    .trim()
                    .trim_matches('\'')
                    .trim_matches('"')
                    .to_string();
                stack.push(PickleVal::Str(unquoted));
            }
            // SHORT_BINBYTES
            0x43 => {
                let n = read_exact(pkl, &mut pos, 1)?[0] as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Bytes(b.to_vec()));
            }
            // BINBYTES
            0x42 => {
                let lb = read_exact(pkl, &mut pos, 4)?;
                let n = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Bytes(b.to_vec()));
            }
            // BINBYTES8
            0x8e => {
                let lb = read_exact(pkl, &mut pos, 8)?;
                let n = u64::from_le_bytes([
                    lb[0], lb[1], lb[2], lb[3], lb[4], lb[5], lb[6], lb[7],
                ]) as usize;
                let b = read_exact(pkl, &mut pos, n)?;
                stack.push(PickleVal::Bytes(b.to_vec()));
            }
            // EMPTY_TUPLE
            0x29 => stack.push(PickleVal::Tuple(Vec::new())),
            // TUPLE
            0x74 => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PickleVal::Tuple(items));
            }
            // TUPLE1
            0x85 => {
                let a = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE1 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a]));
            }
            // TUPLE2
            0x86 => {
                let b = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE2 underflow".into()))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE2 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a, b]));
            }
            // TUPLE3
            0x87 => {
                let c = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE3 underflow".into()))?;
                let b = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE3 underflow".into()))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle TUPLE3 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a, b, c]));
            }
            // EMPTY_LIST
            0x5d => stack.push(PickleVal::List(Vec::new())),
            // LIST
            0x6c => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PickleVal::List(items));
            }
            // APPEND
            0x61 => {
                let item = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle APPEND underflow".into()))?;
                if let Some(PickleVal::List(ref mut list)) = stack.last_mut() {
                    list.push(item);
                }
            }
            // APPENDS
            0x65 => {
                let items = pop_to_mark(&mut stack)?;
                if let Some(PickleVal::List(ref mut list)) = stack.last_mut() {
                    list.extend(items);
                }
            }
            // EMPTY_DICT
            0x7d => stack.push(PickleVal::Dict(Vec::new())),
            // DICT
            0x64 => {
                let items = pop_to_mark(&mut stack)?;
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    pairs.push((k, v));
                }
                stack.push(PickleVal::Dict(pairs));
            }
            // SETITEM
            0x73 => {
                let val = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle SETITEM underflow".into()))?;
                let key = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle SETITEM underflow".into()))?;
                if let Some(PickleVal::Dict(ref mut map)) = stack.last_mut() {
                    map.push((key, val));
                }
            }
            // SETITEMS
            0x75 => {
                let items = pop_to_mark(&mut stack)?;
                if let Some(PickleVal::Dict(ref mut map)) = stack.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        map.push((k, v));
                    }
                }
            }
            // GLOBAL (text)
            0x63 => {
                let module = read_line(pkl, &mut pos)?.to_string();
                let name = read_line(pkl, &mut pos)?.to_string();
                stack.push(PickleVal::Global(module, name));
            }
            // STACK_GLOBAL (protocol 4+)
            0x93 => {
                let name = stack
                    .pop()
                    .and_then(|v| match v {
                        PickleVal::Str(s) => Some(s),
                        _ => None,
                    })
                    .unwrap_or_default();
                let module = stack
                    .pop()
                    .and_then(|v| match v {
                        PickleVal::Str(s) => Some(s),
                        _ => None,
                    })
                    .unwrap_or_default();
                stack.push(PickleVal::Global(module, name));
            }
            // PUT (text)
            0x70 => {
                let idx = read_line(pkl, &mut pos)?.parse::<u32>().unwrap_or(0);
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            // BINPUT
            0x71 => {
                let idx = read_exact(pkl, &mut pos, 1)?[0] as u32;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            // LONG_BINPUT
            0x72 => {
                let b = read_exact(pkl, &mut pos, 4)?;
                let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            // MEMOIZE (protocol 4+)
            0x94 => {
                let idx = next_memo_id;
                next_memo_id = next_memo_id.wrapping_add(1);
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            // GET (text)
            0x67 => {
                let idx = read_line(pkl, &mut pos)?.parse::<u32>().unwrap_or(0);
                let val = memo.get(&idx).cloned().unwrap_or(PickleVal::None);
                stack.push(val);
            }
            // BINGET
            0x68 => {
                let idx = read_exact(pkl, &mut pos, 1)?[0] as u32;
                let val = memo.get(&idx).cloned().unwrap_or(PickleVal::None);
                stack.push(val);
            }
            // LONG_BINGET
            0x6a => {
                let b = read_exact(pkl, &mut pos, 4)?;
                let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let val = memo.get(&idx).cloned().unwrap_or(PickleVal::None);
                stack.push(val);
            }
            // BINPERSID: persistent storage ref `('storage', StorageClass, key, device, num_elems)`
            0x51 => {
                let pid = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle BINPERSID underflow".into()))?;
                let mut resolved = PickleVal::None;
                if let PickleVal::Tuple(items) = pid {
                    if items.len() >= 3 && items[0].as_str() == Some("storage") {
                        let dtype = match &items[1] {
                            PickleVal::Global(_, name) => storage_class_to_dtype(name),
                            PickleVal::Str(name) => storage_class_to_dtype(name),
                            _ => None,
                        }
                        .unwrap_or(TensorDtype::F32);
                        let key = items[2]
                            .as_str()
                            .map(str::to_string)
                            .or_else(|| items[2].as_usize().map(|n| n.to_string()))
                            .unwrap_or_default();
                        resolved = PickleVal::Storage { dtype, key };
                    }
                }
                stack.push(resolved);
            }
            // REDUCE
            0x52 => {
                let args = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle REDUCE args underflow".into()))?;
                let callable = stack.pop().ok_or_else(|| {
                    AudioError::Safetensors("pickle REDUCE callable underflow".into())
                })?;
                stack.push(eval_reduce(callable, args));
            }
            // NEWOBJ
            0x81 => {
                let args = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle NEWOBJ args underflow".into()))?;
                let cls = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle NEWOBJ cls underflow".into()))?;
                stack.push(eval_reduce(cls, args));
            }
            // NEWOBJ_EX
            0x92 => {
                let _kwargs = stack.pop();
                let args = stack.pop().unwrap_or(PickleVal::Tuple(Vec::new()));
                let cls = stack.pop().unwrap_or(PickleVal::None);
                stack.push(eval_reduce(cls, args));
            }
            // BUILD
            0x62 => {
                let state = stack
                    .pop()
                    .ok_or_else(|| AudioError::Safetensors("pickle BUILD underflow".into()))?;
                // Preserve dicts built via `__setstate__` on OrderedDict or containers.
                if let (Some(PickleVal::Dict(ref mut dst)), PickleVal::Dict(src)) =
                    (stack.last_mut(), state)
                {
                    dst.extend(src);
                }
            }
            other => {
                return Err(AudioError::Safetensors(format!(
                    "unsupported pickle opcode 0x{other:02x} at byte offset {}",
                    pos - 1
                )));
            }
        }
    }

    let root = stack.pop().ok_or_else(|| {
        AudioError::Safetensors("PyTorch data.pkl produced empty stack".to_string())
    })?;
    let mut tensors = HashMap::new();
    collect_tensors(&root, &mut tensors);
    if tensors.is_empty() {
        return Err(AudioError::Safetensors(
            "PyTorch data.pkl contained no recognizable tensor entries".to_string(),
        ));
    }
    Ok(tensors)
}

fn collect_tensors(val: &PickleVal, out: &mut HashMap<String, PyTorchTensorMeta>) {
    if let PickleVal::Dict(pairs) = val {
        let mut direct_tensors = 0usize;
        for (k, v) in pairs {
            if let (Some(key), PickleVal::Tensor(meta)) = (k.as_str(), v) {
                out.insert(key.to_string(), meta.clone());
                direct_tensors += 1;
            }
        }
        if direct_tensors == 0 {
            // Check nested checkpoint containers (`state_dict`, `model`, etc.).
            for (k, v) in pairs {
                if let Some(key) = k.as_str() {
                    if matches!(key, "state_dict" | "model" | "module" | "weights") {
                        collect_tensors(v, out);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PyTorchArchive (`pytorch_model.bin` / `.pt` reader)
// ---------------------------------------------------------------------------

pub struct PyTorchArchive<'a> {
    zip: ZipStoredArchive<'a>,
    data_prefix: String,
    tensors: HashMap<String, PyTorchTensorMeta>,
}

impl<'a> PyTorchArchive<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let zip = ZipStoredArchive::parse(bytes)?;
        let pkl_name = zip
            .entry_names()
            .find(|n| *n == "data.pkl" || n.ends_with("/data.pkl"))
            .ok_or_else(|| {
                AudioError::Safetensors(
                    "PyTorch ZIP archive missing `data.pkl` metadata entry".to_string(),
                )
            })?
            .to_string();
        let data_prefix = pkl_name
            .strip_suffix("data.pkl")
            .unwrap_or("")
            .to_string();
        let pkl_bytes = zip.get(&pkl_name).ok_or_else(|| {
            AudioError::Safetensors(format!("failed to read `{pkl_name}` from PyTorch archive"))
        })?;
        let tensors = parse_pytorch_pickle(pkl_bytes)?;
        Ok(Self {
            zip,
            data_prefix,
            tensors,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            AudioError::Safetensors(format!("missing tensor `{name}` in PyTorch archive"))
        })?;
        Ok(meta.shape.clone())
    }

    fn storage_bytes(&self, key: &str) -> Result<&'a [u8]> {
        let primary = format!("{}data/{}", self.data_prefix, key);
        if let Some(b) = self.zip.get(&primary) {
            return Ok(b);
        }
        let alt = format!("data/{key}");
        if let Some(b) = self.zip.get(&alt) {
            return Ok(b);
        }
        let suffix = format!("/data/{key}");
        if let Some(found) = self.zip.entry_names().find(|n| n.ends_with(&suffix)) {
            if let Some(b) = self.zip.get(found) {
                return Ok(b);
            }
        }
        Err(AudioError::Safetensors(format!(
            "PyTorch archive missing storage blob `{primary}`"
        )))
    }

    fn is_row_major_contiguous(shape: &[usize], stride: &[usize]) -> bool {
        if shape.is_empty() || stride.is_empty() {
            return true;
        }
        if shape.len() != stride.len() {
            return true;
        }
        let mut expected = 1usize;
        for (&dim, &st) in shape.iter().rev().zip(stride.iter().rev()) {
            if dim > 1 && st != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            AudioError::Safetensors(format!("missing tensor `{name}` in PyTorch archive"))
        })?;
        let raw = self.storage_bytes(&meta.storage_key)?;
        let es = meta.dtype.elem_size();
        let n_elems: usize = meta.shape.iter().product();
        let mut out = Vec::with_capacity(n_elems);

        if n_elems == 0 {
            return Ok((out, meta.shape.clone()));
        }

        if Self::is_row_major_contiguous(&meta.shape, &meta.stride) {
            let start_byte = meta.storage_offset * es;
            let end_byte = start_byte + n_elems * es;
            if end_byte > raw.len() {
                return Err(AudioError::Safetensors(format!(
                    "tensor `{name}` storage bounds [{start_byte}..{end_byte}] exceed blob length {}",
                    raw.len()
                )));
            }
            for i in 0..n_elems {
                out.push(meta.dtype.read_f32(raw, start_byte + i * es));
            }
        } else {
            let ndim = meta.shape.len();
            let mut coords = vec![0usize; ndim];
            for _ in 0..n_elems {
                let mut elem_idx = meta.storage_offset;
                for d in 0..ndim {
                    elem_idx += coords[d] * meta.stride[d];
                }
                let byte_off = elem_idx * es;
                if byte_off + es > raw.len() {
                    return Err(AudioError::Safetensors(format!(
                        "strided tensor `{name}` byte offset {byte_off} out of bounds ({})",
                        raw.len()
                    )));
                }
                out.push(meta.dtype.read_f32(raw, byte_off));
                for d in (0..ndim).rev() {
                    coords[d] += 1;
                    if coords[d] < meta.shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
        Ok((out, meta.shape.clone()))
    }

    pub fn load_bf16(&self, name: &str) -> Result<(Vec<bf16>, Vec<usize>)> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            AudioError::Safetensors(format!("missing tensor `{name}` in PyTorch archive"))
        })?;
        let raw = self.storage_bytes(&meta.storage_key)?;
        let es = meta.dtype.elem_size();
        let n_elems: usize = meta.shape.iter().product();
        let mut out = Vec::with_capacity(n_elems);

        if n_elems == 0 {
            return Ok((out, meta.shape.clone()));
        }

        if Self::is_row_major_contiguous(&meta.shape, &meta.stride) {
            let start_byte = meta.storage_offset * es;
            let end_byte = start_byte + n_elems * es;
            if end_byte > raw.len() {
                return Err(AudioError::Safetensors(format!(
                    "tensor `{name}` storage bounds [{start_byte}..{end_byte}] exceed blob length {}",
                    raw.len()
                )));
            }
            for i in 0..n_elems {
                out.push(meta.dtype.read_bf16(raw, start_byte + i * es));
            }
        } else {
            let (f32_vals, shape) = self.load_f32(name)?;
            return Ok((f32_vals.into_iter().map(bf16::from_f32).collect(), shape));
        }
        Ok((out, meta.shape.clone()))
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Pure-Rust NumPy `.npy` Integer Array Parser (v1.0 / v2.0)
// ---------------------------------------------------------------------------

/// Parse a NumPy `.npy` integer array (v1.0 or v2.0, C- or Fortran-order, little-endian
/// `i8/i4/i2/i1/u8/u4/u2/u1`) into row-major `(Vec<i64>, shape)`.
pub fn parse_npy_i64(bytes: &[u8]) -> Result<(Vec<i64>, Vec<usize>)> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(AudioError::InvalidConfig(
            "invalid .npy file magic header".to_string(),
        ));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(AudioError::InvalidConfig(
                    "truncated .npy v2/v3 header".to_string(),
                ));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(AudioError::InvalidConfig(format!(
                "unsupported .npy format version {other}"
            )));
        }
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(AudioError::InvalidConfig(
            "truncated .npy header payload".to_string(),
        ));
    }
    let header = std::str::from_utf8(&bytes[hdr_start..data_start]).map_err(|e| {
        AudioError::InvalidConfig(format!("invalid UTF-8 in .npy header: {e}"))
    })?;

    let descr = extract_npy_str_field(header, "descr").ok_or_else(|| {
        AudioError::InvalidConfig(format!("missing `descr` in .npy header: {header}"))
    })?;
    let fortran_order = header.contains("'fortran_order': True")
        || header.contains("\"fortran_order\": True");
    let shape = extract_npy_shape(header).ok_or_else(|| {
        AudioError::InvalidConfig(format!("missing `shape` in .npy header: {header}"))
    })?;

    let n_elems: usize = shape.iter().product();
    let payload = &bytes[data_start..];
    let mut vals = Vec::with_capacity(n_elems);

    match descr.as_str() {
        "<i8" | "i8" => {
            if payload.len() < n_elems * 8 {
                return Err(AudioError::InvalidConfig("truncated .npy <i8 data".into()));
            }
            for c in payload[..n_elems * 8].chunks_exact(8) {
                vals.push(i64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
        }
        "<i4" | "i4" => {
            if payload.len() < n_elems * 4 {
                return Err(AudioError::InvalidConfig("truncated .npy <i4 data".into()));
            }
            for c in payload[..n_elems * 4].chunks_exact(4) {
                vals.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64);
            }
        }
        "<i2" | "i2" => {
            if payload.len() < n_elems * 2 {
                return Err(AudioError::InvalidConfig("truncated .npy <i2 data".into()));
            }
            for c in payload[..n_elems * 2].chunks_exact(2) {
                vals.push(i16::from_le_bytes([c[0], c[1]]) as i64);
            }
        }
        "|i1" | "<i1" | "i1" => {
            if payload.len() < n_elems {
                return Err(AudioError::InvalidConfig("truncated .npy i1 data".into()));
            }
            for &b in &payload[..n_elems] {
                vals.push((b as i8) as i64);
            }
        }
        "<u8" | "u8" => {
            if payload.len() < n_elems * 8 {
                return Err(AudioError::InvalidConfig("truncated .npy <u8 data".into()));
            }
            for c in payload[..n_elems * 8].chunks_exact(8) {
                vals.push(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]) as i64);
            }
        }
        "<u4" | "u4" => {
            if payload.len() < n_elems * 4 {
                return Err(AudioError::InvalidConfig("truncated .npy <u4 data".into()));
            }
            for c in payload[..n_elems * 4].chunks_exact(4) {
                vals.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64);
            }
        }
        "<u2" | "u2" => {
            if payload.len() < n_elems * 2 {
                return Err(AudioError::InvalidConfig("truncated .npy <u2 data".into()));
            }
            for c in payload[..n_elems * 2].chunks_exact(2) {
                vals.push(u16::from_le_bytes([c[0], c[1]]) as i64);
            }
        }
        "|u1" | "<u1" | "u1" => {
            if payload.len() < n_elems {
                return Err(AudioError::InvalidConfig("truncated .npy u1 data".into()));
            }
            for &b in &payload[..n_elems] {
                vals.push(b as i64);
            }
        }
        other => {
            return Err(AudioError::InvalidConfig(format!(
                "unsupported .npy integer dtype `{other}`"
            )));
        }
    }

    if fortran_order && shape.len() == 2 {
        let (rows, cols) = (shape[0], shape[1]);
        let mut c_order = vec![0i64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                c_order[r * cols + c] = vals[c * rows + r];
            }
        }
        vals = c_order;
    }

    Ok((vals, shape))
}

fn extract_npy_str_field(header: &str, key: &str) -> Option<String> {
    let patterns = [format!("'{key}':"), format!("\"{key}\":")];
    for pat in patterns {
        if let Some(idx) = header.find(&pat) {
            let rest = header[idx + pat.len()..].trim_start();
            let quote = rest.chars().next()?;
            if quote == '\'' || quote == '"' {
                let inner = &rest[1..];
                let end = inner.find(quote)?;
                return Some(inner[..end].to_string());
            }
        }
    }
    None
}

fn extract_npy_shape(header: &str) -> Option<Vec<usize>> {
    let patterns = ["'shape':", "\"shape\":"];
    for pat in patterns {
        if let Some(idx) = header.find(pat) {
            let rest = header[idx + pat.len()..].trim_start();
            let open = rest.find('(')?;
            let close = rest[open + 1..].find(')')?;
            let inner = &rest[open + 1..open + 1 + close];
            let mut dims = Vec::new();
            for part in inner.split(',') {
                let t = part.trim();
                if !t.is_empty() {
                    dims.push(t.parse::<usize>().ok()?);
                }
            }
            return Some(dims);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a minimal uncompressed (`STORED`, method 0) ZIP archive from `(name, bytes)` pairs.
    pub(crate) fn build_zip_stored(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, content) in files {
            let lfh_off = out.len() as u32;
            let name_b = name.as_bytes();
            let len = content.len() as u32;
            // Local file header
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // version
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = STORED
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unchecked by reader)
            out.extend_from_slice(&len.to_le_bytes()); // comp size
            out.extend_from_slice(&len.to_le_bytes()); // uncomp size
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_b);
            out.extend_from_slice(content);

            // Central directory header
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // ver made
            cd.extend_from_slice(&20u16.to_le_bytes()); // ver needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // method = STORED
            cd.extend_from_slice(&0u16.to_le_bytes()); // time
            cd.extend_from_slice(&0u16.to_le_bytes()); // date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc
            cd.extend_from_slice(&len.to_le_bytes()); // comp
            cd.extend_from_slice(&len.to_le_bytes()); // uncomp
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk
            cd.extend_from_slice(&0u16.to_le_bytes()); // int attr
            cd.extend_from_slice(&0u32.to_le_bytes()); // ext attr
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn pkl_str(buf: &mut Vec<u8>, s: &str) {
        let b = s.as_bytes();
        if b.len() < 256 {
            buf.push(0x8c); // SHORT_BINUNICODE
            buf.push(b.len() as u8);
        } else {
            buf.push(0x58); // BINUNICODE
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        }
        buf.extend_from_slice(b);
    }

    fn pkl_int(buf: &mut Vec<u8>, v: usize) {
        if v < 256 {
            buf.push(0x4b); // BININT1
            buf.push(v as u8);
        } else if v < 65536 {
            buf.push(0x4d); // BININT2
            buf.extend_from_slice(&(v as u16).to_le_bytes());
        } else {
            buf.push(0x4a); // BININT
            buf.extend_from_slice(&(v as i32).to_le_bytes());
        }
    }

    fn pkl_tuple_usizes(buf: &mut Vec<u8>, vals: &[usize]) {
        match vals.len() {
            0 => buf.push(0x29),
            1 => {
                pkl_int(buf, vals[0]);
                buf.push(0x85);
            }
            2 => {
                pkl_int(buf, vals[0]);
                pkl_int(buf, vals[1]);
                buf.push(0x86);
            }
            3 => {
                pkl_int(buf, vals[0]);
                pkl_int(buf, vals[1]);
                pkl_int(buf, vals[2]);
                buf.push(0x87);
            }
            _ => {
                buf.push(0x28);
                for &v in vals {
                    pkl_int(buf, v);
                }
                buf.push(0x74);
            }
        }
    }

    /// Build a realistic PyTorch `pytorch_model.bin` ZIP archive with protocol-2 `archive/data.pkl`
    /// and `archive/data/{i}` raw storage blobs.
    pub(crate) fn build_synthetic_pytorch_bin(
        tensors: &[(&str, TensorDtype, Vec<usize>, Vec<u8>)],
    ) -> Vec<u8> {
        let mut pkl = Vec::new();
        // PROTO 2
        pkl.extend_from_slice(&[0x80, 0x02]);
        // collections.OrderedDict()
        pkl.push(0x63);
        pkl.extend_from_slice(b"collections\nOrderedDict\n");
        pkl.push(0x29); // EMPTY_TUPLE
        pkl.push(0x52); // REDUCE
        pkl.extend_from_slice(&[0x71, 0x00]); // BINPUT 0
        pkl.push(0x28); // MARK for SETITEMS

        let mut blob_names: Vec<String> = Vec::new();
        for (idx, (name, dtype, shape, _raw)) in tensors.iter().enumerate() {
            pkl_str(&mut pkl, name);
            // torch._utils._rebuild_tensor_v2
            pkl.push(0x63);
            pkl.extend_from_slice(b"torch._utils\n_rebuild_tensor_v2\n");
            pkl.push(0x28); // MARK args
            // persistent storage tuple ('storage', FloatStorage, key, 'cpu', n_elems)
            pkl.push(0x28);
            pkl_str(&mut pkl, "storage");
            pkl.push(0x63);
            let cls = match dtype {
                TensorDtype::F32 => "FloatStorage",
                TensorDtype::BF16 => "BFloat16Storage",
                TensorDtype::F16 => "HalfStorage",
                TensorDtype::I64 => "LongStorage",
                _ => "FloatStorage",
            };
            pkl.extend_from_slice(format!("torch\n{cls}\n").as_bytes());
            let key = idx.to_string();
            pkl_str(&mut pkl, &key);
            pkl_str(&mut pkl, "cpu");
            let n_elems: usize = shape.iter().product();
            pkl_int(&mut pkl, n_elems);
            pkl.push(0x74); // TUPLE
            pkl.push(0x51); // BINPERSID

            // storage_offset = 0
            pkl_int(&mut pkl, 0);
            // shape
            pkl_tuple_usizes(&mut pkl, shape);
            // row-major stride
            let mut stride = vec![1usize; shape.len()];
            for d in (0..shape.len().saturating_sub(1)).rev() {
                stride[d] = stride[d + 1] * shape[d + 1];
            }
            pkl_tuple_usizes(&mut pkl, &stride);
            // requires_grad = False
            pkl.push(0x89);
            // backward_hooks = OrderedDict()
            pkl.push(0x63);
            pkl.extend_from_slice(b"collections\nOrderedDict\n");
            pkl.push(0x29);
            pkl.push(0x52);

            pkl.push(0x74); // TUPLE args
            pkl.push(0x52); // REDUCE
            blob_names.push(format!("archive/data/{key}"));
        }
        pkl.push(0x75); // SETITEMS
        pkl.push(0x2e); // STOP

        let mut files: Vec<(&str, &[u8])> = Vec::with_capacity(tensors.len() + 2);
        files.push(("archive/data.pkl", &pkl));
        files.push(("archive/version", b"3\n"));
        for (i, (_, _, _, raw)) in tensors.iter().enumerate() {
            files.push((blob_names[i].as_str(), raw.as_slice()));
        }
        build_zip_stored(&files)
    }

    pub(crate) fn build_npy_i64(vals: &[i64], shape: &[usize]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        };
        let mut dict = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + vals.len() * 8);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_pytorch_archive_loads_f32_bf16_f16_tensors() {
        let f32_vals = [1.25f32, -0.5, 3.75, 0.0, 2.5, -1.5];
        let mut f32_raw = Vec::new();
        for v in f32_vals {
            f32_raw.extend_from_slice(&v.to_le_bytes());
        }
        let bf16_vals = [0.5f32, -2.0, 1.0, 4.0];
        let mut bf16_raw = Vec::new();
        for v in bf16_vals {
            bf16_raw.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let f16_vals = [0.25f32, -0.75];
        let mut f16_raw = Vec::new();
        for v in f16_vals {
            f16_raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }

        let bin = build_synthetic_pytorch_bin(&[
            ("layer.weight", TensorDtype::F32, vec![2, 3], f32_raw),
            ("emb.weight", TensorDtype::BF16, vec![2, 2], bf16_raw),
            ("bias", TensorDtype::F16, vec![2], f16_raw),
        ]);
        let arc = TensorArchive::from_pytorch_bytes(&bin).expect("parse pytorch_model.bin");
        assert!(arc.has("layer.weight"));
        assert!(arc.has("emb.weight"));
        assert!(arc.has("bias"));
        assert!(!arc.has("missing"));

        let (w, s) = arc.load_f32("layer.weight").unwrap();
        assert_eq!(s, vec![2, 3]);
        assert_eq!(w, f32_vals);

        let (e, es) = arc.load_f32("emb.weight").unwrap();
        assert_eq!(es, vec![2, 2]);
        assert_eq!(e, bf16_vals);

        let (b, bs) = arc.load_f32("bias").unwrap();
        assert_eq!(bs, vec![2]);
        assert_eq!(b, f16_vals);
    }

    #[test]
    fn test_parse_npy_1d_and_2d() {
        let npy1 = build_npy_i64(&[10, 20, 30, 40], &[4]);
        let (v1, s1) = parse_npy_i64(&npy1).unwrap();
        assert_eq!(s1, vec![4]);
        assert_eq!(v1, vec![10, 20, 30, 40]);

        let npy2 = build_npy_i64(&[1, 2, 3, 4, 5, 6], &[2, 3]);
        let (v2, s2) = parse_npy_i64(&npy2).unwrap();
        assert_eq!(s2, vec![2, 3]);
        assert_eq!(v2, vec![1, 2, 3, 4, 5, 6]);
    }
}
