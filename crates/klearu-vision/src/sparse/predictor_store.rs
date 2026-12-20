use std::fmt;
use std::io::{self, Cursor, Read, Write};
use std::path::Path;

use klearu_dejavu::predictor::SparsityPredictor;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use serde::{Deserialize, Serialize};

const STORE_MAGIC: &[u8; 4] = b"KVS1";
const STORE_VERSION: u32 = 1;

fn default_calibrated_true() -> bool {
    true
}

#[inline]
fn clamp_sparsity(v: f32) -> f32 {
    if v.is_nan() {
        1.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// Stores trained sparsity predictors for a vision model.
///
/// Each transformer block can have:
/// - An MLP predictor (selects active neurons in `fc1` / `gate_proj`+`up_proj`)
/// - An optional head predictor (selects active attention heads; empty for attention-free models like ConvNeXt)
///
/// Uncalibrated stores (`calibrated == false`) or `keep_ratio >= 1.0` return `None` from
/// [`Self::select_neurons`] / [`Self::select_heads`] so callers execute the exact dense BLAS path
/// without wasting compute or corrupting outputs with random predictors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionPredictorStore {
    /// Per-block MLP sparsity predictors.
    pub mlp_predictors: Vec<SparsityPredictor>,
    /// Per-block attention head sparsity predictors (may be empty for attention-free models).
    pub head_predictors: Vec<SparsityPredictor>,
    /// Fraction of MLP neurons to keep in `[0.0, 1.0]` (`1.0` = dense / keep all).
    pub neuron_sparsity: f32,
    /// Fraction of attention heads to keep in `[0.0, 1.0]` (`1.0` = dense / keep all).
    pub head_sparsity: f32,
    /// Whether predictors have been calibrated or loaded from trained weights.
    #[serde(default = "default_calibrated_true")]
    pub calibrated: bool,
}

impl VisionPredictorStore {
    /// Create a new (uncalibrated) store with uniform dimensions across all blocks.
    pub fn new(
        num_blocks: usize,
        input_dim: usize,
        mlp_hidden_dim: usize,
        num_heads: usize,
        predictor_hidden: usize,
        neuron_sparsity: f32,
        head_sparsity: f32,
        seed: u64,
    ) -> Self {
        let mlp_predictors: Vec<SparsityPredictor> = (0..num_blocks)
            .map(|i| {
                SparsityPredictor::new(input_dim, predictor_hidden, mlp_hidden_dim, seed + i as u64)
            })
            .collect();

        let head_predictors: Vec<SparsityPredictor> = if num_heads > 0 {
            (0..num_blocks)
                .map(|i| {
                    SparsityPredictor::new(
                        input_dim,
                        predictor_hidden,
                        num_heads,
                        seed + num_blocks as u64 + i as u64,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            mlp_predictors,
            head_predictors,
            neuron_sparsity: clamp_sparsity(neuron_sparsity),
            head_sparsity: clamp_sparsity(head_sparsity),
            calibrated: false,
        }
    }

    /// Construct a store from pre-built per-block predictors (e.g. hierarchical vision backbones).
    pub fn from_predictors(
        mlp_predictors: Vec<SparsityPredictor>,
        head_predictors: Vec<SparsityPredictor>,
        neuron_sparsity: f32,
        head_sparsity: f32,
        calibrated: bool,
    ) -> Self {
        Self {
            mlp_predictors,
            head_predictors,
            neuron_sparsity: clamp_sparsity(neuron_sparsity),
            head_sparsity: clamp_sparsity(head_sparsity),
            calibrated,
        }
    }

    /// Builder helper to set the `calibrated` flag explicitly.
    pub fn with_calibrated(mut self, calibrated: bool) -> Self {
        self.calibrated = calibrated;
        self
    }

    /// Mark this store as calibrated (enables sparse selection when keep ratios < 1.0).
    pub fn mark_calibrated(&mut self) {
        self.calibrated = true;
    }

    /// Update keep ratios, clamping both to `[0.0, 1.0]`.
    pub fn set_sparsity(&mut self, neuron_sparsity: f32, head_sparsity: f32) {
        self.neuron_sparsity = clamp_sparsity(neuron_sparsity);
        self.head_sparsity = clamp_sparsity(head_sparsity);
    }

    /// Number of blocks this store covers.
    pub fn num_blocks(&self) -> usize {
        self.mlp_predictors.len()
    }

    /// Validate that every block's predictor matches `(input_dim, mlp_hidden, num_heads)`.
    ///
    /// Pass `num_heads == 0` for attention-free blocks (e.g. ConvNeXt).
    pub fn validate_stage_dims(&self, specs: &[(usize, usize, usize)]) -> Result<(), String> {
        if self.mlp_predictors.len() != specs.len() {
            return Err(format!(
                "mlp_predictors count ({}) does not match model block count ({})",
                self.mlp_predictors.len(),
                specs.len()
            ));
        }
        let has_any_heads = specs.iter().any(|&(_, _, h)| h > 0);
        if has_any_heads && !self.head_predictors.is_empty() && self.head_predictors.len() != specs.len() {
            return Err(format!(
                "head_predictors count ({}) does not match model block count ({})",
                self.head_predictors.len(),
                specs.len()
            ));
        }
        for (i, &(dim, mlp_hidden, num_heads)) in specs.iter().enumerate() {
            self.mlp_predictors[i]
                .validate_dims(dim, mlp_hidden)
                .map_err(|e| format!("block {i} MLP predictor: {e}"))?;
            if num_heads > 0 && i < self.head_predictors.len() && self.head_predictors[i].output_dim() > 0 {
                self.head_predictors[i]
                    .validate_dims(dim, num_heads)
                    .map_err(|e| format!("block {i} head predictor: {e}"))?;
            }
        }
        Ok(())
    }

    /// Validate uniform block dimensions (ViT, EVA-02, QwenVision).
    pub fn validate_uniform_dims(
        &self,
        num_blocks: usize,
        input_dim: usize,
        mlp_hidden: usize,
        num_heads: usize,
    ) -> Result<(), String> {
        let specs = vec![(input_dim, mlp_hidden, num_heads); num_blocks];
        self.validate_stage_dims(&specs)
    }

    /// Save predictors in compact binary format (`KVS1`) for `.bin` paths, or JSON otherwise.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if path.extension().and_then(|e| e.to_str()) == Some("bin") {
            return self.save_binary(path);
        }
        let json = serde_json::to_string(self).map_err(io::Error::other)?;
        std::fs::write(path, json)
    }

    /// Save predictors in compact versioned binary format (`KVS1`).
    pub fn save_binary(&self, path: &Path) -> io::Result<()> {
        let mut f = io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(STORE_MAGIC)?;
        f.write_all(&STORE_VERSION.to_le_bytes())?;
        f.write_all(&clamp_sparsity(self.neuron_sparsity).to_le_bytes())?;
        f.write_all(&clamp_sparsity(self.head_sparsity).to_le_bytes())?;
        f.write_all(&[u8::from(self.calibrated)])?;

        f.write_all(&(self.mlp_predictors.len() as u64).to_le_bytes())?;
        for pred in &self.mlp_predictors {
            write_predictor_bin(pred, &mut f)?;
        }

        f.write_all(&(self.head_predictors.len() as u64).to_le_bytes())?;
        for pred in &self.head_predictors {
            write_predictor_bin(pred, &mut f)?;
        }

        f.flush()
    }

    /// Load predictors, auto-detecting compact binary (`KVS1`) or JSON format.
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.starts_with(STORE_MAGIC) {
            return Self::from_binary_bytes(&bytes);
        }
        let mut store: Self = serde_json::from_slice(&bytes).map_err(io::Error::other)?;
        store.neuron_sparsity = clamp_sparsity(store.neuron_sparsity);
        store.head_sparsity = clamp_sparsity(store.head_sparsity);
        Ok(store)
    }

    /// Load predictors strictly from compact binary format (`KVS1`).
    pub fn load_binary(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_binary_bytes(&bytes)
    }

    fn from_binary_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut cur = Cursor::new(bytes);
        let mut magic = [0u8; 4];
        cur.read_exact(&mut magic)?;
        if &magic != STORE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid VisionPredictorStore binary magic",
            ));
        }

        let version = read_u32(&mut cur)?;
        if version != STORE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported VisionPredictorStore binary version {version}"),
            ));
        }

        let neuron_sparsity = clamp_sparsity(read_f32(&mut cur)?);
        let head_sparsity = clamp_sparsity(read_f32(&mut cur)?);
        let mut cal_byte = [0u8; 1];
        cur.read_exact(&mut cal_byte)?;
        let calibrated = cal_byte[0] != 0;

        let num_mlp = read_u64(&mut cur)? as usize;
        let mut mlp_predictors = Vec::with_capacity(num_mlp);
        for _ in 0..num_mlp {
            mlp_predictors.push(read_predictor_bin(&mut cur)?);
        }

        let num_head = read_u64(&mut cur)? as usize;
        let mut head_predictors = Vec::with_capacity(num_head);
        for _ in 0..num_head {
            head_predictors.push(read_predictor_bin(&mut cur)?);
        }

        Ok(Self {
            mlp_predictors,
            head_predictors,
            neuron_sparsity,
            head_sparsity,
            calibrated,
        })
    }

    /// Select active MLP neurons for a given block.
    ///
    /// Returns `None` (indicating callers should run the exact dense path) when:
    /// - the store is uncalibrated (`!self.calibrated`),
    /// - `neuron_sparsity >= 1.0` (or `NaN`),
    /// - `mlp_dim == 0` or `block_idx` is out of range,
    /// - the predictor dimensions do not match `(input.len(), mlp_dim)`, or
    /// - computed `k >= mlp_dim`.
    ///
    /// Returned indices are sorted ascending and strictly in `0..mlp_dim`.
    pub fn select_neurons(
        &self,
        block_idx: usize,
        input: &[f32],
        mlp_dim: usize,
    ) -> Option<Vec<usize>> {
        if !self.calibrated || mlp_dim == 0 || block_idx >= self.mlp_predictors.len() {
            return None;
        }
        let ratio = clamp_sparsity(self.neuron_sparsity);
        if ratio >= 1.0 {
            return None;
        }
        let pred = &self.mlp_predictors[block_idx];
        if pred.validate_dims(input.len(), mlp_dim).is_err() {
            return None;
        }
        let k = ((mlp_dim as f32 * ratio).ceil() as usize)
            .max(1)
            .min(mlp_dim);
        if k >= mlp_dim {
            return None;
        }
        Some(pred.select_top_k(input, k))
    }

    /// Select active attention heads for a given block.
    ///
    /// Returns `None` (indicating callers should run exact dense attention) when:
    /// - the store is uncalibrated (`!self.calibrated`),
    /// - `head_sparsity >= 1.0` (or `NaN`),
    /// - `num_heads == 0` or `block_idx` is out of range,
    /// - the predictor dimensions do not match `(input.len(), num_heads)`, or
    /// - computed `k >= num_heads`.
    ///
    /// Returned indices are sorted ascending and strictly in `0..num_heads`.
    pub fn select_heads(
        &self,
        block_idx: usize,
        input: &[f32],
        num_heads: usize,
    ) -> Option<Vec<usize>> {
        if !self.calibrated || num_heads == 0 || block_idx >= self.head_predictors.len() {
            return None;
        }
        let ratio = clamp_sparsity(self.head_sparsity);
        if ratio >= 1.0 {
            return None;
        }
        let pred = &self.head_predictors[block_idx];
        if pred.validate_dims(input.len(), num_heads).is_err() {
            return None;
        }
        let k = ((num_heads as f32 * ratio).ceil() as usize)
            .max(1)
            .min(num_heads);
        if k >= num_heads {
            return None;
        }
        Some(pred.select_top_k(input, k))
    }
}

// ---------------------------------------------------------------------------
// Compact binary serialization helpers for SparsityPredictor
// ---------------------------------------------------------------------------

fn read_u32(cur: &mut Cursor<&[u8]>) -> io::Result<u32> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(cur: &mut Cursor<&[u8]>) -> io::Result<u64> {
    let mut b = [0u8; 8];
    cur.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(cur: &mut Cursor<&[u8]>) -> io::Result<f32> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f32_vec(cur: &mut Cursor<&[u8]>, count: usize) -> io::Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "f32 vector length overflow"))?;
    let mut buf = vec![0u8; byte_len];
    cur.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_f32_mat(cur: &mut Cursor<&[u8]>) -> io::Result<Vec<Vec<f32>>> {
    let rows = read_u64(cur)? as usize;
    let mut mat = Vec::with_capacity(rows);
    for _ in 0..rows {
        let cols = read_u64(cur)? as usize;
        mat.push(read_f32_vec(cur, cols)?);
    }
    Ok(mat)
}

fn write_predictor_bin<W: Write>(pred: &SparsityPredictor, w: &mut W) -> io::Result<()> {
    let mut ser = BinSerializer { w };
    pred.serialize(&mut ser).map_err(|e| e.0)
}

fn read_predictor_bin(cur: &mut Cursor<&[u8]>) -> io::Result<SparsityPredictor> {
    let w1 = read_f32_mat(cur)?;
    let b1_len = read_u64(cur)? as usize;
    let b1 = read_f32_vec(cur, b1_len)?;
    let w2 = read_f32_mat(cur)?;
    let b2_len = read_u64(cur)? as usize;
    let b2 = read_f32_vec(cur, b2_len)?;
    let input_dim = read_u64(cur)? as usize;
    let hidden_dim = read_u64(cur)? as usize;
    let output_dim = read_u64(cur)? as usize;

    if w1.len() != hidden_dim || b1.len() != hidden_dim || w2.len() != output_dim || b2.len() != output_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupted SparsityPredictor dimensions in binary store",
        ));
    }
    if w1.iter().any(|r| r.len() != input_dim) || w2.iter().any(|r| r.len() != hidden_dim) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupted SparsityPredictor row width in binary store",
        ));
    }
    if hidden_dim == 0 {
        return Ok(SparsityPredictor::new(input_dim, 0, output_dim, 0));
    }
    Ok(SparsityPredictor::from_weights(w1, b1, w2, b2))
}

#[derive(Debug)]
struct BinSerError(io::Error);

impl fmt::Display for BinSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for BinSerError {}

impl ser::Error for BinSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        BinSerError(io::Error::other(msg.to_string()))
    }
}

struct BinSerializer<'a, W: Write> {
    w: &'a mut W,
}

impl<'a, W: Write> ser::Serializer for &'a mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
        self.w.write_all(&v.to_le_bytes()).map_err(BinSerError)
    }

    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.w.write_all(&(v as u64).to_le_bytes()).map_err(BinSerError)
    }

    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        self.w.write_all(&v.to_le_bytes()).map_err(BinSerError)
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        let len = len.ok_or_else(|| ser::Error::custom("sequence length required"))?;
        self.w
            .write_all(&(len as u64).to_le_bytes())
            .map_err(BinSerError)?;
        Ok(self)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(self)
    }

    fn serialize_bool(self, _: bool) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_i8(self, _: i8) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_i16(self, _: i16) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_i32(self, _: i32) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_i64(self, _: i64) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_u8(self, _: u8) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_u16(self, _: u16) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_f64(self, _: f64) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_char(self, _: char) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_str(self, _: &str) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_none(self) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_unit(self) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(self, _: &'static str, _: u32, _: &'static str, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self::SerializeTupleStruct, Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_tuple_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeTupleVariant, Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_struct_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeStructVariant, Self::Error> { Err(ser::Error::custom("unsupported")) }
}

impl<W: Write> SerializeSeq for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeStruct for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _key: &'static str, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeTuple for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeTupleStruct for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeTupleVariant for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeMap for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

impl<W: Write> SerializeStructVariant for &mut BinSerializer<'_, W> {
    type Ok = ();
    type Error = BinSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, _: &T) -> Result<(), Self::Error> { Err(ser::Error::custom("unsupported")) }
    fn end(self) -> Result<(), Self::Error> { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictor_store_creation_and_clamping() {
        let store = VisionPredictorStore::new(4, 64, 256, 8, 32, 1.5, -0.2, 42);
        assert_eq!(store.num_blocks(), 4);
        assert_eq!(store.mlp_predictors.len(), 4);
        assert_eq!(store.head_predictors.len(), 4);
        assert!(!store.calibrated);
        assert_eq!(store.neuron_sparsity, 1.0);
        assert_eq!(store.head_sparsity, 0.0);
    }

    #[test]
    fn test_uncalibrated_or_full_keep_returns_none() {
        let input = vec![1.0f32; 16];
        let mut store = VisionPredictorStore::new(1, 16, 32, 4, 8, 0.5, 0.5, 42);

        // Uncalibrated -> None (safe dense fallback)
        assert!(store.select_neurons(0, &input, 32).is_none());
        assert!(store.select_heads(0, &input, 4).is_none());

        // Calibrated with 0.5 -> Some(k)
        store.mark_calibrated();
        let neurons = store.select_neurons(0, &input, 32).expect("calibrated 0.5");
        assert_eq!(neurons.len(), 16);
        assert!(neurons.windows(2).all(|w| w[0] < w[1]));

        let heads = store.select_heads(0, &input, 4).expect("calibrated 0.5");
        assert_eq!(heads.len(), 2);
        assert!(heads.windows(2).all(|w| w[0] < w[1]));

        // Full keep (>= 1.0) -> None (dense fast path)
        store.set_sparsity(1.0, 1.0);
        assert!(store.select_neurons(0, &input, 32).is_none());
        assert!(store.select_heads(0, &input, 4).is_none());
    }

    #[test]
    fn test_validate_dims() {
        let store = VisionPredictorStore::new(2, 16, 64, 4, 8, 0.5, 0.5, 42);
        assert!(store.validate_uniform_dims(2, 16, 64, 4).is_ok());
        assert!(store.validate_uniform_dims(2, 32, 64, 4).is_err());
        assert!(store.validate_uniform_dims(2, 16, 32, 4).is_err());
        assert!(store.validate_uniform_dims(2, 16, 64, 8).is_err());
        assert!(store.validate_uniform_dims(3, 16, 64, 4).is_err());
    }

    #[test]
    fn test_binary_and_json_roundtrip() {
        let store = VisionPredictorStore::new(2, 12, 24, 3, 6, 0.5, 0.67, 123).with_calibrated(true);
        let input: Vec<f32> = (0..12).map(|i| (i as f32 * 0.17).sin()).collect();
        let orig_logits_0 = store.mlp_predictors[0].predict_logits(&input);
        let orig_heads_1 = store.head_predictors[1].predict_logits(&input);

        let dir = std::env::temp_dir();
        let bin_path = dir.join("klearu_vision_store_test.bin");
        let json_path = dir.join("klearu_vision_store_test.json");

        store.save(&bin_path).expect("save .bin");
        store.save(&json_path).expect("save .json");

        let bin_size = std::fs::metadata(&bin_path).unwrap().len();
        let json_size = std::fs::metadata(&json_path).unwrap().len();
        assert!(bin_size < json_size, "binary ({bin_size}B) should be smaller than JSON ({json_size}B)");

        let loaded_bin = VisionPredictorStore::load(&bin_path).expect("load .bin");
        let loaded_json = VisionPredictorStore::load(&json_path).expect("load .json");

        let _ = std::fs::remove_file(&bin_path);
        let _ = std::fs::remove_file(&json_path);

        assert_eq!(loaded_bin.calibrated, true);
        assert_eq!(loaded_bin.neuron_sparsity, store.neuron_sparsity);
        assert_eq!(loaded_bin.head_sparsity, store.head_sparsity);
        assert_eq!(loaded_bin.mlp_predictors[0].predict_logits(&input), orig_logits_0);
        assert_eq!(loaded_bin.head_predictors[1].predict_logits(&input), orig_heads_1);

        assert_eq!(loaded_json.calibrated, true);
        for (a, b) in loaded_json.mlp_predictors[0]
            .predict_logits(&input)
            .iter()
            .zip(orig_logits_0.iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
