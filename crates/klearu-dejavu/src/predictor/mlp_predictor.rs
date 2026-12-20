use std::cmp::Ordering;
use std::io::{self, Read, Write};
use std::path::Path;

use klearu_accel::memory::ContiguousWeightStore;
use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd, gemv_4rows_simd};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const BINARY_MAGIC: &[u8; 4] = b"KDP1";
const BINARY_VERSION: u32 = 1;

/// Helper representation for backwards-compatible JSON serde while keeping
/// cache-line-aligned `ContiguousWeightStore` in memory.
#[derive(Serialize, Deserialize)]
struct SparsityPredictorSerde {
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<Vec<f32>>,
    b2: Vec<f32>,
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
}

/// Small 2-layer MLP that predicts which heads/neurons to activate.
///
/// Backed by cache-line-aligned [`ContiguousWeightStore`] matrices, 4-row tiled
/// SIMD GEMV, optional Rayon parallelism, raw-logit `O(N)` top-k selection
/// (avoiding sigmoid saturation & `exp()` overhead), and mean-normalized
/// weighted-BCE / AdamW training.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "SparsityPredictorSerde", into = "SparsityPredictorSerde")]
pub struct SparsityPredictor {
    /// First layer weights [hidden_dim, input_dim]
    w1: ContiguousWeightStore,
    /// First layer bias [hidden_dim]
    b1: Vec<f32>,
    /// Second layer weights [output_dim, hidden_dim]
    w2: ContiguousWeightStore,
    /// Second layer bias [output_dim]
    b2: Vec<f32>,
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
}

impl From<SparsityPredictor> for SparsityPredictorSerde {
    fn from(p: SparsityPredictor) -> Self {
        let w1 = (0..p.hidden_dim)
            .map(|r| p.w1.get_weights(r).to_vec())
            .collect();
        let w2 = (0..p.output_dim)
            .map(|r| p.w2.get_weights(r).to_vec())
            .collect();
        Self {
            w1,
            b1: p.b1,
            w2,
            b2: p.b2,
            input_dim: p.input_dim,
            hidden_dim: p.hidden_dim,
            output_dim: p.output_dim,
        }
    }
}

impl From<SparsityPredictorSerde> for SparsityPredictor {
    fn from(s: SparsityPredictorSerde) -> Self {
        Self::from_weights(s.w1, s.b1, s.w2, s.b2)
    }
}

/// AdamW optimizer state for mini-batch training of [`SparsityPredictor`].
#[derive(Debug, Clone)]
pub struct PredictorAdamW {
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
}

impl PredictorAdamW {
    pub fn new(predictor: &SparsityPredictor) -> Self {
        Self {
            m_w1: vec![0.0; predictor.hidden_dim * predictor.input_dim],
            v_w1: vec![0.0; predictor.hidden_dim * predictor.input_dim],
            m_b1: vec![0.0; predictor.hidden_dim],
            v_b1: vec![0.0; predictor.hidden_dim],
            m_w2: vec![0.0; predictor.output_dim * predictor.hidden_dim],
            v_w2: vec![0.0; predictor.output_dim * predictor.hidden_dim],
            m_b2: vec![0.0; predictor.output_dim],
            v_b2: vec![0.0; predictor.output_dim],
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            grad_clip_norm: 1.0,
        }
    }
}

#[inline]
fn stable_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl SparsityPredictor {
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        // Kaiming/He init for ReLU Layer 1, Xavier init for sigmoid Layer 2.
        let std1 = (2.0 / input_dim.max(1) as f64).sqrt();
        let std2 = (2.0 / (hidden_dim + output_dim).max(1) as f64).sqrt();
        let dist1 = Normal::new(0.0, std1).unwrap();
        let dist2 = Normal::new(0.0, std2).unwrap();

        let mut w1 = ContiguousWeightStore::new(hidden_dim, input_dim);
        for r in 0..hidden_dim {
            let row = w1.get_weights_mut(r);
            for w in row.iter_mut() {
                *w = dist1.sample(&mut rng) as f32;
            }
        }
        let b1 = vec![0.0; hidden_dim];

        let mut w2 = ContiguousWeightStore::new(output_dim, hidden_dim);
        for r in 0..output_dim {
            let row = w2.get_weights_mut(r);
            for w in row.iter_mut() {
                *w = dist2.sample(&mut rng) as f32;
            }
        }
        let b2 = vec![0.0; output_dim];

        Self {
            w1,
            b1,
            w2,
            b2,
            input_dim,
            hidden_dim,
            output_dim,
        }
    }

    /// Construct from pre-trained weight matrices with strict shape validation.
    ///
    /// # Panics
    ///
    /// Panics if row lengths or bias lengths are inconsistent.
    pub fn from_weights(
        w1: Vec<Vec<f32>>,
        b1: Vec<f32>,
        w2: Vec<Vec<f32>>,
        b2: Vec<f32>,
    ) -> Self {
        let hidden_dim = w1.len();
        let input_dim = if hidden_dim > 0 { w1[0].len() } else { 0 };
        let output_dim = w2.len();

        assert_eq!(
            b1.len(),
            hidden_dim,
            "SparsityPredictor::from_weights: b1.len() ({}) != hidden_dim ({hidden_dim})",
            b1.len(),
        );
        assert_eq!(
            b2.len(),
            output_dim,
            "SparsityPredictor::from_weights: b2.len() ({}) != output_dim ({output_dim})",
            b2.len(),
        );
        let mut w1_store = ContiguousWeightStore::new(hidden_dim, input_dim);
        for (r, row) in w1.iter().enumerate() {
            assert_eq!(
                row.len(),
                input_dim,
                "SparsityPredictor::from_weights: w1[{r}].len() ({}) != input_dim ({input_dim})",
                row.len(),
            );
            w1_store.set_weights(r, row);
        }
        let mut w2_store = ContiguousWeightStore::new(output_dim, hidden_dim);
        for (r, row) in w2.iter().enumerate() {
            assert_eq!(
                row.len(),
                hidden_dim,
                "SparsityPredictor::from_weights: w2[{r}].len() ({}) != hidden_dim ({hidden_dim})",
                row.len(),
            );
            w2_store.set_weights(r, row);
        }

        Self {
            w1: w1_store,
            b1,
            w2: w2_store,
            b2,
            input_dim,
            hidden_dim,
            output_dim,
        }
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Check whether this predictor matches expected `(input_dim, output_dim)`.
    pub fn validate_dims(&self, expected_in: usize, expected_out: usize) -> Result<(), String> {
        if self.input_dim != expected_in || self.output_dim != expected_out {
            Err(format!(
                "predictor dims ({} -> {}) do not match model ({expected_in} -> {expected_out})",
                self.input_dim, self.output_dim
            ))
        } else {
            Ok(())
        }
    }

    /// Save predictor in compact versioned binary format (`KDP1`, ~4× smaller and
    /// ~50× faster to load than JSON).
    pub fn save_binary(&self, path: &Path) -> io::Result<()> {
        let mut f = io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(BINARY_MAGIC)?;
        f.write_all(&BINARY_VERSION.to_le_bytes())?;
        f.write_all(&(self.input_dim as u64).to_le_bytes())?;
        f.write_all(&(self.hidden_dim as u64).to_le_bytes())?;
        f.write_all(&(self.output_dim as u64).to_le_bytes())?;
        for r in 0..self.hidden_dim {
            for &v in self.w1.get_weights(r) {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        for &v in &self.b1 {
            f.write_all(&v.to_le_bytes())?;
        }
        for r in 0..self.output_dim {
            for &v in self.w2.get_weights(r) {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        for &v in &self.b2 {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()
    }

    /// Load predictor from compact versioned binary format (`KDP1`).
    pub fn load_binary(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_binary_bytes(&bytes)
    }

    fn from_binary_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut cursor = io::Cursor::new(bytes);
        let mut magic = [0u8; 4];
        cursor.read_exact(&mut magic)?;
        if &magic != BINARY_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid predictor magic"));
        }
        let mut u32b = [0u8; 4];
        cursor.read_exact(&mut u32b)?;
        let version = u32::from_le_bytes(u32b);
        if version != BINARY_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported predictor binary version {version}"),
            ));
        }
        let read_u64 = |c: &mut io::Cursor<&[u8]>| -> io::Result<usize> {
            let mut b = [0u8; 8];
            c.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let input_dim = read_u64(&mut cursor)?;
        let hidden_dim = read_u64(&mut cursor)?;
        let output_dim = read_u64(&mut cursor)?;

        let read_f32s = |c: &mut io::Cursor<&[u8]>, count: usize| -> io::Result<Vec<f32>> {
            let mut buf = vec![0u8; count * 4];
            c.read_exact(&mut buf)?;
            Ok(buf
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect())
        };

        let w1_flat = read_f32s(&mut cursor, hidden_dim * input_dim)?;
        let b1 = read_f32s(&mut cursor, hidden_dim)?;
        let w2_flat = read_f32s(&mut cursor, output_dim * hidden_dim)?;
        let b2 = read_f32s(&mut cursor, output_dim)?;

        Ok(Self {
            w1: ContiguousWeightStore::from_row_major(hidden_dim, input_dim, &w1_flat),
            b1,
            w2: ContiguousWeightStore::from_row_major(output_dim, hidden_dim, &w2_flat),
            b2,
            input_dim,
            hidden_dim,
            output_dim,
        })
    }

    /// Save predictor weights (uses binary `KDP1` for `.bin` paths, JSON otherwise).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if path.extension().and_then(|e| e.to_str()) == Some("bin") {
            return self.save_binary(path);
        }
        let json = serde_json::to_string(self).map_err(io::Error::other)?;
        std::fs::write(path, json)
    }

    /// Load predictor weights, auto-detecting compact binary (`KDP1`) or JSON format.
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.starts_with(BINARY_MAGIC) {
            return Self::from_binary_bytes(&bytes);
        }
        serde_json::from_slice(&bytes).map_err(io::Error::other)
    }

    /// Compute raw pre-sigmoid logits into reusable caller-provided scratch buffers.
    ///
    /// Uses 4-row tiled SIMD GEMV (and Rayon for wide output layers), avoiding
    /// both per-token allocations and redundant `exp()` calls.
    pub fn predict_logits_into(
        &self,
        input: &[f32],
        hidden: &mut Vec<f32>,
        logits: &mut Vec<f32>,
    ) {
        assert_eq!(
            input.len(),
            self.input_dim,
            "SparsityPredictor::predict_logits_into: input.len() ({}) != input_dim ({})",
            input.len(),
            self.input_dim,
        );

        // Layer 1: ReLU(W1 * x + b1) using 4-row tiled SIMD GEMV
        hidden.resize(self.hidden_dim, 0.0);
        let h_chunks = self.hidden_dim / 4;
        for c in 0..h_chunks {
            let r = c * 4;
            let dots = gemv_4rows_simd(
                self.w1.get_weights(r),
                self.w1.get_weights(r + 1),
                self.w1.get_weights(r + 2),
                self.w1.get_weights(r + 3),
                input,
            );
            hidden[r] = (dots[0] + self.b1[r]).max(0.0);
            hidden[r + 1] = (dots[1] + self.b1[r + 1]).max(0.0);
            hidden[r + 2] = (dots[2] + self.b1[r + 2]).max(0.0);
            hidden[r + 3] = (dots[3] + self.b1[r + 3]).max(0.0);
        }
        for r in (h_chunks * 4)..self.hidden_dim {
            hidden[r] = (dense_dot_dense_simd(self.w1.get_weights(r), input) + self.b1[r]).max(0.0);
        }

        // Layer 2: W2 * hidden + b2 (raw logits, parallelized for wide MLPs)
        logits.resize(self.output_dim, 0.0);
        if self.output_dim >= 1024 {
            let w2 = &self.w2;
            let b2 = &self.b2;
            let h_slice: &[f32] = hidden;
            logits
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * 64;
                    let len = out_chunk.len();
                    let quads = len / 4;
                    for q in 0..quads {
                        let r = base + q * 4;
                        let dots = gemv_4rows_simd(
                            w2.get_weights(r),
                            w2.get_weights(r + 1),
                            w2.get_weights(r + 2),
                            w2.get_weights(r + 3),
                            h_slice,
                        );
                        out_chunk[q * 4] = dots[0] + b2[r];
                        out_chunk[q * 4 + 1] = dots[1] + b2[r + 1];
                        out_chunk[q * 4 + 2] = dots[2] + b2[r + 2];
                        out_chunk[q * 4 + 3] = dots[3] + b2[r + 3];
                    }
                    for local in (quads * 4)..len {
                        let r = base + local;
                        out_chunk[local] = dense_dot_dense_simd(w2.get_weights(r), h_slice) + b2[r];
                    }
                });
        } else {
            let o_chunks = self.output_dim / 4;
            for c in 0..o_chunks {
                let r = c * 4;
                let dots = gemv_4rows_simd(
                    self.w2.get_weights(r),
                    self.w2.get_weights(r + 1),
                    self.w2.get_weights(r + 2),
                    self.w2.get_weights(r + 3),
                    hidden,
                );
                logits[r] = dots[0] + self.b2[r];
                logits[r + 1] = dots[1] + self.b2[r + 1];
                logits[r + 2] = dots[2] + self.b2[r + 2];
                logits[r + 3] = dots[3] + self.b2[r + 3];
            }
            for r in (o_chunks * 4)..self.output_dim {
                logits[r] = dense_dot_dense_simd(self.w2.get_weights(r), hidden) + self.b2[r];
            }
        }
    }

    /// Predict raw pre-sigmoid importance logits (preferred for ranking/thresholding).
    pub fn predict_logits(&self, input: &[f32]) -> Vec<f32> {
        let mut hidden = Vec::with_capacity(self.hidden_dim);
        let mut logits = Vec::with_capacity(self.output_dim);
        self.predict_logits_into(input, &mut hidden, &mut logits);
        logits
    }

    /// Predict importance probabilities in `[0, 1]` (sigmoid of raw logits).
    pub fn predict(&self, input: &[f32]) -> Vec<f32> {
        let mut logits = self.predict_logits(input);
        for v in &mut logits {
            *v = stable_sigmoid(*v);
        }
        logits
    }

    /// Select top-`k` indices using raw logits in `O(N)` expected time (avoiding
    /// sigmoid saturation at `logit >= 16.64` and `exp()` calls).
    ///
    /// Returned indices are sorted **ascending** for sequential prefetched weight access.
    pub fn select_top_k(&self, input: &[f32], k: usize) -> Vec<usize> {
        let mut hidden = Vec::with_capacity(self.hidden_dim);
        let mut logits = Vec::with_capacity(self.output_dim);
        self.select_top_k_into(input, k, &mut hidden, &mut logits)
    }

    /// Scratch-buffered version of [`Self::select_top_k`] (zero weight/logit scratch reallocs).
    pub fn select_top_k_into(
        &self,
        input: &[f32],
        k: usize,
        hidden: &mut Vec<f32>,
        logits: &mut Vec<f32>,
    ) -> Vec<usize> {
        if k == 0 || self.output_dim == 0 {
            return Vec::new();
        }
        if k >= self.output_dim {
            return (0..self.output_dim).collect();
        }

        self.predict_logits_into(input, hidden, logits);
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let cmp = |a: &(usize, f32), b: &(usize, f32)| -> Ordering {
            // NaN sorts last; higher logit sorts first; lower index breaks ties deterministically.
            match (a.1.is_nan(), b.1.is_nan()) {
                (true, true) => a.0.cmp(&b.0),
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
            }
        };
        if k < indexed.len() {
            indexed.select_nth_unstable_by(k, cmp);
            indexed.truncate(k);
        }
        let mut selected: Vec<usize> = indexed.into_iter().map(|(i, _)| i).collect();
        // Ascending order maximizes sequential DRAM/L2 prefetching in downstream GEMV/AXPY.
        selected.sort_unstable();
        selected
    }

    /// Dynamic threshold-based selection: keeps all indices with `logit > logit_threshold`,
    /// clamped to `[min_k, max_k]` and returned in ascending index order.
    pub fn select_above_threshold(
        &self,
        input: &[f32],
        logit_threshold: f32,
        min_k: usize,
        max_k: usize,
    ) -> Vec<usize> {
        let min_k = min_k.min(self.output_dim);
        let max_k = max_k.min(self.output_dim).max(min_k);
        if max_k == 0 {
            return Vec::new();
        }
        let logits = self.predict_logits(input);
        let mut selected: Vec<usize> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if !v.is_nan() && v > logit_threshold { Some(i) } else { None })
            .collect();

        if selected.len() < min_k {
            return self.select_top_k(input, min_k);
        }
        if selected.len() > max_k {
            selected.select_nth_unstable_by(max_k, |&a, &b| {
                logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
            });
            selected.truncate(max_k);
            selected.sort_unstable();
        }
        selected
    }

    /// Train one step via **mean-normalized** BCE distillation (eliminating
    /// `O(output_dim)` gradient explosion and dead-ReLU collapse).
    pub fn train_step(&mut self, input: &[f32], target_scores: &[f32], lr: f32) {
        self.train_step_weighted(input, target_scores, lr, 1.0);
    }

    /// Train one step with positive-class weighting `pos_weight` (e.g., `(1 - p) / p`
    /// when training on sparse binary top-k masks so false negatives are penalized more).
    pub fn train_step_weighted(
        &mut self,
        input: &[f32],
        target_scores: &[f32],
        lr: f32,
        pos_weight: f32,
    ) {
        assert_eq!(input.len(), self.input_dim);
        assert_eq!(target_scores.len(), self.output_dim);
        if self.output_dim == 0 || self.hidden_dim == 0 {
            return;
        }

        let mut hidden = Vec::with_capacity(self.hidden_dim);
        let mut logits = Vec::with_capacity(self.output_dim);
        self.predict_logits_into(input, &mut hidden, &mut logits);

        let inv_out = 1.0 / self.output_dim as f32;
        let mut d_hidden = vec![0.0f32; self.hidden_dim];

        // Backward through Layer 2 using SIMD AXPY.
        for i in 0..self.output_dim {
            let p = stable_sigmoid(logits[i]);
            let t = target_scores[i];
            // Weighted mean BCE derivative w.r.t. logit:
            //   L = -(pos_weight * t * log(p) + (1 - t) * log(1 - p)) / output_dim
            //   dL/dz = (pos_weight * t * (p - 1) + (1 - t) * p) / output_dim
            let grad = (pos_weight * t * (p - 1.0) + (1.0 - t) * p) * inv_out;
            if grad != 0.0 {
                axpy_simd(&mut d_hidden, self.w2.get_weights(i), grad);
                axpy_simd(self.w2.get_weights_mut(i), &hidden, -lr * grad);
                self.b2[i] -= lr * grad;
            }
        }

        // Backward through ReLU (exact: ReLU(z) > 0 iff z > 0) and Layer 1.
        for i in 0..self.hidden_dim {
            if hidden[i] > 0.0 {
                let grad = d_hidden[i];
                if grad != 0.0 {
                    axpy_simd(self.w1.get_weights_mut(i), input, -lr * grad);
                    self.b1[i] -= lr * grad;
                }
            }
        }
    }

    /// Mini-batch AdamW update with positive-class weighted mean BCE and global
    /// gradient-norm clipping. Returns mean weighted BCE loss across the batch.
    pub fn train_batch_adamw(
        &mut self,
        inputs: &[&[f32]],
        targets: &[&[f32]],
        lr: f32,
        pos_weight: f32,
        opt: &mut PredictorAdamW,
    ) -> f32 {
        let batch = inputs.len();
        assert_eq!(batch, targets.len());
        if batch == 0 || self.output_dim == 0 || self.hidden_dim == 0 {
            return 0.0;
        }

        let mut g_w1 = vec![0.0f32; self.hidden_dim * self.input_dim];
        let mut g_b1 = vec![0.0f32; self.hidden_dim];
        let mut g_w2 = vec![0.0f32; self.output_dim * self.hidden_dim];
        let mut g_b2 = vec![0.0f32; self.output_dim];

        let mut hidden = Vec::with_capacity(self.hidden_dim);
        let mut logits = Vec::with_capacity(self.output_dim);
        let mut d_hidden = vec![0.0f32; self.hidden_dim];
        let inv_scale = 1.0 / (batch * self.output_dim) as f32;
        let mut total_loss = 0.0f64;

        for (&inp, &tgt) in inputs.iter().zip(targets.iter()) {
            assert_eq!(inp.len(), self.input_dim);
            assert_eq!(tgt.len(), self.output_dim);
            self.predict_logits_into(inp, &mut hidden, &mut logits);
            d_hidden.fill(0.0);

            for i in 0..self.output_dim {
                let z = logits[i];
                let p = stable_sigmoid(z);
                let t = tgt[i];
                // Stable BCE: max(z, 0) - z*t + log(1 + exp(-|z|))
                let log1p = (-z.abs()).exp().ln_1p();
                let pos_term = pos_weight * t * (log1p + (-z).max(0.0));
                let neg_term = (1.0 - t) * (log1p + z.max(0.0));
                total_loss += (pos_term + neg_term) as f64;

                let grad = (pos_weight * t * (p - 1.0) + (1.0 - t) * p) * inv_scale;
                if grad != 0.0 {
                    axpy_simd(&mut d_hidden, self.w2.get_weights(i), grad);
                    let row_off = i * self.hidden_dim;
                    axpy_simd(&mut g_w2[row_off..row_off + self.hidden_dim], &hidden, grad);
                    g_b2[i] += grad;
                }
            }

            for i in 0..self.hidden_dim {
                if hidden[i] > 0.0 {
                    let grad = d_hidden[i];
                    if grad != 0.0 {
                        let row_off = i * self.input_dim;
                        axpy_simd(&mut g_w1[row_off..row_off + self.input_dim], inp, grad);
                        g_b1[i] += grad;
                    }
                }
            }
        }

        // Global gradient-norm clipping.
        let norm_sq: f64 = g_w1.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>()
            + g_b1.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>()
            + g_w2.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>()
            + g_b2.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>();
        let norm = norm_sq.sqrt() as f32;
        let clip_scale = if opt.grad_clip_norm > 0.0 && norm > opt.grad_clip_norm {
            opt.grad_clip_norm / norm
        } else {
            1.0
        };

        opt.step = opt.step.saturating_add(1);
        let t = opt.step as f64;
        let bc1 = (1.0 - (opt.beta1 as f64).powf(t)) as f32;
        let bc2 = (1.0 - (opt.beta2 as f64).powf(t)) as f32;
        let (b1_c, b2_c, eps, wd) = (opt.beta1, opt.beta2, opt.eps, opt.weight_decay);

        let adamw_slice = |params: &mut [f32], grads: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
            for idx in 0..params.len() {
                let g = grads[idx] * clip_scale;
                m[idx] = b1_c * m[idx] + (1.0 - b1_c) * g;
                v[idx] = b2_c * v[idx] + (1.0 - b2_c) * g * g;
                let m_hat = m[idx] / bc1;
                let v_hat = v[idx] / bc2;
                params[idx] *= 1.0 - lr * decay;
                params[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        };

        for r in 0..self.hidden_dim {
            let off = r * self.input_dim;
            adamw_slice(
                self.w1.get_weights_mut(r),
                &g_w1[off..off + self.input_dim],
                &mut opt.m_w1[off..off + self.input_dim],
                &mut opt.v_w1[off..off + self.input_dim],
                wd,
            );
        }
        adamw_slice(&mut self.b1, &g_b1, &mut opt.m_b1, &mut opt.v_b1, 0.0);

        for r in 0..self.output_dim {
            let off = r * self.hidden_dim;
            adamw_slice(
                self.w2.get_weights_mut(r),
                &g_w2[off..off + self.hidden_dim],
                &mut opt.m_w2[off..off + self.hidden_dim],
                &mut opt.v_w2[off..off + self.hidden_dim],
                wd,
            );
        }
        adamw_slice(&mut self.b2, &g_b2, &mut opt.m_b2, &mut opt.v_b2, 0.0);

        (total_loss / (batch * self.output_dim) as f64) as f32
    }

    /// Evaluate top-`k` recall against ground-truth active index sets.
    pub fn eval_recall_at_k(&self, inputs: &[&[f32]], true_top_k: &[Vec<usize>], k: usize) -> f32 {
        if inputs.is_empty() || k == 0 {
            return 1.0;
        }
        let mut hidden = Vec::with_capacity(self.hidden_dim);
        let mut logits = Vec::with_capacity(self.output_dim);
        let mut sum_recall = 0.0f64;
        for (&inp, truth) in inputs.iter().zip(true_top_k.iter()) {
            if truth.is_empty() {
                sum_recall += 1.0;
                continue;
            }
            let pred = self.select_top_k_into(inp, k, &mut hidden, &mut logits);
            let hits = truth.iter().filter(|id| pred.binary_search(id).is_ok()).count();
            sum_recall += hits as f64 / truth.len() as f64;
        }
        (sum_recall / inputs.len() as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predict_output_shape() {
        let predictor = SparsityPredictor::new(64, 32, 12, 42);
        let input = vec![0.5f32; 64];
        let scores = predictor.predict(&input);
        assert_eq!(scores.len(), 12);
    }

    #[test]
    fn test_predict_output_range() {
        let predictor = SparsityPredictor::new(64, 32, 12, 42);
        let input: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let scores = predictor.predict(&input);
        for (i, &s) in scores.iter().enumerate() {
            assert!((0.0..=1.0).contains(&s), "Score at {i} out of [0,1]: {s}");
        }
    }

    #[test]
    fn test_select_top_k_ranks_beyond_sigmoid_saturation_and_sorts_ascending() {
        // Construct predictor whose logits are [20.0, 35.0, 25.0, 40.0, 18.0]
        // (all > 16.64 so sigmoid saturates to exact 1.0f32 for all 5!).
        let w1 = vec![vec![1.0, 0.0]];
        let b1 = vec![0.0];
        let w2 = vec![vec![20.0], vec![35.0], vec![25.0], vec![40.0], vec![18.0]];
        let b2 = vec![0.0; 5];
        let predictor = SparsityPredictor::from_weights(w1, b1, w2, b2);
        let selected = predictor.select_top_k(&[1.0, 0.0], 2);
        // True top-2 logits are indices 3 (40.0) and 1 (35.0), returned ascending [1, 3].
        assert_eq!(selected, vec![1, 3]);
    }

    #[test]
    fn test_select_top_k_count_and_bounds() {
        let predictor = SparsityPredictor::new(64, 32, 12, 42);
        let input = vec![1.0f32; 64];
        let selected = predictor.select_top_k(&input, 5);
        assert_eq!(selected.len(), 5);
        assert!(selected.windows(2).all(|w| w[0] < w[1]), "must be strictly ascending");
        assert!(selected.iter().all(|&i| i < 12));
        assert_eq!(predictor.select_top_k(&input, 20), (0..12).collect::<Vec<_>>());
        assert!(predictor.select_top_k(&input, 0).is_empty());
    }

    #[test]
    fn test_train_step_and_adamw_reduce_loss_on_wide_output() {
        // Wide output_dim = 512 previously blew up with unnormalized sum-BCE.
        let mut predictor = SparsityPredictor::new(32, 32, 512, 42);
        let input: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.2).sin()).collect();
        let mut target = vec![0.0f32; 512];
        for i in (0..512).step_by(10) {
            target[i] = 1.0;
        }
        let mut opt = PredictorAdamW::new(&predictor);
        let loss0 = predictor.train_batch_adamw(&[&input], &[&target], 1e-2, 9.0, &mut opt);
        let mut last_loss = loss0;
        for _ in 0..80 {
            last_loss = predictor.train_batch_adamw(&[&input], &[&target], 1e-2, 9.0, &mut opt);
        }
        assert!(last_loss.is_finite() && last_loss < loss0 * 0.2, "loss0={loss0}, last={last_loss}");
        let truth: Vec<usize> = (0..512).step_by(10).collect();
        let recall = predictor.eval_recall_at_k(&[&input], &[truth.clone()], truth.len());
        assert!(recall > 0.95, "recall@k too low: {recall}");
    }

    #[test]
    fn test_save_load_json_and_binary_roundtrip() {
        let predictor = SparsityPredictor::new(32, 16, 12, 42);
        let input = vec![0.5f32; 32];
        let original = predictor.predict_logits(&input);

        let dir = std::env::temp_dir().join("klearu_test_predictor_v2");
        std::fs::create_dir_all(&dir).unwrap();

        let json_path = dir.join("pred.json");
        predictor.save(&json_path).unwrap();
        let from_json = SparsityPredictor::load(&json_path).unwrap();
        assert_eq!(original, from_json.predict_logits(&input));

        let bin_path = dir.join("pred.bin");
        predictor.save(&bin_path).unwrap();
        let from_bin = SparsityPredictor::load(&bin_path).unwrap();
        assert_eq!(original, from_bin.predict_logits(&input));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_from_weights_validates_and_matches() {
        let w1 = vec![vec![0.5, -0.5, 1.0], vec![-1.0, 0.25, 0.5]];
        let b1 = vec![0.1, -0.2];
        let w2 = vec![vec![1.0, -1.0], vec![0.5, 0.5], vec![-0.25, 2.0]];
        let b2 = vec![0.0, 0.2, -0.1];
        let p = SparsityPredictor::from_weights(w1, b1, w2, b2);
        assert_eq!(p.input_dim(), 3);
        assert_eq!(p.hidden_dim(), 2);
        assert_eq!(p.output_dim(), 3);
        let logits = p.predict_logits(&[1.0, 2.0, 3.0]);
        // h0 = max(0, 0.5 - 1.0 + 3.0 + 0.1) = 2.6; h1 = max(0, -1 + 0.5 + 1.5 - 0.2) = 0.8
        assert!((logits[0] - (2.6 - 0.8)).abs() < 1e-5);
        assert!((logits[1] - (0.5 * 2.6 + 0.5 * 0.8 + 0.2)).abs() < 1e-5);
        assert!((logits[2] - (-0.25 * 2.6 + 2.0 * 0.8 - 0.1)).abs() < 1e-5);
    }

    #[test]
    #[should_panic(expected = "b1.len()")]
    fn test_from_weights_rejects_bad_bias() {
        let _ = SparsityPredictor::from_weights(vec![vec![1.0; 4]], vec![], vec![vec![1.0]], vec![0.0]);
    }
}
