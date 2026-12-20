//! Predictor-free runtime sparsity: **CATS** (SwiGLU gate thresholding) and
//! **TEAL** (input activation magnitude thresholding).
//!
//! Unlike learned DejaVu predictors (which require hundreds of MB of predictor
//! weights and per-layer GEMV overhead), CATS and TEAL need only a single scalar
//! threshold `tau_l` per layer (~2 KB JSON total) — or work completely zero-shot
//! via dynamic top-`k` selection:
//!
//! - **CATS (SwiGLU MLP)**: compute `gate = gate_proj(x)` densely (1/3 of MLP),
//!   select neurons where `|silu(gate_i)| * ||W_down[:, i]||_2 > tau_l`, then
//!   execute ONLY `up_proj[active]` and transposed SIMD-AXPY `down_proj_T[active]`.
//! - **TEAL (Dense / GatedDeltaNet projections)**: prune small input activations
//!   `|x_j| <= tau_l` before linear projections using transposed SIMD AXPY, with
//!   early/final layers kept dense for perplexity stability.

use std::path::Path;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::config::LlmConfig;
use crate::error::{LlmError, Result};
use crate::model::block::AttentionLayer;
use crate::model::Model;

/// Maximum scalar score samples retained per layer during quantile calibration.
const MAX_QUANTILE_SAMPLES: usize = 65_536;

/// Select sorted ascending active input indices for TEAL magnitude pruning.
///
/// Returns `true` when strictly fewer than `x.len()` indices are active (caller
/// should run sparse AXPY), or `false` when caller should run dense.
pub fn select_teal_active_indices(
    x: &[f32],
    threshold: f32,
    keep_ratio: f32,
    active: &mut Vec<usize>,
) -> bool {
    let n = x.len();
    if n == 0 {
        active.clear();
        return false;
    }

    if threshold > 0.0 {
        active.clear();
        for (j, &v) in x.iter().enumerate() {
            if v.abs() > threshold {
                active.push(j);
            }
        }
        return active.len() < n;
    }

    let keep_ratio = keep_ratio.clamp(0.0, 1.0);
    if keep_ratio >= 1.0 {
        return false;
    }
    let k = ((n as f32) * keep_ratio).ceil() as usize;
    if k >= n {
        return false;
    }
    if k == 0 {
        active.clear();
        return true;
    }

    let mut scored: Vec<(usize, f32)> = x.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
    scored.select_nth_unstable_by(k, |a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    scored.truncate(k);
    active.clear();
    active.extend(scored.into_iter().map(|(i, _)| i));
    active.sort_unstable();
    true
}

/// Compact (~2 KB JSON) per-layer scalar threshold calibration for CATS + TEAL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatsTealCalibration {
    pub version: u32,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub cats_keep_ratio: f32,
    pub teal_keep_ratio: f32,
    pub protect_first_layers: usize,
    pub protect_last_layers: usize,
    /// Per-layer threshold `tau_l` on `|silu(gate_i)| * ||W_down[:, i]||_2`.
    pub mlp_gate_thresholds: Vec<f32>,
    /// Per-layer threshold `tau_l` on `|x_j|` entering GatedDeltaNet `in_proj_qkv`/`in_proj_z`.
    pub deltanet_in_thresholds: Vec<f32>,
    /// Per-layer threshold `tau_l` on `|o_j|` entering GatedDeltaNet `out_proj`.
    pub deltanet_out_thresholds: Vec<f32>,
}

impl CatsTealCalibration {
    pub const FORMAT_VERSION: u32 = 1;

    /// Save calibration thresholds as compact pretty JSON.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load calibration thresholds from JSON.
    pub fn load(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        let cal: Self = serde_json::from_str(&json)?;
        if cal.version != Self::FORMAT_VERSION {
            return Err(LlmError::InvalidConfig(format!(
                "unsupported CATS/TEAL calibration version {} (expected {})",
                cal.version,
                Self::FORMAT_VERSION
            )));
        }
        Ok(cal)
    }

    /// Validate that calibration dimensions match `config`.
    pub fn validate(&self, config: &LlmConfig) -> Result<()> {
        if self.num_layers != config.num_layers
            || self.hidden_size != config.hidden_size
            || self.intermediate_size != config.intermediate_size
        {
            return Err(LlmError::ShapeMismatch {
                expected: format!(
                    "layers={}, hidden={}, intermediate={}",
                    config.num_layers, config.hidden_size, config.intermediate_size
                ),
                got: format!(
                    "layers={}, hidden={}, intermediate={}",
                    self.num_layers, self.hidden_size, self.intermediate_size
                ),
            });
        }
        if self.mlp_gate_thresholds.len() != config.num_layers
            || self.deltanet_in_thresholds.len() != config.num_layers
            || self.deltanet_out_thresholds.len() != config.num_layers
        {
            return Err(LlmError::InvalidConfig(format!(
                "threshold vector lengths do not match num_layers ({})",
                config.num_layers
            )));
        }
        Ok(())
    }
}

/// Execution policy for a single MLP layer under CATS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CatsPolicy {
    Dense,
    Threshold(f32),
    TopK(f32),
}

/// Execution policy for a single GatedDeltaNet layer under TEAL.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TealPolicy {
    Dense,
    Sparse {
        in_tau: f32,
        out_tau: f32,
        keep_ratio: f32,
    },
}

/// Runtime predictor-free sparsity configuration attached to [`Model`].
///
/// Defaults to 100% lossless dense execution (`cats_keep_ratio = 1.0`,
/// `teal_keep_ratio = 1.0`, `calibration = None`).
#[derive(Debug, Clone)]
pub struct RuntimeSparsityConfig {
    /// Target fraction of SwiGLU MLP neurons to keep (`1.0` = dense, `0.5` = 50% sparse).
    pub cats_keep_ratio: f32,
    /// Target fraction of TEAL input activations to keep (`1.0` = dense).
    pub teal_keep_ratio: f32,
    /// Number of earliest transformer layers protected as dense.
    pub protect_first_layers: usize,
    /// Number of final transformer layers protected as dense.
    pub protect_last_layers: usize,
    /// Optional calibrated per-layer scalar thresholds (~2 KB JSON).
    pub calibration: Option<CatsTealCalibration>,
    /// Optional Compact WY outlier pre-conditioning rank (`0` = disabled).
    pub wy_rank: usize,
}

impl Default for RuntimeSparsityConfig {
    fn default() -> Self {
        Self {
            cats_keep_ratio: 1.0,
            teal_keep_ratio: 1.0,
            protect_first_layers: 2,
            protect_last_layers: 2,
            calibration: None,
            wy_rank: 0,
        }
    }
}

impl RuntimeSparsityConfig {
    /// Create a zero-shot CATS configuration (dynamic top-`k` per layer, early/final protected).
    pub fn cats(keep_ratio: f32) -> Self {
        Self {
            cats_keep_ratio: keep_ratio.clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    /// Create a configuration backed by calibrated per-layer thresholds.
    pub fn from_calibration(cal: CatsTealCalibration) -> Self {
        Self {
            cats_keep_ratio: cal.cats_keep_ratio.clamp(0.0, 1.0),
            teal_keep_ratio: cal.teal_keep_ratio.clamp(0.0, 1.0),
            protect_first_layers: cal.protect_first_layers,
            protect_last_layers: cal.protect_last_layers,
            calibration: Some(cal),
            wy_rank: 0,
        }
    }

    /// Set how many early and final layers remain dense.
    pub fn with_layer_protection(mut self, first: usize, last: usize) -> Self {
        self.protect_first_layers = first;
        self.protect_last_layers = last;
        self
    }

    /// Set TEAL input keep ratio (clamped to `[0.0, 1.0]`).
    pub fn with_teal_keep_ratio(mut self, keep_ratio: f32) -> Self {
        self.teal_keep_ratio = keep_ratio.clamp(0.0, 1.0);
        self
    }

    /// Set Compact WY outlier pre-conditioning rank (`0` = disabled).
    pub fn with_wy_rank(mut self, rank: usize) -> Self {
        self.wy_rank = rank;
        self
    }

    /// Parse optional runtime CATS/TEAL sparsity from environment variables:
    /// - `KLEARU_LLM_CATS_CALIBRATION=<path/to/cats_teal.json>`
    /// - `KLEARU_LLM_CATS_KEEP=<f32>` (e.g. `0.5` keeps 50% of MLP neurons)
    /// - `KLEARU_LLM_TEAL_KEEP=<f32>` (e.g. `0.7` keeps 70% of DeltaNet inputs)
    /// - `KLEARU_LLM_PROTECT_FIRST=<usize>`
    /// - `KLEARU_LLM_PROTECT_LAST=<usize>`
    /// - `KLEARU_LLM_WY_RANK=<usize>` (Compact WY outlier pre-conditioning rank; `0` = off)
    ///
    /// Returns completely disabled (100% lossless) config when unset.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(path_str) = std::env::var("KLEARU_LLM_CATS_CALIBRATION") {
            let trimmed = path_str.trim();
            if !trimmed.is_empty() {
                match CatsTealCalibration::load(Path::new(trimmed)) {
                    Ok(cal) => {
                        cfg = Self::from_calibration(cal);
                    }
                    Err(e) => {
                        tracing::warn!(
                            path = trimmed,
                            error = %e,
                            "failed to load KLEARU_LLM_CATS_CALIBRATION; falling back to env ratios"
                        );
                    }
                }
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_CATS_KEEP") {
            if let Ok(r) = v.trim().parse::<f32>() {
                cfg.cats_keep_ratio = r.clamp(0.0, 1.0);
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_TEAL_KEEP") {
            if let Ok(r) = v.trim().parse::<f32>() {
                cfg.teal_keep_ratio = r.clamp(0.0, 1.0);
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_PROTECT_FIRST") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.protect_first_layers = n;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_PROTECT_LAST") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.protect_last_layers = n;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_WY_RANK") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.wy_rank = n;
            }
        }
        cfg
    }

    /// True if either CATS or TEAL sparsity is enabled.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.cats_keep_ratio < 1.0 || self.teal_keep_ratio < 1.0 || self.calibration.is_some()
    }

    /// True if layer `layer_idx` is protected as dense (early or final layer).
    #[inline]
    pub fn is_layer_protected(&self, layer_idx: usize, num_layers: usize) -> bool {
        layer_idx < self.protect_first_layers
            || layer_idx.saturating_add(self.protect_last_layers) >= num_layers
    }

    /// Determine the CATS execution policy for MLP at `layer_idx`.
    #[inline]
    pub fn mlp_policy(&self, layer_idx: usize, num_layers: usize) -> CatsPolicy {
        if !self.is_active() || self.is_layer_protected(layer_idx, num_layers) {
            return CatsPolicy::Dense;
        }
        if let Some(ref cal) = self.calibration {
            if let Some(&tau) = cal.mlp_gate_thresholds.get(layer_idx) {
                if tau > 0.0 {
                    return CatsPolicy::Threshold(tau);
                }
            }
        }
        let kr = self.cats_keep_ratio.clamp(0.0, 1.0);
        if kr < 1.0 {
            CatsPolicy::TopK(kr)
        } else {
            CatsPolicy::Dense
        }
    }

    /// Determine the TEAL execution policy for GatedDeltaNet at `layer_idx`.
    #[inline]
    pub fn deltanet_policy(&self, layer_idx: usize, num_layers: usize) -> TealPolicy {
        if !self.is_active() || self.is_layer_protected(layer_idx, num_layers) {
            return TealPolicy::Dense;
        }
        let (in_tau, out_tau) = if let Some(ref cal) = self.calibration {
            (
                cal.deltanet_in_thresholds.get(layer_idx).copied().unwrap_or(0.0),
                cal.deltanet_out_thresholds.get(layer_idx).copied().unwrap_or(0.0),
            )
        } else {
            (0.0, 0.0)
        };
        let kr = self.teal_keep_ratio.clamp(0.0, 1.0);
        if in_tau > 0.0 || out_tau > 0.0 || kr < 1.0 {
            TealPolicy::Sparse {
                in_tau,
                out_tau,
                keep_ratio: kr,
            }
        } else {
            TealPolicy::Dense
        }
    }
}

/// Reusable scratch buffers for zero-allocation CATS MLP decode.
#[derive(Default)]
pub struct CatsScratch {
    pub active_neurons: Vec<usize>,
    pub active_vals: Vec<f32>,
}

impl CatsScratch {
    pub fn with_capacity(intermediate_size: usize) -> Self {
        Self {
            active_neurons: Vec::with_capacity(intermediate_size),
            active_vals: Vec::with_capacity(intermediate_size),
        }
    }
}

/// Fast quantile calibrator for CATS (SwiGLU gate thresholds) and TEAL
/// (GatedDeltaNet activation magnitude thresholds).
pub struct CatsTealCalibrator {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    mlp_reservoirs: Vec<ScalarReservoir>,
    dn_in_reservoirs: Vec<ScalarReservoir>,
    dn_out_reservoirs: Vec<ScalarReservoir>,
    rng: StdRng,
}

struct ScalarReservoir {
    samples: Vec<f32>,
    seen: u64,
    cap: usize,
}

impl ScalarReservoir {
    fn new(cap: usize) -> Self {
        Self {
            samples: Vec::with_capacity(cap.min(4096)),
            seen: 0,
            cap,
        }
    }

    fn observe_slice(&mut self, values: &[f32], rng: &mut StdRng) {
        for &v in values {
            if !v.is_finite() {
                continue;
            }
            self.seen += 1;
            if self.samples.len() < self.cap {
                self.samples.push(v);
            } else {
                let slot = rng.gen_range(0..self.seen) as usize;
                if slot < self.cap {
                    self.samples[slot] = v;
                }
            }
        }
    }

    /// Return the quantile corresponding to pruning fraction `prune_fraction = 1 - keep_ratio`.
    fn quantile(&mut self, keep_ratio: f32) -> f32 {
        let kr = keep_ratio.clamp(0.0, 1.0);
        if kr >= 1.0 || self.samples.is_empty() {
            return 0.0;
        }
        let n = self.samples.len();
        let prune_frac = 1.0 - kr;
        let idx = ((prune_frac * (n - 1) as f32).round() as usize).min(n - 1);
        let (_, nth, _) = self
            .samples
            .select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        *nth
    }
}

impl CatsTealCalibrator {
    pub fn new(config: &LlmConfig) -> Self {
        Self {
            num_layers: config.num_layers,
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            mlp_reservoirs: (0..config.num_layers)
                .map(|_| ScalarReservoir::new(MAX_QUANTILE_SAMPLES))
                .collect(),
            dn_in_reservoirs: (0..config.num_layers)
                .map(|_| ScalarReservoir::new(MAX_QUANTILE_SAMPLES))
                .collect(),
            dn_out_reservoirs: (0..config.num_layers)
                .map(|_| ScalarReservoir::new(MAX_QUANTILE_SAMPLES))
                .collect(),
            rng: StdRng::seed_from_u64(0xCA75_7EA1),
        }
    }

    /// Observe one tokenized calibration sequence via an exact dense forward pass.
    pub fn observe_sequence(&mut self, model: &mut Model, token_ids: &[u32]) {
        if token_ids.is_empty() {
            return;
        }
        let hidden_size = model.config.hidden_size;
        let intermediate_size = model.config.intermediate_size;
        let num_layers = model.config.num_layers;

        model.reset_kv_caches();

        let mut hidden = vec![0.0f32; hidden_size];
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        let mut cats_scores = vec![0.0f32; intermediate_size];
        let mut abs_in = vec![0.0f32; hidden_size];
        let mut dn_out_abs = Vec::new();

        for (pos, &token_id) in token_ids.iter().enumerate() {
            model.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..num_layers {
                norm_buf.copy_from_slice(&hidden);
                model.layers[layer_idx].attn_norm.forward(&mut norm_buf);

                match &model.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_into(
                            &norm_buf,
                            pos,
                            &model.rope,
                            model.kv_caches.layer_mut(layer_idx),
                            &mut attn_out,
                        );
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        for (dst, &v) in abs_in.iter_mut().zip(norm_buf.iter()) {
                            *dst = v.abs();
                        }
                        self.dn_in_reservoirs[layer_idx].observe_slice(&abs_in, &mut self.rng);

                        let state = model
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into_with_teal_capture(
                            &norm_buf,
                            state,
                            &mut attn_out,
                            &mut dn_out_abs,
                        );
                        self.dn_out_reservoirs[layer_idx].observe_slice(&dn_out_abs, &mut self.rng);
                    }
                }

                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                    *h += a;
                }

                norm_buf.copy_from_slice(&hidden);
                model.layers[layer_idx].mlp_norm.forward(&mut norm_buf);

                model.layers[layer_idx].mlp.forward_into_with_cats_scores(
                    &norm_buf,
                    &mut mlp_out,
                    &mut gate_buf,
                    &mut up_buf,
                    &mut cats_scores,
                );
                self.mlp_reservoirs[layer_idx].observe_slice(&cats_scores, &mut self.rng);

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }
            }
        }
    }

    /// Finalize per-layer scalar thresholds for target `cats_keep_ratio` and `teal_keep_ratio`,
    /// setting `0.0` (dense) on protected early/final layers.
    pub fn finalize(
        mut self,
        cats_keep_ratio: f32,
        teal_keep_ratio: f32,
        protect_first_layers: usize,
        protect_last_layers: usize,
    ) -> CatsTealCalibration {
        let cats_kr = cats_keep_ratio.clamp(0.0, 1.0);
        let teal_kr = teal_keep_ratio.clamp(0.0, 1.0);
        let mut mlp_gate_thresholds = vec![0.0f32; self.num_layers];
        let mut deltanet_in_thresholds = vec![0.0f32; self.num_layers];
        let mut deltanet_out_thresholds = vec![0.0f32; self.num_layers];

        for l in 0..self.num_layers {
            let protected = l < protect_first_layers
                || l.saturating_add(protect_last_layers) >= self.num_layers;
            if protected {
                continue;
            }
            mlp_gate_thresholds[l] = self.mlp_reservoirs[l].quantile(cats_kr);
            deltanet_in_thresholds[l] = self.dn_in_reservoirs[l].quantile(teal_kr);
            deltanet_out_thresholds[l] = self.dn_out_reservoirs[l].quantile(teal_kr);
        }

        CatsTealCalibration {
            version: CatsTealCalibration::FORMAT_VERSION,
            num_layers: self.num_layers,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            cats_keep_ratio: cats_kr,
            teal_keep_ratio: teal_kr,
            protect_first_layers,
            protect_last_layers,
            mlp_gate_thresholds,
            deltanet_in_thresholds,
            deltanet_out_thresholds,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_teal_threshold_and_topk() {
        let x = vec![0.01, -2.5, 0.05, 3.0, -0.02, 1.2];
        let mut active = Vec::new();
        assert!(select_teal_active_indices(&x, 0.5, 1.0, &mut active));
        assert_eq!(active, vec![1, 3, 5]);

        // Top-50% should pick indices 1, 3, 5 sorted ascending
        assert!(select_teal_active_indices(&x, 0.0, 0.5, &mut active));
        assert_eq!(active, vec![1, 3, 5]);

        // keep_ratio >= 1.0 returns false (dense)
        assert!(!select_teal_active_indices(&x, 0.0, 1.0, &mut active));
    }

    #[test]
    fn test_calibration_roundtrip_and_layer_protection() {
        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 32,
            num_layers: 6,
            max_seq_len: 32,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };
        let mut model = Model::new(config.clone());
        for tok in 0..8 {
            let emb: Vec<f32> = (0..16)
                .map(|j| ((tok * 5 + j * 3) as f32 * 0.17).sin())
                .collect();
            model.embedding.weights.set_weights(tok, &emb);
        }
        for l in &mut model.layers {
            l.attn_norm.weight.fill(1.0);
            l.mlp_norm.weight.fill(1.0);
            for r in 0..32 {
                let g: Vec<f32> = (0..16)
                    .map(|c| ((r * 3 + c) as f32 * 0.13).sin() * if r < 8 { 1.5 } else { 0.05 })
                    .collect();
                l.mlp.gate_proj.weights.set_weights(r, &g);
                l.mlp.up_proj.weights.set_weights(r, &g);
            }
            for r in 0..16 {
                let d: Vec<f32> = (0..32).map(|c| ((r + c * 7) as f32 * 0.11).cos() * 0.5).collect();
                l.mlp.down_proj.weights.set_weights(r, &d);
            }
        }

        let mut cal = CatsTealCalibrator::new(&config);
        cal.observe_sequence(&mut model, &[0, 1, 2, 3, 4, 5]);
        let result = cal.finalize(0.5, 1.0, 2, 1);
        result.validate(&config).unwrap();

        // Layers 0, 1 (first 2) and 5 (last 1) must be protected with threshold 0.0.
        assert_eq!(result.mlp_gate_thresholds[0], 0.0);
        assert_eq!(result.mlp_gate_thresholds[1], 0.0);
        assert_eq!(result.mlp_gate_thresholds[5], 0.0);
        // Middle layers 2, 3, 4 should have positive thresholds.
        assert!(result.mlp_gate_thresholds[2] > 0.0);
        assert!(result.mlp_gate_thresholds[3] > 0.0);
        assert!(result.mlp_gate_thresholds[4] > 0.0);

        // Save/load JSON roundtrip (< 2 KB)
        let path = std::env::temp_dir().join(format!(
            "klearu_cats_cal_{}.json",
            std::process::id()
        ));
        result.save(&path).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert!(meta.len() < 4096, "calibration JSON should be tiny, got {} bytes", meta.len());
        let loaded = CatsTealCalibration::load(&path).unwrap();
        loaded.validate(&config).unwrap();
        assert_eq!(loaded.mlp_gate_thresholds, result.mlp_gate_thresholds);
        std::fs::remove_file(&path).ok();
    }
}
