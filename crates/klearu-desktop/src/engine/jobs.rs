//! Generic long-running-subprocess manager.
//!
//! Used for training (`img_train`, future LLM finetune), distillation
//! (`scripts/distill_from_sdxl.py`), and any other "kick this off and tell
//! me when it's done" workflow. Three responsibilities:
//!
//!   1. Spawn a `Command`, redirect stdout+stderr to a log file, persist a
//!      `jobs` row.
//!   2. While running, parse interesting stderr lines into a `JobProgress`
//!      struct and dump it back to SQLite so polling clients (the UI) see
//!      live progress.
//!   3. On exit, mark the row `completed` / `failed` / `aborted`.
//!
//! No Tauri Channel — polling (`job_get`) is simpler and survives the user
//! switching tabs. The log file is the source of truth for the live tail.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;

use crate::error::{DesktopError, Result};
use crate::memory::MemoryStore;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JobProgress {
    /// Current step / epoch / sample.
    pub step: Option<u64>,
    /// Announced total when known.
    pub total: Option<u64>,
    /// Most recent loss / training metric.
    pub loss: Option<f32>,
    /// Wall-clock seconds since job started.
    pub elapsed_s: Option<f32>,
    /// Free-form: the parser stashes anything else here. The UI renders
    /// keys it knows about, ignores the rest.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Launch parameters for standalone `img_train` training runs (shared between
/// Tauri commands and the embedded LAN server).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrainImageArgs {
    pub manifest: String,
    pub out: String,
    pub steps: u64,
    #[serde(default = "default_img_train_lr")]
    pub lr: f32,
    #[serde(default = "default_img_train_log_every")]
    pub log_every: u64,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub resume: Option<String>,
    #[serde(default)]
    pub bpe: Option<String>,
    /// Path to the `img_train` binary. Falls back to `target/{release,debug}/img_train`.
    #[serde(default)]
    pub binary_path: Option<String>,
    /// Optional user-supplied label for the jobs list.
    #[serde(default)]
    pub label: Option<String>,
    /// MLP architecture: `"swiglu"` (default) | `"etf"` | `"symplectic"`.
    #[serde(default)]
    pub mlp_type: Option<String>,
    /// Orthonormal MUB bases for `--mlp-type etf` (default 8).
    #[serde(default)]
    pub etf_bases: Option<usize>,
    /// Top-k active atoms cap for `--mlp-type etf` (`0` = dense).
    #[serde(default)]
    pub etf_topk: Option<usize>,
    /// Leapfrog layers per block for `--mlp-type symplectic` (default 4).
    #[serde(default)]
    pub symplectic_layers: Option<usize>,
    /// Leapfrog step size `dt` for `--mlp-type symplectic` (default 0.25).
    #[serde(default)]
    pub symplectic_dt: Option<f32>,
    /// Half-rank for non-Abelian SO(d) Cayley rotor (`0` = off).
    #[serde(default)]
    pub cayley_rank: Option<usize>,
    /// Displacement rank for LDR FFT attention `o_proj` (`0` = dense).
    #[serde(default)]
    pub ldr_rank: Option<usize>,
    /// Compact WY Householder preconditioner rank (`0` = off).
    #[serde(default)]
    pub wy_rank: Option<usize>,
    /// Tropical (max, +) attention candidate top-k cap (`0` = dense).
    #[serde(default)]
    pub tropical_topk: Option<usize>,
}

/// Backward-compatible alias for [`TrainImageArgs`].
pub type ImgTrainArgs = TrainImageArgs;

fn default_img_train_lr() -> f32 { 3e-4 }
fn default_img_train_log_every() -> u64 { 100 }

impl TrainImageArgs {
    /// Build CLI arguments for spawning `img_train`, forwarding non-default
    /// exotic linear-algebra architecture flags.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut argv = vec![
            "--manifest".to_string(),
            self.manifest.clone(),
            "--out".to_string(),
            self.out.clone(),
            "--steps".to_string(),
            self.steps.to_string(),
            "--lr".to_string(),
            self.lr.to_string(),
            "--log-every".to_string(),
            self.log_every.to_string(),
        ];
        if let Some(s) = self.seed {
            argv.push("--seed".to_string());
            argv.push(s.to_string());
        }
        if let Some(r) = self.resume.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            argv.push("--resume".to_string());
            argv.push(r.to_string());
        }
        if let Some(b) = self.bpe.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            argv.push("--bpe".to_string());
            argv.push(b.to_string());
        }
        if let Some(mlp) = self.mlp_type.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            if !mlp.is_empty() && mlp != "swiglu" {
                argv.push("--mlp-type".to_string());
                argv.push(mlp);
            }
        }
        if let Some(bases) = self.etf_bases.filter(|&n| n > 0 && n != 8) {
            argv.push("--etf-bases".to_string());
            argv.push(bases.to_string());
        }
        if let Some(topk) = self.etf_topk.filter(|&n| n > 0) {
            argv.push("--etf-topk".to_string());
            argv.push(topk.to_string());
        }
        if let Some(layers) = self.symplectic_layers.filter(|&n| n > 0 && n != 4) {
            argv.push("--symplectic-layers".to_string());
            argv.push(layers.to_string());
        }
        if let Some(dt) = self
            .symplectic_dt
            .filter(|&v| v.is_finite() && v != 0.0 && (v - 0.25).abs() > 1e-6)
        {
            argv.push("--symplectic-dt".to_string());
            argv.push(dt.to_string());
        }
        if let Some(r) = self.cayley_rank.filter(|&n| n > 0) {
            argv.push("--cayley-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(r) = self.ldr_rank.filter(|&n| n > 0) {
            argv.push("--ldr-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(r) = self.wy_rank.filter(|&n| n > 0) {
            argv.push("--wy-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(k) = self.tropical_topk.filter(|&n| n > 0) {
            argv.push("--tropical-topk".to_string());
            argv.push(k.to_string());
        }
        argv
    }

    /// Build a `tokio::process::Command` ready for [`JobManager::spawn`].
    pub fn build_command(&self, binary: &Path) -> Command {
        let mut cmd = Command::new(binary);
        cmd.args(self.to_cli_args());
        cmd
    }
}

/// Launch parameters for `flow_train` continuous-latent Rectified-Flow / MeanFlow
/// Image Transformer runs (shared between Tauri commands and the embedded LAN server).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrainFlowArgs {
    /// Packed `FlowDataset` `.safetensors` (required unless `synthetic` is set).
    #[serde(default)]
    pub dataset: Option<String>,
    /// Optional synthetic dataset size (`--synthetic N`) for CPU smoke / overfit tests.
    #[serde(default)]
    pub synthetic: Option<usize>,
    /// Optional validation `FlowDataset` `.safetensors`.
    #[serde(default)]
    pub validation: Option<String>,
    /// Model preset: `"pilot"` (default) | `"medium"` | `"baseline"`.
    #[serde(default)]
    pub preset: Option<String>,
    /// Output checkpoint path (`--out`).
    pub out: String,
    /// Total optimizer steps (`--steps`).
    pub steps: u64,
    #[serde(default = "default_flow_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_flow_accumulate")]
    pub accumulate: usize,
    #[serde(default = "default_img_train_lr")]
    pub lr: f32,
    #[serde(default = "default_flow_log_every")]
    pub log_every: u64,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub resume: Option<String>,
    /// Path to the `flow_train` binary. Falls back to `target/{release,debug}/flow_train`.
    #[serde(default)]
    pub binary_path: Option<String>,
    /// Optional user-supplied label for the jobs list.
    #[serde(default)]
    pub label: Option<String>,
    /// Optimizer: `"adamw"` (default) | `"muon"` | `"zolotarev-muon"`.
    #[serde(default)]
    pub optimizer: Option<String>,
    /// Log-Sinkhorn OT mini-batch coupling eps (`0` = off).
    #[serde(default)]
    pub sinkhorn_ot: Option<f32>,
    /// SIGReg-ETF latent Gaussianity loss weight (`0` = off).
    #[serde(default)]
    pub sigreg_weight: Option<f32>,
    /// REPA cosine alignment loss weight (`0` = off).
    #[serde(default)]
    pub repa_weight: Option<f32>,
    /// MLP architecture: `"swiglu"` (default) | `"etf"` | `"symplectic"` | `"port-hamiltonian"`.
    #[serde(default)]
    pub mlp_type: Option<String>,
    /// Orthonormal MUB bases for `--mlp-type etf` (default 8).
    #[serde(default)]
    pub etf_bases: Option<usize>,
    /// Top-k active atoms cap for `--mlp-type etf` (`0` = dense).
    #[serde(default)]
    pub etf_topk: Option<usize>,
    /// Leapfrog layers per block for `--mlp-type symplectic` (default 4).
    #[serde(default)]
    pub symplectic_layers: Option<usize>,
    /// Leapfrog step size `dt` for `--mlp-type symplectic` (default 0.25).
    #[serde(default)]
    pub symplectic_dt: Option<f32>,
    /// System V: Port-Hamiltonian layers per block (`--ph-layers`).
    #[serde(default)]
    pub ph_layers: Option<usize>,
    /// System V: Port-Hamiltonian skew-symmetric half-rank (`--ph-skew-rank`).
    #[serde(default)]
    pub ph_skew_rank: Option<usize>,
    /// System V: Port-Hamiltonian PSD dissipation rank (`--ph-diss-rank`).
    #[serde(default)]
    pub ph_diss_rank: Option<usize>,
    /// System V: Port-Hamiltonian RK2 midpoint step size `dt` (`--ph-dt`).
    #[serde(default)]
    pub ph_dt: Option<f32>,
    /// System M: Enable MeanFlow 1–2 step Start-Anchored Forward PDE (`--meanflow`).
    #[serde(default)]
    pub meanflow: Option<bool>,
    /// System M: Boundary flow ratio `P(r == t)` (`--meanflow-flow-ratio`).
    #[serde(default)]
    pub meanflow_flow_ratio: Option<f32>,
    /// System M: Enable zero-initialized span modulation adapter (`--meanflow-span-adapter`).
    #[serde(default)]
    pub meanflow_span_adapter: Option<bool>,
    /// Half-rank for non-Abelian SO(d) Cayley rotor (`0` = off).
    #[serde(default)]
    pub cayley_rank: Option<usize>,
    /// Displacement rank for LDR FFT attention `o_proj` (`0` = dense).
    #[serde(default)]
    pub ldr_rank: Option<usize>,
    /// Compact WY Householder preconditioner rank (`0` = off).
    #[serde(default)]
    pub wy_rank: Option<usize>,
    /// Tropical (max, +) attention candidate top-k cap (`0` = dense).
    #[serde(default)]
    pub tropical_topk: Option<usize>,
    /// Enable live Apple Silicon Metal GPU training (`--gpu`).
    #[serde(default)]
    pub gpu: Option<bool>,
}

fn default_flow_batch_size() -> usize { 4 }
fn default_flow_accumulate() -> usize { 1 }
fn default_flow_log_every() -> u64 { 10 }

impl TrainFlowArgs {
    /// Build CLI arguments for spawning `flow_train`, forwarding System M
    /// (MeanFlow), System V (Port-Hamiltonian), and exotic LA flags.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut argv = Vec::new();
        if let Some(ds) = self.dataset.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            argv.push("--dataset".to_string());
            argv.push(ds.to_string());
        } else if let Some(n) = self.synthetic.filter(|&n| n > 0) {
            argv.push("--synthetic".to_string());
            argv.push(n.to_string());
        }
        if let Some(val) = self.validation.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            argv.push("--validation".to_string());
            argv.push(val.to_string());
        }
        if let Some(preset) = self.preset.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            if !preset.is_empty() && preset != "pilot" {
                argv.push("--preset".to_string());
                argv.push(preset);
            }
        }
        argv.extend([
            "--out".to_string(),
            self.out.clone(),
            "--steps".to_string(),
            self.steps.to_string(),
            "--batch-size".to_string(),
            self.batch_size.max(1).to_string(),
            "--accumulate".to_string(),
            self.accumulate.max(1).to_string(),
            "--lr".to_string(),
            self.lr.to_string(),
            "--log-every".to_string(),
            self.log_every.max(1).to_string(),
        ]);
        if let Some(s) = self.seed {
            argv.push("--seed".to_string());
            argv.push(s.to_string());
        }
        if let Some(r) = self.resume.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            argv.push("--resume".to_string());
            argv.push(r.to_string());
        }
        if let Some(opt) = self.optimizer.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            if !opt.is_empty() && opt != "adamw" {
                argv.push("--optimizer".to_string());
                argv.push(opt);
            }
        }
        if let Some(v) = self.sinkhorn_ot.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--sinkhorn-ot".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.sigreg_weight.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--sigreg-weight".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.repa_weight.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--repa-weight".to_string());
            argv.push(v.to_string());
        }
        if let Some(mlp) = self.mlp_type.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            if !mlp.is_empty() && mlp != "swiglu" {
                argv.push("--mlp-type".to_string());
                argv.push(mlp);
            }
        }
        if let Some(bases) = self.etf_bases.filter(|&n| n > 0 && n != 8) {
            argv.push("--etf-bases".to_string());
            argv.push(bases.to_string());
        }
        if let Some(topk) = self.etf_topk.filter(|&n| n > 0) {
            argv.push("--etf-topk".to_string());
            argv.push(topk.to_string());
        }
        if let Some(layers) = self.symplectic_layers.filter(|&n| n > 0 && n != 4) {
            argv.push("--symplectic-layers".to_string());
            argv.push(layers.to_string());
        }
        if let Some(dt) = self
            .symplectic_dt
            .filter(|&v| v.is_finite() && v != 0.0 && (v - 0.25).abs() > 1e-6)
        {
            argv.push("--symplectic-dt".to_string());
            argv.push(dt.to_string());
        }
        if let Some(layers) = self.ph_layers.filter(|&n| n > 0) {
            argv.push("--ph-layers".to_string());
            argv.push(layers.to_string());
        }
        if let Some(r) = self.ph_skew_rank {
            argv.push("--ph-skew-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(r) = self.ph_diss_rank {
            argv.push("--ph-diss-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(dt) = self.ph_dt.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--ph-dt".to_string());
            argv.push(dt.to_string());
        }
        if self.meanflow == Some(true) {
            argv.push("--meanflow".to_string());
            if let Some(ratio) = self
                .meanflow_flow_ratio
                .filter(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
            {
                argv.push("--meanflow-flow-ratio".to_string());
                argv.push(ratio.to_string());
            }
            if self.meanflow_span_adapter == Some(true) {
                argv.push("--meanflow-span-adapter".to_string());
            }
        }
        if let Some(r) = self.cayley_rank.filter(|&n| n > 0) {
            argv.push("--cayley-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(r) = self.ldr_rank.filter(|&n| n > 0) {
            argv.push("--ldr-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(r) = self.wy_rank.filter(|&n| n > 0) {
            argv.push("--wy-rank".to_string());
            argv.push(r.to_string());
        }
        if let Some(k) = self.tropical_topk.filter(|&n| n > 0) {
            argv.push("--tropical-topk".to_string());
            argv.push(k.to_string());
        }
        if self.gpu == Some(true) {
            argv.push("--gpu".to_string());
        }
        argv
    }

    /// Build a `tokio::process::Command` ready for [`JobManager::spawn`].
    pub fn build_command(&self, binary: &Path) -> Command {
        let mut cmd = Command::new(binary);
        cmd.args(self.to_cli_args());
        cmd
    }
}

/// Launch parameters for `jepa_train` (JEPA World Model: Systems A–D + N, T, U, V),
/// shared between Tauri commands and the embedded LAN server.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TrainJepaArgs {
    /// Latent & observation dimension (`--dim`, default 64).
    #[serde(default, alias = "dim")]
    pub jepa_dim: Option<usize>,
    /// Number of Koopman-JEPA training steps (`--steps`, default 200).
    #[serde(default, alias = "steps")]
    pub jepa_steps: Option<usize>,
    /// SIGReg-ETF isotropic Gaussianity weight (`--sigreg-weight`, default 1.0).
    #[serde(default, alias = "sigreg_weight")]
    pub jepa_sigreg_weight: Option<f32>,
    /// Entropic regularization temperature for Log-Sinkhorn OT (`--sinkhorn-eps`, default 0.1).
    #[serde(default, alias = "sinkhorn_eps")]
    pub jepa_sinkhorn_eps: Option<f64>,
    /// Minibatch size (`--batch-size`, default 48).
    #[serde(default)]
    pub batch_size: Option<usize>,
    /// Action conditioning dimension (`--action-dim`, default 2).
    #[serde(default)]
    pub action_dim: Option<usize>,
    /// Skew-symmetric generator half-rank (`--skew-rank`, default 6).
    #[serde(default)]
    pub skew_rank: Option<usize>,
    /// Adam learning rate (`--lr`, default 0.015).
    #[serde(default)]
    pub lr: Option<f32>,
    /// Deterministic PRNG seed (`--seed`, default 2026).
    #[serde(default)]
    pub seed: Option<u64>,
    /// System N: JL Kalman filter subspace dimension (`--kalman-dim`, default 32).
    #[serde(default, alias = "kalman_dim")]
    pub jepa_kalman_dim: Option<usize>,
    /// System T: Balanced Truncation / Schur SSM rank (`--schur-ssm-rank`, default 12).
    #[serde(default, alias = "schur_ssm_rank")]
    pub jepa_schur_ssm_rank: Option<usize>,
    /// System U: Sylvester cross-modal alignment lambda (`--sylvester-lambda`, default 0.5).
    #[serde(default, alias = "sylvester_lambda")]
    pub jepa_sylvester_lambda: Option<f64>,
    /// System V: Port-Hamiltonian dissipative refiner steps (`--ph-steps`, default 60).
    #[serde(default, alias = "ph_steps")]
    pub jepa_ph_steps: Option<usize>,
    /// Path to the `jepa_train` binary. Falls back to `target/{release,debug}/jepa_train`.
    #[serde(default)]
    pub binary_path: Option<String>,
    /// Optional user-supplied label for the jobs list.
    #[serde(default)]
    pub label: Option<String>,
}

impl TrainJepaArgs {
    /// Build CLI arguments for spawning `jepa_train`, forwarding only explicitly
    /// configured flags so binary defaults remain authoritative when omitted.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut argv = Vec::new();
        if let Some(v) = self.jepa_dim.filter(|&n| n > 0) {
            argv.push("--dim".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_steps.filter(|&n| n > 0) {
            argv.push("--steps".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_sigreg_weight.filter(|&v| v.is_finite() && v >= 0.0) {
            argv.push("--sigreg-weight".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_sinkhorn_eps.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--sinkhorn-eps".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.batch_size.filter(|&n| n > 0) {
            argv.push("--batch-size".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.action_dim.filter(|&n| n > 0) {
            argv.push("--action-dim".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.skew_rank.filter(|&n| n > 0) {
            argv.push("--skew-rank".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.lr.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--lr".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.seed {
            argv.push("--seed".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_kalman_dim.filter(|&n| n > 0) {
            argv.push("--kalman-dim".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_schur_ssm_rank.filter(|&n| n > 0) {
            argv.push("--schur-ssm-rank".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_sylvester_lambda.filter(|&v| v.is_finite() && v >= 0.0) {
            argv.push("--sylvester-lambda".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.jepa_ph_steps {
            argv.push("--ph-steps".to_string());
            argv.push(v.to_string());
        }
        argv
    }

    /// Build a `tokio::process::Command` ready for [`JobManager::spawn`].
    pub fn build_command(&self, binary: &Path) -> Command {
        let mut cmd = Command::new(binary);
        cmd.args(self.to_cli_args());
        cmd
    }
}

/// Launch parameters for `audio_synth` (1–2 step Start-Anchored Audio MeanFlow WAV synthesis),
/// shared between Tauri commands and the embedded LAN server.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SynthAudioArgs {
    /// Text prompt or class seed hashed into the semantic conditioning vector (`--prompt`).
    pub prompt: String,
    /// Number of Forward MeanFlow semigroup NFE steps (`--steps`, 1 or 2 typical).
    #[serde(default)]
    pub steps: Option<usize>,
    /// Output WAV path (`--out`). Defaults to `<data_dir>/audio/synth_<ts>.wav` when omitted.
    #[serde(default)]
    pub out: Option<String>,
    /// Waveform decoder backend: `"mel-agl"` (default) or `"codec"` (`--mode`).
    #[serde(default)]
    pub mode: Option<String>,
    /// Target audio duration in seconds (`--duration`).
    #[serde(default)]
    pub duration: Option<f32>,
    /// Output sample rate in Hz (`--sample-rate`, e.g. 16000, 24000, 48000).
    #[serde(default)]
    pub sample_rate: Option<u32>,
    /// Path to the `audio_synth` binary. Falls back to `target/{release,debug}/audio_synth`.
    #[serde(default)]
    pub binary_path: Option<String>,
    /// Optional user-supplied label for the jobs list.
    #[serde(default)]
    pub label: Option<String>,
}

impl SynthAudioArgs {
    /// Build CLI arguments for spawning `audio_synth`.
    pub fn to_cli_args(&self, resolved_out: Option<&str>) -> Vec<String> {
        let mut argv = vec!["--prompt".to_string(), self.prompt.clone()];
        if let Some(s) = self.steps.filter(|&n| n > 0) {
            argv.push("--steps".to_string());
            argv.push(s.to_string());
        }
        let out_path = resolved_out.or_else(|| {
            self.out
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });
        if let Some(out) = out_path {
            argv.push("--out".to_string());
            argv.push(out.to_string());
        }
        if let Some(mode) = self
            .mode
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        {
            argv.push("--mode".to_string());
            argv.push(mode);
        }
        if let Some(d) = self.duration.filter(|&v| v.is_finite() && v > 0.0) {
            argv.push("--duration".to_string());
            argv.push(d.to_string());
        }
        if let Some(sr) = self.sample_rate.filter(|&v| v >= 8_000) {
            argv.push("--sample-rate".to_string());
            argv.push(sr.to_string());
        }
        argv
    }

    /// Build a `tokio::process::Command` ready for [`JobManager::spawn`].
    pub fn build_command(&self, binary: &Path, resolved_out: Option<&str>) -> Command {
        let mut cmd = Command::new(binary);
        cmd.args(self.to_cli_args(resolved_out));
        cmd
    }
}

/// One pluggable parser per job kind. Each call gets a stderr/stdout line
/// and updates the shared progress struct in place.
pub type ParseFn = fn(&str, &mut JobProgress);

struct JobHandle {
    abort: mpsc::Sender<()>,
}

#[derive(Default, Clone)]
pub struct JobManager {
    inner: Arc<JobManagerInner>,
}

#[derive(Default)]
struct JobManagerInner {
    jobs: Mutex<HashMap<i64, JobHandle>>,
}

impl JobManager {
    pub fn new() -> Self { Self::default() }

    /// Spawn `cmd` as a tracked job. Returns the row id.
    ///
    /// `parser` is called per stderr/stdout line; mutate the shared progress and
    /// it'll be flushed to SQLite as lines arrive.
    pub async fn spawn(
        &self,
        memory: Arc<MemoryStore>,
        data_dir: PathBuf,
        kind: &str,
        label: &str,
        cmd: Command,
        parser: ParseFn,
    ) -> Result<i64> {
        self.spawn_with_on_exit(memory, data_dir, kind, label, cmd, parser, None)
            .await
    }

    /// Spawn `cmd` as a tracked job with an optional `on_exit(final_status)` callback
    /// invoked right after the subprocess exits.
    #[allow(clippy::too_many_arguments)]
    pub async fn spawn_with_on_exit(
        &self,
        memory: Arc<MemoryStore>,
        data_dir: PathBuf,
        kind: &str,
        label: &str,
        mut cmd: Command,
        parser: ParseFn,
        on_exit: Option<Box<dyn FnOnce(String) + Send + 'static>>,
    ) -> Result<i64> {
        let jobs_dir = data_dir.join("jobs");
        std::fs::create_dir_all(&jobs_dir)
            .map_err(|e| DesktopError::Io(format!("create {}: {e}", jobs_dir.display())))?;

        let command_str = format!("{:?}", cmd.as_std());

        let placeholder = jobs_dir.join("pending.log");
        let id = memory.job_insert(kind, label, &command_str, placeholder.to_str().unwrap_or(""))?;
        let log_path = jobs_dir.join(format!("{id}.log"));
        memory.job_set_log_path(id, &log_path.to_string_lossy())?;

        let log_file = std::fs::File::create(&log_path)
            .map_err(|e| DesktopError::Io(format!("create log {}: {e}", log_path.display())))?;
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| DesktopError::engine(format!("spawn job: {e}")))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DesktopError::engine("no stdout pipe"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DesktopError::engine("no stderr pipe"))?;

        let (abort_tx, abort_rx) = mpsc::channel::<()>(1);
        self.inner.jobs.lock().insert(id, JobHandle { abort: abort_tx });

        let memory_for_task = memory.clone();
        let inner = self.inner.clone();
        let log_path_for_task = log_path.clone();
        tokio::spawn(async move {
            let res = run_job_loop(
                child, stdout, stderr, log_file, abort_rx, memory_for_task.clone(),
                id, parser, log_path_for_task,
            ).await;
            inner.jobs.lock().remove(&id);
            let final_status = match res {
                Ok(status_str) => status_str,
                Err(e) => {
                    tracing::warn!(job_id = id, ?e, "job loop returned error");
                    let _ = memory_for_task.job_finish(id, "failed");
                    "failed".to_string()
                }
            };
            if let Some(cb) = on_exit {
                cb(final_status);
            }
        });

        Ok(id)
    }

    pub fn abort(&self, id: i64) -> bool {
        if let Some(h) = self.inner.jobs.lock().get(&id) {
            let _ = h.abort.try_send(());
            tracing::info!(job_id = id, "abort requested");
            true
        } else {
            false
        }
    }
}


#[allow(clippy::too_many_arguments)]
fn process_job_line(
    line: &str,
    log_file: &mut std::fs::File,
    progress: &Mutex<JobProgress>,
    parser: ParseFn,
    started: std::time::Instant,
    lines_since_flush: &mut usize,
    memory: &MemoryStore,
    job_id: i64,
) {
    use std::io::Write;
    const FLUSH_EVERY: usize = 8;

    let _ = writeln!(log_file, "{line}");
    let mut p = progress.lock();
    let prev_step = p.step;
    let prev_total = p.total;
    parser(line, &mut p);
    let step_changed = p.step != prev_step || p.total != prev_total;
    p.elapsed_s = Some(started.elapsed().as_secs_f32());
    let json = serde_json::to_string(&*p).unwrap_or_else(|_| "{}".into());
    drop(p);
    *lines_since_flush += 1;
    if step_changed || *lines_since_flush >= FLUSH_EVERY {
        *lines_since_flush = 0;
        let _ = memory.job_update_progress(job_id, &json);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_job_loop(
    mut child: Child,
    stdout: tokio::process::ChildStdout,
    stderr: tokio::process::ChildStderr,
    mut log_file: std::fs::File,
    mut abort_rx: mpsc::Receiver<()>,
    memory: Arc<MemoryStore>,
    job_id: i64,
    parser: ParseFn,
    log_path: PathBuf,
) -> Result<String> {
    use std::io::Write;

    let started = std::time::Instant::now();
    let progress = Arc::new(Mutex::new(JobProgress::default()));

    let mut stdout_lines = BufReader::new(stdout).lines();
    let mut stderr_lines = BufReader::new(stderr).lines();
    let mut stdout_done = false;
    let mut stderr_done = false;
    let mut lines_since_flush = 0usize;

    while !(stdout_done && stderr_done) {
        tokio::select! {
            line = stdout_lines.next_line(), if !stdout_done => {
                match line {
                    Ok(Some(line)) => {
                        process_job_line(
                            &line,
                            &mut log_file,
                            &progress,
                            parser,
                            started,
                            &mut lines_since_flush,
                            &memory,
                            job_id,
                        );
                    }
                    Ok(None) => stdout_done = true,
                    Err(e) => {
                        tracing::warn!(?e, job_id, "stdout read error");
                        stdout_done = true;
                    }
                }
            }
            line = stderr_lines.next_line(), if !stderr_done => {
                match line {
                    Ok(Some(line)) => {
                        process_job_line(
                            &line,
                            &mut log_file,
                            &progress,
                            parser,
                            started,
                            &mut lines_since_flush,
                            &memory,
                            job_id,
                        );
                    }
                    Ok(None) => stderr_done = true,
                    Err(e) => {
                        tracing::warn!(?e, job_id, "stderr read error");
                        stderr_done = true;
                    }
                }
            }
            _ = abort_rx.recv() => {
                let _ = child.start_kill();
                while !stdout_done {
                    match stdout_lines.next_line().await {
                        Ok(Some(line)) => { let _ = writeln!(log_file, "{line}"); }
                        _ => stdout_done = true,
                    }
                }
                while !stderr_done {
                    match stderr_lines.next_line().await {
                        Ok(Some(line)) => { let _ = writeln!(log_file, "{line}"); }
                        _ => stderr_done = true,
                    }
                }
                let _ = child.wait().await;
                let _ = memory.job_finish(job_id, "aborted");
                let _ = log_path; // silence unused warning when no debug log
                return Ok("aborted".to_string());
            }
        }
    }

    // Final progress flush.
    {
        let p = progress.lock();
        let json = serde_json::to_string(&*p).unwrap_or_else(|_| "{}".into());
        let _ = memory.job_update_progress(job_id, &json);
    }

    let status = child
        .wait()
        .await
        .map_err(|e| DesktopError::engine(format!("wait: {e}")))?;
    let final_status = if status.success() { "completed" } else { "failed" };
    let _ = memory.job_finish(job_id, final_status);
    Ok(final_status.to_string())
}

// ---- progress parsers ------------------------------------------------------

/// Parser for `img_train` log lines. Recognizes:
///   `[img_train] step N/M  loss=X.XXXX  (Y.Ys elapsed, Z.Zs/step)`
pub fn parse_img_train(line: &str, p: &mut JobProgress) {
    let Some(rest) = line.strip_prefix("[img_train] step ") else { return; };
    let slash = match rest.find('/') { Some(i) => i, None => return };
    let after_slash = &rest[slash + 1..];
    let space = match after_slash.find(|c: char| !c.is_ascii_digit()) {
        Some(i) => i, None => return
    };
    if let Ok(step) = rest[..slash].parse::<u64>() {
        p.step = Some(step);
    }
    if let Ok(total) = after_slash[..space].parse::<u64>() {
        p.total = Some(total);
    }
    if let Some(loss_idx) = line.find("loss=") {
        let tail = &line[loss_idx + 5..];
        let end = tail.find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-').unwrap_or(tail.len());
        if let Ok(loss) = tail[..end].parse::<f32>() {
            p.loss = Some(loss);
        }
    }
}

/// Parser for `flow_train` log lines. Recognizes:
///   `[flow_train] step    10/1000 | mse=0.9876 (avg=1.0123) ...`
///   `[flow_train] step    10/1000 | mse=0.9876 ... total=1.2345 | ...`
pub fn parse_flow_train(line: &str, p: &mut JobProgress) {
    let Some(rest) = line.strip_prefix("[flow_train] step ") else { return; };
    let rest = rest.trim_start();
    let Some(slash) = rest.find('/') else { return; };
    let after_slash = &rest[slash + 1..];
    let end_total = after_slash
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after_slash.len());
    if let Ok(step) = rest[..slash].trim().parse::<u64>() {
        p.step = Some(step);
    }
    if let Ok(total) = after_slash[..end_total].parse::<u64>() {
        p.total = Some(total);
    }
    for key in ["total=", "loss=", "mse="] {
        if let Some(idx) = line.find(key) {
            let tail = &line[idx + key.len()..];
            let end = tail
                .find(|c: char| {
                    !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+'
                })
                .unwrap_or(tail.len());
            if let Ok(loss) = tail[..end].parse::<f32>() {
                if loss.is_finite() {
                    p.loss = Some(loss);
                    break;
                }
            }
        }
    }
}

/// Parser for `jepa_train` stdout lines. Recognizes:
///   `  step   40/200  | total=1.23456 | pred=0.45678 | sigreg=...`
pub fn parse_jepa_train(line: &str, p: &mut JobProgress) {
    let trimmed = line.trim_start();
    let Some(rest) = trimmed.strip_prefix("step ") else { return; };
    let rest = rest.trim_start();
    let Some(slash) = rest.find('/') else { return; };
    let after_slash = &rest[slash + 1..];
    let end_total = after_slash
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after_slash.len());
    if let Ok(step) = rest[..slash].trim().parse::<u64>() {
        p.step = Some(step);
    }
    if let Ok(total) = after_slash[..end_total].parse::<u64>() {
        p.total = Some(total);
    }
    for key in ["total=", "loss=", "pred="] {
        if let Some(idx) = trimmed.find(key) {
            let tail = &trimmed[idx + key.len()..];
            let end = tail
                .find(|c: char| {
                    !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+'
                })
                .unwrap_or(tail.len());
            if let Ok(loss) = tail[..end].parse::<f32>() {
                if loss.is_finite() {
                    p.loss = Some(loss);
                    break;
                }
            }
        }
    }
}

/// Parser for `scripts/distill_from_sdxl.py`. Recognizes:
///   `[distill] prompts=N/M ...`
///   `[distill] dropped N (last: REASON)`
pub fn parse_distill(line: &str, p: &mut JobProgress) {
    if let Some(rest) = line.strip_prefix("[distill] prompts=") {
        if let Some(slash) = rest.find('/') {
            if let Ok(n) = rest[..slash].parse::<u64>() {
                p.step = Some(n);
            }
            let after = &rest[slash + 1..];
            let end = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
            if let Ok(t) = after[..end].parse::<u64>() {
                p.total = Some(t);
            }
        }
    }
    if let Some(rest) = line.strip_prefix("[distill] dropped ") {
        let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
        if let Ok(n) = rest[..end].parse::<u64>() {
            p.extra.insert("dropped".into(), serde_json::Value::from(n));
        }
    }
}

/// Parser for `audio_synth` stdout lines. Recognizes:
///   `Synthesized via Mel + Anderson-GL (2-NFE, AGL 35 iters, SC=0.0412, gen+phase=45.2 ms)`
///   `Wrote /path/to/out.wav (24000 Hz, 1 ch, 18000 samples, 0.750 s, RMS=0.2310, peak=0.8500, ...)`
pub fn parse_audio_synth(line: &str, p: &mut JobProgress) {
    let trimmed = line.trim();
    if trimmed.starts_with("Synthesized via ") {
        p.step = Some(1);
        p.total = Some(2);
        if let Some(idx) = trimmed.find("SC=") {
            let tail = &trimmed[idx + 3..];
            let end = tail
                .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                .unwrap_or(tail.len());
            if let Ok(sc) = tail[..end].parse::<f32>() {
                p.loss = Some(sc);
            }
        }
    } else if let Some(rest) = trimmed.strip_prefix("Wrote ") {
        p.step = Some(2);
        p.total = Some(2);
        let path_end = rest.find(" (").unwrap_or(rest.len());
        let out_path = rest[..path_end].trim();
        if !out_path.is_empty() {
            p.extra
                .insert("out_path".into(), serde_json::Value::from(out_path));
        }
    }
}

/// Read the last `max_lines` lines of a log file. The job-detail panel
/// uses this for a live tail without sucking the whole file into memory
/// for long-running trainers.
pub fn tail_log(path: &Path, max_lines: usize) -> Result<Vec<String>> {
    use std::io::{BufRead, BufReader, Seek, SeekFrom};
    const READ_BACK: u64 = 32 * 1024;

    let mut f = std::fs::File::open(path)
        .map_err(|e| DesktopError::Io(format!("open log {}: {e}", path.display())))?;
    let len = f.seek(SeekFrom::End(0)).map_err(io_err)?;
    // Read up to READ_BACK bytes from end; on small files just read the whole thing.
    let start = len.saturating_sub(READ_BACK);
    f.seek(SeekFrom::Start(start)).map_err(io_err)?;
    let reader = BufReader::new(f);
    let lines: Vec<String> = reader.lines().map_while(|l| l.ok()).collect();
    let n = lines.len();
    let skip = n.saturating_sub(max_lines);
    Ok(lines.into_iter().skip(skip).collect())
}

fn io_err(e: std::io::Error) -> DesktopError {
    DesktopError::Io(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_img_train_line() {
        let mut p = JobProgress::default();
        parse_img_train(
            "[img_train] step 250/10000  loss=4.2138  (12.4s elapsed, 0.05s/step)",
            &mut p,
        );
        assert_eq!(p.step, Some(250));
        assert_eq!(p.total, Some(10000));
        assert!((p.loss.unwrap() - 4.2138).abs() < 1e-3);
    }

    #[test]
    fn parses_distill_line() {
        let mut p = JobProgress::default();
        parse_distill("[distill] prompts=3/100 some other text", &mut p);
        assert_eq!(p.step, Some(3));
        assert_eq!(p.total, Some(100));
    }

    #[test]
    fn ignores_irrelevant_lines() {
        let mut p = JobProgress::default();
        parse_img_train("[img_train] saving checkpoint…", &mut p);
        assert_eq!(p.step, None);
    }

    #[test]
    fn train_image_args_exotic_cli_flags() {
        // Default SwiGLU omits all exotic flags.
        let base: TrainImageArgs = serde_json::from_str(
            r#"{"manifest":"/data/m.jsonl","out":"/tmp/o.safetensors","steps":500}"#,
        )
        .unwrap();
        let base_argv = base.to_cli_args();
        assert!(base_argv.contains(&"--manifest".to_string()));
        assert!(!base_argv.iter().any(|a| a == "--mlp-type"));
        assert!(!base_argv.iter().any(|a| a == "--cayley-rank"));
        assert!(!base_argv.iter().any(|a| a == "--tropical-topk"));

        // Non-default exotic options are forwarded verbatim.
        let exotic = TrainImageArgs {
            manifest: "/data/m.jsonl".into(),
            out: "/tmp/o.safetensors".into(),
            steps: 1000,
            lr: 3e-4,
            log_every: 50,
            seed: Some(7),
            resume: None,
            bpe: Some("/data/bpe.json".into()),
            binary_path: None,
            label: None,
            mlp_type: Some("etf".into()),
            etf_bases: Some(16),
            etf_topk: Some(32),
            symplectic_layers: Some(6),
            symplectic_dt: Some(0.15),
            cayley_rank: Some(8),
            ldr_rank: Some(4),
            wy_rank: Some(16),
            tropical_topk: Some(64),
        };
        let argv = exotic.to_cli_args();
        let has_pair = |flag: &str, val: &str| {
            argv.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(has_pair("--mlp-type", "etf"));
        assert!(has_pair("--etf-bases", "16"));
        assert!(has_pair("--etf-topk", "32"));
        assert!(has_pair("--symplectic-layers", "6"));
        assert!(has_pair("--symplectic-dt", "0.15"));
        assert!(has_pair("--cayley-rank", "8"));
        assert!(has_pair("--ldr-rank", "4"));
        assert!(has_pair("--wy-rank", "16"));
        assert!(has_pair("--tropical-topk", "64"));
    }

    #[test]
    fn parses_flow_train_and_jepa_train_lines() {
        let mut pf = JobProgress::default();
        parse_flow_train(
            "[flow_train] step    50/1000 | mse=0.4321 (avg=0.5000) | grad_norm=0.900 | lr=3.00e-4",
            &mut pf,
        );
        assert_eq!(pf.step, Some(50));
        assert_eq!(pf.total, Some(1000));
        assert!((pf.loss.unwrap() - 0.4321).abs() < 1e-4);

        let mut pj = JobProgress::default();
        parse_jepa_train(
            "  step   40/200  | total=0.98765 | pred=0.45678 | sigreg=0.12345 | |mu|=0.050",
            &mut pj,
        );
        assert_eq!(pj.step, Some(40));
        assert_eq!(pj.total, Some(200));
        assert!((pj.loss.unwrap() - 0.98765).abs() < 1e-4);
    }

    #[test]
    fn train_flow_args_meanflow_and_port_hamiltonian_cli_flags() {
        // Minimal payload backward compatibility: omits MeanFlow and PH flags.
        let base: TrainFlowArgs = serde_json::from_str(
            r#"{"dataset":"/data/flow.safetensors","out":"/tmp/f.safetensors","steps":500}"#,
        )
        .unwrap();
        let base_argv = base.to_cli_args();
        assert!(base_argv.windows(2).any(|w| w[0] == "--dataset" && w[1] == "/data/flow.safetensors"));
        assert!(!base_argv.iter().any(|a| a == "--meanflow"));
        assert!(!base_argv.iter().any(|a| a == "--ph-layers"));
        assert!(!base_argv.iter().any(|a| a == "--gpu"));

        // System M (MeanFlow) + System V (Port-Hamiltonian) + live Metal GPU training.
        let mv: TrainFlowArgs = serde_json::from_str(
            r#"{
                "synthetic": 32,
                "out": "/tmp/mf.safetensors",
                "steps": 250,
                "mlp_type": "port-hamiltonian",
                "ph_layers": 3,
                "ph_skew_rank": 8,
                "ph_diss_rank": 12,
                "ph_dt": 0.15,
                "meanflow": true,
                "meanflow_flow_ratio": 0.25,
                "meanflow_span_adapter": true,
                "gpu": true
            }"#,
        )
        .unwrap();
        let argv = mv.to_cli_args();
        let has_pair = |flag: &str, val: &str| {
            argv.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(has_pair("--synthetic", "32"));
        assert!(has_pair("--mlp-type", "port-hamiltonian"));
        assert!(has_pair("--ph-layers", "3"));
        assert!(has_pair("--ph-skew-rank", "8"));
        assert!(has_pair("--ph-diss-rank", "12"));
        assert!(has_pair("--ph-dt", "0.15"));
        assert!(argv.iter().any(|a| a == "--meanflow"));
        assert!(has_pair("--meanflow-flow-ratio", "0.25"));
        assert!(argv.iter().any(|a| a == "--meanflow-span-adapter"));
        assert!(argv.iter().any(|a| a == "--gpu"));
    }

    #[test]
    fn train_jepa_args_cli_flags() {
        // Empty payload emits no extra flags (binary defaults apply).
        let empty: TrainJepaArgs = serde_json::from_str("{}").unwrap();
        assert!(empty.to_cli_args().is_empty());

        let full: TrainJepaArgs = serde_json::from_str(
            r#"{
                "jepa_dim": 64,
                "jepa_steps": 200,
                "jepa_sigreg_weight": 1.0,
                "jepa_sinkhorn_eps": 0.1,
                "jepa_kalman_dim": 32,
                "jepa_schur_ssm_rank": 12,
                "jepa_sylvester_lambda": 0.5,
                "jepa_ph_steps": 60
            }"#,
        )
        .unwrap();
        let argv = full.to_cli_args();
        let has_pair = |flag: &str, val: &str| {
            argv.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(has_pair("--dim", "64"));
        assert!(has_pair("--steps", "200"));
        assert!(has_pair("--sigreg-weight", "1"));
        assert!(has_pair("--sinkhorn-eps", "0.1"));
        assert!(has_pair("--kalman-dim", "32"));
        assert!(has_pair("--schur-ssm-rank", "12"));
        assert!(has_pair("--sylvester-lambda", "0.5"));
        assert!(has_pair("--ph-steps", "60"));
    }

    #[test]
    fn synth_audio_cli_flags_and_parser() {
        let audio: SynthAudioArgs = serde_json::from_str(
            r#"{
                "prompt": "warm harmonic chord",
                "steps": 2,
                "mode": "mel-agl",
                "duration": 1.25,
                "sample_rate": 24000
            }"#,
        )
        .unwrap();
        let audio_argv = audio.to_cli_args(Some("/tmp/out.wav"));
        let has_audio = |flag: &str, val: &str| {
            audio_argv.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(has_audio("--prompt", "warm harmonic chord"));
        assert!(has_audio("--steps", "2"));
        assert!(has_audio("--out", "/tmp/out.wav"));
        assert!(has_audio("--mode", "mel-agl"));
        assert!(has_audio("--duration", "1.25"));
        assert!(has_audio("--sample-rate", "24000"));

        let mut pa = JobProgress::default();
        parse_audio_synth(
            "Synthesized via Mel + Anderson-GL (2-NFE, AGL 35 iters, SC=0.0312, gen+phase=41.0 ms)",
            &mut pa,
        );
        assert_eq!(pa.step, Some(1));
        assert!((pa.loss.unwrap() - 0.0312).abs() < 1e-4);
        parse_audio_synth(
            "Wrote /tmp/out.wav (24000 Hz, 1 ch, 30000 samples, 1.250 s)",
            &mut pa,
        );
        assert_eq!(pa.step, Some(2));
        assert_eq!(pa.total, Some(2));
        assert_eq!(
            pa.extra.get("out_path").and_then(|v| v.as_str()),
            Some("/tmp/out.wav")
        );
    }
}
