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
    /// `parser` is called per stderr line; mutate the shared progress and
    /// it'll be flushed to SQLite every flush_window lines.
    pub async fn spawn(
        &self,
        memory: Arc<MemoryStore>,
        data_dir: PathBuf,
        kind: &str,
        label: &str,
        mut cmd: Command,
        parser: ParseFn,
    ) -> Result<i64> {
        let jobs_dir = data_dir.join("jobs");
        std::fs::create_dir_all(&jobs_dir)
            .map_err(|e| DesktopError::Io(format!("create {}: {e}", jobs_dir.display())))?;

        // Render the command line for the audit trail. tokio::Command doesn't
        // expose the program/argv pair directly, so we let the user assemble
        // the label themselves and snapshot whatever `Debug` shows.
        let command_str = format!("{:?}", cmd.as_std());

        // Allocate the row id first so the log filename can include it.
        // Use a placeholder log path; we'll patch it after we know the id.
        let placeholder = jobs_dir.join("pending.log");
        let id = memory.job_insert(kind, label, &command_str, placeholder.to_str().unwrap_or(""))?;
        let log_path = jobs_dir.join(format!("{id}.log"));
        // Update the row with the final log path (uses settings_set-style
        // upsert pattern; cheap).
        memory.job_set_log_path(id, &log_path.to_string_lossy())?;

        let log_file = std::fs::File::create(&log_path)
            .map_err(|e| DesktopError::Io(format!("create log {}: {e}", log_path.display())))?;
        let log_for_stderr = log_file
            .try_clone()
            .map_err(|e| DesktopError::Io(format!("dup log fd: {e}")))?;
        cmd.stdout(Stdio::from(log_file));
        cmd.stderr(Stdio::piped()); // we tee stderr → log + parser
        cmd.kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| DesktopError::engine(format!("spawn job: {e}")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DesktopError::engine("no stderr pipe"))?;

        let (abort_tx, abort_rx) = mpsc::channel::<()>(1);
        self.inner.jobs.lock().insert(id, JobHandle { abort: abort_tx });

        // Drive parsing + persistence on a tokio task. The job outlives this
        // function: the user can navigate away, switch tabs, etc.
        let memory_for_task = memory.clone();
        let inner = self.inner.clone();
        let log_path_for_task = log_path.clone();
        tokio::spawn(async move {
            let res = run_job_loop(
                child, stderr, log_for_stderr, abort_rx, memory_for_task.clone(),
                id, parser, log_path_for_task,
            ).await;
            inner.jobs.lock().remove(&id);
            // Final status — preserves whatever run_job_loop set last (the
            // status defaults to whatever Result yielded).
            if let Err(e) = res {
                tracing::warn!(job_id = id, ?e, "job loop returned error");
                let _ = memory_for_task.job_finish(id, "failed");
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


async fn run_job_loop(
    mut child: Child,
    stderr: tokio::process::ChildStderr,
    mut log_for_stderr: std::fs::File,
    mut abort_rx: mpsc::Receiver<()>,
    memory: Arc<MemoryStore>,
    job_id: i64,
    parser: ParseFn,
    log_path: PathBuf,
) -> Result<()> {
    use std::io::Write;

    let started = std::time::Instant::now();
    let progress = Arc::new(Mutex::new(JobProgress::default()));

    let reader = BufReader::new(stderr);
    let mut lines = reader.lines();

    // Flush progress to SQLite every N lines, otherwise the UI sees stale
    // numbers; updating per-line would be wasteful for chatty trainers.
    const FLUSH_EVERY: usize = 8;
    let mut lines_since_flush = 0usize;

    loop {
        tokio::select! {
            line = lines.next_line() => {
                match line {
                    Ok(Some(line)) => {
                        // Tee to log file.
                        let _ = writeln!(log_for_stderr, "{line}");
                        // Parse → progress.
                        let mut p = progress.lock();
                        parser(&line, &mut p);
                        p.elapsed_s = Some(started.elapsed().as_secs_f32());
                        let json = serde_json::to_string(&*p).unwrap_or_else(|_| "{}".into());
                        drop(p);
                        lines_since_flush += 1;
                        if lines_since_flush >= FLUSH_EVERY {
                            lines_since_flush = 0;
                            let _ = memory.job_update_progress(job_id, &json);
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(?e, job_id, "stderr read error");
                        break;
                    }
                }
            }
            _ = abort_rx.recv() => {
                let _ = child.start_kill();
                // Drain remaining stderr quickly so the log file is complete.
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = writeln!(log_for_stderr, "{line}");
                }
                let _ = child.wait().await;
                let _ = memory.job_finish(job_id, "aborted");
                let _ = log_path; // silence unused warning when no debug log
                return Ok(());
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
    Ok(())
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
}
