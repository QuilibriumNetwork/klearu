//! Incognito / copy-on-write sandbox session lifecycle.
//!
//! On start:
//! 1. Copy-on-write clone the entire golden SQLite database into a fresh
//!    `:memory:` SQLite connection (`PRAGMA secure_delete = ON`) and close the
//!    golden disk DB immediately so ZERO writes can ever touch it.
//!    All existing memories, settings, model paths, and steering vectors remain
//!    readable right away!
//! 2. Flip `llm_incognito` so `.kdskv` prefix snapshots never touch disk.
//!
//! On stop (or reset):
//! - Drop the `:memory:` SQLite DB, reopen the untouched golden disk DB,
//!   and reload golden diffusion settings.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde::Serialize;
use tauri::State;

use crate::error::Result;
use crate::state::{IncognitoSession, Workspace};

#[derive(Debug, Clone, Serialize)]
pub struct IncognitoStatus {
    pub active: bool,
    pub started_at: Option<i64>,
    /// Free-form notes the UI surfaces alongside the toggle so the user
    /// knows exactly what's sandboxed in RAM vs unavailable.
    pub disabled_features: Vec<&'static str>,
    pub blocked_features: Vec<&'static str>,
}

const INCOGNITO_NON_PERSISTED: &[&str] = &[
    "copy-on-write snapshot of golden SQLite DB (all existing models, memories & vectors stay readable; new edits stay in RAM only)",
    "conversation + message history, feedback ratings, steering vectors & settings writes (in-memory only)",
    "LLM KV prefix snapshots (no disk writes)",
    "image & video generation — HiDream-O1, Wan 2.2, SD 1.5 (in-process; delivered as data: URIs, zero disk artifacts)",
];

const INCOGNITO_BLOCKED: &[&str] = &[
    "distillation jobs (entire pipeline is file-handoff to encode_images.py)",
    "offline training & audio synthesis jobs (writes checkpoint / WAV / log files)",
];

pub fn incognito_status_for_workspace(workspace: &Workspace) -> IncognitoStatus {
    let guard = workspace.incognito.read();
    match guard.as_ref() {
        Some(s) => IncognitoStatus {
            active: true,
            started_at: Some(s.started_at),
            disabled_features: INCOGNITO_NON_PERSISTED.to_vec(),
            blocked_features: INCOGNITO_BLOCKED.to_vec(),
        },
        None => IncognitoStatus {
            active: false,
            started_at: None,
            disabled_features: INCOGNITO_NON_PERSISTED.to_vec(),
            blocked_features: INCOGNITO_BLOCKED.to_vec(),
        },
    }
}

/// Shared incognito start implementation used by both Tauri IPC and LAN HTTP.
pub fn start_incognito_workspace(workspace: &Workspace) -> Result<IncognitoStatus> {
    if workspace.is_incognito() {
        return Ok(incognito_status_for_workspace(workspace));
    }
    // Abort any in-flight diffusion job before swapping so nothing mid-flight
    // writes to the regular data dir.
    workspace.diffusion.abort();

    // Copy-on-write clone the entire golden SQLite DB into `:memory:` and close
    // the golden disk connection.
    workspace.memory.enter_incognito()?;
    workspace.llm_incognito.store(true, Ordering::SeqCst);

    let started_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let session = Arc::new(IncognitoSession { started_at });
    *workspace.incognito.write() = Some(session);

    tracing::info!(
        "incognito sandbox started (CoW :memory: DB cloned from golden, zero disk writes)"
    );
    Ok(incognito_status_for_workspace(workspace))
}

/// Shared incognito stop implementation used by both Tauri IPC and LAN HTTP.
pub fn stop_incognito_workspace(workspace: &Workspace) -> Result<IncognitoStatus> {
    if !workspace.is_incognito() {
        return Ok(incognito_status_for_workspace(workspace));
    }
    workspace.diffusion.abort();
    workspace.llm_incognito.store(false, Ordering::SeqCst);

    let session = workspace.incognito.write().take();
    drop(session);

    // Swap MemoryStore back to the untouched golden disk DB. The `:memory:`
    // arena (with every experimental conversation, memory, vector, and setting)
    // is freed back to the system allocator.
    workspace.memory.exit_incognito()?;

    // Re-hydrate golden diffusion settings.
    workspace
        .diffusion
        .set_config(crate::engine::diffusion::DiffusionConfig::from_memory(
            &workspace.memory,
        ));

    tracing::info!("incognito sandbox stopped — golden storage restored");
    Ok(incognito_status_for_workspace(workspace))
}

/// Discard all in-memory experimental mutations and immediately re-fork a clean
/// incognito sandbox from the golden storage.
pub fn reset_incognito_workspace(workspace: &Workspace) -> Result<IncognitoStatus> {
    if workspace.is_incognito() {
        stop_incognito_workspace(workspace)?;
    }
    start_incognito_workspace(workspace)
}

#[tauri::command]
pub fn incognito_status(workspace: State<'_, Arc<Workspace>>) -> IncognitoStatus {
    incognito_status_for_workspace(&workspace)
}

#[tauri::command]
pub fn incognito_start(workspace: State<'_, Arc<Workspace>>) -> Result<IncognitoStatus> {
    start_incognito_workspace(&workspace)
}

#[tauri::command]
pub fn incognito_stop(workspace: State<'_, Arc<Workspace>>) -> Result<IncognitoStatus> {
    stop_incognito_workspace(&workspace)
}

#[tauri::command]
pub fn incognito_reset(workspace: State<'_, Arc<Workspace>>) -> Result<IncognitoStatus> {
    reset_incognito_workspace(&workspace)
}
