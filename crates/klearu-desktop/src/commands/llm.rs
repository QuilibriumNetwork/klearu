//! LLM lifecycle commands. Generation is in `commands::chat`.

use std::path::PathBuf;

use tauri::State;

use crate::engine::llm::{LlmAccelConfig, LlmLoadStatus};
use std::sync::Arc;
use crate::error::Result;
use crate::state::Workspace;

#[tauri::command]
pub async fn llm_load(
    workspace: State<'_, Arc<Workspace>>,
    model_dir: String,
) -> Result<LlmLoadStatus> {
    let mut cfg = LlmAccelConfig::from_memory(&workspace.memory);
    // Automatically enable Co-Residency wired caps (24 GiB wired / 12 GiB experts)
    // whenever visual/diffusion engines are already resident in unified RAM.
    if !cfg.co_residency && workspace.diffusion.residents_loaded() {
        cfg.co_residency = true;
    }
    let data_dir = workspace.data_dir();
    let engine = workspace.llm.clone();
    let path = PathBuf::from(model_dir);
    // Load is heavy (multi-GB safetensors mmap + tokenizer build). Push it
    // off the Tauri event-loop thread so the UI stays responsive.
    tokio::task::spawn_blocking(move || {
        engine
            .lock()
            .load_with_config_and_data_dir(&path, &cfg, Some(&data_dir))
    })
    .await
    .map_err(|e| crate::error::DesktopError::engine(format!("join: {e}")))?
}

#[tauri::command]
pub fn llm_status(workspace: State<'_, Arc<Workspace>>) -> LlmLoadStatus {
    workspace.llm.lock().status()
}

#[tauri::command]
pub fn llm_unload(workspace: State<'_, Arc<Workspace>>) {
    workspace.llm.lock().unload();
}
