//! Error types for `klearu-audio`.

use thiserror::Error;

/// Unified error type for `klearu-audio`.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Underlying filesystem or stream I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Malformed or unsupported RIFF/WAVE payload.
    #[error("invalid WAV data: {0}")]
    InvalidWav(String),

    /// Invalid hyperparameter or configuration value.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Tensor, buffer, or frame dimension mismatch.
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: String,
    },

    /// Safetensors serialization or deserialization failure.
    #[error("safetensors error: {0}")]
    Safetensors(String),

    /// Numerical instability or degenerate linear algebra input.
    #[error("numerical error: {0}")]
    Numerical(String),

    /// Error propagated from `klearu-accel` primitives.
    #[error("klearu-accel error: {0}")]
    Accel(String),

    /// Tokenizer loading or encoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Cooperative cancellation requested during long audio synthesis.
    #[error("audio generation cancelled")]
    Cancelled,
}

/// Crate-local result alias.
pub type Result<T> = std::result::Result<T, AudioError>;
