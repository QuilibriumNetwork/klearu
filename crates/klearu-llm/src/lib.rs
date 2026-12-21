pub mod bilinear;
pub mod cats_teal;
pub mod config;
pub mod error;
pub mod generate;
pub mod model;
pub mod tensor;
pub mod similarity;

#[cfg(feature = "native-io")]
pub mod tokenizer;
#[cfg(feature = "native-io")]
pub mod weight;

#[cfg(feature = "sparse")]
pub mod sparse;

#[cfg(feature = "vision")]
pub mod vlm;

#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod gpu;

pub use config::LlmConfig;
pub use error::{LlmError, Result};
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use gpu::{GpuLayerKvCache, GpuLlmBackend, GpuLlmKvCache, GpuLlmModel, GpuLlmWeight, GpuWy};
pub use klearu_accel::e8::{E8Bits, HadamardMode};
pub use klearu_accel::leech::LeechBits;
pub use klearu_accel::wy::{peak_coherence, CompactWy};
pub use model::Model;
