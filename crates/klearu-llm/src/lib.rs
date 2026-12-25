pub mod bilinear;
pub mod cats_teal;
pub mod config;
pub mod ds41_compress;
pub mod ds41_sidecar;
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

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub mod gpu;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub mod gpu_deepseek_v41;

pub use config::{
    ds41_adaptive_k_override, ds41_cold_min_keep_override, ds41_cold_skip_thresh_override,
    ds41_expert_cache_mode_override, ds41_expert_mask_override, ds41_expert_sidecar_override,
    ds41_router_prefetch_override, ds41_s3fifo_override, runtime_max_context_cap,
    set_ds41_adaptive_k_override, set_ds41_cold_min_keep_override,
    set_ds41_cold_skip_thresh_override, set_ds41_expert_cache_mode_override,
    set_ds41_expert_mask_override, set_ds41_expert_sidecar_override,
    set_ds41_router_prefetch_override, set_ds41_s3fifo_override,
    set_runtime_max_context_override, set_vram_expert_cache_mb_override,
    vram_expert_cache_mb_override, Csa2LayerMode, DeepseekV41Config, DeepseekV41QuantConfig,
    ExpertCacheMode, LlmConfig, DEFAULT_RUNTIME_MAX_CONTEXT,
};
pub use error::{LlmError, Result};
#[cfg(feature = "native-io")]
pub use generate::pipeline::top_k_softmax_from_logits;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub use gpu::{
    GpuLayerKvCache, GpuLlmBackend, GpuLlmKvCache, GpuLlmModel, GpuLlmWeight, GpuWy,
    SpeculativeStepOutcome,
};
pub use klearu_accel::e8::{E8Bits, HadamardMode};
pub use klearu_accel::leech::LeechBits;
pub use klearu_accel::wy::{peak_coherence, CompactWy};
pub use model::Model;
