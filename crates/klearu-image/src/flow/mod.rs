//! Transfusion / Rectified-Flow Continuous-Latent Image Transformer.
//!
//! Replaces flat discrete VQ tokenization and 1D raster autoregression with:
//!   - **Continuous VAE latents** (`[C, H, W]`, zero quantization loss — full
//!     continuous VAE reconstruction ceiling).
//!   - **Bidirectional joint attention** with **2D RoPE** (Flux convention:
//!     `(0, 0)` on text prefix, `(1+row, 1+col)` on image patches) and per-head
//!     **QK-Norm** for stable training.
//!   - **Pretrained continuous text conditioning** (e.g., frozen CLIP-L token
//!     sequence + pooled embedding) injected via both joint self-attention and
//!     PixArt-α **AdaLN-Single** modulation alongside sinusoidal timestep `t`.
//!   - **Native in-context image editing**: optional clean/marked-up reference
//!     image latents share the same 2D RoPE coordinates and attention trunk as
//!     the noisy target latents.
//!   - **Rectified Flow Matching** (`x_t = (1-t)·ε + t·x_1`, target velocity
//!     `v = x_1 - ε`, logit-normal `t`, batched `B=2` CFG, Euler/Heun ODE).
//!   - **True batched microbatching** (`[B * S, d]` fused QKV and Gate+Up BLAS
//!     contractions, Rayon-parallel bidirectional SDPA, EMA shadow weights).

pub mod backward;
pub mod checkpoint;
pub mod meanflow;
pub mod model;
pub mod optim;
pub mod sample;
pub mod video3d;
#[cfg(test)]
mod tests;

pub use backward::{flow_backward, flow_forward_train, flow_train_step, FlowBatchInput, FlowForwardCache};
pub use checkpoint::{load_flow_model, load_flow_with_optimizer, save_flow_model, save_flow_with_optimizer, FlowDataset};
pub use model::{FlowBlock, FlowConfig, FlowImageTransformer, FlowLinear, FlowRmsNorm};
pub use optim::{FlowAdamW, FlowAdamWConfig, FlowEma, FlowGradients};
pub use sample::{sample_flow_latents, FlowSampleConfig, OdeSolver};
pub use video3d::{
    compute_rope_3d_tables, decode_video3d_latents_with_vae3d,
    hodge_curl_free_loss_and_grad_video3d, patchify_video_3d, sample_video3d_meanflow_latents,
    unpatchify_video_3d, video3d_meanflow_train_step, DecodedVideo3d, FlowVideo3dConfig,
    FlowVideoTransformer3d, Video3dAdamW, Video3dBatchInput, Video3dBlockCache,
    Video3dBrenierCoupler, Video3dForwardCache, Video3dGrads, Video3dMeanFlowMetrics,
    Video3dMeanFlowOptions, Video3dSampleConfig,
};
