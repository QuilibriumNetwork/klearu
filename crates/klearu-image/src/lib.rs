//! klearu-image: transformer-based image generation, designed for CPU training.
//!
//! Dense autoregressive baseline: text prefix → 256 image codewords → decoder.
//! Train with `img_train`; generate with `img_sample` using KV-cached decoding.
//! `accelerate` enables Apple BLAS for CPU training and inference contractions.
//! `metal` enables GPU-resident Metal bf16 inference (`gpu::GpuImageTransformer`,
//! `gpu::GpuDecodeSession`) and GPU VAE encode/decode in `tokenizer`.
//! `cuda` and `hip` enable unified NVIDIA CUDA and AMD ROCm HIP bf16 inference
//! (`gpu_cuda_hip::CudaHipImageTransformer`, `gpu_cuda_hip::CudaHipDecodeSession`,
//! `gpu_cuda_hip::CudaHipFlowTransformer`).
//!
//! Sparse attention and MoE are separate experimental paths, not CLI defaults.
//! CPU trainability and image quality require measurement, not sparsity claims.
//! See TRAINING.md for the single-M1-Max corpus, memory and evaluation plan.
//!
mod attention;

pub mod backward;
pub mod brenier;
pub mod conditioning;
pub mod checkpoint;
pub mod deq;
pub mod distributed;
pub mod error;
pub mod exotic_arch;
pub mod flow;
#[cfg(feature = "metal")]
pub mod gpu;
#[cfg(feature = "metal")]
pub mod gpu_train;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod gpu_cuda_hip;
pub mod grad;
pub mod jepa;
pub mod model;
pub mod moe;
pub mod optim;
pub mod planner;
pub mod port_hamiltonian;
pub mod sample;
pub mod sparse_attention;
pub mod tokenizer;
pub mod train;

pub use error::{ImageGenError, Result};
