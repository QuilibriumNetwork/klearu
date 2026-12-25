//! SIMD vectorization, BF16 quantization, and memory optimizations for SLIDE.
//!
//! This crate provides hardware-accelerated primitives used by the SLIDE
//! algorithm to achieve near-GPU throughput on commodity CPUs:
//!
//! - **simd**: Platform-adaptive SIMD routines (AVX2 / NEON / scalar fallback)
//!   for sparse and dense dot products and scatter-add operations.
//! - **bf16**: BF16 weight quantization with FP32 accumulation, implementing
//!   Mode 1 (full BF16) and Mode 2 (BF16 storage / FP32 gradients) from the
//!   SLIDE paper.
//! - **memory**: Cache-line-aligned contiguous weight storage for vectorized
//!   access patterns.

pub mod balanced_truncation;
pub mod bf16;
pub mod birkhoff;
pub mod blas;
pub mod bregman;
pub mod carleman;
pub mod e8;
pub mod etf;
pub mod fp8_mxfp4;
pub mod fractional_ssm;
pub mod gpu;
pub mod grassmann;
pub mod gromov_wasserstein;
pub mod hodge;
pub mod hutchinson;
pub mod ldr;
pub mod leech;
pub mod lorentz;
pub mod memory;
pub mod moe_compress;
pub mod perron_frobenius;
pub mod pga;
pub mod randomized_la;
pub mod riccati;
pub mod rkhs_cme;
pub mod schur_ssm;
pub mod signature;
pub mod simd;
pub mod sylvester;
pub mod tensor_train;
pub mod tropical;
pub mod wavelet;
pub mod wy;
pub mod zolotarev;
