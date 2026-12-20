//! Weight quantization for fast Metal MMA & CPU inference across large diffusion
//! models (`Flux`, `HiDream-O1`, `Krea 2`, `Wan`, `SDXL`).
//!
//! Supported formats:
//! - **Q8_0**: block-32 signed `i8` + `f16` scales → `1.0625 B/weight` (**1.88×** smaller than bf16).
//! - **Q4_0**: block-32 packed `i4` nibbles + `f16` scales → `0.5625 B/weight` (**3.56×** smaller).
//! - **SVDQuant Q4_0 (`SvdQ4_0`)**: peels a rank-`r` (default 32) FP16/BF16 outlier branch
//!   `U_r V_r^T`, applies block Walsh–Hadamard incoherence `H` to the residual, and packs
//!   `(W - U_r V_r^T) H^T` into `Q4_0` (~**3.2×–3.5×** smaller with near-Q8 accuracy on
//!   AdaLN-modulated diffusion layers, plus zero-cost LoRA fusion into `(U, V)`).
//! - **Hadamard + E8 (`E8Bit3`, `SvdE8`)**: zero-LUT 3.25 bpw Conway–Sloane $E_8$ lattice VQ
//!   (**4.92×** smaller than bf16, `klearu_accel::e8`).
//! - **Hadamard + Leech $\Lambda_{24}$ (`Leech1_5`, `Leech2_5`, `SvdLeech`)**: zero-LUT 1.667 bpw
//!   (**9.60×** vs bf16) and 2.667 bpw (**6.00×** vs bf16) bijective $\Lambda_{24}$ lattice VQ
//!   with optional SVD outlier peeling and Compact WY Householder outlier alignment
//!   (`KLEARU_WEIGHT_QUANT_WY`).

use half::{bf16, f16};
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::e8::{
    choose_hadamard_block_size, fwht_rows_inplace, ContiguousE8WeightStore, E8Bits, HadamardMode,
    DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;
use rayon::prelude::*;

/// Weight storage precision selected for large transformer linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightQuant {
    /// Native 16-bit bfloat16 (lossless default).
    Bf16,
    /// Block-32 symmetric INT8 (`Q8_0`): 1.88× less VRAM & bandwidth, near-lossless.
    Q8_0,
    /// Block-32 symmetric INT4 (`Q4_0`): 3.56× less VRAM & bandwidth.
    Q4_0,
    /// SVDQuant: rank-`rank` BF16 outlier branch + Hadamard rotation + `Q4_0` residual.
    SvdQ4_0 { rank: usize },
    /// Hadamard + Zero-LUT $E_8$ 3.25 bpw lattice VQ (CPU / text encoders / archival).
    E8Bit3,
    /// SVDQuant + Hadamard + $E_8$ 3.25 bpw residual.
    SvdE8 { rank: usize },
    /// Hadamard + Zero-LUT Leech $\Lambda_{24}$ 1.667 bpw lattice VQ (`9.60×` vs BF16).
    Leech1_5,
    /// Hadamard + Zero-LUT Leech $\Lambda_{24}$ 2.667 bpw lattice VQ (`6.00×` vs BF16).
    Leech2_5,
    /// SVDQuant rank-`rank` BF16 outlier branch + Hadamard + Zero-LUT Leech $\Lambda_{24}$ residual.
    SvdLeech { rank: usize, bits: LeechBits },
}

impl WeightQuant {
    /// Parse a string specification matching `KLEARU_WEIGHT_QUANT`.
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim().to_ascii_lowercase();
        if let Some(rest) = s.strip_prefix("svdq4:").or_else(|| s.strip_prefix("svd_q4:")) {
            let rank = rest.parse::<usize>().ok().filter(|&r| r > 0).unwrap_or(32);
            return Self::SvdQ4_0 { rank };
        }
        if let Some(rest) = s.strip_prefix("svde8:").or_else(|| s.strip_prefix("svd_e8:")) {
            let rank = rest.parse::<usize>().ok().filter(|&r| r > 0).unwrap_or(32);
            return Self::SvdE8 { rank };
        }
        if let Some(rest) = s
            .strip_prefix("svdleech1.5:")
            .or_else(|| s.strip_prefix("svdleech15:"))
            .or_else(|| s.strip_prefix("svd_leech1.5:"))
            .or_else(|| s.strip_prefix("svd_leech15:"))
        {
            let rank = rest.parse::<usize>().ok().filter(|&r| r > 0).unwrap_or(32);
            return Self::SvdLeech {
                rank,
                bits: LeechBits::Bit1_5,
            };
        }
        if let Some(rest) = s
            .strip_prefix("svdleech2.5:")
            .or_else(|| s.strip_prefix("svdleech25:"))
            .or_else(|| s.strip_prefix("svd_leech2.5:"))
            .or_else(|| s.strip_prefix("svd_leech25:"))
        {
            let rank = rest.parse::<usize>().ok().filter(|&r| r > 0).unwrap_or(32);
            return Self::SvdLeech {
                rank,
                bits: LeechBits::Bit2_5,
            };
        }
        match s.as_str() {
            "q8" | "q8_0" | "int8" | "8" => Self::Q8_0,
            "q4" | "q4_0" | "int4" | "4" => Self::Q4_0,
            "svdq4" | "svd_q4" | "svdquant" | "nunchaku" => Self::SvdQ4_0 { rank: 32 },
            "e8" | "e8_3" | "e8_3bit" => Self::E8Bit3,
            "svde8" | "svd_e8" => Self::SvdE8 { rank: 32 },
            "leech1.5" | "leech15" | "leech_1_5" | "leech1_5" => Self::Leech1_5,
            "leech2.5" | "leech25" | "leech_2_5" | "leech2_5" => Self::Leech2_5,
            "svdleech1.5" | "svdleech15" | "svd_leech1.5" | "svd_leech15" => Self::SvdLeech {
                rank: 32,
                bits: LeechBits::Bit1_5,
            },
            "svdleech2.5" | "svdleech25" | "svd_leech2.5" | "svd_leech25" => Self::SvdLeech {
                rank: 32,
                bits: LeechBits::Bit2_5,
            },
            _ => Self::Bf16,
        }
    }

    /// Parse `KLEARU_WEIGHT_QUANT`:
    /// - `q8` / `q8_0` / `int8` → `Q8_0`
    /// - `q4` / `q4_0` / `int4` → `Q4_0`
    /// - `svdq4` / `svd_q4` / `svdq4:<rank>` (e.g. `svdq4:32`, `svdq4:16`) → `SvdQ4_0 { rank }`
    /// - `e8` / `e8_3` → `E8Bit3`
    /// - `svde8` / `svde8:<rank>` → `SvdE8 { rank }`
    /// - `leech1.5` / `leech15` → `Leech1_5`
    /// - `leech2.5` / `leech25` → `Leech2_5`
    /// - `svdleech1.5[:rank]` / `svdleech2.5[:rank]` → `SvdLeech { rank, bits }`
    /// - `bf16` / `off` / unset → `Bf16`
    pub fn from_env() -> Self {
        let raw = match std::env::var("KLEARU_WEIGHT_QUANT").ok() {
            Some(v) => v,
            None => return Self::Bf16,
        };
        Self::parse_str(&raw)
    }

    /// Parse `KLEARU_WEIGHT_QUANT_WY` (`0` = disabled, positive integer = Compact WY Householder
    /// outlier-alignment rank `k` applied as `W' = W Q` prior to quantization).
    pub fn wy_rank_from_env() -> usize {
        std::env::var("KLEARU_WEIGHT_QUANT_WY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    }

    /// True if this scheme can quantize a `[out_f, in_f]` weight matrix.
    /// Requires `in_f % 32 == 0` and non-trivial matrix size (`out_f * in_f >= 65_536`).
    #[inline]
    pub fn applies_to(self, out_f: usize, in_f: usize) -> bool {
        !matches!(self, Self::Bf16) && in_f >= 32 && in_f.is_multiple_of(32) && out_f * in_f >= 65_536
    }
}

/// CPU-quantized `Q8_0` matrix ready for direct GPU upload.
#[derive(Debug, Clone)]
pub struct QuantizedQ8_0 {
    /// `[out_f, in_f]` signed `i8` stored as raw `u8` bytes.
    pub data: Vec<u8>,
    /// `[out_f, in_f / 32]` IEEE `f16` scales stored as little-endian bytes (`2 * out_f * (in_f / 32)`).
    pub scales_f16_bytes: Vec<u8>,
}

/// CPU-quantized `Q4_0` matrix ready for direct GPU upload.
#[derive(Debug, Clone)]
pub struct QuantizedQ4_0 {
    /// `[out_f, in_f / 2]` packed nibbles (`lo = (q0 + 8) & 0xF`, `hi = (q1 + 8) << 4`).
    pub data: Vec<u8>,
    /// `[out_f, in_f / 32]` IEEE `f16` scales stored as little-endian bytes.
    pub scales_f16_bytes: Vec<u8>,
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` (`in_f % 32 == 0`) to `Q8_0`.
pub fn quantize_f32_to_q8_0(src: &[f32], out_f: usize, in_f: usize) -> QuantizedQ8_0 {
    assert_eq!(src.len(), out_f * in_f);
    assert!(in_f.is_multiple_of(32));
    let n_groups = in_f / 32;
    let mut data = vec![0u8; out_f * in_f];
    let mut scales_f16_bytes = vec![0u8; out_f * n_groups * 2];

    data.par_chunks_mut(in_f)
        .zip(scales_f16_bytes.par_chunks_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (d_row, s_row))| {
            let s_src = &src[r * in_f..(r + 1) * in_f];
            for g in 0..n_groups {
                let grp = &s_src[g * 32..(g + 1) * 32];
                let mut amax = 0.0_f32;
                for &v in grp {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale_h = f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 });
                let s_f32 = scale_h.to_f32();
                let inv = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };
                let sb = scale_h.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];
                let dst_g = &mut d_row[g * 32..(g + 1) * 32];
                for i in 0..32 {
                    let q = (grp[i] * inv).round().clamp(-127.0, 127.0) as i8;
                    dst_g[i] = q as u8;
                }
            }
        });

    QuantizedQ8_0 { data, scales_f16_bytes }
}

/// Quantize raw little-endian `bf16` bytes `[out_f, in_f]` (`in_f % 32 == 0`) directly to `Q8_0`
/// without materializing an intermediate `f32` matrix.
pub fn quantize_bf16_bytes_to_q8_0(bf16_bytes: &[u8], out_f: usize, in_f: usize) -> QuantizedQ8_0 {
    assert_eq!(bf16_bytes.len(), out_f * in_f * 2);
    assert!(in_f.is_multiple_of(32));
    let n_groups = in_f / 32;
    let row_bytes = in_f * 2;
    let mut data = vec![0u8; out_f * in_f];
    let mut scales_f16_bytes = vec![0u8; out_f * n_groups * 2];

    data.par_chunks_mut(in_f)
        .zip(scales_f16_bytes.par_chunks_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (d_row, s_row))| {
            let b_row = &bf16_bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut vals = [0.0_f32; 32];
            for g in 0..n_groups {
                let g_off = g * 64;
                let mut amax = 0.0_f32;
                for i in 0..32 {
                    let v = bf16::from_le_bytes([b_row[g_off + 2 * i], b_row[g_off + 2 * i + 1]]).to_f32();
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale_h = f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 });
                let s_f32 = scale_h.to_f32();
                let inv = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };
                let sb = scale_h.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];
                let dst_g = &mut d_row[g * 32..(g + 1) * 32];
                for i in 0..32 {
                    let q = (vals[i] * inv).round().clamp(-127.0, 127.0) as i8;
                    dst_g[i] = q as u8;
                }
            }
        });

    QuantizedQ8_0 { data, scales_f16_bytes }
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` (`in_f % 32 == 0`) to `Q4_0`.
pub fn quantize_f32_to_q4_0(src: &[f32], out_f: usize, in_f: usize) -> QuantizedQ4_0 {
    assert_eq!(src.len(), out_f * in_f);
    assert!(in_f.is_multiple_of(32));
    let n_groups = in_f / 32;
    let half_in = in_f / 2;
    let mut data = vec![0u8; out_f * half_in];
    let mut scales_f16_bytes = vec![0u8; out_f * n_groups * 2];

    data.par_chunks_mut(half_in)
        .zip(scales_f16_bytes.par_chunks_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (d_row, s_row))| {
            let s_src = &src[r * in_f..(r + 1) * in_f];
            for g in 0..n_groups {
                let grp = &s_src[g * 32..(g + 1) * 32];
                let mut amax = 0.0_f32;
                for &v in grp {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale_h = f16::from_f32(if amax > 0.0 { amax / 7.0 } else { 0.0 });
                let s_f32 = scale_h.to_f32();
                let inv = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };
                let sb = scale_h.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];
                let dst_g = &mut d_row[g * 16..(g + 1) * 16];
                for j in 0..16 {
                    let q0 = ((grp[2 * j] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    let q1 = ((grp[2 * j + 1] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    dst_g[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        });

    QuantizedQ4_0 { data, scales_f16_bytes }
}

/// Quantize raw little-endian `bf16` bytes `[out_f, in_f]` (`in_f % 32 == 0`) directly to `Q4_0`.
pub fn quantize_bf16_bytes_to_q4_0(bf16_bytes: &[u8], out_f: usize, in_f: usize) -> QuantizedQ4_0 {
    assert_eq!(bf16_bytes.len(), out_f * in_f * 2);
    assert!(in_f.is_multiple_of(32));
    let n_groups = in_f / 32;
    let half_in = in_f / 2;
    let row_bytes = in_f * 2;
    let mut data = vec![0u8; out_f * half_in];
    let mut scales_f16_bytes = vec![0u8; out_f * n_groups * 2];

    data.par_chunks_mut(half_in)
        .zip(scales_f16_bytes.par_chunks_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (d_row, s_row))| {
            let b_row = &bf16_bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut vals = [0.0_f32; 32];
            for g in 0..n_groups {
                let g_off = g * 64;
                let mut amax = 0.0_f32;
                for i in 0..32 {
                    let v = bf16::from_le_bytes([b_row[g_off + 2 * i], b_row[g_off + 2 * i + 1]]).to_f32();
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale_h = f16::from_f32(if amax > 0.0 { amax / 7.0 } else { 0.0 });
                let s_f32 = scale_h.to_f32();
                let inv = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };
                let sb = scale_h.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];
                let dst_g = &mut d_row[g * 16..(g + 1) * 16];
                for j in 0..16 {
                    let q0 = ((vals[2 * j] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    let q1 = ((vals[2 * j + 1] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    dst_g[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        });

    QuantizedQ4_0 { data, scales_f16_bytes }
}

/// CPU reference dequantizer for `Q8_0` (mirrors the Metal MMA tile loader).
pub fn dequantize_q8_0(q: &QuantizedQ8_0, out_f: usize, in_f: usize) -> Vec<f32> {
    let n_groups = in_f / 32;
    let mut out = vec![0.0_f32; out_f * in_f];
    for r in 0..out_f {
        for g in 0..n_groups {
            let si = (r * n_groups + g) * 2;
            let sc = f16::from_le_bytes([q.scales_f16_bytes[si], q.scales_f16_bytes[si + 1]]).to_f32();
            let base = r * in_f + g * 32;
            for i in 0..32 {
                out[base + i] = (q.data[base + i] as i8 as f32) * sc;
            }
        }
    }
    out
}

/// CPU reference dequantizer for `Q4_0` (mirrors the Metal MMA tile loader).
pub fn dequantize_q4_0(q: &QuantizedQ4_0, out_f: usize, in_f: usize) -> Vec<f32> {
    let n_groups = in_f / 32;
    let half_in = in_f / 2;
    let mut out = vec![0.0_f32; out_f * in_f];
    for r in 0..out_f {
        for g in 0..n_groups {
            let si = (r * n_groups + g) * 2;
            let sc = f16::from_le_bytes([q.scales_f16_bytes[si], q.scales_f16_bytes[si + 1]]).to_f32();
            let d_base = r * half_in + g * 16;
            let o_base = r * in_f + g * 32;
            for j in 0..16 {
                let b = q.data[d_base + j];
                let q0 = (b & 0x0F) as i32 - 8;
                let q1 = (b >> 4) as i32 - 8;
                out[o_base + 2 * j] = (q0 as f32) * sc;
                out[o_base + 2 * j + 1] = (q1 as f32) * sc;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SVDQuant (Rank-r Outlier Branch + Hadamard Incoherence + Q4_0 / E8)
// ---------------------------------------------------------------------------

/// Fast deterministic randomized SVD factorization `A[m, n] ≈ U[m, r] @ V[r, n]`
/// using Halko–Martinsson–Tropp subspace iteration + exact `f64` Jacobi eigensolve
/// of the tiny `k × k` Gram core.
pub fn randomized_low_rank_uv(
    a: &[f32],
    m: usize,
    n: usize,
    target_rank: usize,
    power_iters: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    assert_eq!(a.len(), m * n);
    let r = target_rank.min(m).min(n);
    if r == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let k = (r + 8).min(m).min(n);

    // Deterministic Gaussian-like sketch Omega [n, k] via xorshift64 + Box-Muller
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((m as u64) << 32) ^ (n as u64);
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut next_f32 = || -> f32 {
        // Sum of 6 uniforms in [-0.5, 0.5] -> approximate N(0, 0.5) without transcendentals
        let mut acc = 0.0f32;
        for _ in 0..6 {
            let u = ((next_u64() >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
            acc += u;
        }
        acc
    };
    let mut omega = vec![0.0f32; n * k];
    for v in &mut omega {
        *v = next_f32();
    }

    // Modified Gram-Schmidt orthonormalization of columns of a row-major [rows, cols] matrix
    let orthonormalize_cols = |mat: &mut [f32], rows: usize, cols: usize| {
        for j in 0..cols {
            for p in 0..j {
                let mut dot = 0.0f64;
                for i in 0..rows {
                    dot += (mat[i * cols + p] as f64) * (mat[i * cols + j] as f64);
                }
                let d = dot as f32;
                for i in 0..rows {
                    mat[i * cols + j] -= d * mat[i * cols + p];
                }
            }
            let mut nsq = 0.0f64;
            for i in 0..rows {
                let v = mat[i * cols + j] as f64;
                nsq += v * v;
            }
            let norm = nsq.sqrt();
            if norm > 1e-12 {
                let inv = (1.0 / norm) as f32;
                for i in 0..rows {
                    mat[i * cols + j] *= inv;
                }
            } else {
                for i in 0..rows {
                    mat[i * cols + j] = 0.0;
                }
            }
        }
    };

    // Y[m, k] = A[m, n] @ Omega[n, k]
    let mut q = vec![0.0f32; m * k];
    sgemm_nn(m, k, n, 1.0, a, n, &omega, k, 0.0, &mut q, k);
    orthonormalize_cols(&mut q, m, k);

    let mut z = vec![0.0f32; n * k];
    for _ in 0..power_iters {
        // Z[n, k] = A^T[n, m] @ Q[m, k]
        sgemm_tn(n, k, m, 1.0, a, n, &q, k, 0.0, &mut z, k);
        orthonormalize_cols(&mut z, n, k);
        // Q[m, k] = A[m, n] @ Z[n, k]
        sgemm_nn(m, k, n, 1.0, a, n, &z, k, 0.0, &mut q, k);
        orthonormalize_cols(&mut q, m, k);
    }

    // Core B[k, n] = Q^T[k, m] @ A[m, n]
    let mut b = vec![0.0f32; k * n];
    sgemm_tn(k, n, m, 1.0, &q, k, a, n, 0.0, &mut b, n);

    // Symmetric Gram G[k, k] = B @ B^T in f64
    let mut g_f32 = vec![0.0f32; k * k];
    sgemm_nt(k, k, n, 1.0, &b, n, &b, n, 0.0, &mut g_f32, k);
    let mut g: Vec<f64> = g_f32.iter().map(|&x| x as f64).collect();
    // Symmetrize exactly
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (g[i * k + j] + g[j * k + i]);
            g[i * k + j] = avg;
            g[j * k + i] = avg;
        }
    }

    // Exact cyclic Jacobi eigendecomposition of symmetric k x k matrix G = V_e diag(lam) V_e^T
    let mut ve = vec![0.0f64; k * k];
    for i in 0..k {
        ve[i * k + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q_idx in (p + 1)..k {
                let apq = g[p * k + q_idx];
                let aabs = apq.abs();
                if aabs > max_off {
                    max_off = aabs;
                }
                if aabs < 1e-13 {
                    continue;
                }
                let app = g[p * k + p];
                let aqq = g[q_idx * k + q_idx];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * k + p] = app - t * apq;
                g[q_idx * k + q_idx] = aqq + t * apq;
                g[p * k + q_idx] = 0.0;
                g[q_idx * k + p] = 0.0;
                for i in 0..k {
                    if i != p && i != q_idx {
                        let aip = g[i * k + p];
                        let aiq = g[i * k + q_idx];
                        let nip = c * aip - s * aiq;
                        let niq = s * aip + c * aiq;
                        g[i * k + p] = nip;
                        g[p * k + i] = nip;
                        g[i * k + q_idx] = niq;
                        g[q_idx * k + i] = niq;
                    }
                    let vip = ve[i * k + p];
                    let viq = ve[i * k + q_idx];
                    ve[i * k + p] = c * vip - s * viq;
                    ve[i * k + q_idx] = s * vip + c * viq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    // Sort eigenvalues descending and take top `r`
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        g[j * k + j]
            .partial_cmp(&g[i * k + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // U_b [k, r] = top-r columns of ve; U[m, r] = Q[m, k] @ U_b[k, r]
    // V[r, n] = U_b^T[r, k] @ B[k, n] (so U @ V = Q (U_b U_b^T) B = best rank-r projection!)
    let mut u_b = vec![0.0f32; k * r];
    for col in 0..r {
        let src_col = order[col];
        for row in 0..k {
            u_b[row * r + col] = ve[row * k + src_col] as f32;
        }
    }
    let mut u = vec![0.0f32; m * r];
    sgemm_nn(m, r, k, 1.0, &q, k, &u_b, r, 0.0, &mut u, r);
    let mut v = vec![0.0f32; r * n];
    sgemm_tn(r, n, k, 1.0, &u_b, r, &b, n, 0.0, &mut v, n);
    (u, v, r)
}

/// Fit an optional rank-`wy_rank` Compact WY outlier-alignment orthogonal rotation `Q`
/// (`in_f × in_f`) and return `(W Q, Some(wy))` when `wy_rank > 0` and non-degenerate.
pub fn fit_and_apply_wy_right(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    wy_rank: usize,
) -> (Vec<f32>, Option<CompactWy>) {
    assert_eq!(src.len(), out_f * in_f);
    if wy_rank == 0 || out_f == 0 || in_f <= 1 {
        return (src.to_vec(), None);
    }
    let wy = CompactWy::fit_outlier_alignment(src, out_f, in_f, wy_rank);
    if wy.k == 0 {
        return (src.to_vec(), None);
    }
    let mut rotated = vec![0.0f32; out_f * in_f];
    wy.apply_right(src, out_f, &mut rotated);
    (rotated, Some(wy))
}

/// SVDQuant `Q4_0` representation: `W ≈ U[out_f, r] @ V[r, in_f] + Q4_0((W - U V) H Q) Q^T H`.
///
/// Absorbs AdaLN / channel outliers into the tiny rank-`r` branch while applying orthonormal
/// block Walsh–Hadamard rotation `H` followed by optional Compact WY Householder alignment `Q`
/// to flatten the residual before 4-bit packing. Any LoRA adapter fuses directly into `(U, V)`
/// without re-quantizing `q4`.
#[derive(Debug, Clone)]
pub struct QuantizedSvdQ4_0 {
    /// Block-32 `Q4_0` encoding of the rotated residual `(W - U V) H Q`.
    pub q4: QuantizedQ4_0,
    /// Low-rank left factor `[out_f, rank]` row-major.
    pub u: Vec<f32>,
    /// Low-rank right factor `[rank, in_f]` row-major.
    pub v: Vec<f32>,
    pub out_f: usize,
    pub in_f: usize,
    pub rank: usize,
    /// Orthonormal Walsh–Hadamard block size along `in_f` (`1` = disabled, else power of 2 <= 256).
    pub hadamard_block: usize,
    /// Optional Compact WY outlier-alignment rotation `Q` applied after Hadamard and before Q4_0.
    pub wy: Option<CompactWy>,
}

impl QuantizedSvdQ4_0 {
    /// Total compressed byte footprint assuming BF16 storage for `U`, `V`, and optional WY factors.
    pub fn memory_bytes_bf16(&self) -> usize {
        let wy_bytes = self
            .wy
            .as_ref()
            .map_or(0, |w| (w.y.len() + w.t.len()) * 2);
        self.q4.data.len()
            + self.q4.scales_f16_bytes.len()
            + (self.u.len() + self.v.len()) * 2
            + wy_bytes
    }

    /// Fuse a LoRA adapter `alpha_scale * lora_up[out_f, lr] @ lora_down[lr, in_f]`
    /// directly into the low-rank branch `(U, V)` without touching the 4-bit residual!
    pub fn fuse_lora(
        &mut self,
        lora_up: &[f32],
        lora_down: &[f32],
        lora_rank: usize,
        alpha_scale: f32,
    ) {
        assert_eq!(lora_up.len(), self.out_f * lora_rank);
        assert_eq!(lora_down.len(), lora_rank * self.in_f);
        if lora_rank == 0 || alpha_scale == 0.0 {
            return;
        }
        let new_rank = self.rank + lora_rank;
        let mut new_u = vec![0.0f32; self.out_f * new_rank];
        for r in 0..self.out_f {
            new_u[r * new_rank..r * new_rank + self.rank]
                .copy_from_slice(&self.u[r * self.rank..(r + 1) * self.rank]);
            let src = &lora_up[r * lora_rank..(r + 1) * lora_rank];
            let dst = &mut new_u[r * new_rank + self.rank..(r + 1) * new_rank];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * alpha_scale;
            }
        }
        let mut new_v = Vec::with_capacity(new_rank * self.in_f);
        new_v.extend_from_slice(&self.v);
        new_v.extend_from_slice(lora_down);
        self.u = new_u;
        self.v = new_v;
        self.rank = new_rank;
    }
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` (`in_f % 32 == 0`) using SVDQuant `Q4_0`
/// with optional Compact WY outlier-alignment (`wy_rank > 0`): optional channel activation
/// scaling `act_scale` (`[in_f]`), rank-`rank` outlier extraction, optional `CompactWy`
/// right-rotation, block-256 Walsh–Hadamard rotation, and `Q4_0` residual packing.
pub fn quantize_f32_to_svd_q4_0_with_wy(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    rank: usize,
    act_scale: Option<&[f32]>,
    wy_rank: usize,
) -> QuantizedSvdQ4_0 {
    assert_eq!(src.len(), out_f * in_f);
    assert!(in_f.is_multiple_of(32));

    // Optional SmoothQuant-style input channel weighting for SVD outlier extraction
    let (u, mut v, actual_rank) = if let Some(scale) = act_scale {
        assert_eq!(scale.len(), in_f);
        let mut weighted = src.to_vec();
        weighted.par_chunks_mut(in_f).for_each(|row| {
            for (w, &s) in row.iter_mut().zip(scale.iter()) {
                *w *= s.max(1e-6);
            }
        });
        let (u, mut v, r) = randomized_low_rank_uv(&weighted, out_f, in_f, rank, 2);
        for row in v.chunks_mut(in_f) {
            for (val, &s) in row.iter_mut().zip(scale.iter()) {
                *val /= s.max(1e-6);
            }
        }
        (u, v, r)
    } else {
        randomized_low_rank_uv(src, out_f, in_f, rank, 2)
    };

    // Residual R = W - U @ V
    let mut residual = src.to_vec();
    if actual_rank > 0 {
        sgemm_nn(
            out_f,
            in_f,
            actual_rank,
            -1.0,
            &u,
            actual_rank,
            &v,
            in_f,
            1.0,
            &mut residual,
            in_f,
        );
    }

    // Apply orthonormal block Walsh–Hadamard transform FIRST, then optional Compact WY alignment
    // SECOND (so WY's flat Walsh–Hadamard/DCT-II targets are not re-concentrated by a later FWHT).
    let hadamard_block = choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK);
    if hadamard_block > 1 {
        fwht_rows_inplace(&mut residual, out_f, in_f, hadamard_block);
    }
    let (residual, wy) = if wy_rank > 0 {
        fit_and_apply_wy_right(&residual, out_f, in_f, wy_rank)
    } else {
        (residual, None)
    };
    let q4 = quantize_f32_to_q4_0(&residual, out_f, in_f);

    // Ensure v is non-empty when actual_rank > 0
    if actual_rank == 0 {
        v.clear();
    }
    QuantizedSvdQ4_0 {
        q4,
        u,
        v,
        out_f,
        in_f,
        rank: actual_rank,
        hadamard_block,
        wy,
    }
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` (`in_f % 32 == 0`) using SVDQuant `Q4_0`.
pub fn quantize_f32_to_svd_q4_0(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    rank: usize,
    act_scale: Option<&[f32]>,
) -> QuantizedSvdQ4_0 {
    quantize_f32_to_svd_q4_0_with_wy(src, out_f, in_f, rank, act_scale, 0)
}

/// Convert raw little-endian `bf16` bytes `[out_f, in_f]` into a row-major `f32` buffer.
pub(crate) fn bf16_bytes_to_f32_par(bf16_bytes: &[u8], out_f: usize, in_f: usize) -> Vec<f32> {
    assert_eq!(bf16_bytes.len(), out_f * in_f * 2);
    let mut f32_w = vec![0.0f32; out_f * in_f];
    f32_w
        .par_chunks_mut(in_f)
        .enumerate()
        .for_each(|(r, dst)| {
            let src = &bf16_bytes[r * in_f * 2..(r + 1) * in_f * 2];
            for c in 0..in_f {
                dst[c] = bf16::from_le_bytes([src[2 * c], src[2 * c + 1]]).to_f32();
            }
        });
    f32_w
}

/// Quantize raw little-endian `bf16` bytes `[out_f, in_f]` into SVDQuant `Q4_0` with optional WY.
pub fn quantize_bf16_bytes_to_svd_q4_0_with_wy(
    bf16_bytes: &[u8],
    out_f: usize,
    in_f: usize,
    rank: usize,
    wy_rank: usize,
) -> QuantizedSvdQ4_0 {
    let f32_w = bf16_bytes_to_f32_par(bf16_bytes, out_f, in_f);
    quantize_f32_to_svd_q4_0_with_wy(&f32_w, out_f, in_f, rank, None, wy_rank)
}

/// Quantize raw little-endian `bf16` bytes `[out_f, in_f]` into SVDQuant `Q4_0`.
pub fn quantize_bf16_bytes_to_svd_q4_0(
    bf16_bytes: &[u8],
    out_f: usize,
    in_f: usize,
    rank: usize,
) -> QuantizedSvdQ4_0 {
    quantize_bf16_bytes_to_svd_q4_0_with_wy(bf16_bytes, out_f, in_f, rank, 0)
}

/// CPU reference dequantizer for [`QuantizedSvdQ4_0`].
pub fn dequantize_svd_q4_0(q: &QuantizedSvdQ4_0) -> Vec<f32> {
    let mut out = dequantize_q4_0(&q.q4, q.out_f, q.in_f);
    if let Some(ref wy) = q.wy {
        if wy.k > 0 {
            let mut unrot = vec![0.0f32; out.len()];
            wy.apply(&out, q.out_f, &mut unrot);
            out = unrot;
        }
    }
    if q.hadamard_block > 1 {
        fwht_rows_inplace(&mut out, q.out_f, q.in_f, q.hadamard_block);
    }
    if q.rank > 0 {
        sgemm_nn(
            q.out_f,
            q.in_f,
            q.rank,
            1.0,
            &q.u,
            q.rank,
            &q.v,
            q.in_f,
            1.0,
            &mut out,
            q.in_f,
        );
    }
    out
}

/// SVDQuant + Zero-LUT $E_8$ 3.25 bpw representation (`W ≈ U V + E8((W - U V) H^T) H`).
#[derive(Debug, Clone)]
pub struct QuantizedSvdE8 {
    pub e8: ContiguousE8WeightStore,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub out_f: usize,
    pub in_f: usize,
    pub rank: usize,
}

impl QuantizedSvdE8 {
    pub fn memory_bytes_bf16(&self) -> usize {
        self.e8.memory_bytes() + (self.u.len() + self.v.len()) * 2
    }
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` into SVDQuant + $E_8$ 3.25 bpw.
pub fn quantize_f32_to_svd_e8(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    rank: usize,
    bits: E8Bits,
) -> QuantizedSvdE8 {
    assert_eq!(src.len(), out_f * in_f);
    let (u, v, actual_rank) = randomized_low_rank_uv(src, out_f, in_f, rank, 2);
    let mut residual = src.to_vec();
    if actual_rank > 0 {
        sgemm_nn(
            out_f,
            in_f,
            actual_rank,
            -1.0,
            &u,
            actual_rank,
            &v,
            in_f,
            1.0,
            &mut residual,
            in_f,
        );
    }
    let e8 = ContiguousE8WeightStore::from_f32_row_major(
        out_f,
        in_f,
        &residual,
        bits,
        HadamardMode::Right,
    );
    QuantizedSvdE8 {
        e8,
        u,
        v,
        out_f,
        in_f,
        rank: actual_rank,
    }
}

/// CPU reference dequantizer for [`QuantizedSvdE8`].
pub fn dequantize_svd_e8(q: &QuantizedSvdE8) -> Vec<f32> {
    let mut out = q.e8.to_f32_row_major();
    if q.rank > 0 {
        sgemm_nn(
            q.out_f,
            q.in_f,
            q.rank,
            1.0,
            &q.u,
            q.rank,
            &q.v,
            q.in_f,
            1.0,
            &mut out,
            q.in_f,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Zero-LUT Leech Lambda_24 Lattice VQ + Optional SVD Outlier Branch + Compact WY
// ---------------------------------------------------------------------------

/// Extract contiguous row-major `(codes_bytes, scales_bf16_bytes)` from a
/// [`ContiguousLeechWeightStore`] matching the exact `gemv_leech_bf16` / `sgemm_leech_bf16`
/// Metal buffer layout with zero bit-repacking.
pub fn extract_leech_gpu_buffers(store: &ContiguousLeechWeightStore) -> (Vec<u8>, Vec<u8>) {
    let n_rows = store.num_rows();
    let gpr = store.groups_per_row();
    let bpg = store.bits().bytes_per_group96();
    let mut codes = Vec::with_capacity(n_rows * gpr * bpg);
    let mut scales_bf16_bytes = Vec::with_capacity(n_rows * gpr * 2);
    for r in 0..n_rows {
        let (rc, rs) = store.row_slices(r);
        codes.extend_from_slice(rc);
        for &s in rs {
            scales_bf16_bytes.extend_from_slice(&s.to_le_bytes());
        }
    }
    (codes, scales_bf16_bytes)
}

/// Zero-LUT Leech $\Lambda_{24}$ representation with optional rank-`r` SVD outlier branch
/// and optional Compact WY Householder outlier alignment:
/// `W ≈ U[out_f, r] @ V[r, in_f] + Leech((W - U V) H Q) Q^T H`.
#[derive(Debug, Clone)]
pub struct QuantizedLeech {
    /// Underlying zero-LUT $\Lambda_{24}$ weight store (`HadamardMode::Right` when `wy.is_none()`,
    /// or `HadamardMode::None` when Hadamard was applied prior to Compact WY alignment).
    pub store: ContiguousLeechWeightStore,
    /// Flat row-major packed $\Lambda_{24}$ codes `[out_f, groups_per_row * bpg]` for GPU upload.
    pub codes: Vec<u8>,
    /// Flat row-major little-endian `bf16` group scales `[out_f, groups_per_row * 2]` for GPU upload.
    pub scales_bf16_bytes: Vec<u8>,
    /// Optional low-rank left factor `[out_f, rank]` row-major.
    pub u: Vec<f32>,
    /// Optional low-rank right factor `[rank, in_f]` row-major.
    pub v: Vec<f32>,
    pub out_f: usize,
    pub in_f: usize,
    pub rank: usize,
    pub bits: LeechBits,
    /// Orthonormal right Walsh–Hadamard block size applied along `in_f` (`1` = disabled).
    pub hadamard_block: usize,
    /// Optional Compact WY outlier-alignment rotation `Q` (`in_f × in_f`) applied to the
    /// Hadamard-rotated residual (`R' = (R H) Q`) immediately before Leech packing.
    pub wy: Option<CompactWy>,
}

impl QuantizedLeech {
    /// Total compressed byte footprint assuming BF16 storage for `U`, `V`, and optional WY factors.
    pub fn memory_bytes_bf16(&self) -> usize {
        let wy_bytes = self
            .wy
            .as_ref()
            .map_or(0, |w| (w.y.len() + w.t.len()) * 2);
        self.store.memory_bytes() + (self.u.len() + self.v.len()) * 2 + wy_bytes
    }

    /// Orthonormal right Walsh–Hadamard block size applied along `in_f` (`1` = disabled).
    #[inline]
    pub fn hadamard_block(&self) -> usize {
        self.hadamard_block
    }
}

/// Quantize a row-major `f32` matrix `[out_f, in_f]` into zero-LUT Leech $\Lambda_{24}$
/// (`Bit1_5` = 1.667 bpw or `Bit2_5` = 2.667 bpw), optionally peeling a rank-`rank` SVD
/// outlier branch `(U, V)` and/or fitting a rank-`wy_rank` Compact WY orthogonal rotation
/// (`W_res' = (W_res H) Q`) immediately prior to Leech packing.
pub fn quantize_f32_to_leech(
    src: &[f32],
    out_f: usize,
    in_f: usize,
    bits: LeechBits,
    rank: usize,
    wy_rank: usize,
) -> QuantizedLeech {
    assert_eq!(src.len(), out_f * in_f);

    let (u, v, actual_rank) = if rank > 0 {
        randomized_low_rank_uv(src, out_f, in_f, rank, 2)
    } else {
        (Vec::new(), Vec::new(), 0)
    };

    let mut residual = src.to_vec();
    if actual_rank > 0 {
        sgemm_nn(
            out_f,
            in_f,
            actual_rank,
            -1.0,
            &u,
            actual_rank,
            &v,
            in_f,
            1.0,
            &mut residual,
            in_f,
        );
    }

    let (store, hadamard_block, wy) = if wy_rank > 0 && in_f > 1 && out_f > 0 {
        // Apply block FWHT FIRST, then fit & apply Compact WY SECOND so WY's flat
        // Walsh–Hadamard/DCT-II target directions are preserved directly into Leech VQ.
        let hb = choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK);
        if hb > 1 {
            fwht_rows_inplace(&mut residual, out_f, in_f, hb);
        }
        let (residual_rot, wy) = fit_and_apply_wy_right(&residual, out_f, in_f, wy_rank);
        let store = ContiguousLeechWeightStore::from_f32_row_major(
            out_f,
            in_f,
            &residual_rot,
            bits,
            HadamardMode::None,
        );
        (store, hb, wy)
    } else {
        let store = ContiguousLeechWeightStore::from_f32_row_major(
            out_f,
            in_f,
            &residual,
            bits,
            HadamardMode::Right,
        );
        let hb = store.right_block();
        (store, hb, None)
    };
    let (codes, scales_bf16_bytes) = extract_leech_gpu_buffers(&store);

    QuantizedLeech {
        store,
        codes,
        scales_bf16_bytes,
        u,
        v,
        out_f,
        in_f,
        rank: actual_rank,
        bits,
        hadamard_block,
        wy,
    }
}

/// Quantize raw little-endian `bf16` bytes `[out_f, in_f]` into zero-LUT Leech $\Lambda_{24}$
/// with optional rank-`rank` SVD outlier peeling and optional rank-`wy_rank` Compact WY alignment.
pub fn quantize_bf16_bytes_to_leech(
    bf16_bytes: &[u8],
    out_f: usize,
    in_f: usize,
    bits: LeechBits,
    rank: usize,
    wy_rank: usize,
) -> QuantizedLeech {
    let f32_w = bf16_bytes_to_f32_par(bf16_bytes, out_f, in_f);
    quantize_f32_to_leech(&f32_w, out_f, in_f, bits, rank, wy_rank)
}

/// CPU reference dequantizer for [`QuantizedLeech`].
pub fn dequantize_leech(q: &QuantizedLeech) -> Vec<f32> {
    let mut out = q.store.to_f32_row_major();
    if let Some(ref wy) = q.wy {
        if wy.k > 0 {
            let mut unrot = vec![0.0f32; out.len()];
            wy.apply(&out, q.out_f, &mut unrot);
            out = unrot;
        }
    }
    if q.store.right_block() == 1 && q.hadamard_block > 1 {
        fwht_rows_inplace(&mut out, q.out_f, q.in_f, q.hadamard_block);
    }
    if q.rank > 0 {
        sgemm_nn(
            q.out_f,
            q.in_f,
            q.rank,
            1.0,
            &q.u,
            q.rank,
            &q.v,
            q.in_f,
            1.0,
            &mut out,
            q.in_f,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn q8_0_and_q4_0_roundtrip_accuracy_and_bf16_equivalence() {
        let (out_f, in_f) = (64, 128);
        let mut weights: Vec<f32> = (0..out_f * in_f)
            .map(|i| {
                let x = (i as f32 * 0.137).sin() * 0.4 + (i as f32 * 0.031).cos() * 0.2;
                bf16::from_f32(x).to_f32()
            })
            .collect();
        // Include an all-zero block to verify zero-scale stability.
        for v in &mut weights[0..32] {
            *v = 0.0;
        }
        let mut bf16_bytes = Vec::with_capacity(weights.len() * 2);
        for &w in &weights {
            bf16_bytes.extend_from_slice(&bf16::from_f32(w).to_le_bytes());
        }

        // Q8_0
        let q8_f = quantize_f32_to_q8_0(&weights, out_f, in_f);
        let q8_b = quantize_bf16_bytes_to_q8_0(&bf16_bytes, out_f, in_f);
        assert_eq!(q8_f.data, q8_b.data);
        assert_eq!(q8_f.scales_f16_bytes, q8_b.scales_f16_bytes);
        let dq8 = dequantize_q8_0(&q8_f, out_f, in_f);
        assert!(dq8[0..32].iter().all(|&v| v == 0.0));
        let cos8 = cosine(&weights, &dq8);
        assert!(cos8 > 0.9999, "Q8_0 cosine too low: {cos8}");

        // Q4_0
        let q4_f = quantize_f32_to_q4_0(&weights, out_f, in_f);
        let q4_b = quantize_bf16_bytes_to_q4_0(&bf16_bytes, out_f, in_f);
        assert_eq!(q4_f.data, q4_b.data);
        assert_eq!(q4_f.scales_f16_bytes, q4_b.scales_f16_bytes);
        let dq4 = dequantize_q4_0(&q4_f, out_f, in_f);
        assert!(dq4[0..32].iter().all(|&v| v == 0.0));
        let cos4 = cosine(&weights, &dq4);
        assert!(cos4 > 0.995, "Q4_0 cosine too low: {cos4}");
    }

    #[test]
    fn svdquant_q4_and_e8_crush_outlier_channel_error_and_fuse_lora() {
        let (out_f, in_f) = (128, 256);
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5
        };
        // Build diffusion-like matrix with strong low-rank AdaLN outlier channels (25x spikes)
        let mut weights = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                weights[r * in_f + c] = next_f() * 0.2;
            }
        }
        // Inject 4 outlier rank-1 modes simulating AdaLN channel amplification
        for mode in 0..4 {
            let u: Vec<f32> = (0..out_f).map(|_| next_f() * 3.0).collect();
            let v: Vec<f32> = (0..in_f)
                .map(|c| if c % 32 == mode { 5.0 } else { next_f() * 0.1 })
                .collect();
            for r in 0..out_f {
                for c in 0..in_f {
                    weights[r * in_f + c] += u[r] * v[c];
                }
            }
        }

        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum::<f64>()
                / a.len() as f64
        };

        let plain_q4 = quantize_f32_to_q4_0(&weights, out_f, in_f);
        let dq_plain = dequantize_q4_0(&plain_q4, out_f, in_f);
        let mse_plain = mse(&weights, &dq_plain);

        let mut svd_q4 = quantize_f32_to_svd_q4_0(&weights, out_f, in_f, 16, None);
        let dq_svd = dequantize_svd_q4_0(&svd_q4);
        let mse_svd = mse(&weights, &dq_svd);

        let svd_e8 = quantize_f32_to_svd_e8(&weights, out_f, in_f, 16, E8Bits::Bit3);
        let dq_e8 = dequantize_svd_e8(&svd_e8);
        let mse_e8 = mse(&weights, &dq_e8);

        assert!(
            mse_svd < mse_plain * 0.25,
            "SVDQuant Q4 MSE ({mse_svd:.6}) should beat plain Q4 ({mse_plain:.6}) by >4x"
        );
        assert!(
            mse_e8 < mse_plain * 0.25,
            "SVDQuant E8 MSE ({mse_e8:.6}) should beat plain Q4 ({mse_plain:.6}) by >4x"
        );
        assert!(cosine(&weights, &dq_svd) > 0.999);
        assert!(cosine(&weights, &dq_e8) > 0.998);

        // Verify zero-cost LoRA fusion into (U, V) without re-quantizing q4
        let lora_rank = 4;
        let lora_up: Vec<f32> = (0..out_f * lora_rank).map(|_| next_f() * 0.5).collect();
        let lora_down: Vec<f32> = (0..lora_rank * in_f).map(|_| next_f() * 0.5).collect();
        let alpha = 0.75f32;
        let mut expected = dq_svd.clone();
        sgemm_nn(
            out_f,
            in_f,
            lora_rank,
            alpha,
            &lora_up,
            lora_rank,
            &lora_down,
            in_f,
            1.0,
            &mut expected,
            in_f,
        );
        svd_q4.fuse_lora(&lora_up, &lora_down, lora_rank, alpha);
        let fused = dequantize_svd_q4_0(&svd_q4);
        let max_diff = expected
            .iter()
            .zip(fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "LoRA fusion mismatch: max_diff={max_diff}");
    }

    #[test]
    fn weight_quant_parse_leech_and_svd_leech() {
        assert_eq!(WeightQuant::parse_str("leech1.5"), WeightQuant::Leech1_5);
        assert_eq!(WeightQuant::parse_str("leech15"), WeightQuant::Leech1_5);
        assert_eq!(WeightQuant::parse_str("LEECH2.5"), WeightQuant::Leech2_5);
        assert_eq!(WeightQuant::parse_str("leech25"), WeightQuant::Leech2_5);
        assert_eq!(
            WeightQuant::parse_str("svdleech1.5"),
            WeightQuant::SvdLeech {
                rank: 32,
                bits: LeechBits::Bit1_5
            }
        );
        assert_eq!(
            WeightQuant::parse_str("svdleech1.5:16"),
            WeightQuant::SvdLeech {
                rank: 16,
                bits: LeechBits::Bit1_5
            }
        );
        assert_eq!(
            WeightQuant::parse_str("svdleech2.5"),
            WeightQuant::SvdLeech {
                rank: 32,
                bits: LeechBits::Bit2_5
            }
        );
        assert_eq!(
            WeightQuant::parse_str("svdleech2.5:24"),
            WeightQuant::SvdLeech {
                rank: 24,
                bits: LeechBits::Bit2_5
            }
        );
    }

    #[test]
    fn leech_and_wy_quantization_roundtrip_and_outlier_suppression() {
        let (out_f, in_f) = (96, 192);
        let mut seed: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_f = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5
        };

        // Matrix with mild Gaussian-like bulk + massive column outlier spikes (tests WY alignment!).
        let mut weights = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                weights[r * in_f + c] = bf16::from_f32(next_f() * 0.25).to_f32();
            }
        }
        for r in 0..out_f {
            weights[r * in_f + 7] = bf16::from_f32(6.0 * (0.5 + next_f().abs())).to_f32();
            weights[r * in_f + 101] = bf16::from_f32(-5.5 * (0.5 + next_f().abs())).to_f32();
        }
        let mut bf16_bytes = Vec::with_capacity(weights.len() * 2);
        for &w in &weights {
            bf16_bytes.extend_from_slice(&bf16::from_f32(w).to_le_bytes());
        }

        // 1. Plain Leech 1.5 & 2.5 + bf16_bytes parity + buffer size verification
        for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let qf = quantize_f32_to_leech(&weights, out_f, in_f, bits, 0, 0);
            let qb = quantize_bf16_bytes_to_leech(&bf16_bytes, out_f, in_f, bits, 0, 0);
            assert_eq!(qf.codes, qb.codes);
            assert_eq!(qf.scales_bf16_bytes, qb.scales_bf16_bytes);
            let gpr = in_f.div_ceil(klearu_accel::leech::LEECH_GROUP_SIZE);
            assert_eq!(qf.codes.len(), out_f * gpr * bits.bytes_per_group96());
            assert_eq!(qf.scales_bf16_bytes.len(), out_f * gpr * 2);

            let dq = dequantize_leech(&qf);
            let cos = cosine(&weights, &dq);
            let min_cos = if bits == LeechBits::Bit2_5 { 0.94 } else { 0.85 };
            assert!(cos > min_cos, "Leech {bits:?} cosine too low: {cos:.5}");
        }

        // 2. Compact WY + Leech 2.5 beats plain Leech 2.5 on spiked matrix and preserves exact matmul
        let q_no_wy = quantize_f32_to_leech(&weights, out_f, in_f, LeechBits::Bit2_5, 0, 0);
        let q_wy = quantize_f32_to_leech(&weights, out_f, in_f, LeechBits::Bit2_5, 0, 4);
        assert!(q_wy.wy.is_some());
        let dq_no_wy = dequantize_leech(&q_no_wy);
        let dq_wy = dequantize_leech(&q_wy);
        let cos_no_wy = cosine(&weights, &dq_no_wy);
        let cos_wy = cosine(&weights, &dq_wy);
        assert!(
            cos_wy > cos_no_wy && cos_wy > 0.96,
            "WY+Leech2.5 should improve spiked fidelity: no_wy={cos_no_wy:.5}, wy={cos_wy:.5}"
        );

        // Verify activation rotation identity: (x H Q) W_leech^T == x dequantize_leech(q)^T
        let x: Vec<f32> = (0..4 * in_f).map(|_| next_f() * 1.5).collect();
        let mut x_h = x.clone();
        let hb = q_wy.hadamard_block();
        if hb > 1 {
            fwht_rows_inplace(&mut x_h, 4, in_f, hb);
        }
        let mut x_rot = vec![0.0f32; x.len()];
        q_wy.wy.as_ref().unwrap().apply_inverse(&x_h, 4, &mut x_rot);
        let mut y_fast = vec![0.0f32; 4 * out_f];
        for b in 0..4 {
            let xr = &x_rot[b * in_f..(b + 1) * in_f];
            for r in 0..out_f {
                y_fast[b * out_f + r] = q_wy.store.dot_rotated_row(r, xr);
            }
        }
        let mut y_ref = vec![0.0f32; 4 * out_f];
        sgemm_nt(4, out_f, in_f, 1.0, &x, in_f, &dq_wy, in_f, 0.0, &mut y_ref, out_f);
        let max_err = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "WY+Leech activation rotation parity err={max_err}");

        // 3. SvdLeech + WY high fidelity
        let q_svd = quantize_f32_to_leech(&weights, out_f, in_f, LeechBits::Bit2_5, 8, 4);
        let dq_svd = dequantize_leech(&q_svd);
        let cos_svd = cosine(&weights, &dq_svd);
        assert!(cos_svd > 0.995, "SvdLeech2.5+WY cosine too low: {cos_svd:.5}");

        // 4. SvdQ4_0 + WY roundtrip
        let q_svdq4_wy = quantize_f32_to_svd_q4_0_with_wy(&weights, out_f, in_f, 8, None, 4);
        assert!(q_svdq4_wy.wy.is_some());
        let dq_svdq4_wy = dequantize_svd_q4_0(&q_svdq4_wy);
        assert!(
            cosine(&weights, &dq_svdq4_wy) > 0.998,
            "SvdQ4_0+WY cosine too low"
        );
    }

    #[test]
    fn msl_golay_g_rows_constants_match_klearu_accel_exact() {
        const MSL_GOLAY_G_ROWS: [u32; 12] = [
            0x00DC5001, 0x00B8B002, 0x00F16004, 0x00E2D008,
            0x00C5B010, 0x008B7020, 0x0096E040, 0x00ADC080,
            0x00DB8100, 0x00B71200, 0x00EE2400, 0x007FF800,
        ];
        assert_eq!(MSL_GOLAY_G_ROWS, klearu_accel::leech::GOLAY_G_ROWS);
    }
}
