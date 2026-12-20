//! Fast Walsh–Hadamard incoherence rotation (`FWHT`) and zero-LUT bijective
//! exact $E_8$ lattice vector quantization (`E8-3bit` at 3.25 bpw and `E8-2bit`
//! at 2.25 bpw) with fused SIMD dot-product and 64-wide column-panel sparse AXPY.
//!
//! ## Bit Layout (Zero Lookup Table, 100% Bijective)
//!
//! An $E_8$ lattice point lies in $D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$, where
//! $D_8 = \{z \in \mathbb{Z}^8 : \sum_{i=0}^7 z_i \equiv 0 \pmod 2\}$.
//! Because the parity of $z_7$ is uniquely determined by $\bigoplus_{i=0}^6 (z_i \bmod 2)$,
//! storing only the upper bits of $z_7$ frees 1 bit for the coset flag ($D_8$ vs $D_8 + \frac{1}{2}$):
//!
//! - **`E8Bits::Bit3`** (`24` bits / `3` bytes per 8 weights; `24 B + 2 B bf16 scale = 26 B`
//!   per 64-weight group = **`3.25 bpw`**, `4.92×` smaller than BF16):
//!   - `u_0..u_6 ∈ 0..7` (`21` bits), `u_7 >> 1 ∈ 0..3` (`2` bits), `coset` (`1` bit).
//!   - `u_7 = ((u_7 >> 1) << 1) | ((u_0 ^ ... ^ u_6) & 1)`.
//!   - `coset = 0`: $v_i = u_i - 4 \in \{-4,\dots,+3\}$ ($D_8$).
//!   - `coset = 1`: $v_i = u_i - 3.5 \in \{-3.5,\dots,+3.5\}$ ($D_8 + \frac{1}{2}$).
//!
//! - **`E8Bits::Bit2`** (`16` bits / `2` bytes per 8 weights; `16 B + 2 B bf16 scale = 18 B`
//!   per 64-weight group = **`2.25 bpw`**, `7.11×` smaller than BF16):
//!   - `u_0..u_6 ∈ 0..3` (`14` bits), `u_7 >> 1 ∈ 0..1` (`1` bit), `coset` (`1` bit).
//!   - `coset = 0`: $v_i = u_i - 2 \in \{-2,-1,0,+1\}$ ($D_8$).
//!   - `coset = 1`: $v_i = u_i - 1.5 \in \{-1.5,-0.5,+0.5,+1.5\}$ ($D_8 + \frac{1}{2}$).

use half::bf16;
use serde::{Deserialize, Serialize};

use crate::bf16::ContiguousBf16WeightStore;

/// Number of weights per quantization group (matches the 64-wide column panel width).
pub const E8_GROUP_SIZE: usize = 64;

/// Default Walsh–Hadamard incoherence block size (exact divisor of 1024, 2048, 2560, 4096, 9216, ...).
pub const DEFAULT_HADAMARD_BLOCK: usize = 256;

/// Target bit-width for zero-LUT bijective $E_8$ lattice quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum E8Bits {
    /// 2 bits/weight codebook (`16` bits per 8 weights) + 1 `bf16` scale per 64 weights (`2.25 bpw`, `7.11×` vs BF16).
    Bit2 = 2,
    /// 3 bits/weight codebook (`24` bits per 8 weights) + 1 `bf16` scale per 64 weights (`3.25 bpw`, `4.92×` vs BF16).
    Bit3 = 3,
}

impl E8Bits {
    /// Bytes of packed $E_8$ codes per 64-weight group (excluding the 2-byte `bf16` group scale).
    #[inline]
    pub const fn bytes_per_group64(self) -> usize {
        match self {
            E8Bits::Bit2 => 16, // 8 × 2 bytes
            E8Bits::Bit3 => 24, // 8 × 3 bytes
        }
    }

    /// Effective bits per weight including the `bf16` group scale per 64 weights.
    #[inline]
    pub const fn effective_bpw(self) -> f32 {
        match self {
            E8Bits::Bit2 => 2.25,
            E8Bits::Bit3 => 3.25,
        }
    }

    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(E8Bits::Bit2),
            3 => Some(E8Bits::Bit3),
            _ => None,
        }
    }
}

/// Which sides of the weight matrix `W` carry a fused orthonormal block Walsh–Hadamard rotation.
///
/// - `Right` (`W_rot = W H_R^T`): rotate input `x -> H_R x` once before dot products.
///   Leaves output rows unmixed so CATS/DejaVu `up_proj.forward_sparse` skips inactive neurons directly!
/// - `Left` (`W_rot = H_L W`): rotate output `y -> H_L^T y` once after accumulation.
///   Leaves input columns unmixed so CATS/DejaVu `down_proj.forward_axpy_sparse` skips inactive columns directly!
/// - `Both` (`W_rot = H_L W H_R^T`): maximum 2-sided incoherence for dense-only projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum HadamardMode {
    None = 0,
    Right = 1,
    Left = 2,
    Both = 3,
}

impl HadamardMode {
    #[inline]
    pub const fn has_right(self) -> bool {
        matches!(self, HadamardMode::Right | HadamardMode::Both)
    }

    #[inline]
    pub const fn has_left(self) -> bool {
        matches!(self, HadamardMode::Left | HadamardMode::Both)
    }

    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(HadamardMode::None),
            1 => Some(HadamardMode::Right),
            2 => Some(HadamardMode::Left),
            3 => Some(HadamardMode::Both),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Orthonormal Block Walsh–Hadamard Transform (FWHT)
// ---------------------------------------------------------------------------

/// Choose the largest power-of-2 block size `<= max_block` that evenly divides `dim`.
#[inline]
pub fn choose_hadamard_block_size(dim: usize, max_block: usize) -> usize {
    if dim == 0 || max_block <= 1 {
        return 1;
    }
    let pow2_div = dim & dim.wrapping_neg(); // lowest set bit = largest power-of-2 divisor
    let mut b = pow2_div;
    while b > max_block {
        b >>= 1;
    }
    b.max(1)
}

/// Apply an orthonormal block Walsh–Hadamard transform in-place to `x`:
/// each contiguous block of length `block_size` is replaced by `H_b @ block`
/// where `H_b = H_b^T = H_b^{-1}` (`1 / sqrt(b)` normalized).
///
/// Runs in `O(n log block_size)` with zero allocations.
pub fn fwht_block_inplace(x: &mut [f32], block_size: usize) {
    if block_size <= 1 || x.is_empty() {
        return;
    }
    debug_assert!(block_size.is_power_of_two(), "block_size must be a power of 2");
    debug_assert_eq!(x.len() % block_size, 0, "slice length must be a multiple of block_size");

    let inv_sqrt = 1.0f32 / (block_size as f32).sqrt();
    for blk in x.chunks_exact_mut(block_size) {
        // Stage h = 1
        let mut i = 0;
        while i < block_size {
            let a = blk[i];
            let b = blk[i + 1];
            blk[i] = a + b;
            blk[i + 1] = a - b;
            i += 2;
        }
        // Stage h = 2
        if block_size >= 4 {
            let mut i = 0;
            while i < block_size {
                let a0 = blk[i];
                let a1 = blk[i + 1];
                let b0 = blk[i + 2];
                let b1 = blk[i + 3];
                blk[i] = a0 + b0;
                blk[i + 1] = a1 + b1;
                blk[i + 2] = a0 - b0;
                blk[i + 3] = a1 - b1;
                i += 4;
            }
        }
        // Stages h = 4, 8, ..., block_size / 2
        let mut h = 4usize;
        while h < block_size {
            let step = h * 2;
            let mut i = 0usize;
            while i < block_size {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let p = blk.as_mut_ptr().add(i);
                    let mut j = 0usize;
                    while j + 4 <= h {
                        let va = vld1q_f32(p.add(j));
                        let vb = vld1q_f32(p.add(j + h));
                        vst1q_f32(p.add(j), vaddq_f32(va, vb));
                        vst1q_f32(p.add(j + h), vsubq_f32(va, vb));
                        j += 4;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for j in 0..h {
                        let a = blk[i + j];
                        let b = blk[i + j + h];
                        blk[i + j] = a + b;
                        blk[i + j + h] = a - b;
                    }
                }
                i += step;
            }
            h = step;
        }
        // Normalize by 1 / sqrt(block_size)
        for v in blk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// Apply orthonormal block FWHT across the **rows** (right multiply `W H_R^T`) of a flat
/// `[num_rows, row_dim]` row-major matrix in-place.
pub fn fwht_rows_inplace(mat: &mut [f32], num_rows: usize, row_dim: usize, block_size: usize) {
    assert_eq!(mat.len(), num_rows * row_dim);
    if block_size <= 1 {
        return;
    }
    for r in 0..num_rows {
        fwht_block_inplace(&mut mat[r * row_dim..(r + 1) * row_dim], block_size);
    }
}

/// Apply orthonormal block FWHT down the **columns** (left multiply `H_L W`) of a flat
/// `[num_rows, row_dim]` row-major matrix in-place.
pub fn fwht_cols_inplace(mat: &mut [f32], num_rows: usize, row_dim: usize, block_size: usize) {
    assert_eq!(mat.len(), num_rows * row_dim);
    if block_size <= 1 {
        return;
    }
    assert!(block_size.is_power_of_two() && num_rows % block_size == 0);
    let inv_sqrt = 1.0f32 / (block_size as f32).sqrt();
    for b0 in (0..num_rows).step_by(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            let mut i = 0usize;
            while i < block_size {
                for j in 0..h {
                    let r_a = b0 + i + j;
                    let r_b = r_a + h;
                    let off_a = r_a * row_dim;
                    let off_b = r_b * row_dim;
                    for c in 0..row_dim {
                        let a = mat[off_a + c];
                        let b = mat[off_b + c];
                        mat[off_a + c] = a + b;
                        mat[off_b + c] = a - b;
                    }
                }
                i += step;
            }
            h = step;
        }
        for r in b0..b0 + block_size {
            let row = &mut mat[r * row_dim..(r + 1) * row_dim];
            for v in row.iter_mut() {
                *v *= inv_sqrt;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Bounded Conway–Sloane E8 Quantizer & Bit-Packer
// ---------------------------------------------------------------------------

/// Find nearest point in `D8 ∩ [min_z, max_z]^8` (integer coordinates with even sum).
#[inline]
fn nearest_bounded_d8(x: &[f32; 8], min_z: i32, max_z: i32) -> [i32; 8] {
    let mut z = [0i32; 8];
    let mut parity = 0i32;
    for i in 0..8 {
        let clamped = x[i].clamp(min_z as f32, max_z as f32);
        let r = clamped.round() as i32;
        let rc = r.clamp(min_z, max_z);
        z[i] = rc;
        parity ^= rc & 1;
    }
    if parity != 0 {
        // Flip the single coordinate in-bounds that minimizes squared-error increase
        let mut best_i = 0usize;
        let mut best_step = 0i32;
        let mut best_cost = f32::INFINITY;
        for i in 0..8 {
            let cur_err = (x[i] - z[i] as f32).powi(2);
            if z[i] < max_z {
                let cost = (x[i] - (z[i] + 1) as f32).powi(2) - cur_err;
                if cost < best_cost {
                    best_cost = cost;
                    best_i = i;
                    best_step = 1;
                }
            }
            if z[i] > min_z {
                let cost = (x[i] - (z[i] - 1) as f32).powi(2) - cur_err;
                if cost < best_cost {
                    best_cost = cost;
                    best_i = i;
                    best_step = -1;
                }
            }
        }
        z[best_i] += best_step;
    }
    z
}

/// Quantize 8 pre-scaled floats onto the bijective bounded $E_8$-3bit lattice and pack into 24 bits.
/// Returns `(packed_word_24bit, reconstructed_unscaled_8)`.
#[inline]
pub fn encode_e8_3bit_8(x: &[f32; 8]) -> (u32, [f32; 8]) {
    let z1 = nearest_bounded_d8(x, -4, 3);
    let mut x_shift = [0.0f32; 8];
    for i in 0..8 {
        x_shift[i] = x[i] - 0.5;
    }
    let z2 = nearest_bounded_d8(&x_shift, -4, 3);

    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    for i in 0..8 {
        let e1 = x[i] - z1[i] as f32;
        let e2 = x[i] - (z2[i] as f32 + 0.5);
        d1 += e1 * e1;
        d2 += e2 * e2;
    }

    let (z, coset, offset) = if d1 <= d2 {
        (z1, 0u32, -4.0f32)
    } else {
        (z2, 1u32, -3.5f32)
    };

    let mut word = coset << 23;
    let mut recon = [0.0f32; 8];
    for i in 0..7 {
        let u = (z[i] + 4) as u32;
        word |= (u & 7) << (i * 3);
        recon[i] = u as f32 + offset;
    }
    let u7 = (z[7] + 4) as u32;
    word |= ((u7 >> 1) & 3) << 21;
    recon[7] = u7 as f32 + offset;
    (word, recon)
}

/// Decode a 24-bit `E8-3bit` word back to its exact 8 unscaled $E_8$ lattice coordinates.
#[inline(always)]
pub fn decode_e8_3bit_8(w: u32) -> [f32; 8] {
    let u0 = w & 7;
    let u1 = (w >> 3) & 7;
    let u2 = (w >> 6) & 7;
    let u3 = (w >> 9) & 7;
    let u4 = (w >> 12) & 7;
    let u5 = (w >> 15) & 7;
    let u6 = (w >> 18) & 7;
    let par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1;
    let u7 = (((w >> 21) & 3) << 1) | par;
    let off = -4.0f32 + 0.5f32 * (((w >> 23) & 1) as f32);
    [
        u0 as f32 + off,
        u1 as f32 + off,
        u2 as f32 + off,
        u3 as f32 + off,
        u4 as f32 + off,
        u5 as f32 + off,
        u6 as f32 + off,
        u7 as f32 + off,
    ]
}

/// Quantize 8 pre-scaled floats onto the bijective bounded $E_8$-2bit lattice and pack into 16 bits.
#[inline]
pub fn encode_e8_2bit_8(x: &[f32; 8]) -> (u16, [f32; 8]) {
    let z1 = nearest_bounded_d8(x, -2, 1);
    let mut x_shift = [0.0f32; 8];
    for i in 0..8 {
        x_shift[i] = x[i] - 0.5;
    }
    let z2 = nearest_bounded_d8(&x_shift, -2, 1);

    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    for i in 0..8 {
        let e1 = x[i] - z1[i] as f32;
        let e2 = x[i] - (z2[i] as f32 + 0.5);
        d1 += e1 * e1;
        d2 += e2 * e2;
    }

    let (z, coset, offset) = if d1 <= d2 {
        (z1, 0u16, -2.0f32)
    } else {
        (z2, 1u16, -1.5f32)
    };

    let mut word = coset << 15;
    let mut recon = [0.0f32; 8];
    for i in 0..7 {
        let u = (z[i] + 2) as u16;
        word |= (u & 3) << (i * 2);
        recon[i] = u as f32 + offset;
    }
    let u7 = (z[7] + 2) as u16;
    word |= ((u7 >> 1) & 1) << 14;
    recon[7] = u7 as f32 + offset;
    (word, recon)
}

/// Decode a 16-bit `E8-2bit` word back to its exact 8 unscaled $E_8$ lattice coordinates.
#[inline(always)]
pub fn decode_e8_2bit_8(w: u16) -> [f32; 8] {
    let u0 = w & 3;
    let u1 = (w >> 2) & 3;
    let u2 = (w >> 4) & 3;
    let u3 = (w >> 6) & 3;
    let u4 = (w >> 8) & 3;
    let u5 = (w >> 10) & 3;
    let u6 = (w >> 12) & 3;
    let par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1;
    let u7 = (((w >> 14) & 1) << 1) | par;
    let off = -2.0f32 + 0.5f32 * ((w >> 15) as f32);
    [
        u0 as f32 + off,
        u1 as f32 + off,
        u2 as f32 + off,
        u3 as f32 + off,
        u4 as f32 + off,
        u5 as f32 + off,
        u6 as f32 + off,
        u7 as f32 + off,
    ]
}

/// Quantize a single 64-weight group into packed $E_8$ bytes + optimal least-squares `bf16` scale.
pub fn quantize_group64(src: &[f32; 64], bits: E8Bits, dst_codes: &mut [u8]) -> bf16 {
    let mut sum_sq = 0.0f32;
    for &v in src.iter() {
        sum_sq += v * v;
    }
    let rms = (sum_sq / 64.0).sqrt();
    if rms < 1e-10 {
        dst_codes.fill(0);
        return bf16::ZERO;
    }
    // Empirically optimal target RMS matching the bounded E8 lattice box
    let target_rms = match bits {
        E8Bits::Bit3 => 1.65f32,
        E8Bits::Bit2 => 0.92f32,
    };
    let inv_scale = target_rms / rms;

    let mut num = 0.0f32;
    let mut den = 0.0f32;
    match bits {
        E8Bits::Bit3 => {
            debug_assert_eq!(dst_codes.len(), 24);
            for k in 0..8 {
                let mut x = [0.0f32; 8];
                for j in 0..8 {
                    x[j] = src[k * 8 + j] * inv_scale;
                }
                let (w, recon) = encode_e8_3bit_8(&x);
                dst_codes[k * 3] = (w & 0xFF) as u8;
                dst_codes[k * 3 + 1] = ((w >> 8) & 0xFF) as u8;
                dst_codes[k * 3 + 2] = ((w >> 16) & 0xFF) as u8;
                for j in 0..8 {
                    num += src[k * 8 + j] * recon[j];
                    den += recon[j] * recon[j];
                }
            }
        }
        E8Bits::Bit2 => {
            debug_assert_eq!(dst_codes.len(), 16);
            for k in 0..8 {
                let mut x = [0.0f32; 8];
                for j in 0..8 {
                    x[j] = src[k * 8 + j] * inv_scale;
                }
                let (w, recon) = encode_e8_2bit_8(&x);
                let b = w.to_le_bytes();
                dst_codes[k * 2] = b[0];
                dst_codes[k * 2 + 1] = b[1];
                for j in 0..8 {
                    num += src[k * 8 + j] * recon[j];
                    den += recon[j] * recon[j];
                }
            }
        }
    }
    let opt_scale = if den > 1e-10 { num / den } else { 0.0 };
    bf16::from_f32(opt_scale)
}

/// Dequantize a single 64-weight group back into `dst`.
#[inline]
pub fn dequantize_group64(codes: &[u8], scale: bf16, bits: E8Bits, dst: &mut [f32; 64]) {
    let s = scale.to_f32();
    if s == 0.0 {
        dst.fill(0.0);
        return;
    }
    match bits {
        E8Bits::Bit3 => {
            for k in 0..8 {
                let w = (codes[k * 3] as u32)
                    | ((codes[k * 3 + 1] as u32) << 8)
                    | ((codes[k * 3 + 2] as u32) << 16);
                let v = decode_e8_3bit_8(w);
                for j in 0..8 {
                    dst[k * 8 + j] = v[j] * s;
                }
            }
        }
        E8Bits::Bit2 => {
            for k in 0..8 {
                let w = u16::from_le_bytes([codes[k * 2], codes[k * 2 + 1]]);
                let v = decode_e8_2bit_8(w);
                for j in 0..8 {
                    dst[k * 8 + j] = v[j] * s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused SIMD E8 Dot Product & Register-Resident 64-Wide Sparse Panel AXPY
// ---------------------------------------------------------------------------

/// Pre-transposed input vector for ultra-fast branchless 4-block-parallel (32 weights/iter)
/// NEON $E_8$ matrix-vector products.
///
/// Build once per `Linear::forward` / `Linear::forward_sparse` (~1 µs for `H=2560`) and
/// reuse across all output rows (`9,216` rows). For each 64-weight group, stores two halves
/// of 9 `float32x4_t` vectors (`x_c0..x_c7` + precomputed `x_sum = sum_{j=0}^7 x_cj`) so the
/// coset offset folds into a single FMA per 32 weights with zero branches and zero transposes
/// in the inner row loop.
#[derive(Debug, Clone)]
pub struct PreparedE8Input {
    /// `[full_groups][2 halves][9][4]` floats (72 floats per 64-weight group).
    packed: Vec<f32>,
    full_groups: usize,
    /// Trailing `< 64` ungrouped elements when `x.len()` is not a multiple of 64.
    tail: Vec<f32>,
    len: usize,
}

impl PreparedE8Input {
    pub fn from_rotated(x_rot: &[f32]) -> Self {
        let len = x_rot.len();
        let full_groups = len / 64;
        let mut packed = vec![0.0f32; full_groups * 72];
        for g in 0..full_groups {
            let src = &x_rot[g * 64..(g + 1) * 64];
            let dst = &mut packed[g * 72..(g + 1) * 72];
            for half in 0..2 {
                let h_src = &src[half * 32..(half + 1) * 32];
                let h_dst = &mut dst[half * 36..(half + 1) * 36];
                let mut sums = [0.0f32; 4];
                for j in 0..8 {
                    let row = &mut h_dst[j * 4..(j + 1) * 4];
                    for b in 0..4 {
                        let v = h_src[b * 8 + j];
                        row[b] = v;
                        sums[b] += v;
                    }
                }
                h_dst[32..36].copy_from_slice(&sums);
            }
        }
        let tail = x_rot[full_groups * 64..].to_vec();
        Self {
            packed,
            full_groups,
            tail,
            len,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

/// Fused branchless SIMD dot product between one row of packed $E_8$ groups and a
/// [`PreparedE8Input`].
#[inline]
pub fn e8_row_dot_prepared_simd(
    codes: &[u8],
    scales: &[bf16],
    bits: E8Bits,
    prepared: &PreparedE8Input,
) -> f32 {
    let num_groups = scales.len();
    let bpg = bits.bytes_per_group64();
    debug_assert!(codes.len() >= num_groups * bpg);
    if prepared.len == 0 || num_groups == 0 {
        return 0.0;
    }

    let full_groups = prepared.full_groups.min(num_groups);
    let mut total = 0.0f32;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if full_groups > 0 {
            total += unsafe {
                e8_prepared_dot_neon(codes, scales, bits, &prepared.packed, full_groups)
            };
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        for g in 0..full_groups {
            let s = scales[g].to_f32();
            if s == 0.0 {
                continue;
            }
            let gc = &codes[g * bpg..(g + 1) * bpg];
            let gp = &prepared.packed[g * 72..(g + 1) * 72];
            let mut gdot = 0.0f32;
            for half in 0..2 {
                let hp = &gp[half * 36..(half + 1) * 36];
                for b in 0..4 {
                    let k = half * 4 + b;
                    let v = match bits {
                        E8Bits::Bit3 => {
                            let w = (gc[k * 3] as u32)
                                | ((gc[k * 3 + 1] as u32) << 8)
                                | ((gc[k * 3 + 2] as u32) << 16);
                            decode_e8_3bit_8(w)
                        }
                        E8Bits::Bit2 => {
                            let w = u16::from_le_bytes([gc[k * 2], gc[k * 2 + 1]]);
                            decode_e8_2bit_8(w)
                        }
                    };
                    for j in 0..8 {
                        gdot += v[j] * hp[j * 4 + b];
                    }
                }
            }
            total += s * gdot;
        }
    }

    if !prepared.tail.is_empty() && full_groups < num_groups {
        let mut buf = [0.0f32; 64];
        dequantize_group64(
            &codes[full_groups * bpg..(full_groups + 1) * bpg],
            scales[full_groups],
            bits,
            &mut buf,
        );
        for (i, &xv) in prepared.tail.iter().enumerate() {
            total += buf[i] * xv;
        }
    }
    total
}

/// Fused SIMD dot product between one row of packed $E_8$ groups (`num_groups × 64` weights)
/// and an FP32 input vector `x` (`x.len() <= num_groups * 64`).
///
/// For multi-row matrix-vector products, prefer [`PreparedE8Input::from_rotated`] +
/// [`e8_row_dot_prepared_simd`] so the input transpose is paid once across all rows.
#[inline]
pub fn e8_row_dot_f32_simd(codes: &[u8], scales: &[bf16], bits: E8Bits, x: &[f32]) -> f32 {
    let prepared = PreparedE8Input::from_rotated(x);
    e8_row_dot_prepared_simd(codes, scales, bits, &prepared)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn neon_dot_half_e8_3bit(
    w: std::arch::aarch64::uint32x4_t,
    xp: *const f32,
    mask7: std::arch::aarch64::uint32x4_t,
    mask3: std::arch::aarch64::uint32x4_t,
    one: std::arch::aarch64::uint32x4_t,
    neg4: std::arch::aarch64::float32x4_t,
    half: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let u0 = vandq_u32(w, mask7);
    let u1 = vandq_u32(vshrq_n_u32::<3>(w), mask7);
    let u2 = vandq_u32(vshrq_n_u32::<6>(w), mask7);
    let u3 = vandq_u32(vshrq_n_u32::<9>(w), mask7);
    let u4 = vandq_u32(vshrq_n_u32::<12>(w), mask7);
    let u5 = vandq_u32(vshrq_n_u32::<15>(w), mask7);
    let u6 = vandq_u32(vshrq_n_u32::<18>(w), mask7);
    let par = vandq_u32(
        veorq_u32(
            veorq_u32(veorq_u32(u0, u1), veorq_u32(u2, u3)),
            veorq_u32(veorq_u32(u4, u5), u6),
        ),
        one,
    );
    let u7 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w), mask3)), par);
    let voff = vfmaq_f32(neg4, vcvtq_f32_u32(vshrq_n_u32::<23>(w)), half);

    let mut acc0 = vmulq_f32(voff, vld1q_f32(xp.add(32)));
    let mut acc1 = vmulq_f32(vcvtq_f32_u32(u0), vld1q_f32(xp));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u1), vld1q_f32(xp.add(4)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u2), vld1q_f32(xp.add(8)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u3), vld1q_f32(xp.add(12)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u4), vld1q_f32(xp.add(16)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u5), vld1q_f32(xp.add(20)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u6), vld1q_f32(xp.add(24)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u7), vld1q_f32(xp.add(28)));
    vaddq_f32(acc0, acc1)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn neon_dot_half_e8_2bit(
    w: std::arch::aarch64::uint32x4_t,
    xp: *const f32,
    mask3: std::arch::aarch64::uint32x4_t,
    one: std::arch::aarch64::uint32x4_t,
    neg2: std::arch::aarch64::float32x4_t,
    half: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let u0 = vandq_u32(w, mask3);
    let u1 = vandq_u32(vshrq_n_u32::<2>(w), mask3);
    let u2 = vandq_u32(vshrq_n_u32::<4>(w), mask3);
    let u3 = vandq_u32(vshrq_n_u32::<6>(w), mask3);
    let u4 = vandq_u32(vshrq_n_u32::<8>(w), mask3);
    let u5 = vandq_u32(vshrq_n_u32::<10>(w), mask3);
    let u6 = vandq_u32(vshrq_n_u32::<12>(w), mask3);
    let par = vandq_u32(
        veorq_u32(
            veorq_u32(veorq_u32(u0, u1), veorq_u32(u2, u3)),
            veorq_u32(veorq_u32(u4, u5), u6),
        ),
        one,
    );
    let u7 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w), one)), par);
    let voff = vfmaq_f32(neg2, vcvtq_f32_u32(vshrq_n_u32::<15>(w)), half);

    let mut acc0 = vmulq_f32(voff, vld1q_f32(xp.add(32)));
    let mut acc1 = vmulq_f32(vcvtq_f32_u32(u0), vld1q_f32(xp));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u1), vld1q_f32(xp.add(4)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u2), vld1q_f32(xp.add(8)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u3), vld1q_f32(xp.add(12)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u4), vld1q_f32(xp.add(16)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u5), vld1q_f32(xp.add(20)));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(u6), vld1q_f32(xp.add(24)));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(u7), vld1q_f32(xp.add(28)));
    vaddq_f32(acc0, acc1)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn e8_prepared_dot_neon(
    codes: &[u8],
    scales: &[bf16],
    bits: E8Bits,
    packed_x: &[f32],
    full_groups: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let cp = codes.as_ptr();
    let xp = packed_x.as_ptr();
    let mut vtotal = vdupq_n_f32(0.0);
    let one = vdupq_n_u32(1);
    let mask3 = vdupq_n_u32(3);
    let half = vdupq_n_f32(0.5);

    match bits {
        E8Bits::Bit3 => {
            let mask7 = vdupq_n_u32(7);
            let neg4 = vdupq_n_f32(-4.0);
            let tbl_lo = vld1q_u8(
                [0u8, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255].as_ptr(),
            );
            let tbl_hi = vld1q_u8(
                [4u8, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255].as_ptr(),
            );
            for g in 0..full_groups {
                let s = scales.get_unchecked(g).to_f32();
                if s == 0.0 {
                    continue;
                }
                let gc = cp.add(g * 24);
                let gx = xp.add(g * 72);
                let w03 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(gc), tbl_lo));
                let w47 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(gc.add(8)), tbl_hi));
                let d0 = neon_dot_half_e8_3bit(w03, gx, mask7, mask3, one, neg4, half);
                let d1 = neon_dot_half_e8_3bit(w47, gx.add(36), mask7, mask3, one, neg4, half);
                vtotal = vfmaq_f32(vtotal, vdupq_n_f32(s), vaddq_f32(d0, d1));
            }
        }
        E8Bits::Bit2 => {
            let neg2 = vdupq_n_f32(-2.0);
            for g in 0..full_groups {
                let s = scales.get_unchecked(g).to_f32();
                if s == 0.0 {
                    continue;
                }
                let gc = cp.add(g * 16) as *const u16;
                let gx = xp.add(g * 72);
                let w8 = vld1q_u16(gc);
                let w03 = vmovl_u16(vget_low_u16(w8));
                let w47 = vmovl_high_u16(w8);
                let d0 = neon_dot_half_e8_2bit(w03, gx, mask3, one, neg2, half);
                let d1 = neon_dot_half_e8_2bit(w47, gx.add(36), mask3, one, neg2, half);
                vtotal = vfmaq_f32(vtotal, vdupq_n_f32(s), vaddq_f32(d0, d1));
            }
        }
    }
    vaddvq_f32(vtotal)
}

/// 4-row tiled fused $E_8$ dot product against a single [`PreparedE8Input`].
///
/// Shares every L1 load of `prepared` across 4 output rows simultaneously, reducing
/// input load traffic by `4×` and exposing 4 independent FMA pipelines on NEON.
#[inline]
pub fn e8_4rows_dot_prepared_simd(
    codes: [&[u8]; 4],
    scales: [&[bf16]; 4],
    bits: E8Bits,
    prepared: &PreparedE8Input,
) -> [f32; 4] {
    let bpg = bits.bytes_per_group64();
    let num_groups = scales[0].len();
    for r in 0..4 {
        debug_assert_eq!(scales[r].len(), num_groups);
        debug_assert_eq!(codes[r].len(), num_groups * bpg);
    }
    let full_groups = prepared.full_groups.min(num_groups);
    let mut totals = [0.0f32; 4];

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if full_groups > 0 {
            totals = unsafe {
                e8_prepared_4rows_neon(codes, scales, bits, &prepared.packed, full_groups)
            };
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        for r in 0..4 {
            totals[r] = e8_row_dot_prepared_simd(codes[r], scales[r], bits, prepared);
        }
        return totals;
    }

    if !prepared.tail.is_empty() && full_groups < num_groups {
        let mut buf = [0.0f32; 64];
        for r in 0..4 {
            dequantize_group64(
                &codes[r][full_groups * bpg..(full_groups + 1) * bpg],
                scales[r][full_groups],
                bits,
                &mut buf,
            );
            let mut t = 0.0f32;
            for (i, &xv) in prepared.tail.iter().enumerate() {
                t += buf[i] * xv;
            }
            totals[r] += t;
        }
    }
    totals
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn e8_prepared_4rows_neon(
    codes: [&[u8]; 4],
    scales: [&[bf16]; 4],
    bits: E8Bits,
    packed_x: &[f32],
    full_groups: usize,
) -> [f32; 4] {
    use std::arch::aarch64::*;
    let cp0 = codes[0].as_ptr();
    let cp1 = codes[1].as_ptr();
    let cp2 = codes[2].as_ptr();
    let cp3 = codes[3].as_ptr();
    let xp = packed_x.as_ptr();

    let mut vt0 = vdupq_n_f32(0.0);
    let mut vt1 = vdupq_n_f32(0.0);
    let mut vt2 = vdupq_n_f32(0.0);
    let mut vt3 = vdupq_n_f32(0.0);

    let one = vdupq_n_u32(1);
    let mask3 = vdupq_n_u32(3);
    let half = vdupq_n_f32(0.5);

    match bits {
        E8Bits::Bit3 => {
            let mask7 = vdupq_n_u32(7);
            let neg4 = vdupq_n_f32(-4.0);
            let tbl_lo = vld1q_u8(
                [0u8, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255].as_ptr(),
            );
            let tbl_hi = vld1q_u8(
                [4u8, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255].as_ptr(),
            );
            macro_rules! half_4rows_3bit {
                ($w0:expr, $w1:expr, $w2:expr, $w3:expr, $hx:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr) => {{
                    let w0 = $w0;
                    let w1 = $w1;
                    let w2 = $w2;
                    let w3 = $w3;
                    let hx = $hx;

                    let xsum = vld1q_f32(hx.add(32));
                    let mut a0 = vmulq_f32(vfmaq_f32(neg4, vcvtq_f32_u32(vshrq_n_u32::<23>(w0)), half), xsum);
                    let mut a1 = vmulq_f32(vfmaq_f32(neg4, vcvtq_f32_u32(vshrq_n_u32::<23>(w1)), half), xsum);
                    let mut a2 = vmulq_f32(vfmaq_f32(neg4, vcvtq_f32_u32(vshrq_n_u32::<23>(w2)), half), xsum);
                    let mut a3 = vmulq_f32(vfmaq_f32(neg4, vcvtq_f32_u32(vshrq_n_u32::<23>(w3)), half), xsum);

                    let x0 = vld1q_f32(hx);
                    let mut p0 = vandq_u32(w0, mask7);
                    let mut p1 = vandq_u32(w1, mask7);
                    let mut p2 = vandq_u32(w2, mask7);
                    let mut p3 = vandq_u32(w3, mask7);
                    a0 = vfmaq_f32(a0, vcvtq_f32_u32(p0), x0);
                    a1 = vfmaq_f32(a1, vcvtq_f32_u32(p1), x0);
                    a2 = vfmaq_f32(a2, vcvtq_f32_u32(p2), x0);
                    a3 = vfmaq_f32(a3, vcvtq_f32_u32(p3), x0);

                    macro_rules! step3 {
                        ($sh:literal, $off:literal) => {{
                            let xj = vld1q_f32(hx.add($off));
                            let u0 = vandq_u32(vshrq_n_u32::<$sh>(w0), mask7);
                            p0 = veorq_u32(p0, u0);
                            a0 = vfmaq_f32(a0, vcvtq_f32_u32(u0), xj);
                            let u1 = vandq_u32(vshrq_n_u32::<$sh>(w1), mask7);
                            p1 = veorq_u32(p1, u1);
                            a1 = vfmaq_f32(a1, vcvtq_f32_u32(u1), xj);
                            let u2 = vandq_u32(vshrq_n_u32::<$sh>(w2), mask7);
                            p2 = veorq_u32(p2, u2);
                            a2 = vfmaq_f32(a2, vcvtq_f32_u32(u2), xj);
                            let u3 = vandq_u32(vshrq_n_u32::<$sh>(w3), mask7);
                            p3 = veorq_u32(p3, u3);
                            a3 = vfmaq_f32(a3, vcvtq_f32_u32(u3), xj);
                        }};
                    }
                    step3!(3, 4);
                    step3!(6, 8);
                    step3!(9, 12);
                    step3!(12, 16);
                    step3!(15, 20);
                    step3!(18, 24);

                    let x7 = vld1q_f32(hx.add(28));
                    let u7_0 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w0), mask3)), vandq_u32(p0, one));
                    let u7_1 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w1), mask3)), vandq_u32(p1, one));
                    let u7_2 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w2), mask3)), vandq_u32(p2, one));
                    let u7_3 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w3), mask3)), vandq_u32(p3, one));
                    a0 = vfmaq_f32(a0, vcvtq_f32_u32(u7_0), x7);
                    a1 = vfmaq_f32(a1, vcvtq_f32_u32(u7_1), x7);
                    a2 = vfmaq_f32(a2, vcvtq_f32_u32(u7_2), x7);
                    a3 = vfmaq_f32(a3, vcvtq_f32_u32(u7_3), x7);

                    vt0 = vfmaq_f32(vt0, vdupq_n_f32($s0), a0);
                    vt1 = vfmaq_f32(vt1, vdupq_n_f32($s1), a1);
                    vt2 = vfmaq_f32(vt2, vdupq_n_f32($s2), a2);
                    vt3 = vfmaq_f32(vt3, vdupq_n_f32($s3), a3);
                }};
            }
            for g in 0..full_groups {
                let s0 = scales[0].get_unchecked(g).to_f32();
                let s1 = scales[1].get_unchecked(g).to_f32();
                let s2 = scales[2].get_unchecked(g).to_f32();
                let s3 = scales[3].get_unchecked(g).to_f32();
                let goff = g * 24;
                let gx = xp.add(g * 72);
                let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp0.add(goff)), tbl_lo));
                let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp1.add(goff)), tbl_lo));
                let w2 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp2.add(goff)), tbl_lo));
                let w3 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp3.add(goff)), tbl_lo));
                half_4rows_3bit!(w0, w1, w2, w3, gx, s0, s1, s2, s3);

                let w0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp0.add(goff + 8)), tbl_hi));
                let w1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp1.add(goff + 8)), tbl_hi));
                let w2 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp2.add(goff + 8)), tbl_hi));
                let w3 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(cp3.add(goff + 8)), tbl_hi));
                half_4rows_3bit!(w0, w1, w2, w3, gx.add(36), s0, s1, s2, s3);
            }
        }
        E8Bits::Bit2 => {
            let neg2 = vdupq_n_f32(-2.0);
            macro_rules! half_4rows_2bit {
                ($w0:expr, $w1:expr, $w2:expr, $w3:expr, $hx:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr) => {{
                    let w0 = $w0;
                    let w1 = $w1;
                    let w2 = $w2;
                    let w3 = $w3;
                    let hx = $hx;

                    let xsum = vld1q_f32(hx.add(32));
                    let mut a0 = vmulq_f32(vfmaq_f32(neg2, vcvtq_f32_u32(vshrq_n_u32::<15>(w0)), half), xsum);
                    let mut a1 = vmulq_f32(vfmaq_f32(neg2, vcvtq_f32_u32(vshrq_n_u32::<15>(w1)), half), xsum);
                    let mut a2 = vmulq_f32(vfmaq_f32(neg2, vcvtq_f32_u32(vshrq_n_u32::<15>(w2)), half), xsum);
                    let mut a3 = vmulq_f32(vfmaq_f32(neg2, vcvtq_f32_u32(vshrq_n_u32::<15>(w3)), half), xsum);

                    let x0 = vld1q_f32(hx);
                    let mut p0 = vandq_u32(w0, mask3);
                    let mut p1 = vandq_u32(w1, mask3);
                    let mut p2 = vandq_u32(w2, mask3);
                    let mut p3 = vandq_u32(w3, mask3);
                    a0 = vfmaq_f32(a0, vcvtq_f32_u32(p0), x0);
                    a1 = vfmaq_f32(a1, vcvtq_f32_u32(p1), x0);
                    a2 = vfmaq_f32(a2, vcvtq_f32_u32(p2), x0);
                    a3 = vfmaq_f32(a3, vcvtq_f32_u32(p3), x0);

                    macro_rules! step2 {
                        ($sh:literal, $off:literal) => {{
                            let xj = vld1q_f32(hx.add($off));
                            let u0 = vandq_u32(vshrq_n_u32::<$sh>(w0), mask3);
                            p0 = veorq_u32(p0, u0);
                            a0 = vfmaq_f32(a0, vcvtq_f32_u32(u0), xj);
                            let u1 = vandq_u32(vshrq_n_u32::<$sh>(w1), mask3);
                            p1 = veorq_u32(p1, u1);
                            a1 = vfmaq_f32(a1, vcvtq_f32_u32(u1), xj);
                            let u2 = vandq_u32(vshrq_n_u32::<$sh>(w2), mask3);
                            p2 = veorq_u32(p2, u2);
                            a2 = vfmaq_f32(a2, vcvtq_f32_u32(u2), xj);
                            let u3 = vandq_u32(vshrq_n_u32::<$sh>(w3), mask3);
                            p3 = veorq_u32(p3, u3);
                            a3 = vfmaq_f32(a3, vcvtq_f32_u32(u3), xj);
                        }};
                    }
                    step2!(2, 4);
                    step2!(4, 8);
                    step2!(6, 12);
                    step2!(8, 16);
                    step2!(10, 20);
                    step2!(12, 24);

                    let x7 = vld1q_f32(hx.add(28));
                    let u7_0 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w0), one)), vandq_u32(p0, one));
                    let u7_1 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w1), one)), vandq_u32(p1, one));
                    let u7_2 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w2), one)), vandq_u32(p2, one));
                    let u7_3 = vorrq_u32(vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w3), one)), vandq_u32(p3, one));
                    a0 = vfmaq_f32(a0, vcvtq_f32_u32(u7_0), x7);
                    a1 = vfmaq_f32(a1, vcvtq_f32_u32(u7_1), x7);
                    a2 = vfmaq_f32(a2, vcvtq_f32_u32(u7_2), x7);
                    a3 = vfmaq_f32(a3, vcvtq_f32_u32(u7_3), x7);

                    vt0 = vfmaq_f32(vt0, vdupq_n_f32($s0), a0);
                    vt1 = vfmaq_f32(vt1, vdupq_n_f32($s1), a1);
                    vt2 = vfmaq_f32(vt2, vdupq_n_f32($s2), a2);
                    vt3 = vfmaq_f32(vt3, vdupq_n_f32($s3), a3);
                }};
            }
            for g in 0..full_groups {
                let s0 = scales[0].get_unchecked(g).to_f32();
                let s1 = scales[1].get_unchecked(g).to_f32();
                let s2 = scales[2].get_unchecked(g).to_f32();
                let s3 = scales[3].get_unchecked(g).to_f32();
                let goff = g * 16;
                let gx = xp.add(g * 72);
                let w0 = vmovl_u16(vld1_u16(cp0.add(goff) as *const u16));
                let w1 = vmovl_u16(vld1_u16(cp1.add(goff) as *const u16));
                let w2 = vmovl_u16(vld1_u16(cp2.add(goff) as *const u16));
                let w3 = vmovl_u16(vld1_u16(cp3.add(goff) as *const u16));
                half_4rows_2bit!(w0, w1, w2, w3, gx, s0, s1, s2, s3);

                let w0 = vmovl_u16(vld1_u16(cp0.add(goff + 8) as *const u16));
                let w1 = vmovl_u16(vld1_u16(cp1.add(goff + 8) as *const u16));
                let w2 = vmovl_u16(vld1_u16(cp2.add(goff + 8) as *const u16));
                let w3 = vmovl_u16(vld1_u16(cp3.add(goff + 8) as *const u16));
                half_4rows_2bit!(w0, w1, w2, w3, gx.add(36), s0, s1, s2, s3);
            }
        }
    }

    [
        vaddvq_f32(vt0),
        vaddvq_f32(vt1),
        vaddvq_f32(vt2),
        vaddvq_f32(vt3),
    ]
}

/// Fused $E_8$-decode + register-resident 64-wide column-panel sparse AXPY:
/// `out64[j] = sum_i values[i] * dequant(panel_col[active_cols[i]])[j]` for `j in 0..64`.
///
/// Each active column loads only `26 B` (`E8-3bit`) or `18 B` (`E8-2bit`) instead of
/// `128 B` (`BF16`) and accumulates all 64 outputs in 16 NEON registers with zero L1 write traffic.
pub fn e8_panel64_sparse_axpy_simd(
    panel_codes: &[u8],
    panel_scales: &[bf16],
    bits: E8Bits,
    active_cols: &[usize],
    values: &[f32],
    out64: &mut [f32; 64],
) {
    assert_eq!(active_cols.len(), values.len());
    let bpg = bits.bytes_per_group64();
    let max_cols = panel_scales.len();
    assert_eq!(panel_codes.len(), max_cols * bpg);
    for &col in active_cols {
        assert!(col < max_cols, "active column {col} out of range ({max_cols})");
    }
    if active_cols.is_empty() {
        out64.fill(0.0);
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        unsafe {
            e8_panel64_sparse_axpy_neon(panel_codes, panel_scales, bits, active_cols, values, out64);
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        let mut buf = [0.0f32; 64];
        for (&col, &val) in active_cols.iter().zip(values.iter()) {
            if val == 0.0 {
                continue;
            }
            let eff = val * panel_scales[col].to_f32();
            if eff == 0.0 {
                continue;
            }
            dequantize_group64(&panel_codes[col * bpg..(col + 1) * bpg], bf16::ONE, bits, &mut buf);
            for j in 0..64 {
                out64[j] += eff * buf[j];
            }
        }
    }
}

/// Fused TEAL sparse-input $E_8$ column-panel accumulation:
/// `out64[j] = sum_{col in active_cols} input[col] * dequant(panel_col[col])[j]`.
pub fn e8_panel64_sparse_input_simd(
    panel_codes: &[u8],
    panel_scales: &[bf16],
    bits: E8Bits,
    active_cols: &[usize],
    input: &[f32],
    out64: &mut [f32; 64],
) {
    let bpg = bits.bytes_per_group64();
    let max_cols = panel_scales.len().min(input.len());
    assert_eq!(panel_codes.len(), panel_scales.len() * bpg);
    for &col in active_cols {
        assert!(col < max_cols, "active column {col} out of range ({max_cols})");
    }
    if active_cols.is_empty() {
        out64.fill(0.0);
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        unsafe {
            e8_panel64_sparse_input_neon(panel_codes, panel_scales, bits, active_cols, input, out64);
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        out64.fill(0.0);
        let mut buf = [0.0f32; 64];
        for &col in active_cols {
            let val = input[col];
            if val == 0.0 {
                continue;
            }
            let eff = val * panel_scales[col].to_f32();
            if eff == 0.0 {
                continue;
            }
            dequantize_group64(&panel_codes[col * bpg..(col + 1) * bpg], bf16::ONE, bits, &mut buf);
            for j in 0..64 {
                out64[j] += eff * buf[j];
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
macro_rules! impl_e8_panel64_neon {
    ($fn_name:ident, $get_val:expr, $extra_arg:ident : $extra_ty:ty) => {
        unsafe fn $fn_name(
            panel_codes: &[u8],
            panel_scales: &[bf16],
            bits: E8Bits,
            active_cols: &[usize],
            $extra_arg: $extra_ty,
            out64: &mut [f32; 64],
        ) {
            use std::arch::aarch64::*;
            let cp = panel_codes.as_ptr();
            // Half 0 (blocks 0..4, coords 0..8): a0[b] = out[b*8 + 0], ..., a7[b] = out[b*8 + 7]
            // Half 1 (blocks 4..8, coords 0..8): a8[b] = out[32 + b*8 + 0], ...
            // Deferred coset-offset accumulators bias0, bias1 save 14 vector adds per active column!
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut a4 = vdupq_n_f32(0.0);
            let mut a5 = vdupq_n_f32(0.0);
            let mut a6 = vdupq_n_f32(0.0);
            let mut a7 = vdupq_n_f32(0.0);
            let mut a8 = vdupq_n_f32(0.0);
            let mut a9 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            let mut a14 = vdupq_n_f32(0.0);
            let mut a15 = vdupq_n_f32(0.0);
            let mut bias0 = vdupq_n_f32(0.0);
            let mut bias1 = vdupq_n_f32(0.0);
            let mut sum_eff = 0.0f32;

            let one = vdupq_n_u32(1);
            let mask3 = vdupq_n_u32(3);

            match bits {
                E8Bits::Bit3 => {
                    let mask7 = vdupq_n_u32(7);
                    let tbl_lo = vld1q_u8(
                        [0u8, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255].as_ptr(),
                    );
                    let tbl_hi = vld1q_u8(
                        [4u8, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255].as_ptr(),
                    );
                    // Streaming parity keeps peak live NEON regs <= 26 (zero stack spills on AArch64!)
                    macro_rules! acc_half3 {
                        ($w:expr, $va:expr, $b_acc:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident) => {{
                            let w = $w;
                            $b_acc = vfmaq_f32($b_acc, $va, vcvtq_f32_u32(vshrq_n_u32::<23>(w)));
                            let mut par = vandq_u32(w, mask7);
                            $c0 = vfmaq_f32($c0, $va, vcvtq_f32_u32(par));
                            let u = vandq_u32(vshrq_n_u32::<3>(w), mask7);
                            par = veorq_u32(par, u);
                            $c1 = vfmaq_f32($c1, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<6>(w), mask7);
                            par = veorq_u32(par, u);
                            $c2 = vfmaq_f32($c2, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<9>(w), mask7);
                            par = veorq_u32(par, u);
                            $c3 = vfmaq_f32($c3, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<12>(w), mask7);
                            par = veorq_u32(par, u);
                            $c4 = vfmaq_f32($c4, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<15>(w), mask7);
                            par = veorq_u32(par, u);
                            $c5 = vfmaq_f32($c5, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<18>(w), mask7);
                            par = veorq_u32(par, u);
                            $c6 = vfmaq_f32($c6, $va, vcvtq_f32_u32(u));
                            let u7 = vorrq_u32(
                                vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<21>(w), mask3)),
                                vandq_u32(par, one),
                            );
                            $c7 = vfmaq_f32($c7, $va, vcvtq_f32_u32(u7));
                        }};
                    }
                    for (idx, &col) in active_cols.iter().enumerate() {
                        let val: f32 = ($get_val)(idx, col);
                        let eff = val * panel_scales.get_unchecked(col).to_f32();
                        if eff == 0.0 {
                            continue;
                        }
                        sum_eff += eff;
                        let va = vdupq_n_f32(eff);
                        let p = cp.add(col * 24);
                        let w03 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p), tbl_lo));
                        acc_half3!(w03, va, bias0, a0, a1, a2, a3, a4, a5, a6, a7);
                        let w47 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p.add(8)), tbl_hi));
                        acc_half3!(w47, va, bias1, a8, a9, a10, a11, a12, a13, a14, a15);
                    }
                }
                E8Bits::Bit2 => {
                    macro_rules! acc_half2 {
                        ($w:expr, $va:expr, $b_acc:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident) => {{
                            let w = $w;
                            $b_acc = vfmaq_f32($b_acc, $va, vcvtq_f32_u32(vshrq_n_u32::<15>(w)));
                            let mut par = vandq_u32(w, mask3);
                            $c0 = vfmaq_f32($c0, $va, vcvtq_f32_u32(par));
                            let u = vandq_u32(vshrq_n_u32::<2>(w), mask3);
                            par = veorq_u32(par, u);
                            $c1 = vfmaq_f32($c1, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<4>(w), mask3);
                            par = veorq_u32(par, u);
                            $c2 = vfmaq_f32($c2, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<6>(w), mask3);
                            par = veorq_u32(par, u);
                            $c3 = vfmaq_f32($c3, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<8>(w), mask3);
                            par = veorq_u32(par, u);
                            $c4 = vfmaq_f32($c4, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<10>(w), mask3);
                            par = veorq_u32(par, u);
                            $c5 = vfmaq_f32($c5, $va, vcvtq_f32_u32(u));
                            let u = vandq_u32(vshrq_n_u32::<12>(w), mask3);
                            par = veorq_u32(par, u);
                            $c6 = vfmaq_f32($c6, $va, vcvtq_f32_u32(u));
                            let u7 = vorrq_u32(
                                vshlq_n_u32::<1>(vandq_u32(vshrq_n_u32::<14>(w), one)),
                                vandq_u32(par, one),
                            );
                            $c7 = vfmaq_f32($c7, $va, vcvtq_f32_u32(u7));
                        }};
                    }
                    for (idx, &col) in active_cols.iter().enumerate() {
                        let val: f32 = ($get_val)(idx, col);
                        let eff = val * panel_scales.get_unchecked(col).to_f32();
                        if eff == 0.0 {
                            continue;
                        }
                        sum_eff += eff;
                        let va = vdupq_n_f32(eff);
                        let p = cp.add(col * 16) as *const u16;
                        let w03 = vmovl_u16(vld1_u16(p));
                        acc_half2!(w03, va, bias0, a0, a1, a2, a3, a4, a5, a6, a7);
                        let w47 = vmovl_u16(vld1_u16(p.add(4)));
                        acc_half2!(w47, va, bias1, a8, a9, a10, a11, a12, a13, a14, a15);
                    }
                }
            }

            // Apply deferred base + half-coset bias ONCE per 64-output panel
            let base_off = match bits {
                E8Bits::Bit3 => -4.0f32,
                E8Bits::Bit2 => -2.0f32,
            };
            let vbase = vdupq_n_f32(base_off * sum_eff);
            let vhalf = vdupq_n_f32(0.5);
            bias0 = vfmaq_f32(vbase, bias0, vhalf);
            bias1 = vfmaq_f32(vbase, bias1, vhalf);

            // Apply deferred coset biases once and scatter-transpose [8 coords × 4 blocks] -> [64]
            let mut tmp = [0.0f32; 64];
            let tp = tmp.as_mut_ptr();
            vst1q_f32(tp, vaddq_f32(a0, bias0));
            vst1q_f32(tp.add(4), vaddq_f32(a1, bias0));
            vst1q_f32(tp.add(8), vaddq_f32(a2, bias0));
            vst1q_f32(tp.add(12), vaddq_f32(a3, bias0));
            vst1q_f32(tp.add(16), vaddq_f32(a4, bias0));
            vst1q_f32(tp.add(20), vaddq_f32(a5, bias0));
            vst1q_f32(tp.add(24), vaddq_f32(a6, bias0));
            vst1q_f32(tp.add(28), vaddq_f32(a7, bias0));
            vst1q_f32(tp.add(32), vaddq_f32(a8, bias1));
            vst1q_f32(tp.add(36), vaddq_f32(a9, bias1));
            vst1q_f32(tp.add(40), vaddq_f32(a10, bias1));
            vst1q_f32(tp.add(44), vaddq_f32(a11, bias1));
            vst1q_f32(tp.add(48), vaddq_f32(a12, bias1));
            vst1q_f32(tp.add(52), vaddq_f32(a13, bias1));
            vst1q_f32(tp.add(56), vaddq_f32(a14, bias1));
            vst1q_f32(tp.add(60), vaddq_f32(a15, bias1));

            for b in 0..4 {
                for j in 0..8 {
                    out64[b * 8 + j] = tmp[j * 4 + b];
                    out64[32 + b * 8 + j] = tmp[32 + j * 4 + b];
                }
            }
        }
    };
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl_e8_panel64_neon!(
    e8_panel64_sparse_axpy_neon,
    |idx: usize, _col: usize| *values.get_unchecked(idx),
    values: &[f32]
);

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl_e8_panel64_neon!(
    e8_panel64_sparse_input_neon,
    |_idx: usize, col: usize| *input.get_unchecked(col),
    input: &[f32]
);

// ---------------------------------------------------------------------------
// ContiguousE8WeightStore & PackedE8ColumnPanels
// ---------------------------------------------------------------------------

/// Compact row-major Hadamard + $E_8$ lattice quantized weight matrix `[num_rows, row_dim]`.
///
/// Stores `5×`–`7×` fewer bytes than BF16 (and `10×`–`14×` fewer than FP32) while
/// supporting fused zero-LUT SIMD dot products, batched BLAS tile dequantization,
/// and exact conversion to `[out/64][in][64]` $E_8$ column panels for CATS/TEAL.
#[derive(Debug, Clone)]
pub struct ContiguousE8WeightStore {
    /// Packed $E_8$ codes: `[num_rows, groups_per_row * bits.bytes_per_group64()]`.
    codes: Vec<u8>,
    /// Per-64-weight-group `bf16` scales: `[num_rows, groups_per_row]`.
    scales: Vec<bf16>,
    num_rows: usize,
    row_dim: usize,
    groups_per_row: usize,
    bits: E8Bits,
    hadamard: HadamardMode,
    right_block: usize,
    left_block: usize,
}

/// Cache-line-tiled `[num_panels][in_features]` $E_8$ column panels (`num_panels = out_features.div_ceil(64)`).
///
/// Each `(panel_idx, col)` entry is a single 64-weight $E_8$ group (`26 B` for 3-bit, `18 B` for 2-bit),
/// enabling multiplicative **`E8 × CATS`** sparse decode without ever decompressing skipped neurons.
#[derive(Debug, Clone)]
pub struct PackedE8ColumnPanels {
    codes: Vec<u8>,
    scales: Vec<bf16>,
    in_features: usize,
    out_features: usize,
    num_panels: usize,
    bits: E8Bits,
    hadamard: HadamardMode,
    right_block: usize,
    left_block: usize,
}

impl PackedE8ColumnPanels {
    /// Build directly from an FP32 row-major matrix `[out_features, in_features]`
    /// with optional fused `Left` / `Right` Hadamard incoherence rotation.
    pub fn from_f32_row_major(
        out_features: usize,
        in_features: usize,
        src: &[f32],
        bits: E8Bits,
        hadamard: HadamardMode,
    ) -> Self {
        assert_eq!(src.len(), out_features * in_features);
        let right_block = if hadamard.has_right() {
            choose_hadamard_block_size(in_features, DEFAULT_HADAMARD_BLOCK)
        } else {
            1
        };
        let left_block = if hadamard.has_left() {
            choose_hadamard_block_size(out_features, DEFAULT_HADAMARD_BLOCK)
        } else {
            1
        };

        let mut work = src.to_vec();
        if right_block > 1 {
            fwht_rows_inplace(&mut work, out_features, in_features, right_block);
        }
        if left_block > 1 {
            fwht_cols_inplace(&mut work, out_features, in_features, left_block);
        }

        let num_panels = out_features.div_ceil(E8_GROUP_SIZE);
        let bpg = bits.bytes_per_group64();
        let mut codes = vec![0u8; num_panels * in_features * bpg];
        let mut scales = vec![bf16::ZERO; num_panels * in_features];

        let mut grp = [0.0f32; E8_GROUP_SIZE];
        for p in 0..num_panels {
            let r0 = p * E8_GROUP_SIZE;
            let r_end = (r0 + E8_GROUP_SIZE).min(out_features);
            let r_len = r_end - r0;
            for c in 0..in_features {
                grp.fill(0.0);
                for local in 0..r_len {
                    grp[local] = work[(r0 + local) * in_features + c];
                }
                let g_idx = p * in_features + c;
                scales[g_idx] = quantize_group64(
                    &grp,
                    bits,
                    &mut codes[g_idx * bpg..(g_idx + 1) * bpg],
                );
            }
        }

        Self {
            codes,
            scales,
            in_features,
            out_features,
            num_panels,
            bits,
            hadamard,
            right_block,
            left_block,
        }
    }

    #[inline]
    pub fn bits(&self) -> E8Bits {
        self.bits
    }

    #[inline]
    pub fn hadamard(&self) -> HadamardMode {
        self.hadamard
    }

    #[inline]
    pub fn left_block(&self) -> usize {
        self.left_block
    }

    #[inline]
    pub fn right_block(&self) -> usize {
        self.right_block
    }

    #[inline]
    pub fn num_panels(&self) -> usize {
        self.num_panels
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    #[inline]
    pub fn panel_slices(&self, panel_idx: usize) -> (&[u8], &[bf16]) {
        let bpg = self.bits.bytes_per_group64();
        let c0 = panel_idx * self.in_features * bpg;
        let s0 = panel_idx * self.in_features;
        (
            &self.codes[c0..c0 + self.in_features * bpg],
            &self.scales[s0..s0 + self.in_features],
        )
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * 2
    }

    /// Compute L2 norm of each column `||W[:, c]||_2` directly from the $E_8$ panels
    /// (since orthogonal `H_L` preserves column L2 norms exactly!).
    pub fn col_l2_norms(&self) -> Vec<f32> {
        let mut sq = vec![0.0f32; self.in_features];
        let bpg = self.bits.bytes_per_group64();
        let mut buf = [0.0f32; E8_GROUP_SIZE];
        for p in 0..self.num_panels {
            let (pc, ps) = self.panel_slices(p);
            for c in 0..self.in_features {
                let s = ps[c].to_f32();
                if s == 0.0 {
                    continue;
                }
                dequantize_group64(&pc[c * bpg..(c + 1) * bpg], ps[c], self.bits, &mut buf);
                let mut e = 0.0f32;
                for &v in &buf {
                    e += v * v;
                }
                sq[c] += e;
            }
        }
        for v in &mut sq {
            *v = v.sqrt();
        }
        sq
    }
}

impl ContiguousE8WeightStore {
    /// Quantize an FP32 row-major matrix `[num_rows, row_dim]` into Hadamard + $E_8$ storage.
    pub fn from_f32_row_major(
        num_rows: usize,
        row_dim: usize,
        src: &[f32],
        bits: E8Bits,
        hadamard: HadamardMode,
    ) -> Self {
        assert_eq!(src.len(), num_rows * row_dim);
        let right_block = if hadamard.has_right() {
            choose_hadamard_block_size(row_dim, DEFAULT_HADAMARD_BLOCK)
        } else {
            1
        };
        let left_block = if hadamard.has_left() {
            choose_hadamard_block_size(num_rows, DEFAULT_HADAMARD_BLOCK)
        } else {
            1
        };

        let mut work = src.to_vec();
        if right_block > 1 {
            fwht_rows_inplace(&mut work, num_rows, row_dim, right_block);
        }
        if left_block > 1 {
            fwht_cols_inplace(&mut work, num_rows, row_dim, left_block);
        }

        let groups_per_row = row_dim.div_ceil(E8_GROUP_SIZE);
        let bpg = bits.bytes_per_group64();
        let mut codes = vec![0u8; num_rows * groups_per_row * bpg];
        let mut scales = vec![bf16::ZERO; num_rows * groups_per_row];

        let mut grp = [0.0f32; E8_GROUP_SIZE];
        for r in 0..num_rows {
            let row = &work[r * row_dim..(r + 1) * row_dim];
            for g in 0..groups_per_row {
                let c0 = g * E8_GROUP_SIZE;
                let len = (row_dim - c0).min(E8_GROUP_SIZE);
                grp.fill(0.0);
                grp[..len].copy_from_slice(&row[c0..c0 + len]);
                let g_idx = r * groups_per_row + g;
                scales[g_idx] = quantize_group64(
                    &grp,
                    bits,
                    &mut codes[g_idx * bpg..(g_idx + 1) * bpg],
                );
            }
        }

        Self {
            codes,
            scales,
            num_rows,
            row_dim,
            groups_per_row,
            bits,
            hadamard,
            right_block,
            left_block,
        }
    }

    /// Quantize directly from a [`ContiguousBf16WeightStore`].
    pub fn from_bf16_store(
        bf: &ContiguousBf16WeightStore,
        bits: E8Bits,
        hadamard: HadamardMode,
    ) -> Self {
        let flat = bf.to_f32_row_major();
        Self::from_f32_row_major(bf.num_rows(), bf.row_dim(), &flat, bits, hadamard)
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn row_dim(&self) -> usize {
        self.row_dim
    }

    #[inline]
    pub fn bits(&self) -> E8Bits {
        self.bits
    }

    #[inline]
    pub fn hadamard(&self) -> HadamardMode {
        self.hadamard
    }

    #[inline]
    pub fn right_block(&self) -> usize {
        self.right_block
    }

    #[inline]
    pub fn left_block(&self) -> usize {
        self.left_block
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * 2
    }

    #[inline]
    pub fn row_slices(&self, r: usize) -> (&[u8], &[bf16]) {
        debug_assert!(r < self.num_rows);
        let bpg = self.bits.bytes_per_group64();
        let row_bytes = self.groups_per_row * bpg;
        let c0 = r * row_bytes;
        let s0 = r * self.groups_per_row;
        (
            &self.codes[c0..c0 + row_bytes],
            &self.scales[s0..s0 + self.groups_per_row],
        )
    }

    /// Dot product of stored (already-rotated) row `r` with (already right-rotated, if `Right`/`Both`) `x`.
    #[inline]
    pub fn dot_rotated_row(&self, r: usize, x_rot: &[f32]) -> f32 {
        let (rc, rs) = self.row_slices(r);
        e8_row_dot_f32_simd(rc, rs, self.bits, x_rot)
    }

    /// Ultra-fast dot product of stored (already-rotated) row `r` with a pre-transposed [`PreparedE8Input`].
    #[inline]
    pub fn dot_prepared_row(&self, r: usize, prepared: &PreparedE8Input) -> f32 {
        let (rc, rs) = self.row_slices(r);
        e8_row_dot_prepared_simd(rc, rs, self.bits, prepared)
    }

    /// 4-row tiled dot product of consecutive stored rows `r0..r0+4` against a [`PreparedE8Input`].
    #[inline]
    pub fn dot_prepared_4rows(&self, r0: usize, prepared: &PreparedE8Input) -> [f32; 4] {
        self.dot_prepared_4indices([r0, r0 + 1, r0 + 2, r0 + 3], prepared)
    }

    /// 4-row tiled dot product of arbitrary stored rows `rows` against a [`PreparedE8Input`].
    #[inline]
    pub fn dot_prepared_4indices(&self, rows: [usize; 4], prepared: &PreparedE8Input) -> [f32; 4] {
        let (c0, s0) = self.row_slices(rows[0]);
        let (c1, s1) = self.row_slices(rows[1]);
        let (c2, s2) = self.row_slices(rows[2]);
        let (c3, s3) = self.row_slices(rows[3]);
        e8_4rows_dot_prepared_simd([c0, c1, c2, c3], [s0, s1, s2, s3], self.bits, prepared)
    }

    /// Dequantize a single stored (rotated) row `r` into `dst[..row_dim]`.
    pub fn dequantize_rotated_row(&self, r: usize, dst: &mut [f32]) {
        debug_assert!(dst.len() >= self.row_dim);
        let (rc, rs) = self.row_slices(r);
        let bpg = self.bits.bytes_per_group64();
        let mut buf = [0.0f32; E8_GROUP_SIZE];
        for g in 0..self.groups_per_row {
            let c0 = g * E8_GROUP_SIZE;
            let len = (self.row_dim - c0).min(E8_GROUP_SIZE);
            dequantize_group64(&rc[g * bpg..(g + 1) * bpg], rs[g], self.bits, &mut buf);
            dst[c0..c0 + len].copy_from_slice(&buf[..len]);
        }
    }

    /// Reconstruct the full unrotated FP32 matrix `[num_rows, row_dim]` (for testing or BLAS).
    pub fn to_f32_row_major(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.num_rows * self.row_dim];
        for r in 0..self.num_rows {
            self.dequantize_rotated_row(r, &mut out[r * self.row_dim..(r + 1) * self.row_dim]);
        }
        if self.left_block > 1 {
            fwht_cols_inplace(&mut out, self.num_rows, self.row_dim, self.left_block);
        }
        if self.right_block > 1 {
            fwht_rows_inplace(&mut out, self.num_rows, self.row_dim, self.right_block);
        }
        out
    }

    /// Build `[num_panels][row_dim]` $E_8$ column panels for CATS/TEAL sparse AXPY.
    ///
    /// Uses `HadamardMode::Left` on the panel layout so columns remain unmixed for CATS
    /// while each 64-weight column panel enjoys full Hadamard incoherence along the output axis!
    pub fn to_packed_column_panels(&self) -> PackedE8ColumnPanels {
        let full = self.to_f32_row_major();
        let panel_h = if self.hadamard == HadamardMode::None {
            HadamardMode::None
        } else {
            HadamardMode::Left
        };
        PackedE8ColumnPanels::from_f32_row_major(
            self.num_rows,
            self.row_dim,
            &full,
            self.bits,
            panel_h,
        )
    }

    /// Compute column L2 norms `||W[:, c]||_2`.
    pub fn col_l2_norms(&self) -> Vec<f32> {
        let full = self.to_f32_row_major();
        let mut sq = vec![0.0f32; self.row_dim];
        for r in 0..self.num_rows {
            let row = &full[r * self.row_dim..(r + 1) * self.row_dim];
            for (acc, &v) in sq.iter_mut().zip(row.iter()) {
                *acc += v * v;
            }
        }
        for v in &mut sq {
            *v = v.sqrt();
        }
        sq
    }

    /// Serialize to compact binary (`KE81` magic) for fast disk caching.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.codes.len() + self.scales.len() * 2);
        out.extend_from_slice(b"KE81");
        out.push(self.bits as u8);
        out.push(self.hadamard as u8);
        out.extend_from_slice(&(self.right_block as u16).to_le_bytes());
        out.extend_from_slice(&(self.left_block as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&(self.num_rows as u32).to_le_bytes());
        out.extend_from_slice(&(self.row_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.codes.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.codes);
        for &s in &self.scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Deserialize from compact `KE81` binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || &bytes[0..4] != b"KE81" {
            return Err("invalid KE81 header".to_string());
        }
        let bits = E8Bits::from_u8(bytes[4]).ok_or_else(|| format!("invalid E8Bits {}", bytes[4]))?;
        let hadamard = HadamardMode::from_u8(bytes[5])
            .ok_or_else(|| format!("invalid HadamardMode {}", bytes[5]))?;
        let right_block = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let left_block = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let num_rows = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let row_dim = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let codes_len = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
        let groups_per_row = row_dim.div_ceil(E8_GROUP_SIZE);
        let expected_codes = num_rows * groups_per_row * bits.bytes_per_group64();
        let expected_scales = num_rows * groups_per_row;
        if codes_len != expected_codes || bytes.len() != 28 + codes_len + expected_scales * 2 {
            return Err("KE81 payload size mismatch".to_string());
        }
        let codes = bytes[28..28 + codes_len].to_vec();
        let scale_bytes = &bytes[28 + codes_len..];
        let mut scales = Vec::with_capacity(expected_scales);
        for pair in scale_bytes.chunks_exact(2) {
            scales.push(bf16::from_le_bytes([pair[0], pair[1]]));
        }
        Ok(Self {
            codes,
            scales,
            num_rows,
            row_dim,
            groups_per_row,
            bits,
            hadamard,
            right_block,
            left_block,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_fwht_exact_involution_and_orthogonality() {
        for &b in &[2usize, 4, 8, 16, 64, 256] {
            let n = b * 3;
            let orig: Vec<f32> = (0..n).map(|i| ((i * 13 + 7) as f32 * 0.17).sin()).collect();
            let orig_norm: f32 = orig.iter().map(|v| v * v).sum();
            let mut x = orig.clone();
            fwht_block_inplace(&mut x, b);
            let rot_norm: f32 = x.iter().map(|v| v * v).sum();
            assert!(
                approx_eq(orig_norm, rot_norm, 1e-3),
                "b={b}: norm not preserved ({orig_norm} vs {rot_norm})"
            );
            fwht_block_inplace(&mut x, b);
            for i in 0..n {
                assert!(
                    approx_eq(orig[i], x[i], 1e-4),
                    "b={b}, i={i}: H(H(x))={} != {}",
                    x[i],
                    orig[i]
                );
            }
        }
    }

    #[test]
    fn test_e8_3bit_and_2bit_exact_bijection_and_parity() {
        let samples: [[f32; 8]; 4] = [
            [0.1, -2.7, 3.2, -3.4, 1.8, 0.4, -0.9, 2.1],
            [-3.5, 3.5, -2.5, 2.5, -1.5, 1.5, -0.5, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.9, -1.8, 0.7, -0.6, 1.1, -1.2, 0.3, -0.4],
        ];
        for s in &samples {
            let (w3, r3) = encode_e8_3bit_8(s);
            assert!(w3 < (1 << 24));
            let d3 = decode_e8_3bit_8(w3);
            for j in 0..8 {
                assert_eq!(r3[j], d3[j], "3-bit decode mismatch at {j}");
            }
            // Verify exact E8 lattice membership: either all int (even sum) or all half-int (even sum of z)
            let is_half = (d3[0] - d3[0].floor()).abs() > 0.25;
            let z_sum: i32 = d3
                .iter()
                .map(|&v| if is_half { (v - 0.5).round() as i32 } else { v.round() as i32 })
                .sum();
            assert_eq!(z_sum & 1, 0, "3-bit point not in E8: {d3:?}");

            let (w2, r2) = encode_e8_2bit_8(s);
            let d2 = decode_e8_2bit_8(w2);
            for j in 0..8 {
                assert_eq!(r2[j], d2[j], "2-bit decode mismatch at {j}");
            }
            let is_half2 = (d2[0] - d2[0].floor()).abs() > 0.25;
            let z_sum2: i32 = d2
                .iter()
                .map(|&v| if is_half2 { (v - 0.5).round() as i32 } else { v.round() as i32 })
                .sum();
            assert_eq!(z_sum2 & 1, 0, "2-bit point not in E8: {d2:?}");
        }
    }

    #[test]
    fn test_e8_store_dot_panel64_and_roundtrip_all_modes() {
        let m = 128usize;
        let n = 256usize;
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
        };
        let mut mat = vec![0.0f32; m * n];
        for v in &mut mat {
            *v = next();
        }
        // Inject a strong outlier channel to test Hadamard incoherence
        for r in 0..m {
            mat[r * n + 13] *= 6.0;
        }
        let x: Vec<f32> = (0..n).map(|_| next() * 2.0).collect();

        for &bits in &[E8Bits::Bit3, E8Bits::Bit2] {
            for &mode in &[HadamardMode::None, HadamardMode::Right, HadamardMode::Left, HadamardMode::Both] {
                let store = ContiguousE8WeightStore::from_f32_row_major(m, n, &mat, bits, mode);
                // Compression check
                let bf16_bytes = m * n * 2;
                let ratio = bf16_bytes as f32 / store.memory_bytes() as f32;
                if bits == E8Bits::Bit3 {
                    assert!(ratio > 4.5, "expected >4.5x vs BF16, got {ratio:.2}x");
                } else {
                    assert!(ratio > 6.5, "expected >6.5x vs BF16, got {ratio:.2}x");
                }

                // Compare fused SIMD dot path vs reconstructed FP32 matmul
                let recon = store.to_f32_row_major();
                let mut x_rot = x.clone();
                if store.right_block() > 1 {
                    fwht_block_inplace(&mut x_rot, store.right_block());
                }
                let mut y_simd: Vec<f32> = (0..m).map(|r| store.dot_rotated_row(r, &x_rot)).collect();
                if store.left_block() > 1 {
                    fwht_block_inplace(&mut y_simd, store.left_block());
                }
                for r in 0..m {
                    let y_ref: f32 = recon[r * n..(r + 1) * n]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| w * xv)
                        .sum();
                    assert!(
                        approx_eq(y_simd[r], y_ref, 1e-3),
                        "bits={bits:?} mode={mode:?} r={r}: simd={} vs ref={}",
                        y_simd[r],
                        y_ref
                    );
                }

                // Check 4-row tiled prepared dot matches single-row exactly
                let prep = PreparedE8Input::from_rotated(&x_rot);
                for q in 0..(m / 4) {
                    let dots4 = store.dot_prepared_4rows(q * 4, &prep);
                    for j in 0..4 {
                        let single = store.dot_prepared_row(q * 4 + j, &prep);
                        assert!(
                            approx_eq(dots4[j], single, 1e-4),
                            "4rows mismatch bits={bits:?} mode={mode:?} r={}: {} vs {}",
                            q * 4 + j,
                            dots4[j],
                            single
                        );
                    }
                }

                // Check serialization roundtrip
                let ser = store.to_bytes();
                let de = ContiguousE8WeightStore::from_bytes(&ser).unwrap();
                assert_eq!(de.memory_bytes(), store.memory_bytes());
                assert_eq!(de.dot_rotated_row(5, &x_rot), store.dot_rotated_row(5, &x_rot));
            }

            // Check PackedE8ColumnPanels sparse AXPY & sparse input vs reconstructed FP32
            let panels = PackedE8ColumnPanels::from_f32_row_major(m, n, &mat, bits, HadamardMode::Left);
            let active: Vec<usize> = (0..n).step_by(3).collect();
            let vals: Vec<f32> = active.iter().map(|&c| x[c]).collect();
            let mut y_axpy = vec![0.0f32; m];
            let mut y_in = vec![0.0f32; m];
            for p in 0..panels.num_panels() {
                let (pc, ps) = panels.panel_slices(p);
                let mut acc_a = [0.0f32; 64];
                let mut acc_i = [0.0f32; 64];
                e8_panel64_sparse_axpy_simd(pc, ps, bits, &active, &vals, &mut acc_a);
                e8_panel64_sparse_input_simd(pc, ps, bits, &active, &x, &mut acc_i);
                let r0 = p * 64;
                let len = (m - r0).min(64);
                y_axpy[r0..r0 + len].copy_from_slice(&acc_a[..len]);
                y_in[r0..r0 + len].copy_from_slice(&acc_i[..len]);
            }
            if panels.left_block() > 1 {
                fwht_block_inplace(&mut y_axpy, panels.left_block());
                fwht_block_inplace(&mut y_in, panels.left_block());
            }
            for r in 0..m {
                assert!(approx_eq(y_axpy[r], y_in[r], 1e-4));
            }
            // Check relative accuracy vs exact FP32 sparse matvec
            let mut err_sq = 0.0f32;
            let mut ref_sq = 0.0f32;
            for r in 0..m {
                let y_true: f32 = active.iter().map(|&c| mat[r * n + c] * x[c]).sum();
                err_sq += (y_true - y_axpy[r]).powi(2);
                ref_sq += y_true * y_true;
            }
            let rel_err = (err_sq / ref_sq).sqrt();
            let max_err = if bits == E8Bits::Bit3 { 0.22 } else { 0.40 };
            assert!(
                rel_err < max_err,
                "panel64 {bits:?} rel_err too large: {rel_err:.4}"
            );
        }
    }
}
