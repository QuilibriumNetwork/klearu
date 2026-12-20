//! Zero-LUT Extended Binary Golay $\mathcal{G}_{24}$ (`[24, 12, 8]`) and exact
//! Leech Lattice $\Lambda_{24}$ Vector Quantizer + SIMD Inference Store.
//!
//! ## Mathematical Foundation
//!
//! ### 1. Extended Binary Golay Code $\mathcal{G}_{24}$
//!
//! Systematic generator matrix $G = [I_{12} \mid B]$ over $\mathbb{F}_2$, where $B$ is the
//! standard $12 \times 12$ bordered Paley quadratic-non-residue circulant matrix:
//! - Rows $0 \dots 10$: cyclic shifts of $\{0\} \cup \text{QNR}_{11} = \{0, 2, 6, 7, 8, 10\}$
//!   in columns $0 \dots 10$, plus border bit $1$ in column $11$.
//! - Row $11$: $1$ in columns $0 \dots 10$ and $0$ in column $11$.
//!
//! This generates the unique doubly-even self-dual `[24, 12, 8]` code with exact weight
//! enumerator $W(x) = 1 + 759 x^8 + 2576 x^{12} + 759 x^{16} + x^{24}$ and zero-LUT algebraic
//! encoding in 12 branchless XORs (`48 B` of constants in L1).
//!
//! ### 2. Exact Construction-B Leech Lattice $\sqrt{8}\,\Lambda_{24}$
//!
//! A vector $z \in \mathbb{Z}^{24}$ belongs to $\sqrt{8}\,\Lambda_{24}$ if and only if there
//! exists $m \in \{0, 1\}$ such that:
//! 1. $z_i \equiv m \pmod 2$ for all $i \in \{0, \dots, 23\}$ (uniform coordinate parity),
//! 2. $c_i = \left(\frac{z_i - m}{2}\right) \bmod 2$ forms a Golay codeword $c \in \mathcal{G}_{24}$,
//! 3. $\sum_{i=0}^{23} z_i \equiv 4m \pmod 8$.
//!
//! ### 3. Zero-LUT Bijective Bit-Packing (`LEECH_GROUP_SIZE = 96`, 4 × 24 weights)
//!
//! Because every $c \in \mathcal{G}_{24}$ has Hamming weight divisible by $4$ ($2|c| \equiv 0 \pmod 8$),
//! writing $z_i = 8 k_i + 4 h_i + 2 c_i - \text{base} + m$ reduces the Construction-B sum condition
//! identically to $\bigoplus_{i=0}^{23} h_i = m$. Storing only $h_0 \dots h_{22}$ frees 1 bit for the
//! coset parity $m$:
//!
//! - **`LeechBits::Bit1_5`** (`36` bits per 24 weights = `1.50 bpw` payload; `18 B + 2 B bf16 scale = 20 B`
//!   per 96-weight group = **`1.667 bpw`**, **`9.60×` smaller than BF16**):
//!   - Bits `0..12`: `msg12` ($c = \text{golay\_encode}(\text{msg12}) \in \mathcal{G}_{24}$).
//!   - Bits `12..35`: $h_0 \dots h_{22}$ ($h_{23} = m \oplus \bigoplus_{i=0}^{22} h_i$).
//!   - Bit `35`: coset $m \in \{0, 1\}$.
//!   - Coordinates: $z_i = 4 h_i + 2 c_i - 4 + m \in \sqrt{8}\,\Lambda_{24} \cap [-4, 3]^{24}$.
//!   - Exact $2^{36}$-point bijection with zero wasted bit patterns.
//!
//! - **`LeechBits::Bit2_5`** (`60` bits per 24 weights = `2.50 bpw` payload; `30 B + 2 B bf16 scale = 32 B`
//!   per 96-weight group = **`2.667 bpw`**, **`6.00×` smaller than BF16**):
//!   - Bits `0..36`: identical (`msg12`, $h_0 \dots h_{22}$, $m$).
//!   - Bits `36..60`: $k_0 \dots k_{23} \in \{0, 1\}$.
//!   - Coordinates: $z_i = 8 k_i + 4 h_i + 2 c_i - 8 + m \in \sqrt{8}\,\Lambda_{24} \cap [-8, 7]^{24}$.
//!   - Exact $2^{60}$-point bijection with zero wasted bit patterns.

use half::bf16;
use serde::{Deserialize, Serialize};

use crate::bf16::ContiguousBf16WeightStore;
use crate::e8::{
    choose_hadamard_block_size, fwht_block_inplace, fwht_cols_inplace, fwht_rows_inplace,
    HadamardMode, DEFAULT_HADAMARD_BLOCK,
};

/// Dimension of the Leech lattice $\Lambda_{24}$.
pub const LEECH_DIM: usize = 24;

/// Number of weights per quantization group (`4` Leech blocks of `24` weights).
///
/// Ensures exact byte alignment with zero padding bits:
/// - `Bit1_5`: `4 × 36 = 144 bits = 18 bytes` codes + `2 B` bf16 scale = `20 B` (`1.667 bpw`, `9.60×` vs BF16).
/// - `Bit2_5`: `4 × 60 = 240 bits = 30 bytes` codes + `2 B` bf16 scale = `32 B` (`2.667 bpw`, `6.00×` vs BF16).
pub const LEECH_GROUP_SIZE: usize = 96;

/// Target bit-width for zero-LUT bijective $\Lambda_{24}$ Leech lattice quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum LeechBits {
    /// 1.50 bpw codebook (`36` bits per 24 weights) + 1 `bf16` scale per 96 weights (`1.667 bpw`, `9.60×` vs BF16).
    Bit1_5 = 15,
    /// 2.50 bpw codebook (`60` bits per 24 weights) + 1 `bf16` scale per 96 weights (`2.667 bpw`, `6.00×` vs BF16).
    Bit2_5 = 25,
}

impl LeechBits {
    /// Codebook bits per 24-weight Leech block.
    #[inline]
    pub const fn bits_per_block24(self) -> usize {
        match self {
            LeechBits::Bit1_5 => 36,
            LeechBits::Bit2_5 => 60,
        }
    }

    /// Bytes of packed $\Lambda_{24}$ codes per 96-weight group (excluding the 2-byte `bf16` group scale).
    #[inline]
    pub const fn bytes_per_group96(self) -> usize {
        match self {
            LeechBits::Bit1_5 => 18, // 4 × 36 bits = 144 bits = 18 bytes
            LeechBits::Bit2_5 => 30, // 4 × 60 bits = 240 bits = 30 bytes
        }
    }

    /// Effective bits per weight including the `bf16` group scale per 96 weights.
    #[inline]
    pub const fn effective_bpw(self) -> f32 {
        match self {
            LeechBits::Bit1_5 => (20.0 * 8.0) / 96.0, // 1.666_666_6 bpw (9.60x vs BF16)
            LeechBits::Bit2_5 => (32.0 * 8.0) / 96.0, // 2.666_666_7 bpw (6.00x vs BF16)
        }
    }

    /// Decode from serialized `u8` tag.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            15 => Some(LeechBits::Bit1_5),
            25 => Some(LeechBits::Bit2_5),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Extended Binary Golay Code G_24 ([24, 12, 8]) — Zero-LUT Algebraic Codec
// ---------------------------------------------------------------------------

/// Build the 12 rows of the parity submatrix $B$ in $G = [I_{12} \mid B]$.
///
/// Rows $0 \dots 10$: cyclic shifts of $\{0\} \cup \text{QNR}_{11} = \{0, 2, 6, 7, 8, 10\}$
/// in bits `0..11` plus border bit `1` at bit `11`.
/// Row `11`: bits `0..11` all `1`, bit `11` = `0`.
const fn build_golay_b_rows() -> [u16; 12] {
    let qnr0: [usize; 6] = [0, 2, 6, 7, 8, 10];
    let mut rows = [0u16; 12];
    let mut r = 0usize;
    while r < 11 {
        let mut mask = 1u16 << 11;
        let mut idx = 0usize;
        while idx < 6 {
            let col = (r + qnr0[idx]) % 11;
            mask |= 1u16 << col;
            idx += 1;
        }
        rows[r] = mask;
        r += 1;
    }
    rows[11] = 0x7FF;
    rows
}

/// 12-bit parity rows of the systematic $\mathcal{G}_{24}$ generator matrix $G = [I_{12} \mid B]$.
pub const GOLAY_B_ROWS: [u16; 12] = build_golay_b_rows();

const fn build_golay_g_rows() -> [u32; 12] {
    let mut g = [0u32; 12];
    let mut i = 0usize;
    while i < 12 {
        g[i] = (1u32 << i) | ((GOLAY_B_ROWS[i] as u32) << 12);
        i += 1;
    }
    g
}

/// Full 24-bit generator rows of $\mathcal{G}_{24}$ (`48 B` in L1, zero LUT).
pub const GOLAY_G_ROWS: [u32; 12] = build_golay_g_rows();

/// Zero-LUT branchless algebraic encoding of a 12-bit message into its exact 24-bit
/// Extended Binary Golay $\mathcal{G}_{24}$ codeword.
///
/// Uses bits `0..12` as the systematic information bits and bits `12..24` as the
/// 12 parity bits computed via 12 branchless mask-XORs over [`GOLAY_B_ROWS`].
#[inline(always)]
pub const fn golay_encode(msg12: u16) -> u32 {
    let m = (msg12 as u32) & 0xFFF;
    // Tree-structured XOR hides ALU dependency latency (depth 4 vs 12)
    let p0 = ((m & 1).wrapping_neg() & (GOLAY_B_ROWS[0] as u32))
        ^ (((m >> 1) & 1).wrapping_neg() & (GOLAY_B_ROWS[1] as u32))
        ^ (((m >> 2) & 1).wrapping_neg() & (GOLAY_B_ROWS[2] as u32));
    let p1 = (((m >> 3) & 1).wrapping_neg() & (GOLAY_B_ROWS[3] as u32))
        ^ (((m >> 4) & 1).wrapping_neg() & (GOLAY_B_ROWS[4] as u32))
        ^ (((m >> 5) & 1).wrapping_neg() & (GOLAY_B_ROWS[5] as u32));
    let p2 = (((m >> 6) & 1).wrapping_neg() & (GOLAY_B_ROWS[6] as u32))
        ^ (((m >> 7) & 1).wrapping_neg() & (GOLAY_B_ROWS[7] as u32))
        ^ (((m >> 8) & 1).wrapping_neg() & (GOLAY_B_ROWS[8] as u32));
    let p3 = (((m >> 9) & 1).wrapping_neg() & (GOLAY_B_ROWS[9] as u32))
        ^ (((m >> 10) & 1).wrapping_neg() & (GOLAY_B_ROWS[10] as u32))
        ^ (((m >> 11) & 1).wrapping_neg() & (GOLAY_B_ROWS[11] as u32));
    m | (((p0 ^ p1) ^ (p2 ^ p3)) << 12)
}

/// Exact zero-LUT membership check for the Extended Binary Golay code $\mathcal{G}_{24}$.
#[inline(always)]
pub const fn is_golay24(cw: u32) -> bool {
    cw < (1u32 << 24) && golay_encode((cw & 0xFFF) as u16) == cw
}

/// Verify all 3 Construction-B axioms for membership in $\sqrt{8}\,\Lambda_{24}$:
/// 1. Uniform parity $m \in \{0, 1\}$ across all 24 coordinates ($z_i \equiv m \pmod 2$),
/// 2. $c_i = ((z_i - m) / 2) \bmod 2$ forms a valid codeword $c \in \mathcal{G}_{24}$,
/// 3. $\sum_{i=0}^{23} z_i \equiv 4m \pmod 8$.
pub fn is_valid_leech24(z: &[i32; 24]) -> bool {
    let m = z[0].rem_euclid(2);
    let mut cw = 0u32;
    let mut sum = 0i64;
    for (i, &zi) in z.iter().enumerate() {
        if zi.rem_euclid(2) != m {
            return false;
        }
        let half = (zi - m) >> 1;
        let ci = (half & 1) as u32;
        cw |= ci << i;
        sum += zi as i64;
    }
    if !is_golay24(cw) {
        return false;
    }
    sum.rem_euclid(8) == (4 * m) as i64
}

// ---------------------------------------------------------------------------
// Zero-LUT Bijective Leech Lattice Decoders & Group Byte Packers
// ---------------------------------------------------------------------------

/// Unpack a 36-bit `Bit1_5` word into `(cw24, h24, coset_m)` with zero LUT.
#[inline(always)]
const fn unpack_leech_1_5_planes(w36: u64) -> (u32, u32, u32) {
    let msg12 = (w36 & 0xFFF) as u16;
    let cw24 = golay_encode(msg12);
    let h_lo = ((w36 >> 12) & 0x7F_FFFF) as u32;
    let m = ((w36 >> 35) & 1) as u32;
    let h23 = (h_lo.count_ones() ^ m) & 1;
    let h24 = h_lo | (h23 << 23);
    (cw24, h24, m)
}

/// Unpack a 60-bit `Bit2_5` word into `(cw24, h24, k24, coset_m)` with zero LUT.
#[inline(always)]
const fn unpack_leech_2_5_planes(w60: u64) -> (u32, u32, u32, u32) {
    let (cw24, h24, m) = unpack_leech_1_5_planes(w60);
    let k24 = ((w60 >> 36) & 0xFF_FFFF) as u32;
    (cw24, h24, k24, m)
}

/// Zero-LUT branchless decode of a 36-bit `Bit1_5` word to its exact integer
/// $\sqrt{8}\,\Lambda_{24} \cap [-4, 3]^{24}$ lattice coordinates.
#[inline(always)]
pub fn decode_leech_1_5_24_i32(w36: u64) -> [i32; 24] {
    let (cw, h, m) = unpack_leech_1_5_planes(w36);
    let off = -4 + m as i32;
    let mut out = [0i32; 24];
    for i in 0..24 {
        let ci = ((cw >> i) & 1) as i32;
        let hi = ((h >> i) & 1) as i32;
        out[i] = off + (ci << 1) + (hi << 2);
    }
    out
}

/// Zero-LUT branchless decode of a 36-bit `Bit1_5` word to its exact 24 unscaled
/// $\sqrt{8}\,\Lambda_{24}$ coordinates as `f32`.
#[inline(always)]
pub fn decode_leech_1_5_24(w36: u64) -> [f32; 24] {
    let zi = decode_leech_1_5_24_i32(w36);
    let mut out = [0.0f32; 24];
    for i in 0..24 {
        out[i] = zi[i] as f32;
    }
    out
}

/// Zero-LUT branchless decode of a 60-bit `Bit2_5` word to its exact integer
/// $\sqrt{8}\,\Lambda_{24} \cap [-8, 7]^{24}$ lattice coordinates.
#[inline(always)]
pub fn decode_leech_2_5_24_i32(w60: u64) -> [i32; 24] {
    let (cw, h, k, m) = unpack_leech_2_5_planes(w60);
    let off = -8 + m as i32;
    let mut out = [0i32; 24];
    for i in 0..24 {
        let ci = ((cw >> i) & 1) as i32;
        let hi = ((h >> i) & 1) as i32;
        let ki = ((k >> i) & 1) as i32;
        out[i] = off + (ci << 1) + (hi << 2) + (ki << 3);
    }
    out
}

/// Zero-LUT branchless decode of a 60-bit `Bit2_5` word to its exact 24 unscaled
/// $\sqrt{8}\,\Lambda_{24}$ coordinates as `f32`.
#[inline(always)]
pub fn decode_leech_2_5_24(w60: u64) -> [f32; 24] {
    let zi = decode_leech_2_5_24_i32(w60);
    let mut out = [0.0f32; 24];
    for i in 0..24 {
        out[i] = zi[i] as f32;
    }
    out
}

/// Decode a packed Leech block word (`36` bits for `Bit1_5`, `60` bits for `Bit2_5`).
#[inline(always)]
pub fn decode_leech_24(w: u64, bits: LeechBits) -> [f32; 24] {
    match bits {
        LeechBits::Bit1_5 => decode_leech_1_5_24(w),
        LeechBits::Bit2_5 => decode_leech_2_5_24(w),
    }
}

/// Pack two 36-bit `Bit1_5` words into exactly 9 bytes (`72` bits).
#[inline(always)]
fn pack_pair_36(a: u64, b: u64, dst: &mut [u8]) {
    debug_assert!(a < (1u64 << 36) && b < (1u64 << 36));
    debug_assert_eq!(dst.len(), 9);
    let lo64 = a | (b << 36);
    dst[0..8].copy_from_slice(&lo64.to_le_bytes());
    dst[8] = (b >> 28) as u8;
}

/// Unpack two 36-bit `Bit1_5` words from exactly 9 bytes (`72` bits).
#[inline(always)]
fn unpack_pair_36(src: &[u8]) -> (u64, u64) {
    debug_assert_eq!(src.len(), 9);
    let lo64 = u64::from_le_bytes([
        src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
    ]);
    let a = lo64 & 0xF_FFFF_FFFF;
    let b = (lo64 >> 36) | ((src[8] as u64) << 28);
    (a, b)
}

/// Pack two 60-bit `Bit2_5` words into exactly 15 bytes (`120` bits).
#[inline(always)]
fn pack_pair_60(a: u64, b: u64, dst: &mut [u8]) {
    debug_assert!(a < (1u64 << 60) && b < (1u64 << 60));
    debug_assert_eq!(dst.len(), 15);
    let lo64 = a | (b << 60);
    let hi56 = (b >> 4).to_le_bytes();
    dst[0..8].copy_from_slice(&lo64.to_le_bytes());
    dst[8..15].copy_from_slice(&hi56[0..7]);
}

/// Unpack two 60-bit `Bit2_5` words from exactly 15 bytes (`120` bits).
#[inline(always)]
fn unpack_pair_60(src: &[u8]) -> (u64, u64) {
    debug_assert_eq!(src.len(), 15);
    let lo64 = u64::from_le_bytes([
        src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
    ]);
    let hi64 = u64::from_le_bytes([
        src[7], src[8], src[9], src[10], src[11], src[12], src[13], src[14],
    ]);
    let a = lo64 & 0x0FFF_FFFF_FFFF_FFFF;
    let b = hi64 >> 4;
    (a, b)
}

// ---------------------------------------------------------------------------
// Exact Globally-Optimal Soft-Decision ML Quantizer onto Bounded Lambda_24
// ---------------------------------------------------------------------------

/// Find the **100% globally optimal Maximum-Likelihood (ML)** lattice point in bounded
/// $\sqrt{8}\,\Lambda_{24}$ (`[-4, 3]^{24}` for `Bit1_5`, `[-8, 7]^{24}` for `Bit2_5`)
/// minimizing $\sum_{i=0}^{23} (x_i - z_i)^2$, and pack it bijectively into `36` or `60` bits.
///
/// ## Algorithm (Zero 4096-Entry LUT)
///
/// For each coset $m \in \{0, 1\}$:
/// 1. Per coordinate $i$ and Golay bit $c_i \in \{0, 1\}$, compute the exact minimum error
///    over $h_i \in \{0, 1\}$ (and unconstrained $k_i \in \{0, 1\}$ for `Bit2_5`), recording
///    `pref_h[i][c_i]`, `base_err[i][c_i]`, and non-negative `flip_cost[i][c_i]`.
/// 2. Group the 24 coordinates into 3 bytes (`0..8`, `8..16`, `16..24`) and build three
///    `256`-entry L1 tables `(err_sum, min_flip, parity_h)` in `3 × 255` steps.
/// 3. Traverse all $4096$ codewords of $\mathcal{G}_{24}$ in 12-bit reflected Gray-code order
///    (flipping one generator row of [`GOLAY_G_ROWS`] per step, zero static codeword table):
///    scoring each codeword takes 3 table lookups + 2 additions, with exact
///    $\bigoplus h_i = m$ parity repair whenever `base < best_err`.
///
/// Returns `(packed_word, reconstructed_unscaled_24)`.
pub fn encode_leech_24(x: &[f32; 24], bits: LeechBits) -> (u64, [f32; 24]) {
    let mut xs = [0.0f32; 24];
    for i in 0..24 {
        xs[i] = if x[i].is_finite() {
            x[i].clamp(-1e15, 1e15)
        } else {
            0.0
        };
    }

    let mut best_m = 0u8;
    let mut best_cw = 0u32;
    let mut best_err = f32::INFINITY;
    let mut saved_pref_h = [[[0u8; 2]; 24]; 2];
    let mut saved_flip = [[[0.0f32; 2]; 24]; 2];

    let mut err_t = [[0.0f32; 256]; 3];
    let mut flip_t = [[f32::INFINITY; 256]; 3];
    let mut par_t = [[0u8; 256]; 3];

    for m in 0u8..2 {
        let mut base_err = [[0.0f32; 2]; 24];
        let mut flip_cost = [[0.0f32; 2]; 24];
        let mut pref_h = [[0u8; 2]; 24];
        let mut hard_msg12 = 0u16;

        for i in 0..24 {
            let xi = xs[i];
            for c in 0..2 {
                let (e0, e1) = match bits {
                    LeechBits::Bit1_5 => {
                        let z0 = (2 * c as i32 - 4 + m as i32) as f32;
                        let z1 = z0 + 4.0;
                        let d0 = xi - z0;
                        let d1 = xi - z1;
                        (d0 * d0, d1 * d1)
                    }
                    LeechBits::Bit2_5 => {
                        let z00 = (2 * c as i32 - 8 + m as i32) as f32;
                        let z01 = z00 + 8.0;
                        let z10 = z00 + 4.0;
                        let z11 = z10 + 8.0;
                        let d00 = xi - z00;
                        let d01 = xi - z01;
                        let d10 = xi - z10;
                        let d11 = xi - z11;
                        let e0 = (d00 * d00).min(d01 * d01);
                        let e1 = (d10 * d10).min(d11 * d11);
                        (e0, e1)
                    }
                };
                if e0 <= e1 {
                    pref_h[i][c] = 0;
                    base_err[i][c] = e0;
                    flip_cost[i][c] = e1 - e0;
                } else {
                    pref_h[i][c] = 1;
                    base_err[i][c] = e1;
                    flip_cost[i][c] = e0 - e1;
                }
            }
            if i < 12 && base_err[i][1] < base_err[i][0] {
                hard_msg12 |= 1u16 << i;
            }
        }
        saved_pref_h[m as usize] = pref_h;
        saved_flip[m as usize] = flip_cost;

        // Build 3 byte-level DP tables (255 steps per byte)
        for byte in 0..3 {
            let err = &mut err_t[byte];
            let flip = &mut flip_t[byte];
            let par = &mut par_t[byte];
            err[0] = 0.0;
            flip[0] = f32::INFINITY;
            par[0] = 0;
            for bit in 0..8 {
                let i = byte * 8 + bit;
                let half = 1usize << bit;
                let be0 = base_err[i][0];
                let be1 = base_err[i][1];
                let fc0 = flip_cost[i][0];
                let fc1 = flip_cost[i][1];
                let ph0 = pref_h[i][0];
                let ph1 = pref_h[i][1];
                for s in 0..half {
                    let e_prev = err[s];
                    let f_prev = flip[s];
                    let p_prev = par[s];
                    err[s | half] = e_prev + be1;
                    flip[s | half] = f_prev.min(fc1);
                    par[s | half] = p_prev ^ ph1;
                    err[s] = e_prev + be0;
                    flip[s] = f_prev.min(fc0);
                    par[s] = p_prev ^ ph0;
                }
            }
        }

        let err0 = &err_t[0];
        let err1 = &err_t[1];
        let err2 = &err_t[2];
        let flip0 = &flip_t[0];
        let flip1 = &flip_t[1];
        let flip2 = &flip_t[2];
        let par0 = &par_t[0];
        let par1 = &par_t[1];
        let par2 = &par_t[2];

        macro_rules! eval_cw {
            ($c:expr) => {{
                let c = $c;
                let b0 = (c & 0xFF) as usize;
                let b1 = ((c >> 8) & 0xFF) as usize;
                let b2 = ((c >> 16) & 0xFF) as usize;
                let base = err0[b0] + err1[b1] + err2[b2];
                if base < best_err {
                    let par = par0[b0] ^ par1[b1] ^ par2[b2];
                    let total = if par == m {
                        base
                    } else {
                        base + flip0[b0].min(flip1[b1]).min(flip2[b2])
                    };
                    if total < best_err {
                        best_err = total;
                        best_cw = c;
                        best_m = m;
                    }
                }
            }};
        }

        // Seed tight upper bound immediately using the systematic hard-decision codeword
        eval_cw!(golay_encode(hard_msg12));

        // Exhaustive 4096-codeword reflected Gray-code traversal (zero 4096-entry LUT)
        let g0 = GOLAY_G_ROWS[0];
        let g1 = GOLAY_G_ROWS[1];
        let mut cw = 0u32;
        for k in 0..1024usize {
            eval_cw!(cw);
            cw ^= g0;
            eval_cw!(cw);
            cw ^= g1;
            eval_cw!(cw);
            cw ^= g0;
            eval_cw!(cw);
            if k < 1023 {
                cw ^= GOLAY_G_ROWS[(k + 1).trailing_zeros() as usize + 2];
            }
        }
    }

    // Reconstruct optimal h[0..24] with exact parity sum(h) == best_m (mod 2)
    let m_i32 = best_m as i32;
    let pref_h = &saved_pref_h[best_m as usize];
    let flip = &saved_flip[best_m as usize];

    let mut h = [0u8; 24];
    let mut par = 0u8;
    let mut best_flip_i = 0usize;
    let mut best_flip_cost = f32::INFINITY;
    for i in 0..24 {
        let ci = ((best_cw >> i) & 1) as usize;
        h[i] = pref_h[i][ci];
        par ^= h[i];
        let fc = flip[i][ci];
        if fc < best_flip_cost {
            best_flip_cost = fc;
            best_flip_i = i;
        }
    }
    if par != best_m {
        h[best_flip_i] ^= 1;
    }

    let mut h_lo = 0u64;
    for i in 0..23 {
        h_lo |= (h[i] as u64) << i;
    }
    let mut packed = ((best_cw & 0xFFF) as u64) | (h_lo << 12) | ((best_m as u64) << 35);
    let mut recon = [0.0f32; 24];

    match bits {
        LeechBits::Bit1_5 => {
            for i in 0..24 {
                let ci = ((best_cw >> i) & 1) as i32;
                recon[i] = (4 * h[i] as i32 + 2 * ci - 4 + m_i32) as f32;
            }
        }
        LeechBits::Bit2_5 => {
            let mut k_bits = 0u64;
            for i in 0..24 {
                let ci = ((best_cw >> i) & 1) as i32;
                let z0 = (4 * h[i] as i32 + 2 * ci - 8 + m_i32) as f32;
                let z1 = z0 + 8.0;
                let d0 = xs[i] - z0;
                let d1 = xs[i] - z1;
                let ki = if d1 * d1 < d0 * d0 { 1u64 } else { 0u64 };
                k_bits |= ki << i;
                recon[i] = if ki == 1 { z1 } else { z0 };
            }
            packed |= k_bits << 36;
        }
    }

    (packed, recon)
}

/// Quantize a single 96-weight group (4 Leech blocks of 24 weights) into packed
/// $\Lambda_{24}$ bytes + optimal least-squares `bf16` group scale.
pub fn quantize_group96(src: &[f32; LEECH_GROUP_SIZE], bits: LeechBits, dst_codes: &mut [u8]) -> bf16 {
    debug_assert_eq!(dst_codes.len(), bits.bytes_per_group96());
    let mut sum_sq = 0.0f32;
    for &v in src.iter() {
        sum_sq += v * v;
    }
    let rms = (sum_sq / (LEECH_GROUP_SIZE as f32)).sqrt();
    if rms < 1e-10 {
        dst_codes.fill(0);
        return bf16::ZERO;
    }

    // Empirically optimal target RMS on Gaussian N(0, 1) weights for bounded sqrt(8)*Lambda_24:
    // - Bit1_5 ([-4, 3]^24): target_rms = 2.25 -> 7.72 dB SQNR (beats 1.585b ternary Lloyd-Max!)
    // - Bit2_5 ([-8, 7]^24): target_rms = 3.70 -> 12.92 dB SQNR (+1.0 dB lattice gain over scalar!)
    let target_rms = match bits {
        LeechBits::Bit1_5 => 2.25f32,
        LeechBits::Bit2_5 => 3.70f32,
    };
    let inv_scale = target_rms / rms;

    let mut words = [0u64; 4];
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for b in 0..4 {
        let mut x = [0.0f32; 24];
        let base = b * 24;
        for j in 0..24 {
            x[j] = src[base + j] * inv_scale;
        }
        let (w, recon) = encode_leech_24(&x, bits);
        words[b] = w;
        for j in 0..24 {
            num += src[base + j] * recon[j];
            den += recon[j] * recon[j];
        }
    }

    match bits {
        LeechBits::Bit1_5 => {
            pack_pair_36(words[0], words[1], &mut dst_codes[0..9]);
            pack_pair_36(words[2], words[3], &mut dst_codes[9..18]);
        }
        LeechBits::Bit2_5 => {
            pack_pair_60(words[0], words[1], &mut dst_codes[0..15]);
            pack_pair_60(words[2], words[3], &mut dst_codes[15..30]);
        }
    }

    let opt_scale = if den > 1e-10 { num / den } else { 0.0 };
    bf16::from_f32(opt_scale)
}

/// Dequantize a single 96-weight $\Lambda_{24}$ group back into `dst`.
#[inline]
pub fn dequantize_group96(
    codes: &[u8],
    scale: bf16,
    bits: LeechBits,
    dst: &mut [f32; LEECH_GROUP_SIZE],
) {
    debug_assert_eq!(codes.len(), bits.bytes_per_group96());
    let s = scale.to_f32();
    if s == 0.0 {
        dst.fill(0.0);
        return;
    }
    match bits {
        LeechBits::Bit1_5 => {
            let (w0, w1) = unpack_pair_36(&codes[0..9]);
            let (w2, w3) = unpack_pair_36(&codes[9..18]);
            for (b, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                let v = decode_leech_1_5_24(w);
                let base = b * 24;
                for j in 0..24 {
                    dst[base + j] = v[j] * s;
                }
            }
        }
        LeechBits::Bit2_5 => {
            let (w0, w1) = unpack_pair_60(&codes[0..15]);
            let (w2, w3) = unpack_pair_60(&codes[15..30]);
            for (b, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                let v = decode_leech_2_5_24(w);
                let base = b * 24;
                for j in 0..24 {
                    dst[base + j] = v[j] * s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Zero-LUT SIMD Leech Lattice Dot Product (AArch64 NEON + Scalar Fallback)
// ---------------------------------------------------------------------------

/// Scalar reference dot product for `full_groups` complete 96-weight Leech groups.
#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn leech_row_dot_scalar(
    codes: &[u8],
    scales: &[bf16],
    bits: LeechBits,
    x: &[f32],
    full_groups: usize,
) -> f32 {
    let bpg = bits.bytes_per_group96();
    let mut total = 0.0f32;
    for g in 0..full_groups {
        let s = scales[g].to_f32();
        if s == 0.0 {
            continue;
        }
        let gc = &codes[g * bpg..(g + 1) * bpg];
        let gx = &x[g * LEECH_GROUP_SIZE..(g + 1) * LEECH_GROUP_SIZE];
        let mut gdot = 0.0f32;
        match bits {
            LeechBits::Bit1_5 => {
                let (w0, w1) = unpack_pair_36(&gc[0..9]);
                let (w2, w3) = unpack_pair_36(&gc[9..18]);
                for (b, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                    let v = decode_leech_1_5_24(w);
                    let bx = &gx[b * 24..(b + 1) * 24];
                    for j in 0..24 {
                        gdot += v[j] * bx[j];
                    }
                }
            }
            LeechBits::Bit2_5 => {
                let (w0, w1) = unpack_pair_60(&gc[0..15]);
                let (w2, w3) = unpack_pair_60(&gc[15..30]);
                for (b, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                    let v = decode_leech_2_5_24(w);
                    let bx = &gx[b * 24..(b + 1) * 24];
                    for j in 0..24 {
                        gdot += v[j] * bx[j];
                    }
                }
            }
        }
        total += s * gdot;
    }
    total
}

/// Fused AArch64 NEON dot product over `full_groups` complete 96-weight Leech groups.
///
/// Decomposes $z_j = 8 k_j + 4 h_j + 2 c_j + \text{off}_b$ into bit-plane masked
/// vector sums across all 4 blocks of a 96-weight group using `vtstq_u32` + `vandq_u32` +
/// `vaddq_f32` and a single fused `vfmaq_f32` scaling per group. Zero LUTs, zero heap
/// allocations, zero integer-to-float conversions, and only one horizontal `vaddvq_f32`
/// reduction per row.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn leech_row_dot_neon(
    codes: &[u8],
    scales: &[bf16],
    bits: LeechBits,
    x: &[f32],
    full_groups: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let cp = codes.as_ptr();
    let xp = x.as_ptr();

    let m0 = vld1q_u32([1u32 << 0, 1 << 1, 1 << 2, 1 << 3].as_ptr());
    let m1 = vld1q_u32([1u32 << 4, 1 << 5, 1 << 6, 1 << 7].as_ptr());
    let m2 = vld1q_u32([1u32 << 8, 1 << 9, 1 << 10, 1 << 11].as_ptr());
    let m3 = vld1q_u32([1u32 << 12, 1 << 13, 1 << 14, 1 << 15].as_ptr());
    let m4 = vld1q_u32([1u32 << 16, 1 << 17, 1 << 18, 1 << 19].as_ptr());
    let m5 = vld1q_u32([1u32 << 20, 1 << 21, 1 << 22, 1 << 23].as_ptr());

    let vtwo = vdupq_n_f32(2.0);
    let vfour = vdupq_n_f32(4.0);
    let mut vtotal = vdupq_n_f32(0.0);

    match bits {
        LeechBits::Bit1_5 => {
            macro_rules! accum_block_1_5 {
                ($w36:expr, $bxp:expr, $acc_off:ident, $acc_c:ident, $acc_h:ident) => {{
                    let (cw, h, m) = unpack_leech_1_5_planes($w36);
                    let vcw = vdupq_n_u32(cw);
                    let vh = vdupq_n_u32(h);
                    let off = vdupq_n_f32(-4.0 + m as f32);

                    let x0 = vld1q_f32($bxp);
                    let x1 = vld1q_f32($bxp.add(4));
                    let x2 = vld1q_f32($bxp.add(8));
                    let x3 = vld1q_f32($bxp.add(12));
                    let x4 = vld1q_f32($bxp.add(16));
                    let x5 = vld1q_f32($bxp.add(20));

                    let bx = vaddq_f32(
                        vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)),
                        vaddq_f32(x4, x5),
                    );
                    $acc_off = vfmaq_f32($acc_off, off, bx);

                    macro_rules! lane_ch {
                        ($vx:expr, $vm:expr) => {{
                            let xu = vreinterpretq_u32_f32($vx);
                            let mc = vtstq_u32(vcw, $vm);
                            let mh = vtstq_u32(vh, $vm);
                            $acc_c = vaddq_f32($acc_c, vreinterpretq_f32_u32(vandq_u32(xu, mc)));
                            $acc_h = vaddq_f32($acc_h, vreinterpretq_f32_u32(vandq_u32(xu, mh)));
                        }};
                    }
                    lane_ch!(x0, m0);
                    lane_ch!(x1, m1);
                    lane_ch!(x2, m2);
                    lane_ch!(x3, m3);
                    lane_ch!(x4, m4);
                    lane_ch!(x5, m5);
                }};
            }

            for g in 0..full_groups {
                let s = scales.get_unchecked(g).to_f32();
                if s == 0.0 {
                    continue;
                }
                let gc = cp.add(g * 18);
                let gx = xp.add(g * LEECH_GROUP_SIZE);

                let lo0 = (gc as *const u64).read_unaligned().to_le();
                let w0 = lo0 & 0xF_FFFF_FFFF;
                let w1 = (lo0 >> 36) | ((*gc.add(8) as u64) << 28);

                let lo1 = (gc.add(9) as *const u64).read_unaligned().to_le();
                let w2 = lo1 & 0xF_FFFF_FFFF;
                let w3 = (lo1 >> 36) | ((*gc.add(17) as u64) << 28);

                let mut acc_off = vdupq_n_f32(0.0);
                let mut acc_c = vdupq_n_f32(0.0);
                let mut acc_h = vdupq_n_f32(0.0);

                accum_block_1_5!(w0, gx, acc_off, acc_c, acc_h);
                accum_block_1_5!(w1, gx.add(24), acc_off, acc_c, acc_h);
                accum_block_1_5!(w2, gx.add(48), acc_off, acc_c, acc_h);
                accum_block_1_5!(w3, gx.add(72), acc_off, acc_c, acc_h);

                let gdot = vfmaq_f32(vfmaq_f32(acc_off, vtwo, acc_c), vfour, acc_h);
                vtotal = vfmaq_f32(vtotal, vdupq_n_f32(s), gdot);
            }
        }
        LeechBits::Bit2_5 => {
            let veight = vdupq_n_f32(8.0);
            macro_rules! accum_block_2_5 {
                ($w60:expr, $bxp:expr, $acc_off:ident, $acc_c:ident, $acc_h:ident, $acc_k:ident) => {{
                    let (cw, h, k, m) = unpack_leech_2_5_planes($w60);
                    let vcw = vdupq_n_u32(cw);
                    let vh = vdupq_n_u32(h);
                    let vk = vdupq_n_u32(k);
                    let off = vdupq_n_f32(-8.0 + m as f32);

                    let x0 = vld1q_f32($bxp);
                    let x1 = vld1q_f32($bxp.add(4));
                    let x2 = vld1q_f32($bxp.add(8));
                    let x3 = vld1q_f32($bxp.add(12));
                    let x4 = vld1q_f32($bxp.add(16));
                    let x5 = vld1q_f32($bxp.add(20));

                    let bx = vaddq_f32(
                        vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)),
                        vaddq_f32(x4, x5),
                    );
                    $acc_off = vfmaq_f32($acc_off, off, bx);

                    macro_rules! lane_chk {
                        ($vx:expr, $vm:expr) => {{
                            let xu = vreinterpretq_u32_f32($vx);
                            let mc = vtstq_u32(vcw, $vm);
                            let mh = vtstq_u32(vh, $vm);
                            let mk = vtstq_u32(vk, $vm);
                            $acc_c = vaddq_f32($acc_c, vreinterpretq_f32_u32(vandq_u32(xu, mc)));
                            $acc_h = vaddq_f32($acc_h, vreinterpretq_f32_u32(vandq_u32(xu, mh)));
                            $acc_k = vaddq_f32($acc_k, vreinterpretq_f32_u32(vandq_u32(xu, mk)));
                        }};
                    }
                    lane_chk!(x0, m0);
                    lane_chk!(x1, m1);
                    lane_chk!(x2, m2);
                    lane_chk!(x3, m3);
                    lane_chk!(x4, m4);
                    lane_chk!(x5, m5);
                }};
            }

            for g in 0..full_groups {
                let s = scales.get_unchecked(g).to_f32();
                if s == 0.0 {
                    continue;
                }
                let gc = cp.add(g * 30);
                let gx = xp.add(g * LEECH_GROUP_SIZE);

                let w0 = (gc as *const u64).read_unaligned().to_le() & 0x0FFF_FFFF_FFFF_FFFF;
                let w1 = (gc.add(7) as *const u64).read_unaligned().to_le() >> 4;
                let w2 =
                    (gc.add(15) as *const u64).read_unaligned().to_le() & 0x0FFF_FFFF_FFFF_FFFF;
                let w3 = (gc.add(22) as *const u64).read_unaligned().to_le() >> 4;

                let mut acc_off = vdupq_n_f32(0.0);
                let mut acc_c = vdupq_n_f32(0.0);
                let mut acc_h = vdupq_n_f32(0.0);
                let mut acc_k = vdupq_n_f32(0.0);

                accum_block_2_5!(w0, gx, acc_off, acc_c, acc_h, acc_k);
                accum_block_2_5!(w1, gx.add(24), acc_off, acc_c, acc_h, acc_k);
                accum_block_2_5!(w2, gx.add(48), acc_off, acc_c, acc_h, acc_k);
                accum_block_2_5!(w3, gx.add(72), acc_off, acc_c, acc_h, acc_k);

                let gdot = vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(acc_off, vtwo, acc_c), vfour, acc_h),
                    veight,
                    acc_k,
                );
                vtotal = vfmaq_f32(vtotal, vdupq_n_f32(s), gdot);
            }
        }
    }

    vaddvq_f32(vtotal)
}

/// Fused 4-row tiled AArch64 NEON dot product sharing every `x` vector load across 4 rows.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn leech_4rows_dot_neon(
    codes: [&[u8]; 4],
    scales: [&[bf16]; 4],
    bits: LeechBits,
    x: &[f32],
    full_groups: usize,
) -> [f32; 4] {
    use std::arch::aarch64::*;
    let cp = [
        codes[0].as_ptr(),
        codes[1].as_ptr(),
        codes[2].as_ptr(),
        codes[3].as_ptr(),
    ];
    let xp = x.as_ptr();

    let masks = [
        vld1q_u32([1u32 << 0, 1 << 1, 1 << 2, 1 << 3].as_ptr()),
        vld1q_u32([1u32 << 4, 1 << 5, 1 << 6, 1 << 7].as_ptr()),
        vld1q_u32([1u32 << 8, 1 << 9, 1 << 10, 1 << 11].as_ptr()),
        vld1q_u32([1u32 << 12, 1 << 13, 1 << 14, 1 << 15].as_ptr()),
        vld1q_u32([1u32 << 16, 1 << 17, 1 << 18, 1 << 19].as_ptr()),
        vld1q_u32([1u32 << 20, 1 << 21, 1 << 22, 1 << 23].as_ptr()),
    ];

    let vtwo = vdupq_n_f32(2.0);
    let vfour = vdupq_n_f32(4.0);
    let mut vt0 = vdupq_n_f32(0.0);
    let mut vt1 = vdupq_n_f32(0.0);
    let mut vt2 = vdupq_n_f32(0.0);
    let mut vt3 = vdupq_n_f32(0.0);

    match bits {
        LeechBits::Bit1_5 => {
            for g in 0..full_groups {
                let s0 = scales[0].get_unchecked(g).to_f32();
                let s1 = scales[1].get_unchecked(g).to_f32();
                let s2 = scales[2].get_unchecked(g).to_f32();
                let s3 = scales[3].get_unchecked(g).to_f32();

                let goff = g * 18;
                let gx = xp.add(g * LEECH_GROUP_SIZE);

                let mut w = [[0u64; 4]; 4];
                for r in 0..4 {
                    let gc = cp[r].add(goff);
                    let lo0 = (gc as *const u64).read_unaligned().to_le();
                    let lo1 = (gc.add(9) as *const u64).read_unaligned().to_le();
                    w[r][0] = lo0 & 0xF_FFFF_FFFF;
                    w[r][1] = (lo0 >> 36) | ((*gc.add(8) as u64) << 28);
                    w[r][2] = lo1 & 0xF_FFFF_FFFF;
                    w[r][3] = (lo1 >> 36) | ((*gc.add(17) as u64) << 28);
                }

                let mut off0 = vdupq_n_f32(0.0);
                let mut off1 = vdupq_n_f32(0.0);
                let mut off2 = vdupq_n_f32(0.0);
                let mut off3 = vdupq_n_f32(0.0);
                let mut c0 = vdupq_n_f32(0.0);
                let mut c1 = vdupq_n_f32(0.0);
                let mut c2 = vdupq_n_f32(0.0);
                let mut c3 = vdupq_n_f32(0.0);
                let mut h0 = vdupq_n_f32(0.0);
                let mut h1 = vdupq_n_f32(0.0);
                let mut h2 = vdupq_n_f32(0.0);
                let mut h3 = vdupq_n_f32(0.0);

                for b in 0..4 {
                    let (cw0, hh0, m0) = unpack_leech_1_5_planes(w[0][b]);
                    let (cw1, hh1, m1) = unpack_leech_1_5_planes(w[1][b]);
                    let (cw2, hh2, m2) = unpack_leech_1_5_planes(w[2][b]);
                    let (cw3, hh3, m3) = unpack_leech_1_5_planes(w[3][b]);

                    let vcw0 = vdupq_n_u32(cw0);
                    let vh0 = vdupq_n_u32(hh0);
                    let vcw1 = vdupq_n_u32(cw1);
                    let vh1 = vdupq_n_u32(hh1);
                    let vcw2 = vdupq_n_u32(cw2);
                    let vh2 = vdupq_n_u32(hh2);
                    let vcw3 = vdupq_n_u32(cw3);
                    let vh3 = vdupq_n_u32(hh3);

                    let bxp = gx.add(b * 24);
                    let mut bx = vdupq_n_f32(0.0);
                    for t in 0..6 {
                        let vx = vld1q_f32(bxp.add(t * 4));
                        bx = vaddq_f32(bx, vx);
                        let xu = vreinterpretq_u32_f32(vx);
                        let vm = masks[t];

                        c0 = vaddq_f32(c0, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw0, vm))));
                        h0 = vaddq_f32(h0, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh0, vm))));
                        c1 = vaddq_f32(c1, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw1, vm))));
                        h1 = vaddq_f32(h1, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh1, vm))));
                        c2 = vaddq_f32(c2, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw2, vm))));
                        h2 = vaddq_f32(h2, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh2, vm))));
                        c3 = vaddq_f32(c3, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw3, vm))));
                        h3 = vaddq_f32(h3, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh3, vm))));
                    }
                    off0 = vfmaq_f32(off0, vdupq_n_f32(-4.0 + m0 as f32), bx);
                    off1 = vfmaq_f32(off1, vdupq_n_f32(-4.0 + m1 as f32), bx);
                    off2 = vfmaq_f32(off2, vdupq_n_f32(-4.0 + m2 as f32), bx);
                    off3 = vfmaq_f32(off3, vdupq_n_f32(-4.0 + m3 as f32), bx);
                }

                vt0 = vfmaq_f32(vt0, vdupq_n_f32(s0), vfmaq_f32(vfmaq_f32(off0, vtwo, c0), vfour, h0));
                vt1 = vfmaq_f32(vt1, vdupq_n_f32(s1), vfmaq_f32(vfmaq_f32(off1, vtwo, c1), vfour, h1));
                vt2 = vfmaq_f32(vt2, vdupq_n_f32(s2), vfmaq_f32(vfmaq_f32(off2, vtwo, c2), vfour, h2));
                vt3 = vfmaq_f32(vt3, vdupq_n_f32(s3), vfmaq_f32(vfmaq_f32(off3, vtwo, c3), vfour, h3));
            }
        }
        LeechBits::Bit2_5 => {
            let veight = vdupq_n_f32(8.0);
            for g in 0..full_groups {
                let s0 = scales[0].get_unchecked(g).to_f32();
                let s1 = scales[1].get_unchecked(g).to_f32();
                let s2 = scales[2].get_unchecked(g).to_f32();
                let s3 = scales[3].get_unchecked(g).to_f32();

                let goff = g * 30;
                let gx = xp.add(g * LEECH_GROUP_SIZE);

                let mut w = [[0u64; 4]; 4];
                for r in 0..4 {
                    let gc = cp[r].add(goff);
                    w[r][0] = (gc as *const u64).read_unaligned().to_le() & 0x0FFF_FFFF_FFFF_FFFF;
                    w[r][1] = (gc.add(7) as *const u64).read_unaligned().to_le() >> 4;
                    w[r][2] = (gc.add(15) as *const u64).read_unaligned().to_le()
                        & 0x0FFF_FFFF_FFFF_FFFF;
                    w[r][3] = (gc.add(22) as *const u64).read_unaligned().to_le() >> 4;
                }

                let mut off0 = vdupq_n_f32(0.0);
                let mut off1 = vdupq_n_f32(0.0);
                let mut off2 = vdupq_n_f32(0.0);
                let mut off3 = vdupq_n_f32(0.0);
                let mut c0 = vdupq_n_f32(0.0);
                let mut c1 = vdupq_n_f32(0.0);
                let mut c2 = vdupq_n_f32(0.0);
                let mut c3 = vdupq_n_f32(0.0);
                let mut h0 = vdupq_n_f32(0.0);
                let mut h1 = vdupq_n_f32(0.0);
                let mut h2 = vdupq_n_f32(0.0);
                let mut h3 = vdupq_n_f32(0.0);
                let mut k0 = vdupq_n_f32(0.0);
                let mut k1 = vdupq_n_f32(0.0);
                let mut k2 = vdupq_n_f32(0.0);
                let mut k3 = vdupq_n_f32(0.0);

                for b in 0..4 {
                    let (cw0, hh0, kk0, m0) = unpack_leech_2_5_planes(w[0][b]);
                    let (cw1, hh1, kk1, m1) = unpack_leech_2_5_planes(w[1][b]);
                    let (cw2, hh2, kk2, m2) = unpack_leech_2_5_planes(w[2][b]);
                    let (cw3, hh3, kk3, m3) = unpack_leech_2_5_planes(w[3][b]);

                    let vcw0 = vdupq_n_u32(cw0);
                    let vh0 = vdupq_n_u32(hh0);
                    let vk0 = vdupq_n_u32(kk0);
                    let vcw1 = vdupq_n_u32(cw1);
                    let vh1 = vdupq_n_u32(hh1);
                    let vk1 = vdupq_n_u32(kk1);
                    let vcw2 = vdupq_n_u32(cw2);
                    let vh2 = vdupq_n_u32(hh2);
                    let vk2 = vdupq_n_u32(kk2);
                    let vcw3 = vdupq_n_u32(cw3);
                    let vh3 = vdupq_n_u32(hh3);
                    let vk3 = vdupq_n_u32(kk3);

                    let bxp = gx.add(b * 24);
                    let mut bx = vdupq_n_f32(0.0);
                    for t in 0..6 {
                        let vx = vld1q_f32(bxp.add(t * 4));
                        bx = vaddq_f32(bx, vx);
                        let xu = vreinterpretq_u32_f32(vx);
                        let vm = masks[t];

                        c0 = vaddq_f32(c0, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw0, vm))));
                        h0 = vaddq_f32(h0, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh0, vm))));
                        k0 = vaddq_f32(k0, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vk0, vm))));

                        c1 = vaddq_f32(c1, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw1, vm))));
                        h1 = vaddq_f32(h1, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh1, vm))));
                        k1 = vaddq_f32(k1, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vk1, vm))));

                        c2 = vaddq_f32(c2, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw2, vm))));
                        h2 = vaddq_f32(h2, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh2, vm))));
                        k2 = vaddq_f32(k2, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vk2, vm))));

                        c3 = vaddq_f32(c3, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vcw3, vm))));
                        h3 = vaddq_f32(h3, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vh3, vm))));
                        k3 = vaddq_f32(k3, vreinterpretq_f32_u32(vandq_u32(xu, vtstq_u32(vk3, vm))));
                    }
                    off0 = vfmaq_f32(off0, vdupq_n_f32(-8.0 + m0 as f32), bx);
                    off1 = vfmaq_f32(off1, vdupq_n_f32(-8.0 + m1 as f32), bx);
                    off2 = vfmaq_f32(off2, vdupq_n_f32(-8.0 + m2 as f32), bx);
                    off3 = vfmaq_f32(off3, vdupq_n_f32(-8.0 + m3 as f32), bx);
                }

                vt0 = vfmaq_f32(
                    vt0,
                    vdupq_n_f32(s0),
                    vfmaq_f32(vfmaq_f32(vfmaq_f32(off0, vtwo, c0), vfour, h0), veight, k0),
                );
                vt1 = vfmaq_f32(
                    vt1,
                    vdupq_n_f32(s1),
                    vfmaq_f32(vfmaq_f32(vfmaq_f32(off1, vtwo, c1), vfour, h1), veight, k1),
                );
                vt2 = vfmaq_f32(
                    vt2,
                    vdupq_n_f32(s2),
                    vfmaq_f32(vfmaq_f32(vfmaq_f32(off2, vtwo, c2), vfour, h2), veight, k2),
                );
                vt3 = vfmaq_f32(
                    vt3,
                    vdupq_n_f32(s3),
                    vfmaq_f32(vfmaq_f32(vfmaq_f32(off3, vtwo, c3), vfour, h3), veight, k3),
                );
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

/// Fused zero-LUT SIMD dot product between one row of packed $\Lambda_{24}$ groups
/// (`num_groups × 96` weights) and an FP32 input vector `x` (`x.len() <= num_groups * 96`).
#[inline]
pub fn leech_row_dot_f32_simd(codes: &[u8], scales: &[bf16], bits: LeechBits, x: &[f32]) -> f32 {
    let num_groups = scales.len();
    let bpg = bits.bytes_per_group96();
    assert!(
        codes.len() >= num_groups * bpg,
        "leech_row_dot_f32_simd: codes length {} < expected {}",
        codes.len(),
        num_groups * bpg
    );
    if x.is_empty() || num_groups == 0 {
        return 0.0;
    }

    let full_groups = (x.len() / LEECH_GROUP_SIZE).min(num_groups);
    let mut total = 0.0f32;

    if full_groups > 0 {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            total += unsafe { leech_row_dot_neon(codes, scales, bits, x, full_groups) };
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            total += leech_row_dot_scalar(codes, scales, bits, x, full_groups);
        }
    }

    let done = full_groups * LEECH_GROUP_SIZE;
    if done < x.len() && full_groups < num_groups {
        let mut buf = [0.0f32; LEECH_GROUP_SIZE];
        dequantize_group96(
            &codes[full_groups * bpg..(full_groups + 1) * bpg],
            scales[full_groups],
            bits,
            &mut buf,
        );
        let tail_len = (x.len() - done).min(LEECH_GROUP_SIZE);
        for i in 0..tail_len {
            total += buf[i] * x[done + i];
        }
    }
    total
}

/// Fused 4-row tiled SIMD dot product sharing input loads across 4 packed $\Lambda_{24}$ rows.
#[inline]
pub fn leech_4rows_dot_f32_simd(
    codes: [&[u8]; 4],
    scales: [&[bf16]; 4],
    bits: LeechBits,
    x: &[f32],
) -> [f32; 4] {
    let bpg = bits.bytes_per_group96();
    let num_groups = scales[0].len();
    for r in 0..4 {
        assert_eq!(scales[r].len(), num_groups);
        assert!(codes[r].len() >= num_groups * bpg);
    }
    if x.is_empty() || num_groups == 0 {
        return [0.0; 4];
    }

    let full_groups = (x.len() / LEECH_GROUP_SIZE).min(num_groups);
    let mut totals = [0.0f32; 4];

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if full_groups > 0 {
            totals = unsafe { leech_4rows_dot_neon(codes, scales, bits, x, full_groups) };
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        for r in 0..4 {
            totals[r] = leech_row_dot_f32_simd(codes[r], scales[r], bits, x);
        }
        return totals;
    }

    let done = full_groups * LEECH_GROUP_SIZE;
    if done < x.len() && full_groups < num_groups {
        let mut buf = [0.0f32; LEECH_GROUP_SIZE];
        let tail_len = (x.len() - done).min(LEECH_GROUP_SIZE);
        for r in 0..4 {
            dequantize_group96(
                &codes[r][full_groups * bpg..(full_groups + 1) * bpg],
                scales[r][full_groups],
                bits,
                &mut buf,
            );
            let mut t = 0.0f32;
            for i in 0..tail_len {
                t += buf[i] * x[done + i];
            }
            totals[r] += t;
        }
    }
    totals
}

// ---------------------------------------------------------------------------
// ContiguousLeechWeightStore (`KL24` Binary Format)
// ---------------------------------------------------------------------------

/// Compact row-major Hadamard + Leech Lattice $\Lambda_{24}$ quantized weight matrix
/// `[num_rows, row_dim]`.
///
/// Achieves **`9.60×` compression vs BF16** (`1.667 bpw` at `Bit1_5`) and **`6.00×` vs BF16**
/// (`2.667 bpw` at `Bit2_5`) with zero lookup tables, exact ML quantization, and fused
/// AArch64 NEON inference.
#[derive(Debug, Clone)]
pub struct ContiguousLeechWeightStore {
    /// Packed $\Lambda_{24}$ codes: `[num_rows, groups_per_row * bits.bytes_per_group96()]`.
    codes: Vec<u8>,
    /// Per-96-weight-group `bf16` scales: `[num_rows, groups_per_row]`.
    scales: Vec<bf16>,
    num_rows: usize,
    row_dim: usize,
    groups_per_row: usize,
    bits: LeechBits,
    hadamard: HadamardMode,
    right_block: usize,
    left_block: usize,
}

impl ContiguousLeechWeightStore {
    /// Quantize an FP32 row-major matrix `[num_rows, row_dim]` into Hadamard + $\Lambda_{24}$
    /// storage, parallelized across CPU cores over rows.
    pub fn from_f32_row_major(
        num_rows: usize,
        row_dim: usize,
        src: &[f32],
        bits: LeechBits,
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

        let groups_per_row = row_dim.div_ceil(LEECH_GROUP_SIZE);
        let bpg = bits.bytes_per_group96();
        if num_rows == 0 || row_dim == 0 {
            return Self {
                codes: Vec::new(),
                scales: Vec::new(),
                num_rows,
                row_dim,
                groups_per_row,
                bits,
                hadamard,
                right_block,
                left_block,
            };
        }

        let mut work = src.to_vec();
        if right_block > 1 {
            fwht_rows_inplace(&mut work, num_rows, row_dim, right_block);
        }
        if left_block > 1 {
            fwht_cols_inplace(&mut work, num_rows, row_dim, left_block);
        }

        let row_bytes = groups_per_row * bpg;
        let mut codes = vec![0u8; num_rows * row_bytes];
        let mut scales = vec![bf16::ZERO; num_rows * groups_per_row];

        let total_groups = num_rows * groups_per_row;
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(num_rows);

        if total_groups >= 64 && max_threads > 1 {
            let rows_per_chunk = num_rows.div_ceil(max_threads);
            let work_slice = work.as_slice();
            std::thread::scope(|scope| {
                let mut code_chunks = codes.chunks_mut(rows_per_chunk * row_bytes);
                let mut scale_chunks = scales.chunks_mut(rows_per_chunk * groups_per_row);
                let mut work_chunks = work_slice.chunks(rows_per_chunk * row_dim);

                while let (Some(cc), Some(sc), Some(wc)) = (
                    code_chunks.next(),
                    scale_chunks.next(),
                    work_chunks.next(),
                ) {
                    scope.spawn(move || {
                        let chunk_rows = wc.len() / row_dim;
                        let mut grp = [0.0f32; LEECH_GROUP_SIZE];
                        for r in 0..chunk_rows {
                            let row = &wc[r * row_dim..(r + 1) * row_dim];
                            for g in 0..groups_per_row {
                                let c0 = g * LEECH_GROUP_SIZE;
                                let len = (row_dim - c0).min(LEECH_GROUP_SIZE);
                                grp.fill(0.0);
                                grp[..len].copy_from_slice(&row[c0..c0 + len]);
                                let g_idx = r * groups_per_row + g;
                                sc[g_idx] = quantize_group96(
                                    &grp,
                                    bits,
                                    &mut cc[g_idx * bpg..(g_idx + 1) * bpg],
                                );
                            }
                        }
                    });
                }
            });
        } else {
            let mut grp = [0.0f32; LEECH_GROUP_SIZE];
            for r in 0..num_rows {
                let row = &work[r * row_dim..(r + 1) * row_dim];
                for g in 0..groups_per_row {
                    let c0 = g * LEECH_GROUP_SIZE;
                    let len = (row_dim - c0).min(LEECH_GROUP_SIZE);
                    grp.fill(0.0);
                    grp[..len].copy_from_slice(&row[c0..c0 + len]);
                    let g_idx = r * groups_per_row + g;
                    scales[g_idx] = quantize_group96(
                        &grp,
                        bits,
                        &mut codes[g_idx * bpg..(g_idx + 1) * bpg],
                    );
                }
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
        bits: LeechBits,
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
    pub fn groups_per_row(&self) -> usize {
        self.groups_per_row
    }

    #[inline]
    pub fn bits(&self) -> LeechBits {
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

    /// Actual effective bits per stored weight including per-96-group `bf16` scales
    /// (and any tail group padding when `row_dim` is not a multiple of 96).
    #[inline]
    pub fn effective_bpw(&self) -> f32 {
        let total_weights = self.num_rows * self.row_dim;
        if total_weights == 0 {
            return self.bits.effective_bpw();
        }
        (self.memory_bytes() as f32 * 8.0) / (total_weights as f32)
    }

    #[inline]
    pub fn row_slices(&self, r: usize) -> (&[u8], &[bf16]) {
        debug_assert!(r < self.num_rows);
        let bpg = self.bits.bytes_per_group96();
        let row_bytes = self.groups_per_row * bpg;
        let c0 = r * row_bytes;
        let s0 = r * self.groups_per_row;
        (
            &self.codes[c0..c0 + row_bytes],
            &self.scales[s0..s0 + self.groups_per_row],
        )
    }

    /// Dot product of stored (already-rotated) row `r` with (already right-rotated,
    /// if `Right`/`Both`) `x_rot`.
    #[inline]
    pub fn dot_rotated_row(&self, r: usize, x_rot: &[f32]) -> f32 {
        let (rc, rs) = self.row_slices(r);
        leech_row_dot_f32_simd(rc, rs, self.bits, x_rot)
    }

    /// 4-row tiled dot product of consecutive stored rows `r0..r0+4` against `x_rot`.
    #[inline]
    pub fn dot_rotated_4rows(&self, r0: usize, x_rot: &[f32]) -> [f32; 4] {
        self.dot_rotated_4indices([r0, r0 + 1, r0 + 2, r0 + 3], x_rot)
    }

    /// 4-row tiled dot product of arbitrary stored rows `rows` against `x_rot`.
    #[inline]
    pub fn dot_rotated_4indices(&self, rows: [usize; 4], x_rot: &[f32]) -> [f32; 4] {
        let (c0, s0) = self.row_slices(rows[0]);
        let (c1, s1) = self.row_slices(rows[1]);
        let (c2, s2) = self.row_slices(rows[2]);
        let (c3, s3) = self.row_slices(rows[3]);
        leech_4rows_dot_f32_simd([c0, c1, c2, c3], [s0, s1, s2, s3], self.bits, x_rot)
    }

    /// Dequantize a single stored (rotated) row `r` into `dst[..row_dim]`.
    pub fn dequantize_rotated_row(&self, r: usize, dst: &mut [f32]) {
        assert!(dst.len() >= self.row_dim);
        let (rc, rs) = self.row_slices(r);
        let bpg = self.bits.bytes_per_group96();
        let mut buf = [0.0f32; LEECH_GROUP_SIZE];
        for g in 0..self.groups_per_row {
            let c0 = g * LEECH_GROUP_SIZE;
            let len = (self.row_dim - c0).min(LEECH_GROUP_SIZE);
            dequantize_group96(&rc[g * bpg..(g + 1) * bpg], rs[g], self.bits, &mut buf);
            dst[c0..c0 + len].copy_from_slice(&buf[..len]);
        }
    }

    /// Reconstruct the full unrotated FP32 matrix `[num_rows, row_dim]`.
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

    /// Apply the right Hadamard transform in-place to an input vector `x` when `right_block > 1`.
    #[inline]
    pub fn rotate_input_inplace(&self, x: &mut [f32]) {
        if self.right_block > 1 {
            fwht_block_inplace(x, self.right_block);
        }
    }

    /// Apply the left inverse Hadamard transform in-place to an output vector `y` when `left_block > 1`.
    #[inline]
    pub fn unrotate_output_inplace(&self, y: &mut [f32]) {
        if self.left_block > 1 {
            fwht_block_inplace(y, self.left_block);
        }
    }

    /// Serialize to compact binary (`KL24` magic) for fast disk caching.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28 + self.codes.len() + self.scales.len() * 2);
        out.extend_from_slice(b"KL24");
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

    /// Deserialize from compact `KL24` binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || &bytes[0..4] != b"KL24" {
            return Err("invalid KL24 header".to_string());
        }
        let bits =
            LeechBits::from_u8(bytes[4]).ok_or_else(|| format!("invalid LeechBits {}", bytes[4]))?;
        let hadamard = HadamardMode::from_u8(bytes[5])
            .ok_or_else(|| format!("invalid HadamardMode {}", bytes[5]))?;
        let right_block = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let left_block = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        if right_block == 0 || !right_block.is_power_of_two() {
            return Err(format!("invalid KL24 right_block {right_block}"));
        }
        if left_block == 0 || !left_block.is_power_of_two() {
            return Err(format!("invalid KL24 left_block {left_block}"));
        }
        let num_rows = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let row_dim = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let codes_len = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
        let groups_per_row = row_dim.div_ceil(LEECH_GROUP_SIZE);

        let expected_scales = num_rows
            .checked_mul(groups_per_row)
            .ok_or_else(|| "KL24 dimensions overflow".to_string())?;
        let expected_codes = expected_scales
            .checked_mul(bits.bytes_per_group96())
            .ok_or_else(|| "KL24 codes size overflow".to_string())?;
        let expected_total = 28usize
            .checked_add(expected_codes)
            .and_then(|v| v.checked_add(expected_scales.checked_mul(2)?))
            .ok_or_else(|| "KL24 total size overflow".to_string())?;

        if codes_len != expected_codes || bytes.len() != expected_total {
            return Err("KL24 payload size mismatch".to_string());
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

// ---------------------------------------------------------------------------
// Pure-CPU Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut s = self.0;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.0 = s;
            s
        }

        fn next_unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
        }

        fn next_gaussian(&mut self) -> f32 {
            let u1 = self.next_unit().max(1e-7);
            let u2 = self.next_unit();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn test_golay24_exact_weight_enumerator_and_self_duality() {
        // 1. Self-duality and doubly-even generator rows
        for i in 0..12 {
            assert_eq!(
                GOLAY_G_ROWS[i].count_ones() % 4,
                0,
                "row {i} not doubly-even"
            );
            for j in 0..12 {
                assert_eq!(
                    (GOLAY_G_ROWS[i] & GOLAY_G_ROWS[j]).count_ones() % 2,
                    0,
                    "G rows {i} and {j} are not orthogonal mod 2"
                );
            }
        }

        // 2. Exhaustive weight enumerator across all 4096 codewords:
        //    W(x) = 1 + 759 x^8 + 2576 x^12 + 759 x^16 + x^24
        let mut hist = [0usize; 25];
        for msg in 0u16..4096 {
            let cw = golay_encode(msg);
            assert!(cw < (1 << 24));
            assert!(is_golay24(cw));
            // Flipping any single bit must violate Golay membership (d_min = 8)
            assert!(!is_golay24(cw ^ (1 << (msg % 24))));
            hist[cw.count_ones() as usize] += 1;
        }

        assert_eq!(hist[0], 1, "expected 1 codeword of weight 0");
        assert_eq!(hist[8], 759, "expected 759 octads of weight 8");
        assert_eq!(hist[12], 2576, "expected 2576 dodecads of weight 12");
        assert_eq!(hist[16], 759, "expected 759 complements of weight 16");
        assert_eq!(hist[24], 1, "expected 1 all-ones codeword of weight 24");
        let total: usize = hist.iter().sum();
        assert_eq!(total, 4096);
        for w in 0..=24 {
            if !matches!(w, 0 | 8 | 12 | 16 | 24) {
                assert_eq!(hist[w], 0, "unexpected codeword of weight {w}");
            }
        }

        // 3. Verify Gray-code traversal visits all 4096 codewords bijectively
        let mut seen = vec![false; 4096];
        let g0 = GOLAY_G_ROWS[0];
        let g1 = GOLAY_G_ROWS[1];
        let mut cw = 0u32;
        let mut mark = |c: u32| {
            assert!(is_golay24(c));
            let idx = (c & 0xFFF) as usize;
            assert!(!seen[idx], "duplicate codeword {idx} in Gray-code scan");
            seen[idx] = true;
        };
        for k in 0..1024usize {
            mark(cw);
            cw ^= g0;
            mark(cw);
            cw ^= g1;
            mark(cw);
            cw ^= g0;
            mark(cw);
            if k < 1023 {
                cw ^= GOLAY_G_ROWS[(k + 1).trailing_zeros() as usize + 2];
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn test_leech24_exact_bijection_and_construction_b_axioms() {
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);

        // Test 1,000 random 36-bit words (Bit1_5) + boundary words
        let mut words36 = vec![0u64, (1u64 << 36) - 1, 1u64 << 35, 0x0007_FFFF_F000];
        for _ in 0..1000 {
            words36.push(rng.next_u64() & ((1u64 << 36) - 1));
        }
        for &w in &words36 {
            let zi = decode_leech_1_5_24_i32(w);
            assert!(
                is_valid_leech24(&zi),
                "Bit1_5 word {w:#x} decoded to non-Leech point {zi:?}"
            );
            for &coord in &zi {
                assert!(
                    (-4..=3).contains(&coord),
                    "Bit1_5 coord {coord} outside [-4, 3]"
                );
            }
            let zf = decode_leech_1_5_24(w);
            let (re_w, recon) = encode_leech_24(&zf, LeechBits::Bit1_5);
            assert_eq!(
                re_w, w,
                "Bit1_5 bijection failed: {w:#x} -> {zf:?} -> {re_w:#x}"
            );
            assert_eq!(recon, zf);
        }

        // Test 1,000 random 60-bit words (Bit2_5) + boundary words
        let mut words60 = vec![0u64, (1u64 << 60) - 1, 1u64 << 35, (1u64 << 36) - 1];
        for _ in 0..1000 {
            words60.push(rng.next_u64() & ((1u64 << 60) - 1));
        }
        for &w in &words60 {
            let zi = decode_leech_2_5_24_i32(w);
            assert!(
                is_valid_leech24(&zi),
                "Bit2_5 word {w:#x} decoded to non-Leech point {zi:?}"
            );
            for &coord in &zi {
                assert!(
                    (-8..=7).contains(&coord),
                    "Bit2_5 coord {coord} outside [-8, 7]"
                );
            }
            let zf = decode_leech_2_5_24(w);
            let (re_w, recon) = encode_leech_24(&zf, LeechBits::Bit2_5);
            assert_eq!(
                re_w, w,
                "Bit2_5 bijection failed: {w:#x} -> {zf:?} -> {re_w:#x}"
            );
            assert_eq!(recon, zf);
        }

        // Verify minimum squared norm property on differences of distinct Leech points (>= 32)
        for pair in words60.windows(2).take(200) {
            if pair[0] != pair[1] {
                let a = decode_leech_2_5_24_i32(pair[0]);
                let b = decode_leech_2_5_24_i32(pair[1]);
                let mut diff = [0i32; 24];
                let mut norm2 = 0i32;
                for i in 0..24 {
                    diff[i] = a[i] - b[i];
                    norm2 += diff[i] * diff[i];
                }
                assert!(is_valid_leech24(&diff), "Lambda_24 must be closed under subtraction");
                assert!(
                    norm2 >= 32,
                    "distinct sqrt(8)*Lambda_24 points had squared distance {norm2} < 32"
                );
            }
        }

        // Verify exact byte pack/unpack roundtrips for pair_36 and pair_60
        for k in 0..200 {
            let a36 = words36[k];
            let b36 = words36[k + 1];
            let mut buf9 = [0u8; 9];
            pack_pair_36(a36, b36, &mut buf9);
            assert_eq!(unpack_pair_36(&buf9), (a36, b36));

            let a60 = words60[k];
            let b60 = words60[k + 1];
            let mut buf15 = [0u8; 15];
            pack_pair_60(a60, b60, &mut buf15);
            assert_eq!(unpack_pair_60(&buf15), (a60, b60));
        }

        // Verify exact ML optimality against an independent brute-force oracle over all 8192 (m, cw) pairs
        let brute_force_best_err = |x: &[f32; 24], bits: LeechBits| -> f32 {
            let mut best = f32::INFINITY;
            for m in 0i32..2 {
                for msg in 0u16..4096 {
                    let cw = golay_encode(msg);
                    let mut sum_err = 0.0f32;
                    let mut par = 0i32;
                    let mut min_flip = f32::INFINITY;
                    for i in 0..24 {
                        let ci = ((cw >> i) & 1) as i32;
                        let (e0, e1) = match bits {
                            LeechBits::Bit1_5 => {
                                let z0 = (2 * ci - 4 + m) as f32;
                                let z1 = z0 + 4.0;
                                ((x[i] - z0).powi(2), (x[i] - z1).powi(2))
                            }
                            LeechBits::Bit2_5 => {
                                let z00 = (2 * ci - 8 + m) as f32;
                                let z01 = z00 + 8.0;
                                let z10 = z00 + 4.0;
                                let z11 = z10 + 8.0;
                                (
                                    (x[i] - z00).powi(2).min((x[i] - z01).powi(2)),
                                    (x[i] - z10).powi(2).min((x[i] - z11).powi(2)),
                                )
                            }
                        };
                        if e0 <= e1 {
                            sum_err += e0;
                            min_flip = min_flip.min(e1 - e0);
                        } else {
                            sum_err += e1;
                            par ^= 1;
                            min_flip = min_flip.min(e0 - e1);
                        }
                    }
                    let tot = if par == m { sum_err } else { sum_err + min_flip };
                    if tot < best {
                        best = tot;
                    }
                }
            }
            best
        };

        for _ in 0..20 {
            let mut x = [0.0f32; 24];
            for v in &mut x {
                *v = rng.next_gaussian() * 2.5;
            }
            for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
                let (w, recon) = encode_leech_24(&x, bits);
                let zi = match bits {
                    LeechBits::Bit1_5 => decode_leech_1_5_24_i32(w),
                    LeechBits::Bit2_5 => decode_leech_2_5_24_i32(w),
                };
                assert!(is_valid_leech24(&zi));
                let mut got_err = 0.0f32;
                for i in 0..24 {
                    assert_eq!(recon[i], zi[i] as f32);
                    got_err += (x[i] - recon[i]).powi(2);
                }
                let oracle_err = brute_force_best_err(&x, bits);
                assert!(
                    (got_err - oracle_err).abs() <= 1e-4 * (1.0 + oracle_err),
                    "ML optimality mismatch for {bits:?}: got {got_err} vs oracle {oracle_err}"
                );
            }
        }

        // Verify zero vector and all 3 kissing-shell shapes roundtrip with zero error
        let zeros = [0.0f32; 24];
        for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let (_, r0) = encode_leech_24(&zeros, bits);
            assert_eq!(r0, zeros);
        }
        // Shape (-3, +1^23)
        let mut s_odd = [1.0f32; 24];
        s_odd[0] = -3.0;
        assert!(is_valid_leech24(&[-3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
        for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let (_, r) = encode_leech_24(&s_odd, bits);
            assert_eq!(r, s_odd);
        }
        // Shape (-4, -4, 0^22)
        let mut s_four = [0.0f32; 24];
        s_four[3] = -4.0;
        s_four[17] = -4.0;
        for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let (_, r) = encode_leech_24(&s_four, bits);
            assert_eq!(r, s_four);
        }
        // Shape (+2^8, 0^16) on an octad of G24 (GOLAY_G_ROWS[0] has exact weight 8!)
        let octad = GOLAY_G_ROWS[0];
        assert_eq!(octad.count_ones(), 8);
        let mut s_oct = [0.0f32; 24];
        for i in 0..24 {
            if ((octad >> i) & 1) != 0 {
                s_oct[i] = 2.0;
            }
        }
        for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let (_, r) = encode_leech_24(&s_oct, bits);
            assert_eq!(r, s_oct);
        }
    }

    #[test]
    fn test_leech_beats_scalar_on_gaussian_and_store_roundtrip() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);

        // 1. Gaussian SQNR benchmark vs optimal scalar quantizers on 256 groups of 96 weights
        let n_groups = 256usize;
        let mut groups = vec![[0.0f32; LEECH_GROUP_SIZE]; n_groups];
        for g in &mut groups {
            for v in g.iter_mut() {
                *v = rng.next_gaussian();
            }
        }

        let scalar_sqnr_db = |levels: &[f32], target_rms: f32| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for g in &groups {
                let rms = (g.iter().map(|v| v * v).sum::<f32>() / LEECH_GROUP_SIZE as f32).sqrt();
                let inv = target_rms / rms;
                let mut q = [0.0f32; LEECH_GROUP_SIZE];
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for i in 0..LEECH_GROUP_SIZE {
                    let xv = g[i] * inv;
                    let mut best = levels[0];
                    let mut bd = (xv - best).abs();
                    for &lv in &levels[1..] {
                        let d = (xv - lv).abs();
                        if d < bd {
                            bd = d;
                            best = lv;
                        }
                    }
                    q[i] = best;
                    num += g[i] * best;
                    den += best * best;
                }
                let sc = bf16::from_f32(num / den).to_f32();
                for i in 0..LEECH_GROUP_SIZE {
                    sig += (g[i] as f64).powi(2);
                    err += (g[i] as f64 - (q[i] * sc) as f64).powi(2);
                }
            }
            10.0 * (sig / err).log10()
        };

        let leech_sqnr_db = |bits: LeechBits| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            let mut code_buf = vec![0u8; bits.bytes_per_group96()];
            let mut dec_buf = [0.0f32; LEECH_GROUP_SIZE];
            for g in &groups {
                let sc = quantize_group96(g, bits, &mut code_buf);
                dequantize_group96(&code_buf, sc, bits, &mut dec_buf);
                for i in 0..LEECH_GROUP_SIZE {
                    sig += (g[i] as f64).powi(2);
                    err += (g[i] as f64 - dec_buf[i] as f64).powi(2);
                }
            }
            10.0 * (sig / err).log10()
        };

        let ternary_db = scalar_sqnr_db(&[-1.0, 0.0, 1.0], 0.816); // 1.585 bpw payload
        let scalar_2bit_db = scalar_sqnr_db(&[-1.51, -0.453, 0.453, 1.51], 1.0); // 2.00 bpw payload
        let leech_1_5_db = leech_sqnr_db(LeechBits::Bit1_5); // 1.50 bpw payload
        let leech_2_5_db = leech_sqnr_db(LeechBits::Bit2_5); // 2.50 bpw payload

        // Leech Bit1_5 (1.50 bpw payload) must beat optimal 3-level ternary scalar (1.585 bpw!)
        assert!(
            leech_1_5_db > ternary_db + 0.25,
            "Leech Bit1_5 ({leech_1_5_db:.2} dB @ 1.50 bpw) should beat ternary scalar ({ternary_db:.2} dB @ 1.585 bpw)"
        );
        // Leech Bit2_5 (2.50 bpw payload) must crush 2-bit Lloyd-Max scalar by > 3.2 dB
        // (strictly exceeding the 3.01 dB/half-bit Shannon rate increment!)
        assert!(
            leech_2_5_db > scalar_2bit_db + 3.2,
            "Leech Bit2_5 ({leech_2_5_db:.2} dB @ 2.50 bpw) should beat 2-bit Lloyd-Max ({scalar_2bit_db:.2} dB) by >3.2 dB"
        );

        // 2. Full ContiguousLeechWeightStore tests across all Hadamard modes, exact compression,
        //    SIMD dot parity (< 1e-3), 4-row tiled dot parity, and KL24 serialization roundtrip.
        // Test both exact multiple of 96 (192) and non-multiple of 96 (256) row_dim!
        for &(m, n) in &[(64usize, 192usize), (32usize, 256usize)] {
            let mut mat = vec![0.0f32; m * n];
            for v in &mut mat {
                *v = rng.next_gaussian() * 0.25;
            }
            // Inject outlier column to exercise Hadamard incoherence
            for r in 0..m {
                mat[r * n + 11] *= 6.0;
            }
            let x: Vec<f32> = (0..n).map(|_| rng.next_gaussian() * 0.5).collect();

            for &bits in &[LeechBits::Bit1_5, LeechBits::Bit2_5] {
                for &mode in &[
                    HadamardMode::None,
                    HadamardMode::Right,
                    HadamardMode::Left,
                    HadamardMode::Both,
                ] {
                    let store =
                        ContiguousLeechWeightStore::from_f32_row_major(m, n, &mat, bits, mode);

                    // Exact compression check for aligned dimensions
                    if n % LEECH_GROUP_SIZE == 0 {
                        let expected_bpw = bits.effective_bpw();
                        assert!(
                            approx_eq(store.effective_bpw(), expected_bpw, 1e-5),
                            "effective_bpw {} != expected {}",
                            store.effective_bpw(),
                            expected_bpw
                        );
                        let bf16_bytes = m * n * 2;
                        let ratio = bf16_bytes as f32 / store.memory_bytes() as f32;
                        match bits {
                            LeechBits::Bit1_5 => assert!(
                                approx_eq(ratio, 9.60, 1e-3),
                                "Bit1_5 ratio expected 9.60x vs BF16, got {ratio:.3}x"
                            ),
                            LeechBits::Bit2_5 => assert!(
                                approx_eq(ratio, 6.00, 1e-3),
                                "Bit2_5 ratio expected 6.00x vs BF16, got {ratio:.3}x"
                            ),
                        }
                    }

                    // Compare fused SIMD dot path vs reconstructed FP32 matmul AND scalar dot
                    let recon = store.to_f32_row_major();
                    let mut x_rot = x.clone();
                    store.rotate_input_inplace(&mut x_rot);

                    let mut y_simd: Vec<f32> =
                        (0..m).map(|r| store.dot_rotated_row(r, &x_rot)).collect();
                    store.unrotate_output_inplace(&mut y_simd);

                    for r in 0..m {
                        let y_ref: f32 = recon[r * n..(r + 1) * n]
                            .iter()
                            .zip(x.iter())
                            .map(|(&w, &xv)| w * xv)
                            .sum();
                        assert!(
                            approx_eq(y_simd[r], y_ref, 1e-3),
                            "m={m} n={n} bits={bits:?} mode={mode:?} r={r}: simd={} vs ref={}",
                            y_simd[r],
                            y_ref
                        );

                        // Direct NEON vs scalar parity on full groups
                        let (rc, rs) = store.row_slices(r);
                        let full_g = (x_rot.len() / LEECH_GROUP_SIZE).min(rs.len());
                        let scalar_full = leech_row_dot_scalar(rc, rs, bits, &x_rot, full_g);
                        let simd_full =
                            leech_row_dot_f32_simd(rc, rs, bits, &x_rot[..full_g * LEECH_GROUP_SIZE]);
                        assert!(
                            approx_eq(simd_full, scalar_full, 1e-4),
                            "NEON vs scalar mismatch bits={bits:?} r={r}: {simd_full} vs {scalar_full}"
                        );
                    }

                    // Check 4-row tiled SIMD dot matches single-row dot
                    for q in 0..(m / 4) {
                        let dots4 = store.dot_rotated_4rows(q * 4, &x_rot);
                        for j in 0..4 {
                            let single = store.dot_rotated_row(q * 4 + j, &x_rot);
                            assert!(
                                approx_eq(dots4[j], single, 1e-4),
                                "4-row dot mismatch bits={bits:?} mode={mode:?} r={}: {} vs {}",
                                q * 4 + j,
                                dots4[j],
                                single
                            );
                        }
                    }

                    // Check KL24 binary serialization roundtrip
                    let ser = store.to_bytes();
                    assert_eq!(&ser[0..4], b"KL24");
                    let de = ContiguousLeechWeightStore::from_bytes(&ser).unwrap();
                    assert_eq!(de.num_rows(), store.num_rows());
                    assert_eq!(de.row_dim(), store.row_dim());
                    assert_eq!(de.bits(), store.bits());
                    assert_eq!(de.hadamard(), store.hadamard());
                    assert_eq!(de.left_block(), store.left_block());
                    assert_eq!(de.right_block(), store.right_block());
                    assert_eq!(de.memory_bytes(), store.memory_bytes());
                    assert_eq!(de.effective_bpw(), store.effective_bpw());
                    assert_eq!(de.dot_rotated_row(3, &x_rot), store.dot_rotated_row(3, &x_rot));
                }
            }
        }

        // 3. Edge cases: zero rows, tiny non-multiple-of-96 dims, from_bf16_store, malformed KL24
        let zero_mat = vec![0.0f32; 8 * 17];
        let zero_store = ContiguousLeechWeightStore::from_f32_row_major(
            8,
            17,
            &zero_mat,
            LeechBits::Bit1_5,
            HadamardMode::None,
        );
        let x17 = vec![1.25f32; 17];
        for r in 0..8 {
            assert_eq!(zero_store.dot_rotated_row(r, &x17), 0.0);
        }
        assert_eq!(zero_store.to_f32_row_major(), zero_mat);

        let bf_data: Vec<f32> = (0..16 * 96).map(|_| rng.next_gaussian() * 0.1).collect();
        let bf_store = ContiguousBf16WeightStore::from_f32_row_major(16, 96, &bf_data);
        let from_bf = ContiguousLeechWeightStore::from_bf16_store(
            &bf_store,
            LeechBits::Bit2_5,
            HadamardMode::Right,
        );
        assert_eq!(from_bf.num_rows(), 16);
        assert_eq!(from_bf.row_dim(), 96);
        assert!(ContiguousLeechWeightStore::from_bytes(b"BAD!").is_err());
        let mut bad = from_bf.to_bytes();
        bad.pop();
        assert!(ContiguousLeechWeightStore::from_bytes(&bad).is_err());
    }
}
