//! OCP FP8 (`E4M3FN`), OCP MXFP4 (`E2M1`), and `UE8M0` microscaling block-quantized
//! weight stores, plus Manifold-Constrained Hyper-Connections (mHC) Sinkhorn-Knopp
//! and clamped SwiGLU primitives for DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! # Standards & Bit Layouts
//! - **FP8 `E4M3FN`** (`F8_E4M3` in safetensors / PyTorch `float8_e4m3fn`):
//!   1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities,
//!   only `0x7F`/`0xFF` are NaN, max finite magnitude `448.0`.
//! - **`UE8M0`** (OCP MX exponent-only 8-bit scale, bias 127):
//!   `e == 255` -> NaN, `e == 0` -> `2^-127` (`0x0040_0000`), `1..=254` -> `2^(e - 127)`.
//! - **MXFP4 `E2M1`** (OCP MX 4-bit float):
//!   1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`),
//!   packed two values per byte along the contiguous `in_features` axis (low nibble = even index,
//!   high nibble = odd index), with one `UE8M0` scale per 32 consecutive `in_features` elements.

use std::sync::OnceLock;

/// OCP MXFP4 block size along `in_features`.
pub const MXFP4_BLOCK_SIZE: usize = 32;

/// Exact 16-entry lookup table for OCP MXFP4 `E2M1` 4-bit nibbles.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact signed `i8` lookup table for `2 * E2M1` used by 1-cycle NEON `vqtbl1q_s8`
/// and AVX2 `_mm_shuffle_epi8` vector decoders (multiply block scale by `0.5` once per 32 weights!).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", test))]
const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Panel height (in output rows) for L2-resident dequantize + BLAS AMX `sgemm_nt` prefill.
const BLAS_PANEL_ROWS: usize = 64;

/// Compute the exact FP32 value of an OCP FP8 `E4M3FN` byte.
#[inline]
pub const fn e4m3_to_f32_const(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        // Subnormal: mant * 2^(1 - 7 - 3) = mant * 2^-9
        (mant as f32) * (1.0 / 512.0)
    } else {
        // Normal: (1 + mant / 8) * 2^(exp - 7)
        let frac = 1.0 + (mant as f32) * 0.125;
        let shift = (exp as i32) - 7;
        let scale = f32::from_bits(((shift + 127) as u32) << 23);
        frac * scale
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

/// Lazily initialized 256-entry exact lookup table for FP8 `E4M3FN` -> `f32`.
#[inline]
pub fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        let mut i = 0usize;
        while i < 256 {
            table[i] = e4m3_to_f32_const(i as u8);
            i += 1;
        }
        table
    })
}

/// Fast table-backed FP8 `E4M3FN` -> `f32` conversion.
#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    e4m3_lut()[bits as usize]
}

/// Round-to-nearest-even `f32` -> OCP FP8 `E4M3FN` (saturating finite max `±448.0`).
#[inline]
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x80 } else { 0x00 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign_bit;
    }
    if ax >= 448.0 {
        return sign_bit | 0x7E;
    }
    // Nearest lookup over the 127 finite non-negative codes (exact round-to-nearest-even).
    let lut = e4m3_lut();
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7Eu8 {
        let v = lut[code as usize];
        let err = (ax - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign_bit | best_code
}

/// Decode an OCP `UE8M0` unsigned exponent-only byte to an exact power-of-two `f32`.
#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        f32::NAN
    } else if e == 0 {
        // Exact 2^-127 in IEEE-754 binary32 subnormal encoding.
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Encode a positive scale `s` into the smallest `UE8M0` power-of-two `>= s`.
#[inline]
pub fn f32_to_ue8m0_ceil(s: f32) -> u8 {
    if !s.is_finite() || s <= 0.0 {
        return 127; // 2^0 = 1.0 safe neutral scale for zero blocks
    }
    let bits = s.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return 0;
    }
    let ceil_exp = if mant != 0 { exp + 1 } else { exp };
    ceil_exp.clamp(0, 254) as u8
}

/// Decode a single 4-bit `E2M1` nibble (`0..16`) to `f32`.
#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Round-to-nearest-even `f32` -> 4-bit OCP `E2M1` nibble (saturating `±6.0`).
#[inline]
pub fn f32_to_e2m1(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 8u8 } else { 0u8 };
    let ax = x.abs();
    // Exact midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 (ties to even code: 0, 2, 4, 6).
    let mag: u8 = if ax <= 0.25 {
        0 // 0.0 (even)
    } else if ax < 0.75 {
        1 // 0.5
    } else if ax <= 1.25 {
        2 // 1.0 (even)
    } else if ax < 1.75 {
        3 // 1.5
    } else if ax <= 2.5 {
        4 // 2.0 (even)
    } else if ax < 3.5 {
        5 // 3.0
    } else if ax <= 5.0 {
        6 // 4.0 (even)
    } else {
        7 // 6.0
    };
    sign | mag
}

/// Borrowed block scale view for zero-copy slice-backed FP8 kernels.
#[derive(Debug, Clone, Copy)]
pub enum Fp8BlockScalesRef<'a> {
    /// DeepSeek-V4.1 native OCP `UE8M0` power-of-two exponent scales (`[scale_rows * scale_cols]`).
    Ue8m0(&'a [u8]),
    /// FP32 `weight_scale_inv` scales (`[scale_rows * scale_cols]`, e.g., DeepSeek-V3 `[128, 128]`).
    F32(&'a [f32]),
}

impl<'a> Fp8BlockScalesRef<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Ue8m0(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_ue8m0(&self) -> bool {
        matches!(self, Self::Ue8m0(_))
    }

    #[inline]
    pub fn get_f32(&self, idx: usize) -> f32 {
        match self {
            Self::Ue8m0(v) => ue8m0_to_f32(v[idx]),
            Self::F32(v) => v[idx],
        }
    }
}

/// Block scale storage format for [`Fp8BlockWeightStore`].
#[derive(Debug, Clone)]
pub enum Fp8BlockScales {
    /// DeepSeek-V4.1 native OCP `UE8M0` power-of-two exponent scales (`[scale_rows * scale_cols]`).
    Ue8m0(Vec<u8>),
    /// FP32 `weight_scale_inv` scales (`[scale_rows * scale_cols]`, e.g., DeepSeek-V3 `[128, 128]`).
    F32(Vec<f32>),
}

impl Fp8BlockScales {
    #[inline]
    pub fn as_ref(&self) -> Fp8BlockScalesRef<'_> {
        match self {
            Self::Ue8m0(v) => Fp8BlockScalesRef::Ue8m0(v.as_slice()),
            Self::F32(v) => Fp8BlockScalesRef::F32(v.as_slice()),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Ue8m0(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_ue8m0(&self) -> bool {
        matches!(self, Self::Ue8m0(_))
    }

    #[inline]
    pub fn get_f32(&self, idx: usize) -> f32 {
        match self {
            Self::Ue8m0(v) => ue8m0_to_f32(v[idx]),
            Self::F32(v) => v[idx],
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Ue8m0(v) => v.len(),
            Self::F32(v) => v.len() * 4,
        }
    }

    /// Raw little-endian bytes for direct GPU upload.
    pub fn as_le_bytes(&self) -> Vec<u8> {
        match self {
            Self::Ue8m0(v) => v.clone(),
            Self::F32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
        }
    }
}

/// Compact row-major block-scaled FP8 `E4M3FN` linear weight store `[out_features, in_features]`.
#[derive(Debug, Clone)]
pub struct Fp8BlockWeightStore {
    pub data: Vec<u8>,
    pub scales: Fp8BlockScales,
    pub out_features: usize,
    pub in_features: usize,
    pub block_r: usize,
    pub block_c: usize,
    pub scale_cols: usize,
}

impl Fp8BlockWeightStore {
    /// Construct from raw safetensors E4M3 weight bytes and block scales.
    pub fn from_raw(
        data: Vec<u8>,
        scales: Fp8BlockScales,
        out_features: usize,
        in_features: usize,
        block_r: usize,
        block_c: usize,
    ) -> Result<Self, String> {
        let br = block_r.max(1);
        let bc = block_c.max(1);
        let expected_data = out_features
            .checked_mul(in_features)
            .ok_or_else(|| "FP8 weight shape overflow".to_string())?;
        if data.len() != expected_data {
            return Err(format!(
                "FP8 weight byte length {} != {}x{} ({expected_data})",
                data.len(),
                out_features,
                in_features
            ));
        }
        let scale_rows = out_features.div_ceil(br);
        let scale_cols = in_features.div_ceil(bc);
        let expected_scales = scale_rows * scale_cols;
        if scales.len() != expected_scales {
            return Err(format!(
                "FP8 scale length {} != {}x{} ({expected_scales}) for block [{br}, {bc}]",
                scales.len(),
                scale_rows,
                scale_cols
            ));
        }
        Ok(Self {
            data,
            scales,
            out_features,
            in_features,
            block_r: br,
            block_c: bc,
            scale_cols,
        })
    }

    /// Quantize a row-major FP32 matrix `[out_features, in_features]` into `[block_r, block_c]`
    /// FP8 `E4M3FN` with `UE8M0` (if `use_ue8m0`) or `F32` block scales.
    pub fn quantize_from_f32(
        weights: &[f32],
        out_features: usize,
        in_features: usize,
        block_r: usize,
        block_c: usize,
        use_ue8m0: bool,
    ) -> Self {
        assert_eq!(weights.len(), out_features * in_features);
        let br = block_r.max(1);
        let bc = block_c.max(1);
        let scale_rows = out_features.div_ceil(br);
        let scale_cols = in_features.div_ceil(bc);
        let mut data = vec![0u8; out_features * in_features];
        let mut ue8m0_scales = if use_ue8m0 {
            vec![127u8; scale_rows * scale_cols]
        } else {
            Vec::new()
        };
        let mut f32_scales = if !use_ue8m0 {
            vec![1.0f32; scale_rows * scale_cols]
        } else {
            Vec::new()
        };

        for sr in 0..scale_rows {
            let r0 = sr * br;
            let r1 = (r0 + br).min(out_features);
            for sc in 0..scale_cols {
                let c0 = sc * bc;
                let c1 = (c0 + bc).min(in_features);
                let mut max_abs = 0.0f32;
                for r in r0..r1 {
                    let row = &weights[r * in_features..r * in_features + in_features];
                    for &v in &row[c0..c1] {
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
                let raw_scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
                let s_idx = sr * scale_cols + sc;
                let eff_scale = if use_ue8m0 {
                    let e = f32_to_ue8m0_ceil(raw_scale);
                    ue8m0_scales[s_idx] = e;
                    ue8m0_to_f32(e)
                } else {
                    f32_scales[s_idx] = raw_scale;
                    raw_scale
                };
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
                for r in r0..r1 {
                    let src = &weights[r * in_features..r * in_features + in_features];
                    let dst = &mut data[r * in_features..r * in_features + in_features];
                    for c in c0..c1 {
                        dst[c] = f32_to_e4m3(src[c] * inv_scale);
                    }
                }
            }
        }

        let scales = if use_ue8m0 {
            Fp8BlockScales::Ue8m0(ue8m0_scales)
        } else {
            Fp8BlockScales::F32(f32_scales)
        };
        Self {
            data,
            scales,
            out_features,
            in_features,
            block_r: br,
            block_c: bc,
            scale_cols,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.memory_bytes()
    }

    /// Dequantize row `r` into `dst[0..in_features]`.
    #[inline]
    pub fn dequantize_row(&self, r: usize, dst: &mut [f32]) {
        debug_assert!(r < self.out_features);
        fp8_dequantize_row_slice(
            &self.data,
            self.scales.as_ref(),
            self.in_features,
            self.block_r,
            self.block_c,
            r,
            dst,
        );
    }

    /// Dequantize the full matrix to row-major FP32 `[out_features * in_features]`.
    pub fn dequantize_all_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_features * self.in_features];
        for r in 0..self.out_features {
            let dst = &mut out[r * self.in_features..(r + 1) * self.in_features];
            self.dequantize_row(r, dst);
        }
        out
    }

    /// Single-row dot product `dot(W[r], x)` using SIMD FMA.
    #[inline]
    pub fn matvec_row_single(&self, r: usize, x: &[f32]) -> f32 {
        debug_assert!(r < self.out_features);
        fp8_matvec_row_single_slice(
            &self.data,
            self.scales.as_ref(),
            self.in_features,
            self.block_r,
            self.block_c,
            r,
            x,
        )
    }

    /// 4-row register-tiled SIMD matrix-vector product for rows `row_start..row_start + out.len()`.
    /// Shares every `x` cache line (and block scale when `block_r >= 4`) across 4 output rows!
    #[inline]
    pub fn matvec_row_range(&self, x: &[f32], row_start: usize, out: &mut [f32]) {
        fp8_matvec_row_range_slice(
            &self.data,
            self.scales.as_ref(),
            self.out_features,
            self.in_features,
            self.block_r,
            self.block_c,
            x,
            row_start,
            out,
        );
    }

    /// Sparse-column matrix-vector product for CATS activation sparsity:
    /// evaluates ONLY columns in `active_cols` (sorted ascending).
    #[inline]
    pub fn matvec_sparse_cols(&self, x: &[f32], active_cols: &[usize], out: &mut [f32]) {
        fp8_matvec_sparse_cols_slice(
            &self.data,
            self.scales.as_ref(),
            self.out_features,
            self.in_features,
            self.block_r,
            self.block_c,
            x,
            active_cols,
            out,
        );
    }

    /// Single-row matrix-vector product `out = W @ x` (`out[r] = dot(W[r], x)`).
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_row_range(x, 0, out);
    }

    /// Batched `Y[m, out] = X[m, in] @ W^T` (with optional accumulate `add_c`).
    /// For `m >= 4`, dequantizes L2-resident 64-row panels and dispatches to
    /// [`crate::blas::sgemm_nt`] (Apple Silicon AMX `cblas_sgemm` on macOS!).
    #[inline]
    pub fn matmul(&self, x: &[f32], m: usize, out: &mut [f32], add_c: bool) {
        fp8_matmul_nt_slice(
            &self.data,
            self.scales.as_ref(),
            self.out_features,
            self.in_features,
            self.block_r,
            self.block_c,
            x,
            m,
            out,
            add_c,
        );
    }
}

// ============================================================================
// Zero-Copy Slice-Backed FP8 SIMD & AMX BLAS Kernels
// ============================================================================

/// Zero-copy slice-backed FP8 row dequantization into `dst[0..in_features]`.
#[allow(clippy::too_many_arguments)]
pub fn fp8_dequantize_row_slice(
    data: &[u8],
    scales: Fp8BlockScalesRef<'_>,
    in_features: usize,
    block_r: usize,
    block_c: usize,
    r: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), in_features);
    let br = block_r.max(1);
    let bc = block_c.max(1);
    let scale_cols = in_features.div_ceil(bc);
    let lut = e4m3_lut();
    let row = &data[r * in_features..(r + 1) * in_features];
    let sr = r / br;
    let scale_base = sr * scale_cols;
    let mut c = 0usize;
    let mut sc = 0usize;
    while c < in_features {
        let c_end = (c + bc).min(in_features);
        let s = scales.get_f32(scale_base + sc);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let sv = vdupq_n_f32(s);
            let mut j = c;
            while j + 4 <= c_end {
                let w4 = [
                    *lut.get_unchecked(*row.get_unchecked(j) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 1) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 2) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 3) as usize),
                ];
                vst1q_f32(dst.as_mut_ptr().add(j), vmulq_f32(vld1q_f32(w4.as_ptr()), sv));
                j += 4;
            }
            while j < c_end {
                *dst.get_unchecked_mut(j) = *lut.get_unchecked(*row.get_unchecked(j) as usize) * s;
                j += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for j in c..c_end {
                dst[j] = lut[row[j] as usize] * s;
            }
        }
        c = c_end;
        sc += 1;
    }
}

/// Zero-copy slice-backed FP8 single-row dot product `dot(W[r], x)` using SIMD FMA.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fp8_matvec_row_single_slice(
    data: &[u8],
    scales: Fp8BlockScalesRef<'_>,
    in_features: usize,
    block_r: usize,
    block_c: usize,
    r: usize,
    x: &[f32],
) -> f32 {
    debug_assert_eq!(x.len(), in_features);
    let br = block_r.max(1);
    let bc = block_c.max(1);
    let scale_cols = in_features.div_ceil(bc);
    let lut = e4m3_lut();
    let row = &data[r * in_features..(r + 1) * in_features];
    let scale_base = (r / br) * scale_cols;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut total_v = vdupq_n_f32(0.0);
        let mut total_tail = 0.0f32;
        let x_ptr = x.as_ptr();
        let mut c = 0usize;
        let mut sc = 0usize;
        while c < in_features {
            let c_end = (c + bc).min(in_features);
            let s = scales.get_f32(scale_base + sc);
            let mut blk_v = vdupq_n_f32(0.0);
            let mut j = c;
            while j + 4 <= c_end {
                let w4 = [
                    *lut.get_unchecked(*row.get_unchecked(j) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 1) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 2) as usize),
                    *lut.get_unchecked(*row.get_unchecked(j + 3) as usize),
                ];
                blk_v = vfmaq_f32(blk_v, vld1q_f32(w4.as_ptr()), vld1q_f32(x_ptr.add(j)));
                j += 4;
            }
            total_v = vfmaq_f32(total_v, blk_v, vdupq_n_f32(s));
            let mut blk_tail = 0.0f32;
            while j < c_end {
                blk_tail += *lut.get_unchecked(*row.get_unchecked(j) as usize) * *x_ptr.add(j);
                j += 1;
            }
            total_tail += blk_tail * s;
            c = c_end;
            sc += 1;
        }
        vaddvq_f32(total_v) + total_tail
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut total = 0.0f32;
        let mut c = 0usize;
        let mut sc = 0usize;
        while c < in_features {
            let c_end = (c + bc).min(in_features);
            let s = scales.get_f32(scale_base + sc);
            let mut blk = 0.0f32;
            for j in c..c_end {
                blk += lut[row[j] as usize] * x[j];
            }
            total += blk * s;
            c = c_end;
            sc += 1;
        }
        total
    }
}

/// Zero-copy slice-backed 4-row register-tiled FP8 SIMD matrix-vector product
/// for rows `r_start..r_start + out_slice.len()`.
#[allow(clippy::too_many_arguments)]
pub fn fp8_matvec_row_range_slice(
    data: &[u8],
    scales: Fp8BlockScalesRef<'_>,
    out_features: usize,
    in_features: usize,
    block_r: usize,
    block_c: usize,
    x: &[f32],
    r_start: usize,
    out_slice: &mut [f32],
) {
    let count = out_slice.len();
    debug_assert_eq!(x.len(), in_features);
    debug_assert!(r_start + count <= out_features);
    if count == 0 {
        return;
    }
    let br = block_r.max(1);
    let bc = block_c.max(1);
    let scale_cols = in_features.div_ceil(bc);
    let lut = e4m3_lut();
    let in_f = in_features;
    let mut local = 0usize;

    while local + 4 <= count {
        let r0 = r_start + local;
        let same_scale_row = (r0 / br) == ((r0 + 3) / br);
        let row0 = &data[r0 * in_f..(r0 + 1) * in_f];
        let row1 = &data[(r0 + 1) * in_f..(r0 + 2) * in_f];
        let row2 = &data[(r0 + 2) * in_f..(r0 + 3) * in_f];
        let row3 = &data[(r0 + 3) * in_f..(r0 + 4) * in_f];
        let sb0 = (r0 / br) * scale_cols;
        let sb1 = ((r0 + 1) / br) * scale_cols;
        let sb2 = ((r0 + 2) / br) * scale_cols;
        let sb3 = ((r0 + 3) / br) * scale_cols;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut t0 = vdupq_n_f32(0.0);
            let mut t1 = vdupq_n_f32(0.0);
            let mut t2 = vdupq_n_f32(0.0);
            let mut t3 = vdupq_n_f32(0.0);
            let (mut s0_tail, mut s1_tail, mut s2_tail, mut s3_tail) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let x_ptr = x.as_ptr();
            let mut c = 0usize;
            let mut sc = 0usize;
            while c < in_f {
                let c_end = (c + bc).min(in_f);
                let sc0 = scales.get_f32(sb0 + sc);
                let (sc1, sc2, sc3) = if same_scale_row {
                    (sc0, sc0, sc0)
                } else {
                    (
                        scales.get_f32(sb1 + sc),
                        scales.get_f32(sb2 + sc),
                        scales.get_f32(sb3 + sc),
                    )
                };
                let mut b0 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);
                let mut j = c;
                while j + 4 <= c_end {
                    let vx = vld1q_f32(x_ptr.add(j));
                    let w0 = [
                        *lut.get_unchecked(*row0.get_unchecked(j) as usize),
                        *lut.get_unchecked(*row0.get_unchecked(j + 1) as usize),
                        *lut.get_unchecked(*row0.get_unchecked(j + 2) as usize),
                        *lut.get_unchecked(*row0.get_unchecked(j + 3) as usize),
                    ];
                    let w1 = [
                        *lut.get_unchecked(*row1.get_unchecked(j) as usize),
                        *lut.get_unchecked(*row1.get_unchecked(j + 1) as usize),
                        *lut.get_unchecked(*row1.get_unchecked(j + 2) as usize),
                        *lut.get_unchecked(*row1.get_unchecked(j + 3) as usize),
                    ];
                    let w2 = [
                        *lut.get_unchecked(*row2.get_unchecked(j) as usize),
                        *lut.get_unchecked(*row2.get_unchecked(j + 1) as usize),
                        *lut.get_unchecked(*row2.get_unchecked(j + 2) as usize),
                        *lut.get_unchecked(*row2.get_unchecked(j + 3) as usize),
                    ];
                    let w3 = [
                        *lut.get_unchecked(*row3.get_unchecked(j) as usize),
                        *lut.get_unchecked(*row3.get_unchecked(j + 1) as usize),
                        *lut.get_unchecked(*row3.get_unchecked(j + 2) as usize),
                        *lut.get_unchecked(*row3.get_unchecked(j + 3) as usize),
                    ];
                    b0 = vfmaq_f32(b0, vld1q_f32(w0.as_ptr()), vx);
                    b1 = vfmaq_f32(b1, vld1q_f32(w1.as_ptr()), vx);
                    b2 = vfmaq_f32(b2, vld1q_f32(w2.as_ptr()), vx);
                    b3 = vfmaq_f32(b3, vld1q_f32(w3.as_ptr()), vx);
                    j += 4;
                }
                t0 = vfmaq_f32(t0, b0, vdupq_n_f32(sc0));
                t1 = vfmaq_f32(t1, b1, vdupq_n_f32(sc1));
                t2 = vfmaq_f32(t2, b2, vdupq_n_f32(sc2));
                t3 = vfmaq_f32(t3, b3, vdupq_n_f32(sc3));
                let (mut bt0, mut bt1, mut bt2, mut bt3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                while j < c_end {
                    let xv = *x_ptr.add(j);
                    bt0 += *lut.get_unchecked(*row0.get_unchecked(j) as usize) * xv;
                    bt1 += *lut.get_unchecked(*row1.get_unchecked(j) as usize) * xv;
                    bt2 += *lut.get_unchecked(*row2.get_unchecked(j) as usize) * xv;
                    bt3 += *lut.get_unchecked(*row3.get_unchecked(j) as usize) * xv;
                    j += 1;
                }
                s0_tail += bt0 * sc0;
                s1_tail += bt1 * sc1;
                s2_tail += bt2 * sc2;
                s3_tail += bt3 * sc3;
                c = c_end;
                sc += 1;
            }
            out_slice[local] = vaddvq_f32(t0) + s0_tail;
            out_slice[local + 1] = vaddvq_f32(t1) + s1_tail;
            out_slice[local + 2] = vaddvq_f32(t2) + s2_tail;
            out_slice[local + 3] = vaddvq_f32(t3) + s3_tail;
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut c = 0usize;
            let mut sc = 0usize;
            while c < in_f {
                let c_end = (c + bc).min(in_f);
                let sc0 = scales.get_f32(sb0 + sc);
                let (sc1, sc2, sc3) = if same_scale_row {
                    (sc0, sc0, sc0)
                } else {
                    (
                        scales.get_f32(sb1 + sc),
                        scales.get_f32(sb2 + sc),
                        scales.get_f32(sb3 + sc),
                    )
                };
                let (mut b0, mut b1, mut b2, mut b3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for j in c..c_end {
                    let xv = x[j];
                    b0 += lut[row0[j] as usize] * xv;
                    b1 += lut[row1[j] as usize] * xv;
                    b2 += lut[row2[j] as usize] * xv;
                    b3 += lut[row3[j] as usize] * xv;
                }
                t0 += b0 * sc0;
                t1 += b1 * sc1;
                t2 += b2 * sc2;
                t3 += b3 * sc3;
                c = c_end;
                sc += 1;
            }
            out_slice[local] = t0;
            out_slice[local + 1] = t1;
            out_slice[local + 2] = t2;
            out_slice[local + 3] = t3;
        }

        local += 4;
    }

    while local < count {
        out_slice[local] = fp8_matvec_row_single_slice(data, scales, in_features, br, bc, r_start + local, x);
        local += 1;
    }
}

/// Zero-copy slice-backed sparse-column FP8 matrix-vector product for CATS activation sparsity.
#[allow(clippy::too_many_arguments)]
pub fn fp8_matvec_sparse_cols_slice(
    data: &[u8],
    scales: Fp8BlockScalesRef<'_>,
    out_features: usize,
    in_features: usize,
    block_r: usize,
    block_c: usize,
    x: &[f32],
    active_cols: &[usize],
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), in_features);
    debug_assert_eq!(out.len(), out_features);
    if active_cols.is_empty() {
        out.fill(0.0);
        return;
    }
    let br = block_r.max(1);
    let bc = block_c.max(1);
    let scale_cols = in_features.div_ceil(bc);
    let lut = e4m3_lut();
    for (r, dst) in out.iter_mut().enumerate().take(out_features) {
        let row = &data[r * in_features..(r + 1) * in_features];
        let scale_base = (r / br) * scale_cols;
        let mut acc = 0.0f32;
        for &j in active_cols {
            let s = scales.get_f32(scale_base + j / bc);
            acc += (lut[row[j] as usize] * s) * x[j];
        }
        *dst = acc;
    }
}

/// Zero-copy slice-backed batched `Y[seq, out] = X[seq, in] @ W^T` (with optional accumulate `add_c`).
/// For `seq >= 4`, dequantizes L2-resident 64-row panels and dispatches to
/// [`crate::blas::sgemm_nt`] (Apple Silicon AMX `cblas_sgemm` on macOS!).
#[allow(clippy::too_many_arguments)]
pub fn fp8_matmul_nt_slice(
    data: &[u8],
    scales: Fp8BlockScalesRef<'_>,
    out_features: usize,
    in_features: usize,
    block_r: usize,
    block_c: usize,
    x: &[f32],
    seq: usize,
    out: &mut [f32],
    add_c: bool,
) {
    debug_assert_eq!(x.len(), seq * in_features);
    debug_assert_eq!(out.len(), seq * out_features);
    if seq == 0 || out_features == 0 || in_features == 0 {
        if !add_c {
            out.fill(0.0);
        }
        return;
    }
    if seq >= 4 && out_features >= 16 && in_features >= 16 {
        let panel_cap = BLAS_PANEL_ROWS.min(out_features);
        let mut panel = vec![0.0f32; panel_cap * in_features];
        let beta = if add_c { 1.0 } else { 0.0 };
        let mut row0 = 0usize;
        while row0 < out_features {
            let rows = (out_features - row0).min(panel_cap);
            for local in 0..rows {
                let dst = &mut panel[local * in_features..(local + 1) * in_features];
                fp8_dequantize_row_slice(data, scales, in_features, block_r, block_c, row0 + local, dst);
            }
            crate::blas::sgemm_nt(
                seq,
                rows,
                in_features,
                1.0,
                x,
                in_features,
                &panel[..rows * in_features],
                in_features,
                beta,
                &mut out[row0..],
                out_features,
            );
            row0 += rows;
        }
        return;
    }

    let mut tmp = if add_c {
        vec![0.0f32; out_features]
    } else {
        Vec::new()
    };
    for row_idx in 0..seq {
        let x_row = &x[row_idx * in_features..(row_idx + 1) * in_features];
        let y_row = &mut out[row_idx * out_features..(row_idx + 1) * out_features];
        if add_c {
            fp8_matvec_row_range_slice(
                data,
                scales,
                out_features,
                in_features,
                block_r,
                block_c,
                x_row,
                0,
                &mut tmp,
            );
            for (y, &t) in y_row.iter_mut().zip(tmp.iter()) {
                *y += t;
            }
        } else {
            fp8_matvec_row_range_slice(
                data,
                scales,
                out_features,
                in_features,
                block_r,
                block_c,
                x_row,
                0,
                y_row,
            );
        }
    }
}

/// Compact OCP MXFP4 (`E2M1` packed 2 values/byte + block-32 `UE8M0` scales) linear weight store.
///
/// Layout:
/// - `packed`: `[out_features, in_features / 2]` (`u8`, low nibble = even col, high nibble = odd col)
/// - `scales`: `[out_features, ceil(in_features / 32)]` (`u8`, `UE8M0`)
#[derive(Debug, Clone)]
pub struct MxFp4WeightStore {
    pub packed: Vec<u8>,
    pub scales: Vec<u8>,
    pub out_features: usize,
    pub in_features: usize,
    pub packed_cols: usize,
    pub scale_cols: usize,
}

impl MxFp4WeightStore {
    /// Construct from raw safetensors packed MXFP4 bytes and `UE8M0` block-32 scales.
    pub fn from_raw(
        packed: Vec<u8>,
        scales: Vec<u8>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        if !in_features.is_multiple_of(2) {
            return Err(format!(
                "MXFP4 in_features ({in_features}) must be even for 2-per-byte packing"
            ));
        }
        let packed_cols = in_features / 2;
        let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
        let expected_packed = out_features
            .checked_mul(packed_cols)
            .ok_or_else(|| "MXFP4 packed shape overflow".to_string())?;
        let expected_scales = out_features
            .checked_mul(scale_cols)
            .ok_or_else(|| "MXFP4 scales shape overflow".to_string())?;
        if packed.len() != expected_packed {
            return Err(format!(
                "MXFP4 packed byte length {} != {}x{} ({expected_packed})",
                packed.len(),
                out_features,
                packed_cols
            ));
        }
        if scales.len() != expected_scales {
            return Err(format!(
                "MXFP4 scale byte length {} != {}x{} ({expected_scales})",
                scales.len(),
                out_features,
                scale_cols
            ));
        }
        Ok(Self {
            packed,
            scales,
            out_features,
            in_features,
            packed_cols,
            scale_cols,
        })
    }

    /// Quantize a row-major FP32 matrix `[out_features, in_features]` into OCP MXFP4 + UE8M0.
    pub fn quantize_from_f32(weights: &[f32], out_features: usize, in_features: usize) -> Self {
        assert_eq!(weights.len(), out_features * in_features);
        assert!(in_features.is_multiple_of(2));
        let packed_cols = in_features / 2;
        let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
        let mut packed = vec![0u8; out_features * packed_cols];
        let mut scales = vec![127u8; out_features * scale_cols];

        for r in 0..out_features {
            let src = &weights[r * in_features..(r + 1) * in_features];
            let dst_p = &mut packed[r * packed_cols..(r + 1) * packed_cols];
            let dst_s = &mut scales[r * scale_cols..(r + 1) * scale_cols];
            for blk in 0..scale_cols {
                let c0 = blk * MXFP4_BLOCK_SIZE;
                let c1 = (c0 + MXFP4_BLOCK_SIZE).min(in_features);
                let mut max_abs = 0.0f32;
                for &v in &src[c0..c1] {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let e = if max_abs > 0.0 {
                    f32_to_ue8m0_ceil(max_abs / 6.0)
                } else {
                    127
                };
                dst_s[blk] = e;
                let eff_scale = ue8m0_to_f32(e);
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
                let mut c = c0;
                while c < c1 {
                    let lo = f32_to_e2m1(src[c] * inv_scale);
                    let hi = if c + 1 < c1 {
                        f32_to_e2m1(src[c + 1] * inv_scale)
                    } else {
                        0
                    };
                    dst_p[c / 2] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    c += 2;
                }
            }
        }

        Self {
            packed,
            scales,
            out_features,
            in_features,
            packed_cols,
            scale_cols,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.scales.len()
    }

    /// Dequantize row `r` into `dst[0..in_features]`.
    /// On AArch64, decodes 32 weights per block in 2× 1-cycle `vqtbl1q_s8` instructions!
    #[inline]
    pub fn dequantize_row(&self, r: usize, dst: &mut [f32]) {
        debug_assert!(r < self.out_features);
        mxfp4_dequantize_row_slice(&self.packed, &self.scales, self.in_features, r, dst);
    }

    /// Dequantize the full matrix to row-major FP32 `[out_features * in_features]`.
    pub fn dequantize_all_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_features * self.in_features];
        for r in 0..self.out_features {
            let dst = &mut out[r * self.in_features..(r + 1) * self.in_features];
            self.dequantize_row(r, dst);
        }
        out
    }

    /// Scalar reference single-row MXFP4 dot product (used for tail blocks & fallback).
    #[inline]
    #[allow(dead_code)]
    fn matvec_row_scalar(&self, r: usize, x: &[f32]) -> f32 {
        mxfp4_matvec_row_scalar_slice(&self.packed, &self.scales, self.in_features, r, x)
    }

    /// Single-row MXFP4 dot product `dot(W[r], x)` with 1-cycle NEON `vqtbl1q_s8` /
    /// AVX2 `_mm_shuffle_epi8` vector decoding.
    #[inline]
    pub fn matvec_row_single(&self, r: usize, x: &[f32]) -> f32 {
        debug_assert!(r < self.out_features);
        mxfp4_matvec_row_single_slice(&self.packed, &self.scales, self.in_features, r, x)
    }

    /// 2-row register-tiled SIMD matrix-vector product for rows `row_start..row_start + out.len()`.
    #[inline]
    pub fn matvec_row_range(&self, x: &[f32], row_start: usize, out: &mut [f32]) {
        mxfp4_matvec_row_range_slice(
            &self.packed,
            &self.scales,
            self.out_features,
            self.in_features,
            x,
            row_start,
            out,
        );
    }

    /// Sparse-column matrix-vector product for CATS activation sparsity.
    #[inline]
    pub fn matvec_sparse_cols(&self, x: &[f32], active_cols: &[usize], out: &mut [f32]) {
        mxfp4_matvec_sparse_cols_slice(
            &self.packed,
            &self.scales,
            self.out_features,
            self.in_features,
            x,
            active_cols,
            out,
        );
    }

    /// Single-row matrix-vector product `out = W @ x`.
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_row_range(x, 0, out);
    }

    /// Batched `Y[m, out] = X[m, in] @ W^T` (with optional accumulate `add_c`).
    /// For `m >= 4`, NEON-dequantizes L2-resident 64-row panels and dispatches to
    /// [`crate::blas::sgemm_nt`] (Apple Silicon AMX `cblas_sgemm` on macOS!).
    #[inline]
    pub fn matmul(&self, x: &[f32], m: usize, out: &mut [f32], add_c: bool) {
        mxfp4_matmul_nt_slice(
            &self.packed,
            &self.scales,
            self.out_features,
            self.in_features,
            x,
            m,
            out,
            add_c,
        );
    }
}

// ============================================================================
// Zero-Copy Slice-Backed MXFP4 SIMD & AMX BLAS Kernels
// ============================================================================

/// Zero-copy slice-backed MXFP4 row dequantization into `dst[0..in_features]`.
/// On AArch64, decodes 32 weights per block in 2× 1-cycle `vqtbl1q_s8` instructions!
pub fn mxfp4_dequantize_row_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), in_features);
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
    let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);
        let full_blks = in_features / MXFP4_BLOCK_SIZE;
        let p_ptr = p_row.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        for blk in 0..full_blks {
            let sv = vdupq_n_f32(ue8m0_to_f32(*s_row.get_unchecked(blk)) * 0.5);
            let raw = vld1q_u8(p_ptr.add(blk * 16));
            let lo_i8 = vqtbl1q_s8(lut, vandq_u8(raw, mask_0f));
            let hi_i8 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let w0_15 = vzip1q_s8(lo_i8, hi_i8);
            let w16_31 = vzip2q_s8(lo_i8, hi_i8);

            let a_lo = vmovl_s8(vget_low_s8(w0_15));
            let a_hi = vmovl_s8(vget_high_s8(w0_15));
            let b_lo = vmovl_s8(vget_low_s8(w16_31));
            let b_hi = vmovl_s8(vget_high_s8(w16_31));

            let base = d_ptr.add(blk * 32);
            vst1q_f32(base, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), sv));
            vst1q_f32(base.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo))), sv));
            vst1q_f32(base.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))), sv));
            vst1q_f32(base.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi))), sv));
            vst1q_f32(base.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo))), sv));
            vst1q_f32(base.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo))), sv));
            vst1q_f32(base.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi))), sv));
            vst1q_f32(base.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi))), sv));
        }
        if full_blks < scale_cols {
            let s = ue8m0_to_f32(s_row[full_blks]);
            let mut c = full_blks * MXFP4_BLOCK_SIZE;
            while c < in_features {
                let byte = p_row[c / 2];
                dst[c] = E2M1_LUT[(byte & 0x0F) as usize] * s;
                if c + 1 < in_features {
                    dst[c + 1] = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * s;
                }
                c += 2;
            }
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    for (blk, &se) in s_row.iter().enumerate() {
        let s = ue8m0_to_f32(se);
        let c0 = blk * MXFP4_BLOCK_SIZE;
        let c1 = (c0 + MXFP4_BLOCK_SIZE).min(in_features);
        let mut c = c0;
        while c < c1 {
            let byte = p_row[c / 2];
            dst[c] = E2M1_LUT[(byte & 0x0F) as usize] * s;
            if c + 1 < c1 {
                dst[c + 1] = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * s;
            }
            c += 2;
        }
    }
}

#[inline]
fn mxfp4_matvec_row_scalar_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r: usize,
    x: &[f32],
) -> f32 {
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
    let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
    let mut total = 0.0f32;
    for (blk, &se) in s_row.iter().enumerate() {
        let s = ue8m0_to_f32(se);
        let c0 = blk * MXFP4_BLOCK_SIZE;
        let c1 = (c0 + MXFP4_BLOCK_SIZE).min(in_features);
        let mut acc = 0.0f32;
        let mut c = c0;
        while c + 1 < c1 {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c]
                + E2M1_LUT[((byte >> 4) & 0x0F) as usize] * x[c + 1];
            c += 2;
        }
        if c < c1 {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c];
        }
        total += acc * s;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mxfp4_matvec_row_neon_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r: usize,
    x: &[f32],
) -> f32 {
    use std::arch::aarch64::*;
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
    let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
    let full_blks = in_features / MXFP4_BLOCK_SIZE;

    let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
    let mask_0f = vdupq_n_u8(0x0F);
    let mut total_v = vdupq_n_f32(0.0);
    let p_ptr = p_row.as_ptr();
    let x_ptr = x.as_ptr();

    for blk in 0..full_blks {
        let raw = vld1q_u8(p_ptr.add(blk * 16));
        let lo_i8 = vqtbl1q_s8(lut, vandq_u8(raw, mask_0f));
        let hi_i8 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
        let w0_15 = vzip1q_s8(lo_i8, hi_i8);
        let w16_31 = vzip2q_s8(lo_i8, hi_i8);

        let a_lo = vmovl_s8(vget_low_s8(w0_15));
        let a_hi = vmovl_s8(vget_high_s8(w0_15));
        let b_lo = vmovl_s8(vget_low_s8(w16_31));
        let b_hi = vmovl_s8(vget_high_s8(w16_31));

        let xb = x_ptr.add(blk * 32);
        let mut acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), vld1q_f32(xb));
        let mut acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo))), vld1q_f32(xb.add(4)));
        let mut acc2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))), vld1q_f32(xb.add(8)));
        let mut acc3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi))), vld1q_f32(xb.add(12)));

        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo))), vld1q_f32(xb.add(16)));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo))), vld1q_f32(xb.add(20)));
        acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi))), vld1q_f32(xb.add(24)));
        acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi))), vld1q_f32(xb.add(28)));

        let bsum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        let sv = vdupq_n_f32(ue8m0_to_f32(*s_row.get_unchecked(blk)) * 0.5);
        total_v = vfmaq_f32(total_v, bsum, sv);
    }

    let mut total = vaddvq_f32(total_v);
    if full_blks < scale_cols {
        let s = ue8m0_to_f32(s_row[full_blks]);
        let mut acc = 0.0f32;
        let mut c = full_blks * MXFP4_BLOCK_SIZE;
        while c + 1 < in_features {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c]
                + E2M1_LUT[((byte >> 4) & 0x0F) as usize] * x[c + 1];
            c += 2;
        }
        if c < in_features {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c];
        }
        total += acc * s;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mxfp4_matvec_2rows_neon_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    let p0 = packed.as_ptr().add(r0 * packed_cols);
    let p1 = packed.as_ptr().add(r1 * packed_cols);
    let s0 = scales.as_ptr().add(r0 * scale_cols);
    let s1 = scales.as_ptr().add(r1 * scale_cols);
    let full_blks = in_features / MXFP4_BLOCK_SIZE;

    let lut = vld1q_s8(E2M1_X2_I8.as_ptr());
    let mask_0f = vdupq_n_u8(0x0F);
    let mut tot0 = vdupq_n_f32(0.0);
    let mut tot1 = vdupq_n_f32(0.0);
    let x_ptr = x.as_ptr();

    for blk in 0..full_blks {
        let xb = x_ptr.add(blk * 32);
        let x0 = vld1q_f32(xb);
        let x1 = vld1q_f32(xb.add(4));
        let x2 = vld1q_f32(xb.add(8));
        let x3 = vld1q_f32(xb.add(12));
        let x4 = vld1q_f32(xb.add(16));
        let x5 = vld1q_f32(xb.add(20));
        let x6 = vld1q_f32(xb.add(24));
        let x7 = vld1q_f32(xb.add(28));

        // Row 0
        {
            let raw = vld1q_u8(p0.add(blk * 16));
            let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_0f));
            let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let w_a = vzip1q_s8(lo, hi);
            let w_b = vzip2q_s8(lo, hi);
            let a_lo = vmovl_s8(vget_low_s8(w_a));
            let a_hi = vmovl_s8(vget_high_s8(w_a));
            let b_lo = vmovl_s8(vget_low_s8(w_b));
            let b_hi = vmovl_s8(vget_high_s8(w_b));

            let mut c0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), x0);
            let mut c1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo))), x1);
            let mut c2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))), x2);
            let mut c3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi))), x3);
            c0 = vfmaq_f32(c0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo))), x4);
            c1 = vfmaq_f32(c1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo))), x5);
            c2 = vfmaq_f32(c2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi))), x6);
            c3 = vfmaq_f32(c3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi))), x7);
            let bsum = vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3));
            tot0 = vfmaq_f32(tot0, bsum, vdupq_n_f32(ue8m0_to_f32(*s0.add(blk)) * 0.5));
        }
        // Row 1 (reuses x0..x7 from NEON registers!)
        {
            let raw = vld1q_u8(p1.add(blk * 16));
            let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_0f));
            let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let w_a = vzip1q_s8(lo, hi);
            let w_b = vzip2q_s8(lo, hi);
            let a_lo = vmovl_s8(vget_low_s8(w_a));
            let a_hi = vmovl_s8(vget_high_s8(w_a));
            let b_lo = vmovl_s8(vget_low_s8(w_b));
            let b_hi = vmovl_s8(vget_high_s8(w_b));

            let mut c0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), x0);
            let mut c1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo))), x1);
            let mut c2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))), x2);
            let mut c3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi))), x3);
            c0 = vfmaq_f32(c0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo))), x4);
            c1 = vfmaq_f32(c1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo))), x5);
            c2 = vfmaq_f32(c2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi))), x6);
            c3 = vfmaq_f32(c3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi))), x7);
            let bsum = vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3));
            tot1 = vfmaq_f32(tot1, bsum, vdupq_n_f32(ue8m0_to_f32(*s1.add(blk)) * 0.5));
        }
    }

    let mut y0 = vaddvq_f32(tot0);
    let mut y1 = vaddvq_f32(tot1);
    if full_blks < scale_cols {
        let sc0 = ue8m0_to_f32(*s0.add(full_blks));
        let sc1 = ue8m0_to_f32(*s1.add(full_blks));
        let (mut a0, mut a1) = (0.0f32, 0.0f32);
        let mut c = full_blks * MXFP4_BLOCK_SIZE;
        while c + 1 < in_features {
            let b0 = *p0.add(c / 2);
            let b1 = *p1.add(c / 2);
            let xc0 = *x_ptr.add(c);
            let xc1 = *x_ptr.add(c + 1);
            a0 += E2M1_LUT[(b0 & 0x0F) as usize] * xc0
                + E2M1_LUT[((b0 >> 4) & 0x0F) as usize] * xc1;
            a1 += E2M1_LUT[(b1 & 0x0F) as usize] * xc0
                + E2M1_LUT[((b1 >> 4) & 0x0F) as usize] * xc1;
            c += 2;
        }
        if c < in_features {
            let xc = *x_ptr.add(c);
            a0 += E2M1_LUT[(*p0.add(c / 2) & 0x0F) as usize] * xc;
            a1 += E2M1_LUT[(*p1.add(c / 2) & 0x0F) as usize] * xc;
        }
        y0 += a0 * sc0;
        y1 += a1 * sc1;
    }
    (y0, y1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mxfp4_matvec_row_avx2_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r: usize,
    x: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
    let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
    let full_blks = in_features / MXFP4_BLOCK_SIZE;

    let lut = _mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut total_v = _mm256_setzero_ps();
    let p_ptr = p_row.as_ptr();
    let x_ptr = x.as_ptr();

    for blk in 0..full_blks {
        let raw = _mm_loadu_si128(p_ptr.add(blk * 16) as *const __m128i);
        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_0f));
        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f));
        let w0_15 = _mm_unpacklo_epi8(lo, hi);
        let w16_31 = _mm_unpackhi_epi8(lo, hi);

        let wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15));
        let wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w0_15)));
        let wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31));
        let wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w16_31)));

        let xb = x_ptr.add(blk * 32);
        let mut acc0 = _mm256_mul_ps(wf0, _mm256_loadu_ps(xb));
        let mut acc1 = _mm256_mul_ps(wf1, _mm256_loadu_ps(xb.add(8)));
        acc0 = _mm256_fmadd_ps(wf2, _mm256_loadu_ps(xb.add(16)), acc0);
        acc1 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(xb.add(24)), acc1);
        let bsum = _mm256_add_ps(acc0, acc1);
        let sv = _mm256_set1_ps(ue8m0_to_f32(*s_row.get_unchecked(blk)) * 0.5);
        total_v = _mm256_fmadd_ps(bsum, sv, total_v);
    }

    let hi128 = _mm256_extractf128_ps(total_v, 1);
    let lo128 = _mm256_castps256_ps128(total_v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    if full_blks < scale_cols {
        let s = ue8m0_to_f32(s_row[full_blks]);
        let mut acc = 0.0f32;
        let mut c = full_blks * MXFP4_BLOCK_SIZE;
        while c + 1 < in_features {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c]
                + E2M1_LUT[((byte >> 4) & 0x0F) as usize] * x[c + 1];
            c += 2;
        }
        if c < in_features {
            let byte = p_row[c / 2];
            acc += E2M1_LUT[(byte & 0x0F) as usize] * x[c];
        }
        total += acc * s;
    }
    total
}

/// Zero-copy slice-backed single-row MXFP4 dot product `dot(W[r], x)` with 1-cycle
/// NEON `vqtbl1q_s8` / AVX2 `_mm_shuffle_epi8` vector decoding.
#[inline]
pub fn mxfp4_matvec_row_single_slice(
    packed: &[u8],
    scales: &[u8],
    in_features: usize,
    r: usize,
    x: &[f32],
) -> f32 {
    debug_assert_eq!(x.len(), in_features);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        return mxfp4_matvec_row_neon_slice(packed, scales, in_features, r, x);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { mxfp4_matvec_row_avx2_slice(packed, scales, in_features, r, x) };
        }
    }

    #[allow(unreachable_code)]
    mxfp4_matvec_row_scalar_slice(packed, scales, in_features, r, x)
}

/// Zero-copy slice-backed 2-row register-tiled MXFP4 SIMD matrix-vector product
/// for rows `r_start..r_start + out_slice.len()`.
pub fn mxfp4_matvec_row_range_slice(
    packed: &[u8],
    scales: &[u8],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    r_start: usize,
    out_slice: &mut [f32],
) {
    let count = out_slice.len();
    debug_assert_eq!(x.len(), in_features);
    debug_assert!(r_start + count <= out_features);
    if count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let mut local = 0usize;
        while local + 2 <= count {
            let (y0, y1) = unsafe {
                mxfp4_matvec_2rows_neon_slice(
                    packed,
                    scales,
                    in_features,
                    r_start + local,
                    r_start + local + 1,
                    x,
                )
            };
            out_slice[local] = y0;
            out_slice[local + 1] = y1;
            local += 2;
        }
        if local < count {
            out_slice[local] = unsafe {
                mxfp4_matvec_row_neon_slice(packed, scales, in_features, r_start + local, x)
            };
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    for (local, dst) in out_slice.iter_mut().enumerate() {
        *dst = mxfp4_matvec_row_single_slice(packed, scales, in_features, r_start + local, x);
    }
}

/// Zero-copy slice-backed sparse-column MXFP4 matrix-vector product for CATS activation sparsity.
pub fn mxfp4_matvec_sparse_cols_slice(
    packed: &[u8],
    scales: &[u8],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    active_cols: &[usize],
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), in_features);
    debug_assert_eq!(out.len(), out_features);
    if active_cols.is_empty() {
        out.fill(0.0);
        return;
    }
    let packed_cols = in_features / 2;
    let scale_cols = in_features.div_ceil(MXFP4_BLOCK_SIZE);
    for (r, dst) in out.iter_mut().enumerate().take(out_features) {
        let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        let mut acc = 0.0f32;
        for &j in active_cols {
            let byte = p_row[j >> 1];
            let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
            let s = ue8m0_to_f32(s_row[j >> 5]);
            acc += (E2M1_LUT[nib as usize] * s) * x[j];
        }
        *dst = acc;
    }
}

/// Zero-copy slice-backed batched `Y[seq, out] = X[seq, in] @ W^T` (with optional accumulate `add_c`).
/// For `seq >= 4`, NEON-dequantizes L2-resident 64-row panels and dispatches to
/// [`crate::blas::sgemm_nt`] (Apple Silicon AMX `cblas_sgemm` on macOS!).
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_matmul_nt_slice(
    packed: &[u8],
    scales: &[u8],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    seq: usize,
    out: &mut [f32],
    add_c: bool,
) {
    debug_assert_eq!(x.len(), seq * in_features);
    debug_assert_eq!(out.len(), seq * out_features);
    if seq == 0 || out_features == 0 || in_features == 0 {
        if !add_c {
            out.fill(0.0);
        }
        return;
    }
    if seq >= 4 && out_features >= 16 && in_features >= 16 {
        let panel_cap = BLAS_PANEL_ROWS.min(out_features);
        let mut panel = vec![0.0f32; panel_cap * in_features];
        let beta = if add_c { 1.0 } else { 0.0 };
        let mut row0 = 0usize;
        while row0 < out_features {
            let rows = (out_features - row0).min(panel_cap);
            for local in 0..rows {
                let dst = &mut panel[local * in_features..(local + 1) * in_features];
                mxfp4_dequantize_row_slice(packed, scales, in_features, row0 + local, dst);
            }
            crate::blas::sgemm_nt(
                seq,
                rows,
                in_features,
                1.0,
                x,
                in_features,
                &panel[..rows * in_features],
                in_features,
                beta,
                &mut out[row0..],
                out_features,
            );
            row0 += rows;
        }
        return;
    }

    let mut tmp = if add_c {
        vec![0.0f32; out_features]
    } else {
        Vec::new()
    };
    for row_idx in 0..seq {
        let x_row = &x[row_idx * in_features..(row_idx + 1) * in_features];
        let y_row = &mut out[row_idx * out_features..(row_idx + 1) * out_features];
        if add_c {
            mxfp4_matvec_row_range_slice(
                packed,
                scales,
                out_features,
                in_features,
                x_row,
                0,
                &mut tmp,
            );
            for (y, &t) in y_row.iter_mut().zip(tmp.iter()) {
                *y += t;
            }
        } else {
            mxfp4_matvec_row_range_slice(
                packed,
                scales,
                out_features,
                in_features,
                x_row,
                0,
                y_row,
            );
        }
    }
}

/// Clamped SwiGLU activation (`swiglu_limit` in DeepSeek-V4.1 = `10.0`):
/// `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
/// When `limit <= 0.0` or non-finite, reduces to exact standard SwiGLU `silu(gate) * up`.
#[inline]
pub fn swiglu_clamped_scalar(gate: f32, up: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 && limit.is_finite() {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    let silu_g = g / (1.0 + (-g).exp());
    silu_g * u
}

/// In-place clamped SwiGLU on slices: `out[i] = swiglu_clamped(gate[i], up[i], limit)`.
pub fn swiglu_clamped_slice(gate: &[f32], up: &[f32], out: &mut [f32], limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        *o = swiglu_clamped_scalar(g, u, limit);
    }
}

/// Register-only unrolled 4×4 Birkhoff-Sinkhorn projection (`hc_mult == 4` in DeepSeek-V4.1),
/// matching official `kernel.py::hc_split_sinkhorn_kernel` bit-for-bit:
/// 1. `comb = row_softmax(logits) + eps`
/// 2. `comb = comb / (col_sum(comb) + eps)`
/// 3. Repeat `iters - 1` times: row-normalize with `+ eps`, then col-normalize with `+ eps`.
#[inline]
fn sinkhorn_knopp_4x4(logits: &[f32], iters: usize, eps: f32, out: &mut [f32]) {
    let mut a = [[0.0f32; 4]; 4];
    for r in 0..4 {
        let base = r * 4;
        let mx = logits[base]
            .max(logits[base + 1])
            .max(logits[base + 2])
            .max(logits[base + 3]);
        let e0 = (logits[base] - mx).exp();
        let e1 = (logits[base + 1] - mx).exp();
        let e2 = (logits[base + 2] - mx).exp();
        let e3 = (logits[base + 3] - mx).exp();
        let inv = (e0 + e1 + e2 + e3).recip();
        a[r][0] = e0 * inv + eps;
        a[r][1] = e1 * inv + eps;
        a[r][2] = e2 * inv + eps;
        a[r][3] = e3 * inv + eps;
    }
    // First column normalization completes iteration 0
    for c in 0..4 {
        let inv = (a[0][c] + a[1][c] + a[2][c] + a[3][c] + eps).recip();
        a[0][c] *= inv;
        a[1][c] *= inv;
        a[2][c] *= inv;
        a[3][c] *= inv;
    }
    for _ in 1..iters.max(1) {
        for row in &mut a {
            let inv = (row[0] + row[1] + row[2] + row[3] + eps).recip();
            row[0] *= inv;
            row[1] *= inv;
            row[2] *= inv;
            row[3] *= inv;
        }
        for c in 0..4 {
            let inv = (a[0][c] + a[1][c] + a[2][c] + a[3][c] + eps).recip();
            a[0][c] *= inv;
            a[1][c] *= inv;
            a[2][c] *= inv;
            a[3][c] *= inv;
        }
    }
    for r in 0..4 {
        let base = r * 4;
        out[base] = a[r][0];
        out[base + 1] = a[r][1];
        out[base + 2] = a[r][2];
        out[base + 3] = a[r][3];
    }
}

/// Project an `[m, m]` logit matrix onto the Birkhoff polytope of doubly-stochastic matrices
/// with explicit `hc_eps` matching DeepSeek-V4.1 `hc_split_sinkhorn_kernel`.
pub fn sinkhorn_knopp_square_eps(logits: &[f32], m: usize, iters: usize, eps: f32, out: &mut [f32]) {
    debug_assert_eq!(logits.len(), m * m);
    debug_assert_eq!(out.len(), m * m);
    if m == 0 {
        return;
    }
    if m == 4 {
        sinkhorn_knopp_4x4(logits, iters, eps, out);
        return;
    }
    // Step 0: row-wise softmax + eps
    for r in 0..m {
        let row = &logits[r * m..(r + 1) * m];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let dst = &mut out[r * m..(r + 1) * m];
        let mut sum = 0.0f32;
        for c in 0..m {
            let e = (row[c] - max_v).exp();
            dst[c] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for v in dst.iter_mut() {
            *v = *v * inv + eps;
        }
    }
    // First column normalization completes iteration 0
    for c in 0..m {
        let mut sum = 0.0f32;
        for r in 0..m {
            sum += out[r * m + c];
        }
        let inv = 1.0 / (sum + eps);
        for r in 0..m {
            out[r * m + c] *= inv;
        }
    }
    for _ in 1..iters.max(1) {
        // Row normalization
        for r in 0..m {
            let row = &mut out[r * m..(r + 1) * m];
            let sum: f32 = row.iter().sum();
            let inv = 1.0 / (sum + eps);
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        // Column normalization
        for c in 0..m {
            let mut sum = 0.0f32;
            for r in 0..m {
                sum += out[r * m + c];
            }
            let inv = 1.0 / (sum + eps);
            for r in 0..m {
                out[r * m + c] *= inv;
            }
        }
    }
}

/// Project an `[m, m]` logit matrix onto the Birkhoff polytope using default `hc_eps = 1e-6`.
pub fn sinkhorn_knopp_square(logits: &[f32], m: usize, iters: usize, out: &mut [f32]) {
    sinkhorn_knopp_square_eps(logits, m, iters, 1e-6, out);
}

/// Convert raw `[2*M + M*M]` mHC controller logits (`[pre(M), post(M), comb(M*M)]`) into
/// manifold-constrained `(h_pre[M], h_post[M], h_res[M*M])` with explicit `hc_eps`:
/// - `h_pre[i] = sigmoid(pre[i]) + eps`
/// - `h_post[i] = 2.0 * sigmoid(post[i])`
/// - `h_res = sinkhorn_knopp_square_eps(comb, M, sinkhorn_iters, eps)`
pub fn mhc_constrain_coefficients_eps(
    raw_mix: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    eps: f32,
    h_pre: &mut [f32],
    h_post: &mut [f32],
    h_res: &mut [f32],
) {
    let m = hc_mult;
    debug_assert_eq!(raw_mix.len(), 2 * m + m * m);
    debug_assert_eq!(h_pre.len(), m);
    debug_assert_eq!(h_post.len(), m);
    debug_assert_eq!(h_res.len(), m * m);
    for i in 0..m {
        h_pre[i] = 1.0 / (1.0 + (-raw_mix[i]).exp()) + eps;
        h_post[i] = 2.0 / (1.0 + (-raw_mix[m + i]).exp());
    }
    sinkhorn_knopp_square_eps(&raw_mix[2 * m..], m, sinkhorn_iters, eps, h_res);
}

/// Convert raw `[2*M + M*M]` mHC controller logits using default `hc_eps = 1e-6`.
pub fn mhc_constrain_coefficients(
    raw_mix: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    h_pre: &mut [f32],
    h_post: &mut [f32],
    h_res: &mut [f32],
) {
    mhc_constrain_coefficients_eps(raw_mix, hc_mult, sinkhorn_iters, 1e-6, h_pre, h_post, h_res);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e4m3_exact_special_values_and_roundtrip() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert!(e4m3_to_f32(0x80).is_sign_negative() && e4m3_to_f32(0x80) == 0.0);
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        // Min normal = 2^-6 = 0.015625 (exp=1, mant=0 -> 0x08)
        assert_eq!(e4m3_to_f32(0x08), 0.015625);
        // Min subnormal = 2^-9 = 1/512 (exp=0, mant=1 -> 0x01)
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0);
        // 1.0 = exp=7, mant=0 -> 0x38
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(f32_to_e4m3(1.0), 0x38);
        assert_eq!(f32_to_e4m3(-448.0), 0xFE);
        assert_eq!(f32_to_e4m3(999.0), 0x7E);
    }

    #[test]
    fn test_ue8m0_and_e2m1_exact_values() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(125), 0.25);
        assert_eq!(ue8m0_to_f32(0), 2.0f32.powi(-127));
        assert!(ue8m0_to_f32(255).is_nan());
        assert_eq!(f32_to_ue8m0_ceil(1.0), 127);
        assert_eq!(f32_to_ue8m0_ceil(1.01), 128);
        assert_eq!(f32_to_ue8m0_ceil(0.25), 125);

        for (code, &val) in E2M1_LUT.iter().enumerate() {
            assert_eq!(e2m1_to_f32(code as u8), val);
            if val != 0.0 {
                assert_eq!(f32_to_e2m1(val), code as u8);
            }
        }
    }

    #[test]
    fn test_fp8_block_and_mxfp4_matvec_accuracy() {
        let (out_f, in_f) = (48, 64);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (i as f32 * 0.13).sin() * 1.5)
            .collect();
        let x: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut ref_y = vec![0.0f32; out_f];
        for r in 0..out_f {
            ref_y[r] = w[r * in_f..(r + 1) * in_f]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum();
        }

        // FP8 [32, 32] UE8M0
        let fp8 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, true);
        let mut y_fp8 = vec![0.0f32; out_f];
        fp8.matvec(&x, &mut y_fp8);
        let max_err_fp8 = ref_y
            .iter()
            .zip(y_fp8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_fp8 < 0.35, "FP8 max err too large: {max_err_fp8}");

        // MXFP4 block-32 UE8M0
        let fp4 = MxFp4WeightStore::quantize_from_f32(&w, out_f, in_f);
        let mut y_fp4 = vec![0.0f32; out_f];
        fp4.matvec(&x, &mut y_fp4);
        let max_err_fp4 = ref_y
            .iter()
            .zip(y_fp4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_fp4 < 1.2, "MXFP4 max err too large: {max_err_fp4}");
    }

    #[test]
    fn test_sinkhorn_birkhoff_doubly_stochastic() {
        let logits = [
            1.2, -0.5, 0.3, 2.1,
            -1.0, 0.8, 0.4, -0.2,
            0.0, 1.5, -0.7, 0.9,
            0.5, -0.3, 1.1, 0.2,
        ];
        let mut h_res = [0.0f32; 16];
        sinkhorn_knopp_square(&logits, 4, 20, &mut h_res);
        for &v in &h_res {
            assert!(v >= 0.0 && v.is_finite());
        }
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| h_res[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-4, "row {r} sum = {rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| h_res[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-4, "col {c} sum = {csum}");
        }
    }

    #[test]
    fn test_swiglu_clamped_respects_limit() {
        let y = swiglu_clamped_scalar(25.0, 30.0, 10.0);
        let expected = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0;
        assert!((y - expected).abs() < 1e-5);
        let y_neg = swiglu_clamped_scalar(2.0, -50.0, 10.0);
        let expected_neg = (2.0f32 / (1.0 + (-2.0f32).exp())) * (-10.0);
        assert!((y_neg - expected_neg).abs() < 1e-5);
    }

    #[test]
    fn test_simd_fp8_mxfp4_amx_blas_and_sparse_cols_exact_parity() {
        // Non-multiple dimensions (out_f = 75, in_f = 100) exercise NEON/AVX2 full blocks + scalar tails
        // + 4-row/2-row tiling + 64-row BLAS panel tiling + partial final panel!
        let (out_f, in_f, m) = (75usize, 100usize, 10usize);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.3)
            .collect();
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.8)
            .collect();

        // 1. FP8 SIMD matvec + AMX BLAS matmul (add_c = false & true) + sparse cols
        let fp8 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, true);
        let w_deq = fp8.dequantize_all_f32();
        let mut y_ref = vec![0.0f32; m * out_f];
        for t in 0..m {
            for r in 0..out_f {
                y_ref[t * out_f + r] = (0..in_f)
                    .map(|c| x[t * in_f + c] * w_deq[r * in_f + c])
                    .sum();
            }
        }
        let mut y_mv = vec![0.0f32; out_f];
        fp8.matvec(&x[..in_f], &mut y_mv);
        for r in 0..out_f {
            assert!(
                (y_mv[r] - y_ref[r]).abs() < 1e-4,
                "FP8 SIMD matvec mismatch at r={r}: got={} ref={}",
                y_mv[r],
                y_ref[r]
            );
        }
        let mut y_mm = vec![0.0f32; m * out_f];
        fp8.matmul(&x, m, &mut y_mm, false);
        for (a, b) in y_mm.iter().zip(y_ref.iter()) {
            assert!((a - b).abs() < 1e-3, "FP8 AMX matmul mismatch: got={a} ref={b}");
        }
        fp8.matmul(&x, m, &mut y_mm, true);
        for (a, b) in y_mm.iter().zip(y_ref.iter()) {
            assert!((a - 2.0 * b).abs() < 2e-3, "FP8 AMX matmul add_c mismatch: got={a} ref={}", 2.0 * b);
        }

        // 2. MXFP4 NEON/AVX2 vqtbl1q_s8 matvec + dequantize_row + AMX BLAS matmul + sparse cols
        let fp4 = MxFp4WeightStore::quantize_from_f32(&w, out_f, in_f);
        let w4_deq = fp4.dequantize_all_f32();
        let mut y4_ref = vec![0.0f32; m * out_f];
        for t in 0..m {
            for r in 0..out_f {
                y4_ref[t * out_f + r] = (0..in_f)
                    .map(|c| x[t * in_f + c] * w4_deq[r * in_f + c])
                    .sum();
            }
        }
        let mut y4_mv = vec![0.0f32; out_f];
        fp4.matvec(&x[..in_f], &mut y4_mv);
        for r in 0..out_f {
            let scalar_r = fp4.matvec_row_scalar(r, &x[..in_f]);
            assert!(
                (y4_mv[r] - scalar_r).abs() < 1e-4,
                "MXFP4 SIMD vs scalar mismatch at r={r}: got={} scalar={}",
                y4_mv[r],
                scalar_r
            );
            assert!((y4_mv[r] - y4_ref[r]).abs() < 1e-4);
        }
        let mut y4_mm = vec![0.0f32; m * out_f];
        fp4.matmul(&x, m, &mut y4_mm, false);
        for (a, b) in y4_mm.iter().zip(y4_ref.iter()) {
            assert!((a - b).abs() < 1e-3, "MXFP4 AMX matmul mismatch: got={a} ref={b}");
        }

        // 3. Sparse-column CATS parity for both FP8 and MXFP4
        let active: Vec<usize> = (0..in_f).filter(|c| c % 3 == 0).collect();
        let mut x_masked = vec![0.0f32; in_f];
        for &c in &active {
            x_masked[c] = x[c];
        }
        let mut y_fp8_sp = vec![0.0f32; out_f];
        let mut y_fp8_dense = vec![0.0f32; out_f];
        fp8.matvec_sparse_cols(&x[..in_f], &active, &mut y_fp8_sp);
        fp8.matvec(&x_masked, &mut y_fp8_dense);
        for (a, b) in y_fp8_sp.iter().zip(y_fp8_dense.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        let mut y_fp4_sp = vec![0.0f32; out_f];
        let mut y_fp4_dense = vec![0.0f32; out_f];
        fp4.matvec_sparse_cols(&x[..in_f], &active, &mut y_fp4_sp);
        fp4.matvec(&x_masked, &mut y_fp4_dense);
        for (a, b) in y_fp4_sp.iter().zip(y_fp4_dense.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn test_zero_copy_slice_kernels_match_stores_bit_exact() {
        let (out_f, in_f, seq) = (37usize, 70usize, 6usize);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.17).sin()) * 1.4)
            .collect();
        let x: Vec<f32> = (0..seq * in_f)
            .map(|i| ((i as f32 * 0.23).cos()) * 0.9)
            .collect();
        let active: Vec<usize> = (0..in_f).filter(|c| c % 2 == 0).collect();

        // FP8 UE8M0 & F32 scales
        for use_ue8m0 in [true, false] {
            let fp8 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, use_ue8m0);
            let mut y_store = vec![0.0f32; out_f];
            let mut y_slice = vec![0.0f32; out_f];
            fp8.matvec(&x[..in_f], &mut y_store);
            fp8_matvec_row_range_slice(
                &fp8.data,
                fp8.scales.as_ref(),
                out_f,
                in_f,
                32,
                32,
                &x[..in_f],
                0,
                &mut y_slice,
            );
            assert_eq!(y_store, y_slice);
            for r in 0..out_f {
                assert_eq!(
                    fp8.matvec_row_single(r, &x[..in_f]),
                    fp8_matvec_row_single_slice(&fp8.data, fp8.scales.as_ref(), in_f, 32, 32, r, &x[..in_f])
                );
                let mut d0 = vec![0.0f32; in_f];
                let mut d1 = vec![0.0f32; in_f];
                fp8.dequantize_row(r, &mut d0);
                fp8_dequantize_row_slice(&fp8.data, fp8.scales.as_ref(), in_f, 32, 32, r, &mut d1);
                assert_eq!(d0, d1);
            }
            let mut sp0 = vec![0.0f32; out_f];
            let mut sp1 = vec![0.0f32; out_f];
            fp8.matvec_sparse_cols(&x[..in_f], &active, &mut sp0);
            fp8_matvec_sparse_cols_slice(
                &fp8.data,
                fp8.scales.as_ref(),
                out_f,
                in_f,
                32,
                32,
                &x[..in_f],
                &active,
                &mut sp1,
            );
            assert_eq!(sp0, sp1);
            let mut mm0 = vec![0.0f32; seq * out_f];
            let mut mm1 = vec![0.0f32; seq * out_f];
            fp8.matmul(&x, seq, &mut mm0, false);
            fp8_matmul_nt_slice(&fp8.data, fp8.scales.as_ref(), out_f, in_f, 32, 32, &x, seq, &mut mm1, false);
            assert_eq!(mm0, mm1);
        }

        // MXFP4
        let fp4 = MxFp4WeightStore::quantize_from_f32(&w, out_f, in_f);
        let mut y_store = vec![0.0f32; out_f];
        let mut y_slice = vec![0.0f32; out_f];
        fp4.matvec(&x[..in_f], &mut y_store);
        mxfp4_matvec_row_range_slice(&fp4.packed, &fp4.scales, out_f, in_f, &x[..in_f], 0, &mut y_slice);
        assert_eq!(y_store, y_slice);
        for r in 0..out_f {
            assert_eq!(
                fp4.matvec_row_single(r, &x[..in_f]),
                mxfp4_matvec_row_single_slice(&fp4.packed, &fp4.scales, in_f, r, &x[..in_f])
            );
            let mut d0 = vec![0.0f32; in_f];
            let mut d1 = vec![0.0f32; in_f];
            fp4.dequantize_row(r, &mut d0);
            mxfp4_dequantize_row_slice(&fp4.packed, &fp4.scales, in_f, r, &mut d1);
            assert_eq!(d0, d1);
        }
        let mut sp0 = vec![0.0f32; out_f];
        let mut sp1 = vec![0.0f32; out_f];
        fp4.matvec_sparse_cols(&x[..in_f], &active, &mut sp0);
        mxfp4_matvec_sparse_cols_slice(&fp4.packed, &fp4.scales, out_f, in_f, &x[..in_f], &active, &mut sp1);
        assert_eq!(sp0, sp1);
        let mut mm0 = vec![0.0f32; seq * out_f];
        let mut mm1 = vec![0.0f32; seq * out_f];
        fp4.matmul(&x, seq, &mut mm0, false);
        mxfp4_matmul_nt_slice(&fp4.packed, &fp4.scales, out_f, in_f, &x, seq, &mut mm1, false);
        assert_eq!(mm0, mm1);
    }

    #[test]
    #[ignore = "throughput microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_fp8_mxfp4_simd_amx_and_metal_throughput() {
        use std::time::Instant;
        let (out_f, in_f) = (2048usize, 2048usize);
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (((i.wrapping_mul(1664525).wrapping_add(1013904223) >> 16) as f32) * 1e-5).sin())
            .collect();
        let x1: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.017).cos()).collect();
        let m_batch = 32usize;
        let x32: Vec<f32> = (0..m_batch * in_f).map(|i| (i as f32 * 0.013).sin()).collect();

        let fp4 = MxFp4WeightStore::quantize_from_f32(&w, out_f, in_f);
        let fp8 = Fp8BlockWeightStore::quantize_from_f32(&w, out_f, in_f, 32, 32, true);
        let mut y = vec![0.0f32; out_f];
        let mut y32 = vec![0.0f32; m_batch * out_f];

        // 1. MXFP4 scalar vs 1-cycle NEON/AVX2 2-row tiled SIMD
        let iters = 30usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            for r in 0..out_f {
                y[r] = fp4.matvec_row_scalar(r, &x1);
            }
        }
        let fp4_scalar_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            fp4.matvec(&x1, &mut y);
        }
        let fp4_simd_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let fp4_gb_s = (fp4.memory_bytes() as f64 / 1e9) / (fp4_simd_ms / 1e3);

        // 2. FP8 4-row SIMD matvec + AMX BLAS prefill (m=32)
        let t0 = Instant::now();
        for _ in 0..iters {
            fp8.matvec(&x1, &mut y);
        }
        let fp8_simd_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let fp8_gb_s = (fp8.memory_bytes() as f64 / 1e9) / (fp8_simd_ms / 1e3);

        let t0 = Instant::now();
        for _ in 0..10 {
            fp8.matmul(&x32, m_batch, &mut y32, false);
        }
        let fp8_amx_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let fp8_amx_gflops = (2.0 * m_batch as f64 * out_f as f64 * in_f as f64 / 1e9) / (fp8_amx_ms / 1e3);

        let t0 = Instant::now();
        for _ in 0..10 {
            fp4.matmul(&x32, m_batch, &mut y32, false);
        }
        let fp4_amx_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let fp4_amx_gflops = (2.0 * m_batch as f64 * out_f as f64 * in_f as f64 / 1e9) / (fp4_amx_ms / 1e3);

        println!(
            "CPU 2048x2048 MXFP4 matvec: scalar={fp4_scalar_ms:.3}ms -> NEON/SIMD={fp4_simd_ms:.3}ms ({:.2}x speedup, {fp4_gb_s:.1} GB/s)",
            fp4_scalar_ms / fp4_simd_ms.max(1e-6)
        );
        println!("CPU 2048x2048 FP8   matvec: 4-row SIMD={fp8_simd_ms:.3}ms ({fp8_gb_s:.1} GB/s)");
        println!("CPU 2048x2048 FP8   prefill (m=32) AMX BLAS: {fp8_amx_ms:.3}ms ({fp8_amx_gflops:.1} GFLOP/s)");
        println!("CPU 2048x2048 MXFP4 prefill (m=32) AMX BLAS: {fp4_amx_ms:.3}ms ({fp4_amx_gflops:.1} GFLOP/s)");

        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            use crate::gpu::ComputeDevice;
            let dev = ComputeDevice::new_metal(0).expect("Metal device");
            let x1_b = dev.upload_f32_as_bf16(&x1).unwrap();
            let x32_b = dev.upload_f32_as_bf16(&x32).unwrap();
            let p_b = dev.upload_bytes(&fp4.packed).unwrap();
            let ms_b = dev.upload_bytes(&fp4.scales).unwrap();
            let w8_b = dev.upload_bytes(&fp8.data).unwrap();
            let s8_b = dev.upload_bytes(&fp8.scales.as_le_bytes()).unwrap();
            let o1_b = dev.alloc(out_f * 2).unwrap();
            let o32_b = dev.alloc(m_batch * out_f * 2).unwrap();

            // Warmup
            dev.linear_mxfp4_bf16(&x1_b, &p_b, &ms_b, &o1_b, 1, out_f, in_f, false).unwrap();
            dev.linear_fp8_block_bf16(&x32_b, &w8_b, &s8_b, &o32_b, m_batch, out_f, in_f, 32, 32, true, false).unwrap();
            dev.synchronize().unwrap();

            let n_rep = 40usize;
            let t0 = Instant::now();
            for _ in 0..n_rep {
                dev.linear_mxfp4_bf16(&x1_b, &p_b, &ms_b, &o1_b, 1, out_f, in_f, false).unwrap();
            }
            dev.synchronize().unwrap();
            let m_fp4_mv_ms = t0.elapsed().as_secs_f64() * 1000.0 / n_rep as f64;
            let m_fp4_gb_s = (fp4.memory_bytes() as f64 / 1e9) / (m_fp4_mv_ms / 1e3);

            let t0 = Instant::now();
            for _ in 0..n_rep {
                dev.linear_fp8_block_bf16(&x1_b, &w8_b, &s8_b, &o1_b, 1, out_f, in_f, 32, 32, true, false).unwrap();
            }
            dev.synchronize().unwrap();
            let m_fp8_mv_ms = t0.elapsed().as_secs_f64() * 1000.0 / n_rep as f64;
            let m_fp8_gb_s = (fp8.memory_bytes() as f64 / 1e9) / (m_fp8_mv_ms / 1e3);

            let t0 = Instant::now();
            for _ in 0..20 {
                dev.linear_mxfp4_bf16(&x32_b, &p_b, &ms_b, &o32_b, m_batch, out_f, in_f, false).unwrap();
            }
            dev.synchronize().unwrap();
            let m_fp4_mm_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
            let m_fp4_gflops = (2.0 * m_batch as f64 * out_f as f64 * in_f as f64 / 1e9) / (m_fp4_mm_ms / 1e3);

            let t0 = Instant::now();
            for _ in 0..20 {
                dev.linear_fp8_block_bf16(&x32_b, &w8_b, &s8_b, &o32_b, m_batch, out_f, in_f, 32, 32, true, false).unwrap();
            }
            dev.synchronize().unwrap();
            let m_fp8_mm_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
            let m_fp8_gflops = (2.0 * m_batch as f64 * out_f as f64 * in_f as f64 / 1e9) / (m_fp8_mm_ms / 1e3);

            println!(
                "Metal ({}) 2048x2048 pipelined MXFP4 GEMV={m_fp4_mv_ms:.3}ms ({m_fp4_gb_s:.1} GB/s), tiled GEMM(m=32)={m_fp4_mm_ms:.3}ms ({m_fp4_gflops:.1} GFLOP/s)",
                dev.device_name()
            );
            println!(
                "Metal ({}) 2048x2048 pipelined FP8   GEMV={m_fp8_mv_ms:.3}ms ({m_fp8_gb_s:.1} GB/s), tiled GEMM(m=32)={m_fp8_mm_ms:.3}ms ({m_fp8_gflops:.1} GFLOP/s)",
                dev.device_name()
            );
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "real DeepSeek-V4.1 shape Metal kernel benchmark"]
    fn bench_metal_deepseek_v41_real_shapes() {
        use crate::gpu::ComputeDevice;
        use std::time::Instant;

        let dev = ComputeDevice::new_metal(0).expect("Metal device");
        let wm_gb = dev.recommended_max_working_set_size() as f64 / (1024.0 * 1024.0 * 1024.0);
        let max_buf_gb = dev.max_buffer_length() as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "Metal device={} recommendedMaxWorkingSetSize={wm_gb:.2} GiB maxBufferLength={max_buf_gb:.2} GiB",
            dev.device_name()
        );

        // Test real DeepSeek-V4.1 shapes with 4 separate output buffers to avoid WAW serialization!
        let bench_bf16 = |label: &str, m: usize, n: usize, k: usize, reps: usize| {
            let w_bytes = n * k * 2;
            let w_buf = dev.alloc(w_bytes).unwrap();
            let x_buf = dev.alloc(m * k * 2).unwrap();
            let outs: Vec<_> = (0..4).map(|_| dev.alloc(m * n * 2).unwrap()).collect();
            dev.sgemm_bf16_nt(&x_buf, &w_buf, &outs[0], m, n, k, None, false).unwrap();
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for i in 0..reps {
                dev.sgemm_bf16_nt(&x_buf, &w_buf, &outs[i & 3], m, n, k, None, false).unwrap();
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let gb_s = (w_bytes as f64 / 1e9) / (ms / 1e3);
            let gflops = (2.0 * m as f64 * n as f64 * k as f64 / 1e9) / (ms / 1e3);
            println!("  BF16  {label:<18} m={m:<2} {n:>6}x{k:<5} ({:>6.1} MB): {ms:>7.3} ms | {gb_s:>6.1} GB/s | {gflops:>7.1} GF/s", w_bytes as f64 / 1e6);
        };

        let bench_fp8 = |label: &str, m: usize, n: usize, k: usize, reps: usize| {
            let w_bytes = n * k;
            let s_bytes = n.div_ceil(32) * k.div_ceil(32);
            let w_buf = dev.alloc(w_bytes).unwrap();
            let s_buf = dev.alloc(s_bytes).unwrap();
            let x_buf = dev.alloc(m * k * 2).unwrap();
            let outs: Vec<_> = (0..4).map(|_| dev.alloc(m * n * 2).unwrap()).collect();
            dev.linear_fp8_block_bf16(&x_buf, &w_buf, &s_buf, &outs[0], m, n, k, 32, 32, true, false).unwrap();
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for i in 0..reps {
                dev.linear_fp8_block_bf16(&x_buf, &w_buf, &s_buf, &outs[i & 3], m, n, k, 32, 32, true, false).unwrap();
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let gb_s = ((w_bytes + s_bytes) as f64 / 1e9) / (ms / 1e3);
            let gflops = (2.0 * m as f64 * n as f64 * k as f64 / 1e9) / (ms / 1e3);
            println!("  FP8   {label:<18} m={m:<2} {n:>6}x{k:<5} ({:>6.1} MB): {ms:>7.3} ms | {gb_s:>6.1} GB/s | {gflops:>7.1} GF/s", (w_bytes + s_bytes) as f64 / 1e6);
        };

        let bench_mxfp4 = |label: &str, m: usize, n: usize, k: usize, reps: usize| {
            let p_bytes = n * k.div_ceil(2);
            let s_bytes = n * k.div_ceil(32);
            let p_buf = dev.alloc(p_bytes).unwrap();
            let s_buf = dev.alloc(s_bytes).unwrap();
            let x_buf = dev.alloc(m * k * 2).unwrap();
            let outs: Vec<_> = (0..4).map(|_| dev.alloc(m * n * 2).unwrap()).collect();
            dev.linear_mxfp4_bf16(&x_buf, &p_buf, &s_buf, &outs[0], m, n, k, false).unwrap();
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for i in 0..reps {
                dev.linear_mxfp4_bf16(&x_buf, &p_buf, &s_buf, &outs[i & 3], m, n, k, false).unwrap();
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let gb_s = ((p_bytes + s_bytes) as f64 / 1e9) / (ms / 1e3);
            let gflops = (2.0 * m as f64 * n as f64 * k as f64 / 1e9) / (ms / 1e3);
            println!("  MXFP4 {label:<18} m={m:<2} {n:>6}x{k:<5} ({:>6.1} MB): {ms:>7.3} ms | {gb_s:>6.1} GB/s | {gflops:>7.1} GF/s", (p_bytes + s_bytes) as f64 / 1e6);
        };

        // Decode (m=1) & Speculative Verify (m=6) across real DeepSeek-V4.1 shapes:
        for m in [1usize, 4, 6, 16] {
            println!("--- m = {m} ---");
            bench_bf16("lm_head", m, 129280, 5120, 4);
            bench_bf16("hc_fn", m, 24, 20480, 40);
            bench_fp8("wq_b", m, 32768, 1280, 20);
            bench_fp8("wo_b", m, 5120, 8192, 20);
            bench_fp8("wo_a_grp", m, 1024, 4096, 40);
            bench_mxfp4("expert_gate_up", m, 2304, 5120, 40);
            bench_mxfp4("expert_down", m, 5120, 2304, 40);
        }

        // Test newBufferWithBytesNoCopy on a real read-only mmap'd file (16 KiB aligned)
        let shard = std::path::Path::new("/Users/cassie/src/DeepSeek-V4.1-Flash-1214/model-00003-of-00048.safetensors");
        if shard.exists() {
            if let Ok(file) = std::fs::File::open(shard) {
                use std::os::unix::io::AsRawFd;
                let fd = file.as_raw_fd();
                let len: usize = 32 * 1024 * 1024; // 32 MiB page-aligned window
                extern "C" {
                    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
                    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
                }
                let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, fd, 0) };
                if !ptr.is_null() && (ptr as isize) != -1 {
                    #[allow(irrefutable_let_patterns)]
                    let ComputeDevice::Metal(ref mdev) = dev else { unreachable!() };
                    let t_nc = Instant::now();
                    let res = unsafe { mdev.wrap_page_aligned_no_copy(ptr as *const u8, len) };
                    println!("  newBufferWithBytesNoCopy(32MB ro-mmap): ok={} in {:.3}ms", res.is_ok(), t_nc.elapsed().as_secs_f64() * 1000.0);
                    drop(res);
                    unsafe { munmap(ptr, len); }
                }
            }
        }
    }
}
