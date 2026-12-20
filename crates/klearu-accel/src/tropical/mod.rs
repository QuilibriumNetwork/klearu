//! Tropical $(\max, +)$ semiring linear algebra for CPU inference, factorization, and
//! multiplier-free attention routing.
//!
//! In the tropical semiring $(\mathbb{R} \cup \{-\infty\}, \oplus, \otimes)$ where
//! $a \oplus b = \max(a, b)$ and $a \otimes b = a + b$, matrix multiplication becomes
//!
//! $$(A \otimes B^T)_{i, j} = \max_{p = 0}^{k - 1} \big(A_{i, p} + B_{j, p}\big)$$
//!
//! requiring **zero multiplications**.
//!
//! ## Included Primitives
//!
//! - [`tropical_matmul_nt_f32`]: AArch64 NEON (`vaddq_f32` + `vmaxq_f32` + `vmaxvq_f32`)
//!   4-column-unrolled tropical matmul with bit-identical scalar fallback.
//! - [`tropical_matmul_nt_f32_with_witness`]: Tropical matmul returning both outputs and
//!   exact smallest-index `argmax` witnesses $k^*(i, j)$ (for exact subgradient backprop & routing).
//! - [`tropical_matmul_nt_i8`]: **100% multiplier-free** integer tropical matmul via widened
//!   NEON `vaddl_s8` + `vmaxq_s16` + `vmaxvq_s16` (**zero multiply instructions**).
//! - [`TropicalFactorization`] & [`factorize_tropical_low_rank`]: Greedy tropical residuation
//!   initialization + alternating witness-count coordinate/subgradient refinement that recovers
//!   full-Euclidean-rank, low-tropical-rank matrices where Euclidean SVD fails.
//! - [`tropical_attention_candidates`]: Multiplication-free log-magnitude sign-split tropical
//!   top-`k` attention key routing sketch.

// ---------------------------------------------------------------------------
// 1. Tropical (max, +) FP32 Matmul (NEON + Scalar)
// ---------------------------------------------------------------------------

/// Compute the tropical $(\max, +)$ matrix product `out[i, j] = max_{p=0..k} (a[i, p] + b[j, p])`.
///
/// - `a`: `[m, k]` row-major.
/// - `b`: `[n, k]` row-major.
/// - `out`: `[m, n]` row-major (filled with `-inf` when `k == 0`).
///
/// On AArch64 uses NEON `vaddq_f32` / `vmaxq_f32` / `vmaxvq_f32` with 4-row `b` register
/// blocking (bit-for-bit identical to the scalar reference on all non-NaN inputs).
pub fn tropical_matmul_nt_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(a.len(), m * k, "a length must equal m * k");
    assert_eq!(b.len(), n * k, "b length must equal n * k");
    assert_eq!(out.len(), m * n, "out length must equal m * n");

    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(f32::NEG_INFINITY);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            tropical_matmul_nt_f32_neon(a, b, m, n, k, out);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        tropical_matmul_nt_f32_scalar(a, b, m, n, k, out);
    }
}

/// Portable scalar reference for `tropical_matmul_nt_f32`.
pub fn tropical_matmul_nt_f32_scalar(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    if k == 0 {
        out.fill(f32::NEG_INFINITY);
        return;
    }
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut best = f32::NEG_INFINITY;
            for p in 0..k {
                best = best.max(arow[p] + brow[p]);
            }
            orow[j] = best;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn tropical_matmul_nt_f32_neon(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let ap_base = a.as_ptr();
    let bp_base = b.as_ptr();
    let op_base = out.as_mut_ptr();
    let neg_inf = vdupq_n_f32(f32::NEG_INFINITY);

    for i in 0..m {
        let ap = ap_base.add(i * k);
        let op = op_base.add(i * n);

        // 4 columns of B at a time to reuse each loaded `va` 4x.
        let mut j = 0usize;
        while j + 4 <= n {
            let bp0 = bp_base.add(j * k);
            let bp1 = bp_base.add((j + 1) * k);
            let bp2 = bp_base.add((j + 2) * k);
            let bp3 = bp_base.add((j + 3) * k);

            let mut acc0 = neg_inf;
            let mut acc1 = neg_inf;
            let mut acc2 = neg_inf;
            let mut acc3 = neg_inf;

            let mut p = 0usize;
            while p + 4 <= k {
                let va = vld1q_f32(ap.add(p));
                acc0 = vmaxq_f32(acc0, vaddq_f32(va, vld1q_f32(bp0.add(p))));
                acc1 = vmaxq_f32(acc1, vaddq_f32(va, vld1q_f32(bp1.add(p))));
                acc2 = vmaxq_f32(acc2, vaddq_f32(va, vld1q_f32(bp2.add(p))));
                acc3 = vmaxq_f32(acc3, vaddq_f32(va, vld1q_f32(bp3.add(p))));
                p += 4;
            }

            let mut r0 = vmaxvq_f32(acc0);
            let mut r1 = vmaxvq_f32(acc1);
            let mut r2 = vmaxvq_f32(acc2);
            let mut r3 = vmaxvq_f32(acc3);

            while p < k {
                let av = *ap.add(p);
                r0 = r0.max(av + *bp0.add(p));
                r1 = r1.max(av + *bp1.add(p));
                r2 = r2.max(av + *bp2.add(p));
                r3 = r3.max(av + *bp3.add(p));
                p += 1;
            }

            *op.add(j) = r0;
            *op.add(j + 1) = r1;
            *op.add(j + 2) = r2;
            *op.add(j + 3) = r3;
            j += 4;
        }

        while j < n {
            let bp = bp_base.add(j * k);
            let mut acc0 = neg_inf;
            let mut acc1 = neg_inf;
            let mut p = 0usize;
            while p + 8 <= k {
                let va0 = vld1q_f32(ap.add(p));
                let va1 = vld1q_f32(ap.add(p + 4));
                acc0 = vmaxq_f32(acc0, vaddq_f32(va0, vld1q_f32(bp.add(p))));
                acc1 = vmaxq_f32(acc1, vaddq_f32(va1, vld1q_f32(bp.add(p + 4))));
                p += 8;
            }
            while p + 4 <= k {
                let va = vld1q_f32(ap.add(p));
                acc0 = vmaxq_f32(acc0, vaddq_f32(va, vld1q_f32(bp.add(p))));
                p += 4;
            }
            let mut best = vmaxvq_f32(vmaxq_f32(acc0, acc1));
            while p < k {
                best = best.max(*ap.add(p) + *bp.add(p));
                p += 1;
            }
            *op.add(j) = best;
            j += 1;
        }
    }
}

/// Compute `out[i, j] = max_{p=0..k} (a[i, p] + b[j, p])` **and** return the flat `[m, n]`
/// winning `argmax` witness index `k*` for every `(i, j)` (ties broken by smallest `p`).
pub fn tropical_matmul_nt_f32_with_witness(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Vec<usize> {
    assert_eq!(a.len(), m * k, "a length must equal m * k");
    assert_eq!(b.len(), n * k, "b length must equal n * k");
    assert_eq!(out.len(), m * n, "out length must equal m * n");

    let mut witness = vec![0usize; m * n];
    if m == 0 || n == 0 {
        return witness;
    }
    if k == 0 {
        out.fill(f32::NEG_INFINITY);
        return witness;
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            tropical_matmul_nt_f32_witness_neon(a, b, m, n, k, out, &mut witness);
        }
        return witness;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        tropical_matmul_nt_f32_witness_scalar(a, b, m, n, k, out, &mut witness);
        witness
    }
}

/// Scalar reference for `tropical_matmul_nt_f32_with_witness`.
pub fn tropical_matmul_nt_f32_witness_scalar(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    witness: &mut [usize],
) {
    if k == 0 {
        out.fill(f32::NEG_INFINITY);
        witness.fill(0);
        return;
    }
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut best = arow[0] + brow[0];
            let mut best_p = 0usize;
            for p in 1..k {
                let s = arow[p] + brow[p];
                if s > best {
                    best = s;
                    best_p = p;
                }
            }
            out[i * n + j] = best;
            witness[i * n + j] = best_p;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn tropical_matmul_nt_f32_witness_neon(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    witness: &mut [usize],
) {
    use std::arch::aarch64::*;

    let ap_base = a.as_ptr();
    let bp_base = b.as_ptr();
    let neg_inf = vdupq_n_f32(f32::NEG_INFINITY);
    let init_idx = vld1q_u32([0u32, 1, 2, 3].as_ptr());
    let step_four = vdupq_n_u32(4);

    for i in 0..m {
        let ap = ap_base.add(i * k);
        for j in 0..n {
            let bp = bp_base.add(j * k);
            let mut vbest = neg_inf;
            let mut vidx = init_idx;
            let mut vcur = init_idx;

            let mut p = 0usize;
            while p + 4 <= k {
                let vsum = vaddq_f32(vld1q_f32(ap.add(p)), vld1q_f32(bp.add(p)));
                let mask = vcgtq_f32(vsum, vbest);
                vbest = vbslq_f32(mask, vsum, vbest);
                vidx = vbslq_u32(mask, vcur, vidx);
                vcur = vaddq_u32(vcur, step_four);
                p += 4;
            }

            let mut best: f32;
            let mut best_p: usize;
            if k >= 4 {
                let mut vals = [0.0f32; 4];
                let mut idxs = [0u32; 4];
                vst1q_f32(vals.as_mut_ptr(), vbest);
                vst1q_u32(idxs.as_mut_ptr(), vidx);
                best = vals[0];
                best_p = idxs[0] as usize;
                for l in 1..4 {
                    let v = vals[l];
                    let idx = idxs[l] as usize;
                    if v > best || (v == best && idx < best_p) {
                        best = v;
                        best_p = idx;
                    }
                }
            } else {
                best = *ap + *bp;
                best_p = 0;
                p = 1;
            }

            while p < k {
                let s = *ap.add(p) + *bp.add(p);
                if s > best {
                    best = s;
                    best_p = p;
                }
                p += 1;
            }

            out[i * n + j] = best;
            witness[i * n + j] = best_p;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 100% Multiplier-Free Int8 Tropical Matmul (NEON vaddl_s8 + vmaxq_s16)
// ---------------------------------------------------------------------------

/// **100% multiplier-free** integer tropical $(\max, +)$ matrix multiplication:
/// `out[i, j] = max_{p=0..k} ((a[i, p] as i16) + (b[j, p] as i16))`.
///
/// - `a`: `[m, k]` row-major `i8`.
/// - `b`: `[n, k]` row-major `i8`.
/// - `out`: `[m, n]` row-major `i16` (`i16::MIN` when `k == 0`).
///
/// On AArch64 executes widened `vaddl_s8` + `vmaxq_s16` + `vmaxvq_s16` (16 elements per
/// vector iteration, 4 columns of `b` unrolled) with **zero multiply instructions**,
/// matching the scalar reference **bit-for-bit**.
pub fn tropical_matmul_nt_i8(
    a: &[i8],
    b: &[i8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [i16],
) {
    assert_eq!(a.len(), m * k, "a length must equal m * k");
    assert_eq!(b.len(), n * k, "b length must equal n * k");
    assert_eq!(out.len(), m * n, "out length must equal m * n");

    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(i16::MIN);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            tropical_matmul_nt_i8_neon(a, b, m, n, k, out);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        tropical_matmul_nt_i8_scalar(a, b, m, n, k, out);
    }
}

/// Portable scalar reference for `tropical_matmul_nt_i8`.
pub fn tropical_matmul_nt_i8_scalar(
    a: &[i8],
    b: &[i8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [i16],
) {
    if k == 0 {
        out.fill(i16::MIN);
        return;
    }
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut best = i16::MIN;
            for p in 0..k {
                let s = (arow[p] as i16) + (brow[p] as i16);
                if s > best {
                    best = s;
                }
            }
            orow[j] = best;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn tropical_matmul_nt_i8_neon(
    a: &[i8],
    b: &[i8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [i16],
) {
    use std::arch::aarch64::*;

    let ap_base = a.as_ptr();
    let bp_base = b.as_ptr();
    let op_base = out.as_mut_ptr();
    let min_v = vdupq_n_s16(i16::MIN);

    for i in 0..m {
        let ap = ap_base.add(i * k);
        let op = op_base.add(i * n);

        // 4 columns of B per row of A, 16 i8 lanes per iteration (zero multiplications!).
        let mut j = 0usize;
        while j + 4 <= n {
            let bp0 = bp_base.add(j * k);
            let bp1 = bp_base.add((j + 1) * k);
            let bp2 = bp_base.add((j + 2) * k);
            let bp3 = bp_base.add((j + 3) * k);

            let mut acc0_lo = min_v;
            let mut acc0_hi = min_v;
            let mut acc1_lo = min_v;
            let mut acc1_hi = min_v;
            let mut acc2_lo = min_v;
            let mut acc2_hi = min_v;
            let mut acc3_lo = min_v;
            let mut acc3_hi = min_v;

            let mut p = 0usize;
            while p + 16 <= k {
                let va = vld1q_s8(ap.add(p));
                let va_lo = vget_low_s8(va);
                let va_hi = vget_high_s8(va);

                let vb0 = vld1q_s8(bp0.add(p));
                acc0_lo = vmaxq_s16(acc0_lo, vaddl_s8(va_lo, vget_low_s8(vb0)));
                acc0_hi = vmaxq_s16(acc0_hi, vaddl_s8(va_hi, vget_high_s8(vb0)));

                let vb1 = vld1q_s8(bp1.add(p));
                acc1_lo = vmaxq_s16(acc1_lo, vaddl_s8(va_lo, vget_low_s8(vb1)));
                acc1_hi = vmaxq_s16(acc1_hi, vaddl_s8(va_hi, vget_high_s8(vb1)));

                let vb2 = vld1q_s8(bp2.add(p));
                acc2_lo = vmaxq_s16(acc2_lo, vaddl_s8(va_lo, vget_low_s8(vb2)));
                acc2_hi = vmaxq_s16(acc2_hi, vaddl_s8(va_hi, vget_high_s8(vb2)));

                let vb3 = vld1q_s8(bp3.add(p));
                acc3_lo = vmaxq_s16(acc3_lo, vaddl_s8(va_lo, vget_low_s8(vb3)));
                acc3_hi = vmaxq_s16(acc3_hi, vaddl_s8(va_hi, vget_high_s8(vb3)));

                p += 16;
            }

            if p + 8 <= k {
                let va = vld1_s8(ap.add(p));
                acc0_lo = vmaxq_s16(acc0_lo, vaddl_s8(va, vld1_s8(bp0.add(p))));
                acc1_lo = vmaxq_s16(acc1_lo, vaddl_s8(va, vld1_s8(bp1.add(p))));
                acc2_lo = vmaxq_s16(acc2_lo, vaddl_s8(va, vld1_s8(bp2.add(p))));
                acc3_lo = vmaxq_s16(acc3_lo, vaddl_s8(va, vld1_s8(bp3.add(p))));
                p += 8;
            }

            let mut r0 = vmaxvq_s16(vmaxq_s16(acc0_lo, acc0_hi));
            let mut r1 = vmaxvq_s16(vmaxq_s16(acc1_lo, acc1_hi));
            let mut r2 = vmaxvq_s16(vmaxq_s16(acc2_lo, acc2_hi));
            let mut r3 = vmaxvq_s16(vmaxq_s16(acc3_lo, acc3_hi));

            while p < k {
                let av = *ap.add(p) as i16;
                r0 = r0.max(av + (*bp0.add(p) as i16));
                r1 = r1.max(av + (*bp1.add(p) as i16));
                r2 = r2.max(av + (*bp2.add(p) as i16));
                r3 = r3.max(av + (*bp3.add(p) as i16));
                p += 1;
            }

            *op.add(j) = r0;
            *op.add(j + 1) = r1;
            *op.add(j + 2) = r2;
            *op.add(j + 3) = r3;
            j += 4;
        }

        while j < n {
            let bp = bp_base.add(j * k);
            let mut acc_lo = min_v;
            let mut acc_hi = min_v;
            let mut p = 0usize;
            while p + 16 <= k {
                let va = vld1q_s8(ap.add(p));
                let vb = vld1q_s8(bp.add(p));
                acc_lo = vmaxq_s16(acc_lo, vaddl_s8(vget_low_s8(va), vget_low_s8(vb)));
                acc_hi = vmaxq_s16(acc_hi, vaddl_s8(vget_high_s8(va), vget_high_s8(vb)));
                p += 16;
            }
            if p + 8 <= k {
                let va = vld1_s8(ap.add(p));
                let vb = vld1_s8(bp.add(p));
                acc_lo = vmaxq_s16(acc_lo, vaddl_s8(va, vb));
                p += 8;
            }
            let mut best = vmaxvq_s16(vmaxq_s16(acc_lo, acc_hi));
            while p < k {
                best = best.max((*ap.add(p) as i16) + (*bp.add(p) as i16));
                p += 1;
            }
            *op.add(j) = best;
            j += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Tropical Low-Rank Factorization (U ⊗ V^T ≈ M)
// ---------------------------------------------------------------------------

/// Low-rank factorization in the tropical $(\max, +)$ semiring:
/// $\hat{M}_{i, j} = (U \otimes V^T)_{i, j} = \max_{p=0}^{r-1} (U_{i, p} + V_{j, p})$.
#[derive(Debug, Clone)]
pub struct TropicalFactorization {
    /// Left tropical factor `U` of shape `[m, rank]` (row-major).
    pub u: Vec<f32>,
    /// Right tropical factor `V` of shape `[n, rank]` (row-major).
    pub v: Vec<f32>,
    /// Number of rows `m`.
    pub m: usize,
    /// Number of columns `n`.
    pub n: usize,
    /// Tropical factorization rank `r`.
    pub rank: usize,
}

impl TropicalFactorization {
    /// Reconstruct $\hat{M} = U \otimes V^T$ into `out` (`[m, n]` row-major).
    pub fn reconstruct(&self, out: &mut [f32]) {
        tropical_matmul_nt_f32(&self.u, &self.v, self.m, self.n, self.rank, out);
    }

    /// Reconstruct $\hat{M} = U \otimes V^T$ as an owned `[m, n]` vector.
    pub fn reconstruct_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.m * self.n];
        self.reconstruct(&mut out);
        out
    }

    /// Frobenius reconstruction error $\|M - (U \otimes V^T)\|_F$.
    pub fn frobenius_error(&self, target: &[f32]) -> f32 {
        assert_eq!(target.len(), self.m * self.n);
        let recon = self.reconstruct_vec();
        let sum_sq: f64 = recon
            .iter()
            .zip(target.iter())
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        sum_sq.sqrt() as f32
    }

    /// Relative Frobenius error $\|M - (U \otimes V^T)\|_F / \|M\|_F$.
    pub fn relative_error(&self, target: &[f32]) -> f32 {
        let norm: f64 = target
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        if norm < 1e-12 {
            return self.frobenius_error(target);
        }
        (self.frobenius_error(target) as f64 / norm) as f32
    }
}

/// Factorize a dense matrix `mat[m, n]` (row-major) into a rank-`rank` tropical factorization
/// $U \otimes V^T \approx M$ minimizing $\|M - (U \otimes V^T)\|_F$.
///
/// Uses dual greedy tropical-residuation pivot initializations (row pivots & column pivots)
/// followed by alternating exact witness-count coordinate projections and residuation wake-up
/// for inactive entries.
pub fn factorize_tropical_low_rank(
    mat: &[f32],
    m: usize,
    n: usize,
    rank: usize,
    iters: usize,
) -> TropicalFactorization {
    assert_eq!(mat.len(), m * n, "mat length must equal m * n");
    if m == 0 || n == 0 || rank == 0 {
        return TropicalFactorization {
            u: vec![0.0f32; m * rank],
            v: vec![0.0f32; n * rank],
            m,
            n,
            rank,
        };
    }

    // Build two complementary greedy tropical-residuation pivot initializations:
    // (1) greedy row pivots, (2) greedy column pivots (transpose).
    let (u_row, v_row) = init_greedy_row_pivots(mat, m, n, rank);
    let (u_col, v_col) = init_greedy_col_pivots(mat, m, n, rank);

    let warmup = iters.min(20).max(1);
    let (u1, v1, err1) = refine_tropical_factors(mat, m, n, rank, u_row, v_row, warmup);
    let (u2, v2, err2) = refine_tropical_factors(mat, m, n, rank, u_col, v_col, warmup);

    let (u_start, v_start) = if err1 <= err2 { (u1, v1) } else { (u2, v2) };
    let remaining = iters.saturating_sub(warmup);
    let (u_best, v_best, _) = if remaining > 0 {
        refine_tropical_factors(mat, m, n, rank, u_start, v_start, remaining)
    } else {
        (u_start, v_start, err1.min(err2))
    };

    TropicalFactorization {
        u: u_best,
        v: v_best,
        m,
        n,
        rank,
    }
}

/// Greedy tropical-residuation row-pivot initialization:
/// maintains exact sub-solution $U \otimes V^T \le M$ and adds each next pivot from the row
/// with maximum unexplained residual energy.
fn init_greedy_row_pivots(mat: &[f32], m: usize, n: usize, rank: usize) -> (Vec<f32>, Vec<f32>) {
    let mut u = vec![0.0f32; m * rank];
    let mut v = vec![0.0f32; n * rank];
    let mut cur_approx = vec![f32::NEG_INFINITY; m * n];
    let mut chosen = vec![false; m];

    for p in 0..rank {
        let pivot_row = if p == 0 {
            // Row with maximum spread (max - min) captures the richest tropical extreme ray.
            let mut best_r = 0usize;
            let mut best_spread = -1.0f32;
            for i in 0..m {
                let row = &mat[i * n..(i + 1) * n];
                let mut rmin = f32::INFINITY;
                let mut rmax = f32::NEG_INFINITY;
                for &x in row {
                    if x < rmin {
                        rmin = x;
                    }
                    if x > rmax {
                        rmax = x;
                    }
                }
                let spread = rmax - rmin;
                if spread > best_spread {
                    best_spread = spread;
                    best_r = i;
                }
            }
            best_r
        } else {
            // Row with largest squared positive residual M - cur_approx.
            let mut best_r = 0usize;
            let mut best_res = -1.0f64;
            for i in 0..m {
                if chosen[i] && p < m {
                    continue;
                }
                let mut res_sq = 0.0f64;
                for j in 0..n {
                    let diff = (mat[i * n + j] - cur_approx[i * n + j]).max(0.0) as f64;
                    res_sq += diff * diff;
                }
                if res_sq > best_res {
                    best_res = res_sq;
                    best_r = i;
                }
            }
            best_r
        };

        chosen[pivot_row] = true;
        let row = &mat[pivot_row * n..(pivot_row + 1) * n];
        let mean: f32 = (row.iter().map(|&x| x as f64).sum::<f64>() / n as f64) as f32;
        for j in 0..n {
            v[j * rank + p] = row[j] - mean;
        }

        // Exact tropical residuation U[i, p] = min_j (M[i, j] - V[j, p]).
        for i in 0..m {
            let mut res = f32::INFINITY;
            for j in 0..n {
                let val = mat[i * n + j] - v[j * rank + p];
                if val < res {
                    res = val;
                }
            }
            u[i * rank + p] = res;
            for j in 0..n {
                let cand = res + v[j * rank + p];
                if cand > cur_approx[i * n + j] {
                    cur_approx[i * n + j] = cand;
                }
            }
        }
    }

    (u, v)
}

/// Symmetric column-pivot greedy tropical residuation (runs row pivots on $M^T$).
fn init_greedy_col_pivots(mat: &[f32], m: usize, n: usize, rank: usize) -> (Vec<f32>, Vec<f32>) {
    let mut mat_t = vec![0.0f32; n * m];
    for i in 0..m {
        for j in 0..n {
            mat_t[j * m + i] = mat[i * n + j];
        }
    }
    let (v, u) = init_greedy_row_pivots(&mat_t, n, m, rank);
    (u, v)
}

/// Alternating exact witness-count coordinate updates with residuation wake-up for dead factors.
fn refine_tropical_factors(
    mat: &[f32],
    m: usize,
    n: usize,
    rank: usize,
    mut u: Vec<f32>,
    mut v: Vec<f32>,
    iters: usize,
) -> (Vec<f32>, Vec<f32>, f64) {
    let mut m_hat = vec![0.0f32; m * n];
    let mut grad_u = vec![0.0f64; m * rank];
    let mut cnt_u = vec![0usize; m * rank];
    let mut grad_v = vec![0.0f64; n * rank];
    let mut cnt_v = vec![0usize; n * rank];
    let mut comp_cnt = vec![0usize; rank];

    tropical_matmul_nt_f32(&u, &v, m, n, rank, &mut m_hat);
    let mut best_err = frob_sq(&m_hat, mat);
    let mut best_u = u.clone();
    let mut best_v = v.clone();

    for it in 0..iters {
        // Smoothly damped coordinate step (1.0 early for crisp witness assignment, annealed late).
        let progress = (it as f64) / (iters.max(1) as f64);
        let step = 0.85 - 0.55 * progress;

        // --- Phase A: Update U given V ---
        let witness = tropical_matmul_nt_f32_with_witness(&u, &v, m, n, rank, &mut m_hat);
        grad_u.fill(0.0);
        cnt_u.fill(0);
        for i in 0..m {
            for j in 0..n {
                let p = witness[i * n + j];
                let diff = (m_hat[i * n + j] - mat[i * n + j]) as f64;
                grad_u[i * rank + p] += diff;
                cnt_u[i * rank + p] += 1;
            }
        }
        for i in 0..m {
            for p in 0..rank {
                let idx = i * rank + p;
                let c = cnt_u[idx];
                if c > 0 {
                    u[idx] -= (step * grad_u[idx] / (c as f64)) as f32;
                } else {
                    // Wake up inactive entry via exact tropical residuation bound.
                    let mut res = f32::INFINITY;
                    for j in 0..n {
                        let cand = mat[i * n + j] - v[j * rank + p];
                        if cand < res {
                            res = cand;
                        }
                    }
                    u[idx] = res;
                }
            }
        }

        // --- Phase B: Update V given U ---
        let witness = tropical_matmul_nt_f32_with_witness(&u, &v, m, n, rank, &mut m_hat);
        grad_v.fill(0.0);
        cnt_v.fill(0);
        comp_cnt.fill(0);
        for i in 0..m {
            for j in 0..n {
                let p = witness[i * n + j];
                let diff = (m_hat[i * n + j] - mat[i * n + j]) as f64;
                grad_v[j * rank + p] += diff;
                cnt_v[j * rank + p] += 1;
                comp_cnt[p] += 1;
            }
        }
        for j in 0..n {
            for p in 0..rank {
                let idx = j * rank + p;
                let c = cnt_v[idx];
                if c > 0 {
                    v[idx] -= (step * grad_v[idx] / (c as f64)) as f32;
                } else {
                    let mut res = f32::INFINITY;
                    for i in 0..m {
                        let cand = mat[i * n + j] - u[i * rank + p];
                        if cand < res {
                            res = cand;
                        }
                    }
                    v[idx] = res;
                }
            }
        }

        // --- Phase C: Revive any globally unused factor & recenter gauge ---
        for p in 0..rank {
            if comp_cnt[p] == 0 {
                // Re-seed dead component p from the row with largest current error.
                let mut worst_i = 0usize;
                let mut worst_e = -1.0f64;
                for i in 0..m {
                    let mut e = 0.0f64;
                    for j in 0..n {
                        let d = (mat[i * n + j] - m_hat[i * n + j]) as f64;
                        e += d * d;
                    }
                    if e > worst_e {
                        worst_e = e;
                        worst_i = i;
                    }
                }
                let mean = (0..n)
                    .map(|j| mat[worst_i * n + j] as f64)
                    .sum::<f64>()
                    / (n as f64);
                for j in 0..n {
                    v[j * rank + p] = (mat[worst_i * n + j] as f64 - mean) as f32;
                }
                for i in 0..m {
                    let mut res = f32::INFINITY;
                    for j in 0..n {
                        let cand = mat[i * n + j] - v[j * rank + p];
                        if cand < res {
                            res = cand;
                        }
                    }
                    u[i * rank + p] = res;
                }
            }

            // Recenter shift invariance: (u[:, p] + c, v[:, p] - c) preserves U ⊗ V^T.
            let mean_v = (0..n).map(|j| v[j * rank + p] as f64).sum::<f64>() / (n as f64);
            let c = mean_v as f32;
            for j in 0..n {
                v[j * rank + p] -= c;
            }
            for i in 0..m {
                u[i * rank + p] += c;
            }
        }

        tropical_matmul_nt_f32(&u, &v, m, n, rank, &mut m_hat);
        let err = frob_sq(&m_hat, mat);
        if err < best_err {
            best_err = err;
            best_u.copy_from_slice(&u);
            best_v.copy_from_slice(&v);
            if best_err < 1e-10 {
                break;
            }
        }
    }

    (best_u, best_v, best_err)
}

#[inline]
fn frob_sq(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum()
}

// ---------------------------------------------------------------------------
// 4. Tropical Attention Top-K Routing Sketch (Zero-Multiply Scoring)
// ---------------------------------------------------------------------------

/// Select the top-`top_k` candidate key indices for each query using a multiplication-free
/// log-magnitude sign-split tropical $(\max, +)$ attention sketch.
///
/// - `q`: `[seq_q, head_dim]` row-major.
/// - `k`: `[seq_k, head_dim]` row-major.
/// - Returns `Vec<Vec<usize>>` of length `seq_q`, where each inner vector holds up to
///   `top_k.min(seq_k)` distinct key indices sorted by descending tropical alignment score.
///
/// Each signed coordinate is lifted once (`O((seq_q + seq_k) * head_dim)`) into positive and
/// negative log-magnitude channels. All $O(\text{seq\_q} \cdot \text{seq\_k} \cdot \text{head\_dim})$
/// pairwise comparisons then execute purely inside [`tropical_matmul_nt_f32`] with **zero
/// floating-point multiplications**.
pub fn tropical_attention_candidates(
    q: &[f32],
    k: &[f32],
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    top_k: usize,
) -> Vec<Vec<usize>> {
    assert_eq!(q.len(), seq_q * head_dim, "q length must equal seq_q * head_dim");
    assert_eq!(k.len(), seq_k * head_dim, "k length must equal seq_k * head_dim");

    let k_sel = top_k.min(seq_k);
    if seq_q == 0 {
        return Vec::new();
    }
    if k_sel == 0 {
        return vec![Vec::new(); seq_q];
    }
    if head_dim == 0 {
        let base: Vec<usize> = (0..k_sel).collect();
        return vec![base; seq_q];
    }

    const EPS: f32 = 1e-7;
    const FLOOR: f32 = -1000.0;
    const LOG_MIN: f32 = -18.0;
    const LOG_MAX: f32 = 18.0;

    // Split each vector into [pos_log_mag (head_dim), neg_log_mag (head_dim)].
    let dim2 = head_dim * 2;
    let mut q_pos_neg = vec![FLOOR; seq_q * dim2];
    let mut k_pos_neg = vec![FLOOR; seq_k * dim2];
    let mut k_neg_pos = vec![FLOOR; seq_k * dim2];

    for i in 0..seq_q {
        let qrow = &q[i * head_dim..(i + 1) * head_dim];
        let dst = &mut q_pos_neg[i * dim2..(i + 1) * dim2];
        for p in 0..head_dim {
            let v = qrow[p];
            if v > EPS {
                dst[p] = v.ln().clamp(LOG_MIN, LOG_MAX);
            } else if v < -EPS {
                dst[head_dim + p] = (-v).ln().clamp(LOG_MIN, LOG_MAX);
            }
        }
    }

    for j in 0..seq_k {
        let krow = &k[j * head_dim..(j + 1) * head_dim];
        let dst_same = &mut k_pos_neg[j * dim2..(j + 1) * dim2];
        let dst_opp = &mut k_neg_pos[j * dim2..(j + 1) * dim2];
        for p in 0..head_dim {
            let v = krow[p];
            if v > EPS {
                let lv = v.ln().clamp(LOG_MIN, LOG_MAX);
                dst_same[p] = lv;
                dst_opp[head_dim + p] = lv;
            } else if v < -EPS {
                let lv = (-v).ln().clamp(LOG_MIN, LOG_MAX);
                dst_same[head_dim + p] = lv;
                dst_opp[p] = lv;
            }
        }
    }

    // Pure tropical (max, +) all-pairs scoring — zero multiplications across head_dim!
    // s_pos[i, j] = max_{p: same sign} (ln|q_p| + ln|k_p|)
    // s_neg[i, j] = max_{p: opp  sign} (ln|q_p| + ln|k_p|)
    let mut s_pos = vec![0.0f32; seq_q * seq_k];
    let mut s_neg = vec![0.0f32; seq_q * seq_k];
    tropical_matmul_nt_f32(&q_pos_neg, &k_pos_neg, seq_q, seq_k, dim2, &mut s_pos);
    tropical_matmul_nt_f32(&q_pos_neg, &k_neg_pos, seq_q, seq_k, dim2, &mut s_neg);

    let mut out = Vec::with_capacity(seq_q);
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(seq_k);

    for i in 0..seq_q {
        scored.clear();
        let row_off = i * seq_k;
        for j in 0..seq_k {
            let sp = s_pos[row_off + j];
            let sn = s_neg[row_off + j];
            let has_pos = sp > -500.0;
            let has_neg = sn > -500.0;

            let score = match (has_pos, has_neg) {
                (true, false) => 100.0 + sp,
                (false, true) => -100.0 - sn,
                (false, false) => 0.0,
                (true, true) => {
                    if sp > sn {
                        let margin = (1.0 - (sn - sp).exp()).max(1e-7).ln();
                        100.0 + sp + margin
                    } else if sn > sp {
                        let margin = (1.0 - (sp - sn).exp()).max(1e-7).ln();
                        -100.0 - (sn + margin)
                    } else {
                        0.0
                    }
                }
            };
            scored.push((j, score));
        }

        if k_sel < seq_k {
            scored.select_nth_unstable_by(k_sel - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(k_sel);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.push(scored.iter().map(|&(idx, _)| idx).collect());
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
        fn next_i8(&mut self) -> i8 {
            (self.next_u64() & 0xFF) as i8
        }
    }

    #[test]
    fn test_tropical_matmul_nt_f32_neon_matches_scalar_bit_for_bit() {
        let mut rng = XorShift64(0x1122_3344_5566_7788);
        for &(m, n, k) in &[
            (1, 1, 0),
            (3, 5, 1),
            (4, 7, 3),
            (5, 8, 4),
            (7, 13, 15),
            (9, 17, 33),
            (6, 11, 64),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 10.0).collect();
            let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 10.0).collect();

            let mut got = vec![0.0f32; m * n];
            let mut want = vec![0.0f32; m * n];
            tropical_matmul_nt_f32(&a, &b, m, n, k, &mut got);
            tropical_matmul_nt_f32_scalar(&a, &b, m, n, k, &mut want);

            for idx in 0..m * n {
                assert_eq!(
                    got[idx].to_bits(),
                    want[idx].to_bits(),
                    "f32 mismatch at ({m},{n},{k}) idx={idx}: got={}, want={}",
                    got[idx],
                    want[idx]
                );
            }
        }
    }

    #[test]
    fn test_tropical_matmul_nt_f32_witness_matches_scalar_exact_including_ties() {
        let mut rng = XorShift64(0xABCD_EF01_2345_6789);
        for &(m, n, k) in &[(3, 4, 1), (4, 5, 3), (5, 7, 12), (6, 9, 29)] {
            let mut a: Vec<f32> = (0..m * k).map(|_| (rng.next_u64() % 7) as f32 - 3.0).collect();
            let mut b: Vec<f32> = (0..n * k).map(|_| (rng.next_u64() % 7) as f32 - 3.0).collect();
            // Small integer values force frequent exact ties across lanes!
            if k >= 8 {
                a[1] = 10.0;
                b[1] = 10.0;
                a[5] = 10.0;
                b[5] = 10.0;
            }

            let mut out_got = vec![0.0f32; m * n];
            let mut out_want = vec![0.0f32; m * n];
            let mut wit_want = vec![0usize; m * n];

            let wit_got = tropical_matmul_nt_f32_with_witness(&a, &b, m, n, k, &mut out_got);
            tropical_matmul_nt_f32_witness_scalar(&a, &b, m, n, k, &mut out_want, &mut wit_want);

            for idx in 0..m * n {
                assert_eq!(out_got[idx].to_bits(), out_want[idx].to_bits());
                assert_eq!(
                    wit_got[idx], wit_want[idx],
                    "witness tie-break mismatch at ({m},{n},{k}) idx={idx}"
                );
            }
        }
    }

    #[test]
    fn test_tropical_matmul_nt_i8_multiplier_free_matches_scalar_bit_for_bit() {
        let mut rng = XorShift64(0xFEED_FACE_C0DE_CAFE);
        for &(m, n, k) in &[
            (2, 3, 0),
            (3, 5, 1),
            (4, 7, 7),
            (5, 8, 8),
            (5, 9, 15),
            (6, 11, 16),
            (7, 13, 25),
            (8, 17, 67),
        ] {
            let mut a: Vec<i8> = (0..m * k).map(|_| rng.next_i8()).collect();
            let mut b: Vec<i8> = (0..n * k).map(|_| rng.next_i8()).collect();
            // Stress i8 extreme sums (-128 + -128 = -256, 127 + 127 = +254)
            if !a.is_empty() && !b.is_empty() {
                a[0] = i8::MIN;
                b[0] = i8::MIN;
                let last_a = a.len() - 1;
                let last_b = b.len() - 1;
                a[last_a] = i8::MAX;
                b[last_b] = i8::MAX;
            }

            let mut got = vec![0i16; m * n];
            let mut want = vec![0i16; m * n];
            tropical_matmul_nt_i8(&a, &b, m, n, k, &mut got);
            tropical_matmul_nt_i8_scalar(&a, &b, m, n, k, &mut want);

            assert_eq!(got, want, "i8 bit-for-bit mismatch at ({m},{n},{k})");
        }
    }

    /// Estimate the best possible rank-`r` Euclidean Frobenius error via power iteration SVD
    /// (to prove our synthetic tropical rank-r matrix truly has high Euclidean rank!).
    fn euclidean_low_rank_rel_error(mat: &[f32], m: usize, n: usize, rank: usize) -> f32 {
        let mut residual = mat.to_vec();
        let orig_norm_sq: f64 = mat.iter().map(|&v| (v as f64) * (v as f64)).sum();

        for _ in 0..rank {
            let mut v = vec![1.0f64 / (n as f64).sqrt(); n];
            let mut u = vec![0.0f64; m];
            for _ in 0..40 {
                // u = R v
                for i in 0..m {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += (residual[i * n + j] as f64) * v[j];
                    }
                    u[i] = s;
                }
                let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                if un < 1e-12 {
                    break;
                }
                for x in u.iter_mut() {
                    *x /= un;
                }
                // v = R^T u
                for j in 0..n {
                    let mut s = 0.0;
                    for i in 0..m {
                        s += (residual[i * n + j] as f64) * u[i];
                    }
                    v[j] = s;
                }
                let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if vn < 1e-12 {
                    break;
                }
                for x in v.iter_mut() {
                    *x /= vn;
                }
            }
            // sigma = u^T R v
            let mut sigma = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    sigma += u[i] * (residual[i * n + j] as f64) * v[j];
                }
            }
            for i in 0..m {
                for j in 0..n {
                    residual[i * n + j] -= (sigma * u[i] * v[j]) as f32;
                }
            }
        }
        let rem_sq: f64 = residual.iter().map(|&v| (v as f64) * (v as f64)).sum();
        (rem_sq / orig_norm_sq).sqrt() as f32
    }

    #[test]
    fn test_factorize_tropical_low_rank_recovers_full_euclidean_rank_matrix() {
        let mut rng = XorShift64(0x2026_0314_2718_2818);
        let (m, n, r) = (24, 24, 3);

        // Construct a purely random EXACT tropical rank-3 matrix M = U_true ⊗ V_true^T
        // (no planted rows!) whose piecewise-max boundaries yield high/full Euclidean rank.
        let u_true: Vec<f32> = (0..m * r).map(|_| rng.next_f32() * 6.0).collect();
        let v_true: Vec<f32> = (0..n * r).map(|_| rng.next_f32() * 6.0).collect();

        let mut mat = vec![0.0f32; m * n];
        tropical_matmul_nt_f32(&u_true, &v_true, m, n, r, &mut mat);

        let svd_rel_err = euclidean_low_rank_rel_error(&mat, m, n, r);
        let fac = factorize_tropical_low_rank(&mat, m, n, r, 150);
        let trop_rel_err = fac.relative_error(&mat);

        // Verify the matrix really is hard for Euclidean rank-3 SVD, while tropical rank-3 nails it!
        assert!(
            svd_rel_err > 0.15,
            "test matrix should have significant Euclidean rank>3 residual, got {svd_rel_err:.4}"
        );
        assert!(
            trop_rel_err < 0.01,
            "tropical factorization failed to recover tropical rank-{r} matrix: trop_err={trop_rel_err:.4} vs svd_err={svd_rel_err:.4}"
        );
        assert!(
            trop_rel_err < svd_rel_err * 0.05,
            "expected tropical rank-{r} to vastly beat Euclidean SVD: trop={trop_rel_err:.4}, svd={svd_rel_err:.4}"
        );
    }

    #[test]
    fn test_tropical_attention_candidates_selects_aligned_keys() {
        let mut rng = XorShift64(0x7777_8888_9999_AAAA);
        let seq_q = 4;
        let seq_k = 32;
        let head_dim = 16;
        let top_k = 4;

        let q: Vec<f32> = (0..seq_q * head_dim)
            .map(|_| rng.next_f32() * 0.5)
            .collect();
        let mut k: Vec<f32> = (0..seq_k * head_dim)
            .map(|_| rng.next_f32() * 0.5)
            .collect();

        // Plant an exact strong match and an exact anti-match for each query i.
        for i in 0..seq_q {
            let match_key = (i * 7 + 3) % seq_k;
            let anti_key = (match_key + 1) % seq_k;
            for d in 0..head_dim {
                k[match_key * head_dim + d] = q[i * head_dim + d] * 6.0;
                k[anti_key * head_dim + d] = -q[i * head_dim + d] * 6.0;
            }
        }

        let cands = tropical_attention_candidates(&q, &k, seq_q, seq_k, head_dim, top_k);
        assert_eq!(cands.len(), seq_q);
        for i in 0..seq_q {
            let match_key = (i * 7 + 3) % seq_k;
            let anti_key = (match_key + 1) % seq_k;
            assert_eq!(cands[i].len(), top_k);
            assert_eq!(
                cands[i][0], match_key,
                "query {i}: expected planted match key {match_key} at rank 0, got {:?}",
                cands[i]
            );
            assert!(
                !cands[i].contains(&anti_key),
                "query {i}: anti-aligned key {anti_key} should not be in top-{top_k}: {:?}",
                cands[i]
            );
        }
    }
}
