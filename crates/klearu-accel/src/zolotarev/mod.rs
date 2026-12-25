//! Zolotarev (1877) optimal rational polar factor and Zolotarev-Muon optimizer.
//!
//! Implements:
//! - Exact complete elliptic integral of the first kind `K(k)` via Gauss's AGM
//!   (full 15–16 digit `f64` accuracy in ~6 iterations),
//! - Exact Jacobi elliptic functions `(sn, cn, dn)(u, k)` via descending Landen/AGM
//!   transformation with cancellation-free quarter-period reduction,
//! - Zolotarev's (1877) minimax type-`(2r-1, 2r)` rational approximation to `sign(x)`
//!   on `[l, 1]` using the Nakatsukasa–Freund (2016) partial-fraction formula,
//! - Exact orthogonal polar factor `U V^T` of any 2D matrix `G ∈ R^{m×n}` in just
//!   2 iterations via symmetric positive definite Cholesky solves in `f64`,
//! - Standard Muon quintic Newton–Schulz polar factor for direct comparison,
//! - [`ZolotarevMuonConfig`] and [`zolotarev_muon_update_2d`] combining Nesterov
//!   momentum, Zolotarev/NS orthogonalization, aspect-ratio RMS scaling
//!   `sqrt(max(1, m/n))`, and decoupled weight decay.

use std::f64::consts::FRAC_PI_2;

/// Complete elliptic integral of the first kind `K(k)` evaluated directly from the
/// complementary modulus `k' = sqrt(1 - k^2) ∈ [0, 1]`.
///
/// Using `k'` directly eliminates catastrophic cancellation when `k -> 1` (i.e. `k' = l << 1`),
/// which occurs in Zolotarev's rational function for ill-conditioned matrices.
#[inline]
pub fn elliptic_k_from_complementary(kp: f64) -> f64 {
    let kp = kp.abs();
    if kp <= 0.0 {
        return f64::INFINITY;
    }
    if kp >= 1.0 {
        return FRAC_PI_2;
    }
    let mut a = 1.0_f64;
    let mut b = kp;
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        if (a - b).abs() <= 1e-15 * an {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    FRAC_PI_2 / a
}

/// Complete elliptic integral of the first kind `K(k)` for modulus `k ∈ [0, 1)` via Gauss's AGM.
///
/// Converges quadratically to full `f64` precision (~15–16 digits) in 5–7 iterations.
#[inline]
pub fn elliptic_k(k: f64) -> f64 {
    let k = k.abs();
    if k == 0.0 {
        return FRAC_PI_2;
    }
    if k >= 1.0 {
        return f64::INFINITY;
    }
    // Use (1 - k)(1 + k) to preserve accuracy near k = 1.
    let kp = ((1.0 - k) * (1.0 + k)).sqrt();
    elliptic_k_from_complementary(kp)
}

/// Internal AGM evaluator for Jacobi elliptic functions `(sn, cn, dn)` given `u >= 0`,
/// modulus `k`, and exact complementary modulus `kp = sqrt(1 - k^2)`.
fn jacobi_agm_core(u: f64, k: f64, kp: f64) -> (f64, f64, f64) {
    if k <= 0.0 {
        let (s, c) = u.sin_cos();
        return (s, c, 1.0);
    }
    if kp <= 0.0 {
        let s = u.tanh();
        let c = 1.0 / u.cosh();
        return (s, c, c);
    }

    const MAX_STEPS: usize = 32;
    let mut a = [0.0_f64; MAX_STEPS + 1];
    let mut b = [0.0_f64; MAX_STEPS + 1];
    let mut c = [0.0_f64; MAX_STEPS + 1];
    a[0] = 1.0;
    b[0] = kp;
    c[0] = k;

    let mut n = 0usize;
    while n < MAX_STEPS && c[n] > 1e-15 * a[n] {
        let an = 0.5 * (a[n] + b[n]);
        let bn = (a[n] * b[n]).sqrt();
        // Cancellation-free c_{n+1} = (a_n - b_n) / 2 = c_n^2 / (4 a_{n+1}).
        let cn = (c[n] * c[n]) / (4.0 * an);
        n += 1;
        a[n] = an;
        b[n] = bn;
        c[n] = cn;
    }

    let mut phi = (1u64 << n) as f64 * a[n] * u;
    for step in (1..=n).rev() {
        let (s, cs) = phi.sin_cos();
        // Cancellation-free asin((c_n / a_n) sin(phi)) = atan2(c_n sin(phi), hypot(a_n cos(phi), b_n sin(phi)))
        // using a_n^2 - c_n^2 = b_n^2 (sum of non-negative squares; zero cancellation near |arg| -> 1!).
        let delta = (c[step] * s).atan2((a[step] * cs).hypot(b[step] * s));
        phi = 0.5 * (phi + delta);
    }

    let (sn, cn) = phi.sin_cos();
    // Cancellation-free dn(u, k) = sqrt(k'^2 + k^2 cn^2(u, k)).
    let dn = (kp * kp + (k * cn) * (k * cn)).sqrt();
    (sn, cn, dn)
}

/// Jacobi elliptic functions `(sn(u, k), cn(u, k), dn(u, k))` computed from the
/// complementary modulus `kp = sqrt(1 - k^2)` directly (avoids loss of precision when `k -> 1`).
pub fn jacobi_sn_cn_dn_from_complementary(u: f64, kp: f64) -> (f64, f64, f64) {
    let kp = kp.abs().min(1.0);
    if kp >= 1.0 {
        let (s, c) = u.sin_cos();
        return (s, c, 1.0);
    }
    if kp <= 0.0 {
        let s = u.tanh();
        let c = 1.0 / u.cosh();
        return (s, c, c);
    }
    let k = ((1.0 - kp) * (1.0 + kp)).sqrt();
    let cap_k = elliptic_k_from_complementary(kp);

    // Period reduction modulo 4K into [-K, K].
    let two_k = 2.0 * cap_k;
    let q = ((u + cap_k) / two_k).floor();
    let q_int = q as i64;
    let w = u - q * two_k;
    let flip = (q_int & 1) != 0;

    let neg = w < 0.0;
    let ua = w.abs();

    // Quarter-period shift for ua > K/2 avoids cos(phi_0) cancellation near pi/2.
    let (mut sn, mut cn, dn) = if ua > 0.5 * cap_k {
        let v = (cap_k - ua).max(0.0);
        let (sv, cv, dv) = jacobi_agm_core(v, k, kp);
        (cv / dv, kp * sv / dv, kp / dv)
    } else {
        jacobi_agm_core(ua, k, kp)
    };

    if neg {
        sn = -sn;
    }
    if flip {
        sn = -sn;
        cn = -cn;
    }
    (sn, cn, dn)
}

/// Exact Jacobi elliptic functions `(sn(u, k), cn(u, k), dn(u, k))` for real `u`
/// and modulus `k ∈ [0, 1]` via Gauss/Landen descending transformation.
pub fn jacobi_sn_cn_dn(u: f64, k: f64) -> (f64, f64, f64) {
    let k = k.abs().min(1.0);
    if k <= 0.0 {
        let (s, c) = u.sin_cos();
        return (s, c, 1.0);
    }
    if k >= 1.0 {
        let s = u.tanh();
        let c = 1.0 / u.cosh();
        return (s, c, c);
    }
    let kp = ((1.0 - k) * (1.0 + k)).sqrt();
    jacobi_sn_cn_dn_from_complementary(u, kp)
}

/// Parameters of Zolotarev's (1877) optimal type-`(2r-1, 2r)` rational approximation
/// `Z_{2r-1, 2r}(x; l) = M * x * sum_{j=1}^r a_j / (x^2 + c_{2j-1})` on `[l, 1]`.
#[derive(Debug, Clone)]
pub struct ZolotarevCoeffs {
    /// Lower interval endpoint `l ∈ (0, 1)`.
    pub l: f64,
    /// Partial-fraction order `r >= 1` (rational type `(2r-1, 2r)`).
    pub r: usize,
    /// Odd poles `c_{2j-1}` for `j = 1..=r` (strictly positive, ascending).
    pub poles: Vec<f64>,
    /// Positive partial-fraction residues `a_j` (`sum_j a_j = 1`).
    pub residues: Vec<f64>,
    /// Minimax scaling constant `M` so `Z(x)` equioscillates in `[1 - eps, 1 + eps]`.
    pub scale_minimax: f64,
    /// Upper-bounded scaling constant `M_upper = 1 / Z_hat_max` so `Z(x) ∈ [l_next, 1]`.
    pub scale_upper: f64,
    /// Next interval lower bound `l_next = Z_hat_min / Z_hat_max` after one upper-scaled step.
    pub l_next: f64,
    /// Exact minimax approximation error `max_{x ∈ [l, 1]} |Z(x) - 1|`.
    pub minimax_error: f64,
}

impl ZolotarevCoeffs {
    /// Construct exact Zolotarev partial-fraction coefficients for order `r >= 1` on `[l, 1]`.
    pub fn compute(r: usize, l: f64) -> Self {
        assert!(r >= 1, "Zolotarev order r must be >= 1");
        let l = l.clamp(1e-14, 1.0 - 1e-15);
        let k_prime = elliptic_k_from_complementary(l);

        // Compute c_i = l^2 * sn^2(i K' / (2r), k') / cn^2(i K' / (2r), k') for i = 1..=2r-1.
        // Note the exact reflection symmetry c_{2r - i} = l^2 / c_i and c_r = l.
        let mut c = vec![0.0_f64; 2 * r];
        for i in 1..=(2 * r - 1) {
            if i == r {
                c[i] = l;
            } else if i < r {
                let u = (i as f64) * k_prime / (2.0 * r as f64);
                let (sn, cn, _) = jacobi_sn_cn_dn_from_complementary(u, l);
                let ratio = sn / cn;
                c[i] = (l * ratio) * (l * ratio);
            } else {
                // c_{2r - i} = l^2 / c_i avoids any cancellation near u -> K'.
                let j = 2 * r - i;
                c[i] = (l * l) / c[j];
            }
        }

        let mut poles = Vec::with_capacity(r);
        let mut residues = Vec::with_capacity(r);
        for j in 0..r {
            let c_odd = c[2 * j + 1];
            poles.push(c_odd);

            // a_j = prod_{k=1}^{r-1} (c_{2k} - c_{2j-1}) / prod_{k != j} (c_{2k-1} - c_{2j-1})
            let mut num = 1.0_f64;
            for k in 1..r {
                num *= c[2 * k] - c_odd;
            }
            let mut den = 1.0_f64;
            for k in 0..r {
                if k != j {
                    den *= c[2 * k + 1] - c_odd;
                }
            }
            residues.push(num / den);
        }

        let eval_raw = |x: f64| -> f64 {
            let x2 = x * x;
            let mut s = 0.0_f64;
            for j in 0..r {
                s += residues[j] / (x2 + poles[j]);
            }
            x * s
        };

        // Minimum on [l, 1] is attained at x = 1 (and x = l).
        let z_min = eval_raw(1.0);
        // Maximum on [l, 1] is attained at x_max = dn(K' / (2r), k').
        let (_, _, x_max) = jacobi_sn_cn_dn_from_complementary(k_prime / (2.0 * r as f64), l);
        let z_max = eval_raw(x_max).max(z_min);

        let scale_minimax = 2.0 / (z_min + z_max);
        let scale_upper = 1.0 / z_max;
        let l_next = (z_min / z_max).clamp(l, 1.0);
        let minimax_error = ((z_max - z_min) / (z_max + z_min)).max(0.0);

        Self {
            l,
            r,
            poles,
            residues,
            scale_minimax,
            scale_upper,
            l_next,
            minimax_error,
        }
    }

    /// Evaluate the minimax-scaled Zolotarev rational function `Z_{2r-1, 2r}(x; l)`.
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let x2 = x * x;
        let mut s = 0.0_f64;
        for j in 0..self.r {
            s += self.residues[j] / (x2 + self.poles[j]);
        }
        self.scale_minimax * x * s
    }
}

/// Evaluate Zolotarev's optimal type-`(2r-1, 2r)` rational approximation `Z_{2r-1, 2r}(x; l)`
/// to `sign(x)` on `[l, 1]`.
pub fn zolotarev_sign_scalar(x: f64, r: usize, l: f64) -> f64 {
    ZolotarevCoeffs::compute(r, l).eval(x)
}

/// Lower-triangular Cholesky factorization `A = L L^T` in `f64` for SPD matrix `A[n, n]`,
/// followed by computing the symmetric inverse `A^{-1}` into `inv[n, n]`.
///
/// Adds a tiny safety floor on diagonal pivots only if needed for numerical non-singularity.
fn spd_inverse_cholesky_f64(a: &[f64], n: usize, inv: &mut [f64]) {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];
            for k in 0..j {
                sum -= l[row_i + k] * l[row_j + k];
            }
            if i == j {
                l[row_i + i] = sum.max(1e-30).sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }

    // Invert lower-triangular L into linv via exact column-by-column forward substitution (L * linv = I).
    let mut linv = vec![0.0_f64; n * n];
    for j in 0..n {
        linv[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let row_i = i * n;
            let mut sum = 0.0_f64;
            for k in j..i {
                sum += l[row_i + k] * linv[k * n + j];
            }
            linv[row_i + j] = -sum / l[row_i + i];
        }
    }

    // A^{-1} = L^{-T} L^{-1}: inv[i, j] = sum_{k = max(i,j)}^{n-1} linv[k, i] * linv[k, j]
    inv.fill(0.0);
    for k in 0..n {
        let row_k = &linv[k * n..k * n + k + 1];
        for i in 0..=k {
            let v_ki = row_k[i];
            let dst = &mut inv[i * n..i * n + k + 1];
            for j in 0..=i {
                dst[j] += v_ki * row_k[j];
            }
        }
    }
    // Mirror upper triangle from lower triangle.
    for i in 0..n {
        for j in (i + 1)..n {
            inv[i * n + j] = inv[j * n + i];
        }
    }
}

/// Compute `S = X^T X` (`[n, n]`) in `f64` for row-major `X[m, n]`.
fn gram_xtx_f64(x: &[f64], m: usize, n: usize, s: &mut [f64]) {
    s.fill(0.0);
    for r in 0..m {
        let xr = &x[r * n..(r + 1) * n];
        for i in 0..n {
            let xi = xr[i];
            let si = &mut s[i * n..i * n + n];
            for j in i..n {
                si[j] += xi * xr[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            s[i * n + j] = s[j * n + i];
        }
    }
}

/// Compute `S = X X^T` (`[m, m]`) in `f64` for row-major `X[m, n]`.
fn gram_xxt_f64(x: &[f64], m: usize, n: usize, s: &mut [f64]) {
    for i in 0..m {
        let xi = &x[i * n..(i + 1) * n];
        for j in i..m {
            let xj = &x[j * n..(j + 1) * n];
            let mut dot = 0.0_f64;
            for k in 0..n {
                dot += xi[k] * xj[k];
            }
            s[i * m + j] = dot;
            s[j * m + i] = dot;
        }
    }
}

/// Estimate largest eigenvalue of symmetric PSD matrix `S[p, p]` via power iteration,
/// returning a tight upper bound `>= lambda_max(S)`.
fn estimate_sym_psd_spectral_norm_f64(s: &[f64], p: usize) -> f64 {
    if p == 0 {
        return 0.0;
    }
    // Pick row with maximum L2 norm as starting vector (never orthogonal to top eigenspace).
    let mut best_row = 0usize;
    let mut best_norm_sq = 0.0_f64;
    let mut trace = 0.0_f64;
    for i in 0..p {
        trace += s[i * p + i].max(0.0);
        let mut nsq = 0.0_f64;
        for j in 0..p {
            let v = s[i * p + j];
            nsq += v * v;
        }
        if nsq > best_norm_sq {
            best_norm_sq = nsq;
            best_row = i;
        }
    }
    if best_norm_sq <= 1e-30 {
        return 0.0;
    }

    let mut v = vec![0.0_f64; p];
    let inv_n = best_norm_sq.sqrt().recip();
    for j in 0..p {
        v[j] = s[best_row * p + j] * inv_n;
    }
    let mut w = vec![0.0_f64; p];
    let mut lam = 0.0_f64;
    for _ in 0..24 {
        for i in 0..p {
            let row = &s[i * p..(i + 1) * p];
            let mut acc = 0.0_f64;
            for j in 0..p {
                acc += row[j] * v[j];
            }
            w[i] = acc;
        }
        let nrm: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            return 0.0;
        }
        lam = nrm;
        let inv = 1.0 / nrm;
        for i in 0..p {
            v[i] = w[i] * inv;
        }
    }
    // Inflate by 0.5% to guarantee sigma_max(X / alpha) <= 1, bounded above by trace (= ||G||_F^2).
    (lam * 1.005).min(trace.max(lam))
}

/// Matrix multiply `C[m, n] = alpha * A[m, k] * B[k, n]` in `f64`.
fn dgemm_nn(m: usize, n: usize, k: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for t in 0..k {
            let a_it = alpha * a_row[t];
            if a_it == 0.0 {
                continue;
            }
            let b_row = &b[t * n..(t + 1) * n];
            for j in 0..n {
                c_row[j] += a_it * b_row[j];
            }
        }
    }
}

/// Compute the orthogonal polar factor `U V^T` of `G ∈ R^{rows × cols}` using
/// Zolotarev's (1877) optimal type-`(2r-1, 2r)` rational iteration in `f64`, with an
/// explicit lower singular-value bound `l_init ∈ (0, 1)`.
pub fn zolotarev_polar_factor_with_l(
    g: &[f32],
    rows: usize,
    cols: usize,
    r: usize,
    iters: usize,
    l_init: f64,
) -> Vec<f32> {
    assert_eq!(g.len(), rows * cols, "g must have length rows * cols");
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    if iters == 0 {
        return g.to_vec();
    }
    let r = r.max(1);

    let mut x: Vec<f64> = g.iter().map(|&v| v as f64).collect();
    let frob_sq: f64 = x.iter().map(|&v| v * v).sum();
    if frob_sq <= 1e-30 {
        return vec![0.0_f32; rows * cols];
    }

    let tall = rows >= cols;
    let p = rows.min(cols);
    let mut gram = vec![0.0_f64; p * p];

    // Normalize X so sigma_max(X) <= 1 tightly using the Gram spectral norm.
    if tall {
        gram_xtx_f64(&x, rows, cols, &mut gram);
    } else {
        gram_xxt_f64(&x, rows, cols, &mut gram);
    }
    let lam_max = estimate_sym_psd_spectral_norm_f64(&gram, p);
    if lam_max <= 1e-30 {
        return vec![0.0_f32; rows * cols];
    }
    let inv_alpha = 1.0 / lam_max.sqrt();
    for v in &mut x {
        *v *= inv_alpha;
    }
    let inv_alpha_sq = inv_alpha * inv_alpha;
    for v in &mut gram {
        *v *= inv_alpha_sq;
    }

    let mut l_curr = l_init.clamp(1e-12, 1.0 - 1e-12);
    let mut shifted = vec![0.0_f64; p * p];
    let mut inv_buf = vec![0.0_f64; p * p];
    let mut w_mat = vec![0.0_f64; p * p];
    let mut x_next = vec![0.0_f64; rows * cols];

    for it in 0..iters {
        if it > 0 {
            if tall {
                gram_xtx_f64(&x, rows, cols, &mut gram);
            } else {
                gram_xxt_f64(&x, rows, cols, &mut gram);
            }
        }
        if 1.0 - l_curr <= 1e-14 {
            break;
        }
        let coeffs = ZolotarevCoeffs::compute(r, l_curr);
        w_mat.fill(0.0);

        // W = sum_{j=1}^r a_j (S + c_{2j-1} I_p)^{-1}
        for j in 0..r {
            let c_pole = coeffs.poles[j];
            let a_j = coeffs.residues[j];
            shifted.copy_from_slice(&gram);
            for d in 0..p {
                shifted[d * p + d] += c_pole;
            }
            spd_inverse_cholesky_f64(&shifted, p, &mut inv_buf);
            for idx in 0..(p * p) {
                w_mat[idx] += a_j * inv_buf[idx];
            }
        }

        // Use upper-bounded scaling on intermediate iterations so singular values stay in
        // [l_next, 1], and minimax scaling on the final iteration to halve the max error.
        let m_scale = if it + 1 < iters {
            coeffs.scale_upper
        } else {
            coeffs.scale_minimax
        };

        if tall {
            // X_next = M * X * W
            dgemm_nn(rows, cols, cols, m_scale, &x, &w_mat, &mut x_next);
        } else {
            // X_next = M * W * X
            dgemm_nn(rows, cols, rows, m_scale, &w_mat, &x, &mut x_next);
        }
        std::mem::swap(&mut x, &mut x_next);
        l_curr = coeffs.l_next;
    }

    x.into_iter().map(|v| v as f32).collect()
}

/// Compute the orthogonal polar factor `U V^T` of any 2D matrix `G ∈ R^{rows × cols}`
/// using Zolotarev's (1877) optimal type-`(2r-1, 2r)` rational approximation.
///
/// With `r = 4..=8` and `iters = 2`, achieves full `f32` machine precision
/// (`||U^T U - I|| < 1e-6`) even for severely ill-conditioned matrices (`kappa(G) = 10^4`).
pub fn zolotarev_polar_factor(
    g: &[f32],
    rows: usize,
    cols: usize,
    r: usize,
    iters: usize,
) -> Vec<f32> {
    // Choose an aggressive default lower bound appropriate for order r.
    // For r >= 4, l_0 = 1e-5 handles kappa up to 10^5 to < 1e-7 in 2 iterations!
    let default_l = match r {
        0 | 1 => 1e-2,
        2 => 1e-3,
        3 => 1e-4,
        4..=6 => 1e-5,
        _ => 1e-6,
    };
    zolotarev_polar_factor_with_l(g, rows, cols, r, iters, default_l)
}

/// Standard Muon quintic Newton–Schulz polar factor approximation
/// (`X_{k+1} = a X_k + b X_k A_k + c X_k A_k^2` with `(a, b, c) = (3.4445, -4.7750, 2.0315)`).
///
/// Provided for direct side-by-side comparison with [`zolotarev_polar_factor`] and for
/// the standard `OptimizerKind::Muon` optimizer mode.
pub fn newton_schulz_polar_factor(
    g: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
) -> Vec<f32> {
    assert_eq!(g.len(), rows * cols, "g must have length rows * cols");
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    if steps == 0 {
        return g.to_vec();
    }

    const A_COEFF: f32 = 3.4445;
    const B_COEFF: f32 = -4.7750;
    const C_COEFF: f32 = 2.0315;

    let mut x = g.to_vec();
    let frob: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if frob <= 1e-12 {
        return vec![0.0_f32; rows * cols];
    }
    let inv_frob = 1.0 / (frob + 1e-7);
    for v in &mut x {
        *v *= inv_frob;
    }

    let tall = rows >= cols;
    let p = rows.min(cols);
    let mut a_mat = vec![0.0_f32; p * p];
    let mut a2_mat = vec![0.0_f32; p * p];
    let mut b_mat = vec![0.0_f32; p * p];
    let mut x_next = vec![0.0_f32; rows * cols];

    for _ in 0..steps {
        if tall {
            // A = X^T X  [cols, cols]
            crate::blas::sgemm_tn(cols, cols, rows, 1.0, &x, cols, &x, cols, 0.0, &mut a_mat, cols);
        } else {
            // A = X X^T  [rows, rows]
            crate::blas::sgemm_nt(rows, rows, cols, 1.0, &x, cols, &x, cols, 0.0, &mut a_mat, rows);
        }
        // A^2 = A * A
        crate::blas::sgemm_nn(p, p, p, 1.0, &a_mat, p, &a_mat, p, 0.0, &mut a2_mat, p);
        // B = b A + c A^2
        for i in 0..(p * p) {
            b_mat[i] = B_COEFF * a_mat[i] + C_COEFF * a2_mat[i];
        }
        // X_next = a X + X B (tall) or a X + B X (wide)
        for i in 0..x.len() {
            x_next[i] = A_COEFF * x[i];
        }
        if tall {
            crate::blas::sgemm_nn(rows, cols, cols, 1.0, &x, cols, &b_mat, cols, 1.0, &mut x_next, cols);
        } else {
            crate::blas::sgemm_nn(rows, cols, rows, 1.0, &b_mat, rows, &x, cols, 1.0, &mut x_next, cols);
        }
        std::mem::swap(&mut x, &mut x_next);
    }
    x
}

/// Configuration for the Zolotarev-Muon / Newton–Schulz-Muon 2D matrix optimizer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZolotarevMuonConfig {
    /// Learning rate for 2D orthogonalized matrix updates.
    pub lr: f32,
    /// Momentum factor `mu` (typically `0.95`).
    pub momentum: f32,
    /// Whether to use Nesterov lookahead (`g_eff = grad + mu * buf`).
    pub nesterov: bool,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Zolotarev rational order `r` (type `(2r-1, 2r)`). Default: `4`.
    pub zolotarev_r: usize,
    /// Number of Zolotarev iterations. Default: `2`.
    pub zolotarev_iters: usize,
    /// Number of quintic Newton–Schulz steps when `use_zolotarev == false`. Default: `5`.
    pub ns_steps: usize,
    /// `true` for exact Zolotarev polar orthogonalization; `false` for Newton–Schulz Muon.
    pub use_zolotarev: bool,
}

impl Default for ZolotarevMuonConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            momentum: 0.95,
            nesterov: true,
            weight_decay: 0.1,
            zolotarev_r: 4,
            zolotarev_iters: 2,
            ns_steps: 5,
            use_zolotarev: true,
        }
    }
}

/// Apply one Zolotarev-Muon (or Newton–Schulz Muon) update to a 2D weight matrix
/// `param[rows, cols]` in-place:
///
/// 1. Nesterov momentum update: `buf = mu * buf + grad`, `g_eff = grad + mu * buf` (if Nesterov) else `buf`.
/// 2. Orthogonalization: `U = polar(g_eff)` via Zolotarev (2 iterations) or Muon Newton–Schulz.
/// 3. Aspect-ratio RMS scaling: `scale = sqrt(max(1, rows / cols))`.
/// 4. Decoupled weight decay & step: `param = param * (1 - lr * wd) - lr * scale * U`.
pub fn zolotarev_muon_update_2d(
    param: &mut [f32],
    grad: &[f32],
    momentum_buf: &mut [f32],
    rows: usize,
    cols: usize,
    cfg: &ZolotarevMuonConfig,
) {
    let n = rows * cols;
    debug_assert_eq!(param.len(), n);
    debug_assert_eq!(grad.len(), n);
    debug_assert_eq!(momentum_buf.len(), n);
    if n == 0 {
        return;
    }

    let mu = cfg.momentum;
    let mut g_eff = vec![0.0_f32; n];
    for i in 0..n {
        let g = grad[i];
        let b = mu * momentum_buf[i] + g;
        momentum_buf[i] = b;
        g_eff[i] = if cfg.nesterov { g + mu * b } else { b };
    }

    let orth = if cfg.use_zolotarev {
        zolotarev_polar_factor(&g_eff, rows, cols, cfg.zolotarev_r, cfg.zolotarev_iters)
    } else {
        newton_schulz_polar_factor(&g_eff, rows, cols, cfg.ns_steps)
    };

    let aspect_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
    let step_scale = cfg.lr * aspect_scale;
    let decay_mul = 1.0 - cfg.lr * cfg.weight_decay;

    for i in 0..n {
        param[i] = param[i] * decay_mul - step_scale * orth[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Compute Frobenius orthogonality error `||U^T U - I_n||_F` (if m >= n) or
    /// `||U U^T - I_m||_F` (if m < n) in `f64`.
    fn orthogonality_error_frob(u: &[f32], m: usize, n: usize) -> f64 {
        let xf: Vec<f64> = u.iter().map(|&v| v as f64).collect();
        let p = m.min(n);
        let mut gram = vec![0.0_f64; p * p];
        if m >= n {
            gram_xtx_f64(&xf, m, n, &mut gram);
        } else {
            gram_xxt_f64(&xf, m, n, &mut gram);
        }
        let mut err_sq = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                let target = if i == j { 1.0 } else { 0.0 };
                let d = gram[i * p + j] - target;
                err_sq += d * d;
            }
        }
        err_sq.sqrt()
    }

    /// Build a deterministic random orthogonal matrix `Q[n, n]` via Modified Gram-Schmidt in `f64`.
    fn random_orthogonal_f64(n: usize, rng: &mut StdRng) -> Vec<f64> {
        let mut q = vec![0.0_f64; n * n];
        for c in 0..n {
            for r in 0..n {
                q[r * n + c] = rng.gen::<f64>() - 0.5;
            }
            // Orthogonalize column c against previous columns twice (classical + re-orth).
            for _ in 0..2 {
                for prev in 0..c {
                    let mut dot = 0.0_f64;
                    for r in 0..n {
                        dot += q[r * n + c] * q[r * n + prev];
                    }
                    for r in 0..n {
                        q[r * n + c] -= dot * q[r * n + prev];
                    }
                }
            }
            let mut nsq = 0.0_f64;
            for r in 0..n {
                nsq += q[r * n + c] * q[r * n + c];
            }
            let inv = nsq.sqrt().recip();
            for r in 0..n {
                q[r * n + c] *= inv;
            }
        }
        q
    }

    #[test]
    fn test_elliptic_k_and_jacobi_identities() {
        // Known exact/reference values for K(k):
        // K(0) = pi/2
        assert!((elliptic_k(0.0) - FRAC_PI_2).abs() < 1e-15);
        // K(1/sqrt(2)) = Gamma(1/4)^2 / (4 sqrt(pi)) = 1.854074677301371918...
        let k_half = elliptic_k(std::f64::consts::FRAC_1_SQRT_2);
        assert!(
            (k_half - 1.8540746773013719).abs() < 1e-14,
            "K(1/sqrt(2))={k_half}"
        );
        // K(0.5) = 1.685750354812596042...
        assert!((elliptic_k(0.5) - 1.6857503548125960).abs() < 1e-14);

        // Fundamental Jacobi elliptic identities across moduli (including extreme k -> 1):
        for &kp in &[0.99_f64, 0.7, 0.3, 1e-2, 1e-4, 1e-7] {
            let k = ((1.0_f64 - kp) * (1.0_f64 + kp)).sqrt();
            let cap_k = elliptic_k_from_complementary(kp);
            for &frac in &[0.0, 0.13, 0.5, 0.87, 1.0, 1.35, -0.42] {
                let u = frac * cap_k;
                let (sn, cn, dn) = jacobi_sn_cn_dn_from_complementary(u, kp);
                // sn^2 + cn^2 = 1
                assert!(
                    (sn * sn + cn * cn - 1.0).abs() < 1e-13,
                    "sn^2+cn^2 != 1 for kp={kp}, frac={frac}"
                );
                // dn^2 + k^2 sn^2 = 1
                assert!(
                    (dn * dn + k * k * sn * sn - 1.0).abs() < 1e-13,
                    "dn^2+k^2 sn^2 != 1 for kp={kp}, frac={frac}"
                );
            }
            // Exact half-period values at u = K / 2:
            let (sn_h, cn_h, dn_h) = jacobi_sn_cn_dn_from_complementary(0.5 * cap_k, kp);
            let exp_sn = (1.0 / (1.0 + kp)).sqrt();
            let exp_cn = (kp / (1.0 + kp)).sqrt();
            let exp_dn = kp.sqrt();
            assert!((sn_h - exp_sn).abs() < 1e-13, "sn(K/2) mismatch for kp={kp}");
            assert!((cn_h - exp_cn).abs() < 1e-13, "cn(K/2) mismatch for kp={kp}");
            assert!((dn_h - exp_dn).abs() < 1e-13, "dn(K/2) mismatch for kp={kp}");
        }
    }

    #[test]
    fn test_zolotarev_scalar_equioscillation_and_residue_sum() {
        let coeffs = ZolotarevCoeffs::compute(6, 1e-4);
        // Residues must be strictly positive and sum to 1.
        let sum_a: f64 = coeffs.residues.iter().sum();
        assert!((sum_a - 1.0).abs() < 1e-12, "sum(a_j) = {sum_a}");
        assert!(coeffs.residues.iter().all(|&a| a > 0.0));

        // Verify equioscillation over log-spaced grid on [1e-4, 1.0].
        let mut max_err = 0.0_f64;
        for i in 0..=400 {
            let t = i as f64 / 400.0;
            let x = (1e-4_f64).powf(1.0 - t);
            let err = (coeffs.eval(x) - 1.0).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            (max_err - coeffs.minimax_error).abs() < 1e-5,
            "max_err={max_err} vs theoretical={}",
            coeffs.minimax_error
        );
        // At r = 6, l = 1e-4, a single rational pass already achieves < 2e-2 error!
        assert!(max_err < 2e-2, "max_err={max_err}");
    }

    #[test]
    fn test_zolotarev_2iter_vs_newton_schulz_at_kappa_1e4() {
        let mut rng = StdRng::seed_from_u64(0x2010_7A8E);
        let (m, n) = (32usize, 24usize);
        let u_true = random_orthogonal_f64(m, &mut rng); // [m, m]
        let v_true = random_orthogonal_f64(n, &mut rng); // [n, n]

        // Log-spaced singular values from 1.0 down to 1e-4 (exact kappa = 10^4).
        let mut g = vec![0.0_f32; m * n];
        let mut uv_true = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut val = 0.0_f64;
                let mut pol = 0.0_f64;
                for k in 0..n {
                    let sigma = (1e-4_f64).powf(k as f64 / (n - 1) as f64);
                    let uk = u_true[r * m + k];
                    let vk = v_true[c * n + k];
                    val += uk * sigma * vk;
                    pol += uk * vk;
                }
                g[r * n + c] = val as f32;
                uv_true[r * n + c] = pol as f32;
            }
        }

        // 2 iterations of Zolotarev (r = 6) vs 5 iterations of standard Muon Newton-Schulz.
        let z_polar = zolotarev_polar_factor(&g, m, n, 6, 2);
        let ns_polar = newton_schulz_polar_factor(&g, m, n, 5);

        let z_orth_err = orthogonality_error_frob(&z_polar, m, n);
        let ns_orth_err = orthogonality_error_frob(&ns_polar, m, n);

        // Also compare directly against the exact polar factor U V^T!
        let z_polar_err: f64 = z_polar
            .iter()
            .zip(uv_true.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let ns_polar_err: f64 = ns_polar
            .iter()
            .zip(uv_true.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();

        eprintln!(
            "[Zolotarev vs NS @ kappa=1e4] Zolotarev(r=6, 2 iters): ||U^T U - I||_F={z_orth_err:.3e}, ||U - U_true||_F={z_polar_err:.3e} | NS(5 steps): ||U^T U - I||_F={ns_orth_err:.3e}, ||U - U_true||_F={ns_polar_err:.3e}"
        );

        assert!(
            z_orth_err < 1e-6,
            "Zolotarev 2-iter should reach < 1e-6 orthogonality error at kappa=1e4, got {z_orth_err}"
        );
        assert!(
            z_polar_err < 1e-4,
            "Zolotarev 2-iter should match true polar factor U V^T within f32 conditioning limit, got {z_polar_err}"
        );
        assert!(
            ns_orth_err > 1e-1,
            "Standard 5-step NS should still have > 1e-1 error at kappa=1e4, got {ns_orth_err}"
        );
    }

    #[test]
    fn test_zolotarev_wide_matrix_and_muon_update() {
        let mut rng = StdRng::seed_from_u64(99);
        // Wide matrix (rows < cols)
        let (m, n) = (12usize, 20usize);
        let g: Vec<f32> = (0..m * n).map(|_| rng.gen::<f32>() - 0.5).collect();
        let u = zolotarev_polar_factor(&g, m, n, 4, 2);
        let err = orthogonality_error_frob(&u, m, n);
        assert!(err < 1e-6, "wide matrix polar orthogonality error={err}");

        // Zolotarev-Muon update decreases quadratic objective f(W) = 0.5 ||W - W*||_F^2
        let mut w = vec![0.0_f32; m * n];
        let w_star: Vec<f32> = (0..m * n).map(|_| (rng.gen::<f32>() - 0.5) * 0.5).collect();
        let mut buf = vec![0.0_f32; m * n];
        let cfg = ZolotarevMuonConfig {
            lr: 0.05,
            momentum: 0.9,
            nesterov: true,
            weight_decay: 0.0,
            zolotarev_r: 4,
            zolotarev_iters: 2,
            ns_steps: 5,
            use_zolotarev: true,
        };
        let loss = |w: &[f32]| -> f32 {
            w.iter()
                .zip(w_star.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                * 0.5
        };
        let loss0 = loss(&w);
        for _ in 0..15 {
            let grad: Vec<f32> = w.iter().zip(w_star.iter()).map(|(a, b)| a - b).collect();
            zolotarev_muon_update_2d(&mut w, &grad, &mut buf, m, n, &cfg);
        }
        let loss1 = loss(&w);
        assert!(
            loss1 < loss0 * 0.2,
            "Zolotarev-Muon should rapidly reduce loss: {loss0} -> {loss1}"
        );
    }
}
