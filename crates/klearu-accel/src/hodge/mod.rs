//! System AB: Discrete Exterior Calculus (DEC) & Matrix-Free 1-Hodge Laplacian
//! Decomposition on 2D Grids (Open Rectangles & Periodic 2-Tori).
//!
//! Represents a 2D cubical cell complex of size `H × W`:
//! - **0-forms** (vertex / pixel scalar potentials): length `H * W`,
//! - **1-forms** (directed edge vector/flux fields): [`EdgeField2d`] storing horizontal edges
//!   `(r, c) -> (r, c + 1)` and vertical edges `(r, c) -> (r + 1, c)`, supporting both open
//!   simply-connected grids (`periodic = false`, `β_1 = 0`) and wrap-around periodic 2-tori
//!   (`periodic = true`, `β_1 = 2` nontrivial harmonic pan modes),
//! - **2-forms** (oriented plaquette face vorticities / stream potentials): length
//!   `(H - 1) * (W - 1)` on open grids or `H * W` on periodic tori.
//!
//! All exterior calculus operators execute **matrix-free** in strictly `O(H W)` time and memory
//! and satisfy exact discrete de Rham cochain & adjointness identities to machine precision:
//! - `d_1 d_0 = 0` (`curl_1_to_2(grad_0_to_1(φ)) ≡ 0`)
//! - `d_0^* d_1^* = 0` (`div_1_to_0(rot_2_to_1(ψ)) ≡ 0`)
//! - `<d_0 φ, f> = <φ, d_0^* f>` and `<d_1 f, ψ> = <f, d_1^* ψ>`
//! - Exact 3-way orthogonal Hodge decomposition `f = d_0 φ + d_1^* ψ + h` with
//!   `L_1 h = (d_0 d_0^* + d_1^* d_1) h = 0`.

// ---------------------------------------------------------------------------
// 1-Form Data Structure
// ---------------------------------------------------------------------------

/// Discrete 1-form (directed edge field) on an `H × W` 2D grid.
///
/// - When `periodic == false` (open rectangle):
///   - `horiz` has length `h * (w - 1)`: edge `(r, c) -> (r, c + 1)` at `r * (w - 1) + c`.
///   - `vert` has length `(h - 1) * w`: edge `(r, c) -> (r + 1, c)` at `r * w + c`.
/// - When `periodic == true` (periodic 2-torus, `β_1 = 2`):
///   - `horiz` has length `h * w`: edge `(r, c) -> (r, (c + 1) % w)` at `r * w + c`.
///   - `vert` has length `h * w`: edge `(r, c) -> ((r + 1) % h, c)` at `r * w + c`.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeField2d {
    pub h: usize,
    pub w: usize,
    pub periodic: bool,
    pub horiz: Vec<f64>,
    pub vert: Vec<f64>,
}

impl EdgeField2d {
    /// Construct a zero 1-form on an open (non-periodic) `h × w` grid.
    pub fn zeros(h: usize, w: usize) -> Self {
        let nh = h.saturating_mul(w.saturating_sub(1));
        let nv = h.saturating_sub(1).saturating_mul(w);
        Self {
            h,
            w,
            periodic: false,
            horiz: vec![0.0_f64; nh],
            vert: vec![0.0_f64; nv],
        }
    }

    /// Construct a zero 1-form on a periodic `h × w` 2-torus.
    pub fn zeros_periodic(h: usize, w: usize) -> Self {
        let n = h.saturating_mul(w);
        Self {
            h,
            w,
            periodic: true,
            horiz: vec![0.0_f64; n],
            vert: vec![0.0_f64; n],
        }
    }

    /// Construct a zero 1-form with explicit `periodic` flag.
    pub fn zeros_with_bc(h: usize, w: usize, periodic: bool) -> Self {
        if periodic {
            Self::zeros_periodic(h, w)
        } else {
            Self::zeros(h, w)
        }
    }

    /// Construct a 1-form from raw edge arrays on an open grid, validating lengths.
    pub fn new(h: usize, w: usize, horiz: Vec<f64>, vert: Vec<f64>) -> Result<Self, String> {
        Self::new_with_bc(h, w, false, horiz, vert)
    }

    /// Construct a 1-form from raw edge arrays with explicit `periodic` flag, validating lengths.
    pub fn new_with_bc(
        h: usize,
        w: usize,
        periodic: bool,
        horiz: Vec<f64>,
        vert: Vec<f64>,
    ) -> Result<Self, String> {
        let (exp_h, exp_v) = expected_edge_counts(h, w, periodic);
        if horiz.len() != exp_h {
            return Err(format!(
                "horiz length {} != expected {exp_h} for {}x{} (periodic={periodic})",
                horiz.len(),
                h,
                w
            ));
        }
        if vert.len() != exp_v {
            return Err(format!(
                "vert length {} != expected {exp_v} for {}x{} (periodic={periodic})",
                vert.len(),
                h,
                w
            ));
        }
        Ok(Self {
            h,
            w,
            periodic,
            horiz,
            vert,
        })
    }

    /// Number of 0-cells (vertices).
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.h * self.w
    }

    /// Number of 1-cells (directed edges).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.horiz.len() + self.vert.len()
    }

    /// Number of 2-cells (plaquette faces).
    #[inline]
    pub fn num_faces(&self) -> usize {
        expected_face_count(self.h, self.w, self.periodic)
    }

    /// Validate internal buffer lengths against `(h, w, periodic)`.
    #[inline]
    fn assert_valid(&self) {
        let (exp_h, exp_v) = expected_edge_counts(self.h, self.w, self.periodic);
        assert_eq!(self.horiz.len(), exp_h, "EdgeField2d.horiz length mismatch");
        assert_eq!(self.vert.len(), exp_v, "EdgeField2d.vert length mismatch");
    }

    /// Euclidean inner product `<self, other>_1` over all edges.
    pub fn dot(&self, other: &Self) -> f64 {
        assert_eq!(self.h, other.h, "grid height mismatch");
        assert_eq!(self.w, other.w, "grid width mismatch");
        assert_eq!(self.periodic, other.periodic, "boundary condition mismatch");
        let mut acc = 0.0_f64;
        for (&a, &b) in self.horiz.iter().zip(other.horiz.iter()) {
            acc += a * b;
        }
        for (&a, &b) in self.vert.iter().zip(other.vert.iter()) {
            acc += a * b;
        }
        acc
    }

    /// Euclidean 1-form norm `||self||_2`.
    #[inline]
    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Elementwise sum `self + other`.
    pub fn add(&self, other: &Self) -> Self {
        assert_eq!(self.h, other.h);
        assert_eq!(self.w, other.w);
        assert_eq!(self.periodic, other.periodic);
        Self {
            h: self.h,
            w: self.w,
            periodic: self.periodic,
            horiz: self
                .horiz
                .iter()
                .zip(other.horiz.iter())
                .map(|(a, b)| a + b)
                .collect(),
            vert: self
                .vert
                .iter()
                .zip(other.vert.iter())
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    /// Elementwise difference `self - other`.
    pub fn sub(&self, other: &Self) -> Self {
        assert_eq!(self.h, other.h);
        assert_eq!(self.w, other.w);
        assert_eq!(self.periodic, other.periodic);
        Self {
            h: self.h,
            w: self.w,
            periodic: self.periodic,
            horiz: self
                .horiz
                .iter()
                .zip(other.horiz.iter())
                .map(|(a, b)| a - b)
                .collect(),
            vert: self
                .vert
                .iter()
                .zip(other.vert.iter())
                .map(|(a, b)| a - b)
                .collect(),
        }
    }

    /// Scalar multiplication `alpha * self`.
    pub fn scale(&self, alpha: f64) -> Self {
        Self {
            h: self.h,
            w: self.w,
            periodic: self.periodic,
            horiz: self.horiz.iter().map(|&v| alpha * v).collect(),
            vert: self.vert.iter().map(|&v| alpha * v).collect(),
        }
    }
}

#[inline]
fn expected_edge_counts(h: usize, w: usize, periodic: bool) -> (usize, usize) {
    if periodic {
        (h * w, h * w)
    } else {
        (
            h.saturating_mul(w.saturating_sub(1)),
            h.saturating_sub(1).saturating_mul(w),
        )
    }
}

#[inline]
fn expected_face_count(h: usize, w: usize, periodic: bool) -> usize {
    if periodic {
        h * w
    } else {
        h.saturating_sub(1).saturating_mul(w.saturating_sub(1))
    }
}

// ---------------------------------------------------------------------------
// Matrix-Free Discrete Exterior Calculus Operators (O(H W))
// ---------------------------------------------------------------------------

/// Discrete gradient `d_0 = B_1^T : C^0 -> C^1` on an open `h × w` grid.
///
/// Maps vertex 0-form `phi` (length `h * w`) to directed edge differences:
/// - `horiz[r, c] = phi(r, c + 1) - phi(r, c)`
/// - `vert[r, c]  = phi(r + 1, c) - phi(r, c)`
pub fn grad_0_to_1(phi: &[f64], h: usize, w: usize) -> EdgeField2d {
    grad_0_to_1_with_bc(phi, h, w, false)
}

/// Discrete gradient `d_0 = B_1^T : C^0 -> C^1` with explicit `periodic` boundary condition.
pub fn grad_0_to_1_with_bc(phi: &[f64], h: usize, w: usize, periodic: bool) -> EdgeField2d {
    assert_eq!(phi.len(), h * w, "0-form phi must have length h * w");
    let mut out = EdgeField2d::zeros_with_bc(h, w, periodic);
    if h == 0 || w == 0 {
        return out;
    }

    if periodic {
        for r in 0..h {
            let r_next = if r + 1 < h { r + 1 } else { 0 };
            for c in 0..w {
                let c_next = if c + 1 < w { c + 1 } else { 0 };
                let p_rc = phi[r * w + c];
                out.horiz[r * w + c] = phi[r * w + c_next] - p_rc;
                out.vert[r * w + c] = phi[r_next * w + c] - p_rc;
            }
        }
    } else {
        let hw = w.saturating_sub(1);
        for r in 0..h {
            for c in 0..hw {
                out.horiz[r * hw + c] = phi[r * w + (c + 1)] - phi[r * w + c];
            }
        }
        let vh = h.saturating_sub(1);
        for r in 0..vh {
            for c in 0..w {
                out.vert[r * w + c] = phi[(r + 1) * w + c] - phi[r * w + c];
            }
        }
    }
    out
}

/// Discrete co-differential / negative divergence `d_0^* = B_1 : C^1 -> C^0`.
///
/// Exact adjoint of [`grad_0_to_1_with_bc`]: `<d_0 φ, f>_1 == <φ, d_0^* f>_0` for all `φ, f`.
/// Consequently `d_0^* d_0 = B_1 B_1^T` is symmetric positive semi-definite (graph 0-Laplacian).
pub fn div_1_to_0(f: &EdgeField2d) -> Vec<f64> {
    f.assert_valid();
    let h = f.h;
    let w = f.w;
    let mut out = vec![0.0_f64; h * w];
    if h == 0 || w == 0 {
        return out;
    }

    if f.periodic {
        for r in 0..h {
            let r_next = if r + 1 < h { r + 1 } else { 0 };
            for c in 0..w {
                let c_next = if c + 1 < w { c + 1 } else { 0 };
                let fh = f.horiz[r * w + c];
                out[r * w + c] -= fh;
                out[r * w + c_next] += fh;

                let fv = f.vert[r * w + c];
                out[r * w + c] -= fv;
                out[r_next * w + c] += fv;
            }
        }
    } else {
        let hw = w.saturating_sub(1);
        for r in 0..h {
            for c in 0..hw {
                let fh = f.horiz[r * hw + c];
                out[r * w + c] -= fh;
                out[r * w + (c + 1)] += fh;
            }
        }
        let vh = h.saturating_sub(1);
        for r in 0..vh {
            for c in 0..w {
                let fv = f.vert[r * w + c];
                out[r * w + c] -= fv;
                out[(r + 1) * w + c] += fv;
            }
        }
    }
    out
}

/// Discrete face curl / plaquette circulation `d_1 = B_2^T : C^1 -> C^2`.
///
/// Computes the oriented boundary circulation around each unit plaquette `(r, c)`:
/// `(d_1 f)[r, c] = horiz[r, c] + vert[r, c + 1] - horiz[r + 1, c] - vert[r, c]`.
/// Satisfies `curl_1_to_2(grad_0_to_1(φ)) ≡ 0` identically.
pub fn curl_1_to_2(f: &EdgeField2d) -> Vec<f64> {
    f.assert_valid();
    let h = f.h;
    let w = f.w;
    let nf = f.num_faces();
    let mut out = vec![0.0_f64; nf];
    if nf == 0 {
        return out;
    }

    if f.periodic {
        for r in 0..h {
            let r_next = if r + 1 < h { r + 1 } else { 0 };
            for c in 0..w {
                let c_next = if c + 1 < w { c + 1 } else { 0 };
                out[r * w + c] = f.horiz[r * w + c] + f.vert[r * w + c_next]
                    - f.horiz[r_next * w + c]
                    - f.vert[r * w + c];
            }
        }
    } else {
        let fh = h - 1;
        let fw = w - 1;
        for r in 0..fh {
            for c in 0..fw {
                out[r * fw + c] = f.horiz[r * fw + c] + f.vert[r * w + (c + 1)]
                    - f.horiz[(r + 1) * fw + c]
                    - f.vert[r * w + c];
            }
        }
    }
    out
}

/// Discrete co-curl / stream-function rotation `d_1^* = B_2 : C^2 -> C^1` on an open `h × w` grid.
///
/// Exact adjoint of [`curl_1_to_2`]: `<d_1 f, ψ>_2 == <f, d_1^* ψ>_1`.
/// Satisfies `div_1_to_0(rot_2_to_1(ψ)) ≡ 0` identically (exact divergence-free field).
pub fn rot_2_to_1(psi: &[f64], h: usize, w: usize) -> EdgeField2d {
    rot_2_to_1_with_bc(psi, h, w, false)
}

/// Discrete co-curl / stream-function rotation `d_1^* = B_2 : C^2 -> C^1` with explicit `periodic` flag.
pub fn rot_2_to_1_with_bc(psi: &[f64], h: usize, w: usize, periodic: bool) -> EdgeField2d {
    let nf = expected_face_count(h, w, periodic);
    assert_eq!(
        psi.len(),
        nf,
        "2-form psi length {} != expected face count {nf}",
        psi.len()
    );
    let mut out = EdgeField2d::zeros_with_bc(h, w, periodic);
    if nf == 0 {
        return out;
    }

    if periodic {
        for r in 0..h {
            let r_next = if r + 1 < h { r + 1 } else { 0 };
            for c in 0..w {
                let c_next = if c + 1 < w { c + 1 } else { 0 };
                let p = psi[r * w + c];
                out.horiz[r * w + c] += p;
                out.vert[r * w + c_next] += p;
                out.horiz[r_next * w + c] -= p;
                out.vert[r * w + c] -= p;
            }
        }
    } else {
        let fh = h - 1;
        let fw = w - 1;
        for r in 0..fh {
            for c in 0..fw {
                let p = psi[r * fw + c];
                out.horiz[r * fw + c] += p;
                out.vert[r * w + (c + 1)] += p;
                out.horiz[(r + 1) * fw + c] -= p;
                out.vert[r * w + c] -= p;
            }
        }
    }
    out
}

/// Matrix-free 1-Hodge Laplacian `L_1 f = (d_0 d_0^* + d_1^* d_1) f = (B_1^T B_1 + B_2 B_2^T) f`.
///
/// Symmetric positive semi-definite operator on 1-forms whose kernel `ker(L_1)` is the space
/// of harmonic 1-forms (`dim = 0` on an open rectangle, `dim = 2` on a periodic 2-torus).
pub fn apply_hodge_laplacian_1(f: &EdgeField2d) -> EdgeField2d {
    f.assert_valid();
    let d0_star_f = div_1_to_0(f);
    let down = grad_0_to_1_with_bc(&d0_star_f, f.h, f.w, f.periodic);

    let d1_f = curl_1_to_2(f);
    let up = rot_2_to_1_with_bc(&d1_f, f.h, f.w, f.periodic);

    down.add(&up)
}

// ---------------------------------------------------------------------------
// Matrix-Free Conjugate Gradient & 3-Way Orthogonal Hodge Decomposition
// ---------------------------------------------------------------------------

/// Result of the exact 3-way orthogonal discrete Hodge decomposition:
/// `f = grad_part + curl_part + harmonic_part`.
#[derive(Debug, Clone)]
pub struct HodgeDecomposition2d {
    /// Exact curl-free gradient component `d_0 φ` (`curl(grad_part) == 0`).
    pub grad_part: EdgeField2d,
    /// Exact divergence-free rotational component `d_1^* ψ` (`div(curl_part) == 0`).
    pub curl_part: EdgeField2d,
    /// Harmonic cohomology component `h = f - grad_part - curl_part` (`L_1 h == 0`).
    pub harmonic_part: EdgeField2d,
    /// Gauge-fixed 0-form scalar potential `φ` (`∑ φ = 0`), length `h * w`.
    pub scalar_potential: Vec<f64>,
    /// 2-form stream potential `ψ` (`∑ ψ = 0` on periodic grids), length `num_faces`.
    pub stream_potential: Vec<f64>,
    /// Conjugate Gradient iterations used for the 0-form Laplacian solve.
    pub grad_cg_iters: usize,
    /// Conjugate Gradient iterations used for the 2-form Laplacian solve.
    pub curl_cg_iters: usize,
    /// Final relative residual of the 0-form Laplacian solve.
    pub grad_residual: f64,
    /// Final relative residual of the 2-form Laplacian solve.
    pub curl_residual: f64,
}

#[inline]
fn subtract_mean_in_place(v: &mut [f64]) {
    if v.is_empty() {
        return;
    }
    let mean = v.iter().sum::<f64>() / (v.len() as f64);
    for x in v.iter_mut() {
        *x -= mean;
    }
}

#[inline]
fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Matrix-free Conjugate Gradient solver for symmetric PSD operator `A` with optional
/// zero-mean gauge projection (for 1D constant nullspace `span(1)`).
fn cg_solve_matrix_free<F>(
    apply_a: F,
    rhs: &[f64],
    zero_mean_gauge: bool,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, usize, f64)
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let n = rhs.len();
    let mut x = vec![0.0_f64; n];
    if n == 0 {
        return (x, 0, 0.0);
    }

    let mut r = rhs.to_vec();
    if zero_mean_gauge {
        subtract_mean_in_place(&mut r);
    }
    let b_norm = vec_dot(&r, &r).sqrt();
    if b_norm <= 1e-15 {
        return (x, 0, 0.0);
    }

    let target = (tol * b_norm).max(1e-14 * b_norm);
    let mut p = r.clone();
    let mut rs_old = vec_dot(&r, &r);
    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        let mut ap = apply_a(&p);
        if zero_mean_gauge {
            subtract_mean_in_place(&mut ap);
        }
        let denom = vec_dot(&p, &ap);
        if denom <= 1e-30 {
            break;
        }
        let alpha = rs_old / denom;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if zero_mean_gauge {
            subtract_mean_in_place(&mut x);
            subtract_mean_in_place(&mut r);
        }
        let rs_new = vec_dot(&r, &r);
        if rs_new.sqrt() <= target {
            return (x, iters, rs_new.sqrt() / b_norm);
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    (x, iters, rs_old.sqrt() / b_norm)
}

/// Compute the exact 3-way orthogonal discrete Hodge decomposition of 1-form `f`:
/// `f = d_0 φ + d_1^* ψ + h`.
///
/// - Solves `B_1 B_1^T φ = B_1 f` (`d_0^* d_0 φ = d_0^* f`) via matrix-free CG with gauge `∑ φ = 0`.
/// - Solves `B_2^T B_2 ψ = B_2^T f` (`d_1 d_1^* ψ = d_1 f`) via matrix-free CG
///   (strictly SPD on open rectangles; zero-mean gauge `∑ ψ = 0` on periodic 2-tori).
/// - Sets `harmonic_part = f - grad_part - curl_part`.
pub fn hodge_decompose_2d(
    f: &EdgeField2d,
    max_cg_iters: usize,
    tol: f64,
) -> HodgeDecomposition2d {
    f.assert_valid();
    let h = f.h;
    let w = f.w;
    let periodic = f.periodic;

    // 1. Gradient (exact) component: solve (d_0^* d_0) phi = d_0^* f
    let rhs_0 = div_1_to_0(f);
    let (scalar_potential, grad_cg_iters, grad_residual) = cg_solve_matrix_free(
        |phi| div_1_to_0(&grad_0_to_1_with_bc(phi, h, w, periodic)),
        &rhs_0,
        true, // constant 0-form is always in ker(d_0)
        max_cg_iters,
        tol,
    );
    let grad_part = grad_0_to_1_with_bc(&scalar_potential, h, w, periodic);

    // 2. Curl (co-exact) component: solve (d_1 d_1^*) psi = d_1 f
    let rhs_2 = curl_1_to_2(f);
    let (stream_potential, curl_cg_iters, curl_residual) = cg_solve_matrix_free(
        |psi| curl_1_to_2(&rot_2_to_1_with_bc(psi, h, w, periodic)),
        &rhs_2,
        periodic, // on open grid d_1 d_1^* is strictly SPD; on torus constant 2-form is in ker(d_1^*)
        max_cg_iters,
        tol,
    );
    let curl_part = rot_2_to_1_with_bc(&stream_potential, h, w, periodic);

    // 3. Harmonic residual h = f - grad_part - curl_part
    let harmonic_part = f.sub(&grad_part).sub(&curl_part);

    HodgeDecomposition2d {
        grad_part,
        curl_part,
        harmonic_part,
        scalar_potential,
        stream_potential,
        grad_cg_iters,
        curl_cg_iters,
        grad_residual,
        curl_residual,
    }
}

/// Project any 1-form `f` onto the exact curl-free gradient subspace `im(d_0)`, removing all
/// rotational vorticity (and harmonic drift).
pub fn project_curl_free(f: &EdgeField2d, max_cg_iters: usize, tol: f64) -> EdgeField2d {
    f.assert_valid();
    let rhs_0 = div_1_to_0(f);
    let (phi, _, _) = cg_solve_matrix_free(
        |v| div_1_to_0(&grad_0_to_1_with_bc(v, f.h, f.w, f.periodic)),
        &rhs_0,
        true,
        max_cg_iters,
        tol,
    );
    grad_0_to_1_with_bc(&phi, f.h, f.w, f.periodic)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_sym(&mut self) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            2.0 * u - 1.0
        }
    }

    #[test]
    fn test_exact_chain_complex_identities_open_and_periodic() {
        let mut rng = SplitMix64::new(1001);
        let h = 11;
        let w = 13;

        for periodic in [false, true] {
            let phi: Vec<f64> = (0..h * w).map(|_| rng.next_sym()).collect();
            let g = grad_0_to_1_with_bc(&phi, h, w, periodic);
            let curl_g = curl_1_to_2(&g);
            let max_curl_g = curl_g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(
                max_curl_g < 1e-13,
                "d_1 d_0 phi != 0 (periodic={periodic}): max = {max_curl_g:.3e}"
            );

            let nf = expected_face_count(h, w, periodic);
            let psi: Vec<f64> = (0..nf).map(|_| rng.next_sym()).collect();
            let r = rot_2_to_1_with_bc(&psi, h, w, periodic);
            let div_r = div_1_to_0(&r);
            let max_div_r = div_r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(
                max_div_r < 1e-13,
                "d_0^* d_1^* psi != 0 (periodic={periodic}): max = {max_div_r:.3e}"
            );
        }
    }

    #[test]
    fn test_exact_adjointness_of_exterior_operators() {
        let mut rng = SplitMix64::new(2002);
        let h = 10;
        let w = 12;

        for periodic in [false, true] {
            let phi: Vec<f64> = (0..h * w).map(|_| rng.next_sym()).collect();
            let (nh, nv) = expected_edge_counts(h, w, periodic);
            let f = EdgeField2d::new_with_bc(
                h,
                w,
                periodic,
                (0..nh).map(|_| rng.next_sym()).collect(),
                (0..nv).map(|_| rng.next_sym()).collect(),
            )
            .unwrap();
            let nf = expected_face_count(h, w, periodic);
            let psi: Vec<f64> = (0..nf).map(|_| rng.next_sym()).collect();

            // <d_0 phi, f>_1 == <phi, d_0^* f>_0
            let lhs0 = grad_0_to_1_with_bc(&phi, h, w, periodic).dot(&f);
            let rhs0 = vec_dot(&phi, &div_1_to_0(&f));
            assert!(
                (lhs0 - rhs0).abs() < 1e-13,
                "d_0 adjointness failed (periodic={periodic}): {lhs0} vs {rhs0}"
            );

            // <d_1 f, psi>_2 == <f, d_1^* psi>_1
            let lhs1 = vec_dot(&curl_1_to_2(&f), &psi);
            let rhs1 = f.dot(&rot_2_to_1_with_bc(&psi, h, w, periodic));
            assert!(
                (lhs1 - rhs1).abs() < 1e-13,
                "d_1 adjointness failed (periodic={periodic}): {lhs1} vs {rhs1}"
            );

            // L_1 symmetry: <L_1 f, g> == <f, L_1 g>
            let g = EdgeField2d::new_with_bc(
                h,
                w,
                periodic,
                (0..nh).map(|_| rng.next_sym()).collect(),
                (0..nv).map(|_| rng.next_sym()).collect(),
            )
            .unwrap();
            let l1f_g = apply_hodge_laplacian_1(&f).dot(&g);
            let f_l1g = f.dot(&apply_hodge_laplacian_1(&g));
            assert!(
                (l1f_g - f_l1g).abs() < 1e-12,
                "L_1 symmetry failed (periodic={periodic}): {l1f_g} vs {f_l1g}"
            );
        }
    }

    #[test]
    fn test_open_grid_trivial_harmonic_and_curl_free_projection() {
        let mut rng = SplitMix64::new(3003);
        let h = 12;
        let w = 14;
        let (nh, nv) = expected_edge_counts(h, w, false);
        let f = EdgeField2d::new(
            h,
            w,
            (0..nh).map(|_| rng.next_sym()).collect(),
            (0..nv).map(|_| rng.next_sym()).collect(),
        )
        .unwrap();

        let dec = hodge_decompose_2d(&f, 500, 1e-13);

        // On simply connected rectangle (beta_1 = 0), harmonic component vanishes identically
        assert!(
            dec.harmonic_part.norm() < 1e-10,
            "open grid harmonic norm = {:.3e}, expected ~0",
            dec.harmonic_part.norm()
        );

        // Exact reconstruction & orthogonality
        let recon = dec.grad_part.add(&dec.curl_part).add(&dec.harmonic_part);
        assert!(f.sub(&recon).norm() < 1e-12);
        assert!(dec.grad_part.dot(&dec.curl_part).abs() < 1e-10);

        // project_curl_free matches grad_part and removes all vorticity
        let proj = project_curl_free(&f, 500, 1e-13);
        assert!(proj.sub(&dec.grad_part).norm() < 1e-12);
        let max_curl = curl_1_to_2(&proj)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_curl < 1e-13);
    }

    #[test]
    fn test_periodic_torus_3way_orthogonality_and_zoom_vortex_pan_recovery() {
        let h = 16;
        let w = 16;
        let two_pi = 2.0 * std::f64::consts::PI;

        // 1. Exact zoom / radial sink-source gradient component from smooth periodic scalar potential
        let mut phi_true = vec![0.0_f64; h * w];
        for r in 0..h {
            let y = two_pi * (r as f64) / (h as f64);
            for c in 0..w {
                let x = two_pi * (c as f64) / (w as f64);
                phi_true[r * w + c] = x.cos() * y.cos() + 0.4 * (2.0 * x - y).sin();
            }
        }
        let grad_true = grad_0_to_1_with_bc(&phi_true, h, w, true);

        // 2. Exact vortex / rotational curl component from localized periodic stream potential
        let mut psi_true = vec![0.0_f64; h * w];
        for r in 0..h {
            let y = two_pi * (r as f64) / (h as f64);
            for c in 0..w {
                let x = two_pi * (c as f64) / (w as f64);
                psi_true[r * w + c] = 1.3 * x.sin() * y.sin() - 0.6 * (x + 2.0 * y).cos();
            }
        }
        let curl_true = rot_2_to_1_with_bc(&psi_true, h, w, true);

        // 3. Exact harmonic cohomology mode (beta_1 = 2): uniform global camera pan (cx, cy)
        let pan_x = 1.75_f64;
        let pan_y = -0.85_f64;
        let harmonic_true = EdgeField2d::new_with_bc(
            h,
            w,
            true,
            vec![pan_x; h * w],
            vec![pan_y; h * w],
        )
        .unwrap();

        // Composite velocity field f = zoom + vortex + uniform pan
        let f = grad_true.add(&curl_true).add(&harmonic_true);
        let dec = hodge_decompose_2d(&f, 500, 1e-13);

        // Exact reconstruction: f == grad + curl + harmonic
        let recon = dec.grad_part.add(&dec.curl_part).add(&dec.harmonic_part);
        let recon_err = f.sub(&recon).norm();
        assert!(recon_err < 1e-12, "reconstruction error = {recon_err:.3e}");

        // Exact 3-way pairwise orthogonality (< 1e-10)
        let ip_gc = dec.grad_part.dot(&dec.curl_part).abs();
        let ip_gh = dec.grad_part.dot(&dec.harmonic_part).abs();
        let ip_ch = dec.curl_part.dot(&dec.harmonic_part).abs();
        assert!(ip_gc < 1e-10, "<grad, curl> = {ip_gc:.3e}");
        assert!(ip_gh < 1e-10, "<grad, harm> = {ip_gh:.3e}");
        assert!(ip_ch < 1e-10, "<curl, harm> = {ip_ch:.3e}");

        // Exact operator annihilations: curl(grad) == 0, div(curl) == 0, L_1(harmonic) == 0
        let curl_of_grad = curl_1_to_2(&dec.grad_part)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let div_of_curl = div_1_to_0(&dec.curl_part)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let l1_of_harm = apply_hodge_laplacian_1(&dec.harmonic_part).norm();
        assert!(curl_of_grad < 1e-13, "curl(grad) = {curl_of_grad:.3e}");
        assert!(div_of_curl < 1e-13, "div(curl) = {div_of_curl:.3e}");
        assert!(l1_of_harm < 1e-10, "||L_1(harmonic)|| = {l1_of_harm:.3e}");

        // Exact recovery of all three ground-truth components (zoom, vortex, uniform pan)
        let err_grad = dec.grad_part.sub(&grad_true).norm();
        let err_curl = dec.curl_part.sub(&curl_true).norm();
        let err_harm = dec.harmonic_part.sub(&harmonic_true).norm();
        assert!(err_grad < 1e-10, "grad recovery error = {err_grad:.3e}");
        assert!(err_curl < 1e-10, "curl recovery error = {err_curl:.3e}");
        assert!(err_harm < 1e-10, "harmonic pan recovery error = {err_harm:.3e}");
    }
}
