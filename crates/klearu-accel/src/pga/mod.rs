//! Projective Geometric Algebra `Cl(3, 0, 1)` (PGA) for `SE(3)`-equivariant 3D/video models.
//!
//! Implements the exact 16-dimensional plane-based Projective Geometric Algebra
//! `Cl(3, 0, 1)` with degenerate metric `e_0^2 = 0`, `e_1^2 = e_2^2 = e_3^2 = +1`:
//! - Programmatically generated compile-time `16 × 16` Cayley tables for the geometric
//!   product, outer (wedge) product `∧`, Poincaré complement dual, and regressive (vee)
//!   product `∨`, plus `reverse`, `grade_involution`, `clifford_conjugate`, and `sandwich`.
//! - Exact closed-form Lie exponential [`PgaMotor::from_twist`] (Chasles screw / dual-angle
//!   Rodrigues formula) and rigid-body composition [`PgaMotor::from_rot_trans`], satisfying
//!   `M M~ = 1` to `1e-6` and acting identically to `4 × 4` homogeneous `SE(3)` matrices.
//! - [`PgaEquivariantLinear`]: grade-preserving `SE(3)`-equivariant multivector linear layer
//!   with learnable grade-wise weights, invariant scalar/pseudoscalar biases, and bilinear
//!   geometric-product interactions, plus exact analytical backward pass.
//! - [`PgaAttention`]: `SE(3)`-equivariant multivector attention scoring queries and keys via
//!   exact `SE(3)` invariants (`<Q K~>_0`, `<Q K~>_4`, and squared 3D Euclidean join norm
//!   `<(Q ∨ K)(Q ∨ K)~>_0`), with exact analytical backward pass.

/// Canonical grade-ordered basis blade bitmasks for `Cl(3, 0, 1)`:
/// bit 0 = `e_0` (`e_0^2 = 0`), bit 1 = `e_1`, bit 2 = `e_2`, bit 3 = `e_3` (`e_i^2 = +1`).
pub const BASIS_MASKS: [u8; 16] = [
    0b0000, //  0: 1     (grade 0)
    0b0001, //  1: e0    (grade 1)
    0b0010, //  2: e1    (grade 1)
    0b0100, //  3: e2    (grade 1)
    0b1000, //  4: e3    (grade 1)
    0b0011, //  5: e01   (grade 2)
    0b0101, //  6: e02   (grade 2)
    0b1001, //  7: e03   (grade 2)
    0b0110, //  8: e12   (grade 2)
    0b1010, //  9: e13   (grade 2)
    0b1100, // 10: e23   (grade 2)
    0b0111, // 11: e012  (grade 3)
    0b1011, // 12: e013  (grade 3)
    0b1101, // 13: e023  (grade 3)
    0b1110, // 14: e123  (grade 3)
    0b1111, // 15: e0123 (grade 4)
];

/// Grade `0..=4` of each canonical basis blade `0..16`.
pub const BASIS_GRADES: [usize; 16] = [0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4];

/// Reverse signs `(-1)^{g(g-1)/2}` per basis blade.
const REVERSE_SIGNS: [f32; 16] = [
    1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0,
];

/// Grade involution signs `(-1)^g` per basis blade.
const INVOLUTE_SIGNS: [f32; 16] = [
    1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0,
];

/// Clifford conjugate signs `(-1)^{g(g+1)/2}` per basis blade.
const CONJUGATE_SIGNS: [f32; 16] = [
    1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Euclidean (non-degenerate, `e_0`-free) basis indices: `<a * b~>_0 = sum_{i in EUCLIDEAN} a[i] * b[i]`.
const EUCLIDEAN_INDICES: [usize; 8] = [0, 2, 3, 4, 8, 9, 10, 14];

/// Map a 4-bit blade mask to its canonical index `0..16`.
const fn mask_to_idx(mask: u8) -> u8 {
    let mut i = 0usize;
    while i < 16 {
        if BASIS_MASKS[i] == mask {
            return i as u8;
        }
        i += 1;
    }
    0
}

/// Swap parity sign when multiplying ordered blades `ma` and `mb`.
const fn swap_sign(ma: u8, mb: u8) -> i8 {
    let mut swaps = 0u32;
    let mut bit = 0u8;
    while bit < 4 {
        if (ma & (1 << bit)) != 0 {
            let lower_mask = (1u8 << bit) - 1;
            swaps += (mb & lower_mask).count_ones();
        }
        bit += 1;
    }
    if (swaps & 1) == 0 {
        1
    } else {
        -1
    }
}

/// Exact compile-time `16 × 16` geometric product Cayley table `(sign, out_idx)` for `Cl(3, 0, 1)`.
const fn build_gp_table() -> [[(i8, u8); 16]; 16] {
    let mut tbl = [[(0i8, 0u8); 16]; 16];
    let mut a = 0usize;
    while a < 16 {
        let ma = BASIS_MASKS[a];
        let mut b = 0usize;
        while b < 16 {
            let mb = BASIS_MASKS[b];
            if (ma & mb & 1) != 0 {
                // e0^2 = 0
                tbl[a][b] = (0, 0);
            } else {
                let s = swap_sign(ma, mb);
                let out = mask_to_idx(ma ^ mb);
                tbl[a][b] = (s, out);
            }
            b += 1;
        }
        a += 1;
    }
    tbl
}

/// Exact compile-time `16 × 16` outer (wedge) product Cayley table `(sign, out_idx)`.
const fn build_outer_table() -> [[(i8, u8); 16]; 16] {
    let mut tbl = [[(0i8, 0u8); 16]; 16];
    let mut a = 0usize;
    while a < 16 {
        let ma = BASIS_MASKS[a];
        let mut b = 0usize;
        while b < 16 {
            let mb = BASIS_MASKS[b];
            if (ma & mb) != 0 {
                tbl[a][b] = (0, 0);
            } else {
                let s = swap_sign(ma, mb);
                let out = mask_to_idx(ma | mb);
                tbl[a][b] = (s, out);
            }
            b += 1;
        }
        a += 1;
    }
    tbl
}

/// Poincaré right-complement dual `J(e_a)` satisfying `e_a ∧ J(e_a) = +e_{0123}`.
const fn build_dual_right() -> [(i8, u8); 16] {
    let mut tbl = [(0i8, 0u8); 16];
    let mut a = 0usize;
    while a < 16 {
        let ma = BASIS_MASKS[a];
        let mc = 0b1111 ^ ma;
        let s = swap_sign(ma, mc);
        tbl[a] = (s, mask_to_idx(mc));
        a += 1;
    }
    tbl
}

/// Inverse Poincaré dual `J^{-1}(e_a)` (left complement) satisfying `J^{-1}(e_a) ∧ e_a = +e_{0123}`.
const fn build_dual_left() -> [(i8, u8); 16] {
    let mut tbl = [(0i8, 0u8); 16];
    let mut a = 0usize;
    while a < 16 {
        let ma = BASIS_MASKS[a];
        let mc = 0b1111 ^ ma;
        let s = swap_sign(mc, ma);
        tbl[a] = (s, mask_to_idx(mc));
        a += 1;
    }
    tbl
}

/// Exact compile-time `16 × 16` regressive (vee) product Cayley table `J^{-1}(J(a) ∧ J(b))`.
const fn build_vee_table() -> [[(i8, u8); 16]; 16] {
    let dr = build_dual_right();
    let dl = build_dual_left();
    let outer = build_outer_table();
    let mut tbl = [[(0i8, 0u8); 16]; 16];
    let mut a = 0usize;
    while a < 16 {
        let (sa, da) = dr[a];
        let mut b = 0usize;
        while b < 16 {
            let (sb, db) = dr[b];
            let (so, oi) = outer[da as usize][db as usize];
            if so == 0 {
                tbl[a][b] = (0, 0);
            } else {
                let (sl, out) = dl[oi as usize];
                tbl[a][b] = (sa * sb * so * sl, out);
            }
            b += 1;
        }
        a += 1;
    }
    tbl
}

const GP_TABLE: [[(i8, u8); 16]; 16] = build_gp_table();
const OUTER_TABLE: [[(i8, u8); 16]; 16] = build_outer_table();
const DUAL_RIGHT: [(i8, u8); 16] = build_dual_right();
const DUAL_LEFT: [(i8, u8); 16] = build_dual_left();
const VEE_TABLE: [[(i8, u8); 16]; 16] = build_vee_table();

/// 16-component Projective Geometric Algebra `Cl(3, 0, 1)` multivector.
///
/// Component layout:
/// - `0`: `1` (scalar, grade 0)
/// - `1..=4`: `e0, e1, e2, e3` (planes, grade 1)
/// - `5..=10`: `e01, e02, e03, e12, e13, e23` (lines / twists, grade 2)
/// - `11..=14`: `e012, e013, e023, e123` (points, grade 3)
/// - `15`: `e0123` (pseudoscalar, grade 4)
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PgaMultivector(pub [f32; 16]);

impl PgaMultivector {
    /// Zero multivector.
    #[inline]
    pub const fn zero() -> Self {
        Self([0.0; 16])
    }

    /// Scalar multivector `s * 1`.
    #[inline]
    pub const fn scalar(s: f32) -> Self {
        let mut a = [0.0; 16];
        a[0] = s;
        Self(a)
    }

    /// Unit scalar `1`.
    #[inline]
    pub const fn one() -> Self {
        Self::scalar(1.0)
    }

    /// Represent a 3D Euclidean point `(x, y, z)` as the PGA grade-3 trivector
    /// `P(x, y, z) = e_{123} - x e_{023} + y e_{013} - z e_{012}`.
    #[inline]
    pub fn point(x: f32, y: f32, z: f32) -> Self {
        let mut a = [0.0; 16];
        a[14] = 1.0; // e123
        a[13] = -x;  // e023
        a[12] = y;   // e013
        a[11] = -z;  // e012
        Self(a)
    }

    /// Extract Euclidean 3D coordinates `(x, y, z)` from a normalized/homogeneous PGA point
    /// trivector (`w = coeff(e123)`).
    #[inline]
    pub fn to_point(&self) -> [f32; 3] {
        let w = self.0[14];
        if w.abs() <= 1e-12 {
            [-self.0[13], self.0[12], -self.0[11]]
        } else {
            [-self.0[13] / w, self.0[12] / w, -self.0[11] / w]
        }
    }

    /// Represent an oriented 3D plane `a x + b y + c z + d = 0` as `a e_1 + b e_2 + c e_3 + d e_0`.
    #[inline]
    pub fn plane(a: f32, b: f32, c: f32, d: f32) -> Self {
        let mut v = [0.0; 16];
        v[1] = d;
        v[2] = a;
        v[3] = b;
        v[4] = c;
        Self(v)
    }

    /// Elementwise addition.
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] + rhs.0[i];
        }
        Self(out)
    }

    /// Elementwise subtraction.
    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] - rhs.0[i];
        }
        Self(out)
    }

    /// Scalar multiplication.
    #[inline]
    pub fn scale(self, s: f32) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] * s;
        }
        Self(out)
    }

    /// Project onto a single grade `g ∈ 0..=4`.
    #[inline]
    pub fn grade(self, g: usize) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            if BASIS_GRADES[i] == g {
                out[i] = self.0[i];
            }
        }
        Self(out)
    }

    /// Reverse `M~` (`(-1)^{g(g-1)/2}`).
    #[inline]
    pub fn reverse(self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] * REVERSE_SIGNS[i];
        }
        Self(out)
    }

    /// Grade involution `M^` (`(-1)^g`).
    #[inline]
    pub fn grade_involution(self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] * INVOLUTE_SIGNS[i];
        }
        Self(out)
    }

    /// Clifford conjugate `M_bar` (`(-1)^{g(g+1)/2}`).
    #[inline]
    pub fn clifford_conjugate(self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            out[i] = self.0[i] * CONJUGATE_SIGNS[i];
        }
        Self(out)
    }

    /// Poincaré right-complement dual `J(M)` satisfying `e_A ∧ J(e_A) = +e_{0123}`.
    #[inline]
    pub fn dual(self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            let (s, idx) = DUAL_RIGHT[i];
            out[idx as usize] = (s as f32) * self.0[i];
        }
        Self(out)
    }

    /// Inverse Poincaré dual `J^{-1}(M)` satisfying `J^{-1}(J(M)) = M`.
    #[inline]
    pub fn undual(self) -> Self {
        let mut out = [0.0; 16];
        for i in 0..16 {
            let (s, idx) = DUAL_LEFT[i];
            out[idx as usize] = (s as f32) * self.0[i];
        }
        Self(out)
    }

    /// Exact geometric product `A * B` in `Cl(3, 0, 1)`.
    #[inline]
    pub fn geometric_product(self, rhs: Self) -> Self {
        let mut out = [0.0_f32; 16];
        for a in 0..16 {
            let va = self.0[a];
            if va == 0.0 {
                continue;
            }
            let row = &GP_TABLE[a];
            for b in 0..16 {
                let (s, idx) = row[b];
                if s != 0 {
                    out[idx as usize] += (s as f32) * va * rhs.0[b];
                }
            }
        }
        Self(out)
    }

    /// Exact outer (wedge) product `A ∧ B`.
    #[inline]
    pub fn outer_product(self, rhs: Self) -> Self {
        let mut out = [0.0_f32; 16];
        for a in 0..16 {
            let va = self.0[a];
            if va == 0.0 {
                continue;
            }
            let row = &OUTER_TABLE[a];
            for b in 0..16 {
                let (s, idx) = row[b];
                if s != 0 {
                    out[idx as usize] += (s as f32) * va * rhs.0[b];
                }
            }
        }
        Self(out)
    }

    /// Exact regressive (vee / join) product `A ∨ B = J^{-1}(J(A) ∧ J(B))`.
    #[inline]
    pub fn regressive_product(self, rhs: Self) -> Self {
        let mut out = [0.0_f32; 16];
        for a in 0..16 {
            let va = self.0[a];
            if va == 0.0 {
                continue;
            }
            let row = &VEE_TABLE[a];
            for b in 0..16 {
                let (s, idx) = row[b];
                if s != 0 {
                    out[idx as usize] += (s as f32) * va * rhs.0[b];
                }
            }
        }
        Self(out)
    }

    /// Exact `SE(3)` sandwich product `M * x * M~`.
    #[inline]
    pub fn sandwich(self, x: Self) -> Self {
        self.geometric_product(x).geometric_product(self.reverse())
    }

    /// `SE(3)`-invariant scalar inner product `<A * B~>_0`.
    #[inline]
    pub fn invariant_inner(self, rhs: Self) -> f32 {
        let mut acc = 0.0_f32;
        for &idx in &EUCLIDEAN_INDICES {
            acc += self.0[idx] * rhs.0[idx];
        }
        acc
    }

    /// `SE(3)`-invariant pseudoscalar inner product `<A * B~>_4`.
    #[inline]
    pub fn invariant_pseudo_inner(self, rhs: Self) -> f32 {
        let mut acc = 0.0_f32;
        for a in 0..16 {
            let row = &GP_TABLE[a];
            for b in 0..16 {
                let (s, out) = row[b];
                if s != 0 && out == 15 {
                    acc += (s as f32) * REVERSE_SIGNS[b] * self.0[a] * rhs.0[b];
                }
            }
        }
        acc
    }

    /// Exact Euclidean squared norm `<A * A~>_0` (invariant under `SE(3)` motors).
    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.invariant_inner(self)
    }

    /// Maximum absolute componentwise difference `||self - rhs||_inf`.
    #[inline]
    pub fn max_abs_diff(self, rhs: Self) -> f32 {
        let mut m = 0.0_f32;
        for i in 0..16 {
            m = m.max((self.0[i] - rhs.0[i]).abs());
        }
        m
    }
}

/// Exact analytical backward for `z = a.geometric_product(b)`: returns `(da, db)`.
#[inline]
fn gp_backward(a: PgaMultivector, b: PgaMultivector, dz: PgaMultivector) -> (PgaMultivector, PgaMultivector) {
    let mut da = [0.0_f32; 16];
    let mut db = [0.0_f32; 16];
    for i in 0..16 {
        let row = &GP_TABLE[i];
        let ai = a.0[i];
        let mut dai = 0.0_f32;
        for j in 0..16 {
            let (s, out) = row[j];
            if s != 0 {
                let sd = (s as f32) * dz.0[out as usize];
                dai += sd * b.0[j];
                db[j] += sd * ai;
            }
        }
        da[i] = dai;
    }
    (PgaMultivector(da), PgaMultivector(db))
}

/// Exact analytical backward for `z = a.regressive_product(b)`: returns `(da, db)`.
#[inline]
fn vee_backward(a: PgaMultivector, b: PgaMultivector, dz: PgaMultivector) -> (PgaMultivector, PgaMultivector) {
    let mut da = [0.0_f32; 16];
    let mut db = [0.0_f32; 16];
    for i in 0..16 {
        let row = &VEE_TABLE[i];
        let ai = a.0[i];
        let mut dai = 0.0_f32;
        for j in 0..16 {
            let (s, out) = row[j];
            if s != 0 {
                let sd = (s as f32) * dz.0[out as usize];
                dai += sd * b.0[j];
                db[j] += sd * ai;
            }
        }
        da[i] = dai;
    }
    (PgaMultivector(da), PgaMultivector(db))
}

/// Constructors for unit `SE(3)` motors (`M M~ = 1`) in `Cl(3, 0, 1)`.
pub struct PgaMotor;

impl PgaMotor {
    /// Pure rotation motor `R = exp(-1/2 (w_x e23 - w_y e13 + w_z e12))` around axis-angle `rot_xyz`.
    pub fn from_rotation(rot_xyz: [f32; 3]) -> PgaMultivector {
        let (wx, wy, wz) = (rot_xyz[0] as f64, rot_xyz[1] as f64, rot_xyz[2] as f64);
        let theta = (wx * wx + wy * wy + wz * wz).sqrt();
        let c = (0.5 * theta).cos();
        let g = if theta < 1e-6 {
            let t2 = theta * theta;
            0.5 - t2 / 48.0 + (t2 * t2) / 3840.0
        } else {
            (0.5 * theta).sin() / theta
        };
        let mut a = [0.0_f32; 16];
        a[0] = c as f32;
        a[10] = (-g * wx) as f32; // e23
        a[9] = (g * wy) as f32;   // -(-g * wy) on e13 since B = wx e23 - wy e13 + wz e12
        a[8] = (-g * wz) as f32;  // e12
        PgaMultivector(a)
    }

    /// Pure translation motor `T = exp(-1/2 (t_x e01 + t_y e02 + t_z e03)) = 1 - 1/2 (t · e_{0i})`.
    pub fn from_translation(trans_xyz: [f32; 3]) -> PgaMultivector {
        let mut a = [0.0_f32; 16];
        a[0] = 1.0;
        a[5] = -0.5 * trans_xyz[0];
        a[6] = -0.5 * trans_xyz[1];
        a[7] = -0.5 * trans_xyz[2];
        PgaMultivector(a)
    }

    /// Standard rigid-body `SE(3)` motor `M = T(trans_xyz) * R(rot_xyz)` (rotate by `rot_xyz`,
    /// then translate by `trans_xyz`), matching the `4 × 4` homogeneous matrix `[R | t; 0 | 1]`.
    pub fn from_rot_trans(rot_xyz: [f32; 3], trans_xyz: [f32; 3]) -> PgaMultivector {
        Self::from_translation(trans_xyz).geometric_product(Self::from_rotation(rot_xyz))
    }

    /// Exact closed-form Lie algebra exponential map `M = exp(-1/2 (B_rot + B_trans))`
    /// for screw twist `(rot_xyz, trans_xyz) ∈ se(3)` (dual-angle Rodrigues formula).
    ///
    /// Satisfies `M M~ = 1` identically for all twists and matches the `4 × 4` matrix
    /// exponential `exp([[rot]_x, trans; 0, 0])` on all 3D points!
    pub fn from_twist(rot_xyz: [f32; 3], trans_xyz: [f32; 3]) -> PgaMultivector {
        let (wx, wy, wz) = (rot_xyz[0] as f64, rot_xyz[1] as f64, rot_xyz[2] as f64);
        let (vx, vy, vz) = (trans_xyz[0] as f64, trans_xyz[1] as f64, trans_xyz[2] as f64);

        let theta2 = wx * wx + wy * wy + wz * wz;
        let theta = theta2.sqrt();
        let pitch = wx * vx + wy * vy + wz * vz;

        let c = (0.5 * theta).cos();
        // g(theta) = sin(theta/2) / theta
        // gp_over_t = g'(theta) / theta = (0.5 * cos(theta/2) - g(theta)) / theta^2
        let (g, gp_over_t) = if theta < 1e-5 {
            let t4 = theta2 * theta2;
            (
                0.5 - theta2 / 48.0 + t4 / 3840.0,
                -1.0 / 24.0 + theta2 / 960.0 - t4 / 107_520.0,
            )
        } else {
            let g_val = (0.5 * theta).sin() / theta;
            let gp_t = (0.5 * c - g_val) / theta2;
            (g_val, gp_t)
        };

        let mut a = [0.0_f32; 16];
        // Scalar: cos(theta/2)
        a[0] = c as f32;
        // Euclidean bivector: -g * (wx e23 - wy e13 + wz e12)
        a[10] = (-g * wx) as f32;
        a[9] = (g * wy) as f32;
        a[8] = (-g * wz) as f32;
        // Ideal bivector: -(g * v + pitch * (g'(theta)/theta) * w) · (e01, e02, e03)
        let alpha = pitch * gp_over_t;
        a[5] = (-(g * vx + alpha * wx)) as f32;
        a[6] = (-(g * vy + alpha * wy)) as f32;
        a[7] = (-(g * vz + alpha * wz)) as f32;
        // Pseudoscalar: +0.5 * pitch * g * e0123
        a[15] = (0.5 * pitch * g) as f32;
        PgaMultivector(a)
    }
}

/// Deterministic SplitMix64 PRNG for layer initialization.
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

    fn next_sym(&mut self) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        (2.0 * u - 1.0) as f32
    }
}

/// Parameter gradients for [`PgaEquivariantLinear`].
#[derive(Debug, Clone)]
pub struct PgaEquivariantLinearGrads {
    pub d_w_lin: Vec<f32>,
    pub d_b_scalar: Vec<f32>,
    pub d_b_pseudo: Vec<f32>,
    pub d_w_gp_l: Vec<f32>,
    pub d_w_gp_r: Vec<f32>,
}

/// `SE(3)`-equivariant multivector layer in `Cl(3, 0, 1)` combining:
/// 1. Grade-preserving linear mixing `sum_{i, g} W_lin[o, i, g] <X_i>_g`,
/// 2. `SE(3)`-invariant scalar (`1`) and pseudoscalar (`e_{0123}`) biases,
/// 3. Bilinear geometric-product interaction `U_o * V_o` where `U_o, V_o` are
///    grade-wise equivariant linear projections of `X`.
///
/// Strictly satisfies `f(M X M~) = M f(X) M~` for every unit motor `M ∈ SE(3)`!
#[derive(Debug, Clone)]
pub struct PgaEquivariantLinear {
    pub c_in: usize,
    pub c_out: usize,
    /// Grade-wise linear weights `[c_out, c_in, 5]`.
    pub w_lin: Vec<f32>,
    /// Grade-0 scalar bias `[c_out]`.
    pub b_scalar: Vec<f32>,
    /// Grade-4 pseudoscalar bias `[c_out]`.
    pub b_pseudo: Vec<f32>,
    /// Left geometric-product grade-wise weights `[c_out, c_in, 5]`.
    pub w_gp_l: Vec<f32>,
    /// Right geometric-product grade-wise weights `[c_out, c_in, 5]`.
    pub w_gp_r: Vec<f32>,
}

impl PgaEquivariantLinear {
    /// Construct a deterministically initialized `SE(3)`-equivariant multivector layer.
    pub fn new(c_in: usize, c_out: usize, seed: u64) -> Self {
        assert!(c_in > 0 && c_out > 0);
        let mut rng = SplitMix64::new(seed);
        let lin_scale = (1.0 / (c_in as f32)).sqrt() * 0.5;
        let gp_scale = (1.0 / (c_in as f32)).sqrt() * 0.25;
        let n_w = c_out * c_in * 5;
        Self {
            c_in,
            c_out,
            w_lin: (0..n_w).map(|_| rng.next_sym() * lin_scale).collect(),
            b_scalar: (0..c_out).map(|_| rng.next_sym() * 0.1).collect(),
            b_pseudo: (0..c_out).map(|_| rng.next_sym() * 0.1).collect(),
            w_gp_l: (0..n_w).map(|_| rng.next_sym() * gp_scale).collect(),
            w_gp_r: (0..n_w).map(|_| rng.next_sym() * gp_scale).collect(),
        }
    }

    #[inline]
    fn grade_mix(
        w: &[f32],
        c_in: usize,
        o: usize,
        x_batch: &[PgaMultivector],
    ) -> PgaMultivector {
        let mut acc = [0.0_f32; 16];
        let base_o = o * c_in * 5;
        for i in 0..c_in {
            let wi = &w[base_o + i * 5..base_o + (i + 1) * 5];
            let xi = &x_batch[i].0;
            for k in 0..16 {
                acc[k] += wi[BASIS_GRADES[k]] * xi[k];
            }
        }
        PgaMultivector(acc)
    }

    #[inline]
    fn grade_mix_backward(
        w: &[f32],
        c_in: usize,
        o: usize,
        x_batch: &[PgaMultivector],
        dout: PgaMultivector,
        dw: &mut [f32],
        dx_batch: &mut [PgaMultivector],
    ) {
        let base_o = o * c_in * 5;
        for i in 0..c_in {
            let wi = &w[base_o + i * 5..base_o + (i + 1) * 5];
            let dwi = &mut dw[base_o + i * 5..base_o + (i + 1) * 5];
            let xi = &x_batch[i].0;
            let dxi = &mut dx_batch[i].0;
            for k in 0..16 {
                let g = BASIS_GRADES[k];
                let dk = dout.0[k];
                dwi[g] += dk * xi[k];
                dxi[k] += dk * wi[g];
            }
        }
    }

    /// Forward pass over `x` shaped `[batch, c_in]`, returning `[batch, c_out]`.
    pub fn forward(&self, x: &[PgaMultivector], batch: usize) -> Vec<PgaMultivector> {
        assert_eq!(x.len(), batch * self.c_in);
        let mut out = vec![PgaMultivector::zero(); batch * self.c_out];
        for n in 0..batch {
            let xb = &x[n * self.c_in..(n + 1) * self.c_in];
            let yb = &mut out[n * self.c_out..(n + 1) * self.c_out];
            for o in 0..self.c_out {
                let mut y = Self::grade_mix(&self.w_lin, self.c_in, o, xb);
                y.0[0] += self.b_scalar[o];
                y.0[15] += self.b_pseudo[o];
                let u = Self::grade_mix(&self.w_gp_l, self.c_in, o, xb);
                let v = Self::grade_mix(&self.w_gp_r, self.c_in, o, xb);
                yb[o] = y.add(u.geometric_product(v));
            }
        }
        out
    }

    /// Exact analytical backward pass returning `(dx, grads)`.
    pub fn backward(
        &self,
        x: &[PgaMultivector],
        dy: &[PgaMultivector],
        batch: usize,
    ) -> (Vec<PgaMultivector>, PgaEquivariantLinearGrads) {
        assert_eq!(x.len(), batch * self.c_in);
        assert_eq!(dy.len(), batch * self.c_out);

        let mut dx = vec![PgaMultivector::zero(); batch * self.c_in];
        let mut d_w_lin = vec![0.0_f32; self.w_lin.len()];
        let mut d_b_scalar = vec![0.0_f32; self.c_out];
        let mut d_b_pseudo = vec![0.0_f32; self.c_out];
        let mut d_w_gp_l = vec![0.0_f32; self.w_gp_l.len()];
        let mut d_w_gp_r = vec![0.0_f32; self.w_gp_r.len()];

        for n in 0..batch {
            let xb = &x[n * self.c_in..(n + 1) * self.c_in];
            let dxb = &mut dx[n * self.c_in..(n + 1) * self.c_in];
            let dyb = &dy[n * self.c_out..(n + 1) * self.c_out];
            for o in 0..self.c_out {
                let dyo = dyb[o];
                d_b_scalar[o] += dyo.0[0];
                d_b_pseudo[o] += dyo.0[15];
                Self::grade_mix_backward(&self.w_lin, self.c_in, o, xb, dyo, &mut d_w_lin, dxb);

                let u = Self::grade_mix(&self.w_gp_l, self.c_in, o, xb);
                let v = Self::grade_mix(&self.w_gp_r, self.c_in, o, xb);
                let (du, dv) = gp_backward(u, v, dyo);
                Self::grade_mix_backward(&self.w_gp_l, self.c_in, o, xb, du, &mut d_w_gp_l, dxb);
                Self::grade_mix_backward(&self.w_gp_r, self.c_in, o, xb, dv, &mut d_w_gp_r, dxb);
            }
        }

        (
            dx,
            PgaEquivariantLinearGrads {
                d_w_lin,
                d_b_scalar,
                d_b_pseudo,
                d_w_gp_l,
                d_w_gp_r,
            },
        )
    }
}

/// Parameter gradients for [`PgaAttention`].
#[derive(Debug, Clone)]
pub struct PgaAttentionGrads {
    pub q_proj: PgaEquivariantLinearGrads,
    pub k_proj: PgaEquivariantLinearGrads,
    pub v_proj: PgaEquivariantLinearGrads,
    pub o_proj: PgaEquivariantLinearGrads,
    pub d_pseudo_weight: f32,
    pub d_dist_weight: f32,
}

/// `SE(3)`-equivariant multivector self-attention in `Cl(3, 0, 1)`.
///
/// Attention logits between tokens `i` and `j` are built exclusively from exact
/// `SE(3)` invariants:
/// ```text
/// S_{ij} = (1 / sqrt(C)) * sum_c (
///     <Q_{ic} K~_{jc}>_0
///   + pseudo_weight * <Q_{ic} K~_{jc}>_4
///   - dist_weight   * <(Q_{ic} ∨ K_{jc})(Q_{ic} ∨ K_{jc})~>_0
/// )
/// ```
/// The third term encodes exact squared 3D Euclidean distances between PGA points while
/// preserving exact equivariance `Attn(M X M~) = M Attn(X) M~` under arbitrary 3D
/// rotations AND translations!
#[derive(Debug, Clone)]
pub struct PgaAttention {
    pub channels: usize,
    pub q_proj: PgaEquivariantLinear,
    pub k_proj: PgaEquivariantLinear,
    pub v_proj: PgaEquivariantLinear,
    pub o_proj: PgaEquivariantLinear,
    /// Learnable weight on the `SE(3)`-invariant pseudoscalar inner product `<Q K~>_4`.
    pub pseudo_weight: f32,
    /// Learnable weight on the negative squared join norm `-<(Q ∨ K)(Q ∨ K)~>_0`.
    pub dist_weight: f32,
}

impl PgaAttention {
    /// Construct a deterministically initialized `SE(3)`-equivariant PGA attention block.
    pub fn new(channels: usize, seed: u64) -> Self {
        assert!(channels > 0);
        Self {
            channels,
            q_proj: PgaEquivariantLinear::new(channels, channels, seed.wrapping_add(1)),
            k_proj: PgaEquivariantLinear::new(channels, channels, seed.wrapping_add(2)),
            v_proj: PgaEquivariantLinear::new(channels, channels, seed.wrapping_add(3)),
            o_proj: PgaEquivariantLinear::new(channels, channels, seed.wrapping_add(4)),
            pseudo_weight: 0.25,
            dist_weight: 0.15,
        }
    }

    /// Compute attention weights `probs[seq_len, seq_len]` from `q, k` (`[seq_len, channels]`).
    fn compute_attention_weights(
        &self,
        q: &[PgaMultivector],
        k: &[PgaMultivector],
        seq_len: usize,
    ) -> Vec<f32> {
        let c = self.channels;
        let scale = (c as f32).sqrt().recip();
        let mut probs = vec![0.0_f32; seq_len * seq_len];

        for tq in 0..seq_len {
            let mut max_s = f32::NEG_INFINITY;
            let row = &mut probs[tq * seq_len..(tq + 1) * seq_len];
            for tk in 0..seq_len {
                let mut score = 0.0_f32;
                for ch in 0..c {
                    let qv = q[tq * c + ch];
                    let kv = k[tk * c + ch];
                    let inner0 = qv.invariant_inner(kv);
                    let inner4 = qv.invariant_pseudo_inner(kv);
                    let join = qv.regressive_product(kv);
                    let dist_sq = join.norm_sq();
                    score += inner0 + self.pseudo_weight * inner4 - self.dist_weight * dist_sq;
                }
                score *= scale;
                row[tk] = score;
                if score > max_s {
                    max_s = score;
                }
            }
            let mut denom = 0.0_f32;
            for tk in 0..seq_len {
                let e = (row[tk] - max_s).exp();
                row[tk] = e;
                denom += e;
            }
            let inv_d = 1.0 / denom.max(1e-20);
            for tk in 0..seq_len {
                row[tk] *= inv_d;
            }
        }
        probs
    }

    /// Forward pass over `x` shaped `[seq_len, channels]`, returning `[seq_len, channels]`.
    pub fn forward(&self, x: &[PgaMultivector], seq_len: usize) -> Vec<PgaMultivector> {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        if seq_len == 0 {
            return Vec::new();
        }
        let q = self.q_proj.forward(x, seq_len);
        let k = self.k_proj.forward(x, seq_len);
        let v = self.v_proj.forward(x, seq_len);
        let probs = self.compute_attention_weights(&q, &k, seq_len);

        let mut h = vec![PgaMultivector::zero(); seq_len * c];
        for tq in 0..seq_len {
            let prow = &probs[tq * seq_len..(tq + 1) * seq_len];
            for tk in 0..seq_len {
                let p = prow[tk];
                for ch in 0..c {
                    let src = &v[tk * c + ch].0;
                    let dst = &mut h[tq * c + ch].0;
                    for m in 0..16 {
                        dst[m] += p * src[m];
                    }
                }
            }
        }
        self.o_proj.forward(&h, seq_len)
    }

    /// Exact analytical backward pass returning `(dx, grads)`.
    pub fn backward(
        &self,
        x: &[PgaMultivector],
        dy: &[PgaMultivector],
        seq_len: usize,
    ) -> (Vec<PgaMultivector>, PgaAttentionGrads) {
        let c = self.channels;
        assert_eq!(x.len(), seq_len * c);
        assert_eq!(dy.len(), seq_len * c);

        let q = self.q_proj.forward(x, seq_len);
        let k = self.k_proj.forward(x, seq_len);
        let v = self.v_proj.forward(x, seq_len);
        let probs = self.compute_attention_weights(&q, &k, seq_len);

        let mut h = vec![PgaMultivector::zero(); seq_len * c];
        for tq in 0..seq_len {
            let prow = &probs[tq * seq_len..(tq + 1) * seq_len];
            for tk in 0..seq_len {
                let p = prow[tk];
                for ch in 0..c {
                    let src = &v[tk * c + ch].0;
                    let dst = &mut h[tq * c + ch].0;
                    for m in 0..16 {
                        dst[m] += p * src[m];
                    }
                }
            }
        }

        // Backprop through o_proj
        let (dh, o_grads) = self.o_proj.backward(&h, dy, seq_len);

        // Backprop through H = probs @ V -> (d_probs, dv)
        let mut dv = vec![PgaMultivector::zero(); seq_len * c];
        let mut d_probs = vec![0.0_f32; seq_len * seq_len];
        for tq in 0..seq_len {
            let prow = &probs[tq * seq_len..(tq + 1) * seq_len];
            for tk in 0..seq_len {
                let p = prow[tk];
                let mut dp = 0.0_f32;
                for ch in 0..c {
                    let dh_v = &dh[tq * c + ch].0;
                    let v_v = &v[tk * c + ch].0;
                    let dv_v = &mut dv[tk * c + ch].0;
                    for m in 0..16 {
                        dp += dh_v[m] * v_v[m];
                        dv_v[m] += p * dh_v[m];
                    }
                }
                d_probs[tq * seq_len + tk] = dp;
            }
        }

        // Softmax backward: d_score[tq, tk] = p * (dp - sum_j p_j dp_j)
        let mut dq = vec![PgaMultivector::zero(); seq_len * c];
        let mut dk = vec![PgaMultivector::zero(); seq_len * c];
        let mut d_pseudo_weight = 0.0_f32;
        let mut d_dist_weight = 0.0_f32;
        let scale = (c as f32).sqrt().recip();

        for tq in 0..seq_len {
            let prow = &probs[tq * seq_len..(tq + 1) * seq_len];
            let dprow = &d_probs[tq * seq_len..(tq + 1) * seq_len];
            let mut dot_p_dp = 0.0_f32;
            for tk in 0..seq_len {
                dot_p_dp += prow[tk] * dprow[tk];
            }
            for tk in 0..seq_len {
                let ds = prow[tk] * (dprow[tk] - dot_p_dp) * scale;
                if ds == 0.0 {
                    continue;
                }
                for ch in 0..c {
                    let qv = q[tq * c + ch];
                    let kv = k[tk * c + ch];

                    // 1. Term <Q K~>_0 = sum_{idx in EUCLIDEAN} Q[idx] * K[idx]
                    for &idx in &EUCLIDEAN_INDICES {
                        dq[tq * c + ch].0[idx] += ds * kv.0[idx];
                        dk[tk * c + ch].0[idx] += ds * qv.0[idx];
                    }

                    // 2. Term pseudo_weight * <Q K~>_4
                    let inner4 = qv.invariant_pseudo_inner(kv);
                    d_pseudo_weight += ds * inner4;
                    let ds_p = ds * self.pseudo_weight;
                    for a in 0..16 {
                        let row = &GP_TABLE[a];
                        for b in 0..16 {
                            let (s, out) = row[b];
                            if s != 0 && out == 15 {
                                let coeff = ds_p * (s as f32) * REVERSE_SIGNS[b];
                                dq[tq * c + ch].0[a] += coeff * kv.0[b];
                                dk[tk * c + ch].0[b] += coeff * qv.0[a];
                            }
                        }
                    }

                    // 3. Term -dist_weight * <(Q ∨ K)(Q ∨ K)~>_0
                    let join = qv.regressive_product(kv);
                    let dist_sq = join.norm_sq();
                    d_dist_weight -= ds * dist_sq;
                    let mut d_join = PgaMultivector::zero();
                    let factor = -2.0 * ds * self.dist_weight;
                    for &idx in &EUCLIDEAN_INDICES {
                        d_join.0[idx] = factor * join.0[idx];
                    }
                    let (dq_j, dk_j) = vee_backward(qv, kv, d_join);
                    dq[tq * c + ch] = dq[tq * c + ch].add(dq_j);
                    dk[tk * c + ch] = dk[tk * c + ch].add(dk_j);
                }
            }
        }

        let (dx_q, q_grads) = self.q_proj.backward(x, &dq, seq_len);
        let (dx_k, k_grads) = self.k_proj.backward(x, &dk, seq_len);
        let (dx_v, v_grads) = self.v_proj.backward(x, &dv, seq_len);

        let mut dx = vec![PgaMultivector::zero(); seq_len * c];
        for i in 0..(seq_len * c) {
            dx[i] = dx_q[i].add(dx_k[i]).add(dx_v[i]);
        }

        (
            dx,
            PgaAttentionGrads {
                q_proj: q_grads,
                k_proj: k_grads,
                v_proj: v_grads,
                o_proj: o_grads,
                d_pseudo_weight,
                d_dist_weight,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a standard `4 × 4` homogeneous rotation+translation matrix `[R(rot) | trans; 0 | 1]`
    /// via Rodrigues' formula in `f64`.
    fn homogeneous_rot_trans(rot: [f32; 3], trans: [f32; 3]) -> [[f64; 4]; 4] {
        let (wx, wy, wz) = (rot[0] as f64, rot[1] as f64, rot[2] as f64);
        let th = (wx * wx + wy * wy + wz * wz).sqrt();
        let (k1, k2) = if th < 1e-8 {
            (1.0 - th * th / 6.0, 0.5 - th * th / 24.0)
        } else {
            (th.sin() / th, (1.0 - th.cos()) / (th * th))
        };
        let skew = [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]];
        let mut r = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut s2 = 0.0;
                for k in 0..3 {
                    s2 += skew[i][k] * skew[k][j];
                }
                r[i][j] = (if i == j { 1.0 } else { 0.0 }) + k1 * skew[i][j] + k2 * s2;
            }
        }
        [
            [r[0][0], r[0][1], r[0][2], trans[0] as f64],
            [r[1][0], r[1][1], r[1][2], trans[1] as f64],
            [r[2][0], r[2][1], r[2][2], trans[2] as f64],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    /// Exact `4 × 4` matrix exponential `exp([[rot]_x, trans; 0, 0])` via 24-term Taylor series.
    fn homogeneous_se3_exp(rot: [f32; 3], trans: [f32; 3]) -> [[f64; 4]; 4] {
        let (wx, wy, wz) = (rot[0] as f64, rot[1] as f64, rot[2] as f64);
        let xi = [
            [0.0, -wz, wy, trans[0] as f64],
            [wz, 0.0, -wx, trans[1] as f64],
            [-wy, wx, 0.0, trans[2] as f64],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let mut out = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut term = out;
        for k in 1..=24 {
            let mut next = [[0.0_f64; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    let mut s = 0.0;
                    for m in 0..4 {
                        s += term[i][m] * xi[m][j];
                    }
                    next[i][j] = s / (k as f64);
                    out[i][j] += next[i][j];
                }
            }
            term = next;
        }
        out
    }

    fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
        let mut c = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    c[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        c
    }

    fn mat4_apply_point(m: &[[f64; 4]; 4], p: [f32; 3]) -> [f64; 3] {
        let v = [p[0] as f64, p[1] as f64, p[2] as f64, 1.0];
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        ]
    }

    #[test]
    fn test_se3_motor_norm_point_transform_and_composition() {
        let rot1 = [0.6_f32, -0.8, 0.45];
        let tr1 = [1.7_f32, -2.3, 0.9];
        let rot2 = [-0.35_f32, 1.1, -0.75];
        let tr2 = [-0.8_f32, 1.4, 2.2];

        // 1. Exact Lie exponential M = exp(-1/2 (B_rot + B_trans)) satisfies M M~ = 1
        //    and matches exact 4x4 matrix exponential exp(xi) on 3D points!
        let m_twist = PgaMotor::from_twist(rot1, tr1);
        let norm_err = m_twist
            .geometric_product(m_twist.reverse())
            .max_abs_diff(PgaMultivector::one());
        assert!(norm_err < 1e-6, "M M~ != 1 error: {norm_err}");

        let h_twist = homogeneous_se3_exp(rot1, tr1);
        let pts = [[1.2_f32, -0.5, 2.1], [-0.7, 1.8, -1.3], [0.0, 0.0, 0.0]];
        let mut max_pt_err = 0.0_f64;
        for &pt in &pts {
            let pga_out = m_twist.sandwich(PgaMultivector::point(pt[0], pt[1], pt[2])).to_point();
            let ref_out = mat4_apply_point(&h_twist, pt);
            for d in 0..3 {
                max_pt_err = max_pt_err.max((pga_out[d] as f64 - ref_out[d]).abs());
            }
        }
        assert!(max_pt_err < 1e-5, "from_twist vs 4x4 exp max_err={max_pt_err}");

        // 2. Composed rigid-body motors M2 * M1 match exact 4x4 homogeneous matrix product H2 * H1!
        let m1 = PgaMotor::from_rot_trans(rot1, tr1);
        let m2 = PgaMotor::from_rot_trans(rot2, tr2);
        let m21 = m2.geometric_product(m1);
        let m21_norm_err = m21
            .geometric_product(m21.reverse())
            .max_abs_diff(PgaMultivector::one());
        assert!(m21_norm_err < 1e-6, "composed M M~ != 1 error: {m21_norm_err}");

        let h21 = mat4_mul(
            &homogeneous_rot_trans(rot2, tr2),
            &homogeneous_rot_trans(rot1, tr1),
        );
        let mut max_comp_err = 0.0_f64;
        for &pt in &pts {
            let pga_out = m21.sandwich(PgaMultivector::point(pt[0], pt[1], pt[2])).to_point();
            let ref_out = mat4_apply_point(&h21, pt);
            for d in 0..3 {
                max_comp_err = max_comp_err.max((pga_out[d] as f64 - ref_out[d]).abs());
            }
        }
        assert!(
            max_comp_err < 1e-5,
            "composed motor vs 4x4 homogeneous matrix max_err={max_comp_err}"
        );

        // 3. Verify regressive join norm equals exact squared 3D Euclidean distance!
        let p_a = PgaMultivector::point(1.0, -2.0, 3.0);
        let p_b = PgaMultivector::point(-1.5, 0.5, 4.0);
        let d_sq_pga = p_a.regressive_product(p_b).norm_sq();
        let d_sq_ref = (1.0_f32 + 1.5).powi(2) + (-2.0_f32 - 0.5).powi(2) + (3.0_f32 - 4.0).powi(2);
        assert!((d_sq_pga - d_sq_ref).abs() < 1e-5, "{d_sq_pga} vs {d_sq_ref}");

        // 4. Verify involutions and dual/undual roundtrip
        let sample = PgaMultivector([
            0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 1.1, -1.2, 1.3, -1.4, 1.5, -1.6,
        ]);
        assert!(sample.dual().undual().max_abs_diff(sample) < 1e-6);
        assert!(sample.reverse().reverse().max_abs_diff(sample) < 1e-6);
        assert!(sample.grade_involution().grade_involution().max_abs_diff(sample) < 1e-6);
        assert!(sample.clifford_conjugate().clifford_conjugate().max_abs_diff(sample) < 1e-6);
    }

    #[test]
    fn test_se3_equivariance_linear_and_attention() {
        let mut rng = SplitMix64::new(0x5E30_EC01);
        let seq_len = 5usize;
        let channels = 3usize;

        // Build mixed geometric multivectors (points + planes + general 16-component features).
        let mut x = Vec::with_capacity(seq_len * channels);
        for t in 0..seq_len {
            for c in 0..channels {
                if c == 0 {
                    x.push(PgaMultivector::point(
                        rng.next_sym() * 1.5,
                        rng.next_sym() * 1.5,
                        rng.next_sym() * 1.5,
                    ));
                } else {
                    let mut arr = [0.0_f32; 16];
                    for k in 0..16 {
                        arr[k] = rng.next_sym() * 0.4;
                    }
                    // Include nontrivial point weight on e123
                    arr[14] = 0.8 + 0.1 * (t as f32);
                    x.push(PgaMultivector(arr));
                }
            }
        }

        // Arbitrary 3D rotation AND translation motor (via both Lie twist and composed rot+trans)
        let motors = [
            PgaMotor::from_twist([0.85, -1.15, 0.65], [2.4, -1.8, 3.1]),
            PgaMotor::from_rot_trans([-1.3, 0.7, -0.9], [-2.1, 2.7, -1.5]),
        ];

        let lin = PgaEquivariantLinear::new(channels, 4, 101);
        let attn = PgaAttention::new(channels, 202);

        let y_lin = lin.forward(&x, seq_len);
        let y_attn = attn.forward(&x, seq_len);

        let mut max_lin_err = 0.0_f32;
        let mut max_attn_err = 0.0_f32;

        for m in motors {
            let x_rot: Vec<PgaMultivector> = x.iter().map(|&v| m.sandwich(v)).collect();

            // PgaEquivariantLinear equivariance: f(M x M~) == M f(x) M~
            let y_lin_rot = lin.forward(&x_rot, seq_len);
            for i in 0..y_lin.len() {
                let expected = m.sandwich(y_lin[i]);
                max_lin_err = max_lin_err.max(y_lin_rot[i].max_abs_diff(expected));
            }

            // PgaAttention equivariance: Attn(M x M~) == M Attn(x) M~
            let y_attn_rot = attn.forward(&x_rot, seq_len);
            for i in 0..y_attn.len() {
                let expected = m.sandwich(y_attn[i]);
                max_attn_err = max_attn_err.max(y_attn_rot[i].max_abs_diff(expected));
            }
        }

        eprintln!(
            "[PGA Cl(3,0,1) SE(3) Equivariance] PgaEquivariantLinear max_err={max_lin_err:.3e}, PgaAttention max_err={max_attn_err:.3e}"
        );
        assert!(
            max_lin_err < 1e-5,
            "PgaEquivariantLinear SE(3) equivariance error={max_lin_err}"
        );
        assert!(
            max_attn_err < 1e-5,
            "PgaAttention SE(3) equivariance error={max_attn_err}"
        );
    }

    #[test]
    fn test_pga_linear_and_attention_backward_matches_finite_differences() {
        let mut rng = SplitMix64::new(0xBAC4_D1FF);
        let seq_len = 3usize;
        let channels = 2usize;

        let make_mvs = |n: usize, rng: &mut SplitMix64| -> Vec<PgaMultivector> {
            (0..n)
                .map(|_| {
                    let mut arr = [0.0_f32; 16];
                    for v in &mut arr {
                        *v = rng.next_sym() * 0.5;
                    }
                    PgaMultivector(arr)
                })
                .collect()
        };

        let x = make_mvs(seq_len * channels, &mut rng);
        let dy = make_mvs(seq_len * channels, &mut rng);

        // 1. Check PgaEquivariantLinear backward
        let mut lin = PgaEquivariantLinear::new(channels, channels, 55);
        let (dx_l, gl) = lin.backward(&x, &dy, seq_len);
        let loss_lin = |l: &PgaEquivariantLinear, inp: &[PgaMultivector]| -> f64 {
            let y = l.forward(inp, seq_len);
            y.iter()
                .zip(dy.iter())
                .map(|(a, b)| {
                    (0..16)
                        .map(|k| (a.0[k] as f64) * (b.0[k] as f64))
                        .sum::<f64>()
                })
                .sum()
        };

        let eps = 1e-3_f32;
        let mut max_lin_grad_err = 0.0_f64;
        let mut x_p = x.clone();
        for i in 0..x.len() {
            for k in 0..16 {
                let orig = x[i].0[k];
                x_p[i].0[k] = orig + eps;
                let lp = loss_lin(&lin, &x_p);
                x_p[i].0[k] = orig - eps;
                let lm = loss_lin(&lin, &x_p);
                x_p[i].0[k] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_lin_grad_err = max_lin_grad_err.max((num - dx_l[i].0[k] as f64).abs());
            }
        }
        for i in 0..lin.w_lin.len() {
            let orig = lin.w_lin[i];
            lin.w_lin[i] = orig + eps;
            let lp = loss_lin(&lin, &x);
            lin.w_lin[i] = orig - eps;
            let lm = loss_lin(&lin, &x);
            lin.w_lin[i] = orig;
            max_lin_grad_err = max_lin_grad_err.max(((lp - lm) / (2.0 * eps as f64) - gl.d_w_lin[i] as f64).abs());
        }
        for i in 0..lin.w_gp_l.len() {
            let orig = lin.w_gp_l[i];
            lin.w_gp_l[i] = orig + eps;
            let lp = loss_lin(&lin, &x);
            lin.w_gp_l[i] = orig - eps;
            let lm = loss_lin(&lin, &x);
            lin.w_gp_l[i] = orig;
            max_lin_grad_err = max_lin_grad_err.max(((lp - lm) / (2.0 * eps as f64) - gl.d_w_gp_l[i] as f64).abs());
        }
        for i in 0..lin.w_gp_r.len() {
            let orig = lin.w_gp_r[i];
            lin.w_gp_r[i] = orig + eps;
            let lp = loss_lin(&lin, &x);
            lin.w_gp_r[i] = orig - eps;
            let lm = loss_lin(&lin, &x);
            lin.w_gp_r[i] = orig;
            max_lin_grad_err = max_lin_grad_err.max(((lp - lm) / (2.0 * eps as f64) - gl.d_w_gp_r[i] as f64).abs());
        }
        assert!(
            max_lin_grad_err < 1e-3,
            "PgaEquivariantLinear finite-diff max_err={max_lin_grad_err}"
        );

        // 2. Check PgaAttention backward (inputs + Q/K/V/O weights + invariant score weights)
        let mut attn = PgaAttention::new(channels, 77);
        let (dx_a, ga) = attn.backward(&x, &dy, seq_len);
        let loss_attn = |a: &PgaAttention, inp: &[PgaMultivector]| -> f64 {
            let y = a.forward(inp, seq_len);
            y.iter()
                .zip(dy.iter())
                .map(|(u, v)| {
                    (0..16)
                        .map(|k| (u.0[k] as f64) * (v.0[k] as f64))
                        .sum::<f64>()
                })
                .sum()
        };

        let mut max_attn_grad_err = 0.0_f64;
        for i in 0..x.len() {
            for k in 0..16 {
                let orig = x[i].0[k];
                x_p[i].0[k] = orig + eps;
                let lp = loss_attn(&attn, &x_p);
                x_p[i].0[k] = orig - eps;
                let lm = loss_attn(&attn, &x_p);
                x_p[i].0[k] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                max_attn_grad_err = max_attn_grad_err.max((num - dx_a[i].0[k] as f64).abs());
            }
        }
        // Check pseudo_weight and dist_weight
        {
            let orig = attn.pseudo_weight;
            attn.pseudo_weight = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.pseudo_weight = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.pseudo_weight = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.d_pseudo_weight as f64).abs());
        }
        {
            let orig = attn.dist_weight;
            attn.dist_weight = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.dist_weight = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.dist_weight = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.d_dist_weight as f64).abs());
        }
        // Check Q, K, V, O projection weights
        for i in 0..attn.q_proj.w_lin.len() {
            let orig = attn.q_proj.w_lin[i];
            attn.q_proj.w_lin[i] = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.q_proj.w_lin[i] = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.q_proj.w_lin[i] = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.q_proj.d_w_lin[i] as f64).abs());
        }
        for i in 0..attn.k_proj.w_gp_l.len() {
            let orig = attn.k_proj.w_gp_l[i];
            attn.k_proj.w_gp_l[i] = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.k_proj.w_gp_l[i] = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.k_proj.w_gp_l[i] = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.k_proj.d_w_gp_l[i] as f64).abs());
        }
        for i in 0..attn.v_proj.w_lin.len() {
            let orig = attn.v_proj.w_lin[i];
            attn.v_proj.w_lin[i] = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.v_proj.w_lin[i] = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.v_proj.w_lin[i] = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.v_proj.d_w_lin[i] as f64).abs());
        }
        for i in 0..attn.o_proj.w_gp_r.len() {
            let orig = attn.o_proj.w_gp_r[i];
            attn.o_proj.w_gp_r[i] = orig + eps;
            let lp = loss_attn(&attn, &x);
            attn.o_proj.w_gp_r[i] = orig - eps;
            let lm = loss_attn(&attn, &x);
            attn.o_proj.w_gp_r[i] = orig;
            max_attn_grad_err = max_attn_grad_err
                .max(((lp - lm) / (2.0 * eps as f64) - ga.o_proj.d_w_gp_r[i] as f64).abs());
        }

        assert!(
            max_attn_grad_err < 1e-3,
            "PgaAttention finite-diff max_err={max_attn_grad_err}"
        );
    }
}
