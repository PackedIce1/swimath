//! Quaternions on the Q31.32 grid: the four-dimensional non-commutative
//! division algebra behind 3D rotation composition, orientation
//! interpolation and attitude tracking.
//!
//! [`Quat`] holds four [`Fix`] components `w + x*i + y*j + z*k` (the
//! Hamilton convention `i^2 = j^2 = k^2 = i*j*k = -1`, `i*j = k` cyclic).
//! Every operation is total and deterministic like the rest of the
//! library — saturating rails instead of panics, identical bits in debug
//! and release — and the arithmetic keeps the house contracts:
//!
//! * `add`/`sub`/`neg`/`conjugate` are per-component exact [`Fix`]
//!   arithmetic (each component saturates on its own rails).
//! * [`Quat::mul`] forms every Hamilton component as the EXACT signed
//!   sum of its four products in the 256-bit register (each product is
//!   bounded by `2^126`, the sum by `2^128`) and narrows ONCE with the
//!   house round-half-up rule — correctly rounded per component, ties
//!   toward +infinity, the same contract class as [`dot`] and `fma`.
//! * [`Quat::dot`] / [`Quat::norm_squared`] are the same exact 256-bit
//!   accumulation with one narrowing (the M22 buffer-reduction
//!   construction at fixed width 4).
//! * [`Quat::norm`] is `round_half_up(sqrt(w^2+x^2+y^2+z^2))` resolved
//!   over the EXACT integer sum of squares — one rounding from the true
//!   value, ties impossible (the [`rms`]-style integer sqrt), rails
//!   included.
//! * [`Quat::inverse`] is the exact rational `conj(q)/|q|^2` per
//!   component — the exact 256-bit numerator `|c| * 2^64` over the exact
//!   sum of squares, one half-up narrowing with [`Fix::div`]'s
//!   sign-folded tie rule. `inverse(ZERO)` is `ZERO` (the NaN analogue
//!   used across the library).
//!
//! The zero quaternion plays the NaN role throughout: it has no
//! direction, so [`Quat::normalize`], [`Quat::inverse`], the axis of
//! [`Quat::from_axis_angle`] and both [`slerp`] inputs map the
//! degenerate input to [`Quat::ZERO`] instead of dividing by zero.
//!
//! ```
//! use swmath::{Fix, Quat};
//! // the basis algebra, exact on the grid
//! assert_eq!(Quat::I.mul(Quat::J), Quat::K); // i*j = k
//! assert_eq!(Quat::J.mul(Quat::K), Quat::I); // j*k = i
//! assert_eq!(Quat::K.mul(Quat::I), Quat::J); // k*i = j
//! assert_eq!(Quat::I.mul(Quat::I), Quat::new(Fix::from_i32(-1), Fix::ZERO, Fix::ZERO, Fix::ZERO));
//! assert_eq!(Quat::IDENTITY.mul(Quat::J), Quat::J); // 1 is exact
//! // a unit quaternion: (1 + i + j + k)/2 has norm exactly 1
//! let half = Fix::from_i32(2);
//! let q = Quat::new(Fix::ONE.div(half), Fix::ONE.div(half), Fix::ONE.div(half), Fix::ONE.div(half));
//! assert_eq!(q.norm(), Fix::ONE);
//! assert_eq!(q.inverse(), Quat::new(Fix::ONE.div(half), Fix::ONE.div(half).neg(), Fix::ONE.div(half).neg(), Fix::ONE.div(half).neg()));
//! ```
//!
//! Rotation: a unit quaternion `q` rotates the vector `v` by
//! `q * (0, v) * conj(q)` ([`Quat::rotate`], which composes two
//! correctly-rounded Hamilton products and stays within ~1 raw of the
//! exact Rodrigues rotation on the audited grid). [`Quat::from_axis_angle`]
//! builds the rotation quaternion, [`slerp`] interpolates between two
//! rotations along the shortest arc, and [`Quat::exp`] is the quaternion
//! exponential.
//!
//! ```
//! use swmath::{Fix, Quat, slerp};
//! let z90 = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(6_746_518_852)); // pi/2
//! let (x, y, z) = z90.rotate(Fix::ONE, Fix::ZERO, Fix::ZERO);
//! // the x axis lands on the y axis within the trig rounding
//! assert!(x.raw().abs() <= 4 && (y.raw() - (1i64 << 32)).abs() <= 4 && z.raw().abs() <= 4);
//! // interpolation endpoints are exact
//! assert_eq!(slerp(Quat::I, Quat::K, Fix::ZERO), Quat::I);
//! assert_eq!(slerp(Quat::I, Quat::K, Fix::ONE), Quat::K);
//! ```
//!
//! No wide (Q63.64) quaternion twin exists, deliberately: every
//! quaternion operation here is already exact or single-rounding at the
//! Q31.32 grid, so a wide core would return identical bits (the same
//! reasoning as the M21 `fma` scope note). No `checked_*`/`wrapping_*`
//! quaternion twins either: the saturating per-component rails ARE the
//! documented total behavior for a rotation type.

use crate::explog::exp;
use crate::fix::Fix;
use crate::interp::lerp;
use crate::reduce::fold_raw;
use crate::trig::{acos, cos, sat_i64, sin, wn};
use crate::wq::{
    divmod_mag256, isqrt_w192, mul_w128_signed, shr256_rnd, u256_add, u256_ge, u256_sub,
    U256,
};

/// A quaternion `w + x*i + y*j + z*k` with every component on the Q31.32
/// grid. Equality is exact component equality; the zero quaternion is
/// the documented NaN analogue of the type.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default, Hash)]
pub struct Quat {
    w: Fix,
    x: Fix,
    y: Fix,
    z: Fix,
}

/// The exact sum of squares of up to four raws in the 256-bit register
/// (`z == 0` degenerates to the three-component form). Each square is
/// bounded by `2^126`, the total by `2^128` — the register never wraps.
const fn sq_sigma(w: i64, x: i64, y: i64, z: i64) -> U256 {
    let mut s: U256 = [0; 8];
    let mut i = 0;
    while i < 4 {
        let v = if i == 0 {
            w
        } else if i == 1 {
            x
        } else if i == 2 {
            y
        } else {
            z
        };
        s = u256_add(s, mul_w128_signed(wn(v), wn(v)));
        i += 1;
    }
    s
}

/// The zero test on the 256-bit register.
const fn u256_is_zero(a: U256) -> bool {
    let mut i = 0;
    while i < 8 {
        if a[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Strict 256-bit greater-than (the magnitude tie rule needs `2*rem > den`,
/// while [`u256_ge`] only provides `>=`).
const fn u256_gt(a: U256, b: U256) -> bool {
    if !u256_ge(a, b) {
        return false;
    }
    let mut i = 0;
    while i < 8 {
        if a[i] != b[i] {
            return true;
        }
        i += 1;
    }
    false
}

/// The (high, low) 64-bit halves of a 128-bit magnitude in the 256-bit
/// register. Callers guarantee the value fits 128 bits (`sq_sigma`'s
/// bound `2^128`).
const fn u256_hi_lo(a: U256) -> (u64, u64) {
    (
        ((a[3] as u64) << 32) | a[2] as u64,
        ((a[1] as u64) << 32) | a[0] as u64,
    )
}

/// `round_half_up(sqrt(sigma))` over the EXACT integer `sigma < 2^128`:
/// the floor root comes from the digit-by-digit [`isqrt_w192`] and the
/// last bit from the exact remainder test — `(f + 1/2)^2 <= sigma` with
/// `sigma = f^2 + r` folds to `r > f` on integers (a tie would need
/// `sqrt(sigma)` at exactly `f + 1/2`, impossible by parity). The root
/// of a `2^128` magnitude is `< 2^64`, so the high root word is zero and
/// the remainder rides in `(r_hi, r_lo)` with `r_hi in {0, 1}`.
const fn norm_raw_of(sigma: U256) -> u64 {
    let (hi, lo) = u256_hi_lo(sigma);
    let (f_hi, f_lo, r_hi, r_lo) = isqrt_w192(0, hi, lo);
    debug_assert!(f_hi == 0, "norm root out of the proven band");
    let up = if r_hi > 0 || r_lo > f_lo { 1u64 } else { 0 };
    // the one overflow case, f_lo == 2^64-1 with up == 1, is the rounded
    // root 2^64 itself — past the rail; saturating to u64::MAX lands in
    // the same `raw >= 2^63` -> MAX fold the true 2^64 would take, so
    // the answer is identical for every sigma
    f_lo.saturating_add(up)
}

/// The floor root `f` of the exact `sigma` plus its remainder — the
/// shared tail of [`Quat::norm`]: the rail fold puts `raw >= 2^63` at
/// MAX (the true norm sits at or past `2^31`, the type's edge).
const fn norm_fix_of(sigma: U256) -> Fix {
    // sigma can reach exactly 2^128 (all-MIN), one bit past the 128-bit
    // extraction below; the root is then >= 2^64 and the raw past 2^63,
    // so the rail fold answers without the narrow path
    if (sigma[4] | sigma[5] | sigma[6] | sigma[7]) != 0 {
        return Fix::MAX;
    }
    let raw = norm_raw_of(sigma);
    if raw >= 1u64 << 63 {
        Fix::MAX
    } else {
        Fix::from_raw(raw as i64)
    }
}

impl Quat {
    /// The additive and directional identity: the zero quaternion, the
    /// NaN analogue of the type.
    pub const ZERO: Quat = Quat::from_raws(0, 0, 0, 0);

    /// The multiplicative identity `1 + 0i + 0j + 0k`; multiplying by it
    /// is exact on both sides.
    pub const IDENTITY: Quat = Quat::from_raws(1 << 32, 0, 0, 0);

    /// The imaginary unit `i` (`0 + 1i + 0j + 0k`).
    pub const I: Quat = Quat::from_raws(0, 1 << 32, 0, 0);

    /// The imaginary unit `j` (`0 + 0i + 1j + 0k`).
    pub const J: Quat = Quat::from_raws(0, 0, 1 << 32, 0);

    /// The imaginary unit `k` (`0 + 0i + 0j + 1k`).
    pub const K: Quat = Quat::from_raws(0, 0, 0, 1 << 32);

    /// Builds from the four components.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// let q = Quat::new(Fix::from_i32(1), Fix::from_i32(2), Fix::from_i32(3), Fix::from_i32(4));
    /// assert_eq!(q.w(), Fix::from_i32(1));
    /// assert_eq!(q.z(), Fix::from_i32(4));
    /// ```
    pub const fn new(w: Fix, x: Fix, y: Fix, z: Fix) -> Quat {
        Quat { w, x, y, z }
    }

    /// Builds from the raw Q31.32 bit patterns (the golden-table and
    /// audit entry point; `raw * 2^-32` is the component value).
    pub const fn from_raws(w: i64, x: i64, y: i64, z: i64) -> Quat {
        Quat::new(Fix::from_raw(w), Fix::from_raw(x), Fix::from_raw(y), Fix::from_raw(z))
    }

    /// The real (scalar) part.
    pub const fn w(self) -> Fix {
        self.w
    }

    /// The `i` component.
    pub const fn x(self) -> Fix {
        self.x
    }

    /// The `j` component.
    pub const fn y(self) -> Fix {
        self.y
    }

    /// The `k` component.
    pub const fn z(self) -> Fix {
        self.z
    }

    /// Per-component saturating addition (exact where the components fit,
    /// each component railing on its own).
    pub const fn add(self, other: Quat) -> Quat {
        Quat::new(
            self.w.add(other.w),
            self.x.add(other.x),
            self.y.add(other.y),
            self.z.add(other.z),
        )
    }

    /// Per-component saturating subtraction.
    pub const fn sub(self, other: Quat) -> Quat {
        Quat::new(
            self.w.sub(other.w),
            self.x.sub(other.x),
            self.y.sub(other.y),
            self.z.sub(other.z),
        )
    }

    /// Per-component saturating negation (`-MIN == MAX` per component,
    /// the IEEE-754 negate analogue).
    pub const fn neg(self) -> Quat {
        Quat::new(self.w.neg(), self.x.neg(), self.y.neg(), self.z.neg())
    }

    /// The Hamilton product `self * other` under `i^2 = j^2 = k^2 = -1`,
    /// `i*j = k` (cyclic), `j*i = -k` (anticommutative). Each component
    /// is the EXACT signed sum of its four products in the 256-bit
    /// register, narrowed ONCE with the house round-half-up rule and
    /// folded at the rails — correctly rounded per component, the same
    /// contract class as [`dot`](crate::dot) and `fma`. Multiplication
    /// by [`Quat::IDENTITY`] is exact on both sides; the product of two
    /// rail-scale quaternions rails per component in the direction of
    /// the true value.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// // i*j = k, j*i = -k: anticommutative, exact on the grid
    /// assert_eq!(Quat::I.mul(Quat::J), Quat::K);
    /// assert_eq!(Quat::J.mul(Quat::I), Quat::K.neg());
    /// // (0.5 + 0.5i)^2 = 0.5i exactly (the raws are dyadic)
    /// let h = Fix::ONE.div(Fix::from_i32(2));
    /// let q = Quat::new(h, h, Fix::ZERO, Fix::ZERO);
    /// assert_eq!(q.mul(q), Quat::new(Fix::ZERO, h, Fix::ZERO, Fix::ZERO));
    /// // multiplication by 1 is exact for every quaternion
    /// let r = Quat::from_raws(12345, -98765, 4242, -1);
    /// assert_eq!(Quat::IDENTITY.mul(r), r);
    /// assert_eq!(r.mul(Quat::IDENTITY), r);
    /// ```
    pub const fn mul(self, other: Quat) -> Quat {
        let w1 = self.w.raw();
        let x1 = self.x.raw();
        let y1 = self.y.raw();
        let z1 = self.z.raw();
        let w2 = other.w.raw();
        let x2 = other.x.raw();
        let y2 = other.y.raw();
        let z2 = other.z.raw();
        // each component: exact signed sum at Q62.64, one half-up
        // narrowing (shift 32 — the product scale), house rail fold
        let mut s = mul_w128_signed(wn(w1), wn(x2));
        s = u256_add(s, mul_w128_signed(wn(x1), wn(w2)));
        s = u256_add(s, mul_w128_signed(wn(y1), wn(z2)));
        s = u256_sub(s, mul_w128_signed(wn(z1), wn(y2)));
        let x = fold_raw(shr256_rnd(s, 32));
        let mut s = mul_w128_signed(wn(w1), wn(y2));
        s = u256_sub(s, mul_w128_signed(wn(x1), wn(z2)));
        s = u256_add(s, mul_w128_signed(wn(y1), wn(w2)));
        s = u256_add(s, mul_w128_signed(wn(z1), wn(x2)));
        let y = fold_raw(shr256_rnd(s, 32));
        let mut s = mul_w128_signed(wn(w1), wn(z2));
        s = u256_add(s, mul_w128_signed(wn(x1), wn(y2)));
        s = u256_sub(s, mul_w128_signed(wn(y1), wn(x2)));
        s = u256_add(s, mul_w128_signed(wn(z1), wn(w2)));
        let z = fold_raw(shr256_rnd(s, 32));
        let mut s = mul_w128_signed(wn(w1), wn(w2));
        s = u256_sub(s, mul_w128_signed(wn(x1), wn(x2)));
        s = u256_sub(s, mul_w128_signed(wn(y1), wn(y2)));
        s = u256_sub(s, mul_w128_signed(wn(z1), wn(z2)));
        let w = fold_raw(shr256_rnd(s, 32));
        Quat::new(w, x, y, z)
    }

    /// The conjugate `w - x*i - y*j - z*k`: the vector part negates
    /// per-component (so the `MIN` corner of a vector component folds to
    /// `MAX`, the documented saturating negation) and the real part is
    /// untouched. For a unit quaternion the conjugate IS the inverse —
    /// within the grid's rounding when the norm is only approximately 1.
    pub const fn conjugate(self) -> Quat {
        Quat::new(self.w, self.x.neg(), self.y.neg(), self.z.neg())
    }

    /// The inner product `w*w' + x*x' + y*y' + z*z'`: the EXACT 256-bit
    /// accumulation of the four signed products with one round-half-up
    /// narrowing and the house rail fold — correctly rounded, the fixed
    /// width-4 case of the M22 buffer [`dot`](crate::dot). For unit
    /// quaternions this is the cosine of the rotation angle between
    /// them (up to the grid rounding).
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// // orthogonal quaternions have inner product exactly 0
    /// assert_eq!(Quat::I.dot(Quat::J), Fix::ZERO);
    /// // a quaternion with itself: the norm squared
    /// let q = Quat::from_raws(3 << 32, 4 << 32, 0, 0);
    /// assert_eq!(q.dot(q), Fix::from_i32(25));
    /// ```
    pub const fn dot(self, other: Quat) -> Fix {
        let mut s = mul_w128_signed(wn(self.w.raw()), wn(other.w.raw()));
        s = u256_add(s, mul_w128_signed(wn(self.x.raw()), wn(other.x.raw())));
        s = u256_add(s, mul_w128_signed(wn(self.y.raw()), wn(other.y.raw())));
        s = u256_add(s, mul_w128_signed(wn(self.z.raw()), wn(other.z.raw())));
        fold_raw(shr256_rnd(s, 32))
    }

    /// The squared norm `w^2 + x^2 + y^2 + z^2`: the EXACT 256-bit
    /// accumulation of the four squares with one round-half-up
    /// narrowing, saturating past the rails in the direction of the true
    /// value (a single `MIN` component already squares to `2^62`, past
    /// the type — the true rail, not a rounding; the fixed width-4 case
    /// of M22's [`energy`](crate::energy)).
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// // the 3-4-5 triangle inside a quaternion
    /// let q = Quat::from_raws(3 << 32, 4 << 32, 0, 0);
    /// assert_eq!(q.norm_squared(), Fix::from_i32(25));
    /// assert_eq!(Quat::new(Fix::MIN, Fix::ZERO, Fix::ZERO, Fix::ZERO).norm_squared(), Fix::MAX);
    /// assert_eq!(Quat::ZERO.norm_squared(), Fix::ZERO);
    /// ```
    pub const fn norm_squared(self) -> Fix {
        fold_raw(shr256_rnd(sq_sigma(self.w.raw(), self.x.raw(), self.y.raw(), self.z.raw()), 32))
    }

    /// The norm `|q| = sqrt(w^2 + x^2 + y^2 + z^2)`, resolved over the
    /// EXACT integer sum of squares: one round-half-up from the true
    /// value with ties impossible (the [`rms`]-style integer sqrt — the
    /// sum of squares is an integer, so `sqrt` can never sit exactly on
    /// a half-grid point), rails included. The `MIN` corner rails to
    /// MAX exactly like [`hypot`](crate::hypot): the norm of
    /// `(MIN, 0, 0, 0)` is the true `2^31`, one step past the type.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// assert_eq!(Quat::from_raws(3 << 32, 4 << 32, 0, 0).norm(), Fix::from_i32(5));
    /// // (1 + i + j + k)/2 is a unit quaternion, exactly on the grid
    /// let h = Fix::ONE.div(Fix::from_i32(2));
    /// let unit = Quat::new(h, h, h, h);
    /// assert_eq!(unit.norm(), Fix::ONE);
    /// assert_eq!(Quat::ZERO.norm(), Fix::ZERO);
    /// assert_eq!(Quat::new(Fix::MIN, Fix::ZERO, Fix::ZERO, Fix::ZERO).norm(), Fix::MAX);
    /// ```
    pub const fn norm(self) -> Fix {
        norm_fix_of(sq_sigma(self.w.raw(), self.x.raw(), self.y.raw(), self.z.raw()))
    }

    /// The multiplicative inverse `conj(q)/|q|^2`, as the EXACT rational
    /// per component: the 256-bit numerator `|c| * 2^64` (exact even for
    /// the `MIN` corner, whose magnitude `2^63` rides the unsigned
    /// register) over the exact sum of squares, one half-up narrowing
    /// with [`Fix::div`]'s sign-folded tie rule, saturating past the
    /// rails. `inverse(ZERO)` is `ZERO` — the zero quaternion has no
    /// inverse and no direction (the NaN analogue). For a unit
    /// quaternion the inverse equals the conjugate within a couple of
    /// raws.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// // inverse(0.5 + 0.5i) = 1 - i, exact on the grid
    /// let h = Fix::ONE.div(Fix::from_i32(2));
    /// assert_eq!(
    ///     Quat::new(h, h, Fix::ZERO, Fix::ZERO).inverse(),
    ///     Quat::new(Fix::ONE, Fix::from_i32(-1), Fix::ZERO, Fix::ZERO)
    /// );
    /// assert_eq!(Quat::IDENTITY.inverse(), Quat::IDENTITY);
    /// assert_eq!(Quat::ZERO.inverse(), Quat::ZERO);
    /// ```
    pub const fn inverse(self) -> Quat {
        let sigma = sq_sigma(self.w.raw(), self.x.raw(), self.y.raw(), self.z.raw());
        if u256_is_zero(sigma) {
            return Quat::ZERO;
        }
        // the conjugate's components: w keeps its sign, x/y/z flip; the
        // MIN magnitude 2^63 is exact in the unsigned register
        let w = inv_component(self.w.raw(), false, sigma);
        let x = inv_component(self.x.raw(), true, sigma);
        let y = inv_component(self.y.raw(), true, sigma);
        let z = inv_component(self.z.raw(), true, sigma);
        Quat::new(w, x, y, z)
    }

    /// Scales every component by `s` (one correctly-rounded [`Fix::mul`]
    /// per component).
    pub const fn scale(self, s: Fix) -> Quat {
        Quat::new(self.w.mul(s), self.x.mul(s), self.y.mul(s), self.z.mul(s))
    }

    /// The unit quaternion `q/|q|`: each component divided by the
    /// (correctly rounded) [`Quat::norm`] with the house division. The
    /// total error is ~1-2 raws per component — the norm's own rounding
    /// plus the division's — measured across the audited grid. The zero
    /// quaternion normalizes to `ZERO` (its norm is 0 and it has no
    /// direction — the NaN analogue; note a NONZERO quaternion always
    /// has norm >= 1 raw, since the components sit on an integer grid).
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// // normalizing a unit quaternion reproduces it within a couple raws
    /// let h = Fix::ONE.div(Fix::from_i32(2));
    /// let unit = Quat::new(h, h, h, h);
    /// let n = unit.normalize();
    /// assert!((n.w().raw() - h.raw()).abs() <= 2);
    /// assert!(n.norm().raw().abs() <= 1 + (1i64 << 32)); // within 1 raw of 1.0
    /// assert_eq!(Quat::ZERO.normalize(), Quat::ZERO);
    /// ```
    pub const fn normalize(self) -> Quat {
        let n = self.norm();
        if n.raw() == 0 {
            return Quat::ZERO;
        }
        Quat::new(self.w.div(n), self.x.div(n), self.y.div(n), self.z.div(n))
    }

    /// Rotates the vector `(x, y, z)` by `self`: `q * (0, v) * conj(q)`,
    /// two correctly-rounded Hamilton products, the vector part of the
    /// result returned as a tuple. On the audited grid (unit `q`, 300
    /// random rotations against the exact Rodrigues form) the deviation
    /// stays within 1 raw per component. A non-`self` unit `q` is the
    /// caller's contract — a non-unit quaternion rotates AND scales
    /// deterministically (no guard, no clamp), and rotating by
    /// [`Quat::IDENTITY`] is exact.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// let v = (Fix::from_i32(3), Fix::from_i32(-4), Fix::from_i32(5));
    /// assert_eq!(Quat::IDENTITY.rotate(v.0, v.1, v.2), v); // exact
    /// // rotating twice by 90 degrees about z: 3-4-5 lands on (-4, -3, 5)
    /// let z90 = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(6_746_518_852)); // pi/2
    /// let (x, y, z) = z90.rotate(Fix::from_i32(3), Fix::from_i32(4), Fix::ZERO);
    /// assert!(x.raw() - (-(4i64) << 32) <= 8 && y.raw() - (3i64 << 32) <= 8 && z.raw().abs() <= 8);
    /// ```
    pub const fn rotate(self, x: Fix, y: Fix, z: Fix) -> (Fix, Fix, Fix) {
        let p = Quat::new(Fix::ZERO, x, y, z);
        let r = self.mul(p).mul(self.conjugate());
        (r.x, r.y, r.z)
    }

    /// The rotation quaternion for `angle` radians about the axis
    /// `(ax, ay, az)`: `cos(angle/2) + sin(angle/2) * axis/|axis|`. The
    /// zero axis maps to [`Quat::ZERO`] (no direction — the NaN
    /// analogue); `angle = 0` gives exactly [`Quat::IDENTITY`] (the
    /// vector part is `axis * 0`, exactly zero). The axis is normalized
    /// through [`Quat`]'s documented ~1-2-raw path, so the vector part
    /// carries ~2-3 raws against the exact trigonometry; the real part
    /// carries only the cosine's own rounding.
    ///
    /// ```
    /// use swmath::{Fix, Quat};
    /// assert_eq!(
    ///     Quat::from_axis_angle(Fix::ONE, Fix::from_i32(2), Fix::from_i32(3), Fix::ZERO),
    ///     Quat::IDENTITY
    /// );
    /// assert_eq!(Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ZERO, Fix::ONE), Quat::ZERO);
    /// // the half-angle form is unit within its rounding
    /// let q = Quat::from_axis_angle(Fix::ONE, Fix::ZERO, Fix::ZERO, Fix::from_raw(6_746_518_852)); // pi/2
    /// assert!(q.norm().raw() - (1i64 << 32) <= 4);
    /// ```
    pub fn from_axis_angle(ax: Fix, ay: Fix, az: Fix, angle: Fix) -> Quat {
        let sigma = sq_sigma(0, ax.raw(), ay.raw(), az.raw());
        if u256_is_zero(sigma) {
            return Quat::ZERO;
        }
        let n = norm_fix_of(sigma);
        let half = angle.div(Fix::from_i32(2));
        let s = sin(half);
        let c = cos(half);
        Quat::new(c, ax.div(n).mul(s), ay.div(n).mul(s), az.div(n).mul(s))
    }

    /// The quaternion exponential
    /// `exp(q) = e^w * (cos|v| + (v/|v|) * sin|v|)` with `v = (x, y, z)`
    /// the vector part — the total, everywhere-defined lifting of the
    /// matrix exponential to quaternions. For a pure-real quaternion
    /// this is exactly `e^w` (the house [`exp`]); for a pure vector it
    /// is the Euler formula for rotations. The zero vector part short
    /// circuits to `(e^w, 0, 0, 0)` exactly; the composed path carries
    /// the trig/exp roundings (~5-8 raws against the 60-digit reference
    /// on the audited grid). No quaternion `ln`/`pow`: the logarithm's
    /// branch cut along the negative real axis has no honest single
    /// answer on a sign-free grid (documented scope).
    ///
    /// ```
    /// use swmath::{exp, Fix, Quat};
    /// let half_pi = Fix::from_raw(6_746_518_852); // pi/2 on the grid
    /// assert_eq!(Quat::IDENTITY.exp(), Quat::new(exp(Fix::ONE), Fix::ZERO, Fix::ZERO, Fix::ZERO));
    /// assert_eq!(Quat::ZERO.exp(), Quat::IDENTITY);
    /// // exp(i * pi/2) = i, within the sine's rounding
    /// let e = Quat::I.scale(half_pi).exp();
    /// assert!(e.w().raw().abs() <= 4 && (e.x().raw() - (1i64 << 32)).abs() <= 4);
    /// ```
    pub fn exp(self) -> Quat {
        let sigma = sq_sigma(0, self.x.raw(), self.y.raw(), self.z.raw());
        let ew = exp(self.w);
        if u256_is_zero(sigma) {
            return Quat::new(ew, Fix::ZERO, Fix::ZERO, Fix::ZERO);
        }
        let nv = norm_fix_of(sigma);
        let cs = cos(nv);
        let sn = sin(nv);
        // pinned evaluation order: e^w * cos|v| for the real part;
        // (v * sin|v|) / |v| * e^w for the vector part, each step one
        // house rounding
        let w = ew.mul(cs);
        let x = self.x.mul(sn).div(nv).mul(ew);
        let y = self.y.mul(sn).div(nv).mul(ew);
        let z = self.z.mul(sn).div(nv).mul(ew);
        Quat::new(w, x, y, z)
    }

    /// Decodes four `f64` components with the house [`Fix::from_f64`]
    /// rules (round-to-nearest, ties-to-even; saturating; `NaN -> 0` per
    /// component — a NaN component decodes to the additive zero, the
    /// additive identity of the algebra).
    pub fn from_f64(w: f64, x: f64, y: f64, z: f64) -> Quat {
        Quat::new(Fix::from_f64(w), Fix::from_f64(x), Fix::from_f64(y), Fix::from_f64(z))
    }

    /// Decodes four `f32` components with the house [`Fix::from_f32`]
    /// rules (see [`Quat::from_f64`]).
    pub fn from_f32(w: f32, x: f32, y: f32, z: f32) -> Quat {
        Quat::new(Fix::from_f32(w), Fix::from_f32(x), Fix::from_f32(y), Fix::from_f32(z))
    }

    /// Encodes the four components as `f64` (each component with the
    /// house [`Fix::to_f64`], exact for the Q31.32 grid's 53-bit
    /// significand budget).
    pub fn to_f64(self) -> (f64, f64, f64, f64) {
        (self.w.to_f64(), self.x.to_f64(), self.y.to_f64(), self.z.to_f64())
    }

    /// Encodes the four components as `f32` (each component with the
    /// house [`Fix::to_f32`], one rounding).
    pub fn to_f32(self) -> (f32, f32, f32, f32) {
        (self.w.to_f32(), self.x.to_f32(), self.y.to_f32(), self.z.to_f32())
    }
}

/// One exact-rational inverse component: `sign(c) * round_half_up(|c| *
/// 2^64 / sigma)` with [`Fix::div`]'s sign-folded tie rule (a magnitude
/// tie rounds up for positive quotients and down for negative ones) and
/// the house rail fold by sign. `flip` conjugates the component's sign;
/// the `MIN` raw's magnitude `2^63` rides the unsigned register exactly.
const fn inv_component(raw: i64, flip: bool, sigma: U256) -> Fix {
    let neg = if flip { raw >= 0 } else { raw < 0 };
    let mag = raw.unsigned_abs(); // exact, including i64::MIN -> 2^63
    // numerator |c| * 2^64 in the 256-bit register
    let num: U256 = [0, 0, mag as u32, (mag >> 32) as u32, 0, 0, 0, 0];
    let (q, rem) = divmod_mag256(num, sigma);
    if (q[2] | q[3] | q[4] | q[5] | q[6] | q[7]) != 0 {
        // |quotient| >= 2^64: past both rails, fold by sign
        return Fix::from_raw(sat_i64(u64::MAX, neg));
    }
    let ql = ((q[1] as u64) << 32) | q[0] as u64;
    if ql >= 1u64 << 63 {
        return Fix::from_raw(sat_i64(u64::MAX, neg));
    }
    // the tie: 2*rem vs sigma — up for positive quotients, down (in
    // magnitude) for negative ones, exactly like Fix::div
    let rem2 = u256_add(rem, rem);
    let bump = if neg { u256_gt(rem2, sigma) } else { u256_ge(rem2, sigma) };
    let m = ql + bump as u64; // ql < 2^63, so no wrap
    Fix::from_raw(sat_i64(m, neg))
}

/// The shortest-arc spherical interpolation between two quaternions:
/// `[sin((1-t)O) * a + sin(tO) * b] / sin O` with `O = acos(a . b)` the
/// angle between them. Conventions, all documented house choices:
///
/// * `t == 0` returns `a` and `t == 1` returns `b` EXACTLY (the
///   endpoints short circuit before any rounding).
/// * The shortest-path convention: when `a . b < 0`, `b` is replaced by
///   `-b` (the SAME rotation under the quaternion double cover) before
///   the interpolation, so the path never wanders the long way around.
/// * The near-parallel band `a . b >= 1 - 2^-15` falls back to
///   [`nlerp`]: `acos`/`sin` lose their relative accuracy as `O -> 0`
///   and the normalized lerp is the standard robust choice there (the
///   two paths agree to a few raws at the threshold, tested).
/// * The zero quaternion input maps to `ZERO` (no direction — the NaN
///   analogue). The antipodal pair `q, -q` never degenerates: under the
///   double cover it is ONE rotation, so the flip makes
///   `slerp(q, -q, t) == q` for every `t` (the zero-midpoint
///   degeneracy belongs to [`nlerp`], whose callers pass unflipped
///   pairs).
/// * `t` outside `[0, 1]` extrapolates along the same arc (rails compose
///   deterministically).
///
/// The composed path (acos, four sines, two divisions, two scales)
/// carries ~10-30 raws against the 60-digit reference on the audited
/// grid — the honest floor of house-rounded trig in composition.
///
/// ```
/// use swmath::{Fix, Quat, slerp};
/// let h = Fix::ONE.div(Fix::from_i32(2));
/// // halfway from i toward k: the arc midpoint (i + k) * sin(pi/4),
/// // real part 0, vector components sin(pi/4) = 0.7071
/// let m = slerp(Quat::I, Quat::K, h);
/// assert!(m.w().raw().abs() <= 32);
/// assert!((m.x().raw() - 3_037_000_500i64).abs() <= 32);
/// // the antipodal pair is ONE rotation under the double cover:
/// // the shortest-path flip keeps slerp(q, -q, t) == q
/// let n = slerp(Quat::I, Quat::I.neg(), h);
/// assert!((n.x().raw() - (1i64 << 32)).abs() <= 4);
/// // the zero quaternion has no direction: the NaN analogue
/// assert_eq!(slerp(Quat::ZERO, Quat::I, h), Quat::ZERO);
/// ```
pub fn slerp(a: Quat, b: Quat, t: Fix) -> Quat {
    if t == Fix::ZERO {
        return a;
    }
    if t == Fix::ONE {
        return b;
    }
    if a == Quat::ZERO || b == Quat::ZERO {
        return Quat::ZERO;
    }
    let mut bb = b;
    let mut d = a.dot(bb);
    if d.raw() < 0 {
        bb = bb.neg();
        d = d.neg();
    }
    // the near-parallel band: d within 2^-15 of ONE (this also catches
    // d > ONE for non-unit inputs, where acos's domain would break)
    if d.raw() >= Fix::ONE.raw() - (1i64 << 17) {
        return nlerp(a, bb, t);
    }
    // here d < ONE - 2^-15 < ONE: inside acos's domain with margin
    let omega = acos(d);
    let so = sin(omega);
    // unreachable on the proved band (omega >= ~0.0078 => sin >= ~0.0078),
    // kept for totality under every rounding outcome
    if so.raw() <= 0 {
        return nlerp(a, bb, t);
    }
    let ca = sin(omega.mul(Fix::ONE.sub(t))).div(so);
    let cb = sin(omega.mul(t)).div(so);
    a.scale(ca).add(bb.scale(cb))
}

/// The normalized linear interpolation: the per-component
/// [`lerp`](crate::lerp) (correctly rounded) followed by
/// [`Quat::normalize`]. Cheaper than [`slerp`] and constant-speed only
/// to first order — the standard robust fallback for near-parallel
/// quaternions, and the documented degenerate-path handler. The
/// lerp-to-exactly-zero midpoint between antipodal quaternions
/// normalizes to `ZERO`.
///
/// ```
/// use swmath::{Fix, Quat, nlerp};
/// let h = Fix::ONE.div(Fix::from_i32(2));
/// // nlerp of a unit quaternion to itself stays there within a raw or two
/// let n = nlerp(Quat::I, Quat::I, h);
/// assert!((n.x().raw() - (1i64 << 32)).abs() <= 4);
/// assert_eq!(nlerp(Quat::I, Quat::I.neg(), h), Quat::ZERO);
/// ```
pub fn nlerp(a: Quat, b: Quat, t: Fix) -> Quat {
    Quat::new(
        lerp(a.w(), b.w(), t),
        lerp(a.x(), b.x(), t),
        lerp(a.y(), b.y(), t),
        lerp(a.z(), b.z(), t),
    )
    .normalize()
}

#[cfg(test)]
mod quat_tests {
    use super::*;
    use crate::consts::{HALF_PI_0, PI};

    /// The house pi/2 on the Q31.32 grid.
    const HALF_PI: Fix = Fix::from_raw(HALF_PI_0);

    fn assert_near(got: Fix, want_raw: i64, tol: i64, what: &str) {
        let d = (got.raw() - want_raw).abs();
        assert!(d <= tol, "{what}: got {}, want {want_raw}, off by {d}", got.raw());
    }

    #[test]
    fn basis_algebra() {
        let neg_one = Fix::from_i32(-1);
        let m1 = Quat::new(neg_one, Fix::ZERO, Fix::ZERO, Fix::ZERO);
        assert_eq!(Quat::I.mul(Quat::I), m1);
        assert_eq!(Quat::J.mul(Quat::J), m1);
        assert_eq!(Quat::K.mul(Quat::K), m1);
        assert_eq!(Quat::I.mul(Quat::J), Quat::K);
        assert_eq!(Quat::J.mul(Quat::K), Quat::I);
        assert_eq!(Quat::K.mul(Quat::I), Quat::J);
        assert_eq!(Quat::J.mul(Quat::I), Quat::K.neg());
        assert_eq!(Quat::K.mul(Quat::J), Quat::I.neg());
        assert_eq!(Quat::I.mul(Quat::K), Quat::J.neg());
        // identity is exact on both sides over assorted draws
        for &q in &[
            Quat::from_raws(12345, -98765, 4242, -1),
            Quat::from_raws(i64::MIN, i64::MAX, 0, 7),
        ] {
            assert_eq!(Quat::IDENTITY.mul(q), q);
            assert_eq!(q.mul(Quat::IDENTITY), q);
        }
        // zero annihilates exactly
        assert_eq!(Quat::I.mul(Quat::ZERO), Quat::ZERO);
    }

    #[test]
    fn mul_anchors() {
        let h = Fix::ONE.div(Fix::from_i32(2));
        // (0.5 + 0.5i)^2 = 0.5i exactly (dyadic raws, no rounding)
        let q = Quat::new(h, h, Fix::ZERO, Fix::ZERO);
        assert_eq!(q.mul(q), Quat::new(Fix::ZERO, h, Fix::ZERO, Fix::ZERO));
        // the half-grid ties: (2^-16)*(2^-15) = 2^-31 lands exactly on
        // the .5 raw — toward +infinity for the positive product, to
        // zero for the negative one
        assert_eq!(Quat::from_raws(1 << 16, 0, 0, 0).mul(Quat::from_raws(1 << 15, 0, 0, 0)),
            Quat::from_raws(1, 0, 0, 0));
        assert_eq!(Quat::from_raws(-(1 << 16), 0, 0, 0).mul(Quat::from_raws(1 << 15, 0, 0, 0)),
            Quat::from_raws(0, 0, 0, 0));
        // rail corners: the all-MAX square has w-comp -3*MAX^2 (MIN) and
        // x-comp 2*MAX^2 (MAX), both folding in the true direction
        let mx = Quat::from_raws(i64::MAX, i64::MAX, i64::MAX, i64::MAX);
        let p = mx.mul(mx);
        assert_eq!(p.w(), Fix::MIN);
        assert_eq!(p.x(), Fix::MAX);
        assert_eq!(p.y(), Fix::MAX);
        assert_eq!(p.z(), Fix::MAX);
    }

    #[test]
    fn norm_and_norm_squared() {
        // the 3-4-5 triangle, exact
        let q = Quat::from_raws(3 << 32, 4 << 32, 0, 0);
        assert_eq!(q.norm_squared(), Fix::from_i32(25));
        assert_eq!(q.norm(), Fix::from_i32(5));
        // the exact unit quaternion (1+i+j+k)/2
        let h = Fix::ONE.div(Fix::from_i32(2));
        let unit = Quat::new(h, h, h, h);
        assert_eq!(unit.norm_squared(), Fix::ONE);
        assert_eq!(unit.norm(), Fix::ONE);
        // rails: the MIN corner squares past the type
        let m = Quat::new(Fix::MIN, Fix::ZERO, Fix::ZERO, Fix::ZERO);
        assert_eq!(m.norm_squared(), Fix::MAX);
        assert_eq!(m.norm(), Fix::MAX);
        assert_eq!(Quat::ZERO.norm(), Fix::ZERO);
        assert_eq!(Quat::ZERO.norm_squared(), Fix::ZERO);
    }

    #[test]
    fn dot_orthogonality() {
        assert_eq!(Quat::I.dot(Quat::J), Fix::ZERO);
        assert_eq!(Quat::I.dot(Quat::IDENTITY), Fix::ZERO);
        // q . q == |q|^2 within the two roundings (exact for integer grids)
        let q = Quat::from_raws(3 << 32, 4 << 32, 0, 0);
        assert_eq!(q.dot(q), q.norm_squared());
    }

    #[test]
    fn inverse_anchors() {
        let h = Fix::ONE.div(Fix::from_i32(2));
        // inverse(0.5 + 0.5i) = 1 - i, exact
        let q = Quat::new(h, h, Fix::ZERO, Fix::ZERO);
        assert_eq!(q.inverse(), Quat::new(Fix::ONE, Fix::from_i32(-1), Fix::ZERO, Fix::ZERO));
        assert_eq!(Quat::IDENTITY.inverse(), Quat::IDENTITY);
        assert_eq!(Quat::ZERO.inverse(), Quat::ZERO);
        assert_eq!(Quat::I.inverse(), Quat::I.neg());
        assert_eq!(Quat::J.inverse(), Quat::J.neg());
        assert_eq!(Quat::K.inverse(), Quat::K.neg());
    }

    #[test]
    fn inverse_unit_equals_conjugate() {
        // unit quaternions: inverse == conjugate within the norm rounding
        let draws = [
            (604112973i64, -291700341, 871442484, 1140943200),
            (-990416384, 441768641, -821495748, 703313274),
            (1443888026, -1122579834, -559341466, 2016657402),
        ];
        for &(w, x, y, z) in &draws {
            let q = Quat::from_raws(w, x, y, z).normalize();
            let inv = q.inverse();
            let cj = q.conjugate();
            for (a, b) in [(inv.w(), cj.w()), (inv.x(), cj.x()), (inv.y(), cj.y()), (inv.z(), cj.z())] {
                assert!((a.raw() - b.raw()).abs() <= 2, "inverse != conj at {:?}", (w, x, y, z));
            }
            // and q * inverse(q) is the identity within the composition's raws
            let p = q.mul(inv);
            assert!((p.w().raw() - (1i64 << 32)).abs() <= 4, "q*q^-1 off");
            assert!(p.x().raw().abs() <= 4 && p.y().raw().abs() <= 4 && p.z().raw().abs() <= 4);
        }
    }

    #[test]
    fn inverse_rails() {
        // a tiny quaternion rails its inverse in the direction of the
        // true value: inverse of (2^-32 + 0i + 0j + 0k) is 2^32, past
        // the type
        let tiny = Quat::from_raws(1, 0, 0, 0);
        assert_eq!(tiny.inverse().w(), Fix::MAX);
        let tiny_neg = Quat::from_raws(-1, 0, 0, 0);
        assert_eq!(tiny_neg.inverse().w(), Fix::MIN);
        // the pure-real -1 is its own inverse, exactly on the grid
        let m = Quat::from_raws(-(1i64 << 32), 0, 0, 0);
        assert_eq!(m.inverse(), m);
    }

    #[test]
    fn rotate_anchors() {
        let v = (Fix::from_i32(3), Fix::from_i32(-4), Fix::from_i32(5));
        assert_eq!(Quat::IDENTITY.rotate(v.0, v.1, v.2), v);
        // 90 degrees about z takes x to y and y to -x
        let z90 = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(6_746_518_852)); // pi/2
        let (x, y, z) = z90.rotate(Fix::ONE, Fix::ZERO, Fix::ZERO);
        assert!(x.raw().abs() <= 4, "x after z90: {}", x.raw());
        assert!((y.raw() - (1i64 << 32)).abs() <= 4, "y after z90: {}", y.raw());
        assert!(z.raw().abs() <= 4);
        let (x, y, _) = z90.rotate(Fix::ZERO, Fix::ONE, Fix::ZERO);
        assert!((x.raw() + (1i64 << 32)).abs() <= 4);
        assert!(y.raw().abs() <= 4);
        // 180 degrees about z: (3, 4, 0) -> (-3, -4, 0)
        let z180 = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(PI));
        let (x, y, _) = z180.rotate(Fix::from_i32(3), Fix::from_i32(4), Fix::ZERO);
        assert!((x.raw() + (3i64 << 32)).abs() <= 8 && (y.raw() + (4i64 << 32)).abs() <= 8);
        // rotations preserve the norm within the composition raws
        let v = Quat::from_raws(0, 3 << 32, 4 << 32, 0);
        let r = z90.mul(v).mul(z90.conjugate());
        assert!((r.norm_squared().raw() - (25i64 << 32)).abs() <= 8);
    }

    #[test]
    fn from_axis_angle_anchors() {
        assert_eq!(
            Quat::from_axis_angle(Fix::ONE, Fix::from_i32(2), Fix::from_i32(3), Fix::ZERO),
            Quat::IDENTITY
        );
        assert_eq!(Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ZERO, Fix::ONE), Quat::ZERO);
        // the half-angle form is unit within its rounding
        let q = Quat::from_axis_angle(Fix::ONE, Fix::ZERO, Fix::ZERO, Fix::from_raw(6_746_518_852)); // pi/2
        assert!((q.norm().raw() - (1i64 << 32)) <= 4, "norm of z90: {}", q.norm().raw());
        // sin/cos of the half angle: w = cos(45 deg)
        assert_near(q.w(), 3_037_000_500, 4, "cos(pi/4)");
        // the squared rotation is the double angle: a pi/2 rotation
        // about x squared is a pi rotation about x
        let p = q.mul(q);
        assert!(p.w().raw().abs() <= 4, "x90^2 w: {}", p.w().raw());
        assert_near(p.x(), 1 << 32, 8, "x90^2 x");
        assert!(p.y().raw().abs() <= 8 && p.z().raw().abs() <= 8);
    }

    #[test]
    fn slerp_endpoints_and_degeneracies() {
        assert_eq!(slerp(Quat::I, Quat::K, Fix::ZERO), Quat::I);
        assert_eq!(slerp(Quat::I, Quat::K, Fix::ONE), Quat::K);
        assert_eq!(slerp(Quat::I, Quat::K, Fix::ZERO.neg()), Quat::I);
        assert_eq!(slerp(Quat::ZERO, Quat::I, Fix::ONE.div(Fix::from_i32(2))), Quat::ZERO);
        assert_eq!(slerp(Quat::I, Quat::ZERO, Fix::ONE.div(Fix::from_i32(2))), Quat::ZERO);
        // the antipodal pair is the SAME rotation under the double
        // cover: the shortest-path flip makes slerp(q, -q, t) == q
        let h = Fix::ONE.div(Fix::from_i32(2));
        let n = slerp(Quat::I, Quat::I.neg(), h);
        assert!((n.x().raw() - (1i64 << 32)).abs() <= 4, "slerp(i,-i,.5): {}", n.x().raw());
        // slerp of a unit quaternion with itself stays there (nlerp band)
        let n = slerp(Quat::I, Quat::I, h);
        assert!((n.x().raw() - (1i64 << 32)).abs() <= 4, "slerp(i,i,.5): {}", n.x().raw());
    }

    #[test]
    fn slerp_ik_midpoint() {
        // halfway i -> k the arc midpoint is (i + k) * sin(pi/4): real
        // part 0, the mpmath-60 anchors on the vector components
        let h = Fix::ONE.div(Fix::from_i32(2));
        let m = slerp(Quat::I, Quat::K, h);
        assert!(m.w().raw().abs() <= 32, "slerp(i,k,.5).w: {}", m.w().raw());
        assert_near(m.x(), 3_037_000_500, 32, "slerp(i,k,.5).x"); // sin(pi/4)
        assert!(m.y().raw().abs() <= 32);
        assert_near(m.z(), 3_037_000_500, 32, "slerp(i,k,.5).z");
        // the result is unit within the composition floor
        assert!((m.norm().raw() - (1i64 << 32)).abs() <= 32, "slerp norm drift");
    }

    #[test]
    fn slerp_threshold_continuity() {
        // a pair sitting just BELOW the 2^-15 nlerp band: identity and a
        // z-rotation by ~0.01562 rad, whose dot = cos(angle/2) lands one
        // step under the threshold, so the slerp path runs — and its
        // result must agree with the nlerp fallback for the SAME pair
        // within the handover raws (the chord midpoint equals the arc
        // midpoint in real arithmetic; only the roundings differ)
        let a = Quat::IDENTITY;
        let b = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(67_150_000));
        let h = Fix::ONE.div(Fix::from_i32(2));
        let d = a.dot(b);
        assert!(d.raw() < Fix::ONE.raw() - (1i64 << 17), "pair must sit below the band");
        let s = slerp(a, b, h);
        let n = nlerp(a, b, h);
        // the measured handover sits at ~67 raws: near the threshold the
        // slerp coefficients come from sines of SMALL angles, where the
        // house sin's 1-2 absolute raws are a ~2^-24 relative error on
        // the ~1-scale real part — pinned at 128
        for (p, q) in [(s.w(), n.w()), (s.x(), n.x()), (s.y(), n.y()), (s.z(), n.z())] {
            assert!((p.raw() - q.raw()).abs() <= 128, "threshold handover: {} vs {}", p.raw(), q.raw());
        }
        // deep inside the band slerp IS nlerp, exactly
        assert_eq!(slerp(a, a, h), nlerp(a, a, h));
    }

    #[test]
    fn nlerp_basics() {
        let h = Fix::ONE.div(Fix::from_i32(2));
        assert_eq!(nlerp(Quat::I, Quat::I.neg(), h), Quat::ZERO);
        let n = nlerp(Quat::I, Quat::I, h);
        assert!((n.x().raw() - (1i64 << 32)).abs() <= 4);
        // a non-unit input comes out normalized within the documented raws
        let q = Quat::from_raws(3 << 32, 0, 0, 0);
        let n = nlerp(q, q, h);
        assert!((n.w().raw() - (1i64 << 32)).abs() <= 4, "nlerp unit: {}", n.w().raw());
    }

    #[test]
    fn quat_exp_anchors() {
        assert_eq!(Quat::ZERO.exp(), Quat::IDENTITY);
        assert_eq!(Quat::IDENTITY.exp(), Quat::new(exp(Fix::ONE), Fix::ZERO, Fix::ZERO, Fix::ZERO));
        // exp(i * pi/2) = i within the trig roundings
        let e = Quat::I.scale(HALF_PI).exp();
        assert!(e.w().raw().abs() <= 4, "exp(i pi/2) w: {}", e.w().raw());
        assert!((e.x().raw() - (1i64 << 32)).abs() <= 4, "exp(i pi/2) x: {}", e.x().raw());
        assert!(e.y().raw().abs() <= 4 && e.z().raw().abs() <= 4);
        // exp of a pure-real quaternion is e^w exactly in structure
        let e = Quat::from_raws(1 << 32, 0, 0, 0).exp();
        assert_near(e.w(), 11_674_931_555, 2, "exp(1)"); // e ~ 2.718281828
        assert!(e.x().raw().abs() <= 2 && e.y().raw().abs() <= 2 && e.z().raw().abs() <= 2);
    }

    #[test]
    fn add_sub_neg_scale() {
        let a = Quat::from_raws(1, 2, 3, 4);
        let b = Quat::from_raws(10, 20, -30, 40);
        assert_eq!(a.add(b), Quat::from_raws(11, 22, -27, 44));
        assert_eq!(b.sub(a), Quat::from_raws(9, 18, -33, 36));
        assert_eq!(a.add(a).sub(a), a);
        assert_eq!(a.neg(), Quat::from_raws(-1, -2, -3, -4));
        let s = Fix::from_raw(1 << 31); // 0.5
        // even raws halve exactly; odd raws sit on the half-grid tie and
        // round up (the house rule)
        assert_eq!(Quat::from_raws(2, 4, -6, 8).scale(s), Quat::from_raws(1, 2, -3, 4));
        assert_eq!(a.scale(s), Quat::from_raws(1, 1, 2, 2));
        // the MIN vector component folds on its own rail
        let m = Quat::new(Fix::ZERO, Fix::MIN, Fix::ZERO, Fix::ZERO);
        assert_eq!(m.neg(), Quat::new(Fix::ZERO, Fix::MAX, Fix::ZERO, Fix::ZERO));
    }

    #[test]
    fn float_boundary() {
        // NaN decodes to the per-component zero
        let q = Quat::from_f64(f64::NAN, 1.5, f64::NAN, -2.0);
        assert_eq!(q, Quat::from_raws(0, 3i64 << 31, 0, -(2i64 << 32)));
        // exact round trips for grid values
        let g = Quat::from_raws(1 << 32, -(3 << 32), 12345, -1);
        let (w, x, y, z) = g.to_f64();
        assert_eq!(Quat::from_f64(w, x, y, z), g);
        let g32 = Quat::from_f32(1.0f32, -3.0f32, 0.0f32, 0.5f32);
        assert_eq!(g32.w().raw(), 1i64 << 32);
        assert_eq!(g32.z().raw(), 1i64 << 31);
    }

    // ==== quat golden section (generated by codegen/gen_quat.py) -- DO NOT EDIT ====
    static QUAT_MUL_GOLDEN: &[[i64; 12]] = &[
        [0, 4294967296, 0, 0, 0, 4294967296, 0, 0, -4294967296, 0, 0, 0],
        [0, 4294967296, 0, 0, 0, 0, 4294967296, 0, 0, 0, 0, 4294967296],
        [0, 4294967296, 0, 0, 0, 0, 0, 4294967296, 0, 0, -4294967296, 0],
        [0, 4294967296, 0, 0, 4294967296, 0, 0, 0, 0, 4294967296, 0, 0],
        [0, 0, 4294967296, 0, 0, 4294967296, 0, 0, 0, 0, 0, -4294967296],
        [0, 0, 4294967296, 0, 0, 0, 4294967296, 0, -4294967296, 0, 0, 0],
        [0, 0, 4294967296, 0, 0, 0, 0, 4294967296, 0, 4294967296, 0, 0],
        [0, 0, 4294967296, 0, 4294967296, 0, 0, 0, 0, 0, 4294967296, 0],
        [0, 0, 0, 4294967296, 0, 4294967296, 0, 0, 0, 0, 4294967296, 0],
        [0, 0, 0, 4294967296, 0, 0, 4294967296, 0, 0, -4294967296, 0, 0],
        [0, 0, 0, 4294967296, 0, 0, 0, 4294967296, -4294967296, 0, 0, 0],
        [0, 0, 0, 4294967296, 4294967296, 0, 0, 0, 0, 0, 0, 4294967296],
        [4294967296, 0, 0, 0, 0, 4294967296, 0, 0, 0, 4294967296, 0, 0],
        [4294967296, 0, 0, 0, 0, 0, 4294967296, 0, 0, 0, 4294967296, 0],
        [4294967296, 0, 0, 0, 0, 0, 0, 4294967296, 0, 0, 0, 4294967296],
        [4294967296, 0, 0, 0, 4294967296, 0, 0, 0, 4294967296, 0, 0, 0],
        [2147483648, 2147483648, 0, 0, 2147483648, 2147483648, 0, 0, 0, 2147483648, 0, 0],
        [65536, 0, 0, 0, 32768, 0, 0, 0, 1, 0, 0, 0],
        [-65536, 0, 0, 0, 32768, 0, 0, 0, 0, 0, 0, 0],
        [0, 65536, 0, 0, 0, 0, 32768, 0, 0, 0, 0, 1],
        [65536, 65536, 0, 0, 0, 32768, 0, 0, 0, 1, 0, 0],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808, -9223372036854775808, 9223372036854775807, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [-9223372036854775808, 0, 0, 0, -9223372036854775808, 0, 0, 0, 9223372036854775807, 0, 0, 0],
        [9223372036854775807, 0, 0, 0, 9223372036854775807, 0, 0, 0, 9223372036854775807, 0, 0, 0],
        [-9223372036854775808, -9223372036854775808, 0, 0, 0, 0, -9223372036854775808, -9223372036854775808, 0, 0, 0, 9223372036854775807],
        [-1423224160, -1453765074, 1126860119, 1091996132, 514681506, 1229241182, -1088105500, -1641021703, 948238370, -735443705, 252681476, 720433625],
        [-1797558268, -541237075, -2112604299, 1067370447, 378590407, -1058945224, -796225803, -642026605, -523987357, 909162833, -197050368, -57744063],
        [-906434455, 85308391, 943273636, 622571409, 771530318, -226924238, -1922170762, 945574690, 126767465, 549511563, 523436819, -76064469],
        [1835018951, -629842840, -1306366974, 1490454736, 1763795028, 2129620945, 1885911605, 848618776, 1345013401, -261350605, 1132749032, 1345837195],
        [1440369140, 1232445866, -2143626601, 656135529, -849015445, 971347193, -643569768, 143520937, -906589194, 108812618, 315124094, 218556894],
        [-2058699378, -2020079625, 920736175, -2093980278, 2090456793, -1812553934, -836072474, -1857317873, -2580813643, -920194328, 859029422, 652880594],
        [1195206474, 1839180571, 219490153, -1834914885, -259081205, -1214446664, -575185381, -330578278, 336113316, -711527310, 487097619, -165549114],
        [1106435073, 39840461, 1738455693, -1621793816, -24612692, 903703239, -1493127754, -1026460862, 202048632, -746709693, -726329778, -634773291],
        [-1462820905, 1350710462, -1763812771, -780876344, 2023825619, -2068264567, 188214573, 88343498, 54503973, 1338835340, -546975364, -1188227052],
        [-100664916, 1545418244, -1344735727, -1658927438, -1694282480, 1585082633, 58639817, 1402275856, 29352525, -1063185862, -587706583, 1138931141],
        [979497821, 1544046420, -54210854, 1836989514, 352510154, -1096987991, 284684742, -894791503, 861063348, -233915816, -87036195, 35206072],
        [-993713568, -1449178986, 1848468788, 1257563905, -1391419034, 1463670563, 1227258861, -2097330855, 901699643, -1131152069, -1161891727, -966181823],
        [-1098615810, -631000476, -1743555159, 900043831, -1428166312, 34020601, 1331468577, 662038355, 772089342, -346657451, 343583725, -650430702],
        [-1690239559, -1655075762, -818069026, 667679667, -417761578, 453241292, 1507295853, -216590616, 659830641, -210447241, -526613359, -474217128],
        [-656925701, 2035879751, -997566136, -1353298907, -1077827939, 621741036, 1916445219, -46513077, 300607096, 8651369, -216640509, 1399558695],
        [2063263917, -1242797213, -954699610, -118152472, 274708934, 1272196257, -766989684, 57189708, 331176293, 497849755, -447967224, 524641442],
        [-364480022, 1435769084, -1795972307, -1763231623, -1107903339, -1209007753, 126168038, -550237286, 325046272, 14118900, 1132849691, 38148003],
        [-849249891, 1788912093, -180762150, 997066570, 1289236595, -1404259291, -1779002128, -1431902903, 587510563, 1287906287, 567915991, -217654103],
        [574887035, 912745725, 773554874, -2061279005, -849826344, -816816703, -1046984964, 263333555, 374786569, -744983057, 42851351, 367718222],
        [-1005733310, 2132246839, -304665147, -562233034, 690405785, -1691965125, 1526168017, -616909681, 705813616, 982497398, 121402976, 691730949],
        [385875372, 1565701148, -604994146, -654064126, -1331751534, 1169960763, -186856539, 662356126, -471603768, -502123404, -248822050, 359000576],
        [602506758, -1021014522, -735200009, -1894687660, -801491119, -2064019593, 1601942630, 143124675, -265746611, 583171842, 1306469171, -360483535],
        [-1480652788, 905529587, -1526487428, -960382610, -1059832481, -1545896494, 118448277, 2144201679, 1212852714, -426106843, 229443944, -1026668272],
        [-1602644171, 345513853, 1067837199, -1208885179, 1502153746, -1162944985, 838184663, -400067050, -787965076, 691242625, 420221954, 83044649],
        [-261516535, 1492384478, 1399310811, -1197543228, 211507601, 1871662326, -1818089383, 389110532, 37601281, -420625797, -477459690, -1324194957],
        [1453053683, -34581371, 712425668, 1857353130, 1369994946, -111440306, 1727771434, -226634979, 274007887, -833498153, 761761996, 520352237],
        [-1180902753, 2009395695, -1070025187, 322788836, -220668517, -1970282119, 981146640, 1095163282, 1144597680, 91908903, -875238179, -349537080],
        [1589394221, 718479691, 572875647, 1838665231, -581722378, -1571713899, -16261949, -137849018, 108832634, -690365855, -733396786, -93126764],
        [2130422502, 334418553, 2058614383, -612873670, -2025440666, 929173283, 199809825, -543638328, -1250368113, 71130514, -961959603, -410440714],
        [-2420729, 516775236, -1009124207, -94519473, 1219988133, 1751676754, -504970081, 11868770, -329835371, 131901529, -326335014, 323951714],
        [-1948271466, -1932127520, 670005578, 1190315683, 1336992760, -1822003414, 878814921, -1119924843, -1252841804, -193227622, -1198838995, 767440308],
        [686823118, -785639388, 521828272, -779806249, 1401860803, 2080003587, 1103197937, 1451664241, 734184898, 452864350, 234627458, -476898552],
        [539561055, 1699308439, 1734853876, 563909103, -261095725, -800606427, 1592975705, 1935492289, -613606913, 368767553, -776239417, 1162517403],
        [-1846126931, 2132772660, -1935274575, 74087940, 1364400156, 864023468, 244200463, -802668498, -891638570, 663602255, -306263295, 879135972],
        [1193646439, 1436786816, 153531795, -1211139051, 1607007412, 646378453, 501470034, 1619366824, 669103451, 916525870, -527183161, 141539588],
        [-1799513364, -1705818631, 727165199, 742787979, 1385317629, -955723580, -1594113294, 1550925391, -958334119, 388502119, 1353137285, 384711520],
        [612500672, 837717342, -1619960212, -623557202, 1524416658, 1772734082, 893180515, 2015945789, 501198358, -80552822, -1098172394, 909017085],
        [1034555349, 584491281, 1712146285, -1925155011, -1487782243, 798725129, -364684994, -496946144, -544438430, -371641953, -971322099, 179140756],
        [-1938744575, -27648564, 244234025, 1727104110, 484275034, -2115915895, 404671511, -1812999902, 473814411, 686180978, -1017659003, 1130841485],
        [1858130713, -1874174441, -1450333730, -943607035, -2016985978, -1754857171, -459369887, -2081022439, -2250689805, 722739366, -40179583, -849310028],
        [1998496126, -1964143133, 1119115956, -1381774321, 376419331, 2010042548, -2007819932, 1352811921, 2052762531, 469693957, -864191076, 902832919],
        [738150506, -481407790, -1542494246, 668754641, -312652760, -1072426058, -1415526237, 539182395, -766264474, -122502531, -237540720, -182505672],
        [1183585545, 2011798082, -2013528442, -1615317622, 234776305, 1871548973, -1177031802, 1002565704, -986695698, -286967014, -1607917340, 514055309],
        [-2035898249, 810143461, 1817999397, -899473413, -162007397, -583973654, -1761164389, 1054490621, 1153260257, 323775335, 689644888, -550934655],
        [1278349308, -1503201793, 1324631824, -701564190, 1543958476, -1061412383, -595523179, -1763321381, -16305812, -1497400526, -144841395, -241248522],
        [439537628, -646645976, 1054539918, -1210901787, -1179967588, -657450200, -179634546, 1839737374, 343051598, 511436699, 154247351, 709417765],
        [393473284, 1950512967, -1530487059, -317359872, -330600310, -1744302214, -970675105, 475001228, 451072664, -550926912, -57946833, -994449197],
        [1175116009, -1147276407, -633707798, -745074959, -1830784390, 1910843970, 184384707, -171957644, 6893382, 1069211961, -56845410, 503235013],
        [-1324690753, 1247369278, -2132700896, 771858206, 999862010, -1759412869, 3663239, 1565511163, -76929676, 55013353, -1268472302, -1175747824],
        [-414711571, -544256133, 1585918045, 235564986, -2065337730, 1363650290, 2063300144, -1908812210, -284957029, -687946991, -1128945805, -693955483],
        [-207340073, -2138063229, 1267629994, 392933749, 17869490, 1579910709, 742425373, -1813031741, 732374522, -688192039, -788564535, -746724879],
        [1985644191, -967222499, -1948791888, 597624522, 1306894292, -752837581, -286951904, -1970841485, 578695738, 291812294, -1274236897, -1006278978],
        [178915644, 1007552794, 705164525, -474879344, -1981124157, -1039578023, -61518966, -106936679, 159622778, -532415227, -187802757, 370841527],
        [1309967285, -1028792647, 193125479, -197991044, 587570075, 1483278253, -1783509791, -1888906562, 527626354, 144504770, -1038385955, -242687873],
        [-384699212, 910830385, -1542512390, -1865229978, -1594326695, -2118100881, 1863779710, -970100537, 840055187, 1009423385, 1531237830, 413826945],
        [-1812429979, 1355483184, -2139537221, -1741814085, -802682130, 94137148, 1137020026, -759930724, 567231901, 546625454, 121701280, 1051944150],
        [1742785692, -435374558, -792435468, -1048800944, -2147459748, 1279251718, -290136427, -1605919439, -1187392671, 962219921, -196690489, 138191237],
        [36559460, 485212842, -902179737, -675246563, 877952086, 550585922, 1890732964, 1834199538, 630799680, 15845529, -462100103, 206837103],
        [1504325320, -870163568, -741757906, -303733645, 1320908271, 1992993646, -1621408593, 295766497, 607326583, 264691438, -877048389, 682876964],
        [-2066109768, 61303360, -1922102527, -589175117, 658256483, 1632790444, 562551272, 787256055, 19787627, -1051210936, -800422875, 269732242],
        [322286143, 858691449, 152523905, -1600466777, 155389815, -532864300, 1389678714, -1233566549, -390828471, 465121900, 554988978, 146292646],
        [-1239239330, 1940307038, 331480149, -979442647, -1230028728, -1438486686, -834128843, -1595204292, 705358539, -453964816, 1194434353, 474961989],
        [-1441624054, 809091203, 110678960, -1941718634, 477665295, -2137697365, 1060789677, 446415360, 416856324, 1298588375, 538589351, -110869531],
        [-1037496221, -1523847692, 982812035, 380242311, 1697422122, -44332087, -2026063741, 1861083657, -126903716, 13707244, 1534221569, 429699922],
        [-2069723088, 1087546570, -1802560881, 856153249, -1968281763, -880009393, 673642440, 431538582, 1368035506, -389720791, 216754431, -799067592],
        [1800811627, -486351315, 345481574, -834940212, 2105974318, -1078492025, -1591208615, 421434849, 970797423, -966100590, -240385975, 34237201],
        [1778869376, 760782468, 1060870319, 1352152921, -2047588475, -2131080336, -770400022, -303630743, -184693877, -1077795672, -1441970561, -380463694],
        [724105830, -1479494301, 116292307, 150421163, -1767847901, -1677321164, -2078438711, 1646572892, -877228810, 443562816, 110174043, 977066594],
        [1666793496, 610958485, 502614934, -1460455299, -402529615, 1261205632, -1256033654, -1330916394, -641197119, -150659820, -774084103, -705889306],
        [-1405936111, -2042222242, 1928425566, 59807587, 1278539556, 809661163, 841431218, 1483920388, -431999580, -218415573, 1015488276, -1231579047],
        [1656004842, 2130135146, 1830757117, -677771046, -1025888490, -502872001, -496410458, 1667152067, 328538799, -70394417, -1376177628, 772845126],
        [-794738978, 1640569113, 379204813, -1075067351, -1620739703, 1568894348, 1845183854, -1370428584, -805319338, -568519622, -353766631, 1225563861],
        [597966791, 782754780, -1329560711, -958654657, 154781278, -1834538600, 987039428, 56315392, 674012997, -24326649, 488719326, -414724386],
        [-1727299431, 909947047, 1092224963, -166434923, -1690882465, -627318990, 1199035392, -1254873715, 459378628, -378603303, -622039840, 983755272],
        [-2044541448, -2072552390, 249359380, 1155050566, -1172682154, 1674444085, -413834268, -604346325, 1552797477, -155001192, 287594783, 74798890],
        [-1971574433, -1626062686, -370686774, 601582616, -1840145872, -782920254, -913681327, 1625361130, 241777990, 1043764181, 1083932899, -725508501],
        [-1462979857, 535858950, -853420247, 1416763096, -1195208062, 850411221, 1050143407, -155090748, 560843700, -754381591, 179655409, -41431081],
        [-1928850170, -1832847196, -320060931, -1691658007, 20973509, 1137819534, 898836745, -272799767, 435671117, -145586141, -969794584, -184529684],
        [-288202364, 488904270, -84113532, 1210484273, 132311602, -220406157, 759652252, -41347161, 42741214, -183437943, -110977831, 122221083],
        [-1786961539, 1128929106, -1315382196, -170503727, 563307593, 468781057, -1896867016, -1607738691, -1002349919, 370109587, 1020673129, 291531680],
        [-931264133, -1390902656, -556001386, 1700752547, -629813919, -1737146737, -24963792, 1946949336, -1200204213, 338466607, 29566130, -888345647],
        [1309871596, -1125485107, -209609220, 368823802, -1794156447, -410037353, 1711339686, -337422294, -542133011, 214610270, 485850423, -725440313],
        [-1131422302, 736673414, -1902067107, 1729106450, -2008619684, -469455999, -1258832660, 1882120140, -705555410, -547572707, 709331015, -1728272838],
        [-183919385, 534739226, -526333642, 1417124158, 808374176, 794784469, -1148311785, 1895372137, -899669454, 213225224, -23632144, 139988341],
        [-1518437736, 1352541252, 1061963387, -846032178, -1642176855, -667256197, 1084125355, -1239590838, 278465372, -374186807, -267520218, 1268112539],
        [900117221, 608862125, 317826805, 69290656, -578789032, -622603581, -2095218263, -1845415622, 151779584, -315290510, -230370472, -647039616],
        [-2116860333, 572056902, -1182240682, -418411715, -1336906650, 47480437, 1149611567, -1456827926, 827118484, 311535797, -9196716, 1014455964],
        [857876298, 1616966851, 250605123, -1252485720, -989485147, -1254531608, -649143566, 290474989, 397249741, -795453354, 69090065, 175381090],
        [-63593811, -1511630292, 745858912, 388324302, 936887984, 1808097144, 793448597, -1864707060, 653300550, -752074597, -341863321, -480931742],
        [1508634901, 360425027, -580464041, -602051837, 1442783010, -1248957124, 1514559521, 147138047, 836914470, -125209383, 499733350, -192258067],
        [-1564981981, -1557843809, 253793836, -2001605477, 2055780779, 1760230788, -1876649848, -398501077, -185439134, -2285177949, -159587323, -236188862],
        [342809227, -565615220, -440094574, -375487831, 1574673921, -1095398608, 1385687471, -1611839135, -17498112, -8498748, -167254102, -561044815],
        [-881225162, 1037335119, -299270225, -1323846602, -1329664093, 2037154524, 26108307, 1901111386, 368597641, -863541319, -999785989, 168035472],
        [-1730017107, 1791266070, -424274250, 281436448, -354573509, -1853605464, -721921805, -437393151, 873236999, 689267979, 386775670, -331244287],
        [160295294, -1115730769, 532695487, -1612638445, 2077072392, -566019835, -607669599, 534802954, 206652526, -722531260, 586389091, -531861678],
        [1039874135, -1492198812, -710706208, 492378416, -215230621, 1539933020, -6194026, -13775226, 483462112, 450607235, 205868654, 228961758],
        [-1012787634, -2120142980, -888680777, -1781078363, 89379641, -316645155, -544158098, 768285277, 28623697, -354077642, 620384490, -15135264],
        [-1538205631, -1109403848, 245160964, 1328351393, 197478825, 440372712, -1591965860, 2023877935, -492051488, 399164478, 1240394223, -277685074],
        [1905667218, 439404712, -1430560712, -1837811213, -36042858, 212986517, -1678466598, 1870319792, 203464493, -1250362658, -1015209969, 744501849],
        [-986702614, -684838788, -1646059002, 1876098870, -628607634, 701092501, 1715567618, -2139104971, 1848089060, 9602776, -188046369, 211988289],
        [2025771882, -1322284110, -564526304, 379339209, -79319735, -677756312, -71410083, 243012268, -276921094, -320885942, -8300586, 40515206],
        [674437051, -1625584063, -1246480809, -1082725963, -953619882, -649742578, 1166301341, -746859488, -245459303, 769670488, 341021455, -506875392],
        [1152996102, -1685082153, -1794375790, 1251310927, -959713058, -954938406, -1536073392, -767002175, -1050585365, 888144281, -590548686, -281808538],
        [-128823065, 1793691684, 889072411, 1447772630, -251028455, -2117408051, -2117140076, 638258955, 1114921750, 804452977, -968764350, -549625156],
        [-1351062355, -1689771405, 1043911293, 1268172513, 414191105, -1356280142, 479336809, 781858572, -1011257542, 312188637, -142974333, 17414013],
        [-1302209312, -1612010637, 2128223454, 2102133162, 353031448, -58418555, 685112399, 835527324, -877388321, -36094782, 252212727, -308731823],
        [-380215233, -1569583082, 1811765077, -2107248221, 715956319, -1480176864, 378025985, 1110681013, -218835602, 523384782, 1400667152, 36646156],
        [-1598437167, 818212740, 765484124, 944169392, -1690729142, -443261803, 97811112, -84256578, 714763622, -193644621, -419129071, -242683033],
        [593799050, -2013338261, -1111409340, -2117556697, -1905381119, -416272936, -1116612390, -1387490319, -1431585891, 644143180, -106494596, 1163298947],
        [-1248046684, 515265524, -1883999709, 1566143707, -655986241, 1144684285, -1086376268, -1088422224, -26361516, 462257766, 1151415688, 448861543],
        [-1204833402, -1394948283, -591671750, 639930877, -1559083890, -817659597, -1952524016, -228232400, -63180189, 1058099805, 566550072, 353241348],
        [468597709, -1847182580, -675658148, -2103664518, 931746647, -1427466756, -543533711, -1597500152, -1380225818, -571380932, -193762629, -621457774],
        [-809504532, -1072028722, -226442854, -1027197302, 512545172, -1566155050, -738323235, 1770477030, -103011175, -102671106, 928613889, -354562677],
        [686572980, 1686749435, 1515247856, -1002990224, -115857517, 150389861, -1066722521, 1780549885, 714559221, 357602991, -945785266, -160301599],
        [-1762572518, 298534126, 161603111, -1696100545, 282815234, -313244761, 971752628, 1070014010, 291700705, 572217247, -338820215, -471467551],
        [-1945901694, -1753106815, -1483901466, 1196324592, -326061780, 160953391, -1367858132, 1958168666, -804597363, -235369750, 1576494505, -364063090],
        [-1270266720, -745471751, 136535945, -708684750, -719581558, 1274897264, 518822926, -1193084456, 220747121, -204483247, -593765465, 341016524],
        [-210303522, 2087646448, -494350626, 1564347442, -1928596643, -1733598770, -1456704414, 466639823, 599450997, -375681061, -564934859, -1632892679],
        [-263040972, 604620888, 1702230099, -1311790967, -1465500032, 815127672, 196158949, -922042305, -384354754, -561748755, -711997781, 208623602],
        [-1555923905, 50407113, 610277127, 2134739238, 1397941855, 1554480413, -1869050452, 269129217, -392862125, 420490215, 1645199145, 354512471],
        [-1782510756, -2079121875, 1222205066, 858333607, -691414486, -1450198206, -1879415760, 683472854, -16833961, 1506656077, 624288345, 900638292],
        [760376577, -1264328208, -1309250533, 1586513545, -1998399211, -527412820, 112527061, 291813187, -582541878, 364384116, 520182828, -880422573],
        [1974033884, -1224449941, 1023744947, -240889089, -1472175820, 1633589072, -134643545, 1757351388, -80258931, 1581854005, -3410610, 539279543],
        [1793905142, -890824408, -482330405, -1857281853, -2129571485, 735103792, -788423196, 478542716, -618606017, 354051807, -308779243, 1366851909],
        [-1452333399, 1430264383, 1469423863, 362721120, 1526278322, 813157015, 24587819, -1776759140, -645256686, -376655806, 1174217233, 459690295],
        [298188389, 1279373600, -1698850687, -1706759340, -493514149, -1862175015, -1387395193, -221775805, -116470698, -739901715, 904947618, -969128491],
        [-719790335, 1289892438, -1467056621, -1307821859, 638925426, -685207416, -85635016, -245512906, -5300866, 364504927, 78490460, -413176803],
        [-398326634, 1408792606, -1498768933, -1834932887, 844428054, 1217874509, 1454839905, 165304429, 100513128, 727896716, -1004129104, 526096256],
        [-849437652, 1172891340, 82515433, -1319019932, 560492058, -31412622, 1361851769, 1554016298, 348814115, 607366511, -673303685, -106972637],
        [386145518, -457141422, -1864714631, 635349287, 605843135, -627267779, -911417613, -1910666446, -125355941, 843485718, -641132541, -257487861],
        [-540861129, -1986914892, -1099816385, 2012938117, 894577472, 921056600, -1081139592, 751698740, -315708851, -215618990, 686493418, 1060611093],
        [-773977264, 414758492, -1576429768, 1102964052, -1517384178, 1805860242, 1429453848, -166453643, 666466301, -777951552, 779172825, 441191042],
        [1295861411, 1774996335, -1468871076, 1526985614, -1051027958, -460148877, 1423249526, 688097546, 115165256, -1314531099, 340898374, 264760526],
        [-1330647782, -1417972602, -218650620, 1667779590, 1483212979, 1018108907, -1357948121, 536629778, -400906409, -305118970, 917714274, 909844061],
        [1226802901, 754257778, -903382187, -1741533185, 297128095, 215576099, -2142046996, -1150014773, -869845583, -512917178, -559798218, -779798230],
        [-69711325, -570848700, 509941374, -1610581705, -1493710574, -1343307354, 1630734780, -383932735, -491885209, 786263237, 248885071, 509110408],
        [-803951488, -1999846895, -1504245144, -171799937, 317103377, 1824378184, 2008759561, -217656424, 1484950718, -332565134, -661391307, -268312330],
        [-1318990958, 1758971903, -1974238023, -956452658, 1127634964, -1822018026, -2067698771, 1022970642, -322742469, 90678222, 103459118, -2249595661],
        [-1718211218, -1672013721, -150566325, -178436078, 1277128748, -1110156281, -276167776, 1245283054, -901043326, -108189369, 596615550, -482644187],
        [2097828326, 1610166162, 1126297602, -818160990, 747450461, 1093089015, -1921198297, -2011500092, 75920935, -79340463, -196501136, -2131776117],
        [-781439308, -99409801, 1871872681, -81113002, -32156276, -528314120, 1506376216, -1137706163, -684386741, -370529555, -304444703, 402993713],
        [1573281417, -1750044763, 1045106043, 1330501137, -878302120, 1021443390, -1760549236, -1881796964, 1105817244, 819522261, -1308963536, -492589281],
        [1575040795, -1375375540, 82104148, 1452021514, -711758058, 1996126923, -1725630108, -1091463170, 780188842, 1522468950, -321103403, -126447503],
        [-411738913, -916990865, 1380118848, 713183238, -152738764, 314788332, 1259833072, 1826919115, -626337933, 380287673, 272470050, -570631853],
        [-907249417, -709615401, 1405071568, 377493037, -687939248, 162147191, 111672377, 611783882, 81803368, 269736381, -133313676, -261190742],
        [-1775556033, 1983990535, 2075605292, 68423972, 1781282879, -1851941365, -2008055186, 1226948546, 1069960151, 2213365874, 1094695922, -511458290],
        [1485148281, 812882248, -205138148, 1065771915, -49439221, 1036065001, -1435893751, -1824476428, 170966548, 792352212, 108247673, -865428021],
        [-1447340989, -1266404275, 1049911024, 1109228604, -556355713, 575114121, -387062535, 2016452722, -69095382, 563129268, 737529448, -849659870],
        [-1723734066, 629901261, 1033924654, 1693950326, -401233995, 1010154925, 1283041790, -1517583997, 302555555, -1335622003, 9455666, 395813570],
        [1501876694, -1908390259, -518776243, -1800473109, -41158678, 694969327, -1928811108, -77325762, 29013748, -537920908, -995193986, 931189684],
        [203365761, -1555934409, 1910976796, 1462111206, -920513820, -107362181, 1375030946, -6859945, -691942809, -142755922, -383494284, -764052378],
        [2041155352, -1421586667, 826449199, -650118762, -2027347009, 1368131079, 2083580324, -2120779006, -1232592577, 1228525327, -308944616, -1653913393],
        [-1553228941, 1626338300, -714412464, 750578207, -1523535105, -1956700839, 1101024657, 800100422, 1335214854, -194782845, -789668844, -464153541],
        [-1622226454, -1085911043, -1991379049, -708792042, -1203880413, -1373655122, 1399855090, 1272706181, 966485939, 464136814, 577927983, -1272862523],
        [-1415611754, 1804310913, 1636185332, 1024120706, -1858280158, -81798374, 392452932, 342777172, 415607822, -716697569, -1000775891, -360048882],
        [-2016542314, -268762539, 1526221487, -1525755045, -706588723, 1703211184, 330082450, 2021517995, 1039166882, 80144108, -884619278, -1324011611],
        [1171059274, 284356910, -110570175, -1606429227, -890768624, 854518694, -512956565, 1541321118, 263837735, -57522379, -538588319, 741462381],
        [1481488987, 1815525668, -242808944, -1738874968, -1104437059, -1494812618, -1057538528, -1882556631, -571052329, -1304202701, 1098624813, -733754406],
        [-1750469691, -760961799, -465029006, -2129066493, -2056960544, 1736909124, -1985375952, 1473949534, 1661769985, -1487220890, 432019825, 958752391],
        [-1391189453, 726591149, 234345083, 2064422137, -1420517553, -1925859089, -1005463794, 1393093106, 171180455, 942793117, -913184121, -1199042845],
        [-1175244941, 1302580398, -837719741, 1079265579, -365788505, 1146435589, -147583421, 1747786190, -715579944, -728453708, -130256787, -391320178],
        [-2058877624, 553444280, -1251660266, 380169160, 1377027400, -433080503, 1740020284, -542352307, -49207616, 389084797, -1203860477, 479881418],
        [346168866, 715487476, 1140840410, 706053900, -817019047, 1805518092, 1756981383, 2031673511, -1167310054, 260243876, -117048610, -157455726],
        [-1854684759, -1619850848, 1565663003, 636546576, -877824638, 2016557103, -1686505771, 2015127547, 1455747257, 444803708, 1467158453, -1099324707],
        [1060476559, 531762048, -2097901772, -771923058, -1725707094, 302912104, -1632884797, 860142564, -1106601467, -852483881, 278817469, 468326686],
        [415458108, -293897038, -818913181, -2064855497, -1445854461, -1255450956, -1146319614, 1111650681, 90104645, -785567026, 844434171, 641709059],
        [-405240260, -1950944052, 651562593, 1501476059, -1668911792, -2129925550, 1785180014, -243231330, -995818021, 298069704, -1276701280, -1048266536],
        [-458217839, 1266470031, -101080560, -379208586, -500692391, -1303732171, 1393567302, 1187333603, 575481348, 86547288, -371896457, 297776112],
        [430639816, -824755830, -690391693, 332058972, -1405764655, -947908570, 397113494, -2056147180, -100174308, 474715432, -202339095, -543474565],
        [-1727669899, 1095007542, -1977320311, 1727677847, -8012286, 1081794147, 1654427006, 1470026246, -102242879, -1779474863, -601438555, 325287889],
        [-1572619680, 402587327, -2050141420, 478684932, -398630357, -593047999, 606519737, -47143178, 496317054, 134686415, -93476885, -253397776],
        [-1482668396, -2137611013, -1635934968, 1404692569, 65233995, 2128082526, -1898032254, -1390745141, 768528388, 383387040, 634198879, 2256666041],
        [-190627342, -1133538204, -1103328492, -981983104, -507843621, -736379078, 1818092819, 2078318065, 770418415, 48499328, 766642595, -645135548],
        [383760784, 1607503032, -2063148675, 126675793, -2084586891, -1270690982, -449597361, 1078839911, 41538804, -1398724305, 519927272, -743755089],
        [-2059014688, 1984377454, -1835089899, 1277925942, -72372168, 1647527257, 799296545, -1167831199, -37513158, -562114425, 677509660, 1611551734],
        [1007899291, -254302666, 2077571704, 1759871219, -1363367600, 364995174, -1944219677, -1906261017, 1423226599, 40924339, -1079052300, -1067424641],
        [-873253282, 2127462010, 657384705, -2106808594, -887935830, -1648509001, -1764374829, -490250876, 1026676367, -1045169153, 1274308590, -86406198],
        [1453085423, 260400482, -2090922034, 593539279, 1633370774, -1704175025, 493633389, -1473120715, 1099821924, 171411877, -774360479, -1072384245],
        [-953195492, -859228984, 1820907548, 42836095, -2099805134, 1289464995, -1811253656, 1032685977, 1481585136, 589786548, -268808294, -434465235],
        [-1248623068, 562253017, 1203698073, 900354617, 1982918130, 579401944, 1892323894, 107943099, -1205285430, -275295364, 112925504, 469640145],
        [-1994105454, -742101828, -1362757767, -208206724, 1459402813, -1868574953, -1591798784, -969818765, -1552522867, 845947036, 199011459, 61682697],
        [1980179555, -1404910757, 2037428028, 604294390, -1698616923, -1231735294, 153421223, -313368030, -1214738661, -182499236, -1010855893, 150650563],
        [-314258411, -498290871, 76172925, -1971864023, 733292162, -1541717258, -1831186903, 535760282, 45929668, -803483725, 916967203, -136070600],
        [-619162402, 1321051317, -1638715864, 8803509, -1154668110, 815099735, -1804024253, 481543973, -773552791, -652691103, 554180792, -315674302],
        [-398072968, 136904641, 1693953225, -1324710439, -738369839, -782904412, 1139314217, 688622577, -143565972, 672024371, -177288461, 509010874],
        [-1486410897, 117856741, -34746494, -1169496245, -1027884611, -695818235, 858761758, -1858726668, -124347662, 461477685, -48414145, 941095032],
        [-802803686, -2056332515, 44698208, -1348541326, -916214695, 2023517409, 1593480674, -1023167040, 802231117, 550107947, -1432600854, -305058917],
        [-1742032055, -346091345, -303505952, -830245959, -629901980, -382148847, 6930581, 2136882017, 638256819, 56092823, 287764616, -772514954],
        [261568268, -911076135, 145565375, 72181013, 475416594, 980782313, 1776033279, -1835801130, 207662184, -133184749, -248663731, -513796869],
        [-1683798448, 2060867001, 1542349072, -1313696138, -350533706, 1634868370, 1979682667, 545683980, -1191049105, -7649771, -1663885617, 256113220],
        [1263009617, 1361372588, 1005237147, -1802633637, -150424880, -411925608, -1943928660, -1543298812, -106426163, -1345906127, 55214014, -910453629],
        [-1491736551, 1346965617, 862041578, -1926293957, 1083955502, -3686487, 363207633, -1391806406, -1072450266, 224774642, 529554962, 111897861],
        [439599086, 44191106, 612825129, 1876523492, 2079052835, 991254854, 151371437, -203056592, 269715982, 27739474, 747322310, 747701009],
        [-449319001, 1300864009, 9284730, -182612885, -1435034200, 1011737178, -711135191, 1151213905, -105825057, -568235018, -320404380, -276996388],
        [2125589017, 1785433931, 1919294063, 1582022621, 1939132437, -1680611227, -359573636, -834691453, 2126453264, -266186111, 416529613, 902715273],
        [1642019839, 1152429561, -1896172416, -1951474147, 4703247, 540716512, -1066905938, 476928938, -397613734, -487335830, -783619514, 132645086],
        [306076041, -1947775093, 1138830236, 1247936012, 167671382, 120740824, 550136705, 176959549, -130583147, -180359648, 198997354, -220173886],
        [2107100565, 176511290, 510189420, -1275747928, -1159140303, 1279738141, 1297841470, 877865964, -514677428, 1069980697, 82823644, 676302593],
        [-1220231033, 73927483, 796403123, 1250021096, 1384088622, -387316754, 214420670, -222738115, -361495764, 30155857, 86837006, 541620839],
        [-205766038, 1952413327, -34228122, 1835844817, -1229623133, -652224208, -416386514, -199674388, 437429403, -348145025, -158271194, -710504604],
        [-1504036285, -1207436496, 617371317, -254184300, -1668963243, -1466542940, 253100557, -1871913109, 24995734, 728659716, -767988728, 893941193],
        [452551566, -248987168, 1352287030, -1609981798, -1258841007, -1265364489, -1177913715, -1628845309, -445703941, -1014744269, -140566576, 766943209],
        [407050994, -868334693, -343205373, -1374484308, 1223003687, 1031274189, 349965100, -454569356, 206899708, -1202143, -486494118, -422815857],
        [-572460431, -1443868042, -728433434, 1785297078, -732613458, 554266756, 1418601806, 1724345600, -192185842, -709713267, 745250159, -917254870],
        [-54909390, 793372598, -1787266458, 422553286, 1722943501, 1364790019, 316563707, 1553467675, -295236696, -376773376, -873702491, 776055239],
        [142299981, -1972675432, 1321850925, -105788490, 357283507, -1342209288, -1471881691, 653091888, -135554949, -43823099, 394218465, 1101960409],
        [-1189287317, -2143614972, -2004785153, -1593354833, 177823032, -1611786104, 1721724747, -1740925720, -695873913, 1808906239, -830704728, -1195556043],
        [-297481027, 639811426, 2140104965, -828334055, 1024929333, -490705445, -1056854215, -931858810, 349001606, -481486075, 817359513, -46053854],
        [489796815, 1457516907, -1181521606, -654462385, -1077396171, 896415453, -776865175, 684913525, -536413570, -570186149, -161231140, 225245913],
        [627277008, -1908831979, -1013601048, -1735552356, -1663439963, -54656866, 84683212, 717529805, 42695813, 596192104, 745916742, 726438783],
        [1281174039, 1240927705, -788531602, 341566663, -818670640, 199378249, 2095720541, -1740024960, 221329469, -24269438, 1294043978, 57962799],
        [969439540, 2045437192, -960437182, 1822933974, 829885285, 1608333632, -588385105, 2096822962, -1600174831, 539091626, -634344789, 904958652],
        [1384801496, -1932224865, 1984794537, 583749965, -2089757199, -949552541, 19385015, 1651699298, -1334422875, 1394633852, -345460392, 678605972],
        [1735601646, -1331152868, 2143041110, -1692223248, 799878470, 1873734311, -134285784, -1408418091, 416049573, -246391529, -829922670, -1777606190],
        [2104572964, -1892040187, -938726392, 1630414942, 38264254, 1011572470, 2034891225, 376997232, 766015113, -376040988, 1538832247, -476069144],
        [-1437795326, 1257601875, -1005507750, -603166320, 190986094, -598812182, 2095388721, -1201562523, 433217725, 831950959, -310248575, 848774587],
        [270096526, -966931443, 1616840520, -444492001, 589483950, 1615503669, 1753728409, -1266809570, -390523815, -326512249, -120191597, -1143647520],
        [-292670717, 1437249717, 1487285798, -1096925530, -1730124572, 700545090, -1974641114, 421587156, 674930393, -985028163, -784555890, -490232265],
        [524595776, -1460374512, 1469986379, -624039761, -525139759, 203169945, 640411046, -1596222560, -446169579, -249897281, -673779340, -405954324],
        [-1196795806, -1828655984, -2080502164, -1736047616, 1019516879, 833572800, 2143916653, 1992358724, 1914663523, -764878307, -579916151, -1476288870],
        [756097866, -294042852, 320586198, 1842181728, -1282520601, 904883641, -809539845, 922470123, -499064761, 663182536, 213029818, -399819605],
        [-1691299605, -81467109, -140704525, -2087106975, 2068722780, -86304933, 325583339, 950262097, -343832964, 121829965, -136018473, -1388483560],
        [-70819787, -2014289274, -932700552, -3124177, -764545701, 1978962871, 1333355648, 634284710, 1230731563, 189159628, 440076574, -205476664],
        [2022925059, 617553848, -1378159198, 568469427, 1118899438, -676622718, -1456843508, 38938199, 151666631, 22522071, -1140356193, -260151912],
        [594448563, 883345025, 939219283, 1837238247, -2080038591, -711949388, 1856749447, -1312915930, 14124782, -1607699341, -232395996, -533918026],
        [1202451695, 1680774370, -684494715, -1728838118, 736003776, -1307675219, -1311864355, -1922093453, -264969809, -299815622, 793980426, -1556170330],
        [25833866, -977844467, -1808806894, 2125834878, -1128341738, 620506206, 88101517, 1978209480, -807544902, -616096757, 1233234826, -305319461],
        [-647300050, -326318037, -1374111308, 133330618, -201059977, -311655818, -241926813, 1633483896, -121486506, -452852835, 215219339, -333754895],
        [1720209819, -326382357, -1539930822, -1559139230, -380976867, -1855172426, -1255778993, 77204916, -715790144, -1197626399, 312958168, -400507929],
        [1144758543, -1563637829, -826643415, 2142662554, -1415379350, -878739398, 1333856162, 1181444705, -1029835940, -611748750, 619671048, -1045941260],
        [-853964574, -442295174, -1504837510, -1510113319, -945368817, 206050254, 1881746676, 317421887, 980103508, 606792701, -82674345, 147691852],
        [1966013376, 2030137911, 468861200, -1416053874, -507823855, -959174490, -345462876, -1177078107, -129445426, -921493078, 659048116, -429959722],
        [-1852437323, -1652684333, 1291252491, -141566431, -1134780331, -138658618, 797546321, -1300291491, 153444524, 131826669, -1180925050, 333019129],
        [-925749096, -283623386, 160465787, -1595300502, -2099550207, -101530508, 1051315128, -658015545, 162149696, 526441234, -310786285, 856045031],
        [1546212142, 544298396, 649201686, -1083990984, 1791815152, -556636764, 726324179, 1719629840, 1039829851, 469926522, 454880798, 343031175],
        [-1663701267, 1843608370, 897696136, 862995838, -668644953, 124799642, 1878761205, 1430523280, -474683130, -413864999, -1456486180, 91890460],
        [245409373, 629952421, -1515316286, -655456448, 1555743955, -198469123, -293873053, 769410254, 131741292, -99461150, -648239474, -306584745],
        [-401560845, -1800727247, -945264751, -609156036, -1357659920, -1684697093, -1856207962, -7933910, -989050101, 465210285, 707964669, 600761771],
        [1871223685, 1708061873, 1652572840, 2076228766, -319759265, 770542422, 1789024531, -459912099, -911784792, -833248211, 1211795086, 60045932],
        [1804653840, 615307969, 980998188, -689517783, 102181334, 201890990, -378764747, 203258573, 133154619, 85087401, -197341107, -31375360],
        [-1516289469, -1463600616, -924602505, 1537230189, -792022839, -1311799642, -1602192939, -1375488092, -20015207, 1602571501, -202099012, 465706463],
        [925954711, -543676974, -1052224399, -990900706, -403502454, -337920309, -8003349, 1764486721, 275360730, -455903451, 398447891, 391725661],
        [-1459792649, -93640117, 1468562439, -945596458, 321418348, 470200466, -482000445, -1708779864, -310396532, -857217394, 132949412, 359757819],
        [-1674046080, 1102728257, -945617555, -651950801, -1187289770, 858813823, -884863919, 1133709693, 219540578, -1023499160, 184855180, -299765442],
        [-156067596, -248389219, 512766596, -1995118558, -1552751107, -497534150, 1865127906, -166075145, -272170379, 954449434, -31640890, 678860286],
        [-315041293, -792120749, 1649348865, 2004231441, -470422572, -1280181891, -2118414568, -471310432, 831848883, 988221586, -709578963, 697363452],
        [-733692796, -1502511641, 165428315, 2074982822, 2022774915, -1265876738, -266432547, 1267880124, -1390661092, -313830558, -44601959, 902618875],
        [-636308887, 1463262897, -23728667, 1952451880, -1744660326, 1112562088, 956972407, -1623509391, 622752981, -1185282303, 926738934, -220399827],
        [1236525206, 194335488, 676708820, 615773375, -303135879, -1655690339, 1537475874, 1669746153, -493993162, -447737438, 81949864, 767695387],
        [1316256249, -1765735404, 1532267008, -388358478, -524419461, -228210055, -1617685894, -665454209, 262414798, -238021012, -935799571, 589955243],
        [1768163226, -2061733877, 988743752, 140911354, -1571845136, -1676723951, 574445104, 1604599598, -1636874547, 414810312, 589887742, 719260558],
        [1801868979, -91098616, -1219387896, -306860616, 1867214067, -607831590, 1517251895, -1289058167, 1109126001, 179771630, 122496637, -878956731],
        [-768942934, 1337394492, 1725625416, 1553972175, -1012741917, -1454324641, 1626367768, -1211271538, 418985080, -1130084045, -847091278, 941180808],
        [143499158, 293694690, 1657179721, 2089130817, 359451067, -921166273, 818479230, -1317003806, 399804819, -912472582, -191972061, 542232868],
        [-1793607438, -138235578, -507427883, 615792244, 1242341774, -595576737, -1282336293, -672378800, -593078062, 472024904, 281704322, 429819408],
        [578228710, 1970422287, -80528835, -1164977668, 1440165215, 343580255, 629471232, 1868070679, 554765084, 842681149, -892474296, 156090606],
        [494473850, -738260834, -1797951925, 2004401521, 1333820183, -2111927771, 359714139, -1057487264, 434639736, -197603498, -1684326678, -445194556],
        [238282632, 1000650997, -992840027, 1567142624, 2026070394, 274519853, -1364780657, -825692586, 34237281, 1176118213, -251532867, 438950547],
        [-1087876828, -1670154389, 594833768, -1397380798, -4854791, -1230940311, -1522556451, -694749350, -492609190, -277914067, 515305383, 940099106],
        [-732269354, -519126669, -872324572, 1741915804, -781049876, 118395511, 2025775106, -2004893109, 1372045267, -340176218, -381060526, -195753740],
        [-1620463531, -1180488462, -1825720409, -1123071267, -1898089241, 1460742820, -1656328329, -884332648, 182309518, -86621989, 806743545, 1906161838],
        [-536654786, 1556495070, 1672618087, 1802854481, 1532743556, 279262750, 1522916447, 993022469, -1302631074, 268032471, 163970915, 962455604],
        [-601669921, 714064654, 925523107, -1947023689, 1165013735, -504781933, -1540381103, -1272333069, -324126125, -708067072, 907200985, -497216629],
        [-1189827892, 1102955352, 2138946696, -1028249498, -135125877, -1977901405, -413076308, 1099411582, 1014287371, 961861041, 238334039, 606722548],
        [-1656040867, -582548543, -1216494715, 2002357495, 1774577469, 583839298, -172705645, 1257028844, -1240003554, -741330385, 6654023, 531434594],
        [-1914864053, 165204792, -920376286, -255211994, 356379, -2097507685, 2020250874, -191884825, 502042377, 1096329521, -768765893, -286241715],
        [-537563737, 1835537233, 716911718, 1172267505, 404814571, 1995721920, 1389068018, -1954910164, -601866516, -782225472, 1273894232, 615690233],
        [-2116139047, -2032403086, -445190659, -980043909, 608189817, -1558419731, 1852395245, 233923626, -791723562, 878477946, -509419355, -1292134487],
        [251004067, 1346998336, -1111093513, -68262297, 1847373912, -414691248, -1614513880, -427643884, -186446371, 640112514, -431554239, -667980548],
        [920473264, -1220975971, 495044325, -611603320, 1225401440, -5949936, 355180421, 1543714705, 439816043, -121124494, 657057313, 56057993],
        [1964331461, -1250136070, 1138045108, -1241971257, 1593293269, -1858831980, 1199313953, 64548349, -111466040, -950000979, 1526996458, -287755644],
        [2031468116, -1766612379, 1719622528, -1200269069, -1572661186, 208479568, -87098050, -2100605113, -1210259284, -119904675, -1593145330, -601712009],
        [531088772, -1202165693, 806624339, 373443655, 1300561504, 65182611, -587632568, -863696022, 364523018, -467082310, -64490407, 158520652],
        [-1533348663, -869679877, -589814033, 1723689143, -1859971453, -551362294, 1913342984, -1362096260, 1361785253, -7360861, -924745004, -723321277],
        [594505860, -742941932, -925574198, 67441983, -2146510083, -716712694, 1450006062, -575807741, -99573965, 373414707, 552428702, -518683124],
        [-1557777447, 1312443578, 1194773630, 570574417, 501439631, -2080137269, 78026709, -1385371261, 616108206, 511942677, 258187555, 1171582271],
        [-1460250707, -467058843, 1392864459, 1418310609, 1584984898, 558621252, -1380612609, 1547177394, -541316857, 595379999, 1336129150, -33649231],
        [-1036385554, -2021412437, -198853564, 2001919671, 652317408, 205362724, -1259529664, 432540431, -320678282, 210485310, 573020659, 801979199],
        [-1354226980, -1662857366, -1331846446, 1966808361, 2057644563, -1406454914, -374255162, 1278366487, -1894776709, -578213927, -669184680, 247951857],
        [-236840464, 1318510037, 1939142400, 307225674, -1502378802, -1500247713, 1424481657, 1178616705, -184042922, 51755021, -1226000931, 942189676],
        [1374344857, -2091639780, -1362437013, 2092021184, -1859909520, -840961427, -1908832033, 1095658314, -2143892756, 1218878044, 103150839, 107491922],
        [-1075843694, 1920148260, 927331600, 595066871, 269211683, -1586583162, 21487769, 1604109321, 414989564, 861146589, -884225541, -12345505],
        [-1714491489, 594880706, -1894898020, 7596575, -1046132886, 2107043694, 1041458023, -787959812, 586637489, -640200632, 158672366, 1386548293],
        [1844761563, -175796895, -388666436, -1340285914, 555101358, -1340629579, 1685093653, -163600278, 284989208, -57889565, 1085203433, -433784441],
        [-1164887579, -1339172563, -1867531348, 304295640, 1027731060, -1150397339, 411737550, -709857228, -408113109, 271053290, -861387269, -363251375],
        [-887285631, 1568392964, -414345565, 39077828, 207310457, 1638713482, -1700229357, -1054017100, -795671735, -145680756, 731051265, -243149378],
        [961121883, 750126735, 1537289095, 172848922, 194014775, 998203770, -728449273, 192426205, 122065882, 355452656, -87003534, -433641664],
        [-1106153886, 75245799, -1000425444, -1842858218, 1146442908, -2099502496, -687016033, 770042194, -88101548, 86658381, 797248862, -1191303061],
        [-922735434, -377863753, 948545251, -1030268375, -218126217, -1571929578, -223367379, -1068436945, -298396952, 67359762, 282887403, 648680596],
        [-1129730874, -1457970962, -1948010741, -463813314, -218025588, 1257368861, -1034870186, 1893154399, 219244860, -1227130443, 877962613, 447162176],
        [-137340421, 824145657, 1359724003, 477969985, 452777144, 492166329, 1063714102, 1999790560, -668223670, 585871702, -219633096, 34739914],
        [-1274694051, -1094319570, -1802155728, 1750830645, -1312139898, -206860298, 1512281260, 371501690, 819828231, -376642754, 112072734, -1117260937],
        [-1059681847, 673303496, 74314659, 1000267220, 1476014495, -75486542, -332676019, -1919941850, 100558900, 294270583, 391019764, 766607530],
        [-1440775287, 2055631978, 327576106, 414339350, -451244990, -543125318, -1398854530, 1221848314, 400138061, 194361595, -202350946, -1081496626],
        [-1790443755, -572092727, 1089521231, -60103678, 339089433, -715386794, -1507381011, 1119787640, 161407243, 516023134, 873567955, -89292064],
        [1439280848, -2087521321, -86335266, -1978562379, 560642929, 1445360942, -1252579105, -1302008275, 265403202, -338994527, -1729680968, -56729506],
        [579867239, -751407373, 589979391, 1206675489, 1134772728, 1088292258, 311984021, 802855783, 75185163, -28965686, 644216589, 223134436],
        [-40882260, -905480056, -390939133, 444339947, 1896780194, 1129006822, 1389539602, 515538848, 293110358, -601314299, 39613771, 1143517],
        [-1380714250, 376116523, 724894581, 2016154451, -1041532426, -1964912638, -1425479517, -1464439387, 1434924346, 962444586, -511666024, 188660393],
        [-166565308, 109819775, -352407465, 266643766, -1235905187, 916429592, -159944787, -243669945, 26501755, -37218635, 170735522, 3825891],
        [-1915152167, 1989078366, 554867266, -283315788, -499977719, 1790821082, -1734167164, -749444361, -431818628, -1241301377, 937634243, -667318425],
        [-868111654, -212316937, 1757376636, -1061350136, -806369500, 1422186163, -905368610, 1038587493, 860391089, -46364540, -447049187, -547818181],
        [949865025, 1599727264, 263814582, 2117951155, -1518952197, 1172685368, -498445049, -453651693, -518389773, -88478925, 543713582, -1107045000],
        [-1908966859, -1599688603, -1645279276, -187404906, -1052436881, -1449275689, -946486745, -320644257, -448582696, 1117671755, 767650741, -14213869],
        [2097047266, -1503166494, -758628162, -1123315371, -189591404, -1542128256, 1047194115, -1894612389, -942841622, -78066447, 285036733, -1514360733],
        [1794862762, -926911312, -1395534915, -1473407513, 1296245546, -1064883547, 1559365231, -674243515, 587255559, 29263629, 450279132, -1408985803],
        [1131612001, -1294938270, 1875353803, -422152866, -395922293, 1809946126, -120683287, -402437862, 454525382, 408662370, -503907718, -821025047],
        [1360688243, 976211262, 1089871885, 1698771907, 1186027436, -1850366729, 1267585882, 467468168, 289765750, -699380829, -135575315, 1374856294],
        [959572613, 1671798028, 1920605212, -1216640648, -2118716697, 33496694, -888349564, -1280189536, -451790180, -1641331420, -657092161, -46611050],
        [-1973379306, 478351229, 2000932009, -762662592, -739083417, -643569123, 1566609347, -669743994, -437517529, 179546577, -875250244, 913268369],
        [2078421, -1771198074, 2092748017, 1807402777, -2069824344, 1969789854, -1440577584, -396717859, 1680194603, 1267445357, -343908829, -1236925922],
        [836982085, -1579727129, 633262224, 2041310479, -433430073, -568267953, 1707490720, -2039026659, 423871821, -1063497296, -751217084, -1147599174],
        [-1065525831, -1087951047, -1272531037, -288862853, -454110063, 984265585, -1275645505, -557960564, -53498382, -49633754, 243482841, 783718492],
        [-976788892, -1913925661, 644267234, -1527141775, 684848392, 274744876, 1983173682, -1748849364, -952637237, 75144782, -1225308212, -770729985],
        [1003790871, 1603454223, -329418724, -109554316, 884541079, 511654102, 112533305, 1031885087, 50663569, 373535111, -439830801, 299858391],
        [865089113, -1879963159, 923599531, 1818129222, 527700673, -1588377499, -1371415692, 1639133679, -987923943, 382114234, -117667324, 1495392156],
        [-1227989428, 833351547, -1027431369, -210340326, -77901507, -1051968493, 1400270619, 340321971, 578022374, 272822277, -396234801, -73442631],
        [705214532, -2032208770, 1269523758, 783103668, -684510874, -1695116474, -545828927, 1603543256, -1045492337, 619055965, 157708635, 897801481],
        [-1589211280, 1827185622, 393806920, -783485696, 342227310, 1732948993, 2001146244, -1838266763, -1382690840, -299131959, -243158743, 1310203786],
        [1707739968, -2116389038, 855302005, -940585922, 235995007, 1559624568, -1109846878, 1798182502, 1477168373, 618877521, 150224649, 899604590],
        [-4215034716701422923, -3722761384726063784, 4040638943253267283, -402567156019596916, 1413135327498242423, -3858863468854209957, 912627521985523118, -3698120115705388161, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-4357732784771436995, -295336657699793638, -2007342610170341437, -965680869267609686, 3161385024129682224, 2298374655078499702, -4138320034453952844, 2236490860406126224, -9223372036854775808, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-172380747247827617, 1272283241944527728, 3508332295667471026, 1288272782715909755, 340777474694087828, -3989639228291122797, -4361273775919649137, -283681452561566749, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [314626526592089662, 904057386394949642, 3298252848105513921, 660847083309802332, -3624635907428162502, 184021662912065676, -2758986981358397983, 166852647446066030, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [2869052994017507660, 2125768200209942344, -1313884574279179593, 2624481029202661944, 2046295953931298298, 1803153238813596092, 2763254684622405649, -2924006560963921132, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [948622720755408328, 2012809753084464982, -1222668468285958934, 2941468572021816975, -3730919912481094921, 1032879609913390350, 3881695629410807415, -3546473052572175681, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [4296286505218548676, -2027731943179669285, 3675160546810088641, 1029954620621087406, -803046926257871931, -651982916228710753, -3913058303514725571, -125541525274659918, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [-1593297674790519941, 2562607484409265514, -517704982358952192, 1217179827732058952, 1282001291487415234, -2510715000072167982, 1847749486642966326, 2101371103333933120, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [3961686966734951645, -3564259189730279831, 4077060237017523748, -3168832975362581620, -803500896202683233, -998267144537727238, 3809138263026521779, -2752487224255643664, -9223372036854775808, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-4055723778372818482, -2404223240552021130, -2305626626246887947, 982903374377403009, 1465823752719899733, -2718761868565101612, -5498152042333472, -3068174785937965529, -9223372036854775808, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [3058631760884118332, 2808675390142097724, -759833095614827704, 733902636058574726, 3321871435550791621, -4556428223224936091, -853298253656724767, 3529340599953345771, 9223372036854775807, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-4393279150932941501, -2217685704703640303, 3157820561319801605, -3945757239016292922, 795626975078543281, -2451179934357570274, 2085104144186805450, -1042550898083391102, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [-989717801106779634, 4156115650267240163, -2829993976604991782, 4432828484656268561, 855704421760507017, 3551972316348455586, 3584738941554017139, -1148390922253101675, -9223372036854775808, -9223372036854775808, 9223372036854775807, 9223372036854775807],
        [2077181007005844636, -2925119281263848092, 2068489838549959396, 3474963404674780761, 2453475930731655680, 4303080617104556414, -1142220320236042426, -2443530157165186465, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [1554101983622980543, -4423662788360613083, 4122217331009093684, 2076481371205788917, 1950499823613380351, -459552240216000640, 4226803314301784292, -656644322262789539, -9223372036854775808, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [1012910508512797987, 2233423845021229805, -660803369012881966, -4137121378855765913, 4028144921399023136, -1582664463726324825, -3981682535374467037, -1052497773460191576, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [561033122071603734, 4128869124135413849, -2088949178041927557, 1083833654958430504, -4485059461661071475, -1968050077697494686, 1761974656518207755, 735283467494415545, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-2082417898026819565, -2435856179490077644, 1156875642897121708, 2942355241374682096, 2965041615779853134, 2479360669118634139, 2930430305501959273, -3491308101088664802, 9223372036854775807, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-890600482995865452, 686998089953150708, 318959182510528833, 1840281845199854450, 2907092350274336777, 3365967890231587347, -1039540060987468129, -600331575563320978, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [1598094923853964013, -1644559321115817465, -1741093438670115501, -1290615808849631543, 3883514997383519900, -1953993391834874673, 1805661410149490934, -3425275730017038211, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [918356708239976949, 673719510801504327, 4555020189516507623, 4026440875293824720, -580695764317266126, -1443926166599497023, 3978823560616230496, -4015314815449687639, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-1587011405181271905, -617869296204582667, -2873764106720685794, -1586805882422956255, 3718296655805735884, 4556389131118483002, -1603256673528327658, -309993358860924252, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [4030016883890784894, 626845877691905824, -614075536163147915, 2746597377764052748, -1516403437608227351, 2670170759365246591, -1373988757277846653, -1002900198844377485, -9223372036854775808, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [-1175375280269695401, -2931305819615815497, 3749892215435857064, 3733391341156912690, -3177916016007232628, 4244776740958673154, -244196284900953708, 1525183523662292524, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [3852520333546344680, 3638559301814825923, -2890880185541754809, -3174175610592637701, 850141610391722897, -4358629930507523729, 3604377174969626390, 463089048209135289, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [2790812950744210581, -534469599133008027, -3518038661263928135, 3158985155657674332, -1292847607720064017, -1383270324920887859, 1377416805116875936, -3436149650264892704, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [-1635115116184682737, 4348270739375934017, -798451381143848770, 4533495360786158636, 2633624988480287958, 1882276651650442363, -3579221769706464936, -344084775713905155, -9223372036854775808, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [77785984448718028, 3660004171290597870, -962995767406981142, 1817287321702150726, 1419821211986508565, -2672007594537621636, 3058091402068562071, 1843402127994963895, 9223372036854775807, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [4517290861729684696, 2417255340069303461, 1849851279771165688, 754507444465799441, 206212244074050584, -3045124528512298888, -834201707307998843, 3106265714371076833, 9223372036854775807, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-4564144215376972934, 2619788535338073250, 726786924026190115, 3277111984364425420, -1157601503806563148, 2465944858618281562, 604579190418989909, -761966737930582702, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-3692200843408661555, -2305945748772943316, -3538380898813417188, -1279851737028142394, -1994834978361262732, 4055538334623169663, -999478669269009451, -3540177860051587013, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [163380342356635073, -428392366337910067, -3479686150360516588, -1326387691299800556, 899340371626376247, -2547908606277659710, 1986615941245736766, 1432391715996208119, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-2677248268519583016, 2456935482042436542, 4056591475846595491, -712793243706091665, -2407926032533606467, -1258032731107569574, 1455167938678221900, 1640426513529420363, 9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [2649499560116089806, -3576745102970697291, -1100738175727682217, 2137338618624060489, -264749553156721371, 841201049616173086, -4610076726984500809, 4410302577469919410, -9223372036854775808, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [2924587598347807982, -353957070389203246, 2174942650301270774, 3845452845003452999, -2735786046158301946, 2558939590834331523, 316552661673402976, -3696358707536927087, 9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808],
        [-3328801101834834344, 2031939617123091295, -3669915890499506352, -2150639284731352281, -3645872300509856404, 1848713646270573259, -1624481396364204723, 1734027882510525886, 9223372036854775807, -9223372036854775808, 9223372036854775807, 9223372036854775807],
        [-1479532064915542283, 3571033313856485076, 3721086846881152771, -4425216841064626096, -3066445214092537322, 3563006546749049178, -1125077569172418492, -1241939874946445782, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [2391753486345770953, -3273165911233032406, 2963088177531298744, -2371184938080386828, -2837213759790622550, 4238927906370194490, 4333173936845980808, 1327248784002138586, -9223372036854775808, 9223372036854775807, -9223372036854775808, -9223372036854775808],
        [-372055344307293254, 299464812997113941, 2966066106093364439, -3274739217941190615, 3975145497979552001, -3396312682333839188, 2388627883364109112, 4218170970377823607, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808],
        [2968869231117126687, -1985600680981667970, -525530003162398472, -2250389560183896318, -4228425147787791116, 3977576905004910928, -1412769335688269615, -1002949190436346153, -9223372036854775808, 9223372036854775807, -9223372036854775808, 9223372036854775807],
        [6, 5, -6, 5, 6, -9, 10, -16, 0, 0, 0, 0],
        [-13, -16, 12, 15, 1, -5, -7, 3, 0, 0, 0, 0],
        [5, -5, 11, -4, 10, -9, 8, 6, 0, 0, 0, 0],
        [3, -3, 5, 10, 11, -12, 5, -9, 0, 0, 0, 0],
        [14, 15, 7, 10, -6, 14, 3, -15, 0, 0, 0, 0],
        [-7, 14, 7, 10, 7, -8, -4, -14, 0, 0, 0, 0],
        [-14, -3, 2, -15, -9, -7, 0, 6, 0, 0, 0, 0],
        [8, 7, -3, 4, -6, 14, 0, -4, 0, 0, 0, 0],
        [-5, 13, 9, -6, 13, 4, 9, -9, 0, 0, 0, 0],
        [7, -16, -9, 9, -3, -11, -5, -5, 0, 0, 0, 0],
        [2, 13, 15, 1, 3, -6, 0, 5, 0, 0, 0, 0],
        [9, -13, 5, 7, -11, 12, -11, -10, 0, 0, 0, 0],
        [5, -11, 9, -11, 6, -6, 14, -6, 0, 0, 0, 0],
        [-10, -16, -12, 0, 5, 11, -16, 7, 0, 0, 0, 0],
        [-8, -16, -10, -2, 5, 12, 13, 11, 0, 0, 0, 0],
        [11, 15, 2, -6, 5, -11, 10, -8, 0, 0, 0, 0],
        [4, -13, -12, 9, 1, -7, 2, -15, 0, 0, 0, 0],
        [15, -7, -8, -13, 9, -9, 8, 11, 0, 0, 0, 0],
        [-15, -10, -4, -3, 9, -7, 10, 0, 0, 0, 0, 0],
        [5, 0, 0, -15, 1, -1, -15, 10, 0, 0, 0, 0],
        [11, -8, 9, -15, -10, 6, -5, 12, 0, 0, 0, 0],
        [11, -8, 7, -16, -13, -10, 12, 15, 0, 0, 0, 0],
        [3, -13, -8, 11, 3, 3, 8, 3, 0, 0, 0, 0],
        [0, -8, -14, 15, 6, 15, 15, 12, 0, 0, 0, 0],
        [0, 6, -2, -7, -15, 15, -15, 6, 0, 0, 0, 0],
        [6, 3, -15, 0, 4, 11, -13, -4, 0, 0, 0, 0],
        [-14, 0, 1, 2, -4, 0, 6, -3, 0, 0, 0, 0],
        [13, 8, 15, 9, 14, 2, -4, -14, 0, 0, 0, 0],
        [11, 1, 9, -4, -11, -1, 3, 0, 0, 0, 0, 0],
        [-2, 8, -4, 8, 2, -1, 6, 0, 0, 0, 0, 0],
        [-12, 15, -5, -14, 13, -5, 1, -15, 0, 0, 0, 0],
        [-11, -7, 1, 13, -13, -6, -12, 13, 0, 0, 0, 0],
        [11, 0, 0, -2, 11, -15, -10, -11, 0, 0, 0, 0],
        [-10, 1, 2, 1, -3, 6, 15, 10, 0, 0, 0, 0],
        [-5, 4, 15, -4, 4, -8, -3, 10, 0, 0, 0, 0],
        [-4, 5, 11, 5, -1, 14, 13, -14, 0, 0, 0, 0],
        [11, -6, 2, -7, 5, -1, -14, 5, 0, 0, 0, 0],
        [2, -12, -2, -5, -16, -1, 9, 6, 0, 0, 0, 0],
        [8, -14, -5, -9, 15, 3, 13, 2, 0, 0, 0, 0],
        [13, 15, -13, 3, 13, 6, 2, -3, 0, 0, 0, 0],
    ];

    static QUAT_DOT_GOLDEN: &[[i64; 9]] = &[
        [0, 4294967296, 0, 0, 0, 4294967296, 0, 0, 4294967296],
        [0, 4294967296, 0, 0, 0, 0, 4294967296, 0, 0],
        [0, 4294967296, 0, 0, 0, 0, 0, 4294967296, 0],
        [0, 4294967296, 0, 0, 4294967296, 0, 0, 0, 0],
        [0, 0, 4294967296, 0, 0, 4294967296, 0, 0, 0],
        [0, 0, 4294967296, 0, 0, 0, 4294967296, 0, 4294967296],
        [0, 0, 4294967296, 0, 0, 0, 0, 4294967296, 0],
        [0, 0, 4294967296, 0, 4294967296, 0, 0, 0, 0],
        [0, 0, 0, 4294967296, 0, 4294967296, 0, 0, 0],
        [0, 0, 0, 4294967296, 0, 0, 4294967296, 0, 0],
        [0, 0, 0, 4294967296, 0, 0, 0, 4294967296, 4294967296],
        [0, 0, 0, 4294967296, 4294967296, 0, 0, 0, 0],
        [4294967296, 0, 0, 0, 0, 4294967296, 0, 0, 0],
        [4294967296, 0, 0, 0, 0, 0, 4294967296, 0, 0],
        [4294967296, 0, 0, 0, 0, 0, 0, 4294967296, 0],
        [4294967296, 0, 0, 0, 4294967296, 0, 0, 0, 4294967296],
        [12884901888, 17179869184, 0, 0, 12884901888, 17179869184, 0, 0, 107374182400],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808],
        [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [-1719587146, 1095797133, -1888141913, -1315582902, 1622277155, -1565685075, -774083067, 389883776, -828100812],
        [-1258455087, -1420197812, 1696198558, 733590493, -180032194, -1184882146, -621319461, -1366847103, -34286117],
        [1060972315, -1363945286, -6658475, 836524942, -1094472446, 699883666, 489476628, -1262320912, -739244299],
        [-1127862223, 175831557, -1192652062, 610996412, -1283373511, -682973497, -595906748, 48024002, 481361549],
        [853234053, 53265864, -641835774, -55993931, -1425370710, -255118906, 1907439117, -5393079, -571302287],
        [-1807486411, 1798535933, 1235371973, -1983413552, -849206221, 716924674, -1935164558, -1341625838, 720539666],
        [-1330968186, 571440768, -1614699552, -1007348323, 1600446444, -1151067388, -470557775, -1192169619, -192590672],
        [1299778726, -925284478, -392257214, 1899484208, -119093088, 386630955, 536561160, -1824184166, -975098760],
        [-964537859, -1612034584, 2118414489, 1119643760, 1607415793, 1848552119, 1885838058, 1658438470, 307686538],
        [-212937558, 1529918253, -1490478203, 1198837605, 854270945, -403381513, -113641056, -358696355, -246727436],
        [-2035098212, 492565272, 167883467, 479684132, 322056611, -769295820, 859276131, -590766803, -273219413],
        [-958557078, 1701379104, 31101402, 485282568, -1254416616, 1368568670, -171288210, -1464757207, 655356706],
        [-1080987800, 371969244, 423174449, 1598592195, -1125893564, -742164505, 510465584, 464000041, 442093628],
        [-1058114752, -1546343949, -762714383, -949962648, 1391823961, -1650780795, 1741058586, 2055788304, -512433960],
        [1020355130, 353360651, 610802436, 928290455, 806321177, -1145013489, -188519454, 869783559, 258533953],
        [-1556948207, 1243025034, -497092749, 75599355, -751412025, 610742652, 1740368301, -195770692, 244275064],
        [-2089598726, -2102679243, -669250544, 1589507191, -1743243304, -2136445551, -1725339793, -2045412477, 1405930485],
        [-842247840, -1932869341, 272465657, 29724776, 1602046103, -340820671, 988221213, 948307017, -91528867],
        [-1969114254, 789345362, 354516718, -1099093692, 802402421, -2109318439, -1125918941, 211499905, -902595481],
        [1163804529, -1473146417, -415187897, 472598217, -1014205656, -1108695915, 13576457, 791337521, 191219663],
        [-1065825219, -1241506052, 1001069512, 1992305752, -636374505, -2107908381, -1410194678, -109433164, 387783579],
        [350812017, -168080022, 881185403, -409758744, -387910265, -1231933286, 1622306348, 1865088167, 171432337],
        [1265092142, -914611008, -1188797726, -2144198905, -1415200841, 1799360801, 1724861598, -85588196, -1234716756],
        [877687031, -443814639, 1031546895, -2146211508, -1041098009, -1748910086, -998151084, 1186777950, -864798778],
        [1666446135, 1874496197, -945697124, -1382445583, 150355002, 1639978164, 1157922312, -160415267, 570764048],
        [-1895556662, -910708421, -788342951, 732594881, -1494719954, 222998947, 1583284405, 976251047, 488307506],
        [597659143, 6110956, -301870640, -1085182627, 772468725, 309418261, -779924697, -1049397068, 427893287],
        [352713233, -958116153, -1878175664, -1683921464, -1113151910, -1480515093, 1234489179, 606388972, -538727483],
        [469803096, -651645049, -1737574740, -1772736310, -1630768381, 42497847, -243064427, 90189980, -123720148],
        [-89457876, 1209707077, 1238674144, 834674838, 589727118, 520419735, -267140346, -1946872772, -321098104],
        [-273658288, 158920076, -1877877521, -1371085111, -1820456957, 445112487, -1131564397, -801876088, 883196516],
        [-395688598, 1326763556, 1409254142, -2128415189, -217212949, -1273062206, 1002325499, 992084031, -536008554],
        [-1691185376, 2087665042, 780350005, 709640700, -1321612934, 25809131, 1557911782, 1225341383, 1018457550],
        [530764927, 90288059, 1540311361, 486406007, 1313614446, 1379402833, 1742720506, -1991720328, 590763880],
        [2098470945, -682551995, 1593171625, -93781194, 432250204, -1236030309, 1258001499, -55488259, 875474768],
        [821425296, 1207643846, 1738760722, 2117270828, 582900237, -407373693, 1827671546, 754702836, 1108888644],
        [1251715745, -810920226, -752809588, -1757148401, 1080058144, -1413342468, -376494207, 1815669293, -95213337],
        [994151636, 804471390, 388721530, -689888556, 711559638, -684106062, -1048778847, -890885015, 84746369],
        [1391753246, -835182481, 1648029186, -1719689577, 1890783904, -582785532, -811308603, -1672172844, 1084244544],
        [-1268713308, -1291359827, 1824374709, -267470321, 960877443, 950918621, -1357871481, 1098076516, -1214916206],
        [835436994, 113669093, 1910287021, 2141870118, -938267367, -342738079, -1121154776, 1206728572, -88450858],
        [-1620543418, 377910904, -1962489253, 63339026, 842276920, 827241822, -686658007, 206517062, 71785630],
        [-1082156626, 1812809200, -1144039151, 746425659, -526961612, -1275437629, 1640325286, 137856671, -818531648],
        [-706996800, 684037807, 257941255, -204025374, -1542424552, 351037766, 255276834, -57265482, 327858693],
        [1930732746, -263982292, 716001480, -1976647920, -1981590735, 482711145, 511871669, 368674630, -1004801221],
        [-1650087926, 119105054, 923323093, -951727653, 1446611518, -1308987731, -18458045, -691408063, -442833132],
        [-351662126, -524471528, -1791862407, -2904329, 1481526504, 1297007664, 726675074, -489564370, -582523700],
        [988602144, 1241373650, -212196927, -1741752954, 1996560313, -1322707292, -1659209010, -1030957066, 577322532],
        [-230983555, 285203086, 2134559301, 112303265, -596613170, -1441817390, -1075563622, 1509933366, -558720628],
        [-901695925, 2114912648, 283245148, 697880545, 1931266345, 1163551569, 1339714795, 1273725757, 462814019],
        [-1008713156, 1765755480, 560223006, -1446321700, -806943170, 1457327186, 1137841604, -769435664, 1196180051],
        [745713898, -437443477, -1324580221, -1526002646, 1975834444, 772718781, -1060522721, -1585222699, 1154650903],
        [-1645067549, -929962203, -1065671012, -1460448965, -1176782005, 1210978434, -342569750, 1971881378, -396986434],
        [-1145399016, -1979041769, 177394021, -1368863293, 1631958598, 627960334, -184310476, -1477678979, -261226335],
        [354273046, -1636030386, -1239930527, 1829757671, 36734413, -2079262623, 607310634, -1963942728, -216954253],
        [1365541899, -1577611132, 1866491683, 981549288, 729365386, -827551571, -1154303000, -914998103, -174874235],
        [1244177478, -1811483840, -1415746159, 635951112, -535387530, -1505866882, 633928975, -35495809, 265818160],
        [366577148, 1697990702, 1450041489, -1369616915, -1647122496, -18242335, 1576739146, 607014148, 190964796],
        [807656389, 1372860659, 740149608, -1197605443, 1012584345, -1394394568, -1842643432, -1101870466, -265593402],
        [1630835983, -747850150, 50364572, -12458859, 1392590429, -1516391672, -1090398620, 1107597104, 776816966],
        [-471377799, 1824131699, -1356815058, -1687274861, 980298258, -910308781, 1132786438, -513524982, -650328082],
        [-830788369, 1663716523, 489866221, 228857599, 108482701, -2021269061, -314376858, -77912910, -843959503],
        [-1263244294, -1490580119, 2059431042, 940093214, 1657719628, 1674872818, -1833587422, -179016324, -1987227209],
        [-196601761, 1469408382, 1914553528, 1433432595, -1892231892, -818251814, -1671258569, 2075155397, -245740767],
        [1366114453, 1617830354, 412905020, 2136006834, 1899919244, 1199443844, -217185011, 884742444, 1475248235],
        [-31487150, -1838384656, -1413570610, -854102040, 219529265, 1286872869, -1771036685, -936829406, 216754532],
        [-1107592316, 1541759717, 804520128, -603920938, -90458651, 1410880629, 532299063, 1736169355, 385373484],
        [-739963017, 2073822293, 1379842437, -2080405437, -298749069, 329280739, 811840609, 2032866942, -513401421],
        [-388523881, -1416776818, 1121828437, -1921340387, -1214279205, 1801920543, 2116559382, 508103188, -159015287],
        [1124057560, -9089480, 525283670, 1314113712, 1645530608, -616417649, -1101546936, -2143891117, -358714558],
        [-1789827074, -1627181082, 1325759791, -162991221, 1237725987, -722200020, 1311878656, 27459149, 161723024],
        [-1883203507, -1548634453, -543572043, 596854654, 167655688, 1976918024, -713399751, -816920298, -809564177],
        [1495995699, 1807004429, 499057301, 757638517, 1618678760, -876350564, 420743309, 502707666, 332671409],
        [-645921544, 1684030594, 1699115065, 1616547688, 938897010, -1585619229, -1071607635, 89386517, -1153203707],
        [-945436417, 286390803, 955748222, 1615638795, 458797791, 415953140, -355503170, 2115755067, 643517230],
        [62134031, 666090380, 668235779, 737462504, 154643484, -365976739, 1976447417, 890909016, 405958833],
        [212484534, 352902551, -1983287216, 1922427027, 1111581193, 2004388889, 318134420, 1364615364, 683583620],
        [-805756009, 719298334, -1650240213, 857870539, -989320187, 2110422986, 1290491335, 1524188181, 347641731],
        [517526909, 1138882245, 2014393287, -393149245, -246797495, -722393219, 230177421, -397692047, -76933060],
        [-897787097, 1617540650, -268956378, -1234550515, -1910871096, 1068729720, -2014310675, 1518653097, 491546681],
        [1797317490, -567648357, -963010774, -52704853, 927936112, -1567836072, -388718430, -145507201, 684471881],
        [1411480174, 1391883174, 1963554327, -1923925127, 2069355774, -172728996, 1555192120, 41142817, 1316653700],
        [138379241, 260834472, -781207093, -1178753904, -1381259088, 1347367476, 428157354, -750062059, 165300751],
        [829594266, 1855369669, 911318790, 412536296, 419974592, 1422112335, 705609115, -1749752043, 677106721],
        [523225995, -278953556, -1830719093, -1895434200, -578717380, -1363325552, 1747569289, -1205276122, -194944988],
        [-1757749139, -26414972, -1545191790, -1121218636, 1650585130, 1936104511, -1021125897, 897430756, -554331921],
        [-554799296, 615029120, 1218937948, 1783314897, 1402376803, -890490152, -485123441, 1799537578, 300838556],
        [-108387419, 815695035, -1185092293, 461252037, 504155052, -22558387, -1313267973, 1724698182, 530579005],
        [2097342683, -1086365153, 1087255658, 629424992, -560730239, -1805730644, -237023420, -789550488, 7211119],
        [-2109376545, -1571819006, 1266302132, -800283029, 1499021643, 1793437365, -850039542, 179698104, -1676654503],
        [-1946189835, 1104621540, 1162510577, 1337302116, -515645288, -1767708484, 786883587, -2030927618, -640356112],
        [1491168526, 1728370426, -1825916580, 1178684777, -33743983, -1856749295, -1032051359, 1388629749, 60938275],
        [1067184602, -1628927415, -501220941, -1277543355, -1120859763, -877236358, 778175125, -1169598581, 311286491],
        [1315956202, -229306215, 1019834409, 1395181940, 718520496, -1316699266, -1146068012, 1749896329, 586754873],
        [-557340843, -306031771, -156911545, 1546816342, -1970934712, 1783660645, 2042703716, -870410855, -259434791],
        [-406662837, 791343647, 1007946827, -1991068239, 1704831175, 1587853670, -1052895153, 1829068605, -963876094],
        [1264847665, -1566849445, -980263686, 1059262408, -539478028, -748624191, 2026964021, 1634512958, 54725163],
        [366542742, 971596731, 1689215385, 682903500, -724221681, 215722565, -1137425206, -367084344, -518723904],
        [-944751925, 491462918, -998176237, -349769565, -586930617, -1057791898, -2092789058, 375720931, 463844020],
        [-819070685, -1726531223, -764870137, 1676355175, 99704096, 1582901040, -437738615, -154719042, -637756577],
        [-448630215, 1146228116, 1792922027, 193516972, -974736746, 834154672, -1181555310, 1425876848, -104558952],
        [-371744008, -103440882, -2084596586, 648581074, -1232257398, 897203354, 1701799072, 1854195175, -460932925],
        [-860267835, 2100213933, -712784784, 1737564243, 723795335, -1755551707, -1987877193, -586043837, -910612801],
        [1842005039, 1184358139, 2087878112, -1760582847, -584229380, -325200535, -1115679828, 1759254179, -1603742965],
        [-1974763110, -1236180518, 452954520, 52606878, -324867411, -21177551, 1807108981, 111530825, 347411475],
        [351521717, -2008063254, 462201064, -241693168, 1539339328, 2078729806, 1877563223, 375440731, -664973509],
        [1492249518, 1654956969, 2136669798, -2010322418, 91223433, 486585415, 1108771252, -1560005692, 1500965680],
        [1165593391, 436335008, -661233743, -286906781, 2115581305, -29725740, -204026024, -259217986, 619845813],
        [1648569940, 910900417, 2002274745, -675823644, 1683104683, -749121645, 65879438, 786486188, 394117865],
        [127597635, 1388141189, 1757698598, 354371032, -341951198, 1392871164, -596282136, -995491596, 113856981],
        [707360445, 1328067789, 907557799, -24581474, -1334958683, 1642664326, -1635602240, -402950935, -55233443],
        [2014638514, -1124262485, -674442402, 1950662316, -836394108, 1173585915, 1956836971, -1975831340, -1904183059],
        [182348110, 1149058444, 1993057108, -567875391, -1282317959, 980704294, -336896576, 1691079482, -171996244],
        [-1417796625, 1433400033, -789324002, -1321687800, -303086184, 905513667, 819616315, -1743076584, 788024188],
        [410251942, -102234452, -756594421, -1214987299, -1653402743, 1112519718, 1901176269, -989652606, -239362368],
        [-1215406516, -1930737689, 819810628, 382316255, 603528276, -1573635650, 963506759, -1437820765, 592539154],
        [-920956140, 1002116304, 245327652, -871719110, -1480999544, -971514103, -1654007199, -72615724, 11150798],
        [1509505238, 862555144, 1076695640, 953786879, -655376079, 1950597329, -1721817906, -1289078723, -556506232],
        [-185162515, 1609565964, 967350643, 742036295, 1532649694, -907242904, 1033292421, -645544936, -284872543],
        [-1095130501, -2127442479, 494265590, 705628043, -858824913, -1759421357, -529060026, 482071242, 1108800041],
        [731083660, 32540048, 887247488, -1003723099, 305169525, -1314318462, -2077478467, 394730763, -479421920],
        [1436383431, -577401449, -317115051, 26734504, 492930454, -816032487, -1958761721, 1394394126, 427860472],
        [-1682081258, 1247771286, 559813462, -1308509178, -1350629277, 327430301, 219732033, 1421030744, 219792943],
        [-455505168, -1436597447, 968875322, -620559806, 679468190, -1640575993, 475686761, 266103562, 545544084],
        [-59625400, 331178422, -1123439455, -2061400443, 769410254, 1677812768, -786188025, 729464116, -25775287],
        [1056487734, -192748184, 1440904546, -1713033726, -1412500820, 81087332, -512426677, 1554281889, -1142922428],
        [-931509899, 569556468, -1162981869, 149023679, -948601091, 640857488, -298735728, 1583457467, 426553359],
        [732109923, -573607859, -1395299178, 285925419, -1007279641, 940550456, 997240201, -1794930617, -740776601],
        [2059017016, -21850013, -1708736836, 87252218, 2108322278, -1305487036, 282847681, 1901839719, 943481884],
        [-1733078636, 848072218, -196599680, -1309824246, 405122428, 815116414, -1582732743, 1130290666, -274774807],
        [406759460, 2092711692, 2082438518, -1630589151, 2069176981, -2056780497, -1913828815, 1385052210, -2259964410],
        [-578433956, 36855630, 1424995990, 2022387061, 1880674029, 475602028, -1115330111, 1628116221, 147387185],
        [1211001275, -401768162, 155079163, -1631378555, -768496779, 909668881, -1316431787, 116159661, -393432121],
        [-1450828484, 1718495167, -2025987729, 1971430637, 410532480, -1781576616, 621284726, 649941556, -846256398],
        [-810809899, -1569310481, -696962998, 2046946664, 14121666, -857183523, 640344, 1409219933, 982053775],
        [-2140778904, 448166336, 137634836, -1306918100, -882086872, -496253089, -1164319767, -813813461, 598208425],
        [-1427995783, -1204674268, 1614767128, 2022632894, -816772610, 746479778, -403821925, -1295339897, -699654359],
        [-1015561497, 23908645, -467147567, 1281401209, 445674115, 899063170, 2915884, -1650109447, -593002997],
        [1262166445, 740695223, -90497286, 1026095847, -471250073, -1612239950, 616451492, 2102688791, 72829097],
        [-630300729, 666648230, 1601433391, -1702725270, 356392671, -1037720098, -808420256, -2135585474, 331843117],
        [-3823154247478617042, -2367300325141323290, -2692710937394318246, 1659250380607711850, 618212046488000870, -3889851876536393641, 42121890767814939, 1802693436289085618, 9223372036854775807],
        [-2726104350958914548, 3879195066660221409, 2168511950955378226, -1773674757399684921, 2095789811518686330, 3331818554192665376, -1334371002850605521, 703515580297176086, 9223372036854775807],
        [2178970225268349115, -4175058957403824214, 1864155428254080776, 1786553416362613885, 4353933493909495868, -818367864848055389, 2313035716695782375, -4256497944724695094, 9223372036854775807],
        [4492816150521609068, -2206655796075325110, 2716429968330913489, -4514552468244608378, 1301667580294989616, -4333453477234533207, 139999004890187658, 4567215911434695755, -9223372036854775808],
        [3412392358217266838, -753641074489870895, 2409509009796139685, -3188775210093089613, 2193410469028421455, 1009750858126111688, 3258472446812996133, -2080690215303838884, 9223372036854775807],
        [-3567550513727965041, -1804425816332466880, -120507342246365013, 121929470090764861, 2848160372889271010, -1366095316015078169, 341434417741453350, -4348666657589375757, -9223372036854775808],
        [-3352481663482176266, -2237555526272772757, 4036533580884121654, -2945996525720755370, -3899670000576247721, 3355151679740247812, 1115514379465475101, -2904479632078189056, 9223372036854775807],
        [-1777365495586085073, -3361297402670992339, -2188597868056499913, 1507757364430126875, 191908293521820874, -2271247341248421340, 2653041598648633716, 153177240239853576, 9223372036854775807],
        [-1110896554377827789, -1043318063966203526, 2528964155595188004, 3244776265104224090, 3263235760408810637, 4327097742776158954, -414594730755348574, -516835801294457913, -9223372036854775808],
        [-3181883376117828425, -2956401231359332600, 887670740127745985, -3352221038759848429, 4124251673560226819, 1413113023969499767, 4512692094124260994, 365494828573643523, -9223372036854775808],
        [4026427092443928436, 284974050619838479, -3240359290063381039, -2515238196734370100, -3982309937622927902, -2392551782469214373, -147375825878340681, -2035671334742566449, -9223372036854775808],
        [4517520449940754514, -1807007845374830043, -4186796776882889630, -3002553095812562009, -2035994180338852884, -2129487349990039159, 1177333642178921546, 1049120734669274815, -9223372036854775808],
        [89954186927835212, -1486727746970950327, 2099829760533692222, -478522632708874519, -686583933534383032, -4599498009474042006, -1530306211799590329, -801082780720037337, 9223372036854775807],
        [4149471216054945140, -1429059372252431900, -73774760678881622, 4249892834627721742, -2737341282409791496, 2196185847177880108, 1555409894296712607, -3230016204196943870, -9223372036854775808],
        [1775997676789964755, 1556003945261225616, -1474937548809975156, 4325040503292000040, -1095482792169349511, -4468469226759776927, 3194639469357417412, 1468577819306208190, -9223372036854775808],
        [3841752275427484890, 3637693829354991042, -4611427507037791408, -1098037053414675593, 4431843923381050332, -4527715976715868445, 2561104430183000064, -703523673379665943, -9223372036854775808],
        [-1952361484025642607, -782931416084845493, -1064691195480945118, 4014685118233442974, -2333371642625782567, -1103633587003210680, -461712524704053761, -3982932745058828734, -9223372036854775808],
        [4151901260794837718, -4433010126701831299, 492775854423722031, 4109061523567910905, 1606432566479286431, 2618662796801548048, 2420768821180283574, -2811527475316422942, -9223372036854775808],
        [2771236366972384272, 4278420128956339786, 4527988112076613081, 3937844083945961263, 1637324165702101222, -1782064304094544599, 2100616344371538368, 1048135013747043763, 9223372036854775807],
        [-3293508652066684120, -255280977801038781, -1665416512743435970, 3595287387615334038, 662195821666888453, -1385783027572746277, 1697424198315763709, 2196039563793082460, 9223372036854775807],
    ];

    static QUAT_NORM_GOLDEN: &[[i64; 5]] = &[
        [0, 0, 0, 0, 0],
        [4294967296, 0, 0, 0, 4294967296],
        [12884901888, 17179869184, 0, 0, 21474836480],
        [2147483648, 2147483648, 2147483648, 2147483648, 4294967296],
        [-9223372036854775808, 0, 0, 0, 9223372036854775807],
        [9223372036854775807, 0, 0, 0, 9223372036854775807],
        [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [1, 1, 1, 1, 2],
        [1, 0, 0, 0, 1],
        [-65536, 0, 0, 0, 65536],
        [1741467912, 883356232, -242097490, -611274162, 2060411613],
        [-2002664344, 1280299751, 1254648120, 23100928, 2687844394],
        [-844987263, -2144537687, 1159718083, 1931493206, 3223144024],
        [-1112121288, -81611959, -2030055858, -1431567298, 2722863564],
        [1675989900, 2018918938, -2116289252, -1288527019, 3608872109],
        [-117947403, -958119830, -1117803316, -76545639, 1478934984],
        [-1617048419, -2115933527, 2035941814, -177421581, 3356867255],
        [1586040102, -739733537, -1247795857, 1167910736, 2446168207],
        [-673150797, 1620231309, 643026242, 1836571423, 2620068478],
        [-454231366, 130605496, 1699381710, -946733949, 2001895925],
        [2111863246, 1931005472, 92160866, 155213395, 2867286753],
        [1871866859, -275833910, 1777682741, 1101912953, 2820343590],
        [2074452271, 1535447050, -1781492855, -1159063878, 3343365929],
        [-1441298979, -24687979, 1630584409, -718550939, 2291958379],
        [83473262, -38276219, -1629545923, 1550493005, 2251195533],
        [-1183992468, 1502539083, 1189407780, 132982143, 2256509911],
        [822077383, -11897409, 2001358750, -1983503787, 2935247331],
        [-948892716, 821491598, -1552571059, 2084829418, 2886561350],
        [-101694966, 628194369, 2001363240, -405503124, 2138891683],
        [-1241899567, -249998733, -1956622384, 39210949, 2331249140],
        [-1486066875, 2013342339, 1744095060, -578151880, 3104524006],
        [575651370, 490426627, -1818972463, -810972719, 2130312265],
        [-126595783, -1365592470, 1798867064, 426791087, 2301943230],
        [-1545893385, 1827743618, -202323529, 266597553, 2417114428],
        [-659184616, 311655774, -1197790702, -321124966, 1438567860],
        [260129508, 1745738597, 1908697628, 1885907517, 3211704284],
        [-1368358218, 1534939580, -198173946, 335998162, 2092991019],
        [-834746626, 242131931, -2079095937, 153804421, 2258699962],
        [-1623988808, 1704610380, -1701848013, -466935095, 2942337717],
        [-2085826568, -676462631, -400384846, -182575105, 2236496335],
        [-1689930824, -1749800993, -1864200908, -901466014, 3194613545],
        [-1640712400, 2093248816, -1380002723, 2006867768, 3606321331],
        [1902992398, 946869886, -1270293008, -470281938, 2520466638],
        [-792699498, 422642773, 82339307, 609624949, 1088770751],
        [-1386652025, -1280913285, 5239800, -1111231132, 2190526139],
        [-1473842733, 1450177402, 465163308, -803536346, 2266555638],
        [-1438723768, 1148884143, -2055875284, 422626009, 2791970054],
        [-409102721, 2084723747, 595475177, 2087102087, 3037107826],
        [603088716, 1015191106, 802985010, 256483647, 1450826581],
        [1384435358, 42968241, -672087514, 883510711, 1775049389],
        [-1035831511, 530181537, 1979677771, 1701336096, 2857920218],
        [449175046, 914718914, -836451685, 1783426223, 2217820874],
        [1711412491, 1827184490, 1383777165, -450543692, 2895749426],
        [-1816761941, -615225684, 1274587155, -9048847, 2302993897],
        [-469750920, -1905047005, -1945158701, 826422761, 2883831994],
        [-476061586, 215622749, 752136474, -650846124, 1123582554],
        [2028208348, -1894109979, -1819287374, -1708348895, 3732230461],
        [-1194151745, -1651007787, -950987422, -942634706, 2438188337],
        [-1837280649, -1428510870, 513729241, -1063881777, 2609981927],
        [-1207012536, -1201334871, -1848424378, 197256035, 2521044894],
        [-1115004033, 501287350, -524213109, -1663847717, 2130190510],
        [-1406124861, -408999362, 494514793, -1507665530, 2159182214],
        [1011488092, -1910508893, -2006373004, -612099325, 3012200293],
        [1237603004, -1141509139, -84321538, 868596880, 1896384711],
        [-1727649085, -1780741748, -1719661501, 1345673147, 3305130017],
        [-244062261, -783833455, 1806043825, -1086593681, 2261955216],
        [1759541844, 1608050182, -780398667, -761289067, 2621144027],
        [2005850097, 1715247407, -930526779, 373402904, 2823263731],
        [-778860139, 1470494718, 2104751711, -736965570, 2782458598],
        [-667811427, 891997506, -103250283, -293531335, 1156915260],
        [1310067441, 1663524774, -1457449190, 2130100297, 3338424298],
        [-1953028382, -940440767, -1652805937, 1447004021, 3086152426],
        [-1620686210, 940577983, 1774996234, 1195194463, 2844364985],
        [2087950272, 1260170447, 1499268199, 1837602212, 3401786724],
        [-608618515, 1608961290, 1962624626, 36592411, 2610058880],
        [-1130532957, 1955653192, 1952426889, 78537915, 2986774704],
        [1628295720, 1136785466, -2111123007, 766631706, 2998031466],
        [-1917157231, -649141031, -351103639, 1635869379, 2626065178],
        [1266023135, 399051390, 1917241847, -1624389330, 2841920756],
        [-601714432, -428009731, -1864890876, -1672179033, 2611370002],
        [-1104563357, 420797826, 332372895, 1082907814, 1637159765],
        [-1006107458, -59408644, -1461132661, 627068468, 1882526260],
        [637563414, 982185293, -900945703, 1830640858, 2352471927],
        [1317080311, 326725849, 217260432, 1459518976, 2004706478],
        [-707809202, -2107778400, -1005548165, -2026035593, 3171698439],
        [-1406360119, 1068897102, -1624230081, 815813729, 2534573967],
        [-456787508, -762779589, 1770924198, -1180891015, 2306764755],
        [1549993572, -1212642189, 1248319392, -215376088, 2340442120],
        [327640843, 2075888355, -1207597698, 751544079, 2537670524],
        [-1282676634, 902386408, 180996903, -316498898, 1610121737],
        [1235040881, 361372945, 1878940504, 58434697, 2278101932],
        [1959839259, 598397052, 1506259390, -1487669584, 2946358277],
        [1554353459, -1957066409, 813893934, 1655508133, 3106324857],
        [1279875840, -1178722636, 1091987267, 2120329363, 2952236782],
        [477392299, 47697083, -1179811548, -1797043205, 2202611629],
        [-1244394512, -1888924022, -508603943, 1215186703, 2617615013],
        [1005472798, 834893044, 323317896, -637462195, 1489602113],
        [-1958402370, -1423734391, -1429041534, -105848430, 2813489480],
        [1445772077, -1310294873, -378298542, 688294055, 2103327850],
        [1344184939, -183460705, -1656569601, -1602886585, 2674688623],
        [90218542, -889916370, -767759453, 1989114770, 2312168393],
        [890319287, 1142682454, -25396479, 1322167381, 1961418667],
        [-922854601, -2095603500, 130066064, -869432845, 2452762789],
        [2099133575, -1462178689, -1422586474, 79343248, 2928203530],
        [644319931, -1493534349, 1405744042, -2041618543, 2964812913],
        [-1612072626, 1131593395, 52364214, 1603513394, 2540330486],
        [-1042272065, 1330026327, 242729704, 1309703066, 2151636800],
        [284338642, -460770319, -53154391, 1323324748, 1430794020],
        [1438214196, 41027254, 1228593479, -2138966463, 2855654527],
        [-2029670505, -1149443930, 1716155284, 1728817645, 3372652238],
        [686274538, -456988577, 1451755341, 1895556392, 2525972863],
        [-1545975145, 546525552, -525545964, -1313506163, 2165693037],
        [-282630214, 77118421, 1084611616, 1360619810, 1764510049],
        [925688044, 2019033639, -52516545, 575666622, 2295113339],
        [-1906293233, 1780515181, 1692051870, 245731209, 3118911919],
        [-730136156, 2115583415, 843660180, -225240514, 2402350470],
        [-207753426, 696406352, 666644518, -2131164743, 2348280513],
        [-1293958970, 256388682, 1348994066, -591708107, 1977364015],
        [1415426934, 1099021481, 82118001, -326878394, 1823423832],
        [1215149293, 998180545, -1037206299, -399116980, 1925628073],
        [-4352711642759134736, 2312009567233943627, 345515293978844602, 449885266573067038, 4961175713018540091],
        [-501459018368210301, -3410701187744227781, -3202555126389820512, 4008110088162143437, 6181071877561007595],
        [-3799200874803959399, 3945539275544781721, 3541797794486166123, -254700128183089898, 6527665067564447613],
        [-376558702089507604, 2110808646838461540, 1758950379239811465, 3580359513172667861, 4528817757415421919],
        [-185693696394072492, 3570590020718295559, 4369376605364173661, -2095190631871805586, 6022032127805421963],
        [506602029949510483, 1864522691566179889, 4352758291702953102, 1034405667221674788, 4873355139376083421],
        [3122346672541738458, -629640725810252492, 2199356664228843241, -3632985387686360044, 5308601393094207840],
        [659235841019355935, -4417089263627982627, 1508120733246844032, 1831075297803307282, 5056929339946976191],
        [-3777852562520530774, -4308586127689985173, -2880638709631844334, 3233220834436425808, 7182470378882791944],
        [270731586418177874, 1500775725504982546, -1524186911888968141, -4006018006129252520, 4549390000643485285],
        [-1883759361073134371, 1305205395231559255, 1351015904535996678, 3393175044512082283, 4311727184224556560],
        [-2498179368605810441, -2857597026183588631, 1238358400068336887, 4398563650442756338, 5940341289504933194],
        [-5, 13, -10, -12, 21],
        [-4, 1, 14, -9, 17],
        [-2, 10, -16, 13, 23],
        [-10, 0, 6, -4, 12],
        [-16, -12, -11, -14, 27],
        [-12, -10, 15, 6, 22],
        [-1, 15, -5, 4, 16],
        [0, 8, -15, -11, 20],
        [14, -6, -4, 6, 17],
        [-1, -16, 4, -2, 17],
        [3, -7, -1, 15, 17],
        [-10, -10, 2, -3, 15],
    ];

    static QUAT_NORM_SQUARED_GOLDEN: &[[i64; 5]] = &[
        [0, 0, 0, 0, 0],
        [4294967296, 0, 0, 0, 4294967296],
        [12884901888, 17179869184, 0, 0, 107374182400],
        [2147483648, 2147483648, 2147483648, 2147483648, 4294967296],
        [-9223372036854775808, 0, 0, 0, 9223372036854775807],
        [9223372036854775807, 0, 0, 0, 9223372036854775807],
        [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807],
        [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807],
        [1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0],
        [-65536, 0, 0, 0, 1],
        [1741467912, 883356232, -242097490, -611274162, 988435004],
        [-2002664344, 1280299751, 1254648120, 23100928, 1682086728],
        [-844987263, -2144537687, 1159718083, 1931493206, 2418797790],
        [-1112121288, -81611959, -2030055858, -1431567298, 1726203129],
        [1675989900, 2018918938, -2116289252, -1288527019, 3032376501],
        [-117947403, -958119830, -1117803316, -76545639, 509258520],
        [-1617048419, -2115933527, 2035941814, -177421581, 2623665558],
        [1586040102, -739733537, -1247795857, 1167910736, 1393197779],
        [-673150797, 1620231309, 643026242, 1836571423, 1598326217],
        [-454231366, 130605496, 1699381710, -946733949, 933089130],
        [2111863246, 1931005472, 92160866, 155213395, 1914178330],
        [1871866859, -275833910, 1777682741, 1101912953, 1852013629],
        [2074452271, 1535447050, -1781492855, -1159063878, 2602603225],
        [-1441298979, -24687979, 1630584409, -718550939, 1223076417],
        [83473262, -38276219, -1629545923, 1550493005, 1179958072],
        [-1183992468, 1502539083, 1189407780, 132982143, 1185535681],
        [822077383, -11897409, 2001358750, -1983503787, 2005993596],
        [-948892716, 821491598, -1552571059, 2084829418, 1939999970],
        [-101694966, 628194369, 2001363240, -405503124, 1065167047],
        [-1241899567, -249998733, -1956622384, 39210949, 1265369950],
        [-1486066875, 2013342339, 1744095060, -578151880, 2244037880],
        [575651370, 490426627, -1818972463, -810972719, 1056639093],
        [-126595783, -1365592470, 1798867064, 426791087, 1233756224],
        [-1545893385, 1827743618, -202323529, 266597553, 1360299568],
        [-659184616, 311655774, -1197790702, -321124966, 481837776],
        [260129508, 1745738597, 1908697628, 1885907517, 2401658429],
        [-1368358218, 1534939580, -198173946, 335998162, 1019940573],
        [-834746626, 242131931, -2079095937, 153804421, 1187838036],
        [-1623988808, 1704610380, -1701848013, -466935095, 2015696661],
        [-2085826568, -676462631, -400384846, -182575105, 1164599288],
        [-1689930824, -1749800993, -1864200908, -901466014, 2376166104],
        [-1640712400, 2093248816, -1380002723, 2006867768, 3028091402],
        [1902992398, 946869886, -1270293008, -470281938, 1479115355],
        [-792699498, 422642773, 82339307, 609624949, 276002508],
        [-1386652025, -1280913285, 5239800, -1111231132, 1117215670],
        [-1473842733, 1450177402, 465163308, -803536346, 1196114919],
        [-1438723768, 1148884143, -2055875284, 422626009, 1814937401],
        [-409102721, 2084723747, 595475177, 2087102087, 2147635432],
        [603088716, 1015191106, 802985010, 256483647, 490084702],
        [1384435358, 42968241, -672087514, 883510711, 733602870],
        [-1035831511, 530181537, 1979677771, 1701336096, 1901692704],
        [449175046, 914718914, -836451685, 1783426223, 1145230939],
        [1711412491, 1827184490, 1383777165, -450543692, 1952369869],
        [-1816761941, -615225684, 1274587155, -9048847, 1234882718],
        [-469750920, -1905047005, -1945158701, 826422761, 1936333014],
        [-476061586, 215622749, 752136474, -650846124, 293934195],
        [2028208348, -1894109979, -1819287374, -1708348895, 3243224745],
        [-1194151745, -1651007787, -950987422, -942634706, 1384122849],
        [-1837280649, -1428510870, 513729241, -1063881777, 1586043662],
        [-1207012536, -1201334871, -1848424378, 197256035, 1479794122],
        [-1115004033, 501287350, -524213109, -1663847717, 1056518315],
        [-1406124861, -408999362, 494514793, -1507665530, 1085472254],
        [1011488092, -1910508893, -2006373004, -612099325, 2112554062],
        [1237603004, -1141509139, -84321538, 868596880, 837323016],
        [-1727649085, -1780741748, -1719661501, 1345673147, 2543415043],
        [-244062261, -783833455, 1806043825, -1086593681, 1191264344],
        [1759541844, 1608050182, -780398667, -761289067, 1599638726],
        [2005850097, 1715247407, -930526779, 373402904, 1855850707],
        [-778860139, 1470494718, 2104751711, -736965570, 1802592503],
        [-667811427, 891997506, -103250283, -293531335, 311632854],
        [1310067441, 1663524774, -1457449190, 2130100297, 2594915403],
        [-1953028382, -940440767, -1652805937, 1447004021, 2217557467],
        [-1620686210, 940577983, 1774996234, 1195194463, 1883695873],
        [2087950272, 1260170447, 1499268199, 1837602212, 2694351812],
        [-608618515, 1608961290, 1962624626, 36592411, 1586137190],
        [-1130532957, 1955653192, 1952426889, 78537915, 2077040992],
        [1628295720, 1136785466, -2111123007, 766631706, 2092726685],
        [-1917157231, -649141031, -351103639, 1635869379, 1605650950],
        [1266023135, 399051390, 1917241847, -1624389330, 1880459857],
        [-601714432, -428009731, -1864890876, -1672179033, 1587731132],
        [-1104563357, 420797826, 332372895, 1082907814, 624054134],
        [-1006107458, -59408644, -1461132661, 627068468, 825129710],
        [637563414, 982185293, -900945703, 1830640858, 1288513692],
        [1317080311, 326725849, 217260432, 1459518976, 935710981],
        [-707809202, -2107778400, -1005548165, -2026035593, 2342199671],
        [-1406360119, 1068897102, -1624230081, 815813729, 1495719234],
        [-456787508, -762779589, 1770924198, -1180891015, 1238929954],
        [1549993572, -1212642189, 1248319392, -215376088, 1275369272],
        [327640843, 2075888355, -1207597698, 751544079, 1499376187],
        [-1282676634, 902386408, 180996903, -316498898, 603611583],
        [1235040881, 361372945, 1878940504, 58434697, 1208332464],
        [1959839259, 598397052, 1506259390, -1487669584, 2021209126],
        [1554353459, -1957066409, 813893934, 1655508133, 2246642047],
        [1279875840, -1178722636, 1091987267, 2120329363, 2029282511],
        [477392299, 47697083, -1179811548, -1797043205, 1129577399],
        [-1244394512, -1888924022, -508603943, 1215186703, 1595334233],
        [1005472798, 834893044, 323317896, -637462195, 516631281],
        [-1958402370, -1423734391, -1429041534, -105848430, 1843022894],
        [1445772077, -1310294873, -378298542, 688294055, 1030039984],
        [1344184939, -183460705, -1656569601, -1602886585, 1665660932],
        [90218542, -889916370, -767759453, 1989114770, 1244741184],
        [890319287, 1142682454, -25396479, 1322167381, 895737481],
        [-922854601, -2095603500, 130066064, -869432845, 1400719699],
        [2099133575, -1462178689, -1422586474, 79343248, 1996377462],
        [644319931, -1493534349, 1405744042, -2041618543, 2046608276],
        [-1612072626, 1131593395, 52364214, 1603513394, 1502521098],
        [-1042272065, 1330026327, 242729704, 1309703066, 1077898992],
        [284338642, -460770319, -53154391, 1323324748, 476644265],
        [1438214196, 41027254, 1228593479, -2138966463, 1898678666],
        [-2029670505, -1149443930, 1716155284, 1728817645, 2648398074],
        [686274538, -456988577, 1451755341, 1895556392, 1485584980],
        [-1545975145, 546525552, -525545964, -1313506163, 1092028415],
        [-282630214, 77118421, 1084611616, 1360619810, 724917211],
        [925688044, 2019033639, -52516545, 575666622, 1226445948],
        [-1906293233, 1780515181, 1692051870, 245731209, 2264886060],
        [-730136156, 2115583415, 843660180, -225240514, 1343732649],
        [-207753426, 696406352, 666644518, -2131164743, 1283926277],
        [-1293958970, 256388682, 1348994066, -591708107, 910360470],
        [1415426934, 1099021481, 82118001, -326878394, 774132663],
        [1215149293, 998180545, -1037206299, -399116980, 863346149],
        [-4352711642759134736, 2312009567233943627, 345515293978844602, 449885266573067038, 9223372036854775807],
        [-501459018368210301, -3410701187744227781, -3202555126389820512, 4008110088162143437, 9223372036854775807],
        [-3799200874803959399, 3945539275544781721, 3541797794486166123, -254700128183089898, 9223372036854775807],
        [-376558702089507604, 2110808646838461540, 1758950379239811465, 3580359513172667861, 9223372036854775807],
        [-185693696394072492, 3570590020718295559, 4369376605364173661, -2095190631871805586, 9223372036854775807],
        [506602029949510483, 1864522691566179889, 4352758291702953102, 1034405667221674788, 9223372036854775807],
        [3122346672541738458, -629640725810252492, 2199356664228843241, -3632985387686360044, 9223372036854775807],
        [659235841019355935, -4417089263627982627, 1508120733246844032, 1831075297803307282, 9223372036854775807],
        [-3777852562520530774, -4308586127689985173, -2880638709631844334, 3233220834436425808, 9223372036854775807],
        [270731586418177874, 1500775725504982546, -1524186911888968141, -4006018006129252520, 9223372036854775807],
        [-1883759361073134371, 1305205395231559255, 1351015904535996678, 3393175044512082283, 9223372036854775807],
        [-2498179368605810441, -2857597026183588631, 1238358400068336887, 4398563650442756338, 9223372036854775807],
        [-5, 13, -10, -12, 0],
        [-4, 1, 14, -9, 0],
        [-2, 10, -16, 13, 0],
        [-10, 0, 6, -4, 0],
        [-16, -12, -11, -14, 0],
        [-12, -10, 15, 6, 0],
        [-1, 15, -5, 4, 0],
        [0, 8, -15, -11, 0],
        [14, -6, -4, 6, 0],
        [-1, -16, 4, -2, 0],
        [3, -7, -1, 15, 0],
        [-10, -10, 2, -3, 0],
    ];

    static QUAT_INV_GOLDEN: &[[i64; 8]] = &[
        [0, 0, 0, 0, 0, 0, 0, 0],
        [4294967296, 0, 0, 0, 4294967296, 0, 0, 0],
        [0, 4294967296, 0, 0, 0, -4294967296, 0, 0],
        [0, 0, 4294967296, 0, 0, 0, -4294967296, 0],
        [0, 0, 0, 4294967296, 0, 0, 0, -4294967296],
        [-4294967296, 0, 0, 0, -4294967296, 0, 0, 0],
        [2147483648, 2147483648, 0, 0, 4294967296, -4294967296, 0, 0],
        [1, 0, 0, 0, 9223372036854775807, 0, 0, 0],
        [-1, 0, 0, 0, -9223372036854775808, 0, 0, 0],
        [1, 1, 1, 1, 4611686018427387904, -4611686018427387904, -4611686018427387904, -4611686018427387904],
        [-9223372036854775808, 0, 0, 0, -2, 0, 0, 0],
        [9223372036854775807, 9223372036854775807, 0, 0, 1, -1, 0, 0],
        [65536, 65536, 65536, 65536, 70368744177664, -70368744177664, -70368744177664, -70368744177664],
        [4294967296, -4294967296, 4294967296, -4294967296, 1073741824, 1073741824, -1073741824, 1073741824],
        [-1533804101, 1943116850, 1208366413, -300083751, -3684814399, -4668148262, -2902982170, 720921874],
        [-738116982, 1277578174, 1517511401, -638927464, -2785515401, -4821341016, -5726804127, 2411192717],
        [-1554829022, -371801870, 1118486017, -1432166823, -4896262076, 1170829313, -3522188350, 4509990490],
        [32316983, 120922, -2013910939, -2070649668, 71441684, -267317, 4452061308, 4577491035],
        [-906027088, -850123753, 605953641, 900708214, -6139948291, 5761103563, -4106415881, -6103903440],
        [-1300885153, 56018599, -350116289, 1276517379, -6960686906, -299740471, 1873378186, -6830301495],
        [-1410577193, -2009474268, 1477042098, -1566553717, -2440161027, 3476194580, -2555138833, 2709985207],
        [-1848358630, 850230978, 1117399580, 1434142086, -4579949038, -2106741888, -2768744684, -3553584007],
        [-591780845, -1493284514, 1837409041, 731197120, -1681824848, 4243873424, -5221865844, -2078042058],
        [1942624500, -1192475213, -626861229, 1164926739, 5159249563, 3166992500, 1664826899, -3093828874],
        [137599216, -1081130461, -556021223, -1085626815, 948696259, 7453999039, 3833562934, 7484999755],
        [-32021873, 127860933, 1168122939, -756763680, -302213477, -1206715708, -11024417441, 7142123859],
        [-1409090714, -304254723, -1571317524, 1942005943, -3124725774, 674699340, 3484471452, -4306490677],
        [252309094, 1555086242, 1726913578, -1108235337, 695460930, -4286415947, -4760038189, 3054722943],
        [1281386003, -356669163, 1775041412, -1301218884, 3574326672, 994900912, -4951340071, 3629648952],
        [-45868355, 1849627796, -1278856497, -2101091880, -89316593, -3601665111, 2490237678, 4091325475],
        [1909174205, -75047331, -1755276577, -1957749604, 3333666771, 131042412, 3064941472, 3418485743],
        [32366552, 1318576455, -129014940, -506787508, 296575815, -12082160813, 1182168274, 4643711137],
        [-1662773559, 1865231011, 292487713, 706599161, -4491719546, -5038626303, -790109255, -1908765776],
        [-575407053, 228021805, 1382096071, 1476585330, -2372682339, -940244487, -5699052386, -6088677426],
        [63898034, -1555290526, 1085312680, -525676050, 304006842, 7399585422, -5163577963, 2501002077],
        [1775175543, -1070477247, -958535219, -1295766771, 4749288831, 2863945289, 2564456584, 3466682874],
        [-1405096014, -1584843549, 811393764, 701759591, -4598214505, 5186443149, -2655307920, -2296527140],
        [-1905473242, -2057249530, 769970849, -744969218, -3900789979, 4211498842, -1576245998, 1525063903],
        [-407272587, 754361830, 1912331285, -1523800735, -1118997804, -2072639451, -5254207076, 4186703772],
        [-180926067, -675932970, 1513789794, 892707619, -932755151, 3484738104, -7804266414, -4602308799],
        [-1104831032, -1229028970, -1784843049, 1446703784, -2544456197, 2830487458, 4110542540, -3331798530],
        [-733841441, 413822217, -1646671322, -699908929, -3461107969, -1951761366, 7766401455, 3301067828],
        [1549552058, 1641585353, 22724569, 1481203755, 3920801295, -4153671343, -57499533, -3747860920],
        [-1480979791, 366873311, 745399548, 1078465890, -6751152189, -1672418200, -3397957096, -4916263813],
        [2037486922, -171721979, -1313446916, 633957586, 5958414169, 502182695, 3841036048, -1853941648],
        [-1099335329, 490981372, 1078045757, 1939467659, -3181883663, -1421081962, -3120263755, -5613537831],
        [1591333994, -1997307839, 1002563856, 102335790, 3894678696, 4888271300, -2453704946, -250459691],
        [513664618, -1318262497, 915833973, -2108316852, 1300603237, 3337851996, -2318899507, 5338276428],
        [998841215, -58658935, 704887771, 1532128158, 4791524789, 281391814, -3381405550, -7349746826],
        [1079942582, 1500371515, 125858414, -1698783299, 3152575205, -4379894001, -367406677, 4959098934],
        [-1355622438, -1028015660, -99270086, -585545290, -7700931317, 5839884151, 563927014, 3326327401],
        [-317125956, 1363079512, -1565917595, 229839409, -1310623786, -5633359230, 6471652064, -949884394],
        [-1765725503, -659130721, 451015074, 1127412176, -6479758958, 2418840407, -1655109450, -4137313039],
        [-1557870717, 1483934622, -2010349095, 1164616703, -2866066365, -2730043682, 3698505826, -2142583928],
        [899137582, 568557354, -992813383, -444647487, 7164352285, -4530280193, 7910763571, 3542963061],
        [1693396289, 769388421, 749213662, -1129787384, 5896910856, -2679239917, -2608985390, 3934256578],
        [-2037074858, -1039101228, -748582997, 102000374, -6478654148, 3304727588, 2380771782, -324399049],
        [538416782, 1520133337, 483048679, -490324386, 3230506285, -9120815812, -2898297091, 2941951409],
        [-1626665011, -1416975989, -462143745, -1209091361, -4740885934, 4129751048, 1346909637, 3523875037],
        [-140536780, -1113712398, -379411983, 1613639746, -646835205, 5125977604, 1746283269, -7426945425],
        [-208914876, -1429799937, 888230548, -1020458524, -983548029, 6731339273, -4181690750, 4804205373],
        [-1565412100, 621616524, -792555879, 1828265017, -4241828515, -1684406743, 2147604536, -4954086328],
        [-477138999, -112378589, -925512331, 1427923127, -2806805958, 661075481, 5444395721, -8399864921],
        [-340627647, -1097230288, 1934815524, 2001362225, -692858968, 2231838349, -3935541637, -4070901990],
        [915285971, -1206501469, -414523989, 386319276, 6457930642, 8512643101, 2924733095, -2725730722],
        [-1760353665, 407675520, -1157311902, 1163020859, -5451169249, -1262421468, 3583770226, -3601448771],
        [-771830913, -937378803, 1763846562, -1415924026, -2160380656, 2623754762, -4937065786, 3963218919],
        [-39831801, -1256533957, -1124033316, -251807784, -252729827, 7972614876, 7131908124, 1597701736],
        [733180603, 419645281, -1245106920, 1291187399, 3440450081, -1969185539, 5842664394, -6058897049],
        [-2032675318, 301541253, -809498577, -1924649795, -4369040048, -648133914, 1739939316, 4136849578],
        [-1858751883, 1313416770, -2084055242, -391069462, -3543515559, -2503891349, 3973032788, 745532922],
        [985530434, -307565047, 377305141, 273729987, 14168081895, 4421585193, -5424175604, -3935169061],
        [891014768, -1130916102, -514218511, -623127979, 6030377001, 7654026282, 3480224564, 4217322505],
        [535724500, 1165861852, 977380780, 1013628117, 2723204628, -5926330402, -4968239951, -5152493081],
        [-169804097, -1192627330, -16125327, 868474229, -1420107654, 9974195146, 134859528, -7263234056],
        [-1567253124, 413037465, 1274892434, -1127371825, -5234414100, -1379489438, -4257968818, 3765269876],
        [814791135, -942061011, 1534085580, 1073843419, 2971624344, 3435790245, -5594962756, -3916413800],
        [590281066, 1353553268, -905504145, 685071032, 3138154710, -7195994937, 4813998383, -3642093588],
        [1312910394, -755396565, 1594392144, -1136209775, 3952550230, 2274140627, -4799958218, 3420588509],
        [2144873624, -795136238, -2126807682, 1572607454, 3235384368, 1199404630, 3208133221, -2372162871],
        [-590123107, -1754650618, 447914014, 1855762238, -1539392234, 4577172970, -1168426293, -4840932244],
        [-31865987, 992546027, -1277539359, 1747710253, -103622153, -3227571644, 4154315968, -5683222642],
        [-390407643, -869734407, 840933720, -1403829775, -2007868549, 4473048602, -4324926518, 7219903871],
        [1492508568, -931906763, -299475878, -1352318791, 5490479944, 3428198338, 1101679640, 4974764875],
        [1446978098, 1663040365, 1236493751, -386361177, 4082823786, -4692469615, -3488916732, 1090164810],
        [-559729036, -1287568922, -941516039, 330238052, -3480428521, 8006180332, 5854402871, -2053439899],
        [-900209058, -1498558971, -121473675, 528638563, -4956593497, 8251136315, 668839779, -2910708841],
        [1306819952, -359544618, -705415357, -1206168873, 6361404424, 1750209522, 3433856642, 5871449998],
        [-1451923997, -2113262610, 21146881, 185383622, -4052682168, 5898643257, -59026222, -517451947],
        [-1274927871, 427971506, -1714857914, 563978743, -4641082212, -1557932012, 6242546533, -2053035134],
        [797756754, -1519903515, 1638206900, -257693765, 2583274994, 4921711692, -5304798609, 834457190],
        [-863757162, -1308653882, -1047061543, -1135374530, -3289284634, 4983501492, 3987328379, 4323634188],
        [1804650277, -993006817, 1506409466, 1701088607, 3539298316, 1947494980, -2954385431, -3336192125],
        [-733887401, 1794133346, 522029768, 701229663, -2993941091, -7319282957, -2129654182, -2860711737],
        [373124143, 1771488372, -91874524, -983837528, 1618076613, -7682172165, 398419726, 4266474108],
        [353645863, -2132334965, -1541785104, -1339278263, 737741359, 4448268340, 3216321065, 2793871129],
        [1131442568, 730751799, -1229522501, -124496315, 6246340680, -4034252218, 6787809326, 687305232],
        [-872721849, 1152740037, 1816873723, -919375873, -2581298746, -3409524370, -5373870115, 2719289990],
        [-137043328, -1913951020, 1660248443, 809822908, -356346513, 4976745538, -4317056155, -2105739646],
        [1136973146, -1930767526, -1299989703, 1817022621, 2094807278, 3557327523, 2395155858, -3347759113],
        [395634477, -2121487810, 1762994458, 744348410, 877242568, 4703986942, -3909097602, -1650447947],
        [-560528006, -237290548, -1252435762, -2142750488, -1583333393, 670278817, 3537777495, 6052665281],
        [2039674558, -1188567296, -1513854109, -1796397311, 3392189112, 1976709973, 2517695485, 2987593964],
        [-375810586, -2034070669, -1233073158, -915673296, -1044425310, 5652940519, 3426866787, 2544772291],
        [-1621070996, -1095249474, 2144747435, 1901425469, -2483099814, 1677664811, -3285249055, -2912536984],
        [-1832290690, 624807464, 520788126, 968802920, -6817948992, -2324906983, -1937851291, -3604913198],
        [-1839999644, 1593439914, -1509663877, -1197998925, -3521343320, -3049483741, 2889155346, 2292699091],
        [1774413488, 1032020596, -918961855, 1454203101, 4563366920, -2654110037, 2363350007, -3739862422],
        [-1624971851, 313422821, 1043592923, 313304244, -7635083977, -1472646777, -4903420081, -1472089631],
        [2134519575, -1192871027, 776575067, 1335275829, 4707023497, 2630508532, -1712496400, -2944538329],
        [-1707391457, -1132336097, -1960409795, -1865246993, -2734077181, 1813230511, 3139240075, 2986854139],
        [2125854238, 1844350754, 230450686, -683825817, 4645450742, -4030304818, -503584531, 1494307132],
        [1882765146, 1940951615, -4153639, 1696935814, 3407759819, -3513075935, 7517987, -3071413179],
        [1064942902, -760137705, 1994767220, -542069116, 3282410762, 2342927662, -6148353473, 1670787698],
        [1167464866, 1704325491, 1099221300, 121346978, 3922246335, -5725897717, -3692973417, -407680568],
        [817458602, 2105252000, -488102911, -1898924613, 1685893803, -4341787208, 1006643848, 3916265888],
        [-704885228, 1118958664, 1091544130, 1929646125, -1951225291, -3097441056, -3021553621, -5341542385],
        [161874173, -1969262594, 920880076, -1635854562, 401986470, 4890322549, -2286846160, 4062361452],
        [-934999222, 1979038886, 2063804927, 623657150, -1827268390, -3867634448, -4033292668, -1218812775],
        [729668571, 1914610355, -1463800164, 508571164, 2039548456, -5351663412, 4091571823, -1421543388],
        [1305449265, 359304664, -1234037985, -1130129498, 5197392853, -1430501777, 4913082703, 4499391232],
        [538730492, -1356810909, -1803437097, -859254917, 1623331151, 4088414240, 5434211841, 2589152265],
        [-980940657, -1740707645, -1259525638, 1451569963, -2354372596, 4177902454, 3023009216, -3483938114],
        [66516950, 2010313358, 47287752, -2126834843, 143152162, -4326426627, -101768706, 4577194326],
        [598659951, -1152211847, -1032556443, -935489740, 3044503542, 5859608687, 5251097460, 4757461765],
        [-1448256891, -760591167, -931182025, -2142034276, -3285505945, 1725472060, 2112473345, 4859404703],
        [141498133, -1337037528, 1333350836, 1653879613, 412948692, 3902015435, -3891256179, -4826688588],
        [467828053, 925866791, 1327921183, -1466745099, 1729159672, -3422136629, -4908187403, 5421300534],
        [964699970, 97882028, -255454582, -1352217370, 6279366804, -637127787, 1662789543, 8801771670],
        [2056731999, -244224090, 139940833, -1137901992, 6769928598, 803886774, -460628535, 3745512415],
        [-532684013, 143415371, -2002049369, 1283508022, -1648729232, -443890015, 6196614199, -3972631323],
        [2025299731, -1039431890, 998191831, 1866729686, 3866183585, 1984217175, -1905492216, -3563482264],
        [-1646775038, -428785370, -790505675, 174569565, -8554433559, 2227393465, 4106406837, -906829233],
        [-2003290720, 98251931, 1252691566, -1676893158, -4397196791, -215661697, -2749641517, 3680758434],
        [-1679992737, 1607885495, -1116663597, 1843444240, -3082733299, -2950418801, 2049042224, -3382661614],
        [-185297875, -1420290827, 857708598, -787481310, -1003166767, 7689179148, -4643468043, 4263271122],
        [-161140428, 1702675496, 86113689, 355716404, -971721800, -10267608930, -519289603, -2145069295],
        [22374642, -1715354827, -1228182569, 1793224758, 53833007, 4127114464, 2954986318, -4314468190],
        [-314241394, -1983667035, -1789127649, 296288048, -791638457, 4997263697, 4507179124, -746410300],
        [-865978244, 1133794980, -203281241, 2137861563, -2403194699, -3146418637, 564130109, -5932825232],
        [-1288993575, 1993139259, -2117237894, -1045992168, -2120947037, -3279568562, 3483764019, 1721105545],
        [833350845, 2049319144, -337600817, -2193800, 3069511460, -7548331697, 1243497361, 8080503],
        [2092666861, 1779595987, 981917073, -1792986589, 3292307232, -2799765623, -1544809994, 2820832510],
        [274062340, -1132975167, -899223974, -54174588, 2329447936, 9629950122, 7643134881, 460467798],
        [1066345738, -1108038419, 1440480544, -565490623, 4132822347, 4294410130, -5582851763, 2191664674],
        [576664600, 334279231, -121213495, 634669386, 12343698072, -7155358416, 2594615283, -13585309860],
        [-1330857438, -542959170, -1311397525, 1793244379, -3506402062, 1430531249, 3455131146, -4724650145],
        [313661559, 1696584674, -1660731868, -445207849, 975225281, -5274960280, 5163488020, 1384224292],
        [-1940955473, -1980185250, -2086302118, 488807903, -2915652860, 2974582812, 3133988812, -734274526],
        [449966867, -113421483, -752626816, 745991482, 6202283859, 1563386740, 10374108617, -10282648050],
        [-355953274, -1703975315, -959779129, -1207588379, -1213783183, 5810472142, 3272799695, 4117817067],
        [-1183270621, -528054818, -1521157921, 2006467900, -2722037423, 1214755907, 3499325272, -4615749445],
        [584150084, 639634804, -367052522, 87369683, 12070533341, -13217036921, 7584557164, -1805355679],
        [1032397208, -569552710, 2043444687, -1544026453, 2395542532, 1321572482, -4741545813, 3582711198],
        [-567726233, 2090271039, 2142107990, 1639083077, -875148763, -3222148297, -3302054845, -2526643027],
        [-1847412521, 678411109, 478612598, -1461324553, -5463338861, -2006259963, -1415397360, 4321563878],
        [-1963871331, 115140364, -142430222, -1887254856, -4861341255, -285016942, 352569898, 4671685841],
        [586008926, 627172325, -862463095, 1201070960, 3698030854, -3957793995, 5442605043, -7579402413],
        [-1042384045, 1707917154, -317190558, 2014293060, -2356002767, -3860244754, 716916031, -4552717443],
        [31276886, -2110186670, 1157659298, -1327626075, 76351039, 5151246360, -2826000339, 3240911851],
        [1722549515, 1216267821, 1072664271, -582722105, 5352410466, -3779261239, -3333047567, 1810669514],
        [-1341396819, 2140806171, 352060944, 1373856666, -2947929251, -4704756298, -773708973, -3019264840],
        [-1667871874, 2042419108, -723139267, 1997040454, -2683688380, -3286353414, 1163566865, -3213336914],
        [-1586882108, 1898634690, 343493952, 733503184, -4318145232, -5166470964, -934698780, -1995972644],
        [135974916, -219044212, 629527460, 622090544, 2951729865, 4754989827, -13665719085, -13504279257],
        [-127416035, -372226931, 27496715, -1081606297, -1773338344, 5180543324, -382691072, 15053473606],
        [-657994966, -1344491124, 733843066, -1475329568, -2449255354, 5004600726, -2731584817, 5491620804],
        [-1310873377, -969904782, -188160146, 1684447506, -4371277204, 3234273224, 627444398, -5617008564],
        [829356685, 1361749762, 1516137568, 541467449, 2979892184, -4892789250, -5447507172, -1945501433],
        [851787997, -1402500153, 1987573701, 1313509733, 1877645755, 3091612546, -4381324150, -2895445795],
        [1489090614, 1300667750, -848850234, 1018236440, 4847608268, -4234213607, 2763359982, -3314782418],
        [-2057030380, 1436418301, -669931167, 610573756, -5332212210, -3723468199, 1736588425, -1582722778],
        [-708758994, 821901004, -1179224614, 44379838, -5086481302, -5898456492, 8462825870, -318496440],
        [-1691234413, 1564313416, 1329133948, 1308532779, -3550767027, -3284294864, -2790532738, -2747280335],
        [-4, -1, -2, 2, -2951479051793528259, 737869762948382065, 1475739525896764129, -1475739525896764129],
        [-2, 1, 2, -2, -2837960626724546402, -1418980313362273201, -2837960626724546402, 2837960626724546402],
        [-4, 1, 1, -3, -2732850973882896536, -683212743470724134, -683212743470724134, 2049638230412172402],
        [-4, -4, -4, 1, -1505856659078330744, 1505856659078330744, 1505856659078330744, -376464164769582686],
        [2, -1, 1, 3, 2459565876494606882, 1229782938247303441, -1229782938247303441, -3689348814741910323],
        [-1, -3, -3, -3, -658812288346769701, 1976436865040309102, 1976436865040309102, 1976436865040309102],
        [2, -2, 2, -1, 2837960626724546402, 2837960626724546402, -2837960626724546402, 1418980313362273201],
        [0, 1, 0, -4, 0, -1085102592571150095, 0, 4340410370284600380],
        [1, -2, -1, -1, 2635249153387078802, 5270498306774157605, 2635249153387078802, 2635249153387078802],
        [1, -2, -1, -3, 1229782938247303441, 2459565876494606882, 1229782938247303441, 3689348814741910323],
        [-1, 2, 3, -2, -1024819115206086201, -2049638230412172402, -3074457345618258603, 2049638230412172402],
        [-4, 1, -4, 0, -2235968978631460802, -558992244657865200, 2235968978631460802, 0],
        [0, -2, -1, -4, 0, 1756832768924719202, 878416384462359601, 3513665537849438403],
        [2, -2, 2, -4, 1317624576693539401, 1317624576693539401, -1317624576693539401, 2635249153387078802],
        [0, 0, 3, 1, 0, 0, -5534023222112865485, -1844674407370955162],
        [3, 1, 0, -1, 5030930201920786804, -1676976733973595601, 0, 1676976733973595601],
        [0, -3, -3, 1, 0, 2912643801112034466, 2912643801112034466, -970881267037344822],
        [1, 2, -4, 1, 838488366986797801, -1676976733973595601, 3353953467947191203, -838488366986797801],
        [2, -1, 3, -1, 2459565876494606882, 1229782938247303441, -3689348814741910323, 1229782938247303441],
        [-3, 3, -4, 3, -1286982144677410578, -1286982144677410578, 1715976192903214104, -1286982144677410578],
        [2491933158558666309, 1505236046792678915, 820422153625837455, -4291271922756059604, 2, -1, -1, 3],
        [-490689298822291608, -3680350868717860604, -4194482578730869345, 1750413935993555309, 0, 2, 2, -1],
        [2428963277197347362, -2468957921930597656, 3661004993475241848, -3724109716297608290, 1, 1, -2, 2],
        [-3645750070275888149, -1248628549332563495, -1562171034336119539, 1389291677790957844, -3, 1, 1, -1],
        [1739620894994660808, 972119259877355613, -3627172304135704806, -3571837727664522881, 1, -1, 2, 2],
        [1295127922682022627, 3459017933040737467, 3763845588020125917, -914555778197169835, 1, -2, -2, 1],
        [-192230463363402100, -2721999196093576396, 3374309510991961100, -1690506745091144600, 0, 2, -3, 1],
        [-966377394807992533, 1648592953179255565, -4139915034556922315, 4039087390994466869, 0, -1, 2, -2],
        [-1987681804605448157, -3131622136105499782, -4292575401026249959, -4602463048875476933, -1, 1, 1, 2],
        [1833818663659823409, 3504491680422233747, -138492861842940961, 2085592572910686701, 2, -3, 0, -2],
        [3695887580253971224, 3260699493844721751, 1392186966300117052, 2828607883817251299, 2, -2, -1, -2],
        [-1162591581791874351, -1054303647562257586, 2346461886527084924, 2279670776326214068, -2, 1, -3, -3],
        [-4431223015145104048, -2236932186104676944, -168792288287218827, 4591163152166267503, -2, 1, 0, -2],
        [-958216797062795729, -4015305486711535705, 920228593255674066, 1372691081906688556, -1, 4, -1, -1],
        [3592109532658973100, 2494720099677763868, -472215316339354504, -4361541460697987187, 2, -1, 0, 2],
        [4412596840870554214, -960450703871635639, 1281540783147861728, 944820969768914723, 4, 1, -1, -1],
        [-2985632461412264862, -4078278572850246235, 3365350978623860426, 2614966913730411472, -1, 2, -1, -1],
        [-1990068280754779598, -3976159421919817476, 615154071853181196, 4053539372573511614, -1, 2, 0, -2],
        [-2607705546717523370, 3082095800802446630, -4447683772732155010, 155790831344429997, -1, -2, 2, 0],
        [-3086401581215379765, 2291119947861396072, -3227309856856252345, 694880519642593184, -2, -2, 2, 0],
        [-1442366804, -1709231711, -1249992961, -2027386503, -2492532569, 2953697835, 2160094199, 3503496388],
        [-1417529468, -1088345008, 657813347, 1080030420, -5455545213, 4188636309, -2531679614, -4156636543],
        [-393217171, 239023374, 1690204086, 2104260754, -967600877, -588171736, -4159134128, -5178015359],
        [674719932, 1208435795, 1595468950, -93076193, 2784583108, -4987239508, -6584533340, 384127373],
        [-1104871637, -146620951, 2095120667, 2090318703, -2037883494, 270435412, -3864351008, -3855494012],
        [-682630647, -1644125740, -2142483926, -623331667, -1545464663, 3722273889, 4850548703, 1411212739],
        [1873339221, -1258737972, -2133114333, -1771411398, 2703590186, 1816601921, 3078495828, 2556488658],
        [-1303433395, 243323020, 654992708, -1917960031, -4099080392, -765210270, -2059842702, 6031664055],
        [651169058, 879470975, 1818075685, -613077746, 2462093664, -3325311436, -6874209655, 2318069042],
        [-929692067, -140632214, -1409555697, -1222484131, -3928555259, 594262814, 5956292027, 5165792667],
        [765863778, -1667732701, -605385472, -2110283239, 1725484657, 3757387763, 1363928382, 4754450407],
        [-1348112128, 1645269558, 125777858, 1893387382, -3060690941, -3735343320, -285560186, -4298658463],
        [-1472070748, 863109812, -577177900, -618472407, -7485655155, -4389016236, 2935018394, 3145005883],
        [-891886602, -1486553659, 802039125, 1896287053, -2271027819, 3785239857, -2042247479, -4828551792],
        [942993955, -1480137742, -1608367329, 781119492, 2771238102, 4349777733, 4726614419, -2295527015],
        [715697302, -1698165022, -772256820, -1849846354, 1780651766, 4225027169, 1921371600, 4602409661],
        [-1839837464, -715585751, 996275461, -1278027018, -5202989541, 2023648964, -2817428661, 3614211221],
        [-98790589, -1781817548, -1597558434, -302559511, -312671495, 5639439569, 5056260814, 957598650],
        [-993107221, 1205394348, 1153834360, 373757656, -4684999622, -5686467630, -5443232540, -1763207879],
        [-1787671759, -503517110, 292600954, 1946725287, -4502154144, 1268080469, -736899596, -4902721808],
    ];

    #[test]
    fn golden_mul() {
        for row in QUAT_MUL_GOLDEN {
            let p = Quat::from_raws(row[0], row[1], row[2], row[3])
                .mul(Quat::from_raws(row[4], row[5], row[6], row[7]));
            assert_eq!(p, Quat::from_raws(row[8], row[9], row[10], row[11]), "mul golden {:?}", row);
        }
    }

    #[test]
    fn golden_dot() {
        for row in QUAT_DOT_GOLDEN {
            let p = Quat::from_raws(row[0], row[1], row[2], row[3])
                .dot(Quat::from_raws(row[4], row[5], row[6], row[7]));
            assert_eq!(p.raw(), row[8], "dot golden {:?}", row);
        }
    }

    #[test]
    fn golden_norm() {
        for row in QUAT_NORM_GOLDEN {
            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).norm();
            assert_eq!(p.raw(), row[4], "norm golden {:?}", row);
        }
    }

    #[test]
    fn golden_norm_squared() {
        for row in QUAT_NORM_SQUARED_GOLDEN {
            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).norm_squared();
            assert_eq!(p.raw(), row[4], "norm^2 golden {:?}", row);
        }
    }

    #[test]
    fn golden_inverse() {
        for row in QUAT_INV_GOLDEN {
            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).inverse();
            assert_eq!(p, Quat::from_raws(row[4], row[5], row[6], row[7]), "inverse golden {:?}", row);
        }
    }

    #[test]
    fn norm_rail_corner_overflow() {
        // the determinism sweep's catch: sigma = 4*(2^63-1)^2 = 2^128 -
        // 2^35 + 4 puts the floor root at 2^64-1 with remainder > f, so
        // the rounded root is 2^64 itself — the bare `+` panicked in
        // debug and wrapped to a wrong ZERO in release; the rail fold
        // answers MAX
        let all_max = Quat::new(Fix::MAX, Fix::MAX, Fix::MAX, Fix::MAX);
        assert_eq!(all_max.norm(), Fix::MAX);
        // the same fold one raw inside the corner (all four raws in the
        // top band the lerp rails can actually produce)
        let q = Quat::from_raws(i64::MAX, i64::MAX, i64::MAX, i64::MAX - 1);
        assert_eq!(q.norm(), Fix::MAX);
        // the degenerate clients survive the corner: MAX / MAX is
        // exactly 1 per component, and slerp's nlerp branch normalizes
        // the rail-scale lerp without panicking (debug == release)
        let n = all_max.normalize();
        assert_eq!(n.w(), Fix::ONE);
        assert_eq!(n.x(), Fix::ONE);
        let h = Fix::ONE.div(Fix::from_i32(2));
        let _ = crate::slerp(all_max, all_max.neg(), h);
        // and the mirror corner via MIN (magnitude 2^63 rides the
        // unsigned register exactly; MIN / MAX is negative one)
        let all_min = Quat::new(Fix::MIN, Fix::MIN, Fix::MIN, Fix::MIN);
        assert_eq!(all_min.norm(), Fix::MAX);
        assert_eq!(all_min.normalize().w(), Fix::from_i32(-1));
    }
// ==== quat golden section end ====
}
