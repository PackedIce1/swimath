//! Trigonometric functions: [`sin`], [`cos`], [`tan`], and the inverse
//! family [`asin`], [`acos`], [`atan`], [`atan2`].
//!
//! Shared forward pipeline for `sin`/`cos`/`tan`:
//!
//! 1. work on the magnitude of the raw input (exact odd symmetry for
//!    `sin`/`tan`, exact even symmetry for `cos`; the `x = -2^31` corner
//!    stays representable);
//! 2. `n = round(x * 2/pi)` from the two-limb `2/pi` constant;
//! 3. `r = x - n*(pi/2)` against the four-limb (128-fractional-bit) `pi/2`
//!    constant, computed exactly in 2^-64 units (`r64`), then rounded to
//!    Q31.32 (`r`);
//! 4. minimax polynomial on `[-pi/4, pi/4]` (Horner over `r^2`, Q1.62
//!    coefficients, 128-bit intermediate products);
//! 5. quadrant mirror by `n & 3` and re-application of the sign.
//!
//! `tan` additionally evaluates the polynomial products *unrounded* and
//! applies the first-order argument correction
//! `sin(r + r_lo) ~= sin(r) + r_lo*cos(r)` before one round-half-up
//! division, so no sub-ulp information of `r` is lost near the poles.
//! `tan` saturates at the i64 limits exactly at the poles (odd multiples
//! of pi/2) and wherever |tan| leaves the Q31.32 range.
//!
//! The inverse family shares the same minimax-in-x^2 polynomial machinery
//! (`poly_eval`, Q1.62 coefficients, round-half-up narrowing) plus three
//! integer-only helpers: `isqrt`/`sqrt_rhu` (restoring digit-by-digit
//! square root, used to keep asin away from its branch points), and
//! `div_rhu32` (round-half-up Q31.32 division for atan's reciprocal and
//! atan2's magnitude quotient). `asin`/`acos`/`atan` are exactly
//! odd/even-complement as documented on each function, and `atan2`'s
//! quadrant selection never rounds: only the atan core carries error.
//!
//! Every intermediate bound below was proven during codegen (see
//! `codegen/gen_sin_coeffs.py`, which runs the identical pipeline on
//! 32,303 audit points with debug assertions enabled).

use crate::consts::{
    ASIN_COEFFS, ATAN_COEFFS, COS_COEFFS, HALF_PI_0, HALF_PI_1, HALF_PI_2, HALF_PI_3,
    PH_LIMBS, SIN_COEFFS,
};
use crate::fix::Fix;

// ---------- software 128-bit integer arithmetic (no i128, no floats) ------

/// 128-bit two's complement integer: value = `hi * 2^64 + lo`
/// (`hi: i64`, `lo: u64`). Every operation is exact two's-complement
/// arithmetic built from 32-bit limbs, so results are identical on all
/// targets, including those without native wide multiply.
#[derive(Copy, Clone)]
pub(crate) struct Wide(pub(crate) i64, pub(crate) u64);

/// Wraps an `i64` into canonical `Wide` form.
pub(crate) const fn wn(x: i64) -> Wide {
    Wide(x >> 63, x as u64)
}

/// 64x64 -> 128-bit unsigned multiply from 32-bit limbs. The 32x32
/// products never overflow `u64` (max (2^32-1)^2 < 2^64) and the carry
/// sums are bounded (mid < 2^34, hi < 2^64), so this is overflow-free.
pub(crate) const fn mul_u64(a: u64, b: u64) -> (u64, u64) {
    let a0 = a & 0xFFFF_FFFF;
    let a1 = a >> 32;
    let b0 = b & 0xFFFF_FFFF;
    let b1 = b >> 32;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 32) + (p01 & 0xFFFF_FFFF) + (p10 & 0xFFFF_FFFF);
    let hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    (hi, (p00 & 0xFFFF_FFFF) | ((mid & 0xFFFF_FFFF) << 32))
}

impl Wide {
    /// Exact two's-complement negation.
    const fn neg(self) -> Wide {
        let lo = (!self.1).wrapping_add(1);
        let carry = (self.1 == 0) as u64;
        Wide((!self.0).wrapping_add(carry as i64), lo)
    }

    pub(crate) const fn add_wide(self, o: Wide) -> Wide {
        let (lo, carry) = self.1.overflowing_add(o.1);
        Wide(self.0.wrapping_add(o.0).wrapping_add(carry as i64), lo)
    }

    const fn add_i64(self, x: i64) -> Wide {
        self.add_wide(wn(x))
    }

    pub(crate) const fn sub_wide(self, o: Wide) -> Wide {
        self.add_wide(o.neg())
    }

    /// `self * 2^32` as a bit shift; bits dropped at the top keep the
    /// two's-complement value of the truncated 128-bit integer.
    pub(crate) const fn shl32(self) -> Wide {
        Wide((((self.0 as u64) << 32) | (self.1 >> 32)) as i64, self.1 << 32)
    }

    /// Arithmetic shift right by `s` (1..=64) with round-half-up (toward
    /// +infinity): `(self + 2^(s-1)) >> s`. This is the single rounding
    /// rule used by every narrowing step of the library; Python's integer
    /// `>>` in the codegen simulator behaves identically, which is what
    /// makes the generated golden vectors bit-exact.
    pub(crate) const fn rnd_shr(self, s: u32) -> Wide {
        let lo = self.1.wrapping_add(1u64 << (s - 1));
        let hi = self.0.wrapping_add((lo < self.1) as i64);
        if s >= 64 {
            return Wide(hi >> 63, hi as u64);
        }
        Wide(hi >> s, ((hi as u64) << (64 - s)) | (lo >> s))
    }

    /// Low 64 bits as `i64`. Only valid when the value fits (|v| < 2^63),
    /// which every call site guarantees by the bounds proven in codegen;
    /// the debug assert turns a broken bound into a loud failure.
    pub(crate) const fn low_i64(self) -> i64 {
        debug_assert!(self.0 == 0 || self.0 == -1, "wide value does not fit i64");
        self.1 as i64
    }
}

/// Signed 64x64 -> 128-bit multiply (magnitudes + sign; `i64::MIN` handled
/// by `unsigned_abs`, whose magnitude 2^63 fits `u64`).
pub(crate) const fn mul_wide(a: i64, b: i64) -> Wide {
    let neg = (a < 0) != (b < 0);
    let (hi, lo) = mul_u64(a.unsigned_abs(), b.unsigned_abs());
    let w = Wide(hi as i64, lo);
    if neg {
        w.neg()
    } else {
        w
    }
}

/// Non-negative 64 x signed 64 -> 128-bit multiply.
pub(crate) const fn mul_u64_i64(a: u64, b: i64) -> Wide {
    let neg = b < 0;
    let (hi, lo) = mul_u64(a, b.unsigned_abs());
    let w = Wide(hi as i64, lo);
    if neg {
        w.neg()
    } else {
        w
    }
}

/// Round-half-up arithmetic shift for values that fit in `i64`
/// (mirror of `Wide::rnd_shr` at 64-bit width).
pub(crate) const fn rnd64(v: i64, s: u32) -> i64 {
    if s >= 64 {
        // (v + 2^63) >> 64 via the 128-bit path; for the bounded values used
        // here the result is 0 or 1.
        return wn(v).rnd_shr(64).low_i64();
    }
    (v + (1i64 << (s - 1))) >> s
}

/// Restoring shift-subtract division `(hi:lo) / d -> (quotient, remainder)`.
/// Callers guarantee `hi < d` (else the quotient would not fit 64 bits) and
/// `d != 0`; `rem < d <= 2^63` keeps `rem << 1` inside `u64`.
pub(crate) const fn udiv128_64(hi: u64, lo: u64, d: u64) -> (u64, u64) {
    let mut q = 0u64;
    let mut rem = hi;
    let mut l = lo;
    let mut i = 0;
    while i < 64 {
        let carry = l >> 63;
        l = l << 1;
        rem = (rem << 1) | carry;
        q = q << 1;
        if rem >= d {
            rem -= d;
            q |= 1;
        }
        i += 1;
    }
    (q, rem)
}

/// Saturate a non-negative magnitude to the i64 range with a sign; the
/// sign is resolved *before* saturating so `i64::MIN` never needs to be
/// negated. A magnitude of exactly `2^63` with `negative == false` is the
/// positive rail (`i64::MAX`); with `negative == true` it is the exact,
/// representable `i64::MIN`.
pub(crate) const fn sat_i64(qmag: u64, negative: bool) -> i64 {
    if negative {
        if qmag >= 1u64 << 63 {
            i64::MIN
        } else {
            -(qmag as i64)
        }
    } else if qmag > i64::MAX as u64 {
        i64::MAX
    } else {
        qmag as i64
    }
}

/// Round-half-up division `floor((2*num + den) / (2*den))` with saturation;
/// `den != 0` and `|num| < 2^97`. Returns the saturated Q31.32 raw value
/// with the input sign bit `neg` folded in.
///
/// Callers must keep `|den| <= 2^62` so the doubled divisor stays inside
/// the restoring divider's `d <= 2^63` invariant (tan's divisors are the
/// halved cos/sin magnitudes, |.| < 2^62). `Fix::div` handles the full
/// domain with its own magnitude-based wrapper instead.
const fn div_half_up(num: Wide, den: i64, neg: bool) -> i64 {
    // M = 2*num + den, D = 2*den; floor(M/D) is invariant under negating both.
    let m0 = num.add_wide(num).add_i64(den);
    let (m, d) = if den < 0 {
        (m0.neg(), den.unsigned_abs() << 1)
    } else {
        (m0, (den as u64) << 1)
    };
    let negative = m.0 < 0;
    let (mhi, mlo) = if negative {
        let w = m.neg();
        (w.0 as u64, w.1)
    } else {
        (m.0 as u64, m.1)
    };
    if mhi >= d {
        // quotient >= 2^64: saturate (this is the pole / overflow case)
        return sat_i64(u64::MAX, negative != neg);
    }
    let (q, _) = udiv128_64(mhi, mlo, d);
    if negative {
        // floor(M/D) = -ceil(|M|/D), NOT -floor(|M|/D)
        let (lo2, carry) = mlo.overflowing_add(d - 1);
        let hi2 = mhi.wrapping_add(carry as u64);
        if hi2 >= d {
            return sat_i64(u64::MAX, !neg);
        }
        let (q2, _) = udiv128_64(hi2, lo2, d);
        sat_i64(q2, !neg)
    } else {
        sat_i64(q, neg)
    }
}

// --------------------------- inverse-trig helpers --------------------------

/// atan(1) = pi/4 as a Q31.32 raw value: half of the canonical `pi/2`
/// constant with the library's round-half-up rule, so every angle constant
/// derives from the same truncated `pi/2`.
const PI_OVER_4: i64 = rnd64(HALF_PI_0, 1);

/// Floor square root via the classic restoring digit-by-digit method: 32
/// two-bit steps of shifts, adds and subtracts only — no division, no
/// floats, bit-identical on every target.
const fn isqrt(n: u64) -> u64 {
    let mut rem = n;
    let mut root = 0u64;
    let mut bit = 1u64 << 62;
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// `round_half_up(sqrt(n))` for `n < 2^63`. A tie at `r + 0.5` cannot occur
/// for integer `n` (`r^2 + r + 1/4` is never an integer), so `n - r^2 > r`
/// is the exact half-up test; `r < 2^32` keeps `r * r` inside `u64`.
const fn sqrt_rhu(n: u64) -> u64 {
    let r = isqrt(n);
    if n - r * r > r {
        r + 1
    } else {
        r
    }
}

/// `round_half_up((a * 2^32) / b)` as a Q31.32 raw value, for `0 <= a <= b`.
/// The 128-bit dividend `a << 32` goes through the restoring `udiv128_64`;
/// the half-up bump tests `2*rem >= b` (safe: `rem < b <= 2^63`, so the
/// doubling cannot wrap). Unlike [`div_half_up`] this takes the divisor as a
/// plain magnitude, so `b = 2^63` (the `i64::MIN` corner) is representable.
const fn div_rhu32(a: u64, b: u64) -> i64 {
    debug_assert!(a <= b && 0 < b && b <= 1u64 << 63, "div_rhu32 precondition");
    let (q, rem) = udiv128_64(a >> 32, a << 32, b);
    let q = q + ((rem * 2 >= b) as u64);
    debug_assert!(q <= 1u64 << 32, "quotient out of Q31.32 range");
    q as i64
}



/// Schoolbook product of the two-limb input magnitude by the six-limb 2/pi
/// constant (32-bit limbs, little-endian), returned exactly as eight limbs.
/// Only `u32 * u32 -> u64` multiplies, additions and shifts — the same
/// primitive set as the rest of the core, bit-identical on every target.
/// The accumulator cannot overflow: the maximum inner term is
/// `(2^32-1)^2 + 2*(2^32-1) = 2^64 - 1`.
const fn mul_2x6(x: [u32; 2], c: [u32; 6]) -> [u32; 8] {
    let mut r = [0u32; 8];
    let mut i = 0;
    while i < 2 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 6 {
            let cur = r[i + j] as u64 + x[i] as u64 * c[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 6;
        while carry != 0 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    r
}

/// Largest |r| the codegen audit allows after range reduction
/// (0.80 * 2^32 + 8).
const R_LIMIT: i64 = 3_435_973_844;



struct Reduced {
    /// quadrant index round(x * 2/pi), >= 0
    n: i64,
    /// reduced argument in Q31.32, |r| <= pi/4 + eps
    r: i64,
    /// UNROUNDED reduced argument * 2^64 (|value| < 2^63.7); keeps the
    /// sub-ulp residue that tan needs near its poles
    r64: Wide,
    /// sign of the input
    neg: bool,
}

/// Range reduction on the magnitude; exact mirror of `reduce_sim` in
/// `codegen/gen_sin_coeffs.py`.
fn reduce(v: i64) -> Reduced {
    let neg = v < 0;
    let mag = v.unsigned_abs(); // <= 2^63, exact for i64::MIN too
    let xw = Wide(0, mag);

    // n = round_half_up(x * 2/pi), exact for EVERY input (Payne-Hanek style):
    // the magnitude (two 32-bit limbs) times the 192-fractional-bit 2/pi
    // constant is an exact 256-bit product; the integer part sits in bits
    // 224..256 and the half-up bump is the remainder against 2^224. A
    // truncated two-limb constant leaves a one-sided capture window of
    // ~0.5 raw units around every half-integer of x*2/pi (~1.2e9 misrounded
    // inputs domain-wide); this path has none -- the constant's error
    // contributes |x|*2^-193 <= 2^-162, and the closest half-integer
    // approach in the whole domain is 2^-62.4 (convergent search in
    // codegen), a 99-bit margin.
    let xl = [mag as u32, (mag >> 32) as u32];
    let prod = mul_2x6(xl, PH_LIMBS);
    let n = prod[7] as i64 + ((prod[6] & 0x8000_0000) != 0) as i64;
    debug_assert!((0..(1i64 << 32)).contains(&n), "n out of range");

    // r = x - n*(pi/2) against the four-limb constant; exact in 2^-64 units
    // up to the dropped 2^-128 tail, which contributes < 2^-97 * n.
    let r_hi_w = xw.sub_wide(mul_wide(n, HALF_PI_0));
    let r_hi = r_hi_w.low_i64();
    debug_assert!(r_hi.abs() < (1i64 << 33), "r_hi out of range");
    let r64_w = r_hi_w
        .shl32()
        .sub_wide(mul_wide(n, HALF_PI_1))
        .sub_wide(wn(rnd64(n * HALF_PI_2, 32)))
        .sub_wide(wn(rnd64(n * HALF_PI_3, 64)));
    debug_assert!(r64_w.0.abs() <= 1, "R64 out of range");

    let r = r64_w.rnd_shr(32).low_i64();
    debug_assert!(r.abs() < R_LIMIT, "reduced argument outside poly interval");
    Reduced { n, r, r64: r64_w, neg }
}

/// r^2 as u64 (|r| < 2^32 guarantees the product fits, hi == 0).
fn sq(r: i64) -> u64 {
    let a = r.unsigned_abs();
    let (hi, lo) = mul_u64(a, a);
    debug_assert!(hi == 0, "t out of u64 range");
    lo
}

/// Horner evaluation of a Q1.62 coefficient table over `t = r^2`.
/// Returns (rounded Q31.32 result, unrounded value):
/// * sin path: `r * A` at 2^-94 scale (value `sin(r) * 2^94`);
/// * cos path: `A` at 2^-62 scale (value `cos(r) * 2^62`).
///
/// The unrounded forms feed `tan`'s extended-precision division.
fn poly_eval(t: u64, r: i64, rep: &[i64], sin_path: bool) -> (i64, Wide) {
    let mut h = rep[rep.len() - 1];
    let mut i = rep.len() - 2;
    while i >= 1 {
        let p = mul_u64_i64(t, h);
        // |t| < 2^64 (atan feeds t = u^2 up to (2^32-1)^2) and |h| < 1.5*2^62
        // (the accumulator bound below), so |hi| < 1.5*2^62 -- expressed as
        // `3 << 61` because `1i64 << 63` itself overflows.
        debug_assert!(p.0.abs() < (3i64 << 61), "Horner product out of range");
        h = rep[i] + p.rnd_shr(64).low_i64();
        debug_assert!(h.abs() < (1i64 << 62) + (1i64 << 61), "Horner accumulator");
        i -= 1;
    }
    let p = mul_u64_i64(t, h);
    let a = rep[0] + p.rnd_shr(64).low_i64();
    debug_assert!(a.unsigned_abs() < (1u64 << 63), "polynomial accumulator out of range");
    if sin_path {
        let pre = mul_wide(r, a);
        (pre.rnd_shr(62).low_i64(), pre)
    } else {
        (wn(a).rnd_shr(30).low_i64(), wn(a))
    }
}

/// Sine of `x`; argument and result are Q31.32 fixed-point numbers.
///
/// Accurate over the entire representable domain `|x| < 2^31`; the maximum
/// error measured against a 60-digit reference is 0.98 ulp (1 ulp = 2^-32).
/// Exactly odd: `sin(-x) == -sin(x)` for every input.
pub fn sin(x: Fix) -> Fix {
    let red = reduce(x.raw());
    let t = sq(red.r);
    let (s, _) = poly_eval(t, red.r, &SIN_COEFFS, true);
    let (c, _) = poly_eval(t, red.r, &COS_COEFFS, false);
    // quadrant mirror: sin(n*pi/2 + r); n >= 0 because the reduction runs
    // on the magnitude
    let res = match red.n & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    };
    Fix::from_raw(if red.neg { -res } else { res })
}

/// Cosine of `x`; argument and result are Q31.32 fixed-point numbers.
///
/// Maximum error 0.99 ulp over the whole domain. Exactly even:
/// `cos(-x) == cos(x)` for every input.
pub fn cos(x: Fix) -> Fix {
    let red = reduce(x.raw());
    let t = sq(red.r);
    let (s, _) = poly_eval(t, red.r, &SIN_COEFFS, true);
    let (c, _) = poly_eval(t, red.r, &COS_COEFFS, false);
    // cos(n*pi/2 + r): 0 -> cos r, 1 -> -sin r, 2 -> -cos r, 3 -> sin r;
    // even function, the input sign never matters
    let res = match red.n & 3 {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    };
    Fix::from_raw(res)
}

/// Tangent of `x`; argument and result are Q31.32 fixed-point numbers.
///
/// Maximum error 1.00 ulp, measured as absolute error for |tan| <= 1 and
/// relative to |tan| near the poles (few *absolute* ulps are physically
/// impossible there: the result magnitude dwarfs the 2^-32 grid, and the
/// relative error is limited by the polynomial's absolute precision).
///
/// Saturates to `Fix::MAX` / `Fix::MIN` exactly at the poles (odd multiples
/// of pi/2, sign following the direction of approach) and wherever |tan|
/// exceeds the Q31.32 range. Exactly odd: `tan(-x) == -tan(x)` up to the
/// saturating pole pair.
pub fn tan(x: Fix) -> Fix {
    let red = reduce(x.raw());
    let t = sq(red.r);
    let (_, s_pre) = poly_eval(t, red.r, &SIN_COEFFS, true);
    let (_, c_a_w) = poly_eval(t, red.r, &COS_COEFFS, false);
    let c_a = c_a_w.low_i64(); // cos(r) * 2^62, |c_a| < 2^62.01

    // extended-precision sin/cos of the TRUE reduced argument, all at
    // 2^-62 scale so every value fits i64:
    //   s62 = sin(r) * 2^62 (unrounded product, shifted)
    //   s_ext = s62 + r_lo*cos(r),  c_ext = c_a - r_lo*sin(r)   (first order)
    let s62 = s_pre.rnd_shr(32).low_i64(); // |s62| < 2^61.5
    let r_lo = red.r64.sub_wide(wn(red.r).shl32()).low_i64();
    debug_assert!(r_lo.abs() < (1i64 << 32), "r_lo out of range");
    let corr_s = mul_wide(r_lo, c_a).rnd_shr(64).low_i64(); // |.| < 2^30.1
    let corr_c = mul_wide(r_lo, s62).rnd_shr(64).low_i64(); // |.| < 2^29.5
    let s_ext = s62 + corr_s; // sin(r_true) * 2^62, |s_ext| < 2^61.5
    let c_ext = c_a - corr_c; // cos(r_true) * 2^62, |c_ext| < 2^62.01
    debug_assert!(s_ext.unsigned_abs() < (1u64 << 62), "s_ext out of range");
    // cos reaches exactly 1.0 at r = 0 (c_a = 2^62) and may overshoot by the
    // minimax error, so the bound carries a 2^-12-ish margin over 2^62.
    debug_assert!(
        c_ext.unsigned_abs() <= (1u64 << 62) + (1u64 << 52),
        "c_ext out of range"
    );

    let (num, den) = if (red.n & 1) == 0 {
        // tan(r) = s/c:  (s_ext*2^-62) * 2^32 / (c61*2^-61) = s_ext*2^31 / c61
        (mul_wide(s_ext, 1i64 << 31), rnd64(c_ext, 1))
    } else {
        // tan = -c/s:  -(c_ext*2^-62) * 2^32 / (s_ext*2^-62) = -c_ext*2^32 / s_ext
        (mul_wide(c_ext, 1i64 << 32).neg(), s_ext)
    };
    Fix::from_raw(div_half_up(num, den, red.neg))
}

/// Inverse sine; argument and result are Q31.32 fixed-point numbers.
///
/// The real domain is `|x| <= 1`; inputs beyond it saturate at the nearest
/// endpoint (`+-pi/2`), the total-function analogue of the domain error of
/// the floating-point `asin`. On `|x| <= 1/2` the odd minimax polynomial
/// `x * R(x^2)` (degree 8 in `x^2`) is evaluated directly. Above that, the
/// argument is pulled away from the branch points with
/// `asin(|x|) = pi/2 - 2*asin(sqrt((1-|x|)/2))`, where the square-root
/// argument `(2^32 - mag) * 2^31` is *exact* (no rounding happens before
/// the root), and the inner `asin(s)` is kept at 2^-62 scale so only the
/// final step rounds. Audited maximum error 1.86 ulp over the domain.
/// Exactly odd: `asin(-x) == -asin(x)`, and `asin(x) + acos(x) == pi/2`
/// holds bit-exactly for every input.
pub fn asin(x: Fix) -> Fix {
    let neg = x.raw() < 0;
    let mag = x.raw().unsigned_abs(); // u64 magnitude, 2^63 stays exact
    if mag > 1u64 << 32 {
        // outside the real domain: saturate at the nearest endpoint
        return Fix::from_raw(if neg { -HALF_PI_0 } else { HALF_PI_0 });
    }
    let res = if mag <= 1u64 << 31 {
        // |x| <= 0.5: direct odd minimax polynomial
        let t = sq(mag as i64);
        let (v, _) = poly_eval(t, mag as i64, &ASIN_COEFFS, true);
        v
    } else {
        // |x| > 0.5: asin(|x|) = pi/2 - 2*asin(s), s = sqrt((1-|x|)/2)
        let n64 = ((1u64 << 32) - mag) << 31; // exact sqrt argument, < 2^62
        let s = sqrt_rhu(n64); // Q31.32 raw, s <= 0.5
        let t = sq(s as i64);
        let (_, pre) = poly_eval(t, s as i64, &ASIN_COEFFS, true);
        let v62 = pre.rnd_shr(32).low_i64(); // asin(s) * 2^62, |.| < 2^61.2
        // pi/2 - 2*asin(s) at 2^-62 scale, one final rounding to Q31.32
        rnd64(HALF_PI_0 * (1i64 << 30) - 2 * v62, 30)
    };
    Fix::from_raw(if neg { -res } else { res })
}

/// Inverse cosine; argument and result are Q31.32 fixed-point numbers.
///
/// Implemented as the exact integer subtraction `pi/2 - asin(x)`, so it
/// inherits `asin`'s audited accuracy (2.08 ulp maximum) and keeps
/// `asin(x) + acos(x) == pi/2` and `acos(-x) == pi - acos(x)` bit-exact.
/// `|x| > 1` clamps to `0` (from above) or `pi` (from below).
pub fn acos(x: Fix) -> Fix {
    Fix::from_raw(HALF_PI_0 - asin(x).raw())
}

/// Inverse tangent; argument and result are Q31.32 fixed-point numbers.
///
/// Defined over the entire Q31.32 domain; the result stays inside the open
/// interval `(-pi/2, pi/2)`. Exactly odd. `|x| < 1` evaluates the odd
/// minimax polynomial `x * R(x^2)` (degree 14 in `x^2`) directly;
/// `x = +-1` returns the exact `pi/4` constant; `|x| > 1` uses
/// `atan(x) = pi/2 - atan(1/x)` with the reciprocal rounded half-up — its
/// sub-ulp error passes through the flat outer branch of atan undamped.
/// Audited maximum error 1.23 ulp over the whole domain.
pub fn atan(x: Fix) -> Fix {
    let neg = x.raw() < 0;
    let mag = x.raw().unsigned_abs(); // u64 magnitude, 2^63 stays exact
    let res = if mag == 1u64 << 32 {
        PI_OVER_4 // atan(+-1): exact quadrant constant
    } else if mag < 1u64 << 32 {
        let t = sq(mag as i64); // < 2^64, still fits u64
        let (v, _) = poly_eval(t, mag as i64, &ATAN_COEFFS, true);
        v
    } else {
        // |x| > 1: atan(x) = pi/2 - atan(1/x); 1/x < 1, so t fits u64
        let inv = div_rhu32(1u64 << 32, mag);
        debug_assert!(inv < 1i64 << 32, "reciprocal out of range");
        let t = sq(inv);
        let (v, _) = poly_eval(t, inv, &ATAN_COEFFS, true);
        HALF_PI_0 - v // exact subtraction, result in (pi/4, pi/2)
    };
    Fix::from_raw(if neg { -res } else { res })
}

/// Four-quadrant inverse tangent of `y/x`; result in `[-pi, pi]`, sign
/// following `y`. IEEE quadrant semantics adapted to signed-zero-free fixed
/// point:
///
/// * `y == 0`: `0` for `x >= 0`, `pi` for `x < 0` (without a `-0` the two
///   IEEE signed-zero conventions collapse to these two cases);
/// * `x == 0`, `y != 0`: `+-pi/2` following the sign of `y`;
/// * `atan2(0, 0)` is defined as `0`;
/// * otherwise the magnitudes select the half-quadrant:
///   `|y| > |x|` gives `+-[pi/2 - atan(|x|/|y|)]` (into `(pi/4, pi/2]`,
///   mirrored by the sign of `x` into `(pi/2, 3pi/4)`), and `|y| <= |x|`
///   gives `atan(|y|/|x|)` (x > 0) or `pi - atan(|y|/|x|)` (x < 0).
///
/// Exactly antisymmetric in `y`: `atan2(-y, x) == -atan2(y, x)`. Audited
/// maximum error 1.45 ulp.
pub fn atan2(y: Fix, x: Fix) -> Fix {
    if y.raw() == 0 {
        return Fix::from_raw(if x.raw() < 0 {
            HALF_PI_0 + HALF_PI_0 // pi, truncated like every constant here
        } else {
            0
        });
    }
    let yneg = y.raw() < 0;
    let ay = y.raw().unsigned_abs();
    let ax = x.raw().unsigned_abs();
    let res = if ay > ax {
        let u = div_rhu32(ax, ay); // ax/ay < 1; ax == 0 gives u == 0
        let r = atan(Fix::from_raw(u)).raw(); // r in [0, pi/4)
        if x.raw() < 0 {
            HALF_PI_0 + r // (pi/2, 3pi/4)
        } else {
            HALF_PI_0 - r // (pi/4, pi/2]
        }
    } else {
        let u = div_rhu32(ay, ax); // ay/ax <= 1 (ay == ax gives atan(1))
        let r = atan(Fix::from_raw(u)).raw(); // r in [0, pi/4]
        if x.raw() < 0 {
            HALF_PI_0 + HALF_PI_0 - r // [3pi/4, pi)
        } else {
            r // [0, pi/4]
        }
    };
    Fix::from_raw(if yneg { -res } else { res })
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first, so `|x| >= 2^31` saturates (see [`Fix::from_f64`]).
pub fn sin_f64(x: f64) -> f64 {
    sin(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out.
pub fn sin_f32(x: f32) -> f32 {
    sin(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (`asin` domain: `|x| <= 1`,
/// clamped outside; see [`asin`]).
pub fn asin_f64(x: f64) -> f64 {
    asin(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out.
pub fn asin_f32(x: f32) -> f32 {
    asin(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (see [`acos`]).
pub fn acos_f64(x: f64) -> f64 {
    acos(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out.
pub fn acos_f32(x: f32) -> f32 {
    acos(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (see [`atan`]).
pub fn atan_f64(x: f64) -> f64 {
    atan(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out.
pub fn atan_f32(x: f32) -> f32 {
    atan(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (see [`atan2`]).
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    atan2(Fix::from_f64(y), Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out.
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    atan2(Fix::from_f32(y), Fix::from_f32(x)).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::HALF_PI_0;

    #[test]
    fn sin_zero_is_zero() {
        assert_eq!(sin(Fix::ZERO), Fix::ZERO);
    }

    #[test]
    fn cos_zero_is_one() {
        assert_eq!(cos(Fix::ZERO), Fix::ONE);
    }

    #[test]
    fn tan_zero_is_zero() {
        assert_eq!(tan(Fix::ZERO), Fix::ZERO);
    }

    #[test]
    fn sin_small_is_exact() {
        // sin(x) = x - x^3/6 + ...; for |x| <= 2^-16 the deviation is far
        // below half an ulp, so the rounding must return x exactly.
        for k in 1..=1 << 16 {
            let x = Fix::from_raw(k);
            assert_eq!(sin(x), x, "x = {k}");
            assert_eq!(sin(-x), -x, "x = -{k}");
        }
    }

    #[test]
    fn tan_small_is_exact() {
        // tan(x) = x + x^3/3 + ...; same argument as above: for |x| <= 2^-16
        // the deviation is far below half an ulp.
        for k in 1..=1 << 16 {
            let x = Fix::from_raw(k);
            assert_eq!(tan(x), x, "x = {k}");
            assert_eq!(tan(-x), -x, "x = -{k}");
        }
    }

    #[test]
    fn cos_small_quadratic_deviation() {
        // cos(x) = 1 - x^2/2: in raw units the deviation is k*k/2^33; the
        // polynomial must track it within a couple of ulps.
        for k in [1u64, 2, 8, 1 << 16, 1 << 20].iter().copied() {
            let got = cos(Fix::from_raw(k as i64)).raw();
            let want_dev = (k * k) >> 33;
            assert!(
                (got - (1i64 << 32)).abs() <= want_dev as i64 + 2,
                "k = {k}: dev {} vs expected ~{want_dev}",
                (got - (1i64 << 32)).abs()
            );
        }
    }

    #[test]
    fn sin_half_pi_is_one() {
        // x = pi/2 truncated to Q31.32 sits n=1, r ~ -5.5e-10, so the result
        // is exactly 1.0 after rounding.
        let x = Fix::from_raw(HALF_PI_0);
        assert_eq!(sin(x), Fix::ONE);
        assert_eq!(sin(Fix::from_raw(HALF_PI_0 + 1)), Fix::ONE);
        assert_eq!(cos(Fix::from_raw(HALF_PI_0)), Fix::ZERO); // |cos| < 0.5 ulp -> 0
    }

    #[test]
    fn sin_pi_is_zero_within_2_ulp() {
        let pir = 13_493_037_705i64; // round(pi * 2^32)
        let got = sin(Fix::from_raw(pir)).raw();
        assert!(got.abs() <= 2, "sin(pi) = {got}");
        let got = sin(Fix::from_raw(-pir)).raw();
        assert!(got.abs() <= 2, "sin(-pi) = {got}");
    }

    #[test]
    fn tan_saturates_at_poles() {
        // x = pi/2 (truncated): tan -> +inf from below: Fix::MAX.
        assert_eq!(tan(Fix::from_raw(HALF_PI_0)), Fix::MAX);
        assert_eq!(tan(Fix::from_raw(-HALF_PI_0)), Fix::MIN);
        // two ulps above the pole: tan -> -inf side, still saturated.
        assert_eq!(tan(Fix::from_raw(HALF_PI_0 + 2)), Fix::MIN);
    }

    #[test]
    fn asin_endpoints_and_clamps() {
        assert_eq!(asin(Fix::ZERO), Fix::ZERO);
        assert_eq!(asin(Fix::ONE).raw(), HALF_PI_0);
        assert_eq!(asin(-Fix::ONE).raw(), -HALF_PI_0);
        // |x| > 1 saturates at the nearest endpoint
        assert_eq!(asin(Fix::from_raw((1i64 << 32) + 1)).raw(), HALF_PI_0);
        assert_eq!(asin(Fix::from_raw(-((1i64 << 32) + 1))).raw(), -HALF_PI_0);
        assert_eq!(asin(Fix::MAX).raw(), HALF_PI_0);
        assert_eq!(asin(Fix::MIN).raw(), -HALF_PI_0);
    }

    #[test]
    fn acos_endpoints_and_clamps() {
        assert_eq!(acos(Fix::ZERO).raw(), HALF_PI_0);
        assert_eq!(acos(Fix::ONE).raw(), 0);
        assert_eq!(acos(-Fix::ONE).raw(), 2 * HALF_PI_0);
        assert_eq!(acos(Fix::from_raw((1i64 << 32) + 1)).raw(), 0);
        assert_eq!(acos(Fix::from_raw(-((1i64 << 32) + 1))).raw(), 2 * HALF_PI_0);
        assert_eq!(acos(Fix::MAX).raw(), 0);
        assert_eq!(acos(Fix::MIN).raw(), 2 * HALF_PI_0);
    }

    #[test]
    fn asin_acos_sum_and_symmetry_are_exact() {
        for x in [
            0i64,
            1,
            12345,
            1 << 20,
            1 << 30,
            (1 << 30) + 1,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            1 << 40,
            -(1 << 40),
            i64::MAX,
            i64::MIN,
        ] {
            let a = asin(Fix::from_raw(x)).raw();
            let c = acos(Fix::from_raw(x)).raw();
            assert_eq!(a + c, HALF_PI_0, "asin+acos != pi/2 for x = {x}");
            if x != i64::MIN {
                // wrapping_neg(MIN) == MIN would compare the point with itself
                assert_eq!(asin(Fix::from_raw(-x)).raw(), -a, "x = {x}");
                assert_eq!(
                    acos(Fix::from_raw(-x)).raw(),
                    2 * HALF_PI_0 - c,
                    "x = {x}"
                );
            }
        }
    }

    #[test]
    fn asin_small_is_exact() {
        // asin(x) = x + x^3/6 + ...; for |x| <= 2^-16 the deviation is far
        // below half an ulp, so the rounding must return x exactly.
        for k in 1..=1 << 16 {
            let x = Fix::from_raw(k);
            assert_eq!(asin(x), x, "x = {k}");
            assert_eq!(asin(-x), -x, "x = -{k}");
        }
    }

    #[test]
    fn atan_endpoints() {
        assert_eq!(atan(Fix::ZERO), Fix::ZERO);
        assert_eq!(atan(Fix::ONE).raw(), PI_OVER_4);
        assert_eq!(atan(-Fix::ONE).raw(), -PI_OVER_4);
        // atan(+-2^63 raw): reciprocal of 2^63 is exactly 2, and
        // atan(2^-31) = 2^-31 - (2^-31)^3/3 rounds to 2 raw
        assert_eq!(atan(Fix::from_raw(i64::MAX)).raw(), HALF_PI_0 - 2);
        assert_eq!(atan(Fix::MIN).raw(), -(HALF_PI_0 - 2));
        // the result always stays inside the open interval (-pi/2, pi/2)
        assert!(atan(Fix::MAX).raw() < HALF_PI_0);
        assert!(atan(Fix::MIN).raw() > -HALF_PI_0);
        assert!(atan(Fix::MAX).raw() > PI_OVER_4);
        assert!(atan(Fix::MIN).raw() < -PI_OVER_4);
    }

    #[test]
    fn atan2_quadrant_table() {
        let p4 = PI_OVER_4;
        let hp = HALF_PI_0;
        let pi = 2 * hp;
        assert_eq!(atan2(Fix::ZERO, Fix::ZERO), Fix::ZERO);
        assert_eq!(atan2(Fix::ZERO, Fix::ONE).raw(), 0);
        assert_eq!(atan2(Fix::ZERO, -Fix::ONE).raw(), pi);
        assert_eq!(atan2(Fix::ONE, Fix::ZERO).raw(), hp);
        assert_eq!(atan2(-Fix::ONE, Fix::ZERO).raw(), -hp);
        assert_eq!(atan2(Fix::ONE, Fix::ONE).raw(), p4);
        assert_eq!(atan2(Fix::ONE, -Fix::ONE).raw(), pi - p4);
        assert_eq!(atan2(-Fix::ONE, Fix::ONE).raw(), -p4);
        assert_eq!(atan2(-Fix::ONE, -Fix::ONE).raw(), -(pi - p4));
        // |y| > |x| with x < 0 lands in (pi/2, 3pi/4): pi/2 + atan(|x|/|y|);
        // here |x|/|y| = 1/2 and atan(1/2) = 1991351318 (golden-verified)
        assert_eq!(
            atan2(Fix::from_raw(1i64 << 33), Fix::from_raw(-(1i64 << 32))).raw(),
            hp + 1_991_351_318
        );
        assert_eq!(
            atan2(Fix::from_raw(-(1i64 << 33)), Fix::from_raw(-(1i64 << 32))).raw(),
            -(hp + 1_991_351_318)
        );
        // exactly antisymmetric in y across the quadrant corners
        for y in [1i64, 12345, 1 << 33, -(1 << 33), i64::MAX] {
            for x in [0i64, 1, -1, 1 << 32, i64::MIN] {
                let a = atan2(Fix::from_raw(y), Fix::from_raw(x)).raw();
                let b = atan2(Fix::from_raw(y.wrapping_neg()), Fix::from_raw(x)).raw();
                assert_eq!(b, -a, "y = {y}, x = {x}");
            }
        }
    }

    #[test]
    fn isqrt_floor_and_sqrt_rhu_window() {
        assert_eq!(isqrt(0), 0);
        assert_eq!(isqrt(1), 1);
        assert_eq!(isqrt(3), 1);
        assert_eq!(isqrt(4), 2);
        assert_eq!(isqrt(1u64 << 62), 1u64 << 31);
        assert_eq!(isqrt((1u64 << 63) - 1), 3037000499);
        assert_eq!(isqrt(u64::MAX), 4294967295);
        // round-half-up window: r^2 - r <= n <= r^2 + r (exact for integer n)
        let ns = [
            0u64,
            1,
            2,
            3,
            4,
            5,
            8,
            15,
            16,
            17,
            24,
            1 << 31,
            1 << 62,
            (1 << 62) + (1 << 31),
            (1 << 63) - 1,
        ];
        for n in ns {
            let r = sqrt_rhu(n);
            assert!(r * r - r <= n && n <= r * r + r, "n = {n}, r = {r}");
        }
        // exact squares and single-ulp dust above them stay put
        assert_eq!(sqrt_rhu((12345u64 * 12345) << 32), 12345u64 << 16);
        assert_eq!(sqrt_rhu(((12345u64 * 12345) << 32) + 1), 12345u64 << 16);
        assert_eq!(sqrt_rhu(1u64 << 32), 1u64 << 16);
    }

    #[test]
    fn div_rhu32_exact_half_up() {
        // direct divmod comparison where a << 32 still fits u64
        for (a, b) in [
            (1u64, 1u64 << 63),
            (3u64, 7u64),
            (12345u64, 54321u64),
            (1u64 << 31, 1u64 << 31),
            (1u64 << 31, 1u64 << 63),
            (5u64, 1u64 << 63),
        ] {
            let num = a << 32;
            let (q, rem) = (num / b, num % b);
            let want = q + if 2 * rem >= b { 1u64 } else { 0 };
            assert_eq!(div_rhu32(a, b) as u64, want, "a = {a}, b = {b}");
        }
        // a = 2^32 exercises the 128-bit dividend path
        assert_eq!(div_rhu32(1u64 << 32, (1u64 << 32) + 1), (1i64 << 32) - 1);
        assert_eq!(div_rhu32(1u64 << 32, 1u64 << 33), 1i64 << 31);
        assert_eq!(div_rhu32(1u64 << 32, 1u64 << 63), 2);
    }

    #[test]
    fn mul_limbs_schoolbook() {
        let m = u32::MAX;
        assert_eq!(
            mul_2x6([3u32, 0], [5u32, 0, 0, 0, 0, 0]),
            [15u32, 0, 0, 0, 0, 0, 0, 0]
        );
        // 2^32 * 1 = 2^32, and 2^32 * 2^32 = 2^64
        assert_eq!(
            mul_2x6([0u32, 1], [1u32, 0, 0, 0, 0, 0]),
            [0u32, 1, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            mul_2x6([0u32, 1], [0u32, 1, 0, 0, 0, 0]),
            [0u32, 0, 1, 0, 0, 0, 0, 0]
        );
        // (2^32-1)^2 = 2^64 - 2^33 + 1
        assert_eq!(mul_2x6([m, 0], [m, 0, 0, 0, 0, 0]), [1, m - 1, 0, 0, 0, 0, 0, 0]);
        // (2^64-1) * (2^192-1): low limbs all ones, middle zero, top all ones
        assert_eq!(
            mul_2x6([m, m], [m, m, m, m, m, m]),
            [1, 0, m, m, m, m, m - 1, m]
        );
        // the low 64 bits of (2^63-1) * B192 agree with the Wide multiply of
        // the constant's low 64 bits (bits 64.. of the full product pick up
        // the higher-limb terms, so only the low limb pair is comparable);
        // the top limb and bump bit give the exact n for this magnitude
        // (1367130551, generator-verified against a 120-digit reference)
        let x = (1u64 << 63) - 1;
        let bl = PH_LIMBS[0] as u64 | ((PH_LIMBS[1] as u64) << 32);
        let prod = mul_2x6([x as u32, (x >> 32) as u32], PH_LIMBS);
        let (_, lo) = mul_u64(x, bl);
        assert_eq!(lo, prod[0] as u64 | ((prod[1] as u64) << 32));
        assert_eq!(prod[7], 1367130551, "n candidate for x = 2^63-1");
        assert!(prod[6] & 0x8000_0000 == 0, "unexpected bump for 2^63-1");
    }

    #[test]
    fn reduction_survives_worst_half_integer_approaches() {
        // adversarial magnitudes from the codegen convergent search: the
        // raw inputs whose x*2/pi sits closest to a half-integer (2^-62.4
        // away; the pre-PH two-limb constant misrounded n for 36 of the 48
        // sign/magnitude pairs). The exact reduction keeps them inside the
        // polynomial interval with the symmetry contracts intact.
        for x in [
            7389251266794091100i64,
            -7389251266794091100,
            4614400149192524199,
            -4614400149192524199,
            1839549031590957298,
        ] {
            let red = reduce(x);
            assert!(red.r.abs() < R_LIMIT, "x = {x}");
            let s = sin(Fix::from_raw(x)).raw();
            assert_eq!(sin(Fix::from_raw(x.wrapping_neg())).raw(), -s, "x = {x}");
            let c = cos(Fix::from_raw(x)).raw();
            assert_eq!(cos(Fix::from_raw(x.wrapping_neg())).raw(), c, "x = {x}");
            let t = tan(Fix::from_raw(x)).raw();
            assert_eq!(tan(Fix::from_raw(x.wrapping_neg())).raw(), -t, "x = {x}");
        }
    }
}
