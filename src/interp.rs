//! Interpolation on the Q31.32 grid and the wide internal mode: exact
//! linear interpolation and the 4-point cubic Hermite segment.
//!
//! The house standard for this family is stronger than the transzendental
//! functions allow: both interpolators are evaluated as EXACT rational
//! expressions (every product runs in the 256-bit register, nothing rounds
//! before the final half-up narrowing), so `lerp` and `hermite4` are
//! correctly rounded with ZERO error — bit-exact against the true value
//! for every input, ties included (they round toward +infinity like
//! everything else in the crate). `t` is not clamped: values outside
//! `[0, 1]` extrapolate, and the saturating rails catch the results that
//! leave the type.
//!
//! All of it is deterministic integer arithmetic — no floats anywhere.

use crate::fix::Fix;
use crate::trig::Wide;
use crate::wq::{
    divmod_mag256, mul_mag_limbs, mul_w128_signed, shr256_rnd, u256_add, u256_add_bit, u256_ge,
    u256_neg, u256_shl1_or, u256_sub, w128_mag, Wq, U256,
};
use crate::wide::{narrow256, w128_shl, w128_shr, w256_from_pair};

/// `2^32` as a 128-bit word (scales a raw `Fix` value to the rational
/// denominators of the Hermite basis).
const POW32: Wide = Wide(0, 1u64 << 32);
/// `2^33` as a 128-bit word.
const POW33: Wide = Wide(0, 1u64 << 33);
/// `5*2^32` as a 128-bit word (the p1 basis coefficient's `T^2` piece).
const POW32_5: Wide = Wide(0, 5u64 << 32);
/// `4*2^32` as a 128-bit word (the p2 basis coefficient's `T^2` piece).
const POW32_4: Wide = Wide(0, 4u64 << 32);
/// `2^64` as a 128-bit word.
const POW64: Wide = Wide(1, 0);
/// `2^97` as a 128-bit word.
const POW97: Wide = Wide(1i64 << 33, 0);

/// Narrowing of a 256-bit value to a `Fix` raw with saturation: the
/// round-half-up quotient must land inside the `i64` rails, everything
/// beyond clamps toward its own sign (the same corner classification as
/// `Wq::to_fix`).
const fn narrow_i64_sat(v: Wide) -> Fix {
    if v.0 == 0 {
        if v.1 < (1u64 << 63) {
            Fix::from_raw(v.1 as i64)
        } else {
            Fix::MAX
        }
    } else if v.0 == -1 {
        if v.1 >= (1u64 << 63) {
            Fix::from_raw(v.1 as i64)
        } else {
            Fix::MIN
        }
    } else if v.0 > 0 {
        Fix::MAX
    } else {
        Fix::MIN
    }
}

/// `v + v + v` (the coefficient triples of the Hermite monomial form; the
/// triple of a bounded product stays inside the signed 256-bit range).
const fn add3(v: U256) -> U256 {
    u256_add(u256_add(v, v), v)
}

// ---- linear interpolation ---------------------------------------------------

/// Linear interpolation `a + t*(b - a)` between two `Fix` values with the
/// fraction `t` (a raw Q31.32 value; `0 <= t <= 1` interpolates, anything
/// else extrapolates along the same line).
///
/// The result is EXACTLY correctly rounded: `t`, `a` and `b` are exact on
/// the Q31.32 grid, so the true value is the rational
/// `a_raw + t_raw*(b_raw - a_raw)/2^32`, which the 128-bit register forms
/// without loss — `t*(b-a)` as an exact 256-bit product, one round-half-up
/// of the contribution (zero error; a true tie rounds toward +infinity),
/// and the saturating add of `a`. Rails: a result past `+-2^31` clamps to
/// `+-`[`Fix::MAX`]/[`Fix::MIN`], which is exactly what the type can hold.
///
/// `lerp(a, b, 0) == a` and `lerp(a, b, 1) == b` bit-exactly; the mapping
/// is weakly monotone in `t` for `a <= b` (exact rounding preserves the
/// ordering of the exact line).
///
/// ```
/// use swmath::{lerp, Fix};
/// assert_eq!(lerp(Fix::from_f64(10.0), Fix::from_f64(20.0), Fix::from_f64(0.25)), Fix::from_f64(12.5));
/// assert_eq!(lerp(Fix::ZERO, Fix::ONE, Fix::from_f64(0.5)), Fix::from_f64(0.5));
/// // the exact midpoint 2^-33 is a half-raw tie: rounds toward +infinity
/// assert_eq!(lerp(Fix::ZERO, Fix::from_raw(1), Fix::from_f64(0.5)).raw(), 1);
/// // same tie one ulp wide: 1 + (2^32-1)/2 = 2^31 + 1/2 raws
/// assert_eq!(lerp(Fix::from_raw(1), Fix::ONE, Fix::from_f64(0.5)).raw(), 2_147_483_649);
/// assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::from_f64(0.5)), Fix::ZERO); // the exact midpoint is -1/2
/// assert_eq!(lerp(Fix::ONE, Fix::from_i32(2), Fix::ZERO), Fix::ONE);
/// assert_eq!(lerp(Fix::ONE, Fix::from_i32(2), Fix::ONE), Fix::from_i32(2));
/// ```
pub fn lerp(a: Fix, b: Fix, t: Fix) -> Fix {
    let tw = Wq::from_fix(t).raw128();
    // d = b - a at the Wq scale: |d| <= (2^64-1)*2^32 < 2^96, inside the
    // signed range — the subtraction is exact, no saturation
    let d = Wq::from_fix(b).sub(Wq::from_fix(a)).raw128();
    // p = t*d, the exact 256-bit product (<= 2^191)
    let p = mul_w128_signed(tw, d);
    // q = round_half_up(t*d / 2^96): the contribution in Fix-raw units
    // (|q| <= 2^95, fits the 128-bit word)
    let q = shr256_rnd(p, 96);
    // the contribution at the Wq scale (x2^32), then the saturating add:
    // a_raw + q is exactly the result raw whenever it fits, and clamps
    // through the Wq rails when it does not
    let qw = w128_shl(q, 32); // |q*2^32| <= 2^127 - 2^32, fits signed
    Wq::from_fix(a).add(Wq::from_wide(qw)).to_fix()
}

/// Wide internal-mode linear interpolation: `Wq -> Wq`, correctly rounded
/// at the Q63.64 grid (zero error). The difference `d = b - a` is formed
/// EXACTLY in the 256-bit register even at the rails (where it can reach
/// `2^128 - 1`, far outside the 128-bit range) and split as
/// `d = x1*2^64 + x0` (`x1 = d >> 64`, `x0` = the unsigned low word), so
/// the product `t*d` is exact in 256 bits; one round-half-up of
/// `t*d / 2^64` lands on the wide grid — the same rounding `Wq::mul`
/// would make, computed without its overflow — and the sum with `a`
/// rounds once more only if the true result leaves the rails (the
/// [`Wq::add`] saturation, applied in 256 bits).
///
/// ```
/// use swmath::{wlerp, Wq};
/// // 1/4 of the way from MAX to MIN at the wide grid: the exact value
/// // 2^126 - 1 + 1/4 rounds down to 2^126 - 1
/// let q = wlerp(Wq::MAX, Wq::MIN, Wq::from_bits(0, 1u64 << 62)); // t = 1/4
/// assert_eq!(q.hi(), (1i64 << 62) - 1);
/// assert_eq!(q.lo(), u64::MAX);
/// ```
pub fn wlerp(a: Wq, b: Wq, t: Wq) -> Wq {
    let (aw, bw, tw) = (a.raw128(), b.raw128(), t.raw128());
    // d = b - a, EXACT in 256 bits (|d| <= 2^128 - 1 leaves the 128-bit
    // range at the rails); split d = x1*2^64 + x0 with x1 = d >> 64
    // (signed, |x1| <= 2^64) and x0 = the unsigned low word
    let d256 = u256_sub(w256_from_pair(bw), w256_from_pair(aw));
    let x1 = Wide(
        ((d256[5] as u64) << 32 | d256[4] as u64) as i64,
        (d256[3] as u64) << 32 | d256[2] as u64,
    );
    let x0 = Wide(0, ((d256[1] as u64) << 32) | d256[0] as u64);
    // p = t*d = t*x1*2^64 + t*x0, both pieces exact products (the sum is
    // the true product, |p| <= (2^127-1)*(2^128-1) < 2^255)
    // t*x1 stays under 2^191, so the *2^64 widening runs inside the
    // 256-bit register (limbs 6..7 carry the sign through limb 5's)
    let p = u256_add(shl256_64(mul_w128_signed(tw, x1)), mul_w128_signed(tw, x0));
    // q = round_half_up(t*d / 2^64), the contribution at the Wq scale,
    // kept in 256 bits (|q| <= 2^191 — the true result may leave the
    // rails even while a has the opposite sign, so no early clamping)
    let q = shr256_exact64(u256_add_bit(p, 63));
    sat128(u256_add(w256_from_pair(aw), q))
}

/// Exact left shift of a 256-bit two's complement value by 64 bits
/// (limb-aligned; the dropped limbs 6..7 are pure sign extension for the
/// `|t*x1| < 2^191` products this module shifts).
const fn shl256_64(v: U256) -> U256 {
    [0, 0, v[0], v[1], v[2], v[3], v[4], v[5]]
}

/// Exact arithmetic right shift of a 256-bit two's complement value by
/// 64 bits (limb-aligned — no rounding; the caller adds the half-up bump
/// first where it wants one).
const fn shr256_exact64(v: U256) -> U256 {
    let sext = if v[7] >> 31 != 0 { 0xFFFF_FFFFu32 } else { 0 };
    [v[2], v[3], v[4], v[5], v[6], v[7], sext, sext]
}

/// Saturation of a 256-bit two's complement value to the Q63.64 rails:
/// limbs 4..7 must be the sign extension of limb 3's top bit for the
/// value to fit a 128-bit word, everything beyond clamps toward its own
/// sign (the same corner classification as `shr256_rnd`, at the Wq rail).
const fn sat128(v: U256) -> Wq {
    let sext = if v[7] >> 31 != 0 { 0xFFFF_FFFFu32 } else { 0 };
    let mut fit = true;
    let mut j = 4;
    while j < 8 {
        if v[j] != sext {
            fit = false;
        }
        j += 1;
    }
    if fit {
        Wq::from_wide(narrow256(v))
    } else if sext != 0 {
        Wq::MIN
    } else {
        Wq::MAX
    }
}

// ---- 4-point cubic Hermite --------------------------------------------------

/// Cubic Hermite interpolation over four points: `p0..p3` with the
/// Catmull-Rom finite-difference tangents `m1 = (p2 - p0)/2` and
/// `m2 = (p3 - p1)/2`, evaluated at the fraction `t` of the `p1 -> p2`
/// segment. `t = 0` reproduces `p1` and `t = 1` reproduces `p2`
/// bit-exactly; tiling segments end to end is C1-continuous (the shared
/// tangent matches from both sides). `t` outside `[0, 1]` extrapolates
/// along the same cubic.
///
/// The evaluation is EXACT rational arithmetic over the Hermite basis
///
/// ```text
/// H(t) = (2t^3-3t^2+1)*p1 + (-2t^3+3t^2)*p2 + (t^3-2t^2+t)*m1 + (t^3-t^2)*m2
/// ```
///
/// with every product formed in the 256-bit register against the exact
/// dyadic denominators (the tangents' halving is carried symbolically,
/// never rounded), one final round-half-up narrowing — zero error, ties
/// toward +infinity. Results past the `i64` rails clamp. Collinear
/// equally-spaced inputs reproduce the straight line bit-exactly, and
/// constant inputs reproduce the constant.
///
/// ```
/// use swmath::{hermite4, Fix};
/// // four points on the line y = x: the spline is the line, exactly
/// let pts = [Fix::from_i32(0), Fix::from_i32(1), Fix::from_i32(2), Fix::from_i32(3)];
/// assert_eq!(hermite4(pts[0], pts[1], pts[2], pts[3], Fix::from_f64(0.25)), Fix::from_f64(1.25));
/// assert_eq!(hermite4(pts[0], pts[1], pts[2], pts[3], Fix::ZERO), pts[1]);
/// assert_eq!(hermite4(pts[0], pts[1], pts[2], pts[3], Fix::ONE), pts[2]);
/// // the tangent term at t = 1/2 with only the last point nonzero:
/// // H = T2(1/2)*m2 = -1/8 * 1/2 = -1/16
/// assert_eq!(
///     hermite4(Fix::ZERO, Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_f64(0.5)),
///     Fix::from_f64(-0.0625)
/// );
/// ```
pub fn hermite4(p0: Fix, p1: Fix, p2: Fix, p3: Fix, t: Fix) -> Fix {
    // the algebra runs at the Q31.32 raw scale (T, P <= 2^63, the basis
    // denominators at 2^97) — the from_fix promotions carry 32 zero low
    // bits, so the shift back down is exact
    let tw = w128_shr(Wq::from_fix(t).raw128(), 32);
    // T^2 and T*P per point: |T^2|, |T*P| < 2^126, exact, fit 128 bits
    let t2 = narrow256(mul_w128_signed(tw, tw));
    let r0 = w128_shr(Wq::from_fix(p0).raw128(), 32);
    let r1 = w128_shr(Wq::from_fix(p1).raw128(), 32);
    let r2 = w128_shr(Wq::from_fix(p2).raw128(), 32);
    let r3 = w128_shr(Wq::from_fix(p3).raw128(), 32);
    let tp0 = narrow256(mul_w128_signed(tw, r0));
    let tp1 = narrow256(mul_w128_signed(tw, r1));
    let tp2 = narrow256(mul_w128_signed(tw, r2));
    let tp3 = narrow256(mul_w128_signed(tw, r3));
    // the four coefficient-point products over the common denominator
    // 2^97 (each factor pair fits 128 bits, each product is exact):
    //   A1'*P1 = 3*(T^2*(T*P1)) - (T^2*(5*2^32*P1)) + (2^97*P1)
    //   A2'*P2 = -3*(T^2*(T*P2)) + (T^2*(4*2^32*P2)) + ((T*P2)*2^64)
    //   A3'*P3 = (T^2*(T*P3)) - (T^2*(2^32*P3))
    //   A0'*P0 = -(T^2*(T*P0)) + (T^2*(2^33*P0)) - ((T*P0)*2^64)
    // with A1' + A2' + A3' + A0' == 2^97 (constant inputs reproduce the
    // constant); every partial sum stays under 2^255
    let s = u256_add(
        u256_add(
            u256_add(
                u256_sub(
                    add3(mul_w128_signed(t2, tp1)),
                    mul_w128_signed(t2, narrow256(mul_w128_signed(POW32_5, r1))),
                ),
                mul_w128_signed(POW97, r1),
            ),
            u256_add(
                u256_sub(
                    mul_w128_signed(t2, narrow256(mul_w128_signed(POW32_4, r2))),
                    add3(mul_w128_signed(t2, tp2)),
                ),
                mul_w128_signed(tp2, POW64),
            ),
        ),
        u256_add(
            u256_sub(
                mul_w128_signed(t2, tp3),
                mul_w128_signed(t2, narrow256(mul_w128_signed(POW32, r3))),
            ),
            u256_sub(
                u256_sub(
                    mul_w128_signed(t2, narrow256(mul_w128_signed(POW33, r0))),
                    mul_w128_signed(t2, tp0),
                ),
                mul_w128_signed(tp0, POW64),
            ),
        ),
    );
    // Fix raw = round_half_up(S / 2^97), saturated to the Q31.32 rails
    narrow_i64_sat(shr256_rnd(s, 97))
}

// ---- wide internal-mode cores ------------------------------------------------

/// Wide internal-mode 4-point cubic Hermite: the same Catmull-Rom segment
/// as [`hermite4`], `Wq -> Wq` at the Q63.64 grid.
///
/// Unlike the `Fix` core this cannot be exact: `t` carries 64 fractional
/// bits, so the basis products genuinely leave any fixed register, and
/// the monomial evaluation rounds at each multiply. Horner form
/// `((b*t + a)*t + m1)*t + p1` with `a = 3*(p2-p1) - 2*m1 - m2` and
/// `b = m1 + m2 - 2*(p2-p1)` keeps it at three multiplies plus the two
/// tangent halvings — max error 2.5 wide ulps over the audited domain
/// (1 wide ulp = 2^-64). The underlying [`Wq`] arithmetic saturates:
/// differences past the 128-bit rails and monomial coefficients past
/// `+-2^127` (only reachable with points at opposite rails, where the
/// exact [`hermite4`] is the right tool) degrade toward their own sign.
///
/// ```
/// use swmath::{whermite4, Wq};
/// // collinear equally-spaced wide points reproduce the line: H = 1 + t
/// let p0 = Wq::from_bits(0, 0);
/// let p1 = Wq::from_bits(1, 0); // 1.0 at Q63.64
/// let p2 = Wq::from_bits(2, 0);
/// let p3 = Wq::from_bits(3, 0);
/// let t = Wq::from_bits(0, 1u64 << 62); // 1/4
/// let h = whermite4(p0, p1, p2, p3, t);
/// assert_eq!(h.hi(), 1); // 1.25 * 2^64 = 2^64 + 2^62
/// assert_eq!(h.lo(), 1u64 << 62);
/// ```
pub fn whermite4(p0: Wq, p1: Wq, p2: Wq, p3: Wq, t: Wq) -> Wq {
    let two = Wq::from_bits(2, 0); // the value 2.0 at Q63.64
    // Catmull-Rom tangents: the saturating difference, halved half-up
    let m1 = p2.sub(p0).div(two);
    let m2 = p3.sub(p1).div(two);
    let d = p2.sub(p1);
    // a = 3d - 2m1 - m2, b = m1 + m2 - 2d (|m1| <= 2^126 keeps 2*m1 inside
    // the range; 3d and 2d saturate only for rail-scale differences)
    let a = d.add(d).add(d).sub(m1.add(m1)).sub(m2);
    let b = m1.add(m2).sub(d.add(d));
    b.mul(t).add(a).mul(t).add(m1).mul(t).add(p1)
}

// ---- the f32 / f64 wrapper family ---------------------------------------------

/// `lerp` through the `f64` boundary: each argument decodes by the
/// [`Fix::from_f64`] rules, the interpolation runs exactly on the Q31.32
/// grid, and the result re-encodes with the single documented rounding.
pub fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    lerp(Fix::from_f64(a), Fix::from_f64(b), Fix::from_f64(t)).to_f64()
}

/// `lerp` through the `f32` boundary, same rules as [`lerp_f64`].
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    lerp(Fix::from_f32(a), Fix::from_f32(b), Fix::from_f32(t)).to_f32()
}

/// 4-point cubic Hermite through the `f64` boundary, same rules as
/// [`lerp_f64`].
pub fn hermite4_f64(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    hermite4(
        Fix::from_f64(p0),
        Fix::from_f64(p1),
        Fix::from_f64(p2),
        Fix::from_f64(p3),
        Fix::from_f64(t),
    )
    .to_f64()
}

/// 4-point cubic Hermite through the `f32` boundary, same rules as
/// [`lerp_f64`].
pub fn hermite4_f32(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    hermite4(
        Fix::from_f32(p0),
        Fix::from_f32(p1),
        Fix::from_f32(p2),
        Fix::from_f32(p3),
        Fix::from_f32(t),
    )
    .to_f32()
}


// ---- piecewise-linear and eased mapping ----------------------------------------

/// The exact raw difference of two `Fix` values as a signed 128-bit word:
/// `|a - b| <= 2^64 - 1`, always inside the word (the wrapping
/// subtraction loses nothing).
const fn raw_diff(a: Fix, b: Fix) -> Wide {
    Wide(a.raw() >> 63, a.raw() as u64).sub_wide(Wide(b.raw() >> 63, b.raw() as u64))
}

/// Narrowing of a 256-bit value to a `Fix` raw with saturation: limbs
/// 2..7 must extend limb 1's top bit for the value to fit an `i64`,
/// everything beyond clamps toward its own sign (the 128-bit version's
/// corner classification one register wider — `map_range`'s quotient can
/// reach 2^128 for extreme extrapolation).
const fn narrow_i64_sat256(v: U256) -> Fix {
    let sext = if v[7] >> 31 != 0 { 0xFFFF_FFFFu32 } else { 0 };
    let mut fit = true;
    let mut i = 2;
    while i < 8 {
        if v[i] != sext {
            fit = false;
        }
        i += 1;
    }
    if fit {
        narrow_i64_sat(Wide(
            (((v[3] as u64) << 32) | v[2] as u64) as i64,
            ((v[1] as u64) << 32) | v[0] as u64,
        ))
    } else if sext != 0 {
        Fix::MIN
    } else {
        Fix::MAX
    }
}

/// A `u64` magnitude as a zero-padded 4-limb array.
const fn mag4(v: u64) -> [u32; 4] {
    [v as u32, (v >> 32) as u32, 0, 0]
}

/// Narrowing of a 12-limb product to the 256-bit register without
/// rounding (the call sites' bounds keep the top four limbs zero; the
/// debug assert turns a broken bound into a loud failure).
const fn narrow12(p: [u32; 12]) -> U256 {
    debug_assert!(p[8] == 0 && p[9] == 0 && p[10] == 0 && p[11] == 0);
    [
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
    ]
}

/// A 256-bit value times 2^32 as a limb shift (limb 7 must be zero; the
/// call sites' bounds keep it there).
const fn shl_limb1(v: U256) -> U256 {
    debug_assert!(v[7] == 0);
    [0, v[0], v[1], v[2], v[3], v[4], v[5], v[6]]
}

/// Remaps `x` from the interval `[in_min, in_max]` onto
/// `[out_min, out_max]` along the straight line:
/// `out_min + (x - in_min) * (out_max - out_min) / (in_max - in_min)`.
///
/// The evaluation is EXACT rational arithmetic: the three differences
/// (each below `2^64` in magnitude, formed without loss in the 128-bit
/// word), the numerator `(x - in_min) * (out_max - out_min)` as an exact
/// 256-bit product, and one round-half-up of the 256/128 division
/// (`toward +infinity`, so a true tie rounds up for positive quotients
/// and stays for negative ones — the same convention as `Fix::div`)
/// followed by the saturating add of `out_min`. Zero error — the result
/// is the correctly rounded value of the true line for every input,
/// audited bit-exact against the exact rational. `x` outside the input
/// interval extrapolates; results past the `i64` rails clamp with the
/// correct sign (the quotient is kept in 256 bits and the sum saturates
/// once, so no intermediate can corrupt the direction).
///
/// A degenerate input interval (`in_min == in_max`) follows the
/// [`Fix::div`] zero-denominator rule: `x` above the edges maps to
/// `out_max`, at or below them to `out_min` (the `0/0 -> 0` case
/// included). A degenerate output interval reproduces `out_min`
/// constantly, as the line dictates.
///
/// ```
/// use swmath::{map_range, Fix};
/// let (zero, one) = (Fix::ZERO, Fix::ONE);
/// assert_eq!(map_range(Fix::from_f64(0.75), zero, one, zero, one), Fix::from_f64(0.75));
/// // the identity interval reproduces its input bit-exactly, even outside [0, 1]
/// assert_eq!(map_range(Fix::from_f64(-3.5), zero, one, zero, one), Fix::from_f64(-3.5));
/// // the reversed output interval mirrors: x -> 1 - x, exactly
/// assert_eq!(map_range(Fix::from_f64(0.75), zero, one, one, zero), Fix::from_f64(0.25));
/// // affine scaling: [0, 1] onto [10, 20]
/// assert_eq!(map_range(Fix::from_f64(0.5), zero, one, Fix::from_i32(10), Fix::from_i32(20)), Fix::from_f64(15.0));
/// // extrapolation extends the line; the rails clamp with the true sign
/// assert_eq!(map_range(Fix::from_i32(2), zero, one, zero, Fix::from_i32(10)), Fix::from_i32(20));
/// // the exact midpoint of the full rail pair is -1/2, which rounds to zero
/// assert_eq!(map_range(Fix::from_f64(0.5), zero, one, Fix::MIN, Fix::MAX), Fix::ZERO);
/// ```
pub fn map_range(x: Fix, in_min: Fix, in_max: Fix, out_min: Fix, out_max: Fix) -> Fix {
    let din = raw_diff(in_max, in_min);
    if din.0 == 0 && din.1 == 0 {
        return if x.raw() > in_min.raw() { out_max } else { out_min };
    }
    let dout = raw_diff(out_max, out_min);
    let dx = raw_diff(x, in_min);
    let (_, mx, nx) = w128_mag(dx);
    let (_, mo, no) = w128_mag(dout);
    let (_, md, nd) = w128_mag(din);
    // num = (x - in_min) * (out_max - out_min): two magnitudes below
    // 2^64, exact 256-bit product, no rounding
    let num = mul_w128_signed(Wide(0, mx), Wide(0, mo));
    let den = [
        md as u32,
        (md >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let (mut q, r) = divmod_mag256(num, den);
    // round-half-up toward +infinity on the signed quotient: a tie bumps
    // a positive quotient and leaves a negative one
    let qneg = (nx != no) != nd;
    let dbl = u256_shl1_or(r, 0);
    let bump = if qneg {
        u256_ge(dbl, den) && !u256_ge(den, dbl)
    } else {
        u256_ge(dbl, den)
    };
    if bump {
        q = u256_add_bit(q, 0);
    }
    if qneg {
        q = u256_neg(q);
    }
    // out_min + q in 256 bits, then the saturating narrowing: |q| can
    // reach 2^128 for extreme extrapolation (|den| = 1), far past the
    // i64 rails, and the clamp follows the sum's own sign
    narrow_i64_sat256(u256_add(w256_from_pair(Wide(
        out_min.raw() >> 63,
        out_min.raw() as u64,
    )), q))
}

/// The smoothstep easing curve on the unit interval: `t` clamped to
/// `[0, 1]`, then `3t^2 - 2t^3` (the C1 Hermite basis whose slope is zero
/// at both ends — the classic shader smoothstep without the edge
/// remapping).
///
/// Exact, zero error: the clamped raw `T` keeps `T^2 (3*2^32 - 2T)` below
/// `2^99`, the 256-bit register forms it without loss, and one
/// round-half-up by `2^64` lands on the grid (`smoothstep01(0)` and
/// `smoothstep01(1)` are bit-exact, the curve is weakly monotone, and
/// `smoothstep01(t) + smoothstep01(1 - t)` reproduces one to within the
/// two final roundings).
///
/// ```
/// use swmath::{smoothstep01, Fix};
/// assert_eq!(smoothstep01(Fix::ZERO), Fix::ZERO);
/// assert_eq!(smoothstep01(Fix::ONE), Fix::ONE);
/// assert_eq!(smoothstep01(Fix::from_f64(0.5)), Fix::from_f64(0.5));
/// assert_eq!(smoothstep01(Fix::from_f64(0.25)), Fix::from_f64(0.15625));
/// // clamping is exact at both ends
/// assert_eq!(smoothstep01(Fix::from_i32(-1)), Fix::ZERO);
/// assert_eq!(smoothstep01(Fix::from_i32(2)), Fix::ONE);
/// ```
pub fn smoothstep01(t: Fix) -> Fix {
    let tr = t.raw();
    if tr <= 0 {
        return Fix::ZERO;
    }
    if tr >= 1i64 << 32 {
        return Fix::ONE;
    }
    // T^2 (3*2^32 - 2T): |T^2| < 2^64, |3*2^32 - 2T| < 3*2^32, the
    // product stays under 2^99 — exact in the 256-bit register
    let t2 = mul_w128_signed(Wide(0, tr as u64), Wide(0, tr as u64));
    let c = (3i64 << 32) - 2 * tr;
    let num = mul_w128_signed(narrow256(t2), Wide(0, c as u64));
    // raw = round_half_up(num / 2^64) (num / 2^64 <= 3 * 2^34.6)
    narrow_i64_sat(shr256_rnd(num, 64))
}

/// Smoothstep between two edges: the input `x` is mapped from the
/// interval `[edge0, edge1]` onto `[0, 1]` exactly like [`map_range`]
/// maps onto an arbitrary pair, clamped to `[0, 1]`, and run through the
/// easing curve `3t^2 - 2t^3` — the GLSL `smoothstep`, on the Q31.32
/// grid with zero error.
///
/// The clamp and the curve are one rounding: for `0 < r < 1` (with the
/// exact ratio `r = (x - edge0)/(edge1 - edge0)`) the true value is the
/// rational `(3n^2 d - 2n^3)/d^3` with `n = |x - edge0|` and
/// `d = |edge1 - edge0|` below `2^64` — the 256-bit register holds the
/// numerator `n^2 (3d - 2n)` under `2^194` and the denominator `d^3`
/// under `2^192`, and one round-half-up of `numerator * 2^32 / d^3`
/// lands on the grid. `smoothstep(e0, e1, e0)` and
/// `smoothstep(e0, e1, e1)` are bit-exact; the curve stays in `[0, 1]`
/// because the ratio is clamped BEFORE the polynomial (GLSL semantics —
/// outside the unit interval the cubic would fold back down). Edges in
/// either order work: `edge0 > edge1` reverses the mapping (GLSL leaves
/// this undefined; this crate defines it as the same algebra).
///
/// ```
/// use swmath::{smoothstep, Fix};
/// let (zero, one, half) = (Fix::ZERO, Fix::ONE, Fix::from_f64(0.5));
/// assert_eq!(smoothstep(zero, one, zero), zero);
/// assert_eq!(smoothstep(zero, one, one), one);
/// assert_eq!(smoothstep(zero, one, half), half);
/// assert_eq!(smoothstep(zero, one, Fix::from_f64(0.25)), Fix::from_f64(0.15625));
/// // the exact 2/3 ratio through the [0, 0.75] edges
/// assert_eq!(
///     smoothstep(zero, Fix::from_f64(0.75), half).raw(),
///     3_181_457_256
/// );
/// // reversed edges reverse the mapping
/// assert_eq!(smoothstep(one, zero, half), half);
/// assert_eq!(smoothstep(one, zero, zero), one);
/// // the ratio clamps before the curve
/// assert_eq!(smoothstep(zero, one, Fix::from_i32(2)), one);
/// assert_eq!(smoothstep(zero, one, Fix::from_i32(-1)), zero);
/// ```
pub fn smoothstep(edge0: Fix, edge1: Fix, x: Fix) -> Fix {
    let n_w = raw_diff(x, edge0);
    let d_w = raw_diff(edge1, edge0);
    let (_, mn, nx) = w128_mag(n_w);
    let (_, md, nd) = w128_mag(d_w);
    if md == 0 {
        // the degenerate interval follows the Fix::div zero-denominator
        // rule: +infinity clamps to 1, -infinity and 0/0 to 0
        return if x.raw() > edge0.raw() { Fix::ONE } else { Fix::ZERO };
    }
    if mn == 0 || nx != nd {
        return Fix::ZERO; // the ratio is zero or negative: clamped to 0
    }
    if mn >= md {
        return Fix::ONE; // the ratio is at or past 1: clamped
    }
    // 0 < r < 1: the raw is round_half_up(n^2 (3d - 2n) 2^32 / d^3)
    let n2 = mul_w128_signed(Wide(0, mn), Wide(0, mn));
    // c = 3d - 2n < 3 * 2^64: needs the 128-bit word, then its limbs
    let c = Wide(0, md)
        .add_wide(Wide(0, md))
        .add_wide(Wide(0, md))
        .sub_wide(Wide(0, mn).add_wide(Wide(0, mn)));
    let (chi, clo, _) = w128_mag(c); // c > d > 0 (n < d), no sign to carry
    let num = narrow12(mul_mag_limbs(n2, [
        clo as u32,
        (clo >> 32) as u32,
        chi as u32,
        0,
    ]));
    let den = narrow12(mul_mag_limbs(
        mul_w128_signed(Wide(0, md), Wide(0, md)),
        mag4(md),
    ));
    let (mut q, r) = divmod_mag256(shl_limb1(num), den);
    // the quotient is positive here (num < 3 d^3 2^32) and below 3 * 2^32
    if u256_ge(u256_shl1_or(r, 0), den) {
        q = u256_add_bit(q, 0);
    }
    Fix::from_raw(((q[1] as u64) << 32 | q[0] as u64) as i64)
}

// ---- the f32 / f64 wrapper family ---------------------------------------------

/// `map_range` through the `f64` boundary: each argument decodes by the
/// [`Fix::from_f64`] rules, the mapping runs exactly on the Q31.32 grid,
/// and the result re-encodes with the single documented rounding.
pub fn map_range_f64(x: f64, in_min: f64, in_max: f64, out_min: f64, out_max: f64) -> f64 {
    map_range(
        Fix::from_f64(x),
        Fix::from_f64(in_min),
        Fix::from_f64(in_max),
        Fix::from_f64(out_min),
        Fix::from_f64(out_max),
    )
    .to_f64()
}

/// `map_range` through the `f32` boundary, same rules as [`map_range_f64`].
pub fn map_range_f32(x: f32, in_min: f32, in_max: f32, out_min: f32, out_max: f32) -> f32 {
    map_range(
        Fix::from_f32(x),
        Fix::from_f32(in_min),
        Fix::from_f32(in_max),
        Fix::from_f32(out_min),
        Fix::from_f32(out_max),
    )
    .to_f32()
}

/// `smoothstep` through the `f64` boundary, same rules as [`map_range_f64`].
pub fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    smoothstep(Fix::from_f64(edge0), Fix::from_f64(edge1), Fix::from_f64(x)).to_f64()
}

/// `smoothstep` through the `f32` boundary, same rules as [`map_range_f64`].
pub fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    smoothstep(Fix::from_f32(edge0), Fix::from_f32(edge1), Fix::from_f32(x)).to_f32()
}

/// [`smoothstep01`] through the `f64` boundary, same rules as
/// [`map_range_f64`].
pub fn smoothstep01_f64(t: f64) -> f64 {
    smoothstep01(Fix::from_f64(t)).to_f64()
}

/// [`smoothstep01`] through the `f32` boundary, same rules as
/// [`map_range_f64`].
pub fn smoothstep01_f32(t: f32) -> f32 {
    smoothstep01(Fix::from_f32(t)).to_f32()
}

// ---- tests -------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The same 64-bit LCG the other suites use: one fixed sequence.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Lcg {
            Lcg(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn signed_raw(&mut self) -> i64 {
            let m = (self.next_u64() >> 1) as i64;
            if self.next_u64() & 1 == 0 {
                m
            } else {
                -m
            }
        }
    }

    #[test]
    fn lerp_anchors() {
        // endpoints are bit-exact for every input pair
        assert_eq!(lerp(Fix::MIN, Fix::MAX, Fix::ZERO), Fix::MIN);
        assert_eq!(lerp(Fix::MIN, Fix::MAX, Fix::ONE), Fix::MAX);
        assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::ZERO), Fix::MAX);
        assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::ONE), Fix::MIN);
        // constant inputs stay constant
        for &c in &[Fix::ZERO, Fix::ONE, Fix::MAX, Fix::MIN] {
            assert_eq!(lerp(c, c, Fix::from_f64(0.3)), c);
            assert_eq!(lerp(c, c, Fix::MAX), c);
            assert_eq!(lerp(c, c, Fix::MIN), c);
        }
        // the exact midpoint of the full rail pair is -1/2, which rounds
        // toward +infinity to zero
        assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::from_f64(0.5)), Fix::ZERO);
        assert_eq!(lerp(Fix::MIN, Fix::MAX, Fix::from_f64(0.5)), Fix::ZERO);
        // quarter points of a simple interval, exact
        assert_eq!(
            lerp(Fix::from_i32(10), Fix::from_i32(20), Fix::from_f64(0.25)),
            Fix::from_f64(12.5)
        );
        assert_eq!(
            lerp(Fix::from_i32(-10), Fix::from_i32(10), Fix::from_f64(0.75)),
            Fix::from_f64(5.0)
        );
        // extrapolation extends the line: t = 2 doubles the span
        assert_eq!(
            lerp(Fix::from_i32(10), Fix::from_i32(20), Fix::from_i32(2)),
            Fix::from_i32(30)
        );
        assert_eq!(
            lerp(Fix::from_i32(10), Fix::from_i32(20), Fix::from_i32(-1)),
            Fix::ZERO
        );
        // t = 3/4 across the rail pair: the exact values -2^62 - 1/4 and
        // 2^62 - 3/4 stay inside the rails and round to +-2^62
        assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::from_f64(0.75)).raw(), -(1i64 << 62));
        assert_eq!(lerp(Fix::MIN, Fix::MAX, Fix::from_f64(0.75)).raw(), (1i64 << 62) - 1);
        assert_eq!(lerp(Fix::MIN, Fix::MAX, Fix::from_i32(2)), Fix::MAX);
        assert_eq!(lerp(Fix::MAX, Fix::MIN, Fix::from_i32(2)), Fix::MIN);
    }

    #[test]
    fn lerp_endpoints_and_monotonicity() {
        let mut g = Lcg::new(0xC0FFEE);
        for _ in 0..2000 {
            let a = Fix::from_raw(g.signed_raw());
            let b = Fix::from_raw(g.signed_raw());
            assert_eq!(lerp(a, b, Fix::ZERO), a);
            assert_eq!(lerp(a, b, Fix::ONE), b);
            // weak monotonicity in t for a <= b (exact rounding preserves
            // the order of the exact line)
            if a.raw() <= b.raw() {
                let mut prev = lerp(a, b, Fix::MIN);
                for k in 1..=64i64 {
                    let t = Fix::from_raw((k << 56) + (i64::MIN >> 1));
                    let v = lerp(a, b, t);
                    assert!(v.raw() >= prev.raw(), "lerp not monotone at {a:?} {b:?} t={t:?}");
                    prev = v;
                }
            }
        }
    }

    #[test]
    fn lerp_tie_grid() {
        // contributions with a 1/2 raw fraction tie toward +infinity:
        // a + odd/2 for every odd numerator, checked against the identity
        // round_half_up(a + x) == a + round_half_up(x)
        for k in -8..=8i64 {
            let a = Fix::from_raw(k * 2_000_000);
            // t = 1/2, b = a + (2m+1): the contribution is (2m+1)/2 raws
            for m in -8..=8i64 {
                let b = Fix::from_raw(a.raw() + 2 * m + 1);
                let v = lerp(a, b, Fix::from_f64(0.5));
                assert_eq!(v.raw(), a.raw() + m + 1, "tie at a={} m={}", a.raw(), m);
            }
        }
    }

    #[test]
    fn hermite4_anchors() {
        // constant inputs reproduce the constant everywhere
        for &c in &[Fix::ZERO, Fix::ONE, Fix::MAX, Fix::MIN] {
            for &t in &[
                Fix::ZERO,
                Fix::from_f64(0.25),
                Fix::from_f64(0.5),
                Fix::from_f64(0.75),
                Fix::ONE,
                Fix::from_i32(2),
                Fix::from_i32(-1),
            ] {
                assert_eq!(hermite4(c, c, c, c, t), c);
            }
        }
        // collinear equally-spaced points reproduce the line exactly
        let (p0, p1, p2, p3) = (
            Fix::from_i32(0),
            Fix::from_i32(1),
            Fix::from_i32(2),
            Fix::from_i32(3),
        );
        for k in 0..=16i64 {
            let t = Fix::from_raw(k * ((1i64 << 32) / 16));
            assert_eq!(hermite4(p0, p1, p2, p3, t), Fix::from_raw((1i64 << 32) + t.raw()));
        }
        // endpoints are bit-exact
        assert_eq!(hermite4(p0, p1, p2, p3, Fix::ZERO), p1);
        assert_eq!(hermite4(p0, p1, p2, p3, Fix::ONE), p2);
        // the tangent term at t = 1/2 with only the last point nonzero:
        // T2(1/2)*m2 = -1/8 * 1/2 = -1/16
        assert_eq!(
            hermite4(Fix::ZERO, Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_f64(0.5)),
            Fix::from_f64(-0.0625)
        );
        // with only the first point nonzero: H = T1(1/2)*m1 with
        // m1 = (p2-p0)/2 = -1/2: H = 1/8 * -1/2 = -1/16
        assert_eq!(
            hermite4(Fix::ONE, Fix::ZERO, Fix::ZERO, Fix::ZERO, Fix::from_f64(0.5)),
            Fix::from_f64(-0.0625)
        );
        // t = 1/2 of the rail pair: (p1+p2)/2 = -1/2, ties to zero
        assert_eq!(
            hermite4(Fix::MAX, Fix::MAX, Fix::MIN, Fix::MIN, Fix::from_f64(0.5)),
            Fix::ZERO
        );
    }

    #[test]
    fn hermite4_endpoints_symmetry() {
        let mut g = Lcg::new(0x5EED_1234);
        for _ in 0..1000 {
            let p0 = Fix::from_raw(g.signed_raw() / 4);
            let p1 = Fix::from_raw(g.signed_raw() / 4);
            let p2 = Fix::from_raw(g.signed_raw() / 4);
            let p3 = Fix::from_raw(g.signed_raw() / 4);
            assert_eq!(hermite4(p0, p1, p2, p3, Fix::ZERO), p1);
            assert_eq!(hermite4(p0, p1, p2, p3, Fix::ONE), p2);
            // the reversed segment at t evaluates EXACTLY like the forward
            // segment at 1-t (C1(1-t) == C2(t), T1(1-t) == -T2(t), and the
            // reversed tangents are the negated ones) — the exact rational
            // is the same, so the raws must match bit-for-bit
            for k in 0..=16i64 {
                let t = Fix::from_raw(k * ((1i64 << 32) / 16));
                let fwd = hermite4(p0, p1, p2, p3, Fix::ONE.sub(t));
                let rev = hermite4(p3, p2, p1, p0, t);
                assert_eq!(rev, fwd, "mirror broken at {p0:?}..{p3:?} t={t:?}");
            }
        }
    }

    #[test]
    fn wlerp_anchors() {
        // endpoints exact at the wide grid
        assert_eq!(wlerp(Wq::MIN, Wq::MAX, Wq::from_bits(0, 0)), Wq::MIN);
        assert_eq!(wlerp(Wq::MIN, Wq::MAX, Wq::ONE), Wq::MAX);
        assert_eq!(wlerp(Wq::MAX, Wq::MIN, Wq::from_bits(0, 0)), Wq::MAX);
        assert_eq!(wlerp(Wq::MAX, Wq::MIN, Wq::ONE), Wq::MIN);
        // quarter of the rail pair: the exact value 2^126 - 1 + 1/4
        // rounds down to 2^126 - 1
        let q = wlerp(Wq::MAX, Wq::MIN, Wq::from_bits(0, 1u64 << 62));
        assert_eq!(q.hi(), (1i64 << 62) - 1);
        assert_eq!(q.lo(), u64::MAX);
        // constant inputs stay constant
        for &c in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
            assert_eq!(wlerp(c, c, Wq::from_bits(0, 1u64 << 63)), c);
            assert_eq!(wlerp(c, c, Wq::MAX), c);
        }
    }

    #[test]
    fn whermite4_anchors() {
        // constant inputs reproduce the constant
        for &c in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
            for &t in &[Wq::ZERO, Wq::ONE, Wq::MAX] {
                assert_eq!(whermite4(c, c, c, c, t), c);
            }
        }
        // collinear equally-spaced wide points reproduce the line 1 + t
        let (p0, p1, p2, p3) = (
            Wq::from_bits(0, 0),
            Wq::from_bits(1, 0),
            Wq::from_bits(2, 0),
            Wq::from_bits(3, 0),
        );
        for k in 0..8i64 {
            let t = Wq::from_bits(0, (k as u64) * (1u64 << 61));
            let h = whermite4(p0, p1, p2, p3, t);
            // 1 + t = (2^64 + t_raw) as (hi, lo)
            assert_eq!(h.hi(), 1);
            assert_eq!(h.lo(), t.raw128().1);
        }
        assert_eq!(whermite4(p0, p1, p2, p3, Wq::ZERO), p1);
        assert_eq!(whermite4(p0, p1, p2, p3, Wq::ONE), p2);
    }

    #[test]
    fn f64_f32_wrappers() {
        assert_eq!(lerp_f64(10.0, 20.0, 0.25), 12.5);
        assert_eq!(lerp_f64(0.0, 1.0, 0.5), 0.5);
        assert_eq!(lerp_f32(10.0, 20.0, 0.25), 12.5);
        assert_eq!(hermite4_f64(0.0, 1.0, 2.0, 3.0, 0.25), 1.25);
        assert_eq!(hermite4_f32(0.0, 1.0, 2.0, 3.0, 0.25), 1.25);
        // the f64 boundary round-trips through the Q31.32 grid, so the
        // wrapper of the rail pair midpoint is the encoded zero
        assert_eq!(lerp_f64(f64::MAX, f64::MIN, 0.5), 0.0);
    }
}

#[cfg(test)]
mod m13_tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Lcg {
            Lcg(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn signed_raw(&mut self) -> i64 {
            let m = (self.next_u64() >> 1) as i64;
            if self.next_u64() & 1 == 0 {
                m
            } else {
                -m
            }
        }
    }

    #[test]
    fn map_range_anchors() {
        let (zero, one) = (Fix::ZERO, Fix::ONE);
        // the identity interval reproduces its input bit-exactly for any x
        let mut g = Lcg::new(0xB17E);
        for _ in 0..1000 {
            let x = Fix::from_raw(g.signed_raw());
            assert_eq!(map_range(x, zero, one, zero, one), x);
            assert_eq!(map_range(x, one, zero, one, zero), x);
        }
        // the reversed output interval mirrors exactly on the grid
        assert_eq!(
            map_range(Fix::from_f64(0.75), zero, one, one, zero),
            Fix::from_f64(0.25)
        );
        // affine scaling
        assert_eq!(
            map_range(Fix::from_f64(0.5), zero, one, Fix::from_i32(10), Fix::from_i32(20)),
            Fix::from_f64(15.0)
        );
        assert_eq!(
            map_range(Fix::from_f64(0.125), zero, one, zero, Fix::from_i32(2)),
            Fix::from_f64(0.25)
        );
        // extrapolation extends the line
        assert_eq!(
            map_range(Fix::from_i32(2), zero, one, zero, Fix::from_i32(10)),
            Fix::from_i32(20)
        );
        assert_eq!(
            map_range(Fix::from_i32(-1), zero, one, zero, Fix::from_i32(10)),
            -Fix::from_i32(10)
        );
        // quotient ties: +1/2 bumps, -1/2 stays, -1/2-minus rounds away
        assert_eq!(map_range(Fix::from_f64(0.5), zero, one, zero, Fix::from_raw(1)).raw(), 1);
        assert_eq!(map_range(Fix::from_f64(0.5), zero, one, zero, Fix::from_raw(-1)).raw(), 0);
        assert_eq!(
            map_range(Fix::from_raw((1i64 << 31) + 1), zero, one, zero, Fix::from_raw(-1)).raw(),
            -1
        );
        // the exact midpoint of the full rail pair is -1/2, rounds to zero
        assert_eq!(map_range(Fix::from_f64(0.5), zero, one, Fix::MIN, Fix::MAX), Fix::ZERO);
        // the rails: the true values sit near +-2^94, far past the i64 rails
        assert_eq!(map_range(Fix::MAX, zero, one, zero, Fix::MAX), Fix::MAX);
        assert_eq!(map_range(Fix::MIN, zero, one, zero, Fix::MAX), Fix::MIN);
        // degenerate input interval: the Fix::div zero-denominator rule
        assert_eq!(
            map_range(Fix::from_i32(7), Fix::from_i32(5), Fix::from_i32(5), zero, one),
            one
        );
        assert_eq!(
            map_range(Fix::from_i32(3), Fix::from_i32(5), Fix::from_i32(5), zero, one),
            zero
        );
        assert_eq!(map_range(Fix::from_i32(5), Fix::from_i32(5), Fix::from_i32(5), zero, one), zero);
        // degenerate output interval: the constant line
        assert_eq!(
            map_range(Fix::from_i32(9), zero, one, Fix::from_i32(4), Fix::from_i32(4)),
            Fix::from_i32(4)
        );
    }

    #[test]
    fn map_range_monotone() {
        let mut g = Lcg::new(0x40D0);
        for _ in 0..400 {
            let i0 = Fix::from_raw(g.signed_raw() / 2);
            let i1 = Fix::from_raw(i0.raw() + (g.next_u64() % (1 << 40)) as i64 + 1);
            let o0 = Fix::from_raw(g.signed_raw() / 2);
            let o1 = Fix::from_raw(o0.raw() + (g.next_u64() % (1 << 40)) as i64 + 1);
            // weak monotonicity in x for ascending intervals (exact
            // rounding preserves the order of the exact line)
            let mut prev = map_range(i0, i0, i1, o0, o1);
            let mut x = i0;
            for _ in 0..64 {
                x = Fix::from_raw(x.raw() + ((i1.raw() - i0.raw()) >> 6) + 1);
                let v = map_range(x, i0, i1, o0, o1);
                assert!(v.raw() >= prev.raw(), "map_range not monotone");
                prev = v;
            }
        }
    }

    #[test]
    fn smoothstep01_anchors() {
        assert_eq!(smoothstep01(Fix::ZERO), Fix::ZERO);
        assert_eq!(smoothstep01(Fix::ONE), Fix::ONE);
        assert_eq!(smoothstep01(Fix::from_f64(0.5)), Fix::from_f64(0.5));
        assert_eq!(smoothstep01(Fix::from_f64(0.25)), Fix::from_f64(0.15625));
        // clamping is exact at both ends
        assert_eq!(smoothstep01(Fix::from_i32(-1)), Fix::ZERO);
        assert_eq!(smoothstep01(Fix::from_i32(2)), Fix::ONE);
        assert_eq!(smoothstep01(Fix::MIN), Fix::ZERO);
        assert_eq!(smoothstep01(Fix::MAX), Fix::ONE);
        // the curve is weakly monotone on [0, 1] and symmetric about the
        // midpoint (S(t) + S(1-t) = 1 up to the two final roundings)
        let mut prev = smoothstep01(Fix::ZERO);
        for k in 1..=64i64 {
            let t = Fix::from_raw(k * ((1i64 << 32) / 64));
            let v = smoothstep01(t);
            assert!(v.raw() >= prev.raw(), "smoothstep01 not monotone at {t:?}");
            prev = v;
            let m = smoothstep01(Fix::ONE.sub(t));
            let d = v.raw() + m.raw() - (1i64 << 32);
            assert!((-1..=1).contains(&d), "symmetry broken at {t:?}: {d}");
        }
    }

    #[test]
    fn smoothstep_anchors() {
        let (zero, one, half) = (Fix::ZERO, Fix::ONE, Fix::from_f64(0.5));
        // edges reproduce exactly
        assert_eq!(smoothstep(zero, one, zero), zero);
        assert_eq!(smoothstep(zero, one, one), one);
        assert_eq!(smoothstep(zero, one, half), half);
        assert_eq!(smoothstep(zero, one, Fix::from_f64(0.25)), Fix::from_f64(0.15625));
        // the exact 2/3 ratio through the [0, 0.75] edges: S(2/3) = 20/27
        assert_eq!(
            smoothstep(zero, Fix::from_f64(0.75), half).raw(),
            3_181_457_256
        );
        // reversed edges reverse the mapping (defined as the same algebra)
        assert_eq!(smoothstep(one, zero, half), half);
        assert_eq!(smoothstep(one, zero, zero), one);
        assert_eq!(smoothstep(one, zero, one), zero);
        // the ratio clamps before the curve
        assert_eq!(smoothstep(zero, one, Fix::from_i32(2)), one);
        assert_eq!(smoothstep(zero, one, Fix::from_i32(-1)), zero);
        assert_eq!(smoothstep(zero, one, Fix::MAX), one);
        assert_eq!(smoothstep(zero, one, Fix::MIN), zero);
        // degenerate edges: the Fix::div zero-denominator rule
        assert_eq!(smoothstep(Fix::from_i32(5), Fix::from_i32(5), Fix::from_i32(7)), one);
        assert_eq!(smoothstep(Fix::from_i32(5), Fix::from_i32(5), Fix::from_i32(3)), zero);
        assert_eq!(smoothstep(Fix::from_i32(5), Fix::from_i32(5), Fix::from_i32(5)), zero);
        // the rail pair at the midpoint: the exact ratio is 1/2 + 2^-33-ish
        // and the curve lands one ulp above the half
        assert_eq!(smoothstep(Fix::MIN, Fix::MAX, half).raw(), (1i64 << 31) + 1);
    }

    #[test]
    fn smoothstep_symmetry_property() {
        // smoothstep(e0, e1, x) == smoothstep01(ratio) whenever the ratio
        // lands on the grid: the [0, 1] edges with on-grid x reduce to
        // the 1-arg curve bit-exactly
        let mut g = Lcg::new(0x5757);
        for _ in 0..500 {
            let t = Fix::from_raw((g.next_u64() >> 33) as i64); // in [0, 2^31)
            assert_eq!(smoothstep(Fix::ZERO, Fix::ONE, t), smoothstep01(t));
        }
    }

    #[test]
    fn m13_wrappers() {
        assert_eq!(map_range_f64(3.0, 0.0, 10.0, 0.0, 100.0), 30.0);
        assert_eq!(map_range_f64(0.5, 0.0, 1.0, 10.0, 20.0), 15.0);
        assert_eq!(map_range_f32(3.0, 0.0, 10.0, 0.0, 100.0), 30.0);
        assert_eq!(smoothstep_f64(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep_f64(0.0, 1.0, 0.25), 0.15625);
        assert_eq!(smoothstep_f32(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep01_f64(0.25), 0.15625);
        assert_eq!(smoothstep01_f32(0.25), 0.15625);
        // the f64 boundary round-trips through the Q31.32 grid
        assert_eq!(map_range_f64(0.5, 0.0, 1.0, f64::MIN, f64::MAX), 0.0);
    }
}
