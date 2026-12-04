//! Hyperbolic functions and their inverses (M10): [`sinh`], [`cosh`],
//! [`tanh`], [`asinh`], [`acosh`], [`atanh`], built on the exp/log/expm1/
//! log1p machinery of [`crate::explog`] and the exact [`sqrt`] of
//! [`crate::sqrt`].
//!
//! Branch structure (mirrored 1:1 by the codegen simulator, which is what
//! makes the golden vectors bit-exact):
//!
//! * `sinh`/`cosh`: a pinned odd (even) series `a*(1 + a^2*M(a^2))` on
//!   `|x| <= 1/2` — the square `a^2` enters EXACTLY at `2^64` scale, never
//!   through a rounded `Q31.32` multiply; `(exp(x) +- exp(-x))/2` on
//!   `|x| <= 21` (integer-subtraction exact, no cancellation); above, the
//!   exact identities `e^(x-ln2) -+ e^(-x-ln2)` — these keep working past
//!   `exp`'s own saturation boundary at `x = 31*ln2`, and exp's rail there
//!   IS the sinh/cosh rail (both saturate at `x = 32*ln2`, so the `MAX`
//!   absorption is exact, not an approximation).
//! * `tanh`: `expm1(2x)/(1 + exp(2x))` on `|x| <= 1.5` (expm1 keeps
//!   relative accuracy where `exp` would lose it); above, `1 - 2t/(1+t)`
//!   with `t = exp(-2|x|)` — the quotient form stays meaningful down to
//!   `t = 1` raw unit, and `t = 0` (huge `|x|`) falls out to exactly +-1.
//! * `asinh`: pinned odd series on `|x| <= 1/2`; `ln(x + sqrt(x^2 + 1))`
//!   while `x^2` fits the type (`|x| <= 46340`); above, `ln(x) + ln2 +
//!   log1p((sqrt(1 + 1/x^2) - 1)/2)` — the `ln(a) + ln2` split never
//!   saturates (a naive `log(2x)` would break for `|x| > MAX/2`), and the
//!   saturated `x^2` degrades gracefully to the correct `ln(2x)`
//!   asymptotics. `asinh` never rails: its largest value, `asinh(MAX) =
//!   ln(2*MAX) = 22.18`, still fits the type.
//! * `acosh`: `x <= 1` clamps to `0` (the domain edge, same convention as
//!   sqrt of negatives); `1 < x < 2` uses `log1p(t + sqrt(2t + t^2))` with
//!   the EXACT `t = x - 1` and the radicand formed at `2^64` scale in wide
//!   arithmetic (rounding `t^2` first would cost ~8 raw ulps near `x = 1`);
//!   above, `ln(x) + ln2 + log1p(-w)`, `w = (1 - sqrt(1 - 1/x^2))/2`.
//!   `asinh` and `acosh` never saturate: their largest values,
//!   `ln(2*MAX) = 22.18`, fit the type.
//! * `atanh`: pinned odd series on `|x| <= 1/2`; `(ln(1+a) - ln(1-a))/2`
//!   on `(0.5, 1)` — the difference form survives all the way to `a = 1 -
//!   2^-32` because both logs stay small numbers (a division-based form
//!   would overflow); `|x| >= 1` saturates to `+-MAX`, the infinity
//!   analogue.
//!
//! Audited against a 60-digit reference (1 ulp = 2^-32, absolute for
//! |result| <= 1, relative above) over 118k in-range points plus rail
//! checks: sinh 0.755, cosh 0.687, tanh 0.696, asinh 0.500, acosh 1.696,
//! atanh 0.978 ulps maximum. Inverse pairs are not self-correcting in
//! fixed point (a 1-ulp sinh error passes through asinh amplified by
//! 1/cosh), which is why acosh carries the 1.7 ulps.

use crate::consts::{ASINH_COEFFS, ATANH_COEFFS, COSH_COEFFS, LN2_0, SINH_COEFFS};
use crate::explog::{exp, expm1, log, log1p};
use crate::fix::Fix;
use crate::sqrt::{isqrt96, sqrt};
use crate::trig::{mul_wide, rnd64, wn};

/// ln2 as a Q31.32 constant (truncated, 0.09 raw ulp bias): the sinh/cosh
/// tail identity and acosh's +ln2 offset use it; the 0.09 ulp input error
/// reaches exp/log as a sub-ulp argument shift.
const LN2_FIX: Fix = Fix::from_raw(LN2_0);

/// Branch boundaries, in raw units: 1/2, 1, 1.5, 2, 21, 46340.
const HALF_RAW: i64 = 1i64 << 31;
const ONE_RAW: i64 = 1i64 << 32;
const TANH_LIM: i64 = 3i64 << 31;
const ACOSH_LIM: i64 = 2i64 << 32;
const MID_LIM: i64 = 21i64 << 32;
const SQRT_LIM: i64 = 46340i64 << 32;

const TWO: Fix = Fix::from_i32(2);

/// `a * (1 + a^2 * M(a^2))` with the pinned leading `2^62` (the shared
/// odd-series body of [`sinh`], [`asinh`] and [`atanh`]); `a` is the raw
/// magnitude, `0 < a <= 1/2`. The square is the EXACT 128-bit product
/// (`mul_wide(a, a)`, scale `2^64`, `<= 2^62` so it fits an `i64`), never
/// a rounded `Q31.32` multiply — rounding `a^2` first would inject up to
/// half a raw ulp into the Horner chain and cost several ulps at the
/// branch edge. One final wide rounding: `a * S` at scale `2^94` shifts
/// by 62 straight to `Q31.32`.
fn odd_series(a: i64, coeffs: &[i64]) -> i64 {
    let t = mul_wide(a, a).low_i64();
    debug_assert!((0..=(1i64 << 62)).contains(&t), "series input above 1/2");
    let mut h = *coeffs.last().unwrap();
    let mut i = coeffs.len() - 2;
    while i >= 1 {
        let p = mul_wide(t, h);
        debug_assert!(p.0.abs() < (1i64 << 61), "series Horner product");
        h = coeffs[i] + p.rnd_shr(64).low_i64();
        debug_assert!(h.abs() < (1i64 << 62) / 4 * 7, "series Horner accumulator");
        i -= 1;
    }
    let s = coeffs[0] + mul_wide(t, h).rnd_shr(64).low_i64();
    debug_assert!(
        ((1i64 << 62) / 10 * 9..(1i64 << 62) / 20 * 27).contains(&s),
        "series value out of range"
    );
    let r = mul_wide(a, s).rnd_shr(62).low_i64();
    debug_assert!(r.abs() < (11i64 * ONE_RAW) / 16, "series result out of range");
    r
}

/// Hyperbolic sine of `x`; argument and result are Q31.32 fixed-point
/// numbers.
///
/// Maximum error 0.755 relative ulps over the whole domain (absolute ulps
/// for |sinh| <= 1, relative above), measured against a 60-digit
/// reference. Odd: `sinh(-x) == -sinh(x)`. `sinh(0)` is exactly 0; rails
/// at the type boundary come from exp's saturation absorbed to `MAX`
/// (`|x| >= 32*ln2`, i.e. sinh itself leaves the type): `sinh(Fix::MAX) ==
/// Fix::MAX`, `sinh(Fix::MIN) == Fix::MIN`. Monotone by construction of
/// the audit contract. Total: never panics, identical bits in debug and
/// release.
///
/// ```
/// use swmath::{sinh, Fix};
/// assert_eq!(sinh(Fix::ZERO), Fix::ZERO);
/// assert_eq!(sinh(Fix::from_i32(1)).raw(), 5047450693); // sinh(1)
/// assert_eq!(sinh(Fix::from_i32(2)).raw(), 15577246841); // sinh(2)
/// // the tail identity e^(x-ln2) - e^(-x-ln2) survives exp's saturation:
/// assert_eq!(sinh(Fix::MAX), Fix::MAX);
/// assert_eq!(sinh(Fix::MIN), -Fix::MAX); // one ulp above the MIN rail
/// ```
pub fn sinh(x: Fix) -> Fix {
    let v = x.raw();
    let neg = v < 0;
    let a = if neg { Fix::from_raw(v).neg().raw() } else { v };
    let r = if a <= HALF_RAW {
        odd_series(a, &SINH_COEFFS)
    } else if a <= MID_LIM {
        // (e^a - e^-a) / 2: both terms >= e^0.5, so the subtraction loses
        // nothing (exact integer difference); one halving round
        let e1 = exp(Fix::from_raw(a)).raw();
        let e2 = exp(Fix::from_raw(-a)).raw();
        let d = e1 - e2;
        debug_assert!(d >= 0, "sinh mid difference");
        rnd64(d, 1)
    } else {
        // e^(a-ln2) - e^(-a-ln2), exact identities for e^a/2 -+ e^-a/2;
        // exp(a - ln2) saturates exactly where sinh(a) = e^a/2 leaves the
        // type, so the MAX absorption IS the rail
        let t1 = exp(Fix::from_raw(a - LN2_0)).raw();
        if t1 == i64::MAX {
            i64::MAX
        } else {
            let t2 = exp(Fix::from_raw(a).add(LN2_FIX).neg()).raw();
            let d = t1 - t2;
            debug_assert!(d > 0, "sinh tail sign");
            d
        }
    };
    if neg { Fix::from_raw(r).neg() } else { Fix::from_raw(r) }
}

/// Hyperbolic cosine of `x`; argument and result are Q31.32 fixed-point
/// numbers.
///
/// Maximum error 0.687 relative ulps over the whole domain (absolute ulps
/// for |cosh| <= 1, relative above). Even: `cosh(-x) == cosh(x)`;
/// `cosh(0)` is exactly 1 (the `a^2` factor zeroes the series correction);
/// `cosh^2 - sinh^2 == 1` holds to within the accumulated rounding of the
/// two functions (a few tens of raw ulps on the squares). Rails like
/// [`sinh`]: `cosh(Fix::MAX) == Fix::MAX`, reached exactly where `cosh`
/// itself leaves the type.
///
/// ```
/// use swmath::{cosh, sinh, Fix};
/// assert_eq!(cosh(Fix::ZERO), Fix::ONE);
/// assert_eq!(cosh(Fix::from_i32(1)).raw(), 6627480862); // cosh(1)
/// // evenness survives the sign (MIN saturates like MAX):
/// assert_eq!(cosh(Fix::MIN), cosh(Fix::MAX));
/// assert_eq!(cosh(Fix::MAX), Fix::MAX);
/// // the fundamental identity, to within the two functions' rounding:
/// let a = Fix::from_i32(2);
/// let id = cosh(a).mul(cosh(a)) - sinh(a).mul(sinh(a));
/// assert!((id - Fix::ONE).raw().abs() <= 64);
/// ```
pub fn cosh(x: Fix) -> Fix {
    let v = x.raw();
    let a = if v < 0 { Fix::from_raw(v).neg().raw() } else { v };
    if a <= HALF_RAW {
        // cosh(a) = 1 + a^2*C(a^2): the square enters exactly at 2^64
        // scale (same argument as odd_series), W = (cosh(a)-1) * 2^62,
        // then one rounding to the grid; C(0) == 1/2 quantizes exactly,
        // so cosh(0) == 1 with no correction term at all
        let t = mul_wide(a, a).low_i64();
        debug_assert!((0..=(1i64 << 62)).contains(&t), "cosh series input");
        let mut h = *COSH_COEFFS.last().unwrap();
        let mut i = COSH_COEFFS.len() - 2;
        while i >= 1 {
            let p = mul_wide(t, h);
            debug_assert!(p.0.abs() < (1i64 << 61), "cosh Horner product");
            h = COSH_COEFFS[i] + p.rnd_shr(64).low_i64();
            debug_assert!(h > 0 && h < (1i64 << 62), "cosh Horner accumulator");
            i -= 1;
        }
        let c = COSH_COEFFS[0] + mul_wide(t, h).rnd_shr(64).low_i64();
        debug_assert!(
            ((1i64 << 61)..(1i64 << 62)).contains(&c),
            "cosh series value"
        );
        let w = mul_wide(t, c).rnd_shr(64).low_i64();
        debug_assert!((0..(1i64 << 62) / 100 * 13).contains(&w), "cosh series w");
        Fix::ONE.add(Fix::from_raw(rnd64(w, 30)))
    } else if a <= MID_LIM {
        // (e^a + e^-a) / 2: exact integer sum, one halving round — the
        // result is already the full cosh (no +1 here, unlike the series)
        let e1 = exp(Fix::from_raw(a)).raw();
        let e2 = exp(Fix::from_raw(-a)).raw();
        let d = e1 + e2;
        debug_assert!(d >= 0, "cosh mid sum");
        Fix::from_raw(rnd64(d, 1))
    } else {
        let t1 = exp(Fix::from_raw(a - LN2_0)).raw();
        if t1 == i64::MAX {
            Fix::MAX
        } else {
            let t2 = exp(Fix::from_raw(a).add(LN2_FIX).neg()).raw();
            let d = t1 + t2;
            debug_assert!(d > 0, "cosh tail sum");
            Fix::from_raw(d)
        }
    }
}

/// Hyperbolic tangent of `x`; argument and result are Q31.32 fixed-point
/// numbers.
///
/// Maximum error 0.696 relative ulps over the whole domain. Odd:
/// `tanh(-x) == -tanh(x)`; `tanh(0)` is exactly 0. The result saturates at
/// `+-1` (both exactly representable): `tanh(Fix::MAX) == Fix::ONE`,
/// `tanh(Fix::MIN) == -Fix::ONE`. The `1 - 2t/(1+t)` tail keeps full raw
/// precision all the way down to `t = 1` (`|x| = 11`), one ulp class above
/// the naive `1 - 2t` form. Total: never panics, identical bits in debug
/// and release.
///
/// ```
/// use swmath::{sinh, tanh, Fix};
/// assert_eq!(tanh(Fix::ZERO), Fix::ZERO);
/// assert_eq!(tanh(Fix::from_i32(1)).raw(), 3271021993); // tanh(1)
/// assert_eq!(tanh(Fix::from_raw(6442450944)).raw(), 3887582147); // tanh(1.5)
/// // rails: tanh saturates at exactly +-1
/// assert_eq!(tanh(Fix::MAX), Fix::ONE);
/// assert_eq!(tanh(Fix::MIN), -Fix::ONE);
/// // agrees with sinh/cosh to a few ulps of the quotient:
/// let a = Fix::from_i32(1);
/// let d = (tanh(a).mul(cosh_fast()) - sinh(a)).raw().abs();
/// assert!(d <= 32);
/// # fn cosh_fast() -> Fix { swmath::cosh(Fix::from_i32(1)) }
/// ```
pub fn tanh(x: Fix) -> Fix {
    let v = x.raw();
    let neg = v < 0;
    let a = if neg { Fix::from_raw(v).neg().raw() } else { v };
    let r = if a <= TANH_LIM {
        // expm1(2a) / (1 + exp(2a)): expm1 keeps relative accuracy where
        // exp(2x)-1 would lose it; the denominator is >= 2, the division
        // is rail-safe (numerator and denominator are both positive)
        let two_a = TWO.mul(Fix::from_raw(a));
        expm1(two_a).div(Fix::ONE.add(exp(two_a)))
    } else {
        // 1 - 2t/(1+t), t = exp(-2a): the quotient form stays meaningful
        // at t = 1 raw unit (|x| ~ 11) and reaches exactly +-1 at t = 0
        let two_a = TWO.mul(Fix::from_raw(a)); // saturating past |x| = MAX/2
        let t = exp(two_a.neg());
        debug_assert!(t >= Fix::ZERO && t.raw() <= HALF_RAW, "tanh tail t");
        Fix::ONE.sub(TWO.mul(t).div(Fix::ONE.add(t)))
    };
    if neg { r.neg() } else { r }
}

/// Inverse hyperbolic sine of `x`; argument and result are Q31.32
/// fixed-point numbers.
///
/// Maximum error 0.5 relative ulps over the whole domain. Odd:
/// `asinh(-x) == -asinh(x)`; `asinh(0)` is exactly 0. NO rails: the
/// largest value, `asinh(Fix::MAX) = ln(2*MAX) = 22.18`, still fits the
/// type — the tail's `ln(a) + ln2` split is what makes that reachable (a
/// naive `log(2a)` saturates for `|x| > MAX/2` and loses the factor two).
///
/// ```
/// use swmath::{asinh, Fix};
/// assert_eq!(asinh(Fix::ZERO), Fix::ZERO);
/// assert_eq!(asinh(Fix::from_i32(1)).raw(), 3785470732); // asinh(1)
/// assert_eq!(asinh(Fix::from_i32(2)).raw(), 6200367153); // asinh(2)
/// // ln(2*MAX) still fits — asinh never saturates:
/// assert_eq!(asinh(Fix::MAX).raw(), 95265423098);
/// assert_eq!(asinh(Fix::MIN).raw(), -95265423098);
/// ```
pub fn asinh(x: Fix) -> Fix {
    let v = x.raw();
    let neg = v < 0;
    let a = if neg { Fix::from_raw(v).neg().raw() } else { v };
    let r = if a <= HALF_RAW {
        odd_series(a, &ASINH_COEFFS)
    } else if a <= SQRT_LIM {
        // ln(a + sqrt(a^2 + 1)): a^2 fits the type below 46340 (46341^2
        // would saturate), so the direct form is exact enough here
        let a2 = Fix::from_raw(a).mul(Fix::from_raw(a));
        let s = sqrt(Fix::ONE.add(a2));
        log(Fix::from_raw(a).add(s)).raw()
    } else {
        // ln(a) + ln2 + log1p((sqrt(1 + 1/a^2) - 1)/2): the split never
        // saturates, and a saturated a^2 degrades gracefully to u = 1/MAX,
        // i.e. to the correct ln(2a) asymptotics (the correction is below
        // half a raw ulp from a = 46341 upward)
        let u = Fix::ONE.div(Fix::from_raw(a).mul(Fix::from_raw(a)));
        let s1 = sqrt(Fix::ONE.add(u));
        let w = Fix::from_raw(HALF_RAW).mul(s1.sub(Fix::ONE));
        debug_assert!(w >= Fix::ZERO && w.raw() <= (1i64 << 30), "asinh tail w");
        Fix::from_raw(log(Fix::from_raw(a)).raw())
            .add(LN2_FIX)
            .add(log1p(w))
            .raw()
    };
    if neg { Fix::from_raw(r).neg() } else { Fix::from_raw(r) }
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is `sinh` of the
/// *converted* input; NaN converts to zero (hence `0.0`), rails return as
/// floats (`2147483648.0` / `0.0` — never infinity).
pub fn sinh_f64(x: f64) -> f64 {
    sinh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`sinh_f64`].
pub fn sinh_f32(x: f32) -> f32 {
    sinh(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out, same conversion rules as
/// [`sinh_f64`] (even function; `cosh_f64(NaN) == 1.0` since NaN converts
/// to zero).
pub fn cosh_f64(x: f64) -> f64 {
    cosh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`cosh_f64`].
pub fn cosh_f32(x: f32) -> f32 {
    cosh(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out; NaN converts to zero, so
/// `tanh_f64(NaN) == 0.0`, `tanh_f64(+-inf) == +-1.0`.
pub fn tanh_f64(x: f64) -> f64 {
    tanh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`tanh_f64`].
pub fn tanh_f32(x: f32) -> f32 {
    tanh(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out; NaN converts to zero, so
/// `asinh_f64(NaN) == 0.0`; never saturates (see [`asinh`]).
pub fn asinh_f64(x: f64) -> f64 {
    asinh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`asinh_f64`].
pub fn asinh_f32(x: f32) -> f32 {
    asinh(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out; `x <= 1.0` (including NaN,
/// which converts to zero) returns `0.0`; never saturates (see [`acosh`]).
pub fn acosh_f64(x: f64) -> f64 {
    acosh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`acosh_f64`].
pub fn acosh_f32(x: f32) -> f32 {
    acosh(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out; NaN converts to zero, so
/// `atanh_f64(NaN) == 0.0`; `|x| >= 1.0` rails to `+-2147483648.0`.
pub fn atanh_f64(x: f64) -> f64 {
    atanh(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`atanh_f64`].
pub fn atanh_f32(x: f32) -> f32 {
    atanh(Fix::from_f32(x)).to_f32()
}

/// Inverse hyperbolic cosine of `x`; argument and result are Q31.32
/// fixed-point numbers.
///
/// Domain `x >= 1`: inputs below 1 clamp to `0`, the value at the domain
/// edge (the same clamp-to-the-nearest-valid-boundary convention as sqrt
/// of negatives returning 0). Maximum error 1.696 relative ulps over
/// `x > 1` — the honest floor, since a 1-ulp `cosh` error passes through
/// the inverse amplified by `1/sinh` (inverse pairs are NOT self-correcting
/// in fixed point). `acosh(1)` is exactly 0. NO rails: the largest value,
/// `acosh(Fix::MAX) = ln(2*MAX) = 22.18`, still fits the type — the
/// `ln(x) + ln2` tail split never saturates.
///
/// ```
/// use swmath::{acosh, Fix};
/// // clamp to the domain edge:
/// assert_eq!(acosh(Fix::ZERO), Fix::ZERO);
/// assert_eq!(acosh(Fix::ONE), Fix::ZERO);
/// assert_eq!(acosh(Fix::from_raw(4294967295)), Fix::ZERO);
/// assert_eq!(acosh(Fix::from_i32(2)).raw(), 5656291096); // acosh(2)
/// assert_eq!(acosh(Fix::from_f64(1.5)).raw(), 4133578102); // acosh(1.5)
/// // ln(2*MAX) still fits — acosh never saturates:
/// assert_eq!(acosh(Fix::MAX).raw(), 95265423096);
/// ```
pub fn acosh(x: Fix) -> Fix {
    let v = x.raw();
    if v <= ONE_RAW {
        return Fix::ZERO;
    }
    if v < ACOSH_LIM {
        // log1p(t + sqrt(2t + t^2)) with t = x - 1 EXACT: the radicand is
        // formed at 2^64 scale in wide arithmetic — rounding t^2 to Q31.32
        // first would inject half a raw ulp into sqrt's input and cost ~8
        // raw ulps near x = 1
        let t = v - ONE_RAW;
        let tt = mul_wide(t, t); // t^2 * 2^64 (t < 2^32, so < 2^64)
        let t32 = wn(t).shl32(); // t * 2^32
        let n = tt.add_wide(t32).add_wide(t32);
        debug_assert!(n.0 >= 0 && n.0 < 4, "acosh radicand out of range");
        let (root, rem) = isqrt96(n.0 as u64, n.1);
        let s = (root + (rem > root) as u64) as i64; // sqrt(2t + t^2) * 2^32
        debug_assert!(s > 0 && s < (7i64 << 31), "acosh sqrt out of range");
        log1p(Fix::from_raw(t).add(Fix::from_raw(s)))
    } else {
        // ln(x) + ln2 + log1p(-w), w = (1 - sqrt(1 - 1/x^2))/2 in
        // [0, 0.067]: log1p takes the series path there, sub-ulp; the
        // saturating adds provide the rail for x > MAX/2
        let u = Fix::ONE.div(Fix::from_raw(v).mul(Fix::from_raw(v)));
        let s1 = sqrt(Fix::ONE.sub(u));
        let w = Fix::from_raw(HALF_RAW).mul(Fix::ONE.sub(s1));
        debug_assert!(w >= Fix::ZERO && w.raw() <= (1i64 << 30), "acosh tail w");
        Fix::from_raw(log(x).raw())
            .add(LN2_FIX)
            .add(log1p(w.neg()))
    }
}

/// Inverse hyperbolic tangent of `x`; argument and result are Q31.32
/// fixed-point numbers.
///
/// Domain `|x| < 1`: `|x| >= 1` saturates to `+-MAX`, the infinity analogue
/// (`atanh(+-1) = +-inf` mathematically). Maximum error 0.978 relative
/// ulps over `|x| < 1`. Odd: `atanh(-x) == -atanh(x)`; `atanh(0)` is
/// exactly 0. The difference form `(ln(1+a) - ln(1-a))/2` survives all the
/// way to `a = 1 - 2^-32` because both logs stay small numbers — a
/// division-based form would overflow the quotient long before that.
///
/// ```
/// use swmath::{atanh, Fix};
/// assert_eq!(atanh(Fix::ZERO), Fix::ZERO);
/// assert_eq!(atanh(Fix::from_raw(2147483648)).raw(), 2359251925); // atanh(0.5)
/// // the largest representable atanh, at x = 1 - 2^-32:
/// assert_eq!(atanh(Fix::from_raw(4294967295)).raw(), 49121233785);
/// // |x| >= 1 rails to +-MAX (the infinity analogue):
/// assert_eq!(atanh(Fix::ONE), Fix::MAX);
/// assert_eq!(atanh(Fix::MIN), -Fix::MAX); // one ulp above the MIN rail
/// assert_eq!(atanh(Fix::MAX), Fix::MAX);
/// ```
pub fn atanh(x: Fix) -> Fix {
    let v = x.raw();
    let neg = v < 0;
    let a = if neg { Fix::from_raw(v).neg().raw() } else { v };
    let r = if a >= ONE_RAW {
        i64::MAX
    } else if a <= HALF_RAW {
        odd_series(a, &ATANH_COEFFS)
    } else {
        // (ln(1+a) - ln(1-a)) / 2: both logs are small numbers (l2 reaches
        // ln(2^-32) = -22.18, comfortably inside the type), so the
        // difference is exact integer arithmetic + one halving round
        let l1 = log(Fix::ONE.add(Fix::from_raw(a))).raw();
        let l2 = log(Fix::ONE.sub(Fix::from_raw(a))).raw();
        let d = l1 - l2;
        debug_assert!(d > 0, "atanh mid difference");
        rnd64(d, 1)
    };
    if neg { Fix::from_raw(r).neg() } else { Fix::from_raw(r) }
}

#[cfg(test)]
mod tests {
    use super::{
        acosh, acosh_f32, acosh_f64, asinh, asinh_f32, asinh_f64, atanh, atanh_f32, atanh_f64,
        cosh, cosh_f32, cosh_f64, sinh, sinh_f32, sinh_f64, tanh, tanh_f32, tanh_f64,
    };
    use crate::explog::exp;
    use crate::fix::Fix;

    #[test]
    fn sinh_golden() {
        // bit-exact vectors from codegen/gen_hyperbolic.py (mpmath-60 audited)
        assert_eq!(sinh(Fix::ZERO).raw(), 0);
        assert_eq!(sinh(Fix::from_raw(1)).raw(), 1);
        assert_eq!(sinh(Fix::from_raw(1073741824)).raw(), 1084961639);
        assert_eq!(sinh(Fix::from_raw(2147483648)).raw(), 2238087295);
        assert_eq!(sinh(Fix::from_raw(2147483649)).raw(), 2238087296);
        assert_eq!(sinh(Fix::from_raw(17179869184)).raw(), 117209301870);
        assert_eq!(sinh(Fix::from_raw(42949672960)).raw(), 47301475025304);
        assert_eq!(sinh(Fix::from_raw(90194313216)).raw(), 2832135224255616380);
        assert_eq!(sinh(Fix::from_raw(90194313217)).raw(), 2832135225574432115);
        assert_eq!(sinh(Fix::from_raw(94489280512)).raw(), 7698541718770918951);
        assert_eq!(sinh(Fix::from_raw(107374182400)).raw(), 9223372036854775807);
        assert_eq!(sinh(Fix::from_raw(171798691840)).raw(), 9223372036854775807);
        assert_eq!(sinh(Fix::from_raw(9223372036854775807)).raw(), 9223372036854775807);
        assert_eq!(sinh(Fix::from_raw(-42949672960)).raw(), -47301475025304);
        assert_eq!(sinh(Fix::from_raw(-4611686018427387904)).raw(), -9223372036854775807);
        assert_eq!(sinh(Fix::MAX), Fix::MAX);
        assert_eq!(sinh(Fix::MIN), -Fix::MAX);
    }

    #[test]
    fn cosh_golden() {
        assert_eq!(cosh(Fix::ZERO).raw(), 4294967296);
        assert_eq!(cosh(Fix::from_raw(1)).raw(), 4294967296);
        assert_eq!(cosh(Fix::from_raw(1073741824)).raw(), 4429885533);
        assert_eq!(cosh(Fix::from_raw(2147483648)).raw(), 4843116643);
        assert_eq!(cosh(Fix::from_raw(17179869184)).raw(), 117287966940);
        assert_eq!(cosh(Fix::from_raw(42949672960)).raw(), 47301475220295);
        assert_eq!(cosh(Fix::from_raw(90194313216)).raw(), 2832135224255616383);
        assert_eq!(cosh(Fix::from_raw(90194313217)).raw(), 2832135225574432119);
        assert_eq!(cosh(Fix::from_raw(107374182400)).raw(), 9223372036854775807);
        assert_eq!(cosh(Fix::from_raw(171798691840)).raw(), 9223372036854775807);
        assert_eq!(cosh(Fix::from_raw(9223372036854775807)).raw(), 9223372036854775807);
        assert_eq!(cosh(Fix::from_raw(-42949672960)).raw(), 47301475220295);
        assert_eq!(cosh(Fix::MIN), Fix::MAX); // even: clamps like MAX
        assert_eq!(cosh(Fix::MAX), Fix::MAX);
    }

    #[test]
    fn tanh_golden() {
        assert_eq!(tanh(Fix::ZERO).raw(), 0);
        assert_eq!(tanh(Fix::from_raw(1)).raw(), 1);
        assert_eq!(tanh(Fix::from_raw(1073741824)).raw(), 1051917645);
        assert_eq!(tanh(Fix::from_raw(858993459)).raw(), 847720545);
        assert_eq!(tanh(Fix::from_raw(2147483648)).raw(), 1984778077);
        assert_eq!(tanh(Fix::from_raw(6442450944)).raw(), 3887582147);
        assert_eq!(tanh(Fix::from_raw(6442450945)).raw(), 3887582148);
        assert_eq!(tanh(Fix::from_raw(21474836480)).raw(), 4294577332);
        assert_eq!(tanh(Fix::from_raw(42949672960)).raw(), 4294967278);
        assert_eq!(tanh(Fix::from_raw(128849018880)).raw(), 4294967296);
        assert_eq!(tanh(Fix::from_raw(429496729600)).raw(), 4294967296);
        assert_eq!(tanh(Fix::from_raw(9223372036854775807)).raw(), 4294967296);
        assert_eq!(tanh(Fix::from_raw(-858993459)).raw(), -847720545);
        assert_eq!(tanh(Fix::from_raw(-4611686018427387904)).raw(), -4294967296);
        assert_eq!(tanh(Fix::MAX), Fix::ONE);
        assert_eq!(tanh(Fix::MIN), -Fix::ONE);
    }

    #[test]
    fn asinh_golden() {
        assert_eq!(asinh(Fix::ZERO).raw(), 0);
        assert_eq!(asinh(Fix::from_raw(1)).raw(), 1);
        assert_eq!(asinh(Fix::from_raw(1073741824)).raw(), 1062860359);
        assert_eq!(asinh(Fix::from_raw(2147483648)).raw(), 2066789051);
        assert_eq!(asinh(Fix::from_raw(2147483649)).raw(), 2066789052);
        assert_eq!(asinh(Fix::from_raw(8589934592)).raw(), 6200367153);
        assert_eq!(asinh(Fix::from_raw(42949672960)).raw(), 12877269518);
        assert_eq!(asinh(Fix::from_raw(199028784496640)).raw(), 49121145735);
        assert_eq!(asinh(Fix::from_raw(199028784496641)).raw(), 49121145735);
        assert_eq!(asinh(Fix::from_raw(199033079463936)).raw(), 49121238418);
        assert_eq!(asinh(Fix::from_raw(429496729600000)).raw(), 52424682825);
        assert_eq!(asinh(Fix::from_raw(9223372036854775807)).raw(), 95265423098);
        assert_eq!(asinh(Fix::from_raw(-4611686018427387904)).raw(), -92288378627);
    }

    #[test]
    fn acosh_golden() {
        assert_eq!(acosh(Fix::from_raw(0)).raw(), 0);
        assert_eq!(acosh(Fix::from_raw(4294967295)).raw(), 0);
        assert_eq!(acosh(Fix::from_raw(4294967296)).raw(), 0);
        assert_eq!(acosh(Fix::from_raw(4294967297)).raw(), 92682);
        assert_eq!(acosh(Fix::from_raw(4296015872)).raw(), 94904335);
        assert_eq!(acosh(Fix::from_raw(6442450944)).raw(), 4133578102);
        assert_eq!(acosh(Fix::from_raw(8589934591)).raw(), 5656291097);
        assert_eq!(acosh(Fix::from_raw(8589934592)).raw(), 5656291096);
        assert_eq!(acosh(Fix::from_raw(17179869184)).raw(), 8862394728);
        assert_eq!(acosh(Fix::from_raw(42949672960)).raw(), 12855794233);
        assert_eq!(acosh(Fix::from_raw(199033079463936)).raw(), 49121238416);
        assert_eq!(acosh(Fix::from_raw(4611686018427387904)).raw(), 92288378625);
        assert_eq!(acosh(Fix::from_raw(9223372036854775807)).raw(), 95265423096);
    }

    #[test]
    fn atanh_golden() {
        assert_eq!(atanh(Fix::ZERO).raw(), 0);
        assert_eq!(atanh(Fix::from_raw(1)).raw(), 1);
        assert_eq!(atanh(Fix::from_raw(1073741824)).raw(), 1096989674);
        assert_eq!(atanh(Fix::from_raw(2147483648)).raw(), 2359251925);
        assert_eq!(atanh(Fix::from_raw(2147483649)).raw(), 2359251927);
        assert_eq!(atanh(Fix::from_raw(3865470566)).raw(), 6323134559);
        assert_eq!(atanh(Fix::from_raw(4294967294)).raw(), 47632711549);
        assert_eq!(atanh(Fix::from_raw(4294967295)).raw(), 49121233785);
        assert_eq!(atanh(Fix::from_raw(4294967296)).raw(), 9223372036854775807);
        assert_eq!(atanh(Fix::from_raw(4294967297)).raw(), 9223372036854775807);
        assert_eq!(atanh(Fix::from_raw(-4294967295)).raw(), -49121233785);
        assert_eq!(atanh(Fix::from_raw(9223372036854775807)).raw(), 9223372036854775807);
    }

    #[test]
    fn hyperbolic_symmetry() {
        // odd: sinh, tanh, asinh, atanh; even: cosh
        let pts = [
            858993459i64,
            1073741824,
            2147483648,
            4294967296,
            17179869184,
            42949672960,
            90194313216,
            -858993459,
            -1073741824,
            -2147483648,
            -17179869184,
            -42949672960,
        ];
        for &v in &pts {
            let x = Fix::from_raw(v);
            assert_eq!(sinh(x) + sinh(-x), Fix::ZERO, "sinh oddness at {v}");
            assert_eq!(tanh(x) + tanh(-x), Fix::ZERO, "tanh oddness at {v}");
            assert_eq!(asinh(x) + asinh(-x), Fix::ZERO, "asinh oddness at {v}");
            assert_eq!(atanh(x) + atanh(-x), Fix::ZERO, "atanh oddness at {v}");
            assert_eq!(cosh(x), cosh(-x), "cosh evenness at {v}");
        }
    }

    #[test]
    fn hyperbolic_identities() {
        // cosh^2 - sinh^2 = 1: both sides carry ~2-3 ulps of their own
        // rounding, so the squares drift a few tens of raw ulps
        for a in [Fix::from_i32(1), Fix::from_i32(2), Fix::from_i32(3)] {
            let id = cosh(a).mul(cosh(a)) - sinh(a).mul(sinh(a));
            assert!((id - Fix::ONE).raw().abs() <= 96, "cosh^2-sinh^2 at {a:?}");
        }
        // tanh * cosh == sinh to a few ulps of the product
        for a in [Fix::from_i32(1), Fix::from_i32(2)] {
            let d = (tanh(a).mul(cosh(a)) - sinh(a)).raw().abs();
            assert!(d <= 48, "tanh*cosh-sinh at {a:?}");
        }
        // inverse round trips (1-ulp inputs pass through amplified by
        // 1/cosh resp. 1/(1-x^2), hence the loose tolerances)
        for a in [Fix::from_raw(1073741824), Fix::from_i32(1), Fix::from_i32(2)] {
            let back = asinh(sinh(a));
            assert!((back - a).raw().abs() <= 4, "asinh(sinh({a:?}))");
        }
        for a in [Fix::from_raw(1073741824), Fix::from_i32(1), Fix::from_i32(2)] {
            let back = acosh(cosh(a));
            assert!((back - a).raw().abs() <= 6, "acosh(cosh({a:?}))");
        }
        for a in [Fix::from_raw(536870912), Fix::from_raw(1073741824), Fix::from_i32(1)] {
            let back = atanh(tanh(a));
            assert!((back - a).raw().abs() <= 24, "atanh(tanh({a:?}))");
        }
        // exp/sinh cross-agreement: sinh(a) == (e^a - e^-a)/2 on the mid path
        for a in [Fix::from_i32(1), Fix::from_i32(2)] {
            let e1 = exp(a);
            let e2 = exp(-a);
            let d = (sinh(a).mul(Fix::from_i32(2)) - (e1 - e2)).raw().abs();
            assert!(d <= 8, "2*sinh vs exp(a)-exp(-a) at {a:?}");
        }
    }

    #[test]
    fn hyperbolic_float_wrappers() {
        // literals are the fix values' exact f64/f32 conversions, from
        // gen_hyperbolic.py (within the audit bounds of the true constants)
        assert_eq!(sinh_f64(1.0), 1.1752011936623603);
        assert_eq!(sinh_f64(2.0), 3.6268604083452374);
        assert_eq!(sinh_f32(1.0f32), 1.1752012f32);
        assert_eq!(cosh_f64(1.0), 1.5430806349031627);
        assert_eq!(cosh_f64(2.0), 3.7621956914663315);
        assert_eq!(cosh_f32(1.0f32), 1.5430807f32);
        assert_eq!(tanh_f64(1.0), 0.7615941560361534);
        assert_eq!(tanh_f64(0.5), 0.4621171571779996);
        assert_eq!(tanh_f32(1.0f32), 0.7615942f32);
        assert_eq!(asinh_f64(1.0), 0.881373587064445);
        assert_eq!(asinh_f64(2.0), 1.4436354751233011);
        assert_eq!(asinh_f32(1.0f32), 0.8813736f32);
        assert_eq!(acosh_f64(1.5), 0.9624236500822008);
        assert_eq!(acosh_f64(2.0), 1.3169578965753317);
        assert_eq!(acosh_f32(1.5f32), 0.9624236f32);
        assert_eq!(atanh_f64(0.5), 0.549306144239381);
        assert_eq!(atanh_f64(0.25), 0.2554128118790686);
        assert_eq!(atanh_f32(0.5f32), 0.54930615f32);
        // rails and NaN through the documented conversion rules
        assert_eq!(sinh_f64(f64::NAN), 0.0);
        assert_eq!(sinh_f64(f64::INFINITY), 2147483648.0);
        assert_eq!(sinh_f64(f64::NEG_INFINITY), -2147483648.0);
        assert_eq!(sinh_f64(100.0), 2147483648.0);
        assert_eq!(cosh_f64(f64::NAN), 1.0); // NaN -> 0 -> cosh(0) = 1
        assert_eq!(cosh_f64(f64::INFINITY), 2147483648.0);
        assert_eq!(tanh_f64(f64::NAN), 0.0);
        assert_eq!(tanh_f64(f64::INFINITY), 1.0);
        assert_eq!(tanh_f64(f64::NEG_INFINITY), -1.0);
        assert_eq!(asinh_f64(f64::NAN), 0.0);
        // asinh never rails: +inf saturates to MAX and ln(2*MAX) fits:
        assert_eq!(asinh_f64(f64::INFINITY), 22.18070977786556);
        assert_eq!(acosh_f64(f64::NAN), 0.0); // NaN -> 0 -> domain clamp
        assert_eq!(acosh_f64(0.5), 0.0);
        assert_eq!(acosh_f64(1.0), 0.0);
        // acosh never rails either: +inf -> MAX, ln(2*MAX) fits the type
        assert_eq!(acosh_f64(f64::INFINITY), 22.180709777399898);
        assert_eq!(atanh_f64(f64::NAN), 0.0);
        assert_eq!(atanh_f64(1.0), 2147483648.0);
        assert_eq!(atanh_f64(-1.0), -2147483648.0);
        assert_eq!(atanh_f64(2.0), 2147483648.0);
    }
}
