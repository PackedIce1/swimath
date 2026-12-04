//! Power functions: [`powi`] and [`powf`].
//!
//! `powi(x, n)` is exponentiation by squaring over the saturating [`Fix`]
//! multiply — the *definitional* spec is the mul chain itself, the same
//! result a user gets writing `x*x*...` by hand, and exactly that: total,
//! never panicking, identical bits everywhere. Integer exponents with a
//! dyadic exact result come out exact (`powi(2, 10) == 1024`), negative
//! exponents finish with one `ONE.div` (half-up, the house divider), and
//! `n == 0` is `1` by convention even for `x == 0`. Rails compose
//! honestly: a saturated intermediate propagates the rail
//! (`powi(MIN, 2) == MAX`, `powi(MIN, 3) == MIN`, `powi(MIN, MIN) == 2`
//! — the even power rails at `MAX`, whose reciprocal is raw `2`).
//!
//! `powf(x, y) = exp(y * log x)` composes the existing exactly-bounded
//! cores through the saturating multiply. `x <= 0` follows `log`'s `MIN`
//! rail, which reproduces the limits of `0^y`: `y > 0 -> 0`, `y < 0 ->
//! MAX`, `y = 0 -> 1` (and `x^0 == 1`, `1^y == 1` exactly, since
//! `log(1) == 0` and `0 * anything == 0` in the wide product). The
//! accuracy budget is the composition's: log's <= 1 ulp absolute error is
//! amplified by `|y|`, so the relative error of the result is roughly
//! `(1.5 + |y| * (1 + |ln x| / 2))` ulps — measured 1.53 ulps max for
//! `|y| <= 1`, 2.28 at `|y| = 2`, 7.16 at `|y| = 8` over a 3.6k-point
//! 60-digit-reference grid. Use [`powi`] for integer exponents (`powf(2,
//! 10)` sits 2048 raw ulps above the exact `powi` chain) and `sqrt` for
//! the exact half exponent (`powf(9, 0.5)` is one ulp below `sqrt(9)`).

use crate::explog::{exp, log};
use crate::fix::Fix;

/// `x` raised to an integer power; argument and result are Q31.32
/// fixed-point numbers.
///
/// Exponentiation by squaring over the saturating [`Fix::mul`] — the
/// definitional spec is the mul chain, so dyadic-exact results are exact
/// (`powi(2, 10) == 1024`, `powi(0.5, 3) == 0.125`, `powi(MIN, 3)` rails
/// at `Fix::MIN` because `MIN^2` already saturates) and the error for
/// inexact cases is what repeated half-up narrowing gives: measured
/// within 1 relative ulp of the exactly-rounded power for `|n| <= 40`
/// (2,936 of 20,000 random points diverge from the single-rounded ideal
/// by at most that much — the same result as hand-multiplying, by
/// design). Negative `n` computes `ONE.div(x^|n|)` with the house
/// divider; `powi(x, 0) == 1` by convention, including `x == 0`;
/// `powi(0, n) == 0` for `n > 0` and `MAX` for `n < 0` (the `1/0` rail).
/// `const fn`, total: never panics, identical bits in debug and release.
///
/// ```
/// use swmath::{powi, Fix};
/// // dyadic exact results, both signs:
/// assert_eq!(powi(Fix::from_i32(2), 10), Fix::from_i32(1024));
/// assert_eq!(powi(Fix::from_f64(0.5), 3), Fix::from_f64(0.125));
/// assert_eq!(powi(Fix::from_i32(-2), 3), Fix::from_i32(-8));
/// // conventions and rails, all total:
/// assert_eq!(powi(Fix::ZERO, 0), Fix::ONE);
/// assert_eq!(powi(Fix::ZERO, 5), Fix::ZERO);
/// assert_eq!(powi(Fix::ZERO, -5), Fix::MAX); // 1/0 rail
/// assert_eq!(powi(Fix::MIN, 2), Fix::MAX); // 2^62 value saturates
/// assert_eq!(powi(Fix::MIN, 3), Fix::MIN); // odd power saturates negative
/// assert_eq!(powi(Fix::from_f64(2.0), -3), Fix::from_f64(0.125));
/// ```
pub const fn powi(x: Fix, n: i32) -> Fix {
    if n == 0 {
        return Fix::ONE;
    }
    let mut e = n.unsigned_abs(); // i32::MIN -> 2^31, no overflow
    let mut r = Fix::ONE;
    let mut b = x;
    while e > 0 {
        if e & 1 == 1 {
            r = r.mul(b);
        }
        b = b.mul(b); // saturating; the last square is discarded
        e >>= 1;
    }
    if n < 0 {
        // ONE.div keeps the house divider's divisor <= 2^63 invariant
        // (r's magnitude saturates at MAX = 2^63 - 1, never beyond)
        Fix::ONE.div(r)
    } else {
        r
    }
}

/// `x` raised to a fixed-point power; arguments and result are Q31.32
/// fixed-point numbers.
///
/// `exp(y * log x)` through the existing cores, joined by the saturating
/// half-up multiply. Exact special cases: `powf(x, 0) == 1` and
/// `powf(1, y) == 1` for every input (the wide product makes
/// `0 * anything == 0`), `powf(0, y) == 0` for `y > 0`, `MAX` for
/// `y < 0`. `x <= 0` follows `log`'s `MIN` rail, reproducing the limits
/// of `0^y` (no NaN exists in this library; the rail composition is the
/// total-function analogue, same spirit as `sqrt(-4) == 0`). Accuracy:
/// relative error is roughly `(1.5 + |y| * (1 + |ln x| / 2))` ulps —
/// 1.53 ulps max measured for `|y| <= 1`, growing linearly in `|y|`
/// (7.16 ulps at `|y| = 8`) because log's 1-ulp error is amplified by
/// the exponent; every exp(y*log x) composition has this shape. Not
/// `const` (exp/log are not); total: never panics, identical bits in
/// debug and release.
///
/// ```
/// use swmath::{powf, powi, sqrt, Fix};
/// // powf(2, 0.5) lands exactly on sqrt(2)'s grid point:
/// assert_eq!(powf(Fix::from_i32(2), Fix::from_f64(0.5)).raw(), 6_074_001_000);
/// assert_eq!(sqrt(Fix::from_f64(2.0)).raw(), 6_074_001_000);
/// // exact special cases through the composition:
/// assert_eq!(powf(Fix::from_f64(0.25), Fix::from_f64(0.5)), Fix::from_f64(0.5));
/// assert_eq!(powf(Fix::from_f64(0.5), Fix::from_f64(-1.0)), Fix::from_i32(2));
/// assert_eq!(powf(Fix::MIN, Fix::ZERO), Fix::ONE);
/// assert_eq!(powf(Fix::ONE, Fix::MAX), Fix::ONE);
/// // rails reproduce the limits of 0^y (no NaN in this library):
/// assert_eq!(powf(Fix::ZERO, Fix::ONE), Fix::ZERO);
/// assert_eq!(powf(Fix::ZERO, -Fix::ONE), Fix::MAX);
/// assert_eq!(powf(Fix::from_i32(-4), Fix::from_f64(0.5)), Fix::ZERO);
/// // integer exponents: powi is exact where powf composes rounding:
/// assert_eq!(powi(Fix::from_i32(2), 10), Fix::from_i32(1024));
/// assert_eq!(powf(Fix::from_i32(2), Fix::from_i32(10)).raw(), 4_398_046_513_152);
/// ```
pub fn powf(x: Fix, y: Fix) -> Fix {
    exp(y.mul(log(x)))
}

/// Convenience wrapper: `f64` in, `f64` out. Both arguments are converted
/// to Q31.32 first (see [`Fix::from_f64`]), so the result is `x^y` of the
/// *converted* inputs. NaN converts to zero, so `powf_f64(NaN, y)` follows
/// the `0^y` rails (`y > 0 -> 0.0`, `y < 0 -> 2147483648.0`, `y = 0 ->
/// 1.0`) and `powf_f64(x, NaN) == 1.0`; overflow and underflow return the
/// rails as floats (`2147483648.0` / `0.0`, never infinity).
pub fn powf_f64(x: f64, y: f64) -> f64 {
    powf(Fix::from_f64(x), Fix::from_f64(y)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`powf_f64`].
pub fn powf_f32(x: f32, y: f32) -> f32 {
    powf(Fix::from_f32(x), Fix::from_f32(y)).to_f32()
}

/// Convenience wrapper: `f64` base in, `f64` out, `i32` exponent. The base
/// is converted to Q31.32 first (see [`Fix::from_f64`]); a NaN base
/// converts to zero and follows the [`powi`] conventions (`n == 0 -> 1.0`,
/// `n > 0 -> 0.0`, `n < 0 -> 2147483648.0`); a saturated chain returns the
/// `MAX` rail as a float.
pub fn powi_f64(x: f64, n: i32) -> f64 {
    powi(Fix::from_f64(x), n).to_f64()
}

/// Convenience wrapper: `f32` base in, `f32` out, `i32` exponent, same
/// conversion rules as [`powi_f64`].
pub fn powi_f32(x: f32, n: i32) -> f32 {
    powi(Fix::from_f32(x), n).to_f32()
}

#[cfg(test)]
mod tests {
    use super::{powf, powf_f32, powf_f64, powi, powi_f32, powi_f64};
    use crate::fix::Fix;

    #[test]
    fn powi_dyadic_exact() {
        assert_eq!(powi(Fix::from_i32(2), 10), Fix::from_i32(1024));
        assert_eq!(powi(Fix::from_i32(2), 30), Fix::from_raw(1i64 << 62));
        assert_eq!(powi(Fix::from_f64(0.5), 3), Fix::from_f64(0.125));
        assert_eq!(powi(Fix::from_f64(-0.5), 2), Fix::from_f64(0.25));
        assert_eq!(powi(Fix::from_i32(-2), 3), Fix::from_i32(-8));
        assert_eq!(powi(Fix::from_i32(-3), 2), Fix::from_i32(9));
        assert_eq!(powi(Fix::from_i32(3), -2).raw(), 477_218_588); // 1/9
        assert_eq!(powi(Fix::from_f64(2.0), -3), Fix::from_f64(0.125));
        assert_eq!(powi(Fix::ZERO, 0), Fix::ONE);
        assert_eq!(powi(Fix::MIN, 0), Fix::ONE);
        assert_eq!(powi(Fix::from_f64(9.9), 0), Fix::ONE);
        assert_eq!(powi(Fix::from_i32(7), 1), Fix::from_i32(7));
        assert_eq!(powi(Fix::MIN, 1), Fix::MIN);
    }

    #[test]
    fn powi_identity_with_div_for_negative_exponents() {
        let xs = [
            Fix::ONE,
            -Fix::ONE,
            Fix::from_i32(3),
            Fix::from_f64(0.5),
            Fix::from_f64(-2.5),
            Fix::from_raw(12345),
            Fix::MAX,
            Fix::MIN,
        ];
        for &x in &xs {
            assert_eq!(powi(x, -1), Fix::ONE.div(x), "x = {x:?}");
            assert_eq!(powi(x, -2), Fix::ONE.div(powi(x, 2)), "x = {x:?}");
            assert_eq!(powi(x, -3), Fix::ONE.div(powi(x, 3)), "x = {x:?}");
        }
    }

    #[test]
    fn powi_rails_and_conventions() {
        assert_eq!(powi(Fix::ZERO, 5), Fix::ZERO);
        assert_eq!(powi(Fix::ZERO, -5), Fix::MAX); // 1/0 rail, positive
        assert_eq!(powi(Fix::MAX, 2), Fix::MAX);
        assert_eq!(powi(Fix::MAX, 3), Fix::MAX);
        assert_eq!(powi(Fix::MIN, 2), Fix::MAX); // 2^62 value saturates
        assert_eq!(powi(Fix::MIN, 3), Fix::MIN); // saturated odd power
        // powi(MIN, MIN): the even power rails at MAX, 1/MAX is raw 2
        // (true value ~2^(-66e9); the rail composition is the spec)
        assert_eq!(powi(Fix::MIN, i32::MIN), Fix::from_raw(2));
        assert_eq!(powi(Fix::MAX, i32::MIN), Fix::from_raw(2));
        assert_eq!(powi(Fix::ONE, i32::MIN), Fix::ONE);
        assert_eq!(powi(-Fix::ONE, i32::MIN), Fix::ONE); // even exponent
        assert_eq!(powi(Fix::from_f64(0.5), i32::MIN), Fix::MAX); // 1/0
        assert_eq!(powi(Fix::from_i32(2), i32::MAX), Fix::MAX);
        assert_eq!(powi(Fix::from_f64(0.5), i32::MAX), Fix::ZERO);
        assert_eq!(powi(-Fix::ONE, i32::MAX), -Fix::ONE); // odd, exact
    }

    #[test]
    fn powi_matches_written_out_chain() {
        // the spec IS the saturating mul chain: identical to hand-writing
        // it for the exact cases the operator suite already pins
        let x = Fix::from_f64(1.5);
        assert_eq!(powi(x, 2), Fix::from_f64(2.25));
        assert_eq!(powi(x, 4), Fix::from_f64(5.0625)); // dyadic chain exact
        let y = Fix::from_f64(3.3);
        assert_eq!(powi(y, 2), y.mul(y));
        assert_eq!(powi(y, 3), y.mul(y).mul(y));
        // exponentiation by squaring rounds in a different order than the
        // left-to-right chain for inexact bases (y^4 squares twice), so
        // only the squaring identity itself holds bit-exactly:
        assert_eq!(powi(y, 4), powi(powi(y, 2), 2));
    }

    #[test]
    fn powf_golden_points_and_exact_specials() {
        // powf(2, 0.5) lands exactly on sqrt(2)'s correctly-rounded point
        assert_eq!(powf(Fix::from_i32(2), Fix::from_f64(0.5)).raw(), 6_074_001_000);
        assert_eq!(crate::sqrt::sqrt(Fix::from_f64(2.0)).raw(), 6_074_001_000);
        // exact special cases through the composition
        assert_eq!(powf(Fix::from_f64(0.25), Fix::from_f64(0.5)), Fix::from_f64(0.5));
        assert_eq!(powf(Fix::from_f64(0.5), Fix::from_f64(-1.0)), Fix::from_i32(2));
        assert_eq!(powf(Fix::from_i32(9), Fix::from_f64(0.5)).raw(), 12_884_901_887);
        assert_eq!(
            powf(Fix::from_i32(2), Fix::from_i32(10)).raw(),
            4_398_046_513_152
        ); // 2048 raw above powi's exact chain (documented)
        assert_eq!(powf(Fix::from_raw(3700000000), Fix::from_raw(2900000000)).raw(), 3_883_600_898);
        // x^0 == 1 and 1^y == 1 for every input, exactly
        for &x in &[Fix::ZERO, Fix::ONE, -Fix::ONE, Fix::MAX, Fix::MIN, Fix::from_f64(0.3)] {
            assert_eq!(powf(x, Fix::ZERO), Fix::ONE, "x = {x:?}");
        }
        for &y in &[Fix::ZERO, Fix::ONE, -Fix::ONE, Fix::MAX, Fix::MIN, Fix::from_f64(-7.7)] {
            assert_eq!(powf(Fix::ONE, y), Fix::ONE, "y = {y:?}");
        }
        // powf(x, 1) returns x within the composition budget: log's 1-ulp
        // absolute error in z becomes x-relative in the result, so the
        // tolerance is ~2 relative ulps, not an absolute constant
        for &x in &[Fix::from_f64(0.5), Fix::from_f64(3.7), Fix::from_f64(100.0)] {
            let got = powf(x, Fix::ONE);
            let tol = 4 + (x.raw().abs() >> 31);
            assert!(
                (got - x).raw().abs() <= tol,
                "powf({x:?}, 1) = {got:?} (tol {tol})"
            );
        }
    }

    #[test]
    fn powf_rails_reproduce_limits_of_zero_to_y() {
        // x <= 0 follows log's MIN rail: 0^y limits, no NaN anywhere
        assert_eq!(powf(Fix::ZERO, Fix::ONE), Fix::ZERO);
        assert_eq!(powf(Fix::ZERO, Fix::from_i32(2)), Fix::ZERO);
        assert_eq!(powf(Fix::ZERO, -Fix::ONE), Fix::MAX);
        assert_eq!(powf(Fix::ZERO, Fix::ZERO), Fix::ONE);
        assert_eq!(powf(Fix::from_i32(-4), Fix::from_f64(0.5)), Fix::ZERO);
        assert_eq!(powf(Fix::MIN, Fix::ONE), Fix::ZERO);
        assert_eq!(powf(Fix::MIN, -Fix::ONE), Fix::MAX);
        assert_eq!(powf(Fix::from_i32(-2), Fix::ZERO), Fix::ONE);
        // overflow / underflow through exp's rails
        assert_eq!(powf(Fix::from_i32(2), Fix::from_i32(100)), Fix::MAX);
        assert_eq!(powf(Fix::from_f64(0.5), Fix::from_i32(100)), Fix::ZERO);
        assert_eq!(powf(Fix::from_f64(10.0), Fix::from_i32(10)), Fix::MAX); // 1e10 > MAX
        // 10^9 is representable: stays inside the composition budget
        assert_eq!(powf(Fix::from_f64(10.0), Fix::from_i32(9)).raw(), 4_294_967_298_588_228_269);
        assert_eq!(powf(Fix::from_f64(0.1), Fix::from_i32(10)), Fix::ZERO);
    }

    #[test]
    fn powf_powi_agreement_on_integer_exponents() {
        // powf(2, n) composes log's ~0.2-ulp error n times: the difference
        // from powi's exact chain is RELATIVE to the result (which grows
        // as 2^n), so the honest metric is relative ulps — the same
        // linear-in-|y| growth documented in the accuracy section
        for n in -6i32..=6 {
            let a = powi(Fix::from_i32(2), n);
            let b = powf(Fix::from_i32(2), Fix::from_i32(n));
            let tol = 5 * (b.raw().abs() >> 32) / 2 + 2;
            assert!(
                (a - b).raw().abs() <= tol,
                "n = {n}: powi {a:?} vs powf {b:?} (tol {tol})"
            );
        }
    }

    #[test]
    fn pow_float_wrappers() {
        use crate::sqrt::sqrt_f64;
        // exact round-trips through the conversion boundary
        assert_eq!(powi_f64(2.0, 10), 1024.0);
        assert_eq!(powi_f64(2.0, -3), 0.125);
        assert_eq!(powi_f64(-2.0, 3), -8.0);
        assert_eq!(powi_f64(0.5, 3), 0.125);
        assert_eq!(powi_f32(2.0f32, 10), 1024.0f32);
        assert_eq!(powi_f32(0.5f32, 2), 0.25f32);
        // powf(2, 0.5) == sqrt(2): the cross-agreement survives conversion
        assert_eq!(powf_f64(2.0, 0.5), sqrt_f64(2.0));
        assert_eq!(powf_f64(2.0, 0.5), 1.4142135623842478);
        assert_eq!(powf_f32(2.0f32, 0.5f32), core::f32::consts::SQRT_2); // the sqrt(2) grid point
        assert_eq!(powf_f64(0.25, 0.5), 0.5);
        assert_eq!(powf_f64(0.5, -1.0), 2.0);
        // NaN converts to zero and follows the rail conventions
        assert_eq!(powf_f64(f64::NAN, 2.0), 0.0); // NaN base -> 0^2
        assert_eq!(powf_f64(f64::NAN, -2.0), Fix::MAX.to_f64());
        assert_eq!(powf_f64(f64::NAN, 0.0), 1.0);
        assert_eq!(powf_f64(2.0, f64::NAN), 1.0); // NaN exponent -> x^0
        assert_eq!(powf_f64(-4.0, 0.5), 0.0); // x <= 0 limit, y > 0
        assert_eq!(powi_f64(f64::NAN, 5), 0.0);
        assert_eq!(powi_f64(f64::NAN, 0), 1.0);
        assert_eq!(powi_f64(f64::NAN, -5), Fix::MAX.to_f64());
        // overflow / underflow rails as floats (never infinity)
        assert_eq!(powf_f64(10.0, 10.0), Fix::MAX.to_f64()); // 1e10 rails
        assert_eq!(powf_f64(10.0, 9.0), 1_000_000_000.6026188); // representable; the composition error shows in f64
        assert_eq!(powf_f64(0.1, 10.0), 0.0);
        assert_eq!(powi_f64(2.0, 100), Fix::MAX.to_f64());
        assert_eq!(powi_f64(0.5, 100), 0.0);
        assert_eq!(powi_f64(Fix::MAX.to_f64(), 2), Fix::MAX.to_f64());
    }
}
