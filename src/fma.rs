//! Fused multiply-accumulate: `a * b + c` in one exact wide accumulation
//! and a single rounding.
//!
//! [`fma`] evaluates `a * b + c` on the Q31.32 grid the way the rest of
//! the library forms its products: the product and the addend are held
//! EXACTLY in the 128-bit register (`|a_raw * b_raw + c_raw * 2^32| <=
//! 2^126 + 2^95 < 2^127`, one full bit of headroom) and a single
//! round-half-up narrowing lands on the grid once. Wherever the true sum
//! fits the type the result is its nearest representable value — the
//! correctly-rounded contract shared with `lerp`, `hypot` and `sqrt` —
//! and wherever it does not, the result saturates in the direction the
//! true value went.
//!
//! The inherent methods live on the type ([`Fix::fma`], with the
//! `checked_fma` / `wrapping_fma` twins completing the M7/M14 triple
//! pattern); this module holds the free-function form and the `f32`/`f64`
//! boundary wrappers in the house pattern.
//!
//! There is deliberately no `fma_wide` wrapper: the wide mode exists to
//! remove the intermediate roundings of a composition, and `fma` has only
//! one rounding by construction. The exact sum is representable on the
//! Q63.64 grid (its value magnitude stays below `2^62 + 2^31` and its
//! denominator `2^64` divides `2^128`), so the wide pipeline would round
//! the same exact value the same once — `fma_wide(a, b, c)` would return
//! [`fma`]'s bits identically, and the honest move is to document that
//! instead of shipping an alias.

use crate::fix::Fix;

/// Fused multiply-accumulate on the Q31.32 grid:
/// `fma(a, b, c) = a * b + c` with the exact 128-bit accumulation and a
/// single round-half-up narrowing (see [`Fix::fma`] for the full
/// semantics: bit-identical to `a.mul(b).add(c)` wherever the split form
/// never clamps, correctly rounded where the true sum fits, saturating
/// past the rails).
///
/// ```
/// use swmath::{fma, Fix};
/// assert_eq!(
///     fma(Fix::from_f64(1.5), Fix::from_f64(2.0), Fix::from_f64(0.25)),
///     Fix::from_f64(3.25)
/// );
/// // the product rails but the true sum fits — the fused form wins:
/// assert_eq!(
///     fma(Fix::MAX, Fix::from_f64(1.5), Fix::MIN).raw(),
///     (1i64 << 62) - 1
/// );
/// ```
#[inline]
pub fn fma(a: Fix, b: Fix, c: Fix) -> Fix {
    a.fma(b, c)
}

/// `fma` on `f64` boundaries in the house wrapper pattern: every argument
/// decodes through [`Fix::from_f64`] (round-half-even, saturating, NaN
/// maps to zero — so `fma_f64(NaN, y, z) == z`, the addend of the decoded
/// zeros), the fused accumulation runs on the Q31.32 grid, and the result
/// re-encodes with the exact integer-bit `to_f64`. Rails return as floats
/// — never infinity (`Fix::MAX` converts to exactly `2147483648.0`).
///
/// ```
/// use swmath::fma_f64;
/// assert_eq!(fma_f64(1.5, 2.0, 0.25), 3.25);
/// assert_eq!(fma_f64(f64::NAN, 2.0, 5.0), 5.0); // NaN decodes to zero
/// assert_eq!(fma_f64(2147483520.0, 2.0, 0.0), 2147483648.0); // the rail
/// ```
#[inline]
pub fn fma_f64(x: f64, y: f64, z: f64) -> f64 {
    Fix::from_f64(x)
        .fma(Fix::from_f64(y), Fix::from_f64(z))
        .to_f64()
}

/// `fma` on `f32` boundaries, same decode/encode rules as [`fma_f64`]
/// through [`Fix::from_f32`]/[`Fix::to_f32`].
///
/// ```
/// use swmath::fma_f32;
/// assert_eq!(fma_f32(1.5, 2.0, 0.25), 3.25);
/// assert_eq!(fma_f32(f32::NAN, 2.0, 5.0), 5.0); // NaN decodes to zero
/// ```
#[inline]
pub fn fma_f32(x: f32, y: f32, z: f32) -> f32 {
    Fix::from_f32(x)
        .fma(Fix::from_f32(y), Fix::from_f32(z))
        .to_f32()
}

#[cfg(test)]
mod tests {
    use super::{fma, fma_f32, fma_f64};
    use crate::fix::Fix;

    #[test]
    fn free_function_delegates() {
        // the free form is the method form, bit for bit
        let xs = [
            Fix::ZERO,
            Fix::ONE,
            -Fix::ONE,
            Fix::MAX,
            Fix::MIN,
            Fix::from_f64(0.1),
            Fix::from_raw(12345),
        ];
        for &a in &xs {
            for &b in &xs {
                for &c in &xs {
                    assert_eq!(fma(a, b, c), a.fma(b, c), "{a:?} {b:?} {c:?}");
                }
            }
        }
    }

    #[test]
    fn f64_wrapper_boundaries() {
        // dyadic anchor survives the conversions
        assert_eq!(fma_f64(1.5, 2.0, 0.25), 3.25);
        assert_eq!(fma_f32(1.5, 2.0, 0.25), 3.25);
        // NaN decodes to zero, so the decoded addend is the result
        assert_eq!(fma_f64(f64::NAN, 2.0, 5.0), 5.0);
        assert_eq!(fma_f64(2.0, f64::NAN, 5.0), 5.0);
        assert_eq!(fma_f64(f64::NAN, f64::NAN, -7.0), -7.0);
        assert_eq!(fma_f32(f32::NAN, 2.0, 5.0), 5.0);
        // a NaN ADDEND of a zero product still comes through
        assert_eq!(fma_f64(0.0, 0.0, f64::NAN), 0.0); // NaN -> 0, 0*0+0
        // infinities saturate the decode and the core rails as floats
        assert_eq!(fma_f64(f64::INFINITY, 2.0, 0.0), 2147483648.0);
        assert_eq!(fma_f64(f64::NEG_INFINITY, 2.0, 0.0), -2147483648.0);
        // the rail composition: the product (2^31-1) * 1.5 leaves the type,
        // the addend pulls the exact sum back; 2147483647*1.5 - 2^31 is the
        // on-grid value 2^30 - 1.5, returned exactly
        assert_eq!(fma_f64(2147483647.0, 1.5, -2147483648.0), 1073741822.5);
        // the plain product rails: fma_f64(MAX_f, 2, 0) returns MAX as a float
        assert_eq!(fma_f64(2147483520.0, 2.0, 0.0), 2147483648.0);
    }
}
