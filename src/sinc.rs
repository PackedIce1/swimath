//! Normalized sinc: `sinc(x) = sin(pi*x)/(pi*x)`, `sinc(0) = 1` — the
//! Fourier transform of the unit boxcar and the main lobe behind the
//! Lanczos resampling kernel and the band-limited interpolation family.
//!
//! The implementation shares the Lanczos window's evaluation exactly:
//! the angle `pi*x` is the half-up `Fix` product of the house PI
//! constant with `x` (bit-identical to the window module's
//! `pi_angle_raw`), the sine is the house [`sin`], and the division is
//! the house half-up `Fix` division — so `sinc(t)` reproduces the
//! Lanczos taps bit-exactly at matching phases (tested).
//!
//! Small arguments hit an exact fixpoint: for `|x|` up to roughly a
//! thousand raws the rounded quotient is exactly 1 (both `sin(pi*x)`
//! and `pi*x` round to the same small raw). At the nonzero integers the
//! mathematical zeros are limited only by the sine's documented
//! reduction error near multiples of pi. For large `|x|` the value
//! decays as `1/(pi*|x|)`; behavior across the whole `Fix` range is
//! pinned by the determinism sweep.
//!
//! ```
//! use swmath::{sinc, Fix};
//! assert_eq!(sinc(Fix::ZERO), Fix::ONE);
//! // sinc(0.5) = 2/pi ~ 0.6366 within a few ulps
//! let half = Fix::ONE.div(Fix::from_i32(2));
//! assert!((sinc(half).to_f64() - 2.0 / std::f64::consts::PI).abs() < 1e-8);
//! // the even function
//! assert!((sinc(half.neg()).sub(sinc(half)).raw().abs()) <= 2);
//! ```

use crate::consts::PI;
use crate::fix::Fix;
use crate::trig::sin;

/// The house PI on the Q31.32 grid (`consts::PI`).
const PI_FIX: Fix = Fix::from_raw(PI);

/// The normalized sinc, `sin(pi*x)/(pi*x)` with `sinc(0) = 1`, on the
/// Q31.32 grid — bit-identical to the Lanczos window's tap evaluation
/// at matching phases. `NaN` is not representable on the grid (the
/// [`f64`]/[`f32`] wrappers map it to `0.0` before the decode).
///
/// ```
/// use swmath::{sinc, Fix};
/// // the exact fixpoint at zero and for tiny arguments
/// assert_eq!(sinc(Fix::ZERO), Fix::ONE);
/// assert_eq!(sinc(Fix::from_raw(1000)), Fix::ONE);
/// // the first sidelobe is negative: sinc(3/2) = -2/(3*pi)
/// let v = sinc(Fix::from_raw(3 * (1 << 31)));
/// assert!((v.to_f64() + 2.0 / (3.0 * std::f64::consts::PI)).abs() < 1e-8);
/// ```
pub fn sinc(x: Fix) -> Fix {
    if x == Fix::ZERO {
        return Fix::ONE;
    }
    let pix = PI_FIX.mul(x);
    sin(pix).div(pix)
}

/// Convenience wrapper: `f64` in, `f64` out (see [`sinc`]). A `NaN`
/// argument maps to `0.0` — the decoded zero would claim the exact
/// value 1 for an input that carries no information.
pub fn sinc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return 0.0;
    }
    sinc(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out (see [`sinc`]). A `NaN`
/// argument maps to `0.0` (see [`sinc_f64`]).
pub fn sinc_f32(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    sinc(Fix::from_f32(x)).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::lanczos;

    /// the mpmath-60 anchors (scripts/verify_m26.py): the pure-formula
    /// raws; the implementation may differ by the sine's ulps only
    const ANCHOR_HALF: i64 = 2734261102; // sinc(0.5) = 2/pi
    const ANCHOR_QUARTER: i64 = 3866829134; // sinc(0.25)
    const ANCHOR_THIRD: i64 = 3551909363; // sinc(1/3)
    const ANCHOR_M75: i64 = 1288943045; // sinc(-0.75)
    const ANCHOR_35: i64 = -390608729; // sinc(3.5)

    fn assert_near(got: Fix, want_raw: i64, tol: i64, what: &str) {
        let d = (got.raw() - want_raw).abs();
        assert!(d <= tol, "{what}: got {}, want {want_raw}, off by {d}", got.raw());
    }

    #[test]
    fn anchors() {
        let half = Fix::from_raw(1 << 31);
        let quarter = Fix::from_raw(1 << 30);
        let third = Fix::ONE.div(Fix::from_i32(3));
        let m75 = Fix::from_raw(-3 * (1 << 30));
        let v35 = Fix::from_raw(7 * (1 << 31)); // 3.5
        assert_near(sinc(half), ANCHOR_HALF, 8, "sinc(0.5)");
        assert_near(sinc(quarter), ANCHOR_QUARTER, 8, "sinc(0.25)");
        assert_near(sinc(third), ANCHOR_THIRD, 8, "sinc(1/3)");
        assert_near(sinc(m75), ANCHOR_M75, 8, "sinc(-0.75)");
        assert_near(sinc(v35), ANCHOR_35, 8, "sinc(3.5)");
    }

    #[test]
    fn zero_and_small_angle_fixpoint() {
        assert_eq!(sinc(Fix::ZERO), Fix::ONE);
        // sin(pi*x) and pi*x round to the same small raw: quotient 1
        for &r in &[1i64, 2, 3, 10, 1000] {
            assert_eq!(sinc(Fix::from_raw(r)), Fix::ONE, "sinc({r} raws)");
            assert_eq!(sinc(Fix::from_raw(-r)), Fix::ONE, "sinc(-{r} raws)");
        }
    }

    #[test]
    fn integer_zeros() {
        // mathematically zero; bounded by the sine reduction error
        // near multiples of pi divided by the growing denominator
        for &n in &[1i64, 2, 3, 7] {
            let x = Fix::from_i32(n as i32);
            assert!(sinc(x).raw().abs() <= 256, "sinc({n})");
            assert!(sinc(Fix::from_i32(-n as i32)).raw().abs() <= 256, "sinc(-{n})");
        }
    }

    #[test]
    fn even_function() {
        for &r in &[1i64 << 31, 777_777_777, 3 * (1 << 30), 6_000_000_123] {
            let x = Fix::from_raw(r);
            let d = sinc(x).sub(sinc(x.neg())).raw().abs();
            assert!(d <= 2, "evenness off by {d} raws at {r}");
        }
    }

    #[test]
    fn matches_lanczos_taps() {
        // the scalar sinc reproduces the Lanczos window taps
        // bit-exactly at the matching phases (odd N, dyadic phases)
        let mut w5 = [Fix::ZERO; 5];
        let mut w9 = [Fix::ZERO; 9];
        let mut w17 = [Fix::ZERO; 17];
        for (n, w) in [(5usize, &mut w5[..]), (9, &mut w9[..]), (17, &mut w17[..])] {
            lanczos(w);
            let denom = (n - 1) as i64;
            let half = (n + 1) / 2;
            for (i, tap) in w.iter().take(half).enumerate() {
                let num = denom - 2 * i as i64;
                // ratio_raw(num, denom): half-up on the Q31.32 grid
                let t_raw = (num << 32) / denom
                    + ((((num << 32) % denom) * 2 >= denom) as i64);
                let s = sinc(Fix::from_raw(t_raw));
                assert_eq!(s.raw(), tap.raw(), "lanczos N={n} tap {i}");
            }
        }
    }

    #[test]
    fn float_wrappers() {
        // NaN maps to 0.0 (the decode would claim the exact value 1)
        assert_eq!(sinc_f64(f64::NAN), 0.0);
        assert_eq!(sinc_f32(f32::NAN), 0.0);
        // the wrappers are exact Fix round trips at these points
        for &x in &[0.0, 0.5, -0.75, 3.5, 100.25] {
            assert_eq!(sinc_f64(x), sinc(Fix::from_f64(x)).to_f64(), "sinc_f64({x})");
            let f = sinc_f32(x as f32);
            let want = sinc(Fix::from_f32(x as f32)).to_f32();
            assert_eq!(f, want, "sinc_f32({x})");
        }
        // sinc(0.0) through the wrapper is exactly 1
        assert_eq!(sinc_f64(0.0), 1.0);
        assert_eq!(sinc_f32(0.0), 1.0);
    }
}
