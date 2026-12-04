//! PolyBLEP / PolyBLAMP: the polynomial band-limited step and ramp
//! corrections for naive (hard-synced, wrapped) oscillator waveforms.
//!
//! A naive oscillator phase `t in [0, 1]` with per-sample increment
//! `dt` wraps (or corner-turns) once per period; the discontinuity
//! aliases. The polynomial corrections splice a low-order polynomial
//! across the `dt`-wide window around the discontinuity so the naive
//! waveform joins its band-limited self exactly (C0 + C1 for the BLEP)
//! — the standard fixed-cost antialiasing of Välimäki et al.; the
//! BLAMP follows the DAFx16 "Rounding corners with BLAMP" derivation
//! from the four-point B-spline kernel.
//!
//! Both corrections are pure functions of `(t, dt)`:
//!
//! * [`poly_blep`] — subtract it from the naive saw `2t - 1`
//!   (or call [`blep_saw`]).
//! * [`poly_blamp`] — add it with the sign of the slope change at each
//!   corner, or integrate it once for the pulse/hard-sync family; its
//!   right window is the four-point B-spline shifted by its mean, so
//!   the window-edge values are part of the canonical form (the
//!   inner-edge break integrates out in the intended usages).
//!
//! Both return [`Fix::ZERO`] outside the domain: `t` outside `[0, 1]`
//! or `dt <= 0` (a zero increment means no window to correct — the
//! NaN analogue of the family), and the `f32`/`f64` wrappers map any
//! `NaN` argument to `0.0` before the decode.
//!
//! ```
//! use swmath::{blep_saw, Fix};
//! // the corrected saw at the wrap joins the band-limited value 0
//! assert_eq!(blep_saw(Fix::ZERO, Fix::from_raw(1 << 30)), Fix::ZERO);
//! // far from the window the naive saw passes through untouched
//! let half = Fix::ONE.div(Fix::from_i32(2));
//! assert_eq!(blep_saw(half, Fix::from_raw(1 << 30)), Fix::ZERO);
//! ```

use crate::fix::Fix;

/// `1/3` as a Fix grid value (round(2^32/3); the BLAMP kernel's mean
/// offset).
const ONE_THIRD: Fix = Fix::from_raw(1431655765);

/// `1/6` as a Fix grid value (round(2^32/6)).
const ONE_SIXTH: Fix = Fix::from_raw(715827883);

/// The Q31.32 `1/2`.
const HALF: Fix = Fix::from_raw(1 << 31);

/// `poly_blep(t, dt)`, the polynomial band-limited step correction for
/// a value jump at the phase wrap: `-(1-x)^2` on the right window
/// (`x = t/dt`), `(1+x)^2` on the left window (`x = (t-1)/dt`), zero
/// elsewhere. Subtract it from the naive saw `2t - 1`; the corrected
/// waveform is C0 and C1 across the wrap and matches the naive saw
/// exactly at both window edges. `t` outside `[0, 1]` or `dt <= 0`
/// maps to [`Fix::ZERO`].
///
/// ```
/// use swmath::{poly_blep, Fix};
/// // the correction vanishes at and past the window edges
/// let dt = Fix::from_raw(1 << 30);
/// assert_eq!(poly_blep(dt, dt), Fix::ZERO);
/// // just after the wrap it approaches -1 (the jump magnitude for a saw)
/// assert_eq!(poly_blep(Fix::ZERO, dt), Fix::ONE.neg());
/// ```
pub fn poly_blep(t: Fix, dt: Fix) -> Fix {
    if dt <= Fix::ZERO || t < Fix::ZERO || t > Fix::ONE {
        return Fix::ZERO;
    }
    if t < dt {
        // right window: x = t/dt in [0, 1); -(1-x)^2 = 2x - x^2 - 1
        let x = t.div(dt);
        return x.add(x).sub(x.mul(x)).sub(Fix::ONE);
    }
    if t > Fix::ONE.sub(dt) {
        // left window: x = (t-1)/dt in (-1, 0); (1+x)^2
        let x = t.sub(Fix::ONE).div(dt);
        let y = x.add(Fix::ONE);
        return y.mul(y);
    }
    Fix::ZERO
}

/// `poly_blamp(t, dt)`, the polynomial band-limited ramp correction for
/// a slope (corner) discontinuity, derived from the four-point B-spline
/// kernel (DAFx16, Esqueda/Välimäki/Parker): the right window is the
/// B-spline shifted by its mean, `dt*(1/3 - x^2*(1 - x/2))` with
/// `x = t/dt`, the left window `dt*(x^3 + x^2 + x/2 + 1/6)` with
/// `x = (t-1)/dt`. Add it with the sign of the slope change at each
/// corner, or integrate it once (the integrator-pair usage). `t`
/// outside `[0, 1]` or `dt <= 0` maps to [`Fix::ZERO`].
///
/// ```
/// use swmath::{poly_blamp, Fix};
/// // far from the window the correction is zero
/// let half = Fix::ONE.div(Fix::from_i32(2));
/// let dt = Fix::from_raw(1 << 30);
/// assert_eq!(poly_blamp(half, dt), Fix::ZERO);
/// // at the corner itself the kernel carries its mean offset: dt/3
/// assert_eq!(poly_blamp(Fix::ZERO, dt), dt.div(Fix::from_i32(3)));
/// ```
pub fn poly_blamp(t: Fix, dt: Fix) -> Fix {
    if dt <= Fix::ZERO || t < Fix::ZERO || t > Fix::ONE {
        return Fix::ZERO;
    }
    if t < dt {
        // right window: x = t/dt; dt*(1/3 - x^2*(1 - x/2))
        let x = t.div(dt);
        let x2 = x.mul(x);
        let inner = ONE_THIRD.sub(x2.mul(Fix::ONE.sub(x.mul(HALF))));
        return dt.mul(inner);
    }
    if t > Fix::ONE.sub(dt) {
        // left window: x = (t-1)/dt; dt*(x^3 + x^2 + x/2 + 1/6)
        let x = t.sub(Fix::ONE).div(dt);
        let x2 = x.mul(x);
        let inner = x2.mul(x).add(x2).add(x.mul(HALF)).add(ONE_SIXTH);
        return dt.mul(inner);
    }
    Fix::ZERO
}

/// The corrected naive saw in one call: `2t - 1 - poly_blep(t, dt)` —
/// the band-limited sawtooth on the Q31.32 grid. Same domain rules as
/// [`poly_blep`] (`t` outside `[0, 1]` or `dt <= 0` maps to
/// [`Fix::ZERO`]).
///
/// ```
/// use swmath::{blep_saw, Fix};
/// // the mid-window phase of a quarter-period increment sits on zero
/// let half = Fix::ONE.div(Fix::from_i32(2));
/// assert_eq!(blep_saw(half, Fix::from_raw(1 << 30)), Fix::ZERO);
/// ```
pub fn blep_saw(t: Fix, dt: Fix) -> Fix {
    if dt <= Fix::ZERO || t < Fix::ZERO || t > Fix::ONE {
        return Fix::ZERO;
    }
    t.add(t).sub(Fix::ONE).sub(poly_blep(t, dt))
}

/// Convenience wrapper: `f64` in, `f64` out (see [`poly_blep`]). Any
/// `NaN` argument maps to `0.0` — the decoded zero would sit inside the
/// correction window, which is not what a NaN input means.
pub fn poly_blep_f64(t: f64, dt: f64) -> f64 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    poly_blep(Fix::from_f64(t), Fix::from_f64(dt)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out (see [`poly_blep`]). Any
/// `NaN` argument maps to `0.0` (see [`poly_blep_f64`]).
pub fn poly_blep_f32(t: f32, dt: f32) -> f32 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    poly_blep(Fix::from_f32(t), Fix::from_f32(dt)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (see [`poly_blamp`]). Any
/// `NaN` argument maps to `0.0` (see [`poly_blep_f64`]).
pub fn poly_blamp_f64(t: f64, dt: f64) -> f64 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    poly_blamp(Fix::from_f64(t), Fix::from_f64(dt)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out (see [`poly_blamp`]). Any
/// `NaN` argument maps to `0.0` (see [`poly_blep_f64`]).
pub fn poly_blamp_f32(t: f32, dt: f32) -> f32 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    poly_blamp(Fix::from_f32(t), Fix::from_f32(dt)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out (see [`blep_saw`]). Any
/// `NaN` argument maps to `0.0` (see [`poly_blep_f64`]).
pub fn blep_saw_f64(t: f64, dt: f64) -> f64 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    blep_saw(Fix::from_f64(t), Fix::from_f64(dt)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out (see [`blep_saw`]). Any
/// `NaN` argument maps to `0.0` (see [`poly_blep_f64`]).
pub fn blep_saw_f32(t: f32, dt: f32) -> f32 {
    if t.is_nan() || dt.is_nan() {
        return 0.0;
    }
    blep_saw(Fix::from_f32(t), Fix::from_f32(dt)).to_f32()
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    /// the exact Q31.32 reference for the right window (mpmath-verified
    /// formulas, scripts/verify_m25.py)
    fn ref_blep_right(x_raw: i64, dt_raw: i64) -> i64 {
        let x = ((x_raw as i128) << 32) / dt_raw as i128; // x in Fix raws
        let one = 1i128 << 32;
        let v = 2 * x - ((x * x) >> 32) - one;
        v as i64
    }

    #[test]
    fn blep_join_properties() {
        // C0 + C1 across the wrap and exact joins at the edges, over a
        // sweep of dyadic and odd increments
        for &dt_raw in &[1i64 << 30, 1 << 24, 1 << 16, 999983, 1 << 8] {
            let dt = Fix::from_raw(dt_raw);
            let one_minus = Fix::ONE.sub(dt);
            // the correction vanishes at both window edges
            assert_eq!(poly_blep(dt, dt), Fix::ZERO);
            assert_eq!(poly_blep(one_minus, dt), Fix::ZERO);
            // the corrected saw joins the naive saw exactly at the edges
            assert_eq!(blep_saw(dt, dt), dt.add(dt).sub(Fix::ONE));
            assert_eq!(blep_saw(one_minus, dt), one_minus.add(one_minus).sub(Fix::ONE));
            // the corrected saw at the wrap point is exactly 0 (C0+C1)
            assert_eq!(blep_saw(Fix::ZERO, dt), Fix::ZERO);
            assert_eq!(blep_saw(Fix::ONE, dt), Fix::ZERO);
        }
    }

    #[test]
    fn blep_matches_reference() {
        // spot-check the raw arithmetic against the exact reference
        let dt_raw = 1i64 << 24;
        let dt = Fix::from_raw(dt_raw);
        for &fr in &[1i64, 1000, dt_raw / 3, dt_raw / 2] {
            let t = Fix::from_raw(fr);
            let got = poly_blep(t, dt);
            let want = ref_blep_right(fr, dt_raw);
            let d = (got.raw() - want).abs();
            assert!(d <= 2, "blep({fr}): got {}, want {want}", got.raw());
        }
    }

    #[test]
    fn blamp_kernel_is_bspline() {
        // on the right window the kernel is the four-point B-spline
        // shifted by its mean: blamp/dt = beta3(x) - 1/3, beta3(x) =
        // 2/3 - x^2 + x^3/2 on [0, 1] (the DAFx16 derivation)
        let dt = Fix::from_raw(1 << 28);
        let two_thirds = ONE_THIRD.add(ONE_THIRD);
        for k in 1..4u32 {
            let x = Fix::from_raw(1i64 << (32 - k));
            let bl = poly_blamp(x.mul(dt), dt).div(dt);
            let x2 = x.mul(x);
            let beta3 = two_thirds.sub(x2).add(x2.mul(x).mul(HALF));
            let want = beta3.sub(ONE_THIRD);
            let d = bl.sub(want).raw().abs();
            assert!(d <= 8, "blamp/dt off by {d} raws at x = 2^-{k}");
        }
        // far from the window the correction is zero
        let half = Fix::ONE.div(Fix::from_i32(2));
        assert_eq!(poly_blamp(half, Fix::from_raw(1 << 30)), Fix::ZERO);
    }

    #[test]
    fn domain_policy() {
        // t outside [0, 1] and dt <= 0 map to the NaN-analogue zero
        for &t in &[
            Fix::from_i32(-1),
            Fix::from_raw(3i64 << 31),
            Fix::ONE.add(Fix::ONE),
        ] {
            assert_eq!(poly_blep(t, Fix::from_raw(1 << 30)), Fix::ZERO);
            assert_eq!(poly_blamp(t, Fix::from_raw(1 << 30)), Fix::ZERO);
            assert_eq!(blep_saw(t, Fix::from_raw(1 << 30)), Fix::ZERO);
        }
        for &dt in &[Fix::ZERO, Fix::from_i32(-1)] {
            assert_eq!(poly_blep(Fix::from_raw(1000), dt), Fix::ZERO);
            assert_eq!(poly_blamp(Fix::from_raw(1000), dt), Fix::ZERO);
            assert_eq!(blep_saw(Fix::from_raw(1000), dt), Fix::ZERO);
        }
    }

    #[test]
    fn float_wrappers() {
        // NaN decodes to zero, out of domain everywhere
        assert_eq!(poly_blep_f64(f64::NAN, 0.125), 0.0);
        assert_eq!(poly_blamp_f64(f64::NAN, 0.125), 0.0);
        assert_eq!(blep_saw_f64(f64::NAN, 0.125), 0.0);
        // the f64 wrappers are exact Fix round trips at these points
        for &(t, d) in &[(0.125, 0.25), (0.9, 0.25), (0.0, 0.5), (1.0, 0.5)] {
            assert_eq!(
                poly_blep_f64(t, d),
                poly_blep(Fix::from_f64(t), Fix::from_f64(d)).to_f64(),
                "blep({t},{d})"
            );
            assert_eq!(
                poly_blamp_f64(t, d),
                poly_blamp(Fix::from_f64(t), Fix::from_f64(d)).to_f64()
            );
            assert_eq!(
                blep_saw_f64(t, d),
                blep_saw(Fix::from_f64(t), Fix::from_f64(d)).to_f64()
            );
        }
        // f32 round trip
        assert_eq!(poly_blep_f32(0.5, 0.25), 0.0);
        assert_eq!(blep_saw_f32(0.5, 0.25), 0.0);
    }
}
