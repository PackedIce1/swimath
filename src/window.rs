//! Window generators over [`Fix`]: the symmetric cosine-sum family
//! (M16), the shape-based symmetric windows (M17) and the
//! parameterized spectral-design windows (M18).
//!
//! Every window here is a **symmetric** cosine sum of length `N`
//! (indices `n = 0 .. N-1`, denominator `N-1` — the DFT-symmetric
//! convention used by most textbooks and by MATLAB's default):
//!
//! ```text
//! w[n] = a0 - a1*cos(2*pi*n/(N-1)) + a2*cos(4*pi*n/(N-1)) - ...
//! ```
//!
//! with the tabulated constants (`a_k >= 0`, alternating signs carried
//! by the formula) quantized once to Q31.32 with the house rounding.
//! Each value is computed for the first half of the window and
//! **mirrored** into the second half, which makes the symmetry
//! `w[N-1-n] == w[n]` bit-exact (the per-point angle quantization
//! would otherwise break it by ~1 ulp) and halves the trig cost.
//!
//! Angles are built from the Q31.32 constant `2*pi` with exact limb
//! arithmetic — the same construction the BFP FFT uses for its
//! twiddles — and each cosine is the library's exact-range `cos`, so
//! the generators are bit-identical on every platform, in debug and
//! release, like every function here. Every product is the saturating
//! house `mul` (exact 128-bit product, round-half-up); the coefficient
//! sum accumulates in coefficient order with the saturating house
//! `add`. Value range: all family values lie in about `[-0.072, 1.0]`
//! — only the flat-top window goes negative near its edges (its
//! negative lobe reaches ~-0.07 by design; it is a partially negative
//! window), and the flat-top peak sits a few raws ABOVE 1.0 because
//! its tabulated coefficients sum to 1.000000003.
//!
//! All functions are total and allocation-free (`no_std`): they fill
//! the caller's slice in place. Length conventions: `N == 0` leaves the
//! slice untouched, `N == 1` yields `[1.0]` for every window (a single
//! tap is transparent), and short lengths follow the definition
//! literally (the symmetric Hann of length 2 is `[0, 0]`). The
//! shape-based windows (Bartlett, Welch, Parzen, Tukey, Bohman) are
//! built from the normalized center distance
//! `t = (N-1-2i)/(N-1)` in [0, 1] and share every convention above;
//! Bartlett, Welch and Parzen have EXACTLY zero endpoints and all five
//! have an EXACTLY unit center tap (odd lengths). The M18
//! spectral-design windows (Kaiser, Gaussian, Exponential, Lanczos,
//! Dolph-Chebyshev, Ultraspherical, Saramaki) keep the same length
//! conventions and mirror construction; the exactness profile differs
//! per family and is documented on each function.

use crate::consts::{LOG2_10, PI, TWO_PI};
use crate::explog::{exp, exp2, log};
use crate::fix::Fix;
use crate::hyperbolic::cosh;
use crate::sqrt::sqrt;
use crate::trig::{cos, mul_wide, rnd64, sin, udiv128_64, wn, Wide};

/// The angle `2*pi*k*n/denom` rounded to the Q31.32 grid: the exact
/// 128-bit product `TWO_PI * k * n` is divided by `denom` with the
/// house rounding (round-half-up toward +infinity, matching [`Fix::div`]
/// on positive quotients). `cos` is exactly even, so this agrees with
/// the FFT's negative-angle fold except on exact ties. `k == 0`
/// short-circuits to the zero angle.
fn angle_raw(k: usize, n: usize, denom: usize) -> i64 {
    if k == 0 {
        return 0;
    }
    let p = mul_wide(TWO_PI, (k * n) as i64);
    let (q, r) = udiv128_64(p.0 as u64, p.1, denom as u64);
    (q + (((r * 2) >= denom as u64) as u64)) as i64
}

/// Generic symmetric cosine-sum window: fills `w` with
/// `w[n] = sum_k a_k * cos(2*pi*k*n/(N-1))` where `a` holds the signed
/// Q31.32 coefficients (for the tabulated windows the signs alternate,
/// starting with `a1 < 0`). The first half is computed and mirrored,
/// so the symmetry `w[N-1-n] == w[n]` is bit-exact; accumulation is in
/// coefficient order. `N == 0` is a no-op, `N == 1` writes `[1.0]`.
///
/// ```
/// use swmath::{cosine_sum, hann, Fix};
/// // hann's constants are exactly [0.5, -0.5]:
/// let mut w = [Fix::ZERO; 8];
/// cosine_sum(&mut w, &[Fix::from_f64(0.5), Fix::from_f64(-0.5)]);
/// let mut h = [Fix::ZERO; 8];
/// hann(&mut h);
/// assert_eq!(w.as_slice(), h.as_slice());
/// ```
pub fn cosine_sum(w: &mut [Fix], a: &[Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let mut acc = Fix::ZERO;
        for (k, ak) in a.iter().enumerate() {
            let ang = Fix::from_raw(angle_raw(k, i, denom));
            acc = acc.add(ak.mul(cos(ang)));
        }
        w[i] = acc;
        w[n - 1 - i] = acc;
    }
}

/// Rectangular (boxcar) window: every tap is exactly `1.0`. The only
/// member of the family with no cosine terms.
///
/// ```
/// use swmath::{rect, Fix};
/// let mut w = [Fix::ZERO; 3];
/// rect(&mut w);
/// assert!(w.iter().all(|v| *v == Fix::ONE));
/// ```
pub fn rect(w: &mut [Fix]) {
    for v in w.iter_mut() {
        *v = Fix::ONE;
    }
}

/// Hann window (raised cosine): `a = [0.5, -0.5]`. Endpoints are
/// exactly zero; the peak is exactly `1.0` (odd lengths hit it at the
/// center tap).
///
/// ```
/// use swmath::{hann, Fix};
/// let mut w = [Fix::ZERO; 4];
/// hann(&mut w);
/// assert_eq!(w[0], Fix::ZERO);                       // exact zero endpoint
/// assert_eq!(w[1], w[2]);                            // bit-exact symmetry
/// // interior value 0.75 (the definition quantizes cos by <= 1 ulp)
/// assert!((w[1].raw() - 3 * (1i64 << 32) / 4).abs() <= 2);
/// ```
pub fn hann(w: &mut [Fix]) {
    const A: [Fix; 2] = [Fix::from_raw(2_147_483_648), Fix::from_raw(-2_147_483_648)];
    cosine_sum(w, &A);
}

/// Hamming window: `a = [0.54, -0.46]` (the original 0.54/0.46 choice,
/// not the equiripple variant). Endpoints are exactly `0.08` on the
/// Q31.32 grid; the window never touches zero.
///
/// ```
/// use swmath::{hamming, Fix};
/// let mut w = [Fix::ZERO; 8];
/// hamming(&mut w);
/// // 0.54 - 0.46 = 0.08, and both roundings cancel to the grid value
/// assert_eq!(w[0].raw(), 2_319_282_340 - 1_975_684_956);
/// assert_eq!(w[7], w[0]);
/// ```
pub fn hamming(w: &mut [Fix]) {
    const A: [Fix; 2] = [Fix::from_raw(2_319_282_340), Fix::from_raw(-1_975_684_956)];
    cosine_sum(w, &A);
}

/// Blackman window, the conventional two-coefficient form
/// `a = [0.42, -0.5, 0.08]` (Blackman's original proposal). Endpoints
/// are exactly zero.
///
/// ```
/// use swmath::{blackman, Fix};
/// let mut w = [Fix::ZERO; 16];
/// blackman(&mut w);
/// assert_eq!(w[0], Fix::ZERO);
/// assert_eq!(w[15], w[0]);
/// ```
pub fn blackman(w: &mut [Fix]) {
    const A: [Fix; 3] = [
        Fix::from_raw(1_803_886_264),
        Fix::from_raw(-2_147_483_648),
        Fix::from_raw(343_597_384),
    ];
    cosine_sum(w, &A);
}

/// Exact Blackman window: `a = [0.42659, -0.49656, 0.076849]` — the
/// coefficients that place the continuous spectrum's zeros exactly
/// (7938/9240/1430 over 18608 in Nuttall's derivation; the tabulated
/// five-decimal values are quantized here). Endpoints are exactly the
/// coefficient sum `0.006879` on the Q31.32 grid, NOT zero.
///
/// ```
/// use swmath::{blackman_exact, Fix};
/// let mut w = [Fix::ZERO; 16];
/// blackman_exact(&mut w);
/// assert_eq!(w[0].raw(), 1_832_190_099 - 2_132_708_961 + 330_063_942);
/// ```
pub fn blackman_exact(w: &mut [Fix]) {
    const A: [Fix; 3] = [
        Fix::from_raw(1_832_190_099),
        Fix::from_raw(-2_132_708_961),
        Fix::from_raw(330_063_942),
    ];
    cosine_sum(w, &A);
}

/// Minimum four-term Blackman-Harris window:
/// `a = [0.35875, -0.48829, 0.14128, -0.01168]` (~92 dB sidelobes).
/// Endpoints are exactly the coefficient sum `0.00006`.
///
/// ```
/// use swmath::{blackman_harris4, Fix};
/// let mut w = [Fix::ZERO; 32];
/// blackman_harris4(&mut w);
/// assert_eq!(w[0].raw(), 1_540_819_517 - 2_097_189_581 + 606_792_980 - 50_165_218);
/// assert_eq!(w[31], w[0]);
/// ```
pub fn blackman_harris4(w: &mut [Fix]) {
    const A: [Fix; 4] = [
        Fix::from_raw(1_540_819_517),
        Fix::from_raw(-2_097_189_581),
        Fix::from_raw(606_792_980),
        Fix::from_raw(-50_165_218),
    ];
    cosine_sum(w, &A);
}

/// Nuttall window (continuous first derivative):
/// `a = [0.355768, -0.487396, 0.144232, -0.012604]`. Distinct from
/// [`blackman_nuttall`]; note MATLAB's `nuttallwin` actually returns
/// the Blackman-Nuttall coefficients. Endpoints exactly zero (the
/// coefficients cancel on the grid).
///
/// ```
/// use swmath::{nuttall, Fix};
/// let mut w = [Fix::ZERO; 16];
/// nuttall(&mut w);
/// assert_eq!(w[0], Fix::ZERO);
/// ```
pub fn nuttall(w: &mut [Fix]) {
    const A: [Fix; 4] = [
        Fix::from_raw(1_528_011_925),
        Fix::from_raw(-2_093_349_880),
        Fix::from_raw(619_471_723),
        Fix::from_raw(-54_133_768),
    ];
    cosine_sum(w, &A);
}

/// Blackman-Nuttall window:
/// `a = [0.3635819, -0.4891775, 0.1365995, -0.0106411]` (~98 dB
/// sidelobes). Endpoints are exactly the coefficient sum `0.0003628`.
///
/// ```
/// use swmath::{blackman_nuttall, Fix};
/// let mut w = [Fix::ZERO; 16];
/// blackman_nuttall(&mut w);
/// assert_eq!(
///     w[0].raw(),
///     1_561_572_370 - 2_101_001_364 + 586_690_385 - 45_703_176
/// );
/// ```
pub fn blackman_nuttall(w: &mut [Fix]) {
    const A: [Fix; 4] = [
        Fix::from_raw(1_561_572_370),
        Fix::from_raw(-2_101_001_364),
        Fix::from_raw(586_690_385),
        Fix::from_raw(-45_703_176),
    ];
    cosine_sum(w, &A);
}

/// Flat-top window (MATLAB variant), five terms:
/// `a = [0.21557895, -0.41663158, 0.277263158, -0.083578947,
/// 0.006947368]`. Optimized for amplitude accuracy in spectral
/// analysis (scalloping loss < 0.01 dB); the price is that it is a
/// **partially negative window** — its negative lobe reaches about
/// `-0.07` near the edges (the endpoints themselves are the
/// coefficient sum `-0.000421`), and its peak is the coefficient sum
/// `1.000000003`, a few raws above one.
///
/// ```
/// use swmath::{flattop, Fix};
/// let mut w = [Fix::ZERO; 64];
/// flattop(&mut w);
/// // by design the flat top is flat and the edges dip below zero
/// assert!(w[32].raw() > 0);
/// assert!(w[0].raw() < 0);
/// ```
pub fn flattop(w: &mut [Fix]) {
    const A: [Fix; 5] = [
        Fix::from_raw(925_904_540),
        Fix::from_raw(-1_789_419_011),
        Fix::from_raw(1_190_836_196),
        Fix::from_raw(-358_968_844),
        Fix::from_raw(29_838_718),
    ];
    cosine_sum(w, &A);
}


// ---- M17: shape-based symmetric windows --------------------------------
//
// All five are functions of the normalized center distance
// t = (N-1-2i)/(N-1) (t = 1 at the edges, 0 at the center), computed
// for the first half and mirrored exactly like the cosine-sum family.

/// The Q31.32 value of `num/den` for integers `num >= 0`, `den > 0`:
/// the exact 128-bit product `num * 2^32` is divided by `den` with the
/// house rounding (round-half-up toward +infinity).
fn ratio_raw(num: i64, den: usize) -> i64 {
    let p = mul_wide(num, 1i64 << 32);
    let (q, r) = udiv128_64(p.0 as u64, p.1, den as u64);
    (q + (((r * 2) >= den as u64) as u64)) as i64
}

/// The Q31.32 value of `pi * t` for a Q31.32 `t >= 0`: the exact
/// 128-bit product of the raws is divided by `2^32` with the house
/// rounding.
fn pi_angle_raw(t: i64) -> i64 {
    let p = mul_wide(PI, t);
    let (q, r) = udiv128_64(p.0 as u64, p.1, 1u64 << 32);
    (q + (((r * 2) >= (1u64 << 32)) as u64)) as i64
}

/// Bartlett (triangular) window: `w = 1 - t`, i.e.
/// `w[n] = 2/(N-1) * ((N-1)/2 - |n - (N-1)/2|)`. Endpoints are exactly
/// zero, the center tap (odd lengths) exactly one.
///
/// ```
/// use swmath::{bartlett, Fix};
/// let mut w = [Fix::ZERO; 5];
/// bartlett(&mut w);
/// assert_eq!(w[0], Fix::ZERO);                       // exact zero endpoint
/// assert_eq!(w[2], Fix::ONE);                        // exact unit center
/// assert_eq!(w[3], w[1]);                            // bit-exact symmetry
/// ```
pub fn bartlett(w: &mut [Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = Fix::ONE.sub(t);
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Welch (parabolic) window: `w = 1 - t*t`, the single-parabola form
/// `w[n] = 1 - ((n - (N-1)/2) / ((N-1)/2))^2`. Endpoints exactly zero,
/// center exactly one.
///
/// ```
/// use swmath::{welch, Fix};
/// let mut w = [Fix::ZERO; 8];
/// welch(&mut w);
/// assert_eq!(w[0], Fix::ZERO);
/// assert_eq!(w[0], w[7]);
/// assert!(w[3].raw() > 9 * (1i64 << 32) / 10); // 48/49 ~ 0.98 at the center
/// ```
pub fn welch(w: &mut [Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = Fix::ONE.sub(t.mul(t));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Parzen window (also known as the de la Vallée Poussin window), the
/// piecewise cubic: `w = 1 - 6*t^2*(1-t)` for `t <= 1/2` and
/// `w = 2*(1-t)^3` for `t > 1/2` (the branches agree to first order at
/// the split). Normalized by the half-width `(N-1)/2`, so the
/// endpoints are exactly zero — note scipy's `parzen` normalizes by
/// `M/2` instead and leaves endpoints at `2/M^3`. An exact tie
/// `t == 1/2` resolves to the inner branch.
///
/// ```
/// use swmath::{parzen, Fix};
/// let mut w = [Fix::ZERO; 9];
/// parzen(&mut w);
/// assert_eq!(w[0], Fix::ZERO);
/// assert_eq!(w[4], Fix::ONE);
/// // the t == 1/2 sample (n = 2 or 6 of 9) is 0.25 within a couple ulps
/// assert!((w[2].raw() - (1i64 << 30)).abs() <= 2);
/// ```
pub fn parzen(w: &mut [Fix]) {
    const SIX: Fix = Fix::from_raw(6i64 << 32);
    const TWO: Fix = Fix::from_raw(2i64 << 32);
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = if t.raw() <= 1i64 << 31 {
            // inner: 1 - 6*(t^2 - t^3)  ==  1 - 6*t^2*(1-t)
            let s = t.mul(t);
            let q = s.mul(t);
            let a = s.sub(q);
            Fix::ONE.sub(a.mul(SIX))
        } else {
            // outer: 2*(1-t)^3
            let om = Fix::ONE.sub(t);
            let c = om.mul(om);
            let d = c.mul(om);
            d.mul(TWO)
        };
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Tukey window (tapered cosine) with shape parameter `alpha`: `w = 1`
/// where `t <= 1 - alpha`, and `w = 0.5 * (1 + cos(pi*(t - (1-alpha)) /
/// alpha))` in the taper. `alpha` is the fraction of the window inside
/// the tapered region; it is saturated to `[0, 1]`: `alpha <= 0`
/// yields the rectangular window, `alpha >= 1` the Hann form
/// (`0.5*(1 + cos(pi*t))`, within a few ulps of [`hann`], whose angle
/// grid differs). The cosine arguments are built from the Q31.32 `pi`
/// constant with exact limb arithmetic.
///
/// ```
/// use swmath::{hann, tukey, Fix};
/// let mut a = [Fix::ZERO; 16];
/// let mut b = [Fix::ZERO; 16];
/// tukey(&mut a, Fix::ONE);      // alpha = 1: the Hann form
/// hann(&mut b);
/// for (x, y) in a.iter().zip(b.iter()) {
///     assert!((x.raw() - y.raw()).abs() <= 4);
/// }
/// tukey(&mut a, Fix::ZERO);     // alpha = 0: rectangular
/// assert!(a.iter().all(|v| *v == Fix::ONE));
/// ```
pub fn tukey(w: &mut [Fix], alpha: Fix) {
    const HALF: Fix = Fix::from_raw(1i64 << 31);
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    // saturate the shape parameter to [0, 1]
    let a = alpha.raw();
    let alpha = if a <= 0 {
        Fix::ZERO
    } else if a >= Fix::ONE.raw() {
        Fix::ONE
    } else {
        alpha
    };
    let onema = Fix::ONE.sub(alpha); // 1 - alpha, exact
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = if t.raw() <= onema.raw() {
            Fix::ONE
        } else {
            // angle = pi * (t - (1-alpha)) / alpha; the quotient is
            // bounded by pi because t - (1-alpha) <= alpha
            let dt = t.sub(onema);
            let p = mul_wide(PI, dt.raw());
            let (q, r) = udiv128_64(p.0 as u64, p.1, alpha.raw() as u64);
            let ang = Fix::from_raw((q + (((r * 2) >= alpha.raw() as u64) as u64)) as i64);
            let c = cos(ang);
            HALF.mul(Fix::ONE.add(c)) // 0.5 * (1 + cos)
        };
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Bohman window: `w = (1-t)*cos(pi*t) + sin(pi*t)/pi` — a truncated
/// product of a linear ramp and a raised cosine. The center tap (odd
/// lengths) is exactly one; the endpoints are zero only to within the
/// `sin(pi*t)` rounding (a couple of ulps), unlike the polynomial
/// windows above whose endpoints are exact.
///
/// ```
/// use swmath::{bohman, Fix};
/// let mut w = [Fix::ZERO; 8];
/// bohman(&mut w);
/// assert_eq!(w[3], w[4]);
/// assert!(w[0].raw().abs() <= 2);        // endpoint ~0
/// assert!(w[2].raw() < (1i64 << 31));    // smooth falloff
/// ```
pub fn bohman(w: &mut [Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let pi = Fix::from_raw(PI);
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let ang = Fix::from_raw(pi_angle_raw(t.raw()));
        let a = Fix::ONE.sub(t).mul(cos(ang)); // (1-t)*cos(pi*t)
        let b = sin(ang).div(pi);              // sin(pi*t)/pi
        let v = a.add(b);
        w[i] = v;
        w[n - 1 - i] = v;
    }
}


// ---- M18: parameterized spectral-design windows ------------------------
//
// Kaiser (Bessel-I0 series), Gaussian and Exponential (the explog
// module), Lanczos (sinc) and the inverse-DFT family Dolph-Chebyshev /
// Ultraspherical / Saramaki (Chebyshev and Gegenbauer recurrences).
// All keep the house conventions: fill in place, allocation-free,
// first-half mirror so `w[N-1-n] == w[n]` is bit-exact, `N == 0` a
// no-op and `N == 1` the transparent tap `[1.0]`.

/// The round-half-up fold of an exact 128-bit quotient by a `u64`
/// divisor, saturating at `i64::MAX` (the Kaiser series' terms exceed
/// the Q31.32 range for beta beyond the supported ~23; saturation
/// keeps the function total and deterministic there).
fn qdiv_rhu(hi: u64, lo: u64, d: u64) -> i64 {
    if hi >= d {
        // the quotient is >= 2^64: outside every useful range
        return i64::MAX;
    }
    let (q, r) = udiv128_64(hi, lo, d);
    let q2 = q + (((r * 2) >= d) as u64);
    if q2 > i64::MAX as u64 {
        i64::MAX
    } else {
        q2 as i64
    }
}

/// The modified Bessel function `I0(x)` as a Q31.32 raw sum:
/// `I0(x) = sum_k (x^2/4)^k / (k!)^2`, each term carried by the
/// recurrence `T_k = T_{k-1} * (x^2/4) / k^2` with one house rounding
/// per step, stopping at the first zero term (every later term is
/// zero). The sum fits `i64` raw while `I0(x) < 2^31`, i.e. for the
/// Kaiser beta range up to ~23.9.
fn bessel_i0_raw(x_raw: i64) -> i64 {
    let one = 1i64 << 32;
    let p = mul_wide(x_raw, x_raw);
    let u4 = qdiv_rhu(p.0 as u64, p.1, 1u64 << 34); // x^2/4, one rounding
    let mut sum = one;
    if u4 == 0 {
        return sum; // |x| < 2^-15.5: I0 = 1 within the grid's rounding
    }
    let mut t = one;
    let mut k: i64 = 1;
    while k <= 128 {
        let p = mul_wide(t, u4);
        let t2 = qdiv_rhu(p.0 as u64, p.1, ((k * k) as u64) << 32);
        if t2 == 0 {
            break;
        }
        sum = sum.saturating_add(t2);
        t = t2;
        k += 1;
    }
    sum
}

/// The Chebyshev polynomial `T_order(x)` of the first kind by the
/// plain recurrence `T_{j+1} = 2*x*T_j - T_{j-1}` from `T_0 = 1`,
/// `T_1 = x` — valid for EVERY x (for |x| <= 1 the values stay in
/// [-1, 1]; for x > 1 they grow to `T_order(x) <= cosh(order *
/// acosh(x))`, and the product `x*T_j = (T_{j+1} + T_{j-1})/2` never
/// exceeds the next value, so nothing saturates while the result
/// fits). One house rounding per step (`2*x` is exact).
fn chebyshev_t_raw(order: usize, x: Fix) -> Fix {
    let two_x = x.add(x);
    let mut t_prev = Fix::ONE;
    if order == 0 {
        return t_prev;
    }
    let mut t_cur = x;
    for _ in 2..=order {
        let nxt = two_x.mul(t_cur).sub(t_prev);
        t_prev = t_cur;
        t_cur = nxt;
    }
    t_cur
}

/// The ultraspherical (Gegenbauer) polynomial `C_order^mu(x)` by the
/// three-term recurrence
/// `(j+1) C_{j+1} = 2 (j+mu) x C_j - (j+2mu-1) C_{j-1}` from
/// `C_0 = 1`, `C_1 = 2*mu*x`, one house rounding per multiplication
/// and one per division. For |x| <= 1 the values stay bounded by
/// `C_order^mu(1)`; for x > 1 they grow like the Chebyshev case.
/// `mu == 0` is singular here (the recurrence loses the x dependence
/// through `C_1 = 0`); the callers use the Chebyshev path instead,
/// which is exact because `C_n^0 = (2/n) T_n` and the common factor
/// cancels in the window's peak normalization.
fn gegenbauer_c_raw(order: usize, mu: Fix, x: Fix) -> Fix {
    let mut c_prev = Fix::ONE;
    if order == 0 {
        return c_prev;
    }
    let mut c_cur = mu.add(mu).mul(x);
    for j in 1..order {
        let jf = Fix::from_i32(j as i32);
        let a = jf.add(mu).mul(x).mul(c_cur); // (j+mu)*x*C_j
        let d = a.add(a); // the factor 2, exact
        let m3 = jf.sub(Fix::ONE).add(mu).add(mu); // j - 1 + 2*mu
        let g = d.sub(m3.mul(c_prev));
        let nxt = g.div(Fix::from_i32((j + 1) as i32));
        c_prev = c_cur;
        c_cur = nxt;
    }
    c_cur
}

/// The pair-reduced inverse-DFT accumulation shared by the
/// Dolph-Chebyshev and Ultraspherical windows. `w[i]` starts at the
/// k = 0 spectrum value `w0`; each k >= 1 contributes
/// `2 * spec(k) * cos(theta)` with the angles of the half-sample-lagged
/// inverse DFT — `theta = 2*pi*k*(m-1-2i)/(2m)` for odd `m`, and for
/// even `m` the construction's `(−e^{iπ/m})^k` rotation adds the
/// `(−1)^k` sign on the odd grid `theta = 2*pi*k*(2i+1)/(2m)` (the
/// even-length midpoint term vanishes because the polynomial order is
/// odd). The buffer is then mirrored and peak-normalized in place, so
/// the center tap is exactly 1.0 and the shape is independent of the
/// spectrum's overall scale. `spec(k)` is evaluated once per k.
fn dft_window<F: Fn(usize) -> Fix>(w: &mut [Fix], w0: Fix, spec: F) {
    let m = w.len();
    let half = (m + 1) / 2;
    let odd = m % 2 == 1;
    for v in w[..half].iter_mut() {
        *v = w0;
    }
    let kend = m / 2 + m % 2; // inclusive over the paired ks only
    for k in 1..kend {
        let wk = spec(k);
        let neg = !odd && k % 2 == 1;
        for (i, slot) in w[..half].iter_mut().enumerate() {
            let ang = if odd {
                angle_raw(k, m - 1 - 2 * i, 2 * m)
            } else {
                angle_raw(k, 2 * i + 1, 2 * m)
            };
            let mut t = wk.mul(cos(Fix::from_raw(ang)));
            if neg {
                t = Fix::ZERO.sub(t);
            }
            let tt = t.add(t);
            *slot = slot.add(tt);
        }
    }
    for i in 0..half {
        w[m - 1 - i] = w[i];
    }
    // peak-normalize by the accumulated sample of largest magnitude
    // (first occurrence; the mirror makes it global), so every output
    // value lies in [-1, 1]. For every sane parameter point the peak
    // is the positive center tap, exactly 1.0; at very low attenuation
    // the Dolph equiripple impulses migrate toward the window ends
    // (scipy warns these are unsuitable for spectral analysis below
    // ~45 dB) and fully degenerate parameter points stay bounded.
    let mut denom = w[0];
    let mut best = (denom.raw() as i128).abs();
    for v in w[1..half].iter() {
        let a = (v.raw() as i128).abs();
        if a > best {
            best = a;
            denom = *v;
        }
    }
    for v in w[..m].iter_mut() {
        *v = v.div(denom);
    }
}

/// Kaiser (Kaiser-Bessel) window with shape parameter `beta` (the
/// scipy/MATLAB convention; Wikipedia's `alpha` relates by
/// `beta = pi*alpha`, typical alpha 3): `w = I0(beta*sqrt(1-t^2)) /
/// I0(beta)` with the modified Bessel function carried by the series
/// in [`bessel_i0_raw`]. `beta = 0` is exactly rectangular, the center
/// tap (odd lengths) exactly 1.0; the endpoints are the nonzero
/// `1/I0(beta)`. Supported through `beta ~ 23` (about -160 dB
/// sidelobes); beyond that the series saturates deterministically.
///
/// ```
/// use swmath::{kaiser, Fix};
/// let mut w = [Fix::ZERO; 9];
/// kaiser(&mut w, Fix::from_f64(9.0));
/// assert_eq!(w[4], Fix::ONE);            // exact unit center
/// assert_eq!(w[0], w[8]);                // bit-exact symmetry
/// assert!(w[0].raw() > 0);               // nonzero endpoints
/// kaiser(&mut w, Fix::ZERO);
/// assert!(w.iter().all(|v| *v == Fix::ONE)); // beta = 0: rectangular
/// ```
pub fn kaiser(w: &mut [Fix], beta: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    let den = bessel_i0_raw(beta.raw());
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let s = sqrt(Fix::ONE.sub(t.mul(t)));
        let num = bessel_i0_raw(beta.mul(s).raw());
        let v = Fix::from_raw(num).div(Fix::from_raw(den));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Gaussian window with the normalized standard deviation `sigma`
/// (recommended `sigma <= 0.5`): `w = exp(-t^2 / (2*sigma^2))` for the
/// normalized center distance `t` — at the edges `exp(-1/(2*sigma^2))`
/// (`exp(-2) ~ 0.1353` for the common `sigma = 0.5`). The center tap
/// (odd lengths) is exactly 1.0. `sigma = 0` yields the point-mass
/// limit (1 at the center for odd lengths, all zeros for even lengths,
/// where no sample sits at the center); a negative `sigma` acts as
/// `|sigma|` because the parameter enters squared. Very small `sigma`
/// saturates the edges to exactly zero.
///
/// ```
/// use swmath::{gaussian, Fix};
/// let mut w = [Fix::ZERO; 9];
/// gaussian(&mut w, Fix::from_f64(0.5));
/// assert_eq!(w[4], Fix::ONE);        // exact unit center
/// assert_eq!(w[0], w[8]);
/// // edges are exp(-2) ~ 0.1353 within a few ulps
/// assert!((w[0].to_f64() - (-2.0f64).exp()).abs() < 1e-9);
/// ```
pub fn gaussian(w: &mut [Fix], sigma: Fix) {
    const HALF: Fix = Fix::from_raw(1i64 << 31);
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    if sigma.raw() == 0 {
        for v in w[..n].iter_mut() {
            *v = Fix::ZERO;
        }
        if n % 2 == 1 {
            w[n / 2] = Fix::ONE;
        }
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let q = t.mul(t).div(sigma.mul(sigma));
        let v = exp(Fix::ZERO.sub(q.mul(HALF)));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Exponential (Poisson) window with normalized decay rate `alpha`:
/// `w = exp(-alpha*t)` for the normalized center distance `t` —
/// Wikipedia's form `exp(-|n - N/2|/tau)` corresponds to
/// `alpha = ((N-1)/2)/tau`, with a D-dB half-window decay at
/// `alpha = D*ln(10)/20`. `alpha = 0` is exactly rectangular, the
/// center tap exactly 1.0, the edges `exp(-alpha)` (nonzero, as the
/// exponential never reaches zero — the samples saturate to exactly
/// zero once `alpha*t` passes the exp module's saturation point).
/// Negative `alpha` grows toward the edges (total, but outside the
/// window's intended domain).
///
/// ```
/// use swmath::{exponential, Fix};
/// let mut w = [Fix::ZERO; 9];
/// exponential(&mut w, Fix::from_f64(3.0));
/// assert_eq!(w[4], Fix::ONE);
/// assert_eq!(w[0], w[8]);
/// // edges are exp(-3) ~ 0.0498 within a few ulps
/// assert!((w[0].to_f64() - (-3.0f64).exp()).abs() < 1e-9);
/// exponential(&mut w, Fix::ZERO);
/// assert!(w.iter().all(|v| *v == Fix::ONE));
/// ```
pub fn exponential(w: &mut [Fix], alpha: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = exp(Fix::ZERO.sub(alpha.mul(t)));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Lanczos (sinc) window: `w = sinc(t) = sin(pi*t)/(pi*t)` for the
/// normalized center distance `t` — the main lobe of the normalized
/// sinc, used in Lanczos resampling. The center tap (odd lengths) is
/// exactly 1.0 (`sinc(0)`); the edges are `sin(pi)/pi ~ 0` within the
/// sine rounding.
///
/// ```
/// use swmath::{lanczos, Fix};
/// let mut w = [Fix::ZERO; 5];
/// lanczos(&mut w);
/// assert_eq!(w[2], Fix::ONE);
/// assert_eq!(w[0], w[4]);
/// // w[1] = sinc(0.5) = 2/pi ~ 0.6366 within a few ulps
/// assert!((w[1].to_f64() - 2.0 / std::f64::consts::PI).abs() < 1e-9);
/// ```
pub fn lanczos(w: &mut [Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let pi = Fix::from_raw(PI);
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = if t.raw() == 0 {
            Fix::ONE
        } else {
            sin(Fix::from_raw(pi_angle_raw(t.raw()))).div(pi.mul(t))
        };
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Dolph-Chebyshev window with exponent `alpha`: the length-M window
/// whose DFT is `W(k) = T_{M-1}(beta*cos(pi*k/M)) / T_{M-1}(beta)` with
/// `beta = cosh(acosh(10^alpha)/(M-1))` — the unique positive solution
/// of `T_{M-1}(beta) = 10^alpha`, so the sidelobe Chebyshev norm is
/// `10^-alpha` (`-20*alpha` dB; scipy's `at` parameter is `20*alpha`).
/// The time-domain window is the pair-reduced inverse DFT with the
/// half-sample lag (see [`dft_window`]), peak-normalized so the largest
/// sample is exactly 1.0 — the center tap for the useful attenuation
/// range (alpha beyond roughly 2.3) — and exhibiting equiripple
/// sidelobes. Below ~45 dB the equiripple impulses migrate to the
/// window ends (the shape stays correct; scipy issues the same
/// warning). `acosh(R)`
/// uses `log(R + sqrt(R^2 - 1))` while `R^2` fits the Q31.32 range and
/// the asymptotic `log(2R)` beyond (the two differ by `< 1/(4R^2)`,
/// under half an ulp at the switch); `alpha` beyond ~9.03 saturates.
/// `alpha < 0` is outside the construction's domain (the sqrt argument
/// goes negative and rails to zero) but stays total and deterministic.
///
/// ```
/// use swmath::{dolph_chebyshev, Fix};
/// let mut w = [Fix::ZERO; 33];
/// dolph_chebyshev(&mut w, Fix::from_f64(5.0)); // -100 dB sidelobes
/// assert_eq!(w[16], Fix::ONE);     // exact unit center
/// assert_eq!(w[0], w[32]);         // bit-exact symmetry
/// assert!(w.iter().all(|v| v.raw() <= 1i64 << 32 && v.raw() >= -4));
/// ```
pub fn dolph_chebyshev(w: &mut [Fix], alpha: Fix) {
    const TWO_F: Fix = Fix::from_raw(2i64 << 32);
    let m = w.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let order = m - 1;
    // R = 10^alpha, the Chebyshev norm the construction equates with
    // T_order(beta); alpha beyond ~9.03 saturates R and 2R.
    let r = exp2(alpha.mul(Fix::from_raw(LOG2_10)));
    let acosh_r = if r.raw() <= 46340i64 * (1i64 << 32) {
        log(r.add(sqrt(r.mul(r).sub(Fix::ONE))))
    } else {
        // asymptotic acosh: differs by 1/(4R^2) < half an ulp here
        log(r.mul(TWO_F))
    };
    // beta = cosh(acosh(R)/order): T_order(beta) = R exactly, so the
    // k = 0 spectrum term is exactly 1.
    let beta = cosh(acosh_r.div(Fix::from_i32(order as i32)));
    dft_window(w, Fix::ONE, |k| {
        let x = beta.mul(cos(Fix::from_raw(angle_raw(k, 1, 2 * m))));
        chebyshev_t_raw(order, x).div(r)
    });
}

/// Ultraspherical window (Streit, 1984) with polynomial parameter `mu`
/// and lobe parameter `x0`: the DFT is
/// `W(k) = C^mu_{M-1}(x0*cos(pi*k/M))` and the time-domain window is
/// the same pair-reduced, half-sample-lagged inverse DFT as
/// [`dolph_chebyshev`], peak-normalized. `mu = 0` is exactly the
/// Dolph-Chebyshev family (`x0` playing beta's role) and `mu = 1` the
/// Saramaki window (Kabal) — see [`saramaki`]; the `mu` parameter
/// additionally sets the sidelobe decay rate (negative `mu` gives
/// rising sidelobes). The `mu == 0` case is computed through the
/// Chebyshev recurrence because the Gegenbauer recurrence is singular
/// there.
///
/// NOTE ON PARAMETER RANGES: `x0 > 1` is supported while the
/// recurrence's intermediate products stay within the Q31.32 range —
/// roughly `max_j |(j+mu)*x0*C_j^mu(x0)| < 2^31`, i.e. the growth
/// `(x0+sqrt(x0^2-1))^order` must not outrun `2^31/order/x0` — and
/// the recurrence saturates deterministically beyond. For SHORT
/// lengths the window is only meaningful when the DC term dominates
/// the ripple (the same growth well above 1); Octave's `ultrwin`
/// defaults to the main-lobe-width parameter `beta` and solves for
/// `x0`, while this function takes `x0` directly. The construction
/// was verified against Octave's published `ultrwin(29, 0, 3)`
/// coefficients (agreement to float64 roundoff).
///
/// ```
/// use swmath::{saramaki, ultraspherical, Fix};
/// let mut a = [Fix::ZERO; 17];
/// let mut b = [Fix::ZERO; 17];
/// let x0 = Fix::from_f64(1.05);
/// ultraspherical(&mut a, Fix::from_f64(-0.5), x0);
/// assert_eq!(a[8], Fix::ONE);      // exact unit center
/// assert_eq!(a[0], a[16]);         // bit-exact symmetry
/// saramaki(&mut b, x0);            // mu = 1: the Saramaki window
/// ultraspherical(&mut b, Fix::ONE, x0); // == saramaki by definition
/// ```
pub fn ultraspherical(w: &mut [Fix], mu: Fix, x0: Fix) {
    let m = w.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let order = m - 1;
    let mu0 = mu.raw() == 0;
    let w0 = if mu0 {
        chebyshev_t_raw(order, x0)
    } else {
        gegenbauer_c_raw(order, mu, x0)
    };
    dft_window(w, w0, |k| {
        let x = x0.mul(cos(Fix::from_raw(angle_raw(k, 1, 2 * m))));
        if mu0 {
            chebyshev_t_raw(order, x)
        } else {
            gegenbauer_c_raw(order, mu, x)
        }
    });
}


/// Saramaki window (Tapio Saramäki; also spelled Samarakki): the
/// `mu = 1` member of the Ultraspherical family, i.e.
/// [`ultraspherical`] with `mu = 1` and the free lobe parameter `x0`.
///
/// ```
/// use swmath::{saramaki, Fix};
/// let mut w = [Fix::ZERO; 16];
/// saramaki(&mut w, Fix::from_f64(1.1));
/// assert_eq!(w[7], w[8]);          // the equal central pair
/// assert_eq!(w[0], w[15]);
/// ```
pub fn saramaki(w: &mut [Fix], x0: Fix) {
    ultraspherical(w, Fix::ONE, x0);
}


// ---- M19: hybrid and kernel-variant windows ----------------------------
//
// Bartlett-Hann (the Wikipedia linear blend), Hann-Poisson (the Hann
// times the Poisson exponential), Riesz (the Bochner parabola) and
// Riemann (the powered sinc lobe). House conventions as always: fill
// in place, first-half mirror, N == 0 no-op, N == 1 -> [1.0].

/// Bartlett-Hann (modified Bartlett-Hann) window: the Wikipedia blend
/// `a0 - a1|n/N - 1/2| - a2*cos(2*pi*n/N)` with `a0 = 0.62`,
/// `a1 = 0.48`, `a2 = 0.38` folds, in this library's symmetric
/// `t = (N-1-2i)/(N-1)` convention, to
/// `w = 0.62 - 0.24*t + 0.38*cos(pi*t)` (the cosine term flips sign
/// through the mapping cos(2*pi*n/N) = -cos(pi*t), so the center gets
/// +0.38 and the ends -0.38 — the user-facing "+0.38*cos(2*pi*t)"
/// phrasing has the wrong frequency and would put +0.38 at BOTH ends).
/// The endpoints evaluate to -3 raws (~-7e-10) rather than exactly zero
/// because 0.62 - 0.24 - 0.38 must pass through the Q31.32-quantized
/// decimal constants (0.62 and 0.38 are not dyadic); the center is
/// `a0 + a2 = 1` within 4 raws for the same reason.
///
/// ```
/// use swmath::{bartlett_hann, Fix};
/// let mut w = [Fix::ZERO; 9];
/// bartlett_hann(&mut w);
/// assert_eq!(w[0], w[8]);            // bit-exact symmetry
/// assert!((w[4].raw() - (1i64 << 32)).abs() <= 8);        // center ~ 1
/// assert!(w[0].raw().abs() <= 8);    // endpoints ~ 0
/// ```
pub fn bartlett_hann(w: &mut [Fix]) {
    const A0: Fix = Fix::from_raw(2_662_879_720); // 0.62
    const A1: Fix = Fix::from_raw(1_030_792_151); // 0.24 = 0.48/2
    const A2: Fix = Fix::from_raw(1_632_087_572); // 0.38
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let lin = A0.sub(A1.mul(t));
        let v = lin.add(A2.mul(cos(Fix::from_raw(pi_angle_raw(t.raw())))));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Hann-Poisson window: the Hann window times the Poisson exponential,
/// `w = (1/2)(1 + cos(pi*t)) * exp(-alpha*t)` for the normalized center
/// distance `t` — Wikipedia's `(1/2)(1 - cos(2*pi*n/N)) *
/// e^{-alpha*|N-2n|/N}` under the symmetric mapping. `alpha = 0`
/// degenerates bit-exactly to the plain Hann window; the center tap
/// (odd lengths) is exactly 1.0. Wikipedia: for `alpha >= 2` the
/// Fourier transform has no sidelobes (the same slope-control claim
/// the user's radar/acoustic note rests on).
///
/// ```
/// use swmath::{hann, hann_poisson, Fix};
/// let mut a = [Fix::ZERO; 16];
/// let mut b = [Fix::ZERO; 16];
/// hann_poisson(&mut a, Fix::ZERO);
/// hann(&mut b);
/// assert!(a.iter().zip(b.iter()).all(|(x, y)| x == y)); // alpha = 0: Hann
/// let mut c = [Fix::ZERO; 33];
/// hann_poisson(&mut c, Fix::from_f64(2.0));
/// assert_eq!(c[16], Fix::ONE);      // exact unit center (odd lengths)
/// ```
pub fn hann_poisson(w: &mut [Fix], alpha: Fix) {
    const HALF: Fix = Fix::from_raw(1i64 << 31);
    const HALF_NEG: Fix = Fix::from_raw(-(1i64 << 31));
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        // the Hann factor in the M17 cosine-sum form, bit-exact with
        // hann(): 1/2 - 1/2*cos(2*pi*i/(N-1)) via the single-rounding
        // angle grid (cos(2*pi*i/(N-1)) = -cos(pi*t))
        let h = HALF.add(HALF_NEG.mul(cos(Fix::from_raw(angle_raw(1, i, denom)))));
        let e = exp(Fix::ZERO.sub(alpha.mul(t)));
        let v = h.mul(e);
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Riesz (Bochner / Parzen-Riesz) window: the parabolic spectral kernel
/// `w = 1 - tau^2` sampled with the zeros one half-sample OUTSIDE the
/// window span — `tau = (N-1-2i)/(N+1)` — so the endpoint samples keep
/// the positive shoulder `1 - ((N-1)/(N+1))^2`. This is the endpoint
/// convention that distinguishes it from the Welch window, whose zeros
/// sit exactly AT the end samples (`tau = (N-1-2i)/(N-1)`); note the
/// naming and endpoint convention vary across the literature (some
/// sources fold this window into Welch outright). The center tap (odd
/// lengths) is exactly 1.0.
///
/// ```
/// use swmath::{riesz, welch, Fix};
/// let mut a = [Fix::ZERO; 9];
/// let mut b = [Fix::ZERO; 9];
/// riesz(&mut a);
/// welch(&mut b);
/// assert_eq!(a[4], Fix::ONE);       // exact unit center
/// assert!(a[0].raw() > 0);          // nonzero shoulder, vs Welch's exact 0
/// assert_ne!(a[1], b[1]);           // genuinely distinct shapes
/// ```
pub fn riesz(w: &mut [Fix]) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom + 2));
        let v = Fix::ONE.sub(t.mul(t));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Riemann window: the central sinc lobe raised to a power,
/// `w = sinc(t)^a = (sin(pi*t)/(pi*t))^a` — the `a = 1` case is the
/// Lanczos window up to the exp/log roundtrip (~3 ulps), and `a = 0`
/// is exactly rectangular. The power goes through the explog module
/// (`exp(a*log(s))`), so it is total: `s = 0` at the endpoints (and the
/// rare negative `sinc` residue from the sine rounding) rails the log
/// and the exponential lands at exactly 0 for `a > 0`. Named per the
/// CLM/Snd window collection; `phi = pi*t` as the user described.
///
/// ```
/// use swmath::{lanczos, riemann, Fix};
/// let mut a = [Fix::ZERO; 9];
/// let mut b = [Fix::ZERO; 9];
/// riemann(&mut a, Fix::ONE);
/// lanczos(&mut b);
/// for i in 0..9 {
///     assert!((a[i].raw() - b[i].raw()).abs() <= 8); // a = 1: ~ Lanczos
/// }
/// riemann(&mut a, Fix::ZERO);
/// assert!(a.iter().all(|v| *v == Fix::ONE));        // a = 0: rectangular
/// ```
pub fn riemann(w: &mut [Fix], a: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let pi = Fix::from_raw(PI);
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let s = if t.raw() == 0 {
            Fix::ONE
        } else {
            sin(Fix::from_raw(pi_angle_raw(t.raw()))).div(pi.mul(t))
        };
        let v = exp(a.mul(log(s)));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

// ---- M20: parameterized special windows --------------------------------
//
// Cauchy (Abel / Lorentzian), Planck-taper, Taylor (the n-bar aperture
// taper), the Kaiser-Bessel derived (KBD) MDCT window and the DPSS /
// Slepian window. House conventions as always: fill in place,
// allocation-free, first-half mirror so `w[N-1-n] == w[n]` is bit-exact,
// `N == 0` a no-op and `N == 1` the transparent tap `[1.0]`.

/// Signed 128-by-64 division with the house rounding (round-half-up
/// toward +infinity on the signed quotient), saturating at the `i64`
/// rails. `d == 0` rails by the numerator's sign (the [`Fix::div`]
/// convention).
fn sdiv128_rhu(x: Wide, d: i64) -> i64 {
    if d == 0 {
        if x.0 == 0 && x.1 == 0 {
            return 0;
        }
        return if x.0 < 0 { i64::MIN } else { i64::MAX };
    }
    // the sign folds over BOTH operands (the Fix::div convention: the
    // magnitude is rounded half-up, then the sign is applied)
    let neg = (x.0 < 0) != (d < 0);
    let mag = if x.0 < 0 { wn(0).sub_wide(x) } else { x };
    let d = d.unsigned_abs();
    if (mag.0 as u64) >= d {
        // the quotient does not fit 64 bits: rail deterministically
        return if neg { i64::MIN } else { i64::MAX };
    }
    let (q, r) = udiv128_64(mag.0 as u64, mag.1, d);
    let q2 = q + (((r * 2) >= d) as u64);
    if q2 > i64::MAX as u64 {
        return if neg { i64::MIN } else { i64::MAX };
    }
    if neg {
        // -(q2) for q2 <= 2^63; q2 == 2^63 lands exactly on i64::MIN
        (q2 as i64).wrapping_neg()
    } else {
        q2 as i64
    }
}

/// Round-half-up integer square root of `n`: the 32-step shift-subtract
/// recurrence (shifts, subtracts and compares only) gives the exact
/// floor root with its remainder, and one comparison applies the house
/// rounding (`n - root^2 >= root + 1`).
fn isqrt_rhu(n: u64) -> u64 {
    let mut rem: u64 = 0;
    let mut root: u64 = 0;
    let mut i = 0;
    while i < 32 {
        let shift = 62 - 2 * i;
        rem = (rem << 2) | ((n >> shift) & 3);
        root <<= 1;
        let trial = (root << 1) + 1;
        if rem >= trial {
            rem -= trial;
            root |= 1;
        }
        i += 1;
    }
    if rem > root {
        root += 1;
    }
    root
}

/// Cauchy window (also known as the Abel or Lorentzian window):
/// `w = 1 / (1 + (alpha*t)^2)` for the normalized center distance
/// `t = (N-1-2i)/(N-1)` — the single-parameter rational bell of the
/// window catalogs (Wolfram names the shape the Abel window; the
/// parameter convention here follows the classic `1/(1 + (a(n-m)/m)^2)`
/// form, so the edge samples sit at `1/(1+alpha^2)`). `alpha = 0` is
/// exactly rectangular; a negative `alpha` acts as `|alpha|` because the
/// parameter enters squared. The center tap (odd lengths) is exactly
/// 1.0. Wolfram's continuous `CauchyWindow[x, a] = 1/(1 + 4 a^2 x^2)` on
/// `[-1, 1]` corresponds to half the `alpha` used here.
///
/// ```
/// use swmath::{cauchy, rect, Fix};
/// let mut w = [Fix::ZERO; 9];
/// cauchy(&mut w, Fix::from_f64(3.0));
/// assert_eq!(w[4], Fix::ONE);            // exact unit center
/// assert_eq!(w[0], w[8]);                // bit-exact symmetry
/// // edges are 1/(1+alpha^2) within a couple of ulps
/// assert!((w[0].to_f64() - 0.1).abs() < 1e-8);
/// cauchy(&mut w, Fix::ZERO);
/// assert!(w.iter().all(|v| *v == Fix::ONE)); // alpha = 0: rectangular
/// ```
pub fn cauchy(w: &mut [Fix], alpha: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let a = alpha.abs(); // the parameter enters squared; abs saturates
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let at = a.mul(t);
        let d = Fix::ONE.add(at.mul(at));
        let v = Fix::ONE.div(d);
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Planck-taper window: the `C^oo` bump function of the gravitational-wave
/// literature (Wikipedia's window survey, discrete form), on the house
/// symmetric grid. With `t = (N-1-2i)/(N-1)` the normalized center
/// distance and `u = (1-t)/eps` the taper progress, the window is
/// `w = 1/(1 + exp(1/u - 1/(1-u)))` inside the taper `u in (0, 1)`,
/// exactly 1 on the flat middle (`u >= 1`) and exactly 0 at the two end
/// samples (`u = 0`). `eps` is the fraction of the window half-span
/// covered by one taper and is saturated to `[0, 1]`: `eps <= 0` gives
/// the rectangular window with the two endpoints pinned at zero (the
/// `eps -> 0` limit), `eps >= 1` the full-length taper whose center tap
/// is exactly 1. Wikipedia's discrete `eps*N` equals `(N-1)*eps/2` under
/// this convention, and the sampled windows agree at the same taper
/// boundary. Exponents beyond +-24 pin the value to exactly 0 or 1 (the
/// true taper value is below half an ulp there); the center tap (odd
/// lengths) is exactly 1.0.
///
/// ```
/// use swmath::{planck_taper, Fix};
/// let mut w = [Fix::ZERO; 16];
/// planck_taper(&mut w, Fix::from_f64(0.25));
/// assert_eq!(w[0], Fix::ZERO);           // exact zero endpoints
/// assert_eq!(w[15], Fix::ZERO);
/// assert_eq!(w[7], Fix::ONE);            // exact unit flat top
/// assert_eq!(w[8], Fix::ONE);
/// assert!(w[1].raw() > 0 && w[1].raw() < Fix::ONE.raw());
/// // eps = 1: the full-length taper; the even-length central pair sits
/// // inside the S-curve, and the exact unit center is the odd length's
/// planck_taper(&mut w, Fix::ONE);
/// assert_eq!(w[7], w[8]);
/// assert_eq!(w[0], Fix::ZERO);
/// let mut o = [Fix::ZERO; 33];
/// planck_taper(&mut o, Fix::ONE);
/// assert_eq!(o[16], Fix::ONE);
/// ```
pub fn planck_taper(w: &mut [Fix], eps: Fix) {
    const BOUND: i64 = 24i64 << 32;
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let e = if eps.raw() <= 0 {
        Fix::ZERO
    } else if eps.raw() >= Fix::ONE.raw() {
        Fix::ONE
    } else {
        eps
    };
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let t = Fix::from_raw(ratio_raw((denom - 2 * i) as i64, denom));
        let v = if e.raw() == 0 {
            if t.raw() == Fix::ONE.raw() {
                Fix::ZERO
            } else {
                Fix::ONE
            }
        } else {
            let u = Fix::ONE.sub(t).div(e);
            if u.raw() <= 0 {
                Fix::ZERO
            } else if u.raw() >= Fix::ONE.raw() {
                Fix::ONE
            } else {
                let ex = Fix::ONE.div(u).sub(Fix::ONE.div(Fix::ONE.sub(u)));
                if ex.raw() >= BOUND {
                    Fix::ZERO
                } else if ex.raw() <= -BOUND {
                    Fix::ONE
                } else {
                    Fix::ONE.div(Fix::ONE.add(exp(ex)))
                }
            }
        };
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Taylor n-bar window with `nbar` nearly constant sidelobes and the
/// sidelobe level `sll` dB: the Taylor aperture taper
/// `W(x) = 1 + 2*sum_m F_m*cos(2*pi*m*x)` with the scipy/MATLAB
/// coefficients
///
/// ```text
/// B = 10^(sll/20),  A = arcosh(B)/pi,  sigma^2 = nbar^2/(A^2 + (nbar-1/2)^2)
/// F_m = (-1)^(m+1) * prod_k (1 - m^2/(sigma^2 (A^2+(k-1/2)^2)))
///       / (2 * prod_{k != m} (1 - m^2/k^2)),   m = 1..nbar-1
/// ```
///
/// sampled at the aperture cell centers `x_i = (i - (N-1)/2)/N` — the
/// MATLAB `taylorwin` / scipy `taylor` grid (half a sample inside the
/// aperture edges; NOT this library's usual edge-inclusive cosine-sum
/// grid, whose analog would sample `x` at the aperture endpoints). The
/// window is normalized by the continuous center value
/// `W(0) = 1 + 2*sum F_m` (scipy's `norm=True`), so the center tap (odd
/// lengths) is exactly 1.0 and the even-length central pair sits a hair
/// below 1. `nbar <= 1` yields the rectangular window; `sll <= 0`
/// saturates `A` to zero (outside the intended domain but total), and
/// the `F_m` product chain saturates deterministically when `nbar`
/// pushes it past the Q31.32 range. Degenerate parameters can make
/// `W(0)` vanish or flip sign; the division then rails by its sign and
/// the output stays total.
///
/// ```
/// use swmath::{taylor, Fix};
/// let mut w = [Fix::ZERO; 16];
/// taylor(&mut w, 4, Fix::from_f64(30.0));
/// assert_eq!(w[0], w[15]);               // bit-exact symmetry
/// // the center value normalizes to exactly 1 for odd lengths
/// let mut o = [Fix::ZERO; 17];
/// taylor(&mut o, 4, Fix::from_f64(30.0));
/// assert_eq!(o[8], Fix::ONE);
/// // nbar <= 1 is exactly rectangular
/// taylor(&mut w, 1, Fix::from_f64(30.0));
/// assert!(w.iter().all(|v| *v == Fix::ONE));
/// ```
pub fn taylor(w: &mut [Fix], nbar: usize, sll: Fix) {
    const HALF: Fix = Fix::from_raw(1i64 << 31);
    const TWO: Fix = Fix::from_raw(2i64 << 32);
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    // B = 10^(sll/20), A = arcosh(B)/pi (clamped to 0 for B <= 1),
    // sigma^2 = nbar^2 / (A^2 + (nbar - 1/2)^2) -- all on the Fix grid.
    let b = exp2(sll.mul(Fix::from_raw(LOG2_10)).div(Fix::from_i32(20)));
    let a = if b.raw() <= Fix::ONE.raw() {
        Fix::ZERO
    } else if b.raw() <= 46340i64 * (1i64 << 32) {
        // arcosh(B) = log(B + sqrt(B^2 - 1)); B^2 fits the grid here
        log(b.add(sqrt(b.mul(b).sub(Fix::ONE))))
    } else {
        // the asymptotic arcosh: log(2B), differs by < 1/(4B^2) < half an ulp
        log(b.mul(TWO))
    };
    let a = a.div(Fix::from_raw(PI));
    let nb = Fix::from_i64_saturating(nbar as i64);
    let nbm = nb.sub(HALF);
    let s2 = nb.mul(nb).div(a.mul(a).add(nbm.mul(nbm)));
    // F_m for m = 1..nbar-1 (scipy's coefficients, signs folded)
    let mut f: [Fix; 64] = [Fix::ZERO; 64];
    // nbar is capped at 65 nearly-constant sidelobes (64 F terms)
    let m_max = if nbar == 0 { 0 } else { (nbar - 1).min(64) };
    for m in 1..=m_max {
        let m2 = Fix::from_i64_saturating((m * m) as i64);
        let mut numer = Fix::ONE;
        let mut k = 1;
        while k < nbar {
            let kh = Fix::from_i64_saturating(k as i64).sub(HALF);
            let sc = s2.mul(a.mul(a).add(kh.mul(kh)));
            numer = numer.mul(Fix::ONE.sub(m2.div(sc)));
            k += 1;
        }
        if m % 2 == 0 {
            numer = numer.neg();
        }
        let mut den = Fix::ONE;
        let mut k = 1;
        while k < nbar {
            if k != m {
                let k2 = Fix::from_i64_saturating((k * k) as i64);
                den = den.mul(Fix::ONE.sub(m2.div(k2)));
            }
            k += 1;
        }
        den = den.mul(TWO);
        f[m - 1] = numer.div(den);
    }
    // the norm constant W(0) = 1 + 2*sum(F_m)
    let mut w0 = Fix::ONE;
    for m in 1..=m_max {
        w0 = w0.add(TWO.mul(f[m - 1]));
    }
    let denom = n - 1;
    let half = (n + 1) / 2;
    for i in 0..half {
        let mut acc = Fix::ONE;
        for m in 1..=m_max {
            // the cell-center grid angle: 2*pi*m*(N-1-2i)/(2N)
            let ang = Fix::from_raw(angle_raw(m, denom - 2 * i, 2 * n));
            acc = acc.add(TWO.mul(f[m - 1]).mul(cos(ang)));
        }
        let v = acc.div(w0);
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

/// Kaiser-Bessel-derived (KBD) window with the Kaiser shape parameter
/// `beta`: the MDCT window constructed from the Kaiser window of length
/// `M+1` (`M = N/2`), normalized cumulative sums and a square root
/// (Wikipedia's KBD definition; identical to the AAC / ffmpeg `ff_kbd_
/// window_init(alpha, n)` construction with `alpha = beta/pi`).
///
/// ```text
/// k[i] = I0(beta*sqrt(1 - t_i^2))/I0(beta),  t_i = 2i/M - 1,  i = 0..M
/// S[i] = sum_{k<=i} k[k]
/// w[i] = sqrt(S[i]/S[M]),  i = 0..ceil(N/2)-1,   w[N-1-i] = w[i]
/// ```
///
/// The construction satisfies the Princen-Bradley MDCT condition
/// exactly in real arithmetic: for even N the stored window of length N
/// obeys `w[i]^2 + w[i+N/2]^2 = 1` for every `i < N/2` (in MDCT
/// notation, where the full transform window spans two blocks, this is
/// `w[n]^2 + w[n+N]^2 = 1` over a window of length 2N — the two
/// statements are the same condition under the two length conventions).
/// Here the identity holds at the integer level (`S[i] + S[M-1-i] ==
/// S[M]` exactly, because the Kaiser grid is symmetric in `t^2`), and
/// after the square roots the squares of the fixed-point values sum to 1
/// within a few ulps. The near-edge ratios sit at only a few Q31.32
/// raws, so the square root is taken from the Q30.62-scaled ratio
/// (`S[i]*2^62/S[M]`, exact wide division, then one integer square
/// root) — the KBD edge shape then matches ffmpeg's float table to the
/// float32 storage rounding. Unlike the other windows here the KBD
/// keeps its cumulative-sum normalization: the even-length central pair
/// is `sqrt(S[M-1]/S[M]) < 1` by design (the odd-length center tap is
/// exactly 1.0), and `beta = 0` yields the linear-ramp square root
/// `sqrt((i+1)/(M+1))`, which satisfies the same condition. A negative
/// `beta` acts as `|beta|` (the Bessel `I0` is even); `beta` beyond
/// ~23.9 saturates the Bessel series deterministically. The fixed
/// workspace of this construction supports every length; the KBD window
/// is the one used by AAC (alpha 4 long, 6 short).
///
/// ```
/// use swmath::{kbd, Fix};
/// let mut w = [Fix::ZERO; 16];
/// kbd(&mut w, Fix::from_f64(12.5664)); // alpha = 4: the AAC long window
/// assert_eq!(w[0], w[15]);             // bit-exact symmetry
/// // Princen-Bradley: w[i]^2 + w[i+N/2]^2 = 1 within a few ulps
/// for i in 0..8 {
///     let sum = w[i].mul(w[i]).add(w[i + 8].mul(w[i + 8]));
///     assert!((sum.raw() - (1i64 << 32)).abs() <= 4, "PB at {}", i);
/// }
/// ```
pub fn kbd(w: &mut [Fix], beta: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    let b = beta.abs(); // I0 is even; Fix::abs saturates
    let m = n / 2;
    let i0den = bessel_i0_raw(b.raw());
    // The normalized Kaiser grid values and their cumulative sums, the
    // sums stashed in the caller's buffer as raw words (m + 1 <= n
    // slots) while the total accumulates.
    let mut s: i64 = 0;
    let mut i = 0;
    while i <= m {
        let t = Fix::from_raw(ratio_raw((2 * i) as i64, m).wrapping_sub(1i64 << 32));
        let om = Fix::ONE.sub(t.mul(t));
        let arg = b.mul(sqrt(om));
        let kn = Fix::from_raw(bessel_i0_raw(arg.raw())).div(Fix::from_raw(i0den));
        s = s.saturating_add(kn.raw());
        w[i] = Fix::from_raw(s);
        i += 1;
    }
    let total = s;
    // The stored half: w = sqrt(S[i]/S[M]) from the Q30.62 ratio.
    let half = (n + 1) / 2;
    i = 0;
    while i < half {
        let si = w[i].raw();
        let v = if total <= 0 {
            Fix::ZERO
        } else if si >= total {
            // the exact-1 ratio (the odd-length center tap)
            Fix::ONE
        } else {
            // r62 = round(S[i]*2^62 / S[M]): exact 128-bit wide division
            let p = mul_wide(si, 1i64 << 62);
            let (q, r) = udiv128_64(p.0 as u64, p.1, total as u64);
            let r62 = q + (((r * 2) >= total as u64) as u64);
            // w = sqrt(r): the exact integer sqrt of 4*r62 (< 2^64)
            Fix::from_raw(isqrt_rhu(4 * r62) as i64)
        };
        w[i] = v;
        i += 1;
    }
    // mirror into the second half (covers the even-length central pair)
    i = 0;
    while i < half {
        w[n - 1 - i] = w[i];
        i += 1;
    }
}

/// The DPSS / Slepian window: the zeroth discrete prolate spheroidal
/// sequence of length N for the time-halfbandwidth product `nw`
/// (scipy's `NW` parameter; the main lobe ends at bin `nw`), peak
/// normalized. The sequence maximizes the energy concentration in the
/// band `[-W, W]` with `W = nw/N` and is the top eigenvector of the
/// Percival-Walden symmetric tridiagonal matrix
///
/// ```text
/// d[i] = ((N-1-2i)/2)^2 * cos(2*pi*W),   e[k] = k(N-k)/2
/// ```
///
/// computed here with a fixed-point eigensolver: the matrix entries are
/// scaled to `|entries| <= 2^31` raw (one house-rounded shift, the same
/// eigenvectors), the top eigenvalue is bisected with the exact
/// sign-ratio Sturm count (~34 passes over the matrix), and the
/// eigenvector comes from three inverse iterations at the bisected
/// shift with the classic pivot repair (`p == 0 -> +1`) and the exact
/// 128-bit substitution numerators. The eigenvector is then
/// sign-fixed to a positive mean (the DPSS convention), mirrored and
/// peak-normalized, so `w[N-1-i] == w[i]` bit-exactly and the center
/// tap (odd lengths; the central pair, even lengths) is exactly 1.0.
///
/// ACCURACY: the Q31.32 pivot rounding leaves the iteration at the
/// fixed point of a diagonally perturbed factorization; against the
/// top eigenvector of the represented (scaled integer) matrix the
/// audited deviation is <= 1.5e-6 for `nw >= 1` and <= 4.1e-6 at the
/// `nw -> 0` corner, where the sequence degenerates toward the
/// rectangular window and the top eigenvalues cluster. `nw = 0` gives
/// the rectangular window exactly (the W -> 0 limit); a negative `nw`
/// acts as `|nw|` (the matrix depends on `cos(2*pi*W)`); `nw` is not
/// required below `N/2` — beyond the concentration regime the
/// construction stays total, symmetric and peak-normalized but is no
/// longer a concentrated Slepian sequence. Lengths above 4096 exceed
/// the solver's fixed workspace and deterministically fall back to the
/// Kaiser surrogate `kaiser(w, pi*nw)` (the classical DPSS
/// approximation, supported through the same beta range).
///
/// ```
/// use swmath::{dpss, Fix};
/// let mut w = [Fix::ZERO; 64];
/// dpss(&mut w, Fix::from_f64(4.0));
/// assert_eq!(w[0], w[63]);               // bit-exact symmetry
/// assert_eq!(w[31], w[32]);              // the equal central pair
/// // the DPSS decays monotonically from the center to the edges
/// assert!(w[0].raw() < w[16].raw() && w[16].raw() < w[31].raw());
/// // nw = 0 is exactly the rectangular window
/// dpss(&mut w, Fix::ZERO);
/// assert!(w.iter().all(|v| *v == Fix::ONE));
/// ```
pub fn dpss(w: &mut [Fix], nw: Fix) {
    let n = w.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        w[0] = Fix::ONE;
        return;
    }
    if n > 4096 {
        // beyond the fixed workspace: the Kaiser surrogate, the
        // classical DPSS approximation (beta = pi*nw)
        let beta = Fix::from_raw(mul_wide(PI, nw.abs().raw()).rnd_shr(32).low_i64());
        kaiser(w, beta);
        return;
    }
    let a = nw.abs();
    let wq = a.div(Fix::from_i64_saturating(n as i64));
    let ang = Fix::from_raw(mul_wide(TWO_PI, wq.raw()).rnd_shr(32).low_i64());
    let c = cos(ang);
    // The tridiagonal prolate matrix, scaled to |entries| <= 2^31 raw so
    // that e^2 <= 2^62 fits the signed i64 pivot arithmetic. The Gershgorin
    // bounds come from the same on-the-fly entries (nothing is stored).
    let mut gersh_hi: i64 = 0;
    let mut gersh_lo: i64 = 0;
    {
        let mut i = 0;
        while i < n {
            let d = prolate_d(n, c.raw(), i, 0);
            let elo = if i > 0 { prolate_e(n, i, 0) } else { 0 };
            let ehi = if i < n - 1 { prolate_e(n, i + 1, 0) } else { 0 };
            let hi_row = d.abs().saturating_add(elo).saturating_add(ehi);
            if hi_row > gersh_hi {
                gersh_hi = hi_row;
            }
            let lo_row = d - elo - ehi;
            if i == 0 || lo_row < gersh_lo {
                gersh_lo = lo_row;
            }
            i += 1;
        }
    }
    // the scale shift: entries <= 2^31 raw so that e^2 <= 2^62
    let bits: u32 = 64 - gersh_hi.leading_zeros();
    let shift: u32 = bits.saturating_sub(31);
    // Exact sign-ratio Sturm count: the number of eigenvalues < lam equals
    // the number of negative ratios q_i = p_i/p_{i-1} (Wilkinson's sign
    // changes of the Sturm sequence). Every ratio stays inside i64:
    // |e^2/q| <= 2^62 because |q| >= 1 after the zero-pivot rule.
    let negcount = |lam: i64, shift: u32| -> usize {
        let mut q = prolate_d(n, c.raw(), 0, shift) - lam;
        let mut cnt = (q < 0) as usize;
        let mut i = 1;
        while i < n {
            let e2 = {
                let e = prolate_e(n, i, shift);
                e * e
            };
            let qq = q.unsigned_abs().max(1);
            // t = round_half_up(e2/qq) in u64 arithmetic
            let t = ((e2 as u64) * 2 + qq) / (qq * 2);
            q = prolate_d(n, c.raw(), i, shift) - lam - if q >= 0 { t as i64 } else { -(t as i64) };
            if q < 0 {
                cnt += 1;
            }
            i += 1;
        }
        cnt
    };
    // hi starts one raw above the Gershgorin bound so the invariant
    // negcount(hi) == n holds even when lambda_0 sits exactly on the bound
    // (the W = 0 row-sum case).
    let mut lo: i64 = gersh_lo;
    let mut hi: i64 = gersh_hi.saturating_add(1);
    debug_assert_eq!(negcount(hi, shift), n);
    let mut guard = 0;
    while hi - lo > 1 && guard < 128 {
        let mid = (lo + hi) >> 1;
        if negcount(mid, shift) == n {
            hi = mid;
        } else {
            lo = mid;
        }
        guard += 1;
    }
    let mu = hi;
    // Three inverse iterations with pivot repair and the exact 128-bit
    // substitution numerators. The RHS is peak-normalized to 2^23 so the
    // solution stays inside the i64 range (the amplification is bounded by
    // the shift's isolation distance). The forward substitution z lives in
    // the caller's buffer; the pivot sequence needs its own storage.
    let mut piv = [0i64; 4096];
    for v_slot in w[..n].iter_mut() {
        *v_slot = Fix::from_raw(1i64 << 23);
    }
    let mut pass = 0;
    while pass < 3 {
        // RHS peak-normalize to 2^23
        let mut peak: u64 = 0;
        for v_slot in w[..n].iter() {
            let m = v_slot.raw().unsigned_abs();
            if m > peak {
                peak = m;
            }
        }
        if peak != (1u64 << 23) && peak != 0 {
            for v_slot in w[..n].iter_mut() {
                let x = v_slot.raw();
                let scaled = sdiv128_rhu(mul_wide(x, 1i64 << 23), peak as i64);
                *v_slot = Fix::from_raw(scaled);
            }
        }
        // forward: pivots and the D-folded substitution z_i =
        // (v_i*2^32 - e_{i-1}*z_{i-1}) / p_i
        let mut p = prolate_d(n, c.raw(), 0, shift) - mu;
        if p == 0 {
            p = 1;
        }
        piv[0] = p;
        let z0 = sdiv128_rhu(mul_wide(w[0].raw(), 1i64 << 32), p);
        w[0] = Fix::from_raw(z0);
        let mut i = 1;
        while i < n {
            let pp = piv[i - 1];
            let e = prolate_e(n, i, shift);
            let t = half_up_div((e * e) as u64, pp.unsigned_abs());
            let p = prolate_d(n, c.raw(), i, shift) - mu - if pp >= 0 { t } else { -t };
            let p = if p == 0 { 1 } else { p };
            piv[i] = p;
            let num = mul_wide(w[i].raw(), 1i64 << 32).sub_wide(mul_wide(e, w[i - 1].raw()));
            let zi = sdiv128_rhu(num, p);
            w[i] = Fix::from_raw(zi);
            i += 1;
        }
        // backward: x_{N-1} = z_{N-1} (the D-folded forward output), then
        // x_i = (z_i*p_i - e_i*x_{i+1}) / p_i carried in place over z
        let mut i = n - 2;
        loop {
            let e = prolate_e(n, i + 1, shift);
            let num = mul_wide(w[i].raw(), piv[i]).sub_wide(mul_wide(e, w[i + 1].raw()));
            w[i] = Fix::from_raw(sdiv128_rhu(num, piv[i]));
            if i == 0 {
                break;
            }
            i -= 1;
        }
        pass += 1;
    }
    // sign fix (positive mean, the DPSS convention), mirror, peak-normalize
    let mut sum = wn(0);
    for v_slot in w[..n].iter() {
        sum = sum.add_wide(wn(v_slot.raw()));
    }
    if sum.0 < 0 {
        for v_slot in w[..n].iter_mut() {
            *v_slot = v_slot.neg();
        }
    }
    for i in 0..(n + 1) / 2 {
        w[n - 1 - i] = w[i];
    }
    let mut best: u64 = 0;
    let mut bi = 0;
    for (i, v_slot) in w[..n].iter().enumerate() {
        let m = v_slot.raw().unsigned_abs();
        if m > best {
            best = m;
            bi = i;
        }
    }
    if best == 0 {
        return;
    }
    let den = w[bi];
    for v_slot in w[..n].iter_mut() {
        *v_slot = v_slot.div(den);
    }
}

/// The scaled diagonal entry `d[i] = ((N-1-2i)/2)^2 * cos(2*pi*W)` of the
/// prolate matrix: the exact `((N-1-2i)^2 << 30) * c` product with one
/// house rounding, then the scale shift. The index is folded to the
/// absolute center distance first (the parabola is symmetric about the
/// center sample).
fn prolate_d(n: usize, c: i64, i: usize, shift: u32) -> i64 {
    let k = (2 * i).abs_diff(n - 1);
    let d = mul_wide(((k * k) << 30) as i64, c).rnd_shr(32).low_i64();
    if shift == 0 {
        d
    } else {
        rnd64(d, shift)
    }
}

/// The scaled off-diagonal entry between rows k-1 and k:
/// `e[k] = k(N-k)/2` (the exact `k(N-k) << 31` word), then the shift.
fn prolate_e(n: usize, k: usize, shift: u32) -> i64 {
    let e = ((k * (n - k)) << 31) as i64;
    if shift == 0 {
        e
    } else {
        rnd64(e, shift)
    }
}

/// Round-half-up `num / den` for `num: u64`, `den: u64 > 0`, saturated.
fn half_up_div(num: u64, den: u64) -> i64 {
    let q = num / den;
    let r = num % den;
    let q = q + ((r * 2 >= den) as u64);
    if q > i64::MAX as u64 {
        i64::MAX
    } else {
        q as i64
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bartlett, blackman, blackman_exact, blackman_harris4, blackman_nuttall, bohman,
        bartlett_hann, cauchy, dolph_chebyshev, dpss, exponential, flattop, gaussian, hamming,
        hann, hann_poisson, kaiser, kbd, lanczos, nuttall, parzen, planck_taper, rect, riesz,
        riemann, saramaki, taylor, tukey, ultraspherical, welch,
    };
    use crate::consts::LOG2_10;
    use crate::explog::{exp2, log};
    use crate::hyperbolic::cosh;
    use crate::sqrt::sqrt;
    use crate::fix::Fix;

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
    }

    type Wins = [[Fix; 64]; 9];
    type Gens = [&'static dyn Fn(&mut [Fix]); 9];
    type Gens5 = [&'static dyn Fn(&mut [Fix]); 5];
    type M18Gens = [&'static dyn Fn(&mut [Fix]); 7];

    fn fill_all(len: usize) -> Wins {
        // all nine windows of the requested length (<= 64)
        assert!((1..=64).contains(&len));
        let mut out: Wins = [[Fix::ZERO; 64]; 9];
        let gens: Gens = [
            &|w: &mut [Fix]| rect(w),
            &|w: &mut [Fix]| hann(w),
            &|w: &mut [Fix]| hamming(w),
            &|w: &mut [Fix]| blackman(w),
            &|w: &mut [Fix]| blackman_exact(w),
            &|w: &mut [Fix]| blackman_harris4(w),
            &|w: &mut [Fix]| nuttall(w),
            &|w: &mut [Fix]| blackman_nuttall(w),
            &|w: &mut [Fix]| flattop(w),
        ];
        for (g, slot) in gens.iter().zip(out.iter_mut()) {
            *slot = [Fix::ZERO; 64];
            g(&mut slot[..len]);
        }
        out
    }

    #[test]
    fn rect_is_exact_ones() {
        let mut w = [Fix::ZERO; 5];
        rect(&mut w);
        for v in w.iter() {
            assert_eq!(v.raw(), 1i64 << 32);
        }
    }

    #[test]
    fn length_conventions() {
        // N == 1 -> [1.0] for every member; N == 0 -> untouched
        for f in [
            &rect as &dyn Fn(&mut [Fix]),
            &hann,
            &hamming,
            &blackman,
            &blackman_exact,
            &blackman_harris4,
            &nuttall,
            &blackman_nuttall,
            &flattop,
        ] {
            let mut w = [Fix::from_i32(7)];
            f(&mut w);
            assert_eq!(w[0], Fix::ONE, "N=1 must be the transparent tap");
            let mut w = [Fix::from_i32(9), Fix::from_i32(9)];
            f(&mut w[..0]);
            assert_eq!(w[0], Fix::from_i32(9));
            assert_eq!(w[1], Fix::from_i32(9));
        }
    }

    #[test]
    fn symmetry_is_bit_exact() {
        for len in [2usize, 3, 4, 5, 8, 9, 33, 64] {
            for w in fill_all(len) {
                let s = &w[..len];
                for i in 0..len / 2 {
                    assert_eq!(s[i], s[len - 1 - i], "symmetry at len {} i {}", len, i);
                }
            }
        }
    }

    #[test]
    fn endpoints_match_the_coefficient_sums() {
        // w[0] = sum a_k exactly (cos(0) == 1 and the k=0 product is
        // exact), so each window's endpoint is the raw coefficient sum
        let checks: [(usize, usize, i64); 9] = [
            (0, 0, 1i64 << 32),                         // rect
            (1, 0, 2_147_483_648 - 2_147_483_648),      // hann: 0
            (2, 0, 2_319_282_340 - 1_975_684_956),      // hamming: 0.08
            (3, 0, 1_803_886_264 - 2_147_483_648 + 343_597_384), // blackman: 0
            (
                4,
                0,
                1_832_190_099 - 2_132_708_961 + 330_063_942, // exact blackman
            ),
            (
                5,
                0,
                1_540_819_517 - 2_097_189_581 + 606_792_980 - 50_165_218,
            ),
            (
                6,
                0,
                1_528_011_925 - 2_093_349_880 + 619_471_723 - 54_133_768, // nuttall: 0
            ),
            (
                7,
                0,
                1_561_572_370 - 2_101_001_364 + 586_690_385 - 45_703_176,
            ),
            (
                8,
                0,
                925_904_540 - 1_789_419_011 + 1_190_836_196 - 358_968_844 + 29_838_718,
            ),
        ];
        for (gen, _, want) in checks {
            let w = fill_all(16)[gen];
            assert_eq!(w[0].raw(), want, "endpoint of window {}", gen);
            assert_eq!(w[15].raw(), want, "mirrored endpoint of {}", gen);
        }
    }

    #[test]
    fn hann_length4_known_values() {
        // the textbook Hann(4): [0, 0.75, 0.75, 0], interior <= 1 ulp off
        let mut w = [Fix::ZERO; 4];
        hann(&mut w);
        assert_eq!(w[0], Fix::ZERO);
        assert_eq!(w[3], Fix::ZERO);
        assert!((w[1].raw() - 3 * (1i64 << 32) / 4).abs() <= 2);
        assert_eq!(w[1], w[2]);
    }

    #[test]
    fn family_stays_in_range() {
        // every value in [-0.1, 1.0 + a few ulps]: only flat-top dips
        // below zero (negative lobe ~-0.07 at N = 64, deepening toward
        // the ~-0.072 continuous minimum as N grows), and the peak
        // stays at the unit level. NOTE the flat-top's tabulated
        // coefficients sum to 1.000000003, so its center tap (odd
        // lengths) is 2^32 + 13 raws BY DESIGN.
        let lo: i64 = -(1i64 << 32) / 10; // -0.1
        for len in [3usize, 8, 9, 64] {
            for w in fill_all(len) {
                for v in w[..len].iter() {
                    assert!(v.raw() <= (1i64 << 32) + 32, "peak above 1.0+32 raws");
                    assert!(v.raw() >= lo, "value below -0.016");
                }
            }
        }
        // and the flat-top center really is that 1.000000003 peak
        let mut w9 = [Fix::ZERO; 9];
        flattop(&mut w9);
        assert_eq!(w9[4].raw(), (1i64 << 32) + 13);
    }

    #[test]
    fn flattop_is_partially_negative() {
        // documented property: the flat-top window dips below zero
        let mut w = [Fix::ZERO; 64];
        flattop(&mut w);
        assert!(w[..64].iter().any(|v| v.raw() < 0));
        // ...while its center stays near the unit peak
        assert!(w[31].raw() > (9i64 * (1i64 << 32)) / 10);
    }

    #[test]
    fn generic_matches_hann_bit_exact() {
        // hann's constants are exactly [+1, -1] on the Q31.32 grid
        for len in [2usize, 3, 8, 33] {
            let mut a = [Fix::ZERO; 64];
            let mut b = [Fix::ZERO; 64];
            crate::window::cosine_sum(
                &mut a[..len],
                &[Fix::from_raw(1i64 << 31), Fix::from_raw(-(1i64 << 31))],
            );
            hann(&mut b[..len]);
            assert_eq!(&a[..len], &b[..len], "cosine_sum vs hann at {}", len);
        }
    }

    #[test]
    fn coefficient_order_accumulation_is_stable() {
        // a random 5-term set must still mirror and stay in range
        let mut g = Lcg::new(0xEC);
        let mut a = [Fix::ZERO; 5];
        for slot in a.iter_mut() {
            let m = ((g.next_u64() >> 40) as i64) - 512; // [-512, 512] / 1024
            *slot = Fix::from_raw(m * (1i64 << 22));
        }
        for len in [3usize, 8, 64] {
            let mut w = [Fix::ZERO; 64];
            crate::window::cosine_sum(&mut w[..len], &a);
            for i in 0..len {
                assert_eq!(w[i], w[len - 1 - i]);
            }
        }
    }

    type Shapes = [[Fix; 64]; 5];

    fn fill_shapes(len: usize) -> Shapes {
        assert!((1..=64).contains(&len));
        let mut out: Shapes = [[Fix::ZERO; 64]; 5];
        let gens: Gens5 = [
            &|w: &mut [Fix]| bartlett(w),
            &|w: &mut [Fix]| welch(w),
            &|w: &mut [Fix]| parzen(w),
            &|w: &mut [Fix]| tukey(w, Fix::from_f64(0.5)),
            &|w: &mut [Fix]| bohman(w),
        ];
        for (g, slot) in gens.iter().zip(out.iter_mut()) {
            *slot = [Fix::ZERO; 64];
            g(&mut slot[..len]);
        }
        out
    }

    #[test]
    fn shapes_length_conventions_and_symmetry() {
        for f in [
            &bartlett as &dyn Fn(&mut [Fix]),
            &welch,
            &parzen,
            &|w: &mut [Fix]| tukey(w, Fix::from_f64(0.5)),
            &bohman,
        ] {
            let mut w = [Fix::from_i32(7)];
            f(&mut w);
            assert_eq!(w[0], Fix::ONE, "N=1 must be the transparent tap");
            let mut w = [Fix::from_i32(9), Fix::from_i32(9)];
            f(&mut w[..0]);
            assert_eq!(w[0], Fix::from_i32(9));
        }
        for len in [2usize, 3, 4, 5, 8, 9, 33, 64] {
            for w in fill_shapes(len) {
                let s = &w[..len];
                for i in 0..len / 2 {
                    assert_eq!(s[i], s[len - 1 - i], "symmetry len {} i {}", len, i);
                }
            }
        }
    }

    #[test]
    fn shapes_endpoints_and_centers() {
        for len in [2usize, 5, 8, 33, 64] {
            for (gi, w) in fill_shapes(len).iter().enumerate() {
                if gi < 3 {
                    // bartlett, welch, parzen: exact zero endpoints
                    assert_eq!(w[0].raw(), 0, "window {} len {}", gi, len);
                } else {
                    // tukey/bohman endpoints are ~0 within trig rounding
                    assert!(w[0].raw().abs() <= 2, "window {} len {}", gi, len);
                }
            }
        }
        // odd lengths: the center tap is exactly 1.0 for all five
        for len in [5usize, 9, 33] {
            for (gi, w) in fill_shapes(len).iter().enumerate() {
                assert_eq!(w[len / 2].raw(), 1i64 << 32, "center of {} len {}", gi, len);
            }
        }
    }

    #[test]
    fn parzen_inner_branch_at_half() {
        // n = 9: t = (8-4)/8 = 1/2 exactly -> inner branch -> 0.25
        let mut w = [Fix::ZERO; 9];
        parzen(&mut w);
        assert!((w[2].raw() - (1i64 << 30)).abs() <= 2);
        assert_eq!(w[6], w[2]);
    }

    #[test]
    fn tukey_alpha_limits() {
        let mut a = [Fix::ZERO; 16];
        let mut b = [Fix::ZERO; 16];
        tukey(&mut a, Fix::ZERO);
        assert!(a.iter().all(|v| *v == Fix::ONE), "alpha=0 must be rect");
        tukey(&mut a, Fix::from_f64(-1.0));
        assert!(a.iter().all(|v| *v == Fix::ONE));
        tukey(&mut a, Fix::from_f64(2.5));
        hann(&mut b);
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x.raw() - y.raw()).abs() <= 4, "alpha>=1 must be hann-form");
        }
        // alpha = 0.5 on N = 16: the flat middle samples are exactly 1
        tukey(&mut a, Fix::from_f64(0.5));
        for (i, x) in a.iter().enumerate().skip(5).take(6) {
            assert_eq!(x.raw(), 1i64 << 32, "flat region sample {}", i);
        }
    }

    #[test]
    fn shapes_rise_then_fall() {
        // the first half is non-decreasing for bartlett and welch
        for len in [8usize, 64] {
            for w in fill_shapes(len).iter().take(2) {
                let s = &w[..len];
                for i in 1..(len + 1) / 2 {
                    assert!(s[i].raw() >= s[i - 1].raw(), "monotone {} i {}", len, i);
                }
            }
        }
        // a long bartlett directly (beyond the 64-slot helper)
        let mut w = [Fix::ZERO; 257];
        bartlett(&mut w);
        for i in 1..129 {
            assert!(w[i].raw() >= w[i - 1].raw(), "long bartlett i {}", i);
            assert_eq!(w[i], w[256 - i], "long bartlett mirror i {}", i);
        }
        assert_eq!(w[128], Fix::ONE);
    }

    #[test]
    fn shapes_stay_in_range() {
        for len in [3usize, 8, 9, 64] {
            for w in fill_shapes(len) {
                for v in w[..len].iter() {
                    assert!(v.raw() >= -4, "negative lobe in shape window");
                    assert!(v.raw() <= (1i64 << 32) + 2, "peak above 1.0");
                }
            }
        }
    }


    #[test]
    fn tukey_alpha_sweep_deterministic() {
        // a small deterministic alpha sweep for the mirror + bounds
        for k in 0..5u32 {
            let alpha = Fix::from_raw(((k as i64) + 1) * (1i64 << 32) / 6);
            let mut w = [Fix::ZERO; 33];
            tukey(&mut w, alpha);
            for i in 0..33 {
                assert_eq!(w[i], w[32 - i]);
                assert!(w[i].raw() >= -4 && w[i].raw() <= (1i64 << 32) + 2);
            }
            assert_eq!(w[16].raw(), 1i64 << 32);
        }
    }
    type M18 = [[Fix; 64]; 7];
    type M19Gens = [&'static dyn Fn(&mut [Fix]); 6];
    type M20Gens = [&'static dyn Fn(&mut [Fix]); 7];

    fn fill_m18(len: usize) -> M18 {
        assert!((1..=64).contains(&len));
        let mut out: M18 = [[Fix::ZERO; 64]; 7];
        let gens: M18Gens = [
            &|s: &mut [Fix]| kaiser(s, Fix::from_f64(9.0)),
            &|s: &mut [Fix]| gaussian(s, Fix::from_f64(0.5)),
            &|s: &mut [Fix]| exponential(s, Fix::from_f64(3.0)),
            &|s: &mut [Fix]| lanczos(s),
            &|s: &mut [Fix]| dolph_chebyshev(s, Fix::from_f64(5.0)),
            &|s: &mut [Fix]| ultraspherical(s, Fix::from_f64(-0.5), Fix::from_f64(1.05)),
            &|s: &mut [Fix]| saramaki(s, Fix::from_f64(1.03)),
        ];
        for (g, slot) in gens.iter().zip(out.iter_mut()) {
            *slot = [Fix::ZERO; 64];
            g(&mut slot[..len]);
        }
        out
    }

    #[test]
    fn m18_length_conventions_and_symmetry() {
        let fns: M18Gens = [
            &|s: &mut [Fix]| kaiser(s, Fix::from_f64(9.0)),
            &|s: &mut [Fix]| gaussian(s, Fix::from_f64(0.5)),
            &|s: &mut [Fix]| exponential(s, Fix::from_f64(3.0)),
            &|s: &mut [Fix]| lanczos(s),
            &|s: &mut [Fix]| dolph_chebyshev(s, Fix::from_f64(5.0)),
            &|s: &mut [Fix]| ultraspherical(s, Fix::from_f64(-0.5), Fix::from_f64(1.05)),
            &|s: &mut [Fix]| saramaki(s, Fix::from_f64(1.03)),
        ];
        for f in fns {
            let mut w = [Fix::from_i32(7)];
            f(&mut w);
            assert_eq!(w[0], Fix::ONE, "N=1 must be the transparent tap");
            let mut w = [Fix::from_i32(9), Fix::from_i32(9)];
            f(&mut w[..0]);
            assert_eq!(w[0], Fix::from_i32(9), "N=0 must not touch the slice");
        }
        for len in [2usize, 3, 4, 5, 8, 9, 16, 33, 64] {
            for w in fill_m18(len) {
                let s = &w[..len];
                for i in 0..len / 2 {
                    assert_eq!(s[i], s[len - 1 - i], "symmetry len {} i {}", len, i);
                }
            }
        }
    }

    #[test]
    fn m18_centers_and_ranges() {
        // odd lengths: the center tap is exactly 1.0 wherever the peak
        // sits at the center (all seven here except the degenerate
        // short-length ultraspherical point)
        for len in [5usize, 9, 33] {
            for (gi, w) in fill_m18(len).iter().enumerate() {
                if gi == 5 && len < 17 {
                    continue;
                }
                assert_eq!(w[len / 2].raw(), 1i64 << 32, "center of {} len {}", gi, len);
            }
        }
        // ranges: kaiser/gaussian/exponential/lanczos/dolph/saramaki are
        // proper windows at every length here; the ultraspherical point
        // (mu=-0.5, x0=1.05) only becomes one (DC term dominant) from
        // ~17 taps up — degenerate short-length shapes are still total,
        // symmetric and center-normalized, just not range-checked.
        for len in [2usize, 5, 9, 16, 33, 64] {
            for (gi, w) in fill_m18(len).iter().enumerate() {
                if gi == 5 && len < 17 {
                    continue;
                }
                for v in w[..len].iter() {
                    assert!(v.raw() <= (1i64 << 32) + 2, "peak above 1.0");
                    assert!(v.raw() >= -8, "negative lobe out of range");
                }
            }
        }
    }

    #[test]
    fn kaiser_limits() {
        let mut w = [Fix::ZERO; 9];
        kaiser(&mut w, Fix::ZERO);
        assert!(w.iter().all(|v| *v == Fix::ONE), "beta = 0 must be rect");
        kaiser(&mut w, Fix::from_f64(9.0));
        assert_eq!(w[4], Fix::ONE);
        assert!(w[0].raw() > 0, "kaiser endpoints are nonzero");
        assert!(w[0].raw() < (1i64 << 32) / 1000, "beta=9 endpoint ~ 1/I0(9) ~ 6e-4");
        // monotone rising first half
        for i in 1..5 {
            assert!(w[i].raw() >= w[i - 1].raw(), "kaiser monotone i {}", i);
        }
        // the top supported beta stays finite and in range
        let mut w2 = [Fix::ZERO; 33];
        kaiser(&mut w2, Fix::from_i32(23));
        assert_eq!(w2[16], Fix::ONE);
    }

    #[test]
    fn gaussian_exponential_limits() {
        let mut w = [Fix::ZERO; 9];
        gaussian(&mut w, Fix::from_f64(0.5));
        assert_eq!(w[4], Fix::ONE);
        // edges exp(-2) ~ 0.135335 within a few ulps
        assert!((w[0].raw() as f64 / (1i64 << 32) as f64 - 0.13533528).abs() < 1e-8);
        gaussian(&mut w, Fix::ZERO);
        assert_eq!(w[4], Fix::ONE);
        assert!(w[..4].iter().all(|v| *v == Fix::ZERO), "sigma=0 odd: zeros");
        assert!(w[5..].iter().all(|v| *v == Fix::ZERO));
        let mut e = [Fix::ZERO; 8];
        gaussian(&mut e, Fix::ZERO);
        assert!(e.iter().all(|v| *v == Fix::ZERO), "sigma=0 even: all zeros");
        exponential(&mut w, Fix::from_f64(3.0));
        assert_eq!(w[4], Fix::ONE);
        assert!((w[0].raw() as f64 / (1i64 << 32) as f64 - 0.049787068).abs() < 1e-8);
        exponential(&mut w, Fix::ZERO);
        assert!(w.iter().all(|v| *v == Fix::ONE), "alpha = 0 must be rect");
    }

    #[test]
    fn lanczos_sinc_values() {
        let mut w = [Fix::ZERO; 5];
        lanczos(&mut w);
        assert_eq!(w[2], Fix::ONE);
        // w[1] = sinc(0.5) = 2/pi ~ 0.63661977
        assert!((w[1].raw() as f64 / (1i64 << 32) as f64 - core::f64::consts::FRAC_2_PI).abs() < 1e-8);
        // w[0] = sin(pi)/pi ~ 0 within the sine rounding
        assert!(w[0].raw().abs() <= 2);
        // monotone rising first half
        for i in 1..3 {
            assert!(w[i].raw() >= w[i - 1].raw(), "lanczos monotone i {}", i);
        }
    }

    #[test]
    fn dolph_properties() {
        let mut w = [Fix::ZERO; 33];
        dolph_chebyshev(&mut w, Fix::from_f64(5.0));
        assert_eq!(w[16], Fix::ONE, "peak normalization is exact at the center");
        assert!(w[0].raw() >= -8, "dolph stays near nonnegative");
        assert!(w[1].raw() < (1i64 << 32) / 100, "edges drop far below the peak");
        // alpha = 0 (sidelobe norm 1): the equiripple impulses collapse
        // onto the window ends, the center vanishes, the peak magnitude
        // stays exactly 1 and everything stays bounded
        let mut z = [Fix::ZERO; 9];
        dolph_chebyshev(&mut z, Fix::ZERO);
        assert!(z[4].raw().abs() <= 8, "alpha=0 center collapses");
        assert_eq!(z[0].raw().abs(), 1i64 << 32, "alpha=0 end impulse");
        assert!(z.iter().all(|v| v.raw().abs() <= (1i64 << 32) + 2));
        // alpha = 9 (R = 1e9) stays total and in range
        let mut big = [Fix::ZERO; 33];
        dolph_chebyshev(&mut big, Fix::from_i32(9));
        assert_eq!(big[16], Fix::ONE);
        assert!(big.iter().all(|v| v.raw() >= -8 && v.raw() <= (1i64 << 32) + 2));
    }

    #[test]
    fn saramaki_matches_ultraspherical_one() {
        let mut a = [Fix::ZERO; 24];
        let mut b = [Fix::ZERO; 24];
        saramaki(&mut a, Fix::from_f64(1.1));
        ultraspherical(&mut b, Fix::ONE, Fix::from_f64(1.1));
        assert!(a.iter().zip(b.iter()).all(|(x, y)| x == y));
    }

    #[test]
    fn ultraspherical_mu_zero_matches_dolph() {
        // mu = 0 with x0 = beta must reproduce the Dolph-Chebyshev window
        // of the matching alpha (the (2/n) factor cancels); the two chains
        // round differently, so compare within a few raws.
        let alpha = Fix::from_f64(5.0);
        let order = 32i64;
        let r = exp2(alpha.mul(Fix::from_raw(LOG2_10)));
        let acosh_r = if r.raw() <= 46340i64 * (1i64 << 32) {
            log(r.add(sqrt(r.mul(r).sub(Fix::ONE))))
        } else {
            log(r.mul(Fix::from_raw(2i64 << 32)))
        };
        let beta = cosh(acosh_r.div(Fix::from_i32(order as i32)));
        let mut a = [Fix::ZERO; 33];
        let mut b = [Fix::ZERO; 33];
        dolph_chebyshev(&mut a, alpha);
        ultraspherical(&mut b, Fix::ZERO, beta);
        for i in 0..33 {
            assert!(
                (a[i].raw() - b[i].raw()).abs() <= 32,
                "mu=0 vs dolph at {} : {} vs {}",
                i,
                a[i].raw(),
                b[i].raw()
            );
        }
    }

    #[test]
    fn m18_stay_in_grid() {
        // exercise a batch of parameter points for totality
        let mut w = [Fix::ZERO; 17];
        for &b in &[-2.0f64, 0.0, 3.0, 23.0] {
            kaiser(&mut w, Fix::from_f64(b));
            assert_eq!(w[8], Fix::ONE);
        }
        for &s in &[0.0, 0.1, 0.5, 2.0, -1.0] {
            gaussian(&mut w, Fix::from_f64(s));
            for v in w.iter() {
                assert!(v.raw() >= -4 && v.raw() <= (1i64 << 32) + 2);
            }
        }
        for &a in &[-3.0f64, 0.0, 1.0, 30.0] {
            exponential(&mut w, Fix::from_f64(a));
            assert_eq!(w[8], Fix::ONE);
        }
        // totality only: degenerate x0 points (no dominant DC term) do
        // not peak at the center, but stay bounded in [-1, 1]
        for &x0 in &[0.5f64, 1.0, 1.05] {
            ultraspherical(&mut w, Fix::from_f64(-0.5), Fix::from_f64(x0));
            for v in w.iter() {
                assert!(v.raw().abs() <= (1i64 << 32) + 2);
            }
        }
    }
    #[test]
    fn m19_length_conventions_and_symmetry() {
        let fns: M19Gens = [
            &|s: &mut [Fix]| bartlett_hann(s),
            &|s: &mut [Fix]| hann_poisson(s, Fix::from_f64(2.0)),
            &|s: &mut [Fix]| riesz(s),
            &|s: &mut [Fix]| riemann(s, Fix::ONE),
            &|s: &mut [Fix]| riemann(s, Fix::from_f64(0.5)),
            &|s: &mut [Fix]| riemann(s, Fix::ZERO),
        ];
        for f in fns {
            let mut w = [Fix::from_i32(7)];
            f(&mut w);
            assert_eq!(w[0], Fix::ONE, "N=1 transparent tap");
            let mut w = [Fix::from_i32(9), Fix::from_i32(9)];
            f(&mut w[..0]);
            assert_eq!(w[0], Fix::from_i32(9), "N=0 no-op");
        }
        for len in [2usize, 3, 5, 8, 9, 16, 33] {
            for f in fns.iter() {
                let mut w = [Fix::ZERO; 64];
                f(&mut w[..len]);
                for i in 0..len / 2 {
                    assert_eq!(w[i], w[len - 1 - i], "symmetry len {} i {}", len, i);
                }
            }
        }
    }

    #[test]
    fn m19_centers_endpoints_ranges() {
        for len in [5usize, 9, 33] {
            let mut w = [Fix::ZERO; 64];
            bartlett_hann(&mut w[..len]);
            assert!((w[len / 2].raw() - (1i64 << 32)).abs() <= 8, "bh center ~ 1");
            assert!(w[0].raw().abs() <= 8, "bh endpoint ~ 0");
            riesz(&mut w[..len]);
            assert_eq!(w[len / 2], Fix::ONE, "riesz exact center");
            assert!(w[0].raw() > 0, "riesz positive shoulder");
            // riesz vs welch: the zero-outside-span convention differs
            let mut v = [Fix::ZERO; 64];
            welch(&mut v[..len]);
            assert_ne!(w[1], v[1]);
            riemann(&mut w[..len], Fix::ONE);
            assert_eq!(w[len / 2], Fix::ONE, "riemann exact center");
            assert!(w[0].raw().abs() <= 4, "riemann endpoint ~ 0");
        }
        for len in [2usize, 5, 9, 16, 33] {
            let mut w = [Fix::ZERO; 64];
            for f in [
                &(|s: &mut [Fix]| bartlett_hann(s)) as &dyn Fn(&mut [Fix]),
                &|s: &mut [Fix]| hann_poisson(s, Fix::from_f64(2.0)),
                &|s: &mut [Fix]| hann_poisson(s, Fix::from_i32(30)),
                &|s: &mut [Fix]| riesz(s),
                &|s: &mut [Fix]| riemann(s, Fix::ONE),
                &|s: &mut [Fix]| riemann(s, Fix::from_f64(0.5)),
            ] {
                f(&mut w[..len]);
                for x in w.iter() {
                    assert!(x.raw().abs() <= (1i64 << 32) + 8, "range breach");
                }
            }
        }
    }

    #[test]
    fn hann_poisson_zero_alpha_is_hann() {
        let mut a = [Fix::ZERO; 64];
        let mut b = [Fix::ZERO; 64];
        hann_poisson(&mut a[..33], Fix::ZERO);
        hann(&mut b[..33]);
        assert!(a[..33].iter().zip(b[..33].iter()).all(|(x, y)| x == y), "bit-exact Hann at alpha=0");
        // the hann-poisson center is exactly 1 for any alpha (odd lengths)
        hann_poisson(&mut a[..33], Fix::from_f64(2.0));
        assert_eq!(a[16], Fix::ONE);
    }

    #[test]
    fn riemann_power_limits() {
        let mut a = [Fix::ZERO; 64];
        riemann(&mut a[..9], Fix::ZERO);
        assert!(a[..9].iter().all(|v| *v == Fix::ONE), "a=0 exactly rectangular");
        let mut b = [Fix::ZERO; 64];
        lanczos(&mut b[..9]);
        riemann(&mut a[..9], Fix::ONE);
        for i in 0..9 {
            assert!(
                (a[i].raw() - b[i].raw()).abs() <= 8,
                "a=1 ~ lanczos at {}: {} vs {}",
                i,
                a[i].raw(),
                b[i].raw()
            );
        }
    }

    // ---- M20: the parameterized special windows -------------------------

    #[test]
    fn m20_length_conventions_and_symmetry() {
        let fns: M20Gens = [
            &|s: &mut [Fix]| cauchy(s, Fix::from_f64(3.0)),
            &|s: &mut [Fix]| planck_taper(s, Fix::from_f64(0.25)),
            &|s: &mut [Fix]| taylor(s, 4, Fix::from_f64(30.0)),
            &|s: &mut [Fix]| kbd(s, Fix::from_f64(4.0 * core::f64::consts::PI)),
            &|s: &mut [Fix]| dpss(s, Fix::from_f64(4.0)),
            &|s: &mut [Fix]| dpss(s, Fix::ZERO),
            &|s: &mut [Fix]| kbd(s, Fix::ZERO),
        ];
        for f in fns {
            let mut w = [Fix::from_i32(7)];
            f(&mut w);
            assert_eq!(w[0], Fix::ONE, "N=1 transparent tap");
            let mut w = [Fix::from_i32(9), Fix::from_i32(9)];
            f(&mut w[..0]);
            assert_eq!(w[0], Fix::from_i32(9), "N=0 no-op");
        }
        for len in [2usize, 3, 4, 5, 8, 9, 16, 33, 64] {
            let mut w = [Fix::ZERO; 64];
            cauchy(&mut w[..len], Fix::from_f64(3.0));
            planck_taper(&mut w[..len], Fix::from_f64(0.25));
            taylor(&mut w[..len], 4, Fix::from_f64(30.0));
            kbd(&mut w[..len], Fix::from_f64(12.5664));
            dpss(&mut w[..len], Fix::from_f64(4.0));
            for i in 0..len / 2 {
                assert_eq!(w[i], w[len - 1 - i], "symmetry len {} i {}", len, i);
            }
        }
    }

    #[test]
    fn cauchy_limits_and_edges() {
        let mut w = [Fix::ZERO; 9];
        cauchy(&mut w, Fix::from_f64(3.0));
        assert_eq!(w[4], Fix::ONE);
        // the edge value 1/(1+alpha^2) within a couple of ulps
        assert!((w[0].to_f64() - 0.1).abs() < 1e-8);
        assert!(w[1].to_f64() > 0.1); // rises toward the center
        cauchy(&mut w, Fix::ZERO);
        assert!(w.iter().all(|v| *v == Fix::ONE), "alpha=0 rect");
        cauchy(&mut w, Fix::from_f64(-3.0));
        assert!((w[0].to_f64() - 0.1).abs() < 1e-8, "negative alpha = |alpha|");
        // the total grid
        for &a in &[-2.0f64, 0.0, 0.5, 12.0] {
            cauchy(&mut w, Fix::from_f64(a));
            for v in w.iter() {
                assert!(v.raw() >= 0 && v.raw() <= (1i64 << 32) + 2, "cauchy range");
            }
            assert_eq!(w[4], Fix::ONE);
        }
    }

    #[test]
    fn planck_taper_structure() {
        let mut w = [Fix::ZERO; 16];
        planck_taper(&mut w, Fix::from_f64(0.25));
        assert_eq!(w[0], Fix::ZERO, "exact zero endpoints");
        assert_eq!(w[15], Fix::ZERO);
        assert_eq!(w[7], Fix::ONE, "exact flat top");
        assert_eq!(w[8], Fix::ONE);
        // the S-curve is monotone inside the taper
        assert!(w[1].raw() > 0 && w[1].raw() < w[2].raw());
        // eps = 0: the rect-with-zero-endpoints limit
        planck_taper(&mut w, Fix::ZERO);
        assert_eq!(w[0], Fix::ZERO);
        for v in w[1..15].iter() {
            assert_eq!(*v, Fix::ONE);
        }
        assert_eq!(w[15], Fix::ZERO);
        // eps >= 1 saturates to the full taper; the even-length central
        // pair sits inside the S-curve a few ulps below 1 (no center
        // sample exists), so the exact-1 check uses the odd length
        planck_taper(&mut w, Fix::from_f64(2.0));
        assert_eq!(w[7], w[8]);
        // the taper value at |t| = 1/15: w = 1/(1+e^(1/u - 1/(1-u))) with
        // u = 14/15 — a few thousand raws below 1 by definition
        let ex = 15.0f64 / 14.0 - 15.0 / 1.0;
        let want = (1.0 / (1.0 + ex.exp())) * (1i64 << 32) as f64;
        assert!((w[7].raw() as f64 - want).abs() < 4.0, "S-curve value");
        assert_eq!(w[0], Fix::ZERO);
        // odd length: the exact unit center at every eps in (0, 1]
        let mut o = [Fix::ZERO; 33];
        for &e in &[0.1f64, 0.5, 1.0] {
            planck_taper(&mut o, Fix::from_f64(e));
            assert_eq!(o[16], Fix::ONE, "center at eps {}", e);
            assert_eq!(o[0], Fix::ZERO);
        }
    }

    #[test]
    fn taylor_structure_and_limits() {
        let mut o = [Fix::ZERO; 17];
        taylor(&mut o, 4, Fix::from_f64(30.0));
        assert_eq!(o[8], Fix::ONE, "the W(0) normalization pins the center");
        assert_eq!(o[0], o[16]);
        assert!(o[0].raw() > 0, "positive edge taper");
        assert!(o[1].raw() < o[2].raw(), "rising toward the center");
        // nbar <= 1: exactly rectangular
        let mut w = [Fix::ZERO; 16];
        taylor(&mut w, 1, Fix::from_f64(30.0));
        assert!(w.iter().all(|v| *v == Fix::ONE));
        taylor(&mut w, 0, Fix::from_f64(30.0));
        assert!(w.iter().all(|v| *v == Fix::ONE));
        // sll = 0: the A clamp keeps the construction total; the W(0)
        // normalization can legitimately leave the unit range here (scipy's
        // own output reaches +-34), so only symmetry and magnitude sanity
        taylor(&mut w, 4, Fix::ZERO);
        assert_eq!(w[0], w[15]);
        for v in w.iter() {
            assert!(v.raw().abs() <= (1i64 << 32) * 64, "sll=0 sanity");
        }
        // a large sll stays total (the exp2 rail caps B)
        taylor(&mut w, 4, Fix::from_f64(200.0));
        for v in w.iter() {
            assert!(v.raw().abs() <= (1i64 << 32) + 8, "sll=200 range breach");
        }
        // a big nbar clamps to the workspace and stays total
        taylor(&mut w, 100, Fix::from_f64(30.0));
        assert_eq!(w[0], w[15]);
    }

    #[test]
    fn kbd_princen_bradley_holds() {
        // the defining MDCT property: w[i]^2 + w[i+N/2]^2 = 1 for even N
        for len in [2usize, 4, 8, 16, 64, 256] {
            let mut w = [Fix::ZERO; 256];
            kbd(&mut w[..len], Fix::from_f64(4.0 * core::f64::consts::PI));
            let m = len / 2;
            for i in 0..m {
                let sum = w[i].mul(w[i]).add(w[i + m].mul(w[i + m]));
                assert!(
                    (sum.raw() - (1i64 << 32)).abs() <= 4,
                    "PB at len {} i {}: {}",
                    len,
                    i,
                    sum.raw()
                );
            }
        }
    }

    #[test]
    fn kbd_limits() {
        let mut w = [Fix::ZERO; 16];
        // beta = 0: the sqrt linear ramp, still PB
        kbd(&mut w, Fix::ZERO);
        let m = 8;
        for i in 0..m {
            let sum = w[i].mul(w[i]).add(w[i + m].mul(w[i + m]));
            assert!((sum.raw() - (1i64 << 32)).abs() <= 4);
        }
        // w[0] = sqrt(1/(M+1)) within a couple of ulps
        assert!((w[0].to_f64() - (1.0f64 / 9.0).sqrt()).abs() < 1e-8);
        // a negative beta acts as |beta|
        let mut v = [Fix::ZERO; 16];
        kbd(&mut v, Fix::from_f64(-12.5664));
        kbd(&mut w, Fix::from_f64(12.5664));
        assert!(w.iter().zip(v.iter()).all(|(x, y)| x == y));
        // the even-length central pair sits below 1 by construction
        assert!(w[7].raw() < 1i64 << 32 && w[8].raw() < 1i64 << 32);
        // the odd-length center tap is exactly 1
        let mut o = [Fix::ZERO; 17];
        kbd(&mut o, Fix::from_f64(12.5664));
        assert_eq!(o[8], Fix::ONE);
    }

    #[test]
    fn dpss_structure_and_limits() {
        let mut w = [Fix::ZERO; 64];
        dpss(&mut w, Fix::from_f64(4.0));
        assert_eq!(w[31], w[32], "the equal central pair");
        assert_eq!(w[31].raw(), 1i64 << 32, "the peak is exactly 1");
        assert!(w[0].raw() < w[16].raw(), "decays toward the edges");
        assert!(w[16].raw() < w[31].raw());
        // nw = 0 is exactly rectangular
        dpss(&mut w, Fix::ZERO);
        assert!(w.iter().all(|v| *v == Fix::ONE));
        // a negative nw acts as |nw| (the matrix depends on cos(2 pi W))
        let mut v = [Fix::ZERO; 64];
        dpss(&mut v, Fix::from_f64(-4.0));
        dpss(&mut w, Fix::from_f64(4.0));
        assert!(w.iter().zip(v.iter()).all(|(x, y)| x == y));
        // the parameter grid stays in range and symmetric
        for &nw in &[0.5f64, 1.0, 2.0, 8.0, 20.0] {
            dpss(&mut w, Fix::from_f64(nw));
            for x in w.iter() {
                assert!(x.raw().abs() <= (1i64 << 32) + 2, "range at nw {}", nw);
            }
            assert_eq!(w[31].raw(), 1i64 << 32);
        }
        // the odd-length center tap is exactly 1
        let mut o = [Fix::ZERO; 33];
        dpss(&mut o, Fix::from_f64(3.0));
        assert_eq!(o[16], Fix::ONE);
    }

    #[test]
    fn dpss_fallback_beyond_workspace() {
        // n = 4097 exceeds the solver's fixed workspace: the deterministic
        // Kaiser surrogate (bit-identical to kaiser with beta = pi*nw)
        let mut a = [Fix::ZERO; 4097];
        let mut b = [Fix::ZERO; 4097];
        dpss(&mut a, Fix::from_f64(4.0));
        // beta = pi*nw as the house Fix product of the rounded constants
        let beta = Fix::from_f64(core::f64::consts::PI).mul(Fix::from_f64(4.0));
        kaiser(&mut b, beta);
        assert!(a.iter().zip(b.iter()).all(|(x, y)| x == y), "kaiser fallback");
    }

    #[test]
    fn m20_stay_in_grid() {
        // a batch of parameter points for totality and range
        let mut w = [Fix::ZERO; 33];
        for &a in &[0.0f64, 1.0, 5.0] {
            cauchy(&mut w, Fix::from_f64(a));
            for v in w.iter() {
                assert!(v.raw() >= 0 && v.raw() <= (1i64 << 32) + 2);
            }
        }
        for &e in &[0.0f64, 0.3, 1.0] {
            planck_taper(&mut w, Fix::from_f64(e));
            for v in w.iter() {
                assert!(v.raw() >= 0 && v.raw() <= (1i64 << 32) + 2);
            }
        }
        for &(nb, s) in &[(2usize, 20.0f64), (6, 60.0), (10, 90.0)] {
            taylor(&mut w, nb, Fix::from_f64(s));
            for v in w.iter() {
                assert!(v.raw() >= -8 && v.raw() <= (1i64 << 32) + 8, "taylor range");
            }
        }
        for &b in &[0.0f64, 2.0, 12.0, 23.0] {
            kbd(&mut w, Fix::from_f64(b));
            for v in w.iter() {
                assert!(v.raw() >= 0 && v.raw() <= (1i64 << 32) + 2, "kbd range");
            }
        }
        for &nw in &[0.5f64, 2.0, 6.0] {
            dpss(&mut w, Fix::from_f64(nw));
            for v in w.iter() {
                assert!(v.raw() >= -8 && v.raw() <= (1i64 << 32) + 2, "dpss range");
            }
        }
    }
}



