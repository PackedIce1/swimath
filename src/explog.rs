//! Exponential and logarithm: [`exp`], [`exp2`], [`log`] and [`log2`].
//!
//! `exp(x) = 2^k * exp(r)`: the octave count `k = round_half_up(x*log2(e))`
//! comes from the EXACT 64x128-bit product of the input magnitude with the
//! 128-fractional-bit `log2(e)` constant (`LOG2E_LIMBS`, 32-bit-limb
//! schoolbook — the same scheme as the trigonometric quadrant count), so
//! `k` is correctly rounded for every input (a rounding tie would make
//! log2(e) rational and cannot occur). The reduced argument `r = x - k*ln2`
//! uses the four-limb 128-fractional-bit ln2 constant, a degree-9 minimax
//! polynomial in `r` runs on `[-ln2/2, ln2/2]`, and the power-of-two
//! scaling is an exact shift with one final round-half-up. Inputs beyond
//! `|x| = 24` saturate: `Fix::MAX` where `e^x*2^32` leaves the i64 range
//! (x >= 31*ln2, the boundary reproduced exactly by `exp(r) >= 1`), exact
//! `Fix::ZERO` below x = -33*ln2.
//!
//! `exp2(x) = 2^x` shares the octave/minimax shape with a cheaper exact
//! reduction: the octave count is `k = floor(x)` (a pure arithmetic shift
//! of the raw word — no constant, no sign case), the reduced argument
//! `r = x - k` lands in `[0, 1)` exactly, and a degree-10 Chebyshev fit of
//! `2^r` on `[0, 1]` (constant term pinned to exactly `2^62`, see
//! `consts`) finishes with the same shift-and-round scaling. Rails:
//! `k >= 31` means `2^x >= 2^31` exactly (every such input saturates to
//! `Fix::MAX`), `k <= -34` means the raw result is below `0.5` and rounds
//! to `Fix::ZERO`; integer exponents are exact, `exp2(j) == 2^j` for every
//! representable `j` in `[-32, 30]`. Audited at 0.001 ulps maximum.
//!
//! `log(x)` normalizes `x = 2^k * m` with `m in [1, 2)` by an exact bit
//! shift (no rounding anywhere in the normalization), then evaluates
//! `log(m) = 2*atanh((m-1)/(m+1))` as `2*s*R(s^2)` with the EXACT rational
//! coefficients `1/(2n+1)` (degree 20 in `s`; the series tail is < 2^-38
//! over the whole interval). Non-positive inputs saturate to `Fix::MIN`.
//!
//! `log2(x) = k + log2(m)` reuses that exact series for `ln(m)` (shared
//! `logm62_of` body, bit-identical steps) and multiplies once by the
//! 128-fractional-bit `log2(e)` limbs; the octave `k` enters EXACTLY, so
//! `log2(2^j) == j` bit-exactly for every `j` in `[-32, 30]` — which `log`
//! cannot do (`j*ln2` is not representable). Audited at 0.083 ulps
//! maximum, better than `log` itself because no `k*ln2` quantization
//! exists. Non-positive inputs saturate to `Fix::MIN` like `log`.
//!
//! `expm1(x) = e^x - 1` (M10) exists for RELATIVE accuracy near zero, which
//! `exp(x) - 1` cannot deliver (exp's absolute 1-ulp error is huge relative
//! to a tiny result): on `|x| <= 1/2` it evaluates `x*(1 + x*M(x))` with the
//! constant term pinned to exactly `2^62` (so `expm1(0) = 0` exactly and no
//! constant-term quantization reaches small inputs), degree-12 minimax
//! remainder in `x`; above, `expm1(x) = exp(x) - 1` is computed by exact
//! integer subtraction (no cancellation: the smaller operand stays above
//! `0.39`), with exp's saturation boundary absorbed to a clean `MAX` rail
//! and `expm1(x << -24) = -1` (correctly rounded: `e^x < 2^-33`).
//! Audited over 17k points: max 0.825 ulps (absolute for |result| <= 1).
//!
//! `log1p(x) = ln(1 + x)` (M10) mirrors that shape — pinned degree-20
//! minimax in `x` on `|x| <= 1/2` (the branch point at `x = -1` bounds the
//! coefficient decay, hence the high degree), `log(1 + x)` above with the
//! EXACT saturating raw addition in between (fixed point loses nothing by
//! forming `1 + x`, unlike floating point). `x <= -1` saturates to
//! `Fix::MIN` (the `ln(0+)` limit). Audited over 17.8k points: max 0.5
//! ulps, and the smallest inputs come back bit-exactly (`log1p(2^-32) ==
//! 2^-32`: the `-x^2/2` series correction is far below half a raw ulp).

use crate::consts::{
    EXP2_COEFFS, EXP_COEFFS, EXPM1_COEFFS, LN2_0, LN2_1, LN2_2, LN2_3, LN2_62, LOG1P_COEFFS,
    LOG2E_LIMBS, LOG_COEFFS,
};
use crate::fix::Fix;
use crate::trig::{mul_u64, mul_u64_i64, mul_wide, rnd64, udiv128_64, wn};

/// Saturation rails: outside |x| = 24 (raw 24*2^32) exp saturates; inside,
/// |k| <= 35 keeps every intermediate product inside i64/Wide bounds.
const EXP_SAT_HI: i64 = 24i64 << 32;
const EXP_SAT_LO: i64 = -24i64 << 32;

/// Schoolbook product of the two-limb input magnitude by the five-limb
/// log2(e) constant (32-bit limbs, little-endian), returned exactly as
/// seven limbs. Same primitive set as `mul_2x6` in `trig`; the accumulator
/// cannot overflow (max inner term `(2^32-1)^2 + 2*(2^32-1) = 2^64 - 1`).
const fn mul_2x5(x: [u32; 2], c: [u32; 5]) -> [u32; 7] {
    let mut r = [0u32; 7];
    let mut i = 0;
    while i < 2 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 5 {
            let cur = r[i + j] as u64 + x[i] as u64 * c[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 5;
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

/// Exponential of `x`; argument and result are Q31.32 fixed-point numbers.
///
/// Maximum error 0.62 relative ulp over the unsaturated domain (absolute
/// ulps for |exp| <= 1, relative to |exp| above), measured against a
/// 60-digit reference. Monotone by construction of the audit contract:
/// saturates to `Fix::MAX` / `Fix::ZERO` outside the representable range.
pub fn exp(x: Fix) -> Fix {
    let v = x.raw();
    if v >= EXP_SAT_HI {
        return Fix::MAX;
    }
    if v <= EXP_SAT_LO {
        return Fix::ZERO;
    }
    let neg = v < 0;
    let mag = v.unsigned_abs();

    // k = round_half_up(x * log2(e)): the magnitude times the 128-bit
    // constant is an exact 7-limb product; the integer part sits in bits
    // 160..224 and the half-up bump is the remainder against 2^160. A tie
    // is impossible (log2(e) irrational), so round-then-negate is exact.
    let prod = mul_2x5([mag as u32, (mag >> 32) as u32], LOG2E_LIMBS);
    debug_assert!(prod[6] == 0, "octave product overflow");
    let q = prod[5] as i64;
    let bump = (prod[4] & 0x8000_0000) != 0;
    let kpos = q + bump as i64;
    debug_assert!(kpos <= 35, "octave count out of range");
    let k = if neg { -kpos } else { kpos };

    // r = x - k*ln2, exact in two steps (128 fractional bits of ln2,
    // tail < 2^-123 * |k|); |r| <= ln2/2 + tiny keeps everything in i64
    let r_hi = v - k * LN2_0; // r * 2^32
    debug_assert!(r_hi.abs() < 1_550_000_000, "exp r_hi out of range");
    let r64 = (r_hi << 32)
        - k * LN2_1
        - rnd64(k * LN2_2, 32)
        - rnd64(k * LN2_3, 64); // r * 2^64
    debug_assert!(r64.abs() < 6_660_000_000_000_000_000, "exp r64 out of range");
    let r = rnd64(r64, 32);
    debug_assert!(r.abs() < 1_550_000_000, "exp reduced argument out of range");

    // E = exp(r) * 2^62, Horner in r: r carries 2^32 and H carries 2^62,
    // so the product r*H (scale 2^94, |.| < 2^93.2, inside the Wide
    // multiply) returns to Q1.62 with shift 32
    let mut h = *EXP_COEFFS.last().unwrap();
    let mut i = EXP_COEFFS.len() - 2;
    while i >= 1 {
        let p = mul_wide(r, h);
        debug_assert!(p.0.abs() < (1i64 << 30), "exp Horner product out of range");
        h = EXP_COEFFS[i] + p.rnd_shr(32).low_i64();
        debug_assert!(h.abs() < 6_600_000_000_000_000_000, "exp Horner accumulator");
        i -= 1;
    }
    let e = EXP_COEFFS[0] + mul_wide(r, h).rnd_shr(32).low_i64();
    debug_assert!(
        e > 3_200_000_000_000_000_000 && e < 6_600_000_000_000_000_000,
        "exp(r) out of range"
    );

    // scale by 2^k: result = round_half_up(exp(r) * 2^(k-30))
    if k >= 32 {
        return Fix::MAX;
    }
    if k == 31 {
        // e^x*2^32 >= 2^63 <=> exp(r) >= 1 <=> e >= 2^62 (exact boundary)
        return if e >= (1i64 << 62) {
            Fix::MAX
        } else {
            Fix::from_raw(e << 1)
        };
    }
    if k <= -34 {
        return Fix::ZERO;
    }
    if k == 30 {
        return Fix::from_raw(e);
    }
    // the rounding bump can exceed i64 near e = 2^62, so round in 128 bits
    Fix::from_raw(wn(e).rnd_shr((30 - k) as u32).low_i64())
}

/// `2^x`; argument and result are Q31.32 fixed-point numbers.
///
/// Maximum error 0.001 relative ulps over the whole audited domain
/// (absolute ulps for |result| <= 1, relative above) — essentially
/// correctly rounded, the best-behaved transcendental in the library.
/// Integer exponents are exact: `exp2(j) == 2^j` for every representable
/// `j` in `[-32, 30]` (the minimax fit is pinned through `(0, 1)`), and
/// `exp2(0.5)` agrees bit-for-bit with `sqrt(2.0)` — two independent
/// paths, one grid point. Rails: `x >= 31` (`2^x >= 2^31`, outside the
/// type) saturates to `Fix::MAX`; `x <= -34` (raw result below `0.5`)
/// rounds to `Fix::ZERO`; `exp2(-33)` is the last nonzero point (`2^-33`
/// is raw `0.5`, which rounds half-up to `1`). Total: never panics,
/// identical bits in debug and release.
///
/// ```
/// use swmath::{exp2, Fix};
/// // integer exponents are exact in both directions:
/// assert_eq!(exp2(Fix::from_i32(10)), Fix::from_i32(1024));
/// assert_eq!(exp2(Fix::from_f64(-1.0)), Fix::from_f64(0.5));
/// // exp2(0.5) is the exactly-rounded sqrt(2) — same grid point as sqrt:
/// assert_eq!(exp2(Fix::from_f64(0.5)).raw(), 6_074_001_000);
/// assert_eq!(swmath::sqrt(Fix::from_f64(2.0)).raw(), 6_074_001_000);
/// // rails at the type boundary:
/// assert_eq!(exp2(Fix::from_i32(31)), Fix::MAX); // 2^31 > Fix::MAX
/// assert_eq!(exp2(Fix::from_f64(-33.5)), Fix::ZERO);
/// ```
pub fn exp2(x: Fix) -> Fix {
    let v = x.raw();
    // octave count k = floor(x): a pure arithmetic shift, exact for both
    // signs, no constant and no magnitude split needed (unlike exp, whose
    // count multiplies by log2(e))
    let k = v >> 32;
    if k >= 31 {
        // 2^x >= 2^31 exactly: every such input leaves the type
        return Fix::MAX;
    }
    if k <= -34 {
        // result raw = 2^r * 2^(k+2) < 2^63 * 2^-64 < 0.5: rounds to zero
        return Fix::ZERO;
    }
    // r = x - k in [0, 1), exact by construction of the split
    let r = v - (k << 32);
    debug_assert!((0..(1i64 << 32)).contains(&r), "exp2 reduced argument");

    // E = 2^r * 2^62, Horner in r: r carries 2^32 and H carries 2^62,
    // so the product r*H (scale 2^94, < 2^95) returns to Q1.62, shift 32
    let mut h = *EXP2_COEFFS.last().unwrap();
    let mut i = EXP2_COEFFS.len() - 2;
    while i >= 1 {
        let p = mul_wide(r, h);
        debug_assert!(p.0.abs() < (1i64 << 31), "exp2 Horner product out of range");
        h = EXP2_COEFFS[i] + p.rnd_shr(32).low_i64();
        debug_assert!(h > 0, "exp2 Horner accumulator");
        i -= 1;
    }
    let e = EXP2_COEFFS[0] + mul_wide(r, h).rnd_shr(32).low_i64();
    debug_assert!(e >= (1i64 << 62), "exp2(r) out of range");

    // scale by 2^k: result = round_half_up(2^r * 2^(k+2)); e < 2^63 and
    // k <= 30 keep every shift inside the type (k == 30 is the identity)
    if k == 30 {
        return Fix::from_raw(e);
    }
    Fix::from_raw(wn(e).rnd_shr((30 - k) as u32).low_i64())
}

/// `ln(m)` at scale `2^62` for the mantissa `m in [1, 2)` obtained by
/// normalizing a positive raw input (the exact-series body shared by
/// [`log`] and [`log2`], bit-identical steps): `s = (m-1)/(m+1)` at `2^-62`
/// (round-half-up through the 128/64-bit divider), `t = round(s^2 * 2^64)`,
/// `R(t)` Horner with the EXACT rational coefficients `1/(2n+1)` (degree 20
/// in `s`, series tail < `2^-38` over the whole interval), and
/// `ln(m) = 2*s*R` rounded to `2^62`.
fn logm62_of(v: i64) -> i64 {
    // exact normalization x = 2^k * m, m in [1, 2): shift the MSB of the
    // raw input to bit 32; k = floor(log2(v)) in [-32, 30]
    let k = 63i64 - (v as u64).leading_zeros() as i64 - 32;
    let m_raw = if k >= 0 {
        (v as u64) >> k
    } else {
        (v as u64) << (-k)
    } as i64; // m * 2^32, in [2^32, 2^33)
    debug_assert!(((1i64 << 32)..(1i64 << 33)).contains(&m_raw), "log normalization");

    // s = (m-1)/(m+1) at 2^-62, round-half-up: the dividend num*2^62 is
    // 94 bits (num < 2^32), so it goes through the 128/64-bit divider
    let num = m_raw - (1i64 << 32);
    let den = m_raw + (1i64 << 32);
    let (q, rem) = udiv128_64((num as u64) >> 2, (num as u64) << 62, den as u64);
    let s62 = (q + ((rem * 2 >= den as u64) as u64)) as i64;
    debug_assert!(
        (0..=1_540_000_000_000_000_000).contains(&s62),
        "s out of range"
    );

    // t = round(s^2 * 2^64) from the exact s62^2 product: quotient of the
    // 128-bit square by 2^60 with a half-up bump from bit 59
    let (hi, lo) = mul_u64(s62 as u64, s62 as u64);
    let t = (hi << 4 | lo >> 60) + ((lo >> 59) & 1);
    debug_assert!(t < (1u64 << 61), "t out of range");

    // R(t) = sum t^n/(2n+1), Horner at Q1.62; t carries 2^64 -> shift 64
    // (|t| < 2^60.1, |h| < 2^62.1 -> |prod| < 2^122.2, inside Wide)
    let mut h = *LOG_COEFFS.last().unwrap();
    let mut i = LOG_COEFFS.len() - 2;
    while i >= 1 {
        let p = mul_u64_i64(t, h);
        debug_assert!(p.0.abs() < (1i64 << 59), "log Horner product out of range");
        h = LOG_COEFFS[i] + p.rnd_shr(64).low_i64();
        i -= 1;
    }
    let a = LOG_COEFFS[0] + mul_u64_i64(t, h).rnd_shr(64).low_i64();
    debug_assert!(((1i64 << 62)..4_900_000_000_000_000_000).contains(&a), "R out of range");

    // log(m) = 2*s*R at 2^-62: s62*a (scale 2^124) rounds down to 2^62
    let logm62 = mul_wide(s62, a).rnd_shr(61).low_i64();
    debug_assert!(
        (0..3_200_000_000_000_000_000).contains(&logm62),
        "log(m) out of range"
    );
    logm62
}

/// Natural logarithm of `x`; argument and result are Q31.32 fixed-point
/// numbers.
///
/// Maximum error 0.08 relative ulp over the whole positive domain
/// (absolute ulps for |log| <= 1, relative to |log| above), measured
/// against a 60-digit reference. `log(1)` is exactly 0; non-positive
/// inputs saturate to `Fix::MIN` (the limit of log at 0 from above).
pub fn log(x: Fix) -> Fix {
    let v = x.raw();
    if v <= 0 {
        return Fix::MIN;
    }
    let k = 63i64 - (v as u64).leading_zeros() as i64 - 32;
    let logm62 = logm62_of(v);

    // total = k*ln2 + log(m) at 2^-62 (|.| < 22.2*2^62), one final
    // round-half-up to Q31.32
    let total = mul_wide(k, LN2_62).add_wide(wn(logm62));
    debug_assert!(total.0.abs() < (1i64 << 4), "log total out of range");
    Fix::from_raw(total.rnd_shr(30).low_i64())
}

/// Base-2 logarithm of `x`; argument and result are Q31.32 fixed-point
/// numbers.
///
/// Maximum error 0.083 relative ulps over the whole positive domain
/// (absolute ulps for |log2| <= 1, relative above) — better than [`log`]
/// itself, because the octave count enters exactly instead of through the
/// `k*ln2` quantization. `log2(2^j) == j` bit-exactly for every power of
/// two in the type (`j` in `[-32, 30]`), `log2(1)` is exactly 0;
/// non-positive inputs saturate to `Fix::MIN` like [`log`]. Total: never
/// panics, identical bits in debug and release.
///
/// ```
/// use swmath::{exp2, log2, Fix};
/// // every power of two is exact, in both directions:
/// assert_eq!(log2(Fix::from_i32(8)), Fix::from_i32(3));
/// assert_eq!(log2(Fix::from_f64(0.25)), Fix::from_f64(-2.0));
/// assert_eq!(log2(Fix::ONE), Fix::ZERO);
/// // golden points (60-digit reference):
/// assert_eq!(log2(Fix::from_i32(3)).raw(), 6_807_362_106);
/// assert_eq!(log2(Fix::from_i32(10)).raw(), 14_267_572_527);
/// // non-positive inputs follow log's rail:
/// assert_eq!(log2(Fix::ZERO), Fix::MIN);
/// // and the pair inverts (0.001 + 0.083 ulp composition):
/// let v = Fix::from_f64(3.7);
/// assert!((log2(exp2(v)) - v).raw().abs() <= 8);
/// ```
pub fn log2(x: Fix) -> Fix {
    let v = x.raw();
    if v <= 0 {
        return Fix::MIN;
    }
    let k = 63i64 - (v as u64).leading_zeros() as i64 - 32;
    let logm62 = logm62_of(v);

    // log2(m) = ln(m) * log2(e): the mantissa part (logm62 < 2^61.7) times
    // the 128-fractional-bit constant is one exact 2x5 limb product
    // (< 2^189.2, six limbs); scale 2^190 -> 2^62 is >> 128 with a half-up
    // bump from limb 3's top bit
    let prod = mul_2x5([logm62 as u32, (logm62 >> 32) as u32], LOG2E_LIMBS);
    debug_assert!(prod[6] == 0, "log2 octave product overflow");
    let log2m62 =
        (((prod[5] as i64) << 32) | prod[4] as i64) + ((prod[3] >> 31) as i64);
    debug_assert!((0..(1i64 << 62)).contains(&log2m62), "log2(m) out of range");

    // the octave k enters EXACTLY (log2(2^j) == j for every j); one
    // rounding for the mantissa part: raw = k*2^32 + round(log2(m)*2^32)
    Fix::from_raw((k << 32) + rnd64(log2m62, 30))
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is `2^` the
/// *converted* input. NaN converts to zero, hence `exp2_f64(NaN) == 1.0`;
/// `+inf` saturates to the conversion rail and the result is the `MAX`
/// rail as a float (`2147483648.0`, not infinity — this library has no
/// infinities); `-inf` converts to `MIN` and underflows to `0.0`.
pub fn exp2_f64(x: f64) -> f64 {
    exp2(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`exp2_f64`] (`NaN -> 1.0`, rails as floats).
pub fn exp2_f32(x: f32) -> f32 {
    exp2(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is the base-2 log
/// of the *converted* input. NaN, zero and negative inputs all follow the
/// [`log2`] rail and return `-2147483648.0` (the `MIN` rail as a float —
/// this library has no NaN or infinities); `+inf` saturates to `MAX` and
/// returns `log2(MAX)` (~`31.0`).
pub fn log2_f64(x: f64) -> f64 {
    log2(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`log2_f64`] (`NaN`, zero and negatives -> `-2147483648.0`).
pub fn log2_f32(x: f32) -> f32 {
    log2(Fix::from_f32(x)).to_f32()
}

/// `e^x - 1`; argument and result are Q31.32 fixed-point numbers.
///
/// The whole point is RELATIVE accuracy near zero, which `exp(x) - 1`
/// cannot deliver (exp's absolute error is a raw ulp of ~1.0, enormous
/// next to a tiny result). On `|x| <= 1/2` a pinned degree-12 minimax in
/// `x` (constant term exactly `2^62`, so `expm1(0) == 0` and the smallest
/// inputs come back bit-exactly: `expm1(2^-32) == 2^-32`); above, the
/// exact integer subtraction `exp(x) - 1` (no cancellation: the smaller
/// operand stays above `0.39`). Rails: exp's saturation boundary is
/// absorbed, so `expm1(x >= 24) == Fix::MAX`, and `x <= -24` gives exactly
/// `-1` (correctly rounded: `e^x - 1` is within one ulp of `-1`).
/// Audited over 17.4k points (1 ulp = 2^-32, absolute for |result| <= 1,
/// relative above): max 0.825 ulps.
///
/// ```
/// use swmath::{exp, expm1, Fix};
/// // near zero the series is EXACT where exp(x) - 1 carries exp's ulp:
/// assert_eq!(expm1(Fix::from_raw(1)).raw(), 1); // e^(2^-32) - 1 == 2^-32
/// // and the composition expm1(x) + 1 == exp(x) holds on the exp path:
/// assert_eq!(expm1(Fix::ONE).add(Fix::ONE), exp(Fix::ONE));
/// assert_eq!(expm1(Fix::ZERO), Fix::ZERO);
/// assert_eq!(expm1(Fix::MIN), -Fix::ONE); // e^(-2.1e9) - 1 -> -1
/// assert_eq!(expm1(Fix::MAX), Fix::MAX);  // saturation rail, like exp
/// ```
pub fn expm1(x: Fix) -> Fix {
    let v = x.raw();
    if v >= EXP_SAT_HI {
        return Fix::MAX;
    }
    if v.unsigned_abs() <= (1i64 << 31) as u64 {
        // E = expm1(x)/x * 2^62, Horner in x: x carries 2^32, H carries
        // 2^62, so x*H (scale 2^94, |x| <= 2^31, |H| <= 0.75*2^62) returns
        // to Q1.62 with shift 32
        let mut h = *EXPM1_COEFFS.last().unwrap();
        let mut i = EXPM1_COEFFS.len() - 2;
        while i >= 1 {
            let p = mul_wide(v, h);
            debug_assert!(p.0.abs() < (1i64 << 31), "expm1 Horner product");
            h = EXPM1_COEFFS[i] + p.rnd_shr(32).low_i64();
            debug_assert!(h.abs() < (1i64 << 62) / 4 * 3, "expm1 Horner accumulator");
            i -= 1;
        }
        let e = EXPM1_COEFFS[0] + mul_wide(v, h).rnd_shr(32).low_i64();
        debug_assert!(e.abs() < (1i64 << 62) / 8 * 11, "expm1 series range");
        // result = expm1(x) * 2^32 = x * e >> 62 (single wide rounding)
        let r = mul_wide(v, e).rnd_shr(62).low_i64();
        debug_assert!(r.abs() < (13i64 * (1i64 << 32)) / 20, "expm1 result");
        return Fix::from_raw(r);
    }
    let e = exp(x);
    if e == Fix::MAX {
        // exp saturated: e^x - 1 is within one ulp of MAX; rail absorbed
        return Fix::MAX;
    }
    e.sub(Fix::ONE)
}

/// `ln(1 + x)`; argument and result are Q31.32 fixed-point numbers.
///
/// Accuracy where it matters: on `|x| <= 1/2` a pinned degree-20 minimax
/// in `x` (constant term exactly `2^62`; the branch point at `x = -1`
/// forces the high degree), so `log1p(2^-32)` is exactly `2^-32` — the
/// `-x^2/2` correction sits far below half a raw ulp. Above, `log(1 + x)`
/// with the EXACT saturating raw addition (fixed point loses nothing by
/// forming `1 + x`, unlike floating point). Rails: `x <= -1` saturates to
/// `Fix::MIN` (the `ln(0+)` limit; `x < -1` is outside the real domain and
/// follows the same rail as `log` of a non-positive input).
/// Audited over 17.8k points: max 0.5 ulps (absolute for |result| <= 1,
/// relative above).
///
/// ```
/// use swmath::{log, log1p, Fix};
/// assert_eq!(log1p(Fix::from_raw(1)).raw(), 1); // ln(1 + 2^-32) == 2^-32
/// assert_eq!(log1p(Fix::ONE), log(Fix::from_i32(2))); // == log(2) above
/// assert_eq!(log1p(Fix::ZERO), Fix::ZERO);
/// assert_eq!(log1p(-Fix::ONE), Fix::MIN); // the ln(0+) rail
/// assert_eq!(log1p(Fix::MIN), Fix::MIN);  // x < -1 rails like log
/// assert_eq!(log1p(Fix::MAX), log(Fix::MAX)); // 1 + x saturates to MAX
/// ```
pub fn log1p(x: Fix) -> Fix {
    let v = x.raw();
    if v <= -(1i64 << 32) {
        return Fix::MIN;
    }
    if v.unsigned_abs() <= (1i64 << 31) as u64 {
        // E = log1p(x)/x * 2^62, Horner in x (same scaling as expm1)
        let mut h = *LOG1P_COEFFS.last().unwrap();
        let mut i = LOG1P_COEFFS.len() - 2;
        while i >= 1 {
            let p = mul_wide(v, h);
            debug_assert!(p.0.abs() < (1i64 << 31), "log1p Horner product");
            h = LOG1P_COEFFS[i] + p.rnd_shr(32).low_i64();
            debug_assert!(h.abs() < (1i64 << 62) / 4 * 7, "log1p Horner accumulator");
            i -= 1;
        }
        let e = LOG1P_COEFFS[0] + mul_wide(v, h).rnd_shr(32).low_i64();
        debug_assert!(e.abs() < (1i64 << 62) / 100 * 139, "log1p series range");
        let r = mul_wide(v, e).rnd_shr(62).low_i64();
        debug_assert!(r.abs() < (7i64 * (1i64 << 32)) / 10, "log1p result");
        return Fix::from_raw(r);
    }
    log(Fix::ONE.add(x))
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is `e^x - 1` of the
/// *converted* input. NaN converts to zero, hence `expm1_f64(NaN) == 0.0`;
/// `+inf` saturates to the rail (`2147483648.0`), `-inf` gives exactly
/// `-1.0`.
pub fn expm1_f64(x: f64) -> f64 {
    expm1(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`expm1_f64`].
pub fn expm1_f32(x: f32) -> f32 {
    expm1(Fix::from_f32(x)).to_f32()
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is `ln(1 + x)` of
/// the *converted* input. NaN converts to zero, hence `log1p_f64(NaN) ==
/// 0.0`; `x <= -1.0` (including `-inf`) saturates to `-2147483648.0`.
pub fn log1p_f64(x: f64) -> f64 {
    log1p(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`log1p_f64`].
pub fn log1p_f32(x: f32) -> f32 {
    log1p(Fix::from_f32(x)).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_zero_is_one_log_one_is_zero() {
        assert_eq!(exp(Fix::ZERO).raw(), 1i64 << 32);
        assert_eq!(log(Fix::ONE).raw(), 0);
        // non-positive inputs saturate to MIN
        assert_eq!(log(Fix::ZERO), Fix::MIN);
        assert_eq!(log(Fix::from_raw(-1)), Fix::MIN);
        assert_eq!(log(Fix::MIN), Fix::MIN);
    }

    #[test]
    fn exp_saturates_at_rails_and_boundary() {
        assert_eq!(exp(Fix::from_raw(EXP_SAT_HI)), Fix::MAX);
        assert_eq!(exp(Fix::from_raw(EXP_SAT_HI + 100)), Fix::MAX);
        assert_eq!(exp(Fix::from_raw(EXP_SAT_LO)), Fix::ZERO);
        assert_eq!(exp(Fix::from_raw(EXP_SAT_LO - 100)), Fix::ZERO);
        // inside the rails but beyond the i64 range: x = 23 > 31*ln2
        assert_eq!(exp(Fix::from_raw(23i64 << 32)), Fix::MAX);
        // x = 21 < 31*ln2 = 21.4875: still inside the i64 range
        assert!(exp(Fix::from_raw(21i64 << 32)).raw() < i64::MAX);
    }

    #[test]
    fn log_powers_of_two_match_k_ln2() {
        // log(2^j) = j*ln2: compare against j * LN2_0 (floor(ln2*2^32),
        // an independently truncated constant); the fractional part of
        // ln2*2^32 is 0.8197 raw, amplified by |j|, plus one rounding ulp
        for j in -32i64..=30 {
            let got = log(Fix::from_raw(1i64 << (j + 32))).raw();
            let want = j * LN2_0;
            let tol = (j.abs() * 8197) / 10000 + 2;
            assert!(
                (got - want).abs() <= tol,
                "log(2^{j}) = {got} vs {want} (tol {tol})"
            );
        }
    }

    #[test]
    fn mul_2x5_schoolbook() {
        let m = u32::MAX;
        // (2^64-1) * (2^160-1) = 2^224 - 2^160 - 2^64 + 1
        assert_eq!(mul_2x5([m, m], [m, m, m, m, m]), [1, 0, m, m, m, m - 1, m]);
        // 2^32 * 1 = 2^32
        assert_eq!(mul_2x5([0, 1], [1, 0, 0, 0, 0]), [0, 1, 0, 0, 0, 0, 0]);
        // at the saturation rail the octave product stays in six limbs and
        // the candidate count stays tiny (x*log2(e) = 34.62 at x = 24)
        let x = 24u64 << 32;
        let prod = mul_2x5([x as u32, (x >> 32) as u32], LOG2E_LIMBS);
        assert_eq!(prod[6], 0, "octave product must stay in 6 limbs");
        assert!(prod[5] <= 35, "octave candidate out of range");
    }

    #[test]
    fn exp2_integer_exponents_exact() {
        assert_eq!(exp2(Fix::ZERO), Fix::ONE);
        for j in -32i64..=30 {
            assert_eq!(
                exp2(Fix::from_raw(j << 32)).raw(),
                1i64 << (j + 32),
                "exp2({j}) must be exact"
            );
        }
        // rails: 2^31 and up leave the type (exact, not clamped mid-range);
        // 2^-33 is raw 0.5 (ties half-up to 1); 2^-33.5 rounds to zero
        assert_eq!(exp2(Fix::from_i32(31)), Fix::MAX);
        assert_eq!(exp2(Fix::from_raw(32i64 << 32)), Fix::MAX);
        assert_eq!(exp2(Fix::from_raw(-33i64 << 32)).raw(), 1);
        assert_eq!(exp2(Fix::from_raw(-34i64 << 32)), Fix::ZERO);
        assert_eq!(exp2(Fix::from_raw(-(33i64 << 32) - (1i64 << 31))), Fix::ZERO);
    }

    #[test]
    fn exp2_golden_points() {
        // exp2(0.5) == sqrt(2): two independent paths, one grid point
        assert_eq!(exp2(Fix::from_raw(1i64 << 31)).raw(), 6_074_001_000);
        assert_eq!(exp2(Fix::from_raw(-(1i64 << 31))).raw(), 3_037_000_500);
        assert_eq!(exp2(Fix::from_raw(429496730)).raw(), 4_603_231_971); // 0.1
        assert_eq!(exp2(Fix::from_raw(-429496730)).raw(), 4_007_346_184);
        assert_eq!(exp2(Fix::from_raw((2i64 << 32) + (1i64 << 31))).raw(), 24_296_004_000);
        assert_eq!(
            exp2(Fix::from_raw((30i64 << 32) + (3i64 << 30))).raw(),
            7_755_900_482_342_530_395
        );
    }

    #[test]
    fn exp2_monotone_nonnegative() {
        // 2^x is strictly increasing and positive: spot grid
        let mut v = -34i64 << 32;
        let mut prev = 0i64;
        while v <= 31i64 << 32 {
            let got = exp2(Fix::from_raw(v)).raw();
            assert!(got >= prev, "exp2 must be nondecreasing at {v}");
            prev = got;
            v += 61 << 20;
        }
    }

    #[test]
    fn log2_powers_of_two_exact() {
        assert_eq!(log2(Fix::ONE), Fix::ZERO);
        for j in -32i64..=30 {
            assert_eq!(
                log2(Fix::from_raw(1i64 << (j + 32))).raw(),
                j << 32,
                "log2(2^{j}) must be exact"
            );
        }
        // non-positive inputs follow log's rail
        assert_eq!(log2(Fix::ZERO), Fix::MIN);
        assert_eq!(log2(Fix::from_raw(-1)), Fix::MIN);
        assert_eq!(log2(Fix::MIN), Fix::MIN);
    }

    #[test]
    fn log2_golden_points() {
        assert_eq!(log2(Fix::from_i32(3)).raw(), 6_807_362_106);
        assert_eq!(log2(Fix::from_i32(10)).raw(), 14_267_572_527);
        assert_eq!(log2(Fix::from_raw(429496730)).raw(), -14_267_572_521); // 0.1
        assert_eq!(log2(Fix::from_raw((1i64 << 32) + (1i64 << 31))).raw(), 2_512_394_810);
        assert_eq!(log2(Fix::MAX).raw(), 133_143_986_175);
    }

    #[test]
    fn exp2_log2_inverse_pair() {
        // exp2 (0.001 ulp) and log2 (0.083 ulp) compose to a few ulps,
        // scaling with |x| through exp2's relative error
        let vs = [
            Fix::from_f64(0.5),
            Fix::from_f64(-0.5),
            Fix::from_f64(1.5),
            Fix::from_f64(3.7),
            Fix::from_f64(-2.9),
            Fix::from_f64(10.0),
            Fix::from_f64(-10.0),
        ];
        for &v in &vs {
            let back = log2(exp2(v));
            let tol = ((v.raw().abs() >> 32) + 4).max(4);
            assert!(
                (back - v).raw().abs() <= tol,
                "log2(exp2({v:?})) = {back:?} (tol {tol})"
            );
        }
    }

    #[test]
    fn exp2_log2_float_wrappers() {
        use crate::sqrt::sqrt_f64;
        // exact round-trips through the conversion boundary
        assert_eq!(exp2_f64(10.0), 1024.0);
        assert_eq!(exp2_f64(-1.0), 0.5);
        assert_eq!(exp2_f32(10.0f32), 1024.0f32);
        assert_eq!(exp2_f32(0.5f32), core::f32::consts::SQRT_2); // the sqrt(2) grid point
        // exp2(0.5) == sqrt(2): the cross-agreement survives the conversion
        assert_eq!(exp2_f64(0.5), sqrt_f64(2.0));
        assert_eq!(exp2_f64(0.5), 1.4142135623842478);
        assert_eq!(log2_f64(8.0), 3.0);
        assert_eq!(log2_f64(0.25), -2.0);
        assert_eq!(log2_f32(3.0f32), 1.5849625f32);
        assert_eq!(log2_f64(3.0), 1.5849625007249415);
        // rails and NaN through the documented conversion rules
        assert_eq!(exp2_f64(f64::NAN), 1.0);
        assert_eq!(exp2_f64(f64::INFINITY), Fix::MAX.to_f64());
        assert_eq!(exp2_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp2_f64(100.0), Fix::MAX.to_f64()); // overflow rail
        assert_eq!(log2_f64(f64::NAN), -2147483648.0);
        assert_eq!(log2_f64(0.0), -2147483648.0);
        assert_eq!(log2_f64(-4.0), -2147483648.0);
        assert_eq!(log2_f64(f64::INFINITY), log2(Fix::MAX).to_f64());
        // MAX converts to exactly 2147483648.0 in f64 (one ulp above the
        // true max value — the f64 grid has no room for the difference)
        assert_eq!(Fix::MAX.to_f64(), 2147483648.0);
    }

    #[test]
    fn expm1_golden() {
        // bit-exact vectors from codegen/gen_hyperbolic.py (mpmath-60 audited)
        assert_eq!(expm1(Fix::ZERO).raw(), 0);
        assert_eq!(expm1(Fix::from_raw(1)).raw(), 1);
        assert_eq!(expm1(Fix::from_raw(2)).raw(), 2);
        assert_eq!(expm1(Fix::from_raw(1073741824)).raw(), 1219879876);
        assert_eq!(expm1(Fix::from_raw(858993459)).raw(), 950917605);
        assert_eq!(expm1(Fix::from_raw(2147483648)).raw(), 2786236642);
        assert_eq!(expm1(Fix::from_raw(2147483649)).raw(), 2786236643);
        assert_eq!(expm1(Fix::from_raw(11674931555)).raw(), 60792093437);
        assert_eq!(expm1(Fix::from_raw(-858993459)).raw(), -778545487);
        assert_eq!(expm1(Fix::from_raw(-2147483649)).raw(), -1689937949);
        assert_eq!(expm1(Fix::from_raw(42949672960)).raw(), 94598655278302);
        assert_eq!(expm1(Fix::from_raw(90194313216)).raw(), 5664270444216265467);
        assert_eq!(expm1(Fix::from_raw(103079215104)).raw(), 9223372036854775807);
        assert_eq!(expm1(Fix::from_raw(-103079215104)).raw(), -4294967296);
        assert_eq!(expm1(Fix::from_raw(9223372036854775802)).raw(), 9223372036854775807);
        // the boundary rails
        assert_eq!(expm1(Fix::MAX), Fix::MAX);
        assert_eq!(expm1(Fix::MIN), -Fix::ONE);
    }

    #[test]
    fn log1p_golden() {
        assert_eq!(log1p(Fix::ZERO).raw(), 0);
        assert_eq!(log1p(Fix::from_raw(1)).raw(), 1);
        assert_eq!(log1p(Fix::from_raw(2)).raw(), 2);
        assert_eq!(log1p(Fix::from_raw(1073741824)).raw(), 958394255);
        assert_eq!(log1p(Fix::from_raw(858993459)).raw(), 783065124);
        assert_eq!(log1p(Fix::from_raw(2147483648)).raw(), 1741459379);
        assert_eq!(log1p(Fix::from_raw(2147483649)).raw(), 1741459380);
        assert_eq!(log1p(Fix::from_raw(-858993459)).raw(), -958394255);
        assert_eq!(log1p(Fix::from_raw(-2147483649)).raw(), -2977044474);
        assert_eq!(log1p(Fix::from_raw(-4294967295)).raw(), -95265423098);
        assert_eq!(log1p(Fix::from_raw(-4294967296)).raw(), -9223372036854775808);
        assert_eq!(log1p(Fix::from_raw(9223372036854775807)).raw(), 92288378626);
        assert_eq!(log1p(Fix::from_raw(8589934597)).raw(), 4718503852);
        // the boundary rails
        assert_eq!(log1p(-Fix::ONE), Fix::MIN);
        assert_eq!(log1p(Fix::MIN), Fix::MIN);
        assert_eq!(log1p(Fix::MAX), log(Fix::MAX));
    }

    #[test]
    fn expm1_log1p_composition() {
        // expm1(x) + 1 == exp(x) on the exp path (|x| > 1/2), 1 ulp apart
        for &v in &[1073741824i64, 11674931555, 42949672960] {
            let x = Fix::from_raw(v);
            let d = (expm1(x).add(Fix::ONE) - exp(x)).raw().abs();
            assert!(d <= 1, "expm1+1 vs exp at {v}: {d}");
        }
        // log1p(x) == log(1 + x) on the log path, 2 ulps apart
        for &v in &[1073741824i64, -1073741825, 8589934592] {
            let x = Fix::from_raw(v);
            let d = (log1p(x) - log(Fix::ONE.add(x))).raw().abs();
            assert!(d <= 2, "log1p vs log(1+x) at {v}: {d}");
        }
        // the inverse round trip log1p(expm1(x)) == x, 3 ulps of slack
        for &v in &[858993459i64, 1073741824, -858993459, -1073741825, 4096, -4096] {
            let x = Fix::from_raw(v);
            let back = log1p(expm1(x));
            assert!((back - x).raw().abs() <= 3, "log1p(expm1({v})) = {back:?}");
        }
        // and expm1(log1p(x)) == x on the positive series domain
        for &v in &[858993459i64, 4096, -4096] {
            let x = Fix::from_raw(v);
            let back = expm1(log1p(x));
            assert!((back - x).raw().abs() <= 3, "expm1(log1p({v})) = {back:?}");
        }
    }

    #[test]
    fn expm1_log1p_float_wrappers() {
        // exact round-trips through the conversion boundary; the literals
        // are the fix values' exact f64/f32 conversions (within the audit
        // bounds of the true constants), from gen_hyperbolic.py
        assert_eq!(expm1_f64(1.0), 1.7182818283326924);
        assert_eq!(expm1_f64(0.001), 0.001000500051304698);
        assert_eq!(expm1_f64(-1.0), -0.6321205587591976);
        assert_eq!(expm1_f32(1.0f32), 1.7182819f32);
        assert_eq!(log1p_f64(0.5), 0.4054651081096381);
        assert_eq!(log1p_f64(-0.5), -0.6931471806019545);
        assert_eq!(log1p_f64(1.0), 0.6931471806019545);
        assert_eq!(log1p_f32(0.5f32), 0.4054651f32);
        // rails and NaN through the documented conversion rules
        assert_eq!(expm1_f64(f64::NAN), 0.0);
        assert_eq!(expm1_f64(f64::INFINITY), 2147483648.0);
        assert_eq!(expm1_f64(f64::NEG_INFINITY), -1.0);
        assert_eq!(expm1_f64(100.0), 2147483648.0); // overflow rail
        assert_eq!(log1p_f64(f64::NAN), 0.0);
        assert_eq!(log1p_f64(-1.0), -2147483648.0);
        assert_eq!(log1p_f64(-2.0), -2147483648.0);
        assert_eq!(log1p_f64(f64::NEG_INFINITY), -2147483648.0);
        assert_eq!(log1p_f64(f64::INFINITY), log(Fix::MAX).to_f64());
    }
}
