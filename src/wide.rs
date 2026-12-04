//! The wide-mode function cores: [`wexp`], [`wlog`], [`wexpm1`], [`wlog1p`]
//! (Wq -> Wq) and the `*_wide` convenience family (`exp_wide`, `log_wide`,
//! `sinh_wide`, ... — Fix -> Fix) that promotes, computes entirely at
//! Q63.64 and rounds ONCE at the Q31.32 boundary. Audited against a
//! 60-digit reference: every `*_wide` wrapper is CORRECTLY ROUNDED at the
//! Q31.32 grid (max |error| <= 0.5 ulp over ~110k points — the pipeline's
//! own error is ~2^-32 of a Q31.32 ulp, so only a true value sitting
//! within that of a half-grid point could double-round, and none of the
//! audited points did); the Wq-native cores audit at the wide scale
//! (wexp/wexpm1 max 1.44 wide ulps, wlog 0.81, the hyperbolic compositions
//! <= 0.82).
//!
//! Branch structure (mirrored 1:1 by `codegen/gen_wide.py`, whose integer
//! simulator is the bit-exact golden source):
//!
//! * `wexp`: the octave count `k = round_half_up(x*log2(e))` from the
//!   EXACT signed 256-bit product with the 128-fractional-bit `log2(e)`
//!   constant (ties impossible: log2(e) is irrational); the reduced
//!   argument `r = x - k*ln2` is formed EXACTLY at 2^128 scale in 256-bit
//!   arithmetic and STAYS there through the degree-13 pinned minimax of
//!   `exp(r)-1` (rounding r to Q63.64 first would cost up to ~0.3 Q31.32
//!   ulps of the result and break the correctly-rounded guarantee near
//!   half-grid points); one final round-half-up scaling by `2^k`. Rails:
//!   `|x| >= 44` (63*ln2 = 43.67 < 44 < 44.36 — exp's boundary IS the
//!   wide saturation), `x <= -44` -> zero.
//! * `wlog`: exact power-of-two normalization `x = 2^k * m` (k from the
//!   raw's MSB, m in [1, 2)), `s = (m-1)/(m+1)` at Q1.126 through the
//!   192-step restoring divider, degree-22 series with the EXACT rational
//!   coefficients `1/(2n+1)` quantized to Q1.126 (tail `(1/3)^45 < 2^-71`),
//!   `k*ln2 + log(m)` summed in 256 bits, one final rounding. `x <= 0`
//!   saturates to `Wq::MIN`.
//! * `wexpm1` / `wlog1p`: pinned minimax in `x` on `|x| <= 1/2` (degrees
//!   12 and 47 — the `x = -1` branch point of log1p bounds its coefficient
//!   decay at ~2.73^-k, which is why one polynomial is short and the other
//!   is long), the exact integer difference/addition with `wexp`/`wlog`
//!   above, rails composing with the cores'.
//! * Wide hyperbolics (private cores, exposed through the `*_wide`
//!   wrappers): pinned series in the EXACT 256-bit square `a^2` on
//!   `|a| <= 1/2` (never a rounded multiply — the M10 lesson at wide
//!   scale); `(wexp(a) +- wexp(-a))/2` up to the wide exp saturation at
//!   `63*ln2 = 43.67` (double the Q31.32 core's octave range — the wide
//!   output grid carries `e^x * 2^64` past the old 21.49 boundary); the
//!   exact `e^(x-ln2) -+ e^(-x-ln2)` identities for the last sliver up to
//!   the rail. `tanh` rails at exactly `+-1`; `asinh`/`acosh` never
//!   saturate (`asinh(MAX_WQ) = ln(2*MAX_WQ) = 43.72` still fits); `atanh`
//!   rails `|x| >= 1` to `+-MAX`.

use crate::consts::{
    LN2_0, LN2_1, LN2_2, LN2_3, LOG2E_LIMBS, WEXP_COEFFS, WEXPM1_COEFFS, WLOG1P_COEFFS,
    WLOG_COEFFS, WCOSH_COEFFS, WASINH_COEFFS, WATANH_COEFFS, WSINH_COEFFS,
};
use crate::fix::Fix;
use crate::trig::Wide;
use crate::wq::{
    mag4_ge, mag4_sub, mag8_shl1_or, mul_w128_signed, shr256_rnd, u256_add, u256_neg, u256_sub,
    w128_from_mag, w128_mag, w256_shl64, Wq, U256,
};

/// ln2 at the Q63.64 raw scale: `ln2 * 2^64`, the top 64 bits of the
/// 128-fractional-bit constant (hi limb 0 — the value sits just below
/// 2^64, so the raw fits a signed 128-bit as `Wide(0, LN2_WQ_LO)`; note
/// `ln2 * 2^128` itself does NOT fit a signed 128-bit word, which is why
/// every ln2 use here runs through 128-bit-fitting pieces).
const LN2_WQ_LO: u64 = ((LN2_0 as u64) << 32) | LN2_1 as u64;

/// The dropped tail of the 128-fractional-bit constant: the full constant
/// is `LN2_WQ_LO * 2^64 + LN2_TAIL_LO` (`LN2_128 >> 64` in the simulator).
const LN2_TAIL_LO: u64 = ((LN2_2 as u64) << 32) | LN2_3 as u64;

/// The two 128-bit-fitting pieces of the ln2 constant, for `wexp`'s exact
/// `k * ln2 * 2^128` product.
const LN2_WQ_W: Wide = Wide(0, LN2_WQ_LO);
const LN2_TAIL_W: Wide = Wide(0, LN2_TAIL_LO);

/// ln2 as a Q63.64 [`Wq`] constant (the sinh/cosh sliver identity and the
/// asinh/acosh octave term — truncated at 2^-64, which costs ~1 wide ulp
/// only inside the sliver identity, documented).
const LN2_WQ: Wq = Wq::from_bits(0, LN2_WQ_LO);

/// `ln2 * 2^126`, the simulator's `LN2_128 >> 2` (an exact shift; the
/// value sits just below 2^126, inside the signed 128-bit range), `wlog`'s
/// octave term.
const LN2_126: Wide = Wide(
    (LN2_WQ_LO >> 2) as i64,
    ((LN2_WQ_LO & 3) << 62) | (LN2_TAIL_LO >> 2),
);

/// Wide exp saturation rails as raw pairs: `|x| >= 44` (raw 44 * 2^64).
/// exp's true boundary `63*ln2 = 43.67` sits inside, reproduced exactly by
/// the octave logic; `44*ln2 = 63.4` puts k beyond the scaling range.
const WEXP_SAT_HI: (i64, u64) = (44, 0);
const WEXP_SAT_LO: (i64, u64) = (-44, 0);

/// Magnitude rails, as (hi, lo) raw pairs: 0.5, 1.5, 43 (the wide
/// exp saturation at 63*ln2 = 43.67), and 2^31.5 (where a^2 saturates).
const HALF_MAG: (u64, u64) = (0, 1u64 << 63);
const TANH_MAG: (u64, u64) = (1, 1u64 << 63); // 1.5
const MID_MAG: (u64, u64) = (43, 0); // 43.0: wexp rails just above
const SQRT_MAG: (u64, u64) = (3037000499, 0); // 2^31.5

const TWO: Wq = Wq::from_bits(2, 0);

/// A Q1.126 coefficient pair as a `Wide`.
const fn cw(p: (i64, u64)) -> Wide {
    Wide(p.0, p.1)
}

/// The exact signed 256-bit product `|x| * log2(e) * 2^128` for the octave
/// count: a 4-limb magnitude by the 5-limb LOG2E constant (the value
/// `1.443 * 2^128` does not fit a signed 128-bit word, so it keeps its
/// own 5-limb schoolbook). The product is `< 2^127 * 2^128.53 < 2^255.6`,
/// inside the 256-bit register.
const fn exp_octave_prod(mag_hi: u64, mag_lo: u64) -> U256 {
    let x = [
        mag_lo as u32,
        (mag_lo >> 32) as u32,
        mag_hi as u32,
        (mag_hi >> 32) as u32,
    ];
    let mut r = [0u32; 8];
    let mut i = 0;
    while i < 4 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 5 {
            let cur = r[i + j] as u64 + x[i] as u64 * LOG2E_LIMBS[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 5;
        while carry != 0 && k < 8 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    r
}

/// The exact 256-bit product of a 256-bit two's complement value by a
/// signed 128-bit value (8 x 4 32-bit limbs schoolbook; the accumulator
/// bound matches `mul_w128_signed`).
pub(crate) const fn mul_u256_by_wide(t: U256, w: Wide) -> U256 {
    let (w_hi, w_lo, wneg) = w128_mag(w);
    let y = [
        w_lo as u32,
        (w_lo >> 32) as u32,
        w_hi as u32,
        (w_hi >> 32) as u32,
    ];
    let mut r = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 4 && i + j < 8 {
            let cur = r[i + j] as u64 + t[i] as u64 * y[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 4;
        while carry != 0 && k < 8 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    if wneg {
        u256_neg(r)
    } else {
        r
    }
}

/// Narrowing of a 256-bit two's complement value to 128 bits without
/// rounding (pure truncation of zero high limbs — only for values whose
/// 128-bit fit is guaranteed by the caller's bounds; `shr256_rnd(p, 0)`
/// performs the same narrowing with its fit check).
pub(crate) const fn narrow256(p: U256) -> Wide {
    let lo = ((p[1] as u64) << 32) | p[0] as u64;
    let hi = ((p[3] as u64) << 32) | p[2] as u64;
    Wide(hi as i64, lo)
}

/// `exp` of a wide-mode value: `Wq -> Wq`, saturating at the rails.
///
/// Maximum error 1.44 wide ulps over the whole domain (1 wide ulp =
/// 2^-64; absolute for |result| <= 1, relative above). The octave count is
/// correctly rounded for every input; the reduced argument is EXACT
/// (256-bit formation against the 128-fractional-bit ln2 constant — no
/// rounding before the series, unlike the Q31.32 core); the degree-13
/// pinned minimax carries the series error ~1e-23. Rails: saturation to
/// `Wq::MAX` where `e^x * 2^64` leaves the 128-bit range (`x >= 63*ln2`),
/// zero below `x = -66*ln2` — double the Q31.32 core's exponent range.
///
/// ```
/// use swmath::{wexp, Wq};
/// let r = wexp(Wq::from_bits(1, 0)); // e^1 at Q63.64
/// assert_eq!((r.hi(), r.lo()), (2, 13249961062380153451)); // e
/// assert_eq!(wexp(Wq::ZERO), Wq::ONE);
/// assert_eq!(wexp(Wq::MAX), Wq::MAX);  // the wide rail
/// assert_eq!(wexp(-Wq::MAX), Wq::ZERO);
/// ```
pub fn wexp(x: Wq) -> Wq {
    let sv = x.raw128();
    if (sv.0, sv.1) >= WEXP_SAT_HI {
        return Wq::MAX;
    }
    if (sv.0, sv.1) <= WEXP_SAT_LO {
        return Wq::ZERO;
    }
    // k = round_half_up(x * log2(e)) from the exact signed 256-bit product
    let (mag_hi, mag_lo, neg) = w128_mag(sv);
    let prod = exp_octave_prod(mag_hi, mag_lo);
    let prod_signed = if neg { u256_neg(prod) } else { prod };
    let k = shr256_rnd(prod_signed, 192).low_i64();
    debug_assert!((-70..=70).contains(&k), "wide exp octave count out of range");
    // r = x - k*ln2, EXACT at 2^128 scale in 256 bits; the Horner keeps r
    // at that scale (rounding r to Q63.64 first would cost up to ~0.3
    // Q31.32 ulps of the final result)
    // r = x - k*ln2, EXACT at the 2^128 scale in 256 bits: ln2*2^128 does
    // not fit a signed 128-bit word, so the k*ln2 product runs in two
    // 128-bit-fitting pieces (k*ln2*2^64 shifted, and k*tail) — the sum is
    // the exact 256-bit k*ln2*2^128, and the Horner keeps r at that scale
    // (rounding r to Q63.64 first would cost up to ~0.3 Q31.32 ulps of the
    // final result)
    let kw = Wide(k >> 63, k as u64);
    let p1 = narrow256(mul_w128_signed(kw, LN2_WQ_W)); // k * ln2 * 2^64
    let p2 = narrow256(mul_w128_signed(kw, LN2_TAIL_W)); // k * tail
    let r256 = u256_sub(u256_sub(w256_shl64(sv), w256_shl64(p1)), w256_from_pair(p2));
    // the Horner keeps r at the exact 2^128 scale (U256 x Wide products,
    // shift 128 back to Q1.126) — rounding r to Q63.64 first would cost up
    // to ~0.3 Q31.32 ulps of the final result
    let mut h = cw(*WEXP_COEFFS.last().unwrap());
    let mut i = WEXP_COEFFS.len() - 2;
    while i >= 1 {
        h = cw(WEXP_COEFFS[i]).add_wide(shr256_rnd(mul_u256_by_wide(r256, h), 128));
        i -= 1;
    }
    let e = cw(WEXP_COEFFS[0]).add_wide(shr256_rnd(mul_u256_by_wide(r256, h), 128));
    // result = e^x * 2^64 = E * 2^(k - 62)
    if k >= 64 {
        return Wq::MAX;
    }
    if k == 63 {
        // e^x * 2^64 >= 2^127 <=> exp(r) >= 1 <=> E >= 2^126 (exact boundary)
        if e.0 >= (1i64 << 62) {
            return Wq::MAX;
        }
        return Wq::from_wide(Wide(e.0 << 1, (e.1 << 1) | ((e.0 as u64) >> 63)));
    }
    if k <= -66 {
        return Wq::ZERO;
    }
    Wq::from_wide(shr256_rnd(w256_from_pair(e), (62 - k) as u32))
}

/// 128-bit unsigned right shift (`s` in 0..=64; the wide-log
/// normalization never shifts further).
pub(crate) const fn w128_shr(w: Wide, s: u32) -> Wide {
    if s == 0 {
        return w;
    }
    Wide(w.0 >> s, (w.1 >> s) | ((w.0 as u64) << (64 - s)))
}

/// 128-bit unsigned left shift (`s` in 0..=64; the shifted value is
/// guaranteed to stay inside 128 bits by the caller — `s = 64` only for
/// the `x = 1` input, whose normalized mantissa is `(sv.1, 0)`).
pub(crate) const fn w128_shl(w: Wide, s: u32) -> Wide {
    if s == 0 {
        return w;
    }
    if s >= 64 {
        return Wide(w.1 as i64, 0);
    }
    Wide(
        (((w.0 << s) as u64) | (w.1 >> (64 - s))) as i64,
        w.1 << s,
    )
}

/// A signed 128-bit value as a 256-bit two's complement.
pub(crate) const fn w256_from_pair(w: Wide) -> U256 {
    let sext = if w.0 < 0 { 0xFFFF_FFFFu32 } else { 0 };
    [
        w.1 as u32,
        (w.1 >> 32) as u32,
        w.0 as u32,
        (w.0 >> 32) as u32,
        sext,
        sext,
        sext,
        sext,
    ]
}

/// 64-bit pair compare: `a >= b`.
const fn w2_ge(a: (u64, u64), b: (u64, u64)) -> bool {
    if a.0 != b.0 {
        return a.0 > b.0;
    }
    a.1 >= b.1
}

/// The restoring divider over the exact 192-bit dividend
/// `n_hi * 2^128 + n_mid * 2^64 + n_lo` by the 128-bit divisor
/// `d_hi * 2^64 + d_lo`: both registers shift in on every one of the 192
/// iterations (the quotient register collects each produced bit at weight
/// `2^bitpos`, which IS the quotient — the dividend's limb alignment
/// carries the scale), the remainder ends as the exact `N mod d`. Shared
/// by `Wq::div`'s shape and the wide log's `s` division.
const fn udiv192(
    n_hi: u64,
    n_mid: u64,
    n_lo: u64,
    d_hi: u64,
    d_lo: u64,
) -> ((u64, u64), (u64, u64)) {
    let d: [u32; 4] = [
        d_lo as u32,
        (d_lo >> 32) as u32,
        d_hi as u32,
        (d_hi >> 32) as u32,
    ];
    let mut r = [0u32; 4];
    let mut q = [0u32; 8];
    let mut i = 0u32;
    while i < 192 {
        let bitpos = 191 - i;
        let bit = if bitpos >= 128 {
            (n_hi >> (bitpos - 128)) & 1
        } else if bitpos >= 64 {
            (n_mid >> (bitpos - 64)) & 1
        } else {
            (n_lo >> bitpos) & 1
        };
        // the register shifts up one position and the pulled dividend bit
        // enters at limb 0's bottom (the same little-endian shift as
        // mag4_shl1_or)
        r = [
            (r[0] << 1) | bit as u32,
            (r[1] << 1) | r[0] >> 31,
            (r[2] << 1) | r[1] >> 31,
            (r[3] << 1) | r[2] >> 31,
        ];
        if mag4_ge(r, d) {
            r = mag4_sub(r, d);
            q = mag8_shl1_or(q, 1);
        } else {
            q = mag8_shl1_or(q, 0);
        }
        i += 1;
    }
    let qhi = ((q[3] as u64) << 32) | q[2] as u64;
    let qlo = ((q[1] as u64) << 32) | q[0] as u64;
    let rhi = ((r[3] as u64) << 32) | r[2] as u64;
    let rlo = ((r[1] as u64) << 32) | r[0] as u64;
    ((qhi, qlo), (rhi, rlo))
}

/// `log` of a wide-mode value: `Wq -> Wq`, saturating to `Wq::MIN` for
/// `x <= 0`.
///
/// Maximum error 0.81 wide ulps over the whole domain. The normalization
/// `x = 2^k * m` is exact (a pure shift), `s = (m-1)/(m+1)` is computed at
/// Q1.126 through the 192-step restoring divider, the degree-22 series
/// with the EXACT rational coefficients `1/(2n+1)` has tail `(1/3)^45 <
/// 2^-71`, and the octave sum `k*ln2 + log(m)` is formed in 256 bits with
/// one final rounding — the wide log is MORE accurate than the wide exp
/// because nothing between the exact normalization and the final rounding
/// quantizes.
///
/// ```
/// use swmath::{wlog, Wq};
/// let r = wlog(Wq::from_bits(2, 0)); // ln 2 at Q63.64
/// assert_eq!((r.hi(), r.lo()), (0, 12786308645202655660));
/// assert_eq!(wlog(Wq::ZERO), Wq::MIN);  // the ln(0+) rail
/// assert_eq!(wlog(-Wq::ONE), Wq::MIN);  // x <= 0 rails like log
/// ```
pub fn wlog(x: Wq) -> Wq {
    let sv = x.raw128();
    if sv.0 < 0 || (sv.0 == 0 && sv.1 == 0) {
        return Wq::MIN;
    }
    // exact normalization x = 2^k * m, m in [1, 2)
    let msb: i32 = if sv.0 != 0 {
        127 - sv.0.leading_zeros() as i32
    } else {
        63 - sv.1.leading_zeros() as i32
    };
    let k = msb - 64;
    let m = if k >= 0 {
        w128_shr(sv, k as u32)
    } else {
        w128_shl(sv, (-k) as u32)
    };
    debug_assert!(m.0 >= 1 && m.0 <= 2, "wide log normalization out of range");
    let num = Wide(m.0 - 1, m.1); // m - 1: m >= 2^64, no borrow
    let den = Wide(m.0 + 1, m.1); // m + 1: m < 2^65, no overflow
    // s = (m-1)/(m+1) at Q1.126: the dividend is num * 2^126 (192 bits) —
    // num's bits 2..63 land at dividend bits 128..189 (n_hi bits 0..61),
    // num's bits 0..1 land at dividend bits 126..127 (n_mid bits 62..63);
    // num.0 is 0 (m < 2), so the dividend's top two bits are zero
    let n_hi = (num.1 >> 2) | (((num.0 as u64) & 3) << 62);
    let n_mid = (num.1 & 3) << 62;
    let ((s_hi, s_lo), (rem_hi, rem_lo)) = udiv192(n_hi, n_mid, 0, den.0 as u64, den.1);
    // round-half-up: bump iff 2*rem >= den <=> rem >= (den + 1) >> 1 (the
    // +1 enters at bit 0 of the 128-bit word, carrying into hi)
    let (lo1, ov) = den.1.overflowing_add(1);
    let hi1 = (den.0 as u64).wrapping_add(ov as u64);
    let ceil_lo = (lo1 >> 1) | ((hi1 & 1) << 63);
    let ceil_hi = hi1 >> 1;
    // the divider's q carries the floor; apply the half-up bump
    let (s_hi, s_lo) = if w2_ge((rem_hi, rem_lo), (ceil_hi, ceil_lo)) {
        (s_hi, s_lo.wrapping_add(1))
    } else {
        (s_hi, s_lo)
    };
    let sw = Wide(s_hi as i64, s_lo);
    debug_assert!(
        sw.0 >= 0 && sw.0 <= (1i64 << 62),
        "wide log s out of range: sv=({:#x}, {:#x}) k={} m=({:#x}, {:#x}) num=({:#x}, {:#x}) den=({:#x}, {:#x}) n_hi={:#x} n_mid={:#x} s=({:#x}, {:#x})",
        sv.0, sv.1, k, m.0, m.1, num.0, num.1, den.0, den.1, n_hi, n_mid, sw.0, sw.1
    );
    // t = s^2 at Q1.126
    let t = shr256_rnd(mul_w128_signed(sw, sw), 126);
    let tw = shr256_rnd(w256_from_pair(t), 0);
    // Horner with the exact rationals 1/(2n+1) at Q1.126
    let mut h = cw(*WLOG_COEFFS.last().unwrap());
    let mut i = WLOG_COEFFS.len() - 2;
    while i >= 1 {
        h = cw(WLOG_COEFFS[i]).add_wide(shr256_rnd(mul_w128_signed(tw, h), 126));
        i -= 1;
    }
    let a = cw(WLOG_COEFFS[0]).add_wide(shr256_rnd(mul_w128_signed(tw, h), 126));
    let logm = shr256_rnd(mul_w128_signed(sw, a), 125); // 2*s*R * 2^126
    let total = u256_add(mul_w128_signed(Wide((k as i64) >> 63, (k as i64) as u64), LN2_126), w256_from_pair(logm));
    Wq::from_wide(shr256_rnd(total, 62))
}

/// `exp(x) - 1` of a wide-mode value: `Wq -> Wq`.
///
/// Relative accuracy near zero is the whole point (the same argument as
/// the Q31.32 `expm1`): a pinned degree-12 minimax in `x` on `|x| <= 1/2`
/// (constant term exactly `2^126`, so `wexpm1(2^-64) == 2^-64` bit-exact),
/// `wexp(x) - 1` above with exp's saturation rail absorbed to `Wq::MAX`
/// and `x <= -44` giving exactly `-1`. Maximum error 1.44 wide ulps.
///
/// ```
/// use swmath::{wexp, wexpm1, Wq};
/// let r = wexpm1(Wq::from_bits(1, 0)); // e - 1
/// assert_eq!((r.hi(), r.lo()), (1, 13249961062380153451));
/// assert_eq!(wexpm1(Wq::ZERO), Wq::ZERO);
/// // the composition wexpm1(x) + 1 == wexp(x) holds on the exp path:
/// let x = Wq::from_bits(1, 0);
/// assert_eq!(wexpm1(x).add(Wq::ONE), wexp(x));
/// assert_eq!(wexpm1(Wq::MAX), Wq::MAX);
/// ```
pub fn wexpm1(x: Wq) -> Wq {
    let sv = x.raw128();
    if (sv.0, sv.1) >= WEXP_SAT_HI {
        return Wq::MAX;
    }
    let av = w128_mag(sv);
    if av.0 == 0 && av.1 <= (1u64 << 63) {
        // |x| <= 1/2: x * (1 + x * M(x)) with the pinned leading 2^126
        let mut h = cw(*WEXPM1_COEFFS.last().unwrap());
        let mut i = WEXPM1_COEFFS.len() - 2;
        while i >= 1 {
            h = cw(WEXPM1_COEFFS[i]).add_wide(shr256_rnd(mul_w128_signed(sv, h), 64));
            i -= 1;
        }
        let e = cw(WEXPM1_COEFFS[0]).add_wide(shr256_rnd(mul_w128_signed(sv, h), 64));
        let res = shr256_rnd(mul_w128_signed(sv, e), 126);
        return Wq::from_wide(res);
    }
    let e = wexp(x);
    if e == Wq::MAX {
        return Wq::MAX;
    }
    e.sub(Wq::ONE)
}

/// `ln(1 + x)` of a wide-mode value: `Wq -> Wq`.
///
/// A pinned degree-47 minimax in `x` on `|x| <= 1/2` (the branch point at
/// `x = -1` bounds the coefficient decay at ~2.73^-k — the wide target's
/// 2^-67 relative accuracy is what forces the long polynomial; the
/// Q31.32-era degree 20 would leave a ~1e-13 fit error, thousands of wide
/// ulps), `wlog(1 + x)` above with the EXACT saturating addition in
/// between. Rails: `x <= -1` saturates to `Wq::MIN`. Maximum error 0.98
/// wide ulps.
///
/// ```
/// use swmath::{wlog1p, Wq};
/// let r = wlog1p(Wq::from_bits(0, 9223372036854775808)); // ln 1.5
/// assert_eq!((r.hi(), r.lo()), (0, 7479511080090283979));
/// assert_eq!(wlog1p(Wq::ZERO), Wq::ZERO);
/// assert_eq!(wlog1p(-Wq::ONE), Wq::MIN); // the ln(0+) rail
/// assert_eq!(wlog1p(Wq::MIN), Wq::MIN);  // x < -1 rails like wlog
/// ```
pub fn wlog1p(x: Wq) -> Wq {
    let sv = x.raw128();
    if (sv.0, sv.1) <= (-1i64, 0u64) {
        return Wq::MIN; // x <= -1: the ln(0+) rail, like wlog of a non-positive
    }
    let av = w128_mag(sv);
    if av.0 == 0 && av.1 <= (1u64 << 63) {
        // |x| <= 1/2: x * (1 + x * N(x)) with the pinned leading 2^126
        let mut h = cw(*WLOG1P_COEFFS.last().unwrap());
        let mut i = WLOG1P_COEFFS.len() - 2;
        while i >= 1 {
            h = cw(WLOG1P_COEFFS[i]).add_wide(shr256_rnd(mul_w128_signed(sv, h), 64));
            i -= 1;
        }
        let e = cw(WLOG1P_COEFFS[0]).add_wide(shr256_rnd(mul_w128_signed(sv, h), 64));
        let res = shr256_rnd(mul_w128_signed(sv, e), 126);
        return Wq::from_wide(res);
    }
    wlog(Wq::ONE.add(x))
}

// ---- wide hyperbolic cores (private; exposed through the *_wide family) ----

/// The round-half-up halving of the mid-branch sums and differences (the
/// simulator's `rnd(d, 1)`): `(d + 1) >> 1`, toward +infinity.
const fn half_up1(v: Wide) -> Wq {
    let v1 = v.add_wide(Wide(0, 1));
    Wq::from_wide(Wide(v1.0 >> 1, (v1.1 >> 1) | ((v1.0 as u64 & 1) << 63)))
}

/// The pinned odd series `a * (1 + a^2 * M(a^2))` with the exact 256-bit
/// square (scale 2^128, Horner shift 128) and one final rounding. `a` is
/// the raw magnitude, `0 < a <= 1/2`.
fn series_w(a: Wide, coeffs: &[(i64, u64)]) -> Wide {
    let t = mul_w128_signed(a, a); // a^2 * 2^128, EXACT (256-bit)
    let mut h = cw(*coeffs.last().unwrap());
    let mut i = coeffs.len() - 2;
    while i >= 1 {
        h = cw(coeffs[i]).add_wide(shr256_rnd(mul_u256_by_wide(t, h), 128));
        i -= 1;
    }
    let s = cw(coeffs[0]).add_wide(shr256_rnd(mul_u256_by_wide(t, h), 128));
    shr256_rnd(mul_u256_by_wide(w256_from_pair(a), s), 126) // f(a) * 2^64
}

/// The pinned even series `1 + a^2 * C(a^2)` (C fit directly, C(0) = 1/2
/// quantizes exactly; the a^2 factor keeps cosh(0) = 1 exact).
fn cosh_series_w(a: Wide, coeffs: &[(i64, u64)]) -> Wide {
    let t = mul_w128_signed(a, a); // a^2 * 2^128, EXACT (256-bit)
    let mut h = cw(*coeffs.last().unwrap());
    let mut i = coeffs.len() - 2;
    while i >= 1 {
        h = cw(coeffs[i]).add_wide(shr256_rnd(mul_u256_by_wide(t, h), 128));
        i -= 1;
    }
    let c = cw(coeffs[0]).add_wide(shr256_rnd(mul_u256_by_wide(t, h), 128));
    let w = shr256_rnd(mul_u256_by_wide(t, c), 128); // (cosh(a)-1) * 2^126
    let wq = w.rnd_shr(62).low_i64(); // (cosh(a)-1) * 2^64, fits i64 (< 0.13 * 2^64)
    Wide(1i64, wq as u64) // cosh(a) * 2^64 = 2^64 + wq: hi limb 1, no carry
}

fn wsinh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    let neg = sv.0 < 0;
    let (a_hi, a_lo, _) = w128_mag(sv);
    let aw = Wq::from_wide(w128_from_mag(a_hi, a_lo, false));
    let res = if (a_hi, a_lo) <= HALF_MAG {
        Wq::from_wide(series_w(w128_from_mag(a_hi, a_lo, false), &WSINH_COEFFS))
    } else if (a_hi, a_lo) <= MID_MAG {
        // (e^a - e^-a) / 2: exact integer difference, half-up halving
        let e1 = wexp(aw);
        let e2 = wexp(aw.neg());
        half_up1(e1.sub(e2).raw128())
    } else {
        // the sliver identity e^(a-ln2) - e^(-a-ln2): wexp rails at
        // 63*ln2 on the ARGUMENT, sinh itself leaves the type at
        // 64*ln2 — the identity covers the gap exactly; the second exp
        // runs on the NEGATED argument (a + ln2 rails above 44 on the
        // positive side, its negation only underflows toward 0)
        let t1 = wexp(aw.sub(LN2_WQ));
        if t1 == Wq::MAX {
            Wq::MAX
        } else {
            t1.sub(wexp(aw.add(LN2_WQ).neg()))
        }
    };
    if neg { res.neg() } else { res }
}

pub(crate) fn wcosh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    let (a_hi, a_lo, _) = w128_mag(sv);
    let aw = Wq::from_wide(w128_from_mag(a_hi, a_lo, false));
    if (a_hi, a_lo) <= HALF_MAG {
        Wq::from_wide(cosh_series_w(w128_from_mag(a_hi, a_lo, false), &WCOSH_COEFFS))
    } else if (a_hi, a_lo) <= MID_MAG {
        // (e^a + e^-a) / 2: exact integer sum, half-up halving
        let e1 = wexp(aw);
        let e2 = wexp(aw.neg());
        half_up1(e1.add(e2).raw128())
    } else {
        let t1 = wexp(aw.sub(LN2_WQ));
        if t1 == Wq::MAX {
            Wq::MAX
        } else {
            t1.add(wexp(aw.add(LN2_WQ).neg()))
        }
    }
}

pub(crate) fn wtanh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    let neg = sv.0 < 0;
    let (a_hi, a_lo, _) = w128_mag(sv);
    let aw = Wq::from_wide(w128_from_mag(a_hi, a_lo, false));
    let res = if (a_hi, a_lo) <= TANH_MAG {
        let two_a = TWO.mul(aw);
        wexpm1(two_a).div(Wq::ONE.add(wexp(two_a)))
    } else {
        let two_a = TWO.mul(aw);
        let t = wexp(two_a.neg());
        Wq::ONE.sub(TWO.mul(t).div(Wq::ONE.add(t)))
    };
    if neg { res.neg() } else { res }
}

fn wasinh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    let neg = sv.0 < 0;
    let (a_hi, a_lo, _) = w128_mag(sv);
    let aw = Wq::from_wide(w128_from_mag(a_hi, a_lo, false));
    let res = if (a_hi, a_lo) <= HALF_MAG {
        Wq::from_wide(series_w(w128_from_mag(a_hi, a_lo, false), &WASINH_COEFFS))
    } else if (a_hi, a_lo) <= SQRT_MAG {
        let a2 = aw.mul(aw);
        let s = Wq::sqrt(Wq::ONE.add(a2));
        wlog(aw.add(s))
    } else {
        // a^2 saturated: ln(a) + ln2 + log1p((sqrt(1+1/a^2)-1)/2)
        let u = Wq::ONE.div(aw.mul(aw));
        let s1 = Wq::sqrt(Wq::ONE.add(u));
        let w = s1.sub(Wq::ONE).div(TWO);
        wlog(aw).add(LN2_WQ).add(wlog1p(w))
    };
    if neg { res.neg() } else { res }
}

fn wacosh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    if (sv.0, sv.1) <= (1, 0) {
        return Wq::ZERO; // clamped to the domain edge: acosh(1) = 0
    }
    if (sv.0, sv.1) < (2, 0) {
        // 1 < x < 2: log1p(t + sqrt(2t + t^2)) with the EXACT t = x - 1
        let t = x.sub(Wq::ONE);
        let s = Wq::sqrt(t.add(t).add(t.mul(t)));
        wlog1p(t.add(s))
    } else {
        // ln(x) + ln2 + log1p(-w), w = (1 - sqrt(1 - 1/x^2)) / 2
        let u = Wq::ONE.div(x.mul(x));
        let s1 = Wq::sqrt(Wq::ONE.sub(u));
        let w = Wq::ONE.sub(s1).div(TWO);
        wlog(x).add(LN2_WQ).add(wlog1p(w.neg()))
    }
}

fn watanh_core(x: Wq) -> Wq {
    let sv = x.raw128();
    let neg = sv.0 < 0;
    let (a_hi, a_lo, _) = w128_mag(sv);
    let res = if (a_hi, a_lo) >= (1, 0) {
        Wq::MAX // |x| >= 1: the infinity analogue
    } else if (a_hi, a_lo) <= HALF_MAG {
        Wq::from_wide(series_w(w128_from_mag(a_hi, a_lo, false), &WATANH_COEFFS))
    } else {
        let av = Wq::from_wide(w128_from_mag(a_hi, a_lo, false));
        let l1 = wlog(Wq::ONE.add(av));
        let l2 = wlog(Wq::ONE.sub(av));
        half_up1(l1.sub(l2).raw128())
    };
    if neg { res.neg() } else { res }
}

// ---- the Fix -> Fix *_wide family -------------------------------------------

/// `exp` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid (max |error| <= 0.5 ulp — the audited
/// pipeline error is ~2^-32 of a Q31.32 ulp). Rails like `exp`: the
/// Wq-internal saturation sits at `|x| >= 44` (double the Q31.32 core's
/// octave range — it only matters for the intermediate), while the
/// single Q31.32 rounding puts the visible rail back at `e^x * 2^32`
/// leaving the `i64` range, exactly where `exp` saturates.
///
/// ```
/// use swmath::{exp_wide, exp, Fix};
/// assert_eq!(exp_wide(Fix::from_f64(1.0)).raw(), 11_674_931_555); // e
/// assert_eq!(exp_wide(Fix::ZERO), Fix::ONE);
/// assert_eq!(exp_wide(Fix::MAX), Fix::MAX);
/// assert_eq!(exp_wide(Fix::MIN), Fix::ZERO);
/// // agrees with the Q31.32 core to within its 1-ulp floor:
/// let d = (exp_wide(Fix::from_f64(0.5)) - exp(Fix::from_f64(0.5))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn exp_wide(x: Fix) -> Fix {
    wexp(Wq::from_fix(x)).to_fix()
}

/// `log` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid. Non-positive inputs saturate to `Fix::MIN`
/// like `log`.
///
/// ```
/// use swmath::{log_wide, log, Fix};
/// assert_eq!(log_wide(Fix::from_f64(2.0)).raw(), 2_977_044_472); // ln 2
/// assert_eq!(log_wide(Fix::ZERO), Fix::MIN);
/// let d = (log_wide(Fix::from_f64(10.0)) - log(Fix::from_f64(10.0))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn log_wide(x: Fix) -> Fix {
    wlog(Wq::from_fix(x)).to_fix()
}

/// `exp(x) - 1` computed in the wide internal mode: `Fix -> Fix`,
/// correctly rounded at the Q31.32 grid; relative accuracy near zero
/// where `exp(x) - 1` cannot deliver it.
///
/// ```
/// use swmath::{expm1_wide, expm1, Fix};
/// assert_eq!(expm1_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(expm1_wide(Fix::from_raw(1)).raw(), 1); // e^(2^-32) - 1
/// let d = (expm1_wide(Fix::from_f64(1.0)) - expm1(Fix::from_f64(1.0))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn expm1_wide(x: Fix) -> Fix {
    wexpm1(Wq::from_fix(x)).to_fix()
}

/// `ln(1 + x)` computed in the wide internal mode: `Fix -> Fix`,
/// correctly rounded at the Q31.32 grid; `x <= -1` saturates to
/// `Fix::MIN` like `log1p`.
///
/// ```
/// use swmath::{log1p_wide, log1p, Fix};
/// assert_eq!(log1p_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(log1p_wide(Fix::from_raw(1)).raw(), 1); // ln(1 + 2^-32)
/// let d = (log1p_wide(Fix::from_f64(0.5)) - log1p(Fix::from_f64(0.5))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn log1p_wide(x: Fix) -> Fix {
    wlog1p(Wq::from_fix(x)).to_fix()
}

/// `sinh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid. Odd; rails at the type boundary exactly
/// like the Q31.32 `sinh`.
///
/// ```
/// use swmath::{sinh_wide, sinh, Fix};
/// assert_eq!(sinh_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(sinh_wide(Fix::MAX), Fix::MAX);
/// assert_eq!(sinh_wide(Fix::MIN), Fix::MIN);
/// let d = (sinh_wide(Fix::from_i32(1)) - sinh(Fix::from_i32(1))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn sinh_wide(x: Fix) -> Fix {
    wsinh_core(Wq::from_fix(x)).to_fix()
}

/// `cosh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid. Even; `cosh_wide(0)` is exactly 1.
///
/// ```
/// use swmath::{cosh_wide, cosh, Fix};
/// assert_eq!(cosh_wide(Fix::ZERO), Fix::ONE);
/// assert_eq!(cosh_wide(Fix::MAX), Fix::MAX);
/// let d = (cosh_wide(Fix::from_i32(1)) - cosh(Fix::from_i32(1))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn cosh_wide(x: Fix) -> Fix {
    wcosh_core(Wq::from_fix(x)).to_fix()
}

/// `tanh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid; saturates at exactly +-1.
///
/// ```
/// use swmath::{tanh_wide, tanh, Fix};
/// assert_eq!(tanh_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(tanh_wide(Fix::MAX), Fix::ONE);
/// assert_eq!(tanh_wide(Fix::MIN), -Fix::ONE);
/// let d = (tanh_wide(Fix::from_i32(1)) - tanh(Fix::from_i32(1))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn tanh_wide(x: Fix) -> Fix {
    wtanh_core(Wq::from_fix(x)).to_fix()
}

/// `asinh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid; never saturates.
///
/// ```
/// use swmath::{asinh_wide, asinh, Fix};
/// assert_eq!(asinh_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(asinh_wide(Fix::MAX).raw(), 95_265_423_098); // ln(2*MAX)
/// let d = (asinh_wide(Fix::from_i32(2)) - asinh(Fix::from_i32(2))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn asinh_wide(x: Fix) -> Fix {
    wasinh_core(Wq::from_fix(x)).to_fix()
}

/// `acosh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid; `x <= 1` clamps to 0 (the domain edge).
///
/// ```
/// use swmath::{acosh_wide, acosh, Fix};
/// assert_eq!(acosh_wide(Fix::ONE), Fix::ZERO);
/// assert_eq!(acosh_wide(Fix::from_i32(2)).raw(), 5_656_291_098);
/// let d = (acosh_wide(Fix::from_f64(1.5)) - acosh(Fix::from_f64(1.5))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn acosh_wide(x: Fix) -> Fix {
    wacosh_core(Wq::from_fix(x)).to_fix()
}

/// `atanh` computed in the wide internal mode: `Fix -> Fix`, correctly
/// rounded at the Q31.32 grid; `|x| >= 1` saturates to +-MAX.
///
/// ```
/// use swmath::{atanh_wide, atanh, Fix};
/// assert_eq!(atanh_wide(Fix::ZERO), Fix::ZERO);
/// assert_eq!(atanh_wide(Fix::ONE), Fix::MAX);
/// assert_eq!(atanh_wide(Fix::MIN), Fix::MIN);
/// let d = (atanh_wide(Fix::from_f64(0.5)) - atanh(Fix::from_f64(0.5))).raw().abs();
/// assert!(d <= 2);
/// ```
pub fn atanh_wide(x: Fix) -> Fix {
    watanh_core(Wq::from_fix(x)).to_fix()
}
#[cfg(test)]
mod tests {
    use crate::wide::{
        acosh_wide, asinh_wide, atanh_wide, cosh_wide, exp_wide, expm1_wide, log1p_wide, log_wide,
        sinh_wide, tanh_wide, wacosh_core, wasinh_core, watanh_core, wcosh_core, wexp, wexpm1,
        wlog, wlog1p, wsinh_core, wtanh_core,
    };
    use crate::fix::Fix;
    use crate::wq::Wq;

    #[test]
    fn exp_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(exp_wide(Fix::from_raw(0)).raw(), 4294967296);
        assert_eq!(exp_wide(Fix::from_raw(1)).raw(), 4294967297);
        assert_eq!(exp_wide(Fix::from_raw(2)).raw(), 4294967298);
        assert_eq!(exp_wide(Fix::from_raw(4294967296)).raw(), 11674931555);
        assert_eq!(exp_wide(Fix::from_raw(8589934592)).raw(), 31735754293);
        assert_eq!(exp_wide(Fix::from_raw(858993459)).raw(), 5245884901);
        assert_eq!(exp_wide(Fix::from_raw(-4294967296)).raw(), 1580030169);
        assert_eq!(exp_wide(Fix::from_raw(-188978561024)).raw(), 0);
        assert_eq!(exp_wide(Fix::from_raw(188978561024)).raw(), 9223372036854775807);
        assert_eq!(exp_wide(Fix::from_raw(133143986176)).raw(), 9223372036854775807);
        assert_eq!(exp_wide(Fix::from_raw(-133143986176)).raw(), 0);
        assert_eq!(exp_wide(Fix::from_raw(4611686018427387903)).raw(), 9223372036854775807);
        assert_eq!(exp_wide(Fix::from_raw(11674931555)).raw(), 65087060729);
    }

    #[test]
    fn log_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(log_wide(Fix::from_raw(1)).raw(), -95265423098);
        assert_eq!(log_wide(Fix::from_raw(2)).raw(), -92288378626);
        assert_eq!(log_wide(Fix::from_raw(3)).raw(), -90546919247);
        assert_eq!(log_wide(Fix::from_raw(4294967296)).raw(), 0);
        assert_eq!(log_wide(Fix::from_raw(8589934592)).raw(), 2977044472);
        assert_eq!(log_wide(Fix::from_raw(8589934592)).raw(), 2977044472);
        assert_eq!(log_wide(Fix::from_raw(4611686018427387903)).raw(), 89311334155);
        assert_eq!(log_wide(Fix::from_raw(4611686018427387904)).raw(), 89311334155);
        assert_eq!(log_wide(Fix::from_raw(9223372036854775807)).raw(), 92288378626);
        assert_eq!(log_wide(Fix::from_raw(9223372036854775807)).raw(), 92288378626); // x = MAX
        assert_eq!(log_wide(Fix::from_raw(42949672960)).raw(), 9889527671);
    }

    #[test]
    fn expm1_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(expm1_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(expm1_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(expm1_wide(Fix::from_raw(2)).raw(), 2);
        assert_eq!(expm1_wide(Fix::from_raw(1073741824)).raw(), 1219879876);
        assert_eq!(expm1_wide(Fix::from_raw(2147483648)).raw(), 2786236642);
        assert_eq!(expm1_wide(Fix::from_raw(2147483649)).raw(), 2786236644);
        assert_eq!(expm1_wide(Fix::from_raw(-2147483649)).raw(), -1689937949);
        assert_eq!(expm1_wide(Fix::from_raw(42949672960)).raw(), 94598655267861);
        assert_eq!(expm1_wide(Fix::from_raw(90194313216)).raw(), 5664270444760659289);
        assert_eq!(expm1_wide(Fix::from_raw(188978561024)).raw(), 9223372036854775807);
        assert_eq!(expm1_wide(Fix::from_raw(-188978561024)).raw(), -4294967296);
        assert_eq!(expm1_wide(Fix::from_raw(11674931555)).raw(), 60792093433);
    }

    #[test]
    fn log1p_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(log1p_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(log1p_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(log1p_wide(Fix::from_raw(2)).raw(), 2);
        assert_eq!(log1p_wide(Fix::from_raw(1073741824)).raw(), 958394255);
        assert_eq!(log1p_wide(Fix::from_raw(2147483648)).raw(), 1741459379);
        assert_eq!(log1p_wide(Fix::from_raw(2147483649)).raw(), 1741459380);
        assert_eq!(log1p_wide(Fix::from_raw(-2147483649)).raw(), -2977044474);
        assert_eq!(log1p_wide(Fix::from_raw(-4294967296)).raw(), -9223372036854775808);
        assert_eq!(log1p_wide(Fix::from_raw(9223372036854775807)).raw(), 92288378628);
        assert_eq!(log1p_wide(Fix::from_raw(4611686018427387909)).raw(), 89311334159);
    }

    #[test]
    fn sinh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(sinh_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(sinh_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(sinh_wide(Fix::from_raw(1073741824)).raw(), 1084961639);
        assert_eq!(sinh_wide(Fix::from_raw(2147483648)).raw(), 2238087295);
        assert_eq!(sinh_wide(Fix::from_raw(2147483649)).raw(), 2238087296);
        assert_eq!(sinh_wide(Fix::from_raw(8589934592)).raw(), 15577246839);
        assert_eq!(sinh_wide(Fix::from_raw(42949672960)).raw(), 47301475020083);
        assert_eq!(sinh_wide(Fix::from_raw(90194313216)).raw(), 2832135224527813291);
        assert_eq!(sinh_wide(Fix::from_raw(90194313217)).raw(), 2832135225187221158);
        assert_eq!(sinh_wide(Fix::from_raw(94489280512)).raw(), 7698541716572732934);
        assert_eq!(sinh_wide(Fix::from_raw(107374182400)).raw(), 9223372036854775807);
        assert_eq!(sinh_wide(Fix::from_raw(4611686018427387903)).raw(), 9223372036854775807);
        assert_eq!(sinh_wide(Fix::from_raw(-4611686018427387905)).raw(), -9223372036854775808);
    }

    #[test]
    fn cosh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(cosh_wide(Fix::from_raw(0)).raw(), 4294967296);
        assert_eq!(cosh_wide(Fix::from_raw(1)).raw(), 4294967296);
        assert_eq!(cosh_wide(Fix::from_raw(1073741824)).raw(), 4429885533);
        assert_eq!(cosh_wide(Fix::from_raw(2147483648)).raw(), 4843116643);
        assert_eq!(cosh_wide(Fix::from_raw(8589934592)).raw(), 16158507454);
        assert_eq!(cosh_wide(Fix::from_raw(42949672960)).raw(), 47301475215074);
        assert_eq!(cosh_wide(Fix::from_raw(90194313216)).raw(), 2832135224527813294);
        assert_eq!(cosh_wide(Fix::from_raw(90194313217)).raw(), 2832135225187221162);
        assert_eq!(cosh_wide(Fix::from_raw(107374182400)).raw(), 9223372036854775807);
        assert_eq!(cosh_wide(Fix::from_raw(4611686018427387903)).raw(), 9223372036854775807);
        assert_eq!(cosh_wide(Fix::from_raw(-4611686018427387905)).raw(), 9223372036854775807);
    }

    #[test]
    fn tanh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(tanh_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(tanh_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(tanh_wide(Fix::from_raw(1073741824)).raw(), 1051917645);
        assert_eq!(tanh_wide(Fix::from_raw(2147483648)).raw(), 1984778077);
        assert_eq!(tanh_wide(Fix::from_raw(6442450944)).raw(), 3887582147);
        assert_eq!(tanh_wide(Fix::from_raw(6442450945)).raw(), 3887582148);
        assert_eq!(tanh_wide(Fix::from_raw(21474836480)).raw(), 4294577331);
        assert_eq!(tanh_wide(Fix::from_raw(42949672960)).raw(), 4294967278);
        assert_eq!(tanh_wide(Fix::from_raw(128849018880)).raw(), 4294967296);
        assert_eq!(tanh_wide(Fix::from_raw(9223372036854775807)).raw(), 4294967296);
        assert_eq!(tanh_wide(Fix::from_raw(-9223372036854775808)).raw(), -4294967296);
        assert_eq!(tanh_wide(Fix::from_raw(-858993459)).raw(), -847720545);
    }

    #[test]
    fn asinh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(asinh_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(asinh_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(asinh_wide(Fix::from_raw(1073741824)).raw(), 1062860359);
        assert_eq!(asinh_wide(Fix::from_raw(2147483648)).raw(), 2066789051);
        assert_eq!(asinh_wide(Fix::from_raw(2147483649)).raw(), 2066789052);
        assert_eq!(asinh_wide(Fix::from_raw(8589934592)).raw(), 6200367153);
        assert_eq!(asinh_wide(Fix::from_raw(42949672960)).raw(), 12877269518);
        assert_eq!(asinh_wide(Fix::from_raw(4611686018427387903)).raw(), 92288378626);
        assert_eq!(asinh_wide(Fix::from_raw(9223372036854775807)).raw(), 95265423098);
        assert_eq!(asinh_wide(Fix::from_raw(-9223372036854775808)).raw(), -95265423098);
    }

    #[test]
    fn acosh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(acosh_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(acosh_wide(Fix::from_raw(4294967295)).raw(), 0);
        assert_eq!(acosh_wide(Fix::from_raw(4294967296)).raw(), 0);
        assert_eq!(acosh_wide(Fix::from_raw(4294967297)).raw(), 92682);
        assert_eq!(acosh_wide(Fix::from_raw(4296015872)).raw(), 94904335);
        assert_eq!(acosh_wide(Fix::from_raw(6442450944)).raw(), 4133578102);
        assert_eq!(acosh_wide(Fix::from_raw(8589934591)).raw(), 5656291097);
        assert_eq!(acosh_wide(Fix::from_raw(8589934592)).raw(), 5656291098);
        assert_eq!(acosh_wide(Fix::from_raw(17179869184)).raw(), 8862394728);
        assert_eq!(acosh_wide(Fix::from_raw(42949672960)).raw(), 12855794234);
        assert_eq!(acosh_wide(Fix::from_raw(4611686018427387903)).raw(), 92288378626);
        assert_eq!(acosh_wide(Fix::from_raw(9223372036854775807)).raw(), 95265423098);
    }

    #[test]
    fn atanh_wide_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        assert_eq!(atanh_wide(Fix::from_raw(0)).raw(), 0);
        assert_eq!(atanh_wide(Fix::from_raw(1)).raw(), 1);
        assert_eq!(atanh_wide(Fix::from_raw(1073741824)).raw(), 1096989674);
        assert_eq!(atanh_wide(Fix::from_raw(2147483648)).raw(), 2359251925);
        assert_eq!(atanh_wide(Fix::from_raw(2147483649)).raw(), 2359251927);
        assert_eq!(atanh_wide(Fix::from_raw(4294967294)).raw(), 47632711549);
        assert_eq!(atanh_wide(Fix::from_raw(4294967295)).raw(), 49121233785);
        assert_eq!(atanh_wide(Fix::from_raw(4294967296)).raw(), 9223372036854775807);
        assert_eq!(atanh_wide(Fix::from_raw(4294967297)).raw(), 9223372036854775807);
        assert_eq!(atanh_wide(Fix::from_raw(-4294967297)).raw(), -9223372036854775808);
        assert_eq!(atanh_wide(Fix::from_raw(9223372036854775807)).raw(), 9223372036854775807);
        let r = wexp(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (2, 13249961062380153451)); // wexp(1.0)
        let r = wexp(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (7, 7176818287289529101)); // wexp(2.0)
        let r = wlog(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (0, 12786308645202655660)); // wlog(2.0)
        let r = wlog(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (2, 5581709770980765788)); // wlog(10.0)
        let r = wexpm1(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (1, 13249961062380153451)); // wexpm1(1.0)
        let r = wlog1p(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 7479511080090283979)); // wlog1p(0.5)
        let r = wsinh_core(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (1, 3231891580555634088)); // wsinh(1.0)
        let r = wcosh_core(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (1, 10018069481824519363)); // wcosh(1.0)
        let r = wtanh_core(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (0, 14048932482948833964)); // wtanh(1.0)
        let r = wasinh_core(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (1, 8183630072642040569)); // wasinh(2.0)
        let r = wacosh_core(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (1, 5846841206713305534)); // wacosh(2.0)
        let r = watanh_core(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 10132909862646469819)); // watanh(0.5)
    }

    #[test]
    fn wq_native_golden() {
        // bit-exact vectors from codegen/gen_wide.py (mpmath-60 audited)
        let r = wexp(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (2, 13249961062380153451)); // wexp(1.0)
        let r = wexp(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (7, 7176818287289529101)); // wexp(2.0)
        let r = wlog(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (0, 12786308645202655660)); // wlog(2.0)
        let r = wlog(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (2, 5581709770980765788)); // wlog(10.0)
        let r = wexpm1(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (1, 13249961062380153451)); // wexpm1(1.0)
        let r = wlog1p(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 7479511080090283979)); // wlog1p(0.5)
    }

    #[test]
    fn wide_vs_core_agreement() {
        // the *_wide wrappers (<= 0.5 ulp) vs the Q31.32 cores (<= 1-2 ulps):
        // the difference stays within the combined contract floors
        for &v in &[
            Fix::from_raw(1073741824),
            Fix::from_f64(0.5),
            Fix::from_f64(1.0),
            Fix::from_f64(-0.5),
            Fix::from_f64(2.0),
        ] {
            let d = (exp_wide(v) - crate::exp(v)).raw().abs();
            assert!(d <= 4, "exp_wide vs exp at {v:?}: {d}");
            let d = (expm1_wide(v) - crate::expm1(v)).raw().abs();
            assert!(d <= 4, "expm1_wide vs expm1 at {v:?}: {d}");
        }
        for &v in &[Fix::from_f64(0.5), Fix::from_f64(2.0), Fix::from_i32(10)] {
            let d = (log_wide(v) - crate::log(v)).raw().abs();
            assert!(d <= 4, "log_wide vs log at {v:?}: {d}");
            let d = (log1p_wide(v) - crate::log1p(v)).raw().abs();
            assert!(d <= 4, "log1p_wide vs log1p at {v:?}: {d}");
        }
        for &v in &[Fix::from_i32(1), Fix::from_i32(2), Fix::from_f64(0.5)] {
            let d = (sinh_wide(v) - crate::sinh(v)).raw().abs();
            assert!(d <= 4, "sinh_wide vs sinh at {v:?}: {d}");
            let d = (cosh_wide(v) - crate::cosh(v)).raw().abs();
            assert!(d <= 4, "cosh_wide vs cosh at {v:?}: {d}");
            let d = (tanh_wide(v) - crate::tanh(v)).raw().abs();
            assert!(d <= 4, "tanh_wide vs tanh at {v:?}: {d}");
            let d = (asinh_wide(v) - crate::asinh(v)).raw().abs();
            assert!(d <= 4, "asinh_wide vs asinh at {v:?}: {d}");
        }
        for &v in &[Fix::from_f64(1.5), Fix::from_i32(2), Fix::from_f64(10.0)] {
            let d = (acosh_wide(v) - crate::acosh(v)).raw().abs();
            assert!(d <= 4, "acosh_wide vs acosh at {v:?}: {d}");
        }
        for &v in &[Fix::from_f64(0.5), Fix::from_f64(0.25)] {
            let d = (atanh_wide(v) - crate::atanh(v)).raw().abs();
            assert!(d <= 4, "atanh_wide vs atanh at {v:?}: {d}");
        }
    }

    #[test]
    fn wide_rails() {
        assert_eq!(exp_wide(Fix::MAX), Fix::MAX);
        assert_eq!(exp_wide(Fix::MIN), Fix::ZERO);
        assert_eq!(log_wide(Fix::ZERO), Fix::MIN);
        assert_eq!(log_wide(Fix::MIN), Fix::MIN);
        assert_eq!(expm1_wide(Fix::MAX), Fix::MAX);
        assert_eq!(expm1_wide(Fix::MIN), -Fix::ONE);
        assert_eq!(log1p_wide(-Fix::ONE), Fix::MIN);
        assert_eq!(log1p_wide(Fix::MIN), Fix::MIN);
        assert_eq!(sinh_wide(Fix::MAX), Fix::MAX);
        // the sliver identity saturates t1 to MAX128, whose negation
        // -(2^127 - 1) narrows to Fix::MIN — the same rail every large
        // negative input rides (the emitted golden for -2^62-1 pins MIN)
        assert_eq!(sinh_wide(Fix::MIN), Fix::MIN);
        assert_eq!(cosh_wide(Fix::MIN), cosh_wide(Fix::MAX));
        assert_eq!(tanh_wide(Fix::MAX), Fix::ONE);
        assert_eq!(tanh_wide(Fix::MIN), -Fix::ONE);
        assert_eq!(atanh_wide(Fix::ONE), Fix::MAX);
        assert_eq!(atanh_wide(Fix::MIN), Fix::MIN);
        assert_eq!(acosh_wide(Fix::ZERO), Fix::ZERO);
        assert_eq!(acosh_wide(Fix::ONE), Fix::ZERO);
        // wexp/wlog rails at the Wq scale
        assert_eq!(wexp(Wq::MAX), Wq::MAX);
        assert_eq!(wexp(-Wq::MAX), Wq::ZERO);
        assert_eq!(wlog(Wq::ZERO), Wq::MIN);
        assert_eq!(wlog1p(-Wq::ONE), Wq::MIN);
    }
}
