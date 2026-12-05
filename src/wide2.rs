//! The wide2-mode function cores: [`w2exp`], [`w2log`], [`w2expm1`],
//! [`w2log1p`] (Wq2 -> Wq2) and the `*_wide2` convenience family
//! (`exp_wide2`, `log_wide2`, `sinh_wide2`, ... — Wq -> Wq) that promotes,
//! computes entirely at Q127.128 and rounds ONCE at the Q63.64 boundary.
//! Audited against a 60-digit reference: every `*_wide2` wrapper is
//! CORRECTLY ROUNDED at the Q63.64 grid (max |error| <= 0.5 wide ulp over
//! ~120k points — the pipeline's own error is ~2^-64 of a Q63.64 ulp, so
//! only a true value sitting within that of a half-grid point could
//! double-round, and none of the audited points did); the Wq2-native
//! cores audit at the wide2 scale (w2exp max 0.76 wide2 ulps, w2log 0.81,
//! w2log1p 0.84, the hyperbolic compositions <= 1.47, 1 wide2 ulp =
//! 2^-128).
//!
//! Branch structure (mirrored 1:1 by `codegen/gen_wide2.py`, whose integer
//! simulator is the bit-exact golden source):
//!
//! * `w2exp`: the octave count `k = round_half_up(x*log2(e))` from the
//!   EXACT signed 512-bit product with the 256-fractional-bit `log2(e)`
//!   constant (ties impossible: log2(e) is irrational; the count's
//!   correctness over the whole guarded domain is PROVEN by the
//!   continued-fraction bound in the codegen — every partial quotient of
//!   log2(e) up to denominator 2^131 stays under 2^115, putting the
//!   closest half-integer approach 2^33 above the constant's capture
//!   window); the reduced argument `r = x - k*ln2` is formed EXACTLY at
//!   the 2^256 scale in 512-bit arithmetic and STAYS there through the
//!   degree-22 pinned minimax of `exp(r)-1` (coefficients at Q1.251,
//!   Horner shift 256; rounding r to Q127.128 first would inject up to
//!   ~0.3 wide2 ulps of the result and break the correctly-rounded
//!   guarantee near half-grid points); one final round-half-up scaling
//!   by `2^k`. Rails: `|x| >= 89` (127*ln2 = 88.03 < 89 < 88.72 — exp's
//!   boundary IS the wide2 saturation), `x <= -89` -> zero.
//! * `w2log`: exact power-of-two normalization `x = 2^k * m` (k from the
//!   raw's MSB, m in [1, 2)), `s = (m-1)/(m+1)` at Q1.254 through the
//!   384-step restoring divider, degree-39 series with the EXACT rational
//!   coefficients `1/(2n+1)` quantized to Q1.251 (tail `(1/3)^81 <
//!   2^-133`), `k*ln2 + log(m)` summed in 512 bits, one final rounding.
//!   `x <= 0` saturates to `Wq2::MIN`.
//! * `w2expm1` / `w2log1p`: pinned minimax in `x` on `|x| <= 1/2` (degrees
//!   23 and 67 — the `x = -1` branch point of log1p bounds its
//!   coefficient decay, which is why one polynomial is short and the
//!   other is long), the exact integer difference/addition with
//!   `w2exp`/`w2log` above, rails composing with the cores'.
//! * Wide2 hyperbolics (private cores, exposed through the `*_wide2`
//!   wrappers): pinned series in the EXACT 512-bit square `a^2` on
//!   `|a| <= 1/2` (never a rounded multiply — the M10/M11 lesson at wide2
//!   scale); `(w2exp(a) +- w2exp(-a))/2` up to the wide2 exp saturation at
//!   `127*ln2 = 88.03` (double the Q63.64 core's octave range); the exact
//!   `e^(x-ln2) -+ e^(-x-ln2)` identities for the last sliver up to the
//!   rail. `tanh` rails at exactly `+-1`; `asinh`/`acosh` never saturate
//!   (`asinh(MAX_WQ2) = ln(2*MAX_WQ2) = 88.72` still fits); `atanh` rails
//!   `|x| >= 1` to `+-MAX`.

use crate::consts::{
    LN2_256_LIMBS, LOG2E_256_LIMBS, W2EXP_COEFFS, W2EXPM1_COEFFS, W2LOG1P_COEFFS, W2LOG_COEFFS,
    W2COSH_COEFFS, W2ASINH_COEFFS, W2ATANH_COEFFS, W2SINH_COEFFS,
};
use crate::wq::Wq;
use crate::wq2::{
    mul_mag8_mag9, mul_w256_by_mag8, mul_w256_signed, shr512_rnd, u512_add, u512_neg, u512_sub,
    udiv384, w512_from_w256, w512_shl128, W256, Wq2, U512,
};

/// ln2 at the Q127.128 raw scale: `ln2 * 2^128`, the top 128 bits of the
/// 256-fractional-bit constant. The value sits just below 2^128, so the
/// raw fits a signed 256-bit word with two zero high words.
const LN2_256_W0: u64 = ((LN2_256_LIMBS[1] as u64) << 32) | LN2_256_LIMBS[0] as u64;
const LN2_256_W1: u64 = ((LN2_256_LIMBS[3] as u64) << 32) | LN2_256_LIMBS[2] as u64;
const LN2_256_W2: u64 = ((LN2_256_LIMBS[5] as u64) << 32) | LN2_256_LIMBS[4] as u64;
const LN2_256_W3: u64 = ((LN2_256_LIMBS[7] as u64) << 32) | LN2_256_LIMBS[6] as u64;

/// ln2 as a Q127.128 [`Wq2`] constant (the sinh/cosh sliver identity and
/// the asinh/acosh octave term — truncated at 2^-128, which costs ~1
/// wide2 ulp only inside the sliver identity, documented).
const LN2_WQ2: Wq2 = Wq2::from_bits(0, 0, LN2_256_W3, LN2_256_W2);

/// `ln2 * 2^254`, the simulator's `LN2_256 >> 2` (an exact shift; the
/// value sits just below 2^254, inside the signed 256-bit range),
/// `w2log`'s octave term.
const LN2_254: W256 = W256(
    (LN2_256_W3 >> 2) as i64,
    (LN2_256_W3 << 62) | (LN2_256_W2 >> 2),
    (LN2_256_W2 << 62) | (LN2_256_W1 >> 2),
    (LN2_256_W1 << 62) | (LN2_256_W0 >> 2),
);

/// Wide2 exp saturation rails as raw words: `|x| >= 89` (raw 89 * 2^128).
/// exp's true boundary `127*ln2 = 88.03` sits inside, reproduced exactly
/// by the octave logic; `89*ln2 = 128.4` puts k beyond the scaling range.
const EXP_SAT_HI: W256 = W256(0, 89, 0, 0);
const EXP_SAT_LO: W256 = W256(-1, u64::MAX - 88, 0, 0); // -89 * 2^128

/// Magnitude rails, as (hi, m2, m1, lo) raw words: 0.5, 1.5, 88 (the wide2
/// exp saturation at 127*ln2 = 88.03), 2^127 (the a^2 rail bound), and
/// isqrt(2^127 - 1) (the largest a whose square fits the type).
const HALF_MAG: W256 = W256(0, 0, 1u64 << 63, 0);
const TANH_MAG: W256 = W256(0, 1, 1u64 << 63, 0); // 1.5
const MID_MAG: W256 = W256(0, 88, 0, 0); // 88.0: w2exp rails just above
const SQRT_MAG: W256 = W256(0, 13043817825332782212, 0, 0); // isqrt(2^127 - 1)

const TWO: Wq2 = Wq2::from_bits(0, 2, 0, 0); // 2.0
const ONE_W: W256 = W256(0, 1, 0, 0); // 2^128 = 1.0

/// A Q1.251 coefficient quadruple as a `W256`.
const fn cw(p: (i64, u64, u64, u64)) -> W256 {
    W256(p.0, p.1, p.2, p.3)
}

/// The exact signed 512-bit product `|x| * log2(e) * 2^256` for the octave
/// count: a 4-word magnitude by the 9-limb LOG2E constant (the value
/// `1.443 * 2^256` does not fit a signed 256-bit word, so it keeps its own
/// 9-limb schoolbook). The product is `< 2^134.5 * 2^257 < 2^391.5`,
/// inside the 512-bit register.
const fn exp_octave_prod(a3: u64, a2: u64, a1: u64, a0: u64) -> U512 {
    let x = [
        a0 as u32,
        (a0 >> 32) as u32,
        a1 as u32,
        (a1 >> 32) as u32,
        a2 as u32,
        (a2 >> 32) as u32,
        a3 as u32,
        (a3 >> 32) as u32,
    ];
    mul_mag8_mag9(x, LOG2E_256_LIMBS)
}

/// Exact narrowing of a 512-bit two's complement value to 256 bits without
/// rounding (pure truncation of the sign-extended high limbs — only for
/// values whose 256-bit fit is guaranteed by the caller's bounds;
/// `shr512_rnd(p, 0)` performs the same narrowing with its fit check).
pub(crate) const fn narrow512(p: U512) -> W256 {
    let sext = if (p[7] >> 31) != 0 {
        0xFFFF_FFFFu32
    } else {
        0
    };
    debug_assert!(
        p[8] == sext && p[9] == sext && p[10] == sext && p[11] == sext && p[12] == sext
            && p[13] == sext && p[14] == sext && p[15] == sext,
        "narrow512: value does not fit a signed 256-bit word"
    );
    let lo = ((p[1] as u64) << 32) | p[0] as u64;
    let m1 = ((p[3] as u64) << 32) | p[2] as u64;
    let m2 = ((p[5] as u64) << 32) | p[4] as u64;
    let hi = ((p[7] as u64) << 32) | p[6] as u64;
    W256(hi as i64, m2, m1, lo)
}

/// A small left shift (1..=63 bits) of a positive 256-bit value whose
/// result is guaranteed by the caller to stay inside the signed range.
const fn w256_shl_small(w: W256, s: u32) -> W256 {
    debug_assert!(s > 0 && s < 64, "w256_shl_small shift out of range");
    let hi = (w.0 << s) | ((w.1 >> (64 - s)) as i64);
    let m2 = (w.1 << s) | (w.2 >> (64 - s));
    let m1 = (w.2 << s) | (w.3 >> (64 - s));
    let lo = w.3 << s;
    W256(hi, m2, m1, lo)
}

/// The round-half-up halving of the mid-branch sums and differences (the
/// simulator's `rnd(d, 1)`): `(d + 1) >> 1`, toward +infinity.
const fn half_up1(v: W256) -> Wq2 {
    let v1 = v.add_words(W256(0, 0, 0, 1));
    Wq2(W256(
        v1.0 >> 1,
        (v1.1 >> 1) | (((v1.0 & 1) as u64) << 63),
        (v1.2 >> 1) | ((v1.1 & 1) << 63),
        (v1.3 >> 1) | ((v1.2 & 1) << 63),
    ))
}

/// `exp` of a wide2-mode value: `Wq2 -> Wq2`, saturating at the rails.
///
/// Maximum error 0.76 wide2 ulps over the whole domain (1 wide2 ulp =
/// 2^-128; absolute for |result| <= 1, relative above). The octave count is
/// correctly rounded for every input (proven — see the module docs); the
/// reduced argument is EXACT (512-bit formation against the
/// 256-fractional-bit ln2 constant — no rounding before the series); the
/// degree-22 pinned minimax carries the series error ~1e-41. Rails:
/// saturation to `Wq2::MAX` where `e^x * 2^128` leaves the 256-bit range
/// (`x >= 127*ln2 = 88.03`), zero below `x = -129*ln2 = -89.4` — double
/// the Q63.64 core's exponent range.
///
/// ```
/// use swmath::{w2exp, Wq2};
/// let r = w2exp(Wq2::from_bits(0, 1, 0, 0)); // e^1 at Q127.128
/// assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 2, 13249961062380153450, 13794904443024896967));
/// assert_eq!(w2exp(Wq2::ZERO), Wq2::ONE);
/// assert_eq!(w2exp(Wq2::MAX), Wq2::MAX);  // the wide2 rail
/// assert_eq!(w2exp(-Wq2::MAX), Wq2::ZERO);
/// ```
pub fn w2exp(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    if !W256::lt(sv, EXP_SAT_HI) {
        return Wq2::MAX;
    }
    if !W256::lt(EXP_SAT_LO, sv) {
        return Wq2::ZERO;
    }
    // k = round_half_up(x * log2(e)) from the exact signed 512-bit product
    let (a3, a2, a1, a0, xneg) = W256::mag(sv);
    let prod = exp_octave_prod(a3, a2, a1, a0);
    let prod_signed = if xneg { u512_neg(prod) } else { prod };
    let kw = shr512_rnd(prod_signed, 384);
    // the count is bounded in [-128, 128] over the guarded domain
    debug_assert!(
        (kw.0 == 0 && kw.1 == 0 && kw.2 == 0) || (kw.0 == -1 && kw.1 == u64::MAX && kw.2 == u64::MAX),
        "wide2 exp octave count out of range"
    );
    let k = kw.3 as i32 as i64;
    // r = x - k*ln2, EXACT at the 2^256 scale in 512 bits: ln2*2^256 does
    // not fit a signed 256-bit word, so the k*ln2 product runs through the
    // signed-by-magnitude multiplier against the unsigned 8-limb constant
    let kwc = W256::from_mag(0, 0, 0, k.unsigned_abs() as u64, k < 0);
    let kln = mul_w256_by_mag8(kwc, LN2_256_LIMBS); // k * ln2 * 2^256
    let r512 = u512_sub(w512_shl128(sv), kln);
    // |r512| <= (ln2/2)*2^256 + |k| < 2^255: the narrowing to the Horner's
    // W256 operand is exact (narrow512 asserts the fit)
    let r = narrow512(r512);
    // the Horner keeps r at the exact 2^256 scale (W256 x W256 products,
    // shift 256 back to Q1.251) — rounding r to Q127.128 first would cost
    // up to ~0.3 wide2 ulps of the final result
    let mut h = cw(*W2EXP_COEFFS.last().unwrap());
    let mut i = W2EXP_COEFFS.len() - 2;
    while i >= 1 {
        h = W256::sat_add(cw(W2EXP_COEFFS[i]), shr512_rnd(mul_w256_signed(r, h), 256));
        i -= 1;
    }
    let e = W256::sat_add(cw(W2EXP_COEFFS[0]), shr512_rnd(mul_w256_signed(r, h), 256));
    // result = e^x * 2^128 = E * 2^(k - 123); k in [124, 126] are exact
    // left shifts (no rounding — the E >= 2^251 saturation check runs
    // first on the k = 127 branch and the shifted E stays inside the word)
    if k >= 128 {
        return Wq2::MAX;
    }
    if k == 127 {
        // e^x * 2^128 >= 2^255 <=> exp(r) >= 1 <=> E >= 2^251 (exact
        // boundary); otherwise E * 16 fits (E < 2^251)
        if !W256::lt(e, W256(1i64 << 59, 0, 0, 0)) {
            return Wq2::MAX;
        }
        return Wq2(w256_shl_small(e, 4));
    }
    if k <= -130 {
        return Wq2::ZERO;
    }
    debug_assert!(k <= 126, "wide2 exp octave beyond guard");
    if k == 126 {
        return Wq2(w256_shl_small(e, 3));
    }
    if k == 125 {
        return Wq2(w256_shl_small(e, 2));
    }
    if k == 124 {
        return Wq2(w256_shl_small(e, 1));
    }
    if k == 123 {
        return Wq2(e);
    }
    Wq2(shr512_rnd(w512_from_w256(e), (123 - k) as u32))
}

/// `log` of a wide2-mode value: `Wq2 -> Wq2`, saturating to `Wq2::MIN` for
/// `x <= 0`.
///
/// Maximum error 0.81 wide2 ulps over the whole domain. The normalization
/// `x = 2^k * m` is exact (a pure shift), `s = (m-1)/(m+1)` is computed at
/// Q1.254 through the 384-step restoring divider, the degree-39 series
/// with the EXACT rational coefficients `1/(2n+1)` has tail `(1/3)^81 <
/// 2^-133`, and the octave sum `k*ln2 + log(m)` is formed in 512 bits with
/// one final rounding — the wide2 log is MORE accurate than the wide2 exp
/// because nothing between the exact normalization and the final rounding
/// quantizes.
///
/// ```
/// use swmath::{w2log, Wq2};
/// let r = w2log(Wq2::from_bits(0, 2, 0, 0)); // ln 2 at Q127.128
/// assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 12786308645202655659, 14547668686819489455));
/// assert_eq!(w2log(Wq2::ZERO), Wq2::MIN);  // the ln(0+) rail
/// assert_eq!(w2log(-Wq2::ONE), Wq2::MIN);  // x <= 0 rails like log
/// ```
pub fn w2log(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    if sv.0 < 0 || sv.is_zero() {
        return Wq2::MIN;
    }
    // exact normalization x = 2^k * m, m in [1, 2)
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let msb: i32 = if a3 != 0 {
        255 - a3.leading_zeros() as i32
    } else if a2 != 0 {
        191 - a2.leading_zeros() as i32
    } else if a1 != 0 {
        127 - a1.leading_zeros() as i32
    } else {
        63 - a0.leading_zeros() as i32
    };
    let k = msb - 128;
    debug_assert!((-128..=126).contains(&k), "wide2 log octave out of range");
    let m = if k >= 0 {
        w256_shr_words(a3, a2, a1, a0, k as u32)
    } else {
        w256_shl_words(a3, a2, a1, a0, (-k) as u32)
    };
    debug_assert!(
        m.0 == 0 && m.1 == 1,
        "wide2 log normalization out of range"
    );
    let mw = W256(m.0 as i64, m.1, m.2, m.3);
    let num = W256::sat_sub(mw, ONE_W); // m - 1: m >= 2^128, no borrow
    let den = W256::sat_add(mw, ONE_W); // m + 1: m < 2^129, no overflow
    // s = (m-1)/(m+1) at Q1.254: the dividend is num * 2^254 (382 bits) —
    // num is a 128-bit value (words a1:a0 below): num's bits 2..127 land at
    // dividend words 4..5, num's bits 0..1 at word 3's top two bits
    let (_, _, n1, n0, _) = W256::mag(num);
    let (q, r) = udiv384(
        [
            0,
            0,
            0,
            (n0 & 3) << 62,
            (n0 >> 2) | ((n1 & 3) << 62),
            n1 >> 2,
        ],
        [den.3, den.2, den.1, den.0 as u64],
    );
    // round-half-up: bump iff 2*rem >= den <=> rem >= (den + 1) >> 1 (the
    // +1 enters at bit 0 of the 256-bit word, carrying upward)
    let mut half = [0u32; 8];
    let dl: [u32; 8] = [
        den.3 as u32,
        (den.3 >> 32) as u32,
        den.2 as u32,
        (den.2 >> 32) as u32,
        den.1 as u32,
        (den.1 >> 32) as u32,
        den.0 as u32,
        (den.0 >> 32) as u32,
    ];
    let mut i = 0;
    while i < 7 {
        half[i] = (dl[i] >> 1) | (dl[i + 1] << 31);
        i += 1;
    }
    half[7] = dl[7] >> 1;
    // the divider's q carries the floor; apply the half-up bump: the
    // (d+1)>>1 threshold gains one exactly when den's low bit is set
    // (den = m + 2^128, so den's bit 0 is m's bit 0)
    let half = if den.3 & 1 == 1 {
        crate::wq2::add1_limb8(half)
    } else {
        half
    };
    debug_assert!(q[8] == 0 && q[9] == 0 && q[10] == 0 && q[11] == 0, "wide2 log s out of range");
    // the quotient fills all four words: s_q reaches ~2^252.4, so the hi
    // word (limbs 6..7) carries the top ~60 bits — dropping it would
    // truncate every non-trivial s (the ln2 case survives only because
    // its num is exactly 0)
    let mut s_lo = ((q[1] as u64) << 32) | q[0] as u64;
    let mut s_m1 = ((q[3] as u64) << 32) | q[2] as u64;
    let mut s_m2 = ((q[5] as u64) << 32) | q[4] as u64;
    let mut s_hi = ((q[7] as u64) << 32) | q[6] as u64;
    if crate::wq2::mag8_ge(r, half) {
        let (lo, ov) = s_lo.overflowing_add(1);
        s_lo = lo;
        let (m1, ov1) = s_m1.overflowing_add(ov as u64);
        s_m1 = m1;
        let (m2, ov2) = s_m2.overflowing_add(ov1 as u64);
        s_m2 = m2;
        s_hi = s_hi.wrapping_add(ov2 as u64);
    }
    let sw = W256(s_hi as i64, s_m2, s_m1, s_lo);
    // s <= 1/3 at Q1.254: s_q < 2^254/3 ~ 2^252.42, so the hi word stays
    // under 2^60.5 and the sign is positive (s >= 0 for m >= 1)
    debug_assert!(
        sw.0 >= 0 && sw.0 <= (1i64 << 61),
        "wide2 log s out of range"
    );
    // t = s^2 at Q1.254
    let t = shr512_rnd(mul_w256_signed(sw, sw), 254);
    // Horner with the exact rationals 1/(2n+1) at Q1.251
    let mut h = cw(*W2LOG_COEFFS.last().unwrap());
    let mut i = W2LOG_COEFFS.len() - 2;
    while i >= 1 {
        h = W256::sat_add(cw(W2LOG_COEFFS[i]), shr512_rnd(mul_w256_signed(t, h), 254));
        i -= 1;
    }
    let a_r = W256::sat_add(cw(W2LOG_COEFFS[0]), shr512_rnd(mul_w256_signed(t, h), 254));
    let logm = shr512_rnd(mul_w256_signed(sw, a_r), 250); // 2*s*R * 2^254
    let total = u512_add(
        mul_w256_signed(
            W256::from_mag(0, 0, 0, k.unsigned_abs() as u64, k < 0),
            LN2_254,
        ),
        w512_from_w256(logm),
    );
    Wq2(shr512_rnd(total, 126))
}

/// 256-bit unsigned right shift of a magnitude (`s` in 0..=191; the wide2
/// log normalization never shifts further).
const fn w256_shr_words(a3: u64, a2: u64, a1: u64, a0: u64, s: u32) -> (u64, u64, u64, u64) {
    if s == 0 {
        return (a3, a2, a1, a0);
    }
    if s == 64 {
        return (0, a3, a2, a1);
    }
    if s == 128 {
        return (0, 0, a3, a2);
    }
    if s == 192 {
        return (0, 0, 0, a3);
    }
    if s < 64 {
        (
            a3 >> s,
            (a2 >> s) | (a3 << (64 - s)),
            (a1 >> s) | (a2 << (64 - s)),
            (a0 >> s) | (a1 << (64 - s)),
        )
    } else if s < 128 {
        let s = s - 64;
        (
            0,
            a3 >> s,
            (a2 >> s) | (a3 << (64 - s)),
            (a1 >> s) | (a2 << (64 - s)),
        )
    } else {
        let s = s - 128;
        (0, 0, a3 >> s, (a2 >> s) | (a3 << (64 - s)))
    }
}

/// 256-bit unsigned left shift of a magnitude whose result is guaranteed
/// by the caller to stay inside 256 bits (`s` in 0..=191).
const fn w256_shl_words(a3: u64, a2: u64, a1: u64, a0: u64, s: u32) -> (u64, u64, u64, u64) {
    if s == 0 {
        return (a3, a2, a1, a0);
    }
    if s == 64 {
        return (a2, a1, a0, 0);
    }
    if s == 128 {
        return (a1, a0, 0, 0);
    }
    if s == 192 {
        return (a0, 0, 0, 0);
    }
    if s < 64 {
        (
            (a3 << s) | (a2 >> (64 - s)),
            (a2 << s) | (a1 >> (64 - s)),
            (a1 << s) | (a0 >> (64 - s)),
            a0 << s,
        )
    } else if s < 128 {
        let s = s - 64;
        (
            (a2 << s) | (a1 >> (64 - s)),
            (a1 << s) | (a0 >> (64 - s)),
            a0 << s,
            0,
        )
    } else {
        let s = s - 128;
        ((a1 << s) | (a0 >> (64 - s)), a0 << s, 0, 0)
    }
}

/// `exp(x) - 1` of a wide2-mode value: `Wq2 -> Wq2`.
///
/// Relative accuracy near zero is the whole point (the same argument as
/// the Q63.64 `wexpm1`): a pinned degree-23 minimax in `x` on `|x| <= 1/2`
/// (constant term exactly `2^251`, so `w2expm1(2^-128) == 2^-128`
/// bit-exact), `w2exp(x) - 1` above with exp's saturation rail absorbed to
/// `Wq2::MAX` and `x <= -89` giving exactly `-1`. Maximum error 0.76
/// wide2 ulps.
///
/// ```
/// use swmath::{w2exp, w2expm1, Wq2};
/// let r = w2expm1(Wq2::from_bits(0, 1, 0, 0)); // e - 1
/// assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 13249961062380153450, 13794904443024896967));
/// assert_eq!(w2expm1(Wq2::ZERO), Wq2::ZERO);
/// // the composition w2expm1(x) + 1 == w2exp(x) holds on the exp path:
/// let x = Wq2::from_bits(1, 0, 0, 0);
/// assert_eq!(w2expm1(x).add(Wq2::ONE), w2exp(x));
/// assert_eq!(w2expm1(Wq2::MAX), Wq2::MAX);
/// ```
pub fn w2expm1(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    if !W256::lt(sv, EXP_SAT_HI) {
        return Wq2::MAX;
    }
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    if !W256::lt(HALF_MAG, av) {
        // |x| <= 1/2: x * (1 + x * M(x)) with the pinned leading 2^251
        let mut h = cw(*W2EXPM1_COEFFS.last().unwrap());
        let mut i = W2EXPM1_COEFFS.len() - 2;
        while i >= 1 {
            h = W256::sat_add(cw(W2EXPM1_COEFFS[i]), shr512_rnd(mul_w256_signed(sv, h), 128));
            i -= 1;
        }
        let e = W256::sat_add(cw(W2EXPM1_COEFFS[0]), shr512_rnd(mul_w256_signed(sv, h), 128));
        let res = shr512_rnd(mul_w256_signed(sv, e), 251);
        return Wq2(res);
    }
    let e = w2exp(x);
    if e == Wq2::MAX {
        return Wq2::MAX;
    }
    e.sub(Wq2::ONE)
}

/// `ln(1 + x)` of a wide2-mode value: `Wq2 -> Wq2`.
///
/// A pinned degree-67 minimax in `x` on `|x| <= 1/2` (the branch point at
/// `x = -1` bounds the coefficient decay — the wide2 target's 2^-129
/// relative accuracy is what forces the long polynomial; the M11-era
/// degree 47 would leave a ~1.9e-27 fit error, thousands of wide2 ulps),
/// `w2log(1 + x)` above with the EXACT saturating addition in between.
/// Rails: `x <= -1` saturates to `Wq2::MIN`. Maximum error 0.84 wide2
/// ulps.
///
/// ```
/// use swmath::{w2log1p, Wq2};
/// let r = w2log1p(Wq2::from_bits(0, 0, 1u64 << 63, 0)); // ln 1.5
/// assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 7479511080090283978, 15723713079827531270));
/// assert_eq!(w2log1p(Wq2::ZERO), Wq2::ZERO);
/// assert_eq!(w2log1p(-Wq2::ONE), Wq2::MIN); // the ln(0+) rail
/// assert_eq!(w2log1p(Wq2::MIN), Wq2::MIN);  // x < -1 rails like w2log
/// ```
pub fn w2log1p(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    if !W256::lt(W256(-1, u64::MAX, 0, 0), sv) {
        // x <= -1.0 (raw -2^128): the ln(0+) rail, like w2log of a
        // non-positive
        return Wq2::MIN;
    }
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    if !W256::lt(HALF_MAG, av) {
        // |x| <= 1/2: x * (1 + x * N(x)) with the pinned leading 2^251
        let mut h = cw(*W2LOG1P_COEFFS.last().unwrap());
        let mut i = W2LOG1P_COEFFS.len() - 2;
        while i >= 1 {
            h = W256::sat_add(cw(W2LOG1P_COEFFS[i]), shr512_rnd(mul_w256_signed(sv, h), 128));
            i -= 1;
        }
        let e = W256::sat_add(cw(W2LOG1P_COEFFS[0]), shr512_rnd(mul_w256_signed(sv, h), 128));
        let res = shr512_rnd(mul_w256_signed(sv, e), 251);
        return Wq2(res);
    }
    w2log(Wq2(W256::sat_add(ONE_W, sv)))
}

// ---- wide2 hyperbolic cores (private; exposed through the *_wide2 family) ----

/// The pinned odd series `a * (1 + a^2 * M(a^2))` with the exact 512-bit
/// square (scale 2^256, Horner shift 256) and one final rounding. `a` is
/// the raw magnitude, `0 < a <= 1/2`.
fn series_w2(a: W256, coeffs: &[(i64, u64, u64, u64)]) -> W256 {
    // a^2 * 2^256, EXACT — and fitting the signed 256-bit word (|a| <= 1/2
    // keeps the square under 2^254), so the narrowing is exact
    let t = narrow512(mul_w256_signed(a, a));
    let mut h = cw(*coeffs.last().unwrap());
    let mut i = coeffs.len() - 2;
    while i >= 1 {
        h = W256::sat_add(cw(coeffs[i]), shr512_rnd(mul_w256_signed(t, h), 256));
        i -= 1;
    }
    let s = W256::sat_add(cw(coeffs[0]), shr512_rnd(mul_w256_signed(t, h), 256));
    shr512_rnd(mul_w256_signed(a, s), 251) // f(a) * 2^128
}

/// The pinned even series `1 + a^2 * C(a^2)` (C's constant term pinned to
/// exactly 2^250, so cosh(0) = 1 lands exact; the a^2 factor zeroes the
/// correction at 0).
fn cosh_series_w2(a: W256, coeffs: &[(i64, u64, u64, u64)]) -> W256 {
    let t = narrow512(mul_w256_signed(a, a)); // a^2 * 2^256, EXACT (512-bit)
    let mut h = cw(*coeffs.last().unwrap());
    let mut i = coeffs.len() - 2;
    while i >= 1 {
        h = W256::sat_add(cw(coeffs[i]), shr512_rnd(mul_w256_signed(t, h), 256));
        i -= 1;
    }
    let c = W256::sat_add(cw(coeffs[0]), shr512_rnd(mul_w256_signed(t, h), 256));
    let w = shr512_rnd(mul_w256_signed(t, c), 256); // (cosh(a)-1) * 2^251
    // (cosh(a)-1) * 2^128: the value is < 0.13 * 2^128, one half-up shift
    W256::sat_add(ONE_W, shr512_rnd(w512_from_w256(w), 123))
}

fn w2sinh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    let neg = sv.0 < 0;
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    let aw = Wq2(W256::from_mag(a3, a2, a1, a0, false));
    let res = if !W256::lt(HALF_MAG, av) {
        Wq2::from_w256(series_w2(av, &W2SINH_COEFFS))
    } else if !W256::lt(MID_MAG, av) {
        // (e^a - e^-a) / 2: exact integer difference, half-up halving
        let e1 = w2exp(aw);
        let e2 = w2exp(aw.neg());
        half_up1(e1.sub(e2).raw256())
    } else {
        // the sliver identity e^(a-ln2) - e^(-a-ln2): w2exp rails at
        // 127*ln2 on the ARGUMENT, sinh itself leaves the type at
        // 88.72 — the identity covers the gap exactly; the second exp
        // runs on the NEGATED argument (a + ln2 rails above 89 on the
        // positive side, its negation only underflows toward 0)
        let t1 = w2exp(aw.sub(LN2_WQ2));
        if t1 == Wq2::MAX {
            Wq2::MAX
        } else {
            t1.sub(w2exp(aw.add(LN2_WQ2).neg()))
        }
    };
    if neg { res.neg() } else { res }
}

pub(crate) fn w2cosh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    let aw = Wq2(W256::from_mag(a3, a2, a1, a0, false));
    if !W256::lt(HALF_MAG, av) {
        Wq2::from_w256(cosh_series_w2(av, &W2COSH_COEFFS))
    } else if !W256::lt(MID_MAG, av) {
        // (e^a + e^-a) / 2: exact integer sum, half-up halving
        let e1 = w2exp(aw);
        let e2 = w2exp(aw.neg());
        half_up1(e1.add(e2).raw256())
    } else {
        let t1 = w2exp(aw.sub(LN2_WQ2));
        if t1 == Wq2::MAX {
            Wq2::MAX
        } else {
            t1.add(w2exp(aw.add(LN2_WQ2).neg()))
        }
    }
}

pub(crate) fn w2tanh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    let neg = sv.0 < 0;
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    let aw = Wq2(W256::from_mag(a3, a2, a1, a0, false));
    let res = if !W256::lt(TANH_MAG, av) {
        let two_a = TWO.mul(aw);
        w2expm1(two_a).div(Wq2::ONE.add(w2exp(two_a)))
    } else {
        let two_a = TWO.mul(aw);
        let t = w2exp(two_a.neg());
        Wq2::ONE.sub(TWO.mul(t).div(Wq2::ONE.add(t)))
    };
    if neg { res.neg() } else { res }
}

fn w2asinh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    let neg = sv.0 < 0;
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    let aw = Wq2(W256::from_mag(a3, a2, a1, a0, false));
    let res = if !W256::lt(HALF_MAG, av) {
        Wq2::from_w256(series_w2(av, &W2ASINH_COEFFS))
    } else if !W256::lt(SQRT_MAG, av) {
        let a2 = aw.mul(aw);
        let s = Wq2::sqrt(Wq2::ONE.add(a2));
        w2log(aw.add(s))
    } else {
        // a^2 saturated: ln(a) + ln2 + log1p((sqrt(1+1/a^2)-1)/2)
        let u = Wq2::ONE.div(aw.mul(aw));
        let s1 = Wq2::sqrt(Wq2::ONE.add(u));
        let w = s1.sub(Wq2::ONE).div(TWO);
        w2log(aw).add(LN2_WQ2).add(w2log1p(w))
    };
    if neg { res.neg() } else { res }
}

fn w2acosh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    if !W256::lt(ONE_W, sv) {
        // x <= 1: clamped to the domain edge, acosh(1) = 0 (the negative
        // side included — the sqrt convention, the NaN analogue)
        return Wq2::ZERO;
    }
    if W256::lt(sv, W256(0, 2, 0, 0)) {
        // 1 < x < 2: log1p(t + sqrt(2t + t^2)) with the EXACT t = x - 1
        let t = x.sub(Wq2::ONE);
        let s = Wq2::sqrt(t.add(t).add(t.mul(t)));
        w2log1p(t.add(s))
    } else {
        // ln(x) + ln2 + log1p(-w), w = (1 - sqrt(1 - 1/x^2)) / 2
        let u = Wq2::ONE.div(x.mul(x));
        let s1 = Wq2::sqrt(Wq2::ONE.sub(u));
        let w = Wq2::ONE.sub(s1).div(TWO);
        w2log(x).add(LN2_WQ2).add(w2log1p(w.neg()))
    }
}

fn w2atanh_core(x: Wq2) -> Wq2 {
    let sv = x.raw256();
    let neg = sv.0 < 0;
    let (a3, a2, a1, a0, _) = W256::mag(sv);
    let av = W256(a3 as i64, a2, a1, a0);
    let res = if !W256::lt(av, ONE_W) {
        Wq2::MAX // |x| >= 1: the infinity analogue
    } else if !W256::lt(HALF_MAG, av) {
        Wq2::from_w256(series_w2(av, &W2ATANH_COEFFS))
    } else {
        let l1 = w2log(Wq2(W256::sat_add(ONE_W, sv)));
        let l2 = w2log(Wq2(W256::sat_sub(ONE_W, sv)));
        half_up1(l1.sub(l2).raw256())
    };
    if neg { res.neg() } else { res }
}

// ---- the Wq -> Wq *_wide2 family --------------------------------------------

/// `exp` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid (max |error| <= 0.5 wide ulp — the audited
/// pipeline error is ~2^-64 of a Q63.64 ulp). Rails like `wexp`: the
/// Wq2-internal saturation sits at `|x| >= 89` (double the Q63.64 core's
/// octave range — it only matters for the intermediate), while the single
/// Q63.64 rounding puts the visible rail back at `e^x * 2^64` leaving the
/// 128-bit range, exactly where `wexp` saturates.
///
/// ```
/// use swmath::{exp_wide2, wexp, Wq};
/// assert_eq!(exp_wide2(Wq::ZERO), Wq::ONE);
/// assert_eq!(exp_wide2(Wq::MAX), Wq::MAX);
/// assert_eq!(exp_wide2(-Wq::MAX), Wq::ZERO);
/// // agrees with the Q63.64 core to within its 1.44-wide-ulp floor:
/// let a = exp_wide2(Wq::from_bits(0, 5_000_000_000));
/// let b = wexp(Wq::from_bits(0, 5_000_000_000));
/// assert!(a.sub(b).lo() <= 4);
/// ```
pub fn exp_wide2(x: Wq) -> Wq {
    w2exp(Wq2::from_wq(x)).to_wq()
}

/// `log` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid. Non-positive inputs saturate to `Wq::MIN`
/// like `wlog`.
///
/// ```
/// use swmath::{log_wide2, Wq};
/// assert_eq!(log_wide2(Wq::from_bits(2, 0)).lo(), 12_786_308_645_202_655_660); // ln 2
/// assert_eq!(log_wide2(Wq::ZERO), Wq::MIN);
/// ```
pub fn log_wide2(x: Wq) -> Wq {
    w2log(Wq2::from_wq(x)).to_wq()
}

/// `exp(x) - 1` computed in the wide2 internal mode: `Wq -> Wq`,
/// correctly rounded at the Q63.64 grid; relative accuracy near zero
/// where `wexp(x) - 1` cannot deliver it.
///
/// ```
/// use swmath::{expm1_wide2, Wq};
/// assert_eq!(expm1_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(expm1_wide2(Wq::from_bits(0, 1)).lo(), 1); // e^(2^-64) - 1
/// ```
pub fn expm1_wide2(x: Wq) -> Wq {
    w2expm1(Wq2::from_wq(x)).to_wq()
}

/// `ln(1 + x)` computed in the wide2 internal mode: `Wq -> Wq`,
/// correctly rounded at the Q63.64 grid; `x <= -1` saturates to `Wq::MIN`
/// like `wlog1p`.
///
/// ```
/// use swmath::{log1p_wide2, Wq};
/// assert_eq!(log1p_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(log1p_wide2(Wq::from_bits(0, 1)).lo(), 1); // ln(1 + 2^-64)
/// assert_eq!(log1p_wide2(-Wq::ONE), Wq::MIN);
/// ```
pub fn log1p_wide2(x: Wq) -> Wq {
    w2log1p(Wq2::from_wq(x)).to_wq()
}

/// `sinh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid. Odd; rails at the type boundary exactly
/// like `wsinh`.
///
/// ```
/// use swmath::{sinh_wide2, Wq};
/// assert_eq!(sinh_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(sinh_wide2(Wq::MAX), Wq::MAX);
/// assert_eq!(sinh_wide2(Wq::MIN), Wq::MIN);
/// ```
pub fn sinh_wide2(x: Wq) -> Wq {
    w2sinh_core(Wq2::from_wq(x)).to_wq()
}

/// `cosh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid. Even; `cosh_wide2(0)` is exactly 1.
///
/// ```
/// use swmath::{cosh_wide2, Wq};
/// assert_eq!(cosh_wide2(Wq::ZERO), Wq::ONE);
/// assert_eq!(cosh_wide2(Wq::MAX), Wq::MAX);
/// ```
pub fn cosh_wide2(x: Wq) -> Wq {
    w2cosh_core(Wq2::from_wq(x)).to_wq()
}

/// `tanh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid; saturates at exactly +-1.
///
/// ```
/// use swmath::{tanh_wide2, Wq};
/// assert_eq!(tanh_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(tanh_wide2(Wq::MAX), Wq::ONE);
/// assert_eq!(tanh_wide2(Wq::MIN), -Wq::ONE);
/// ```
pub fn tanh_wide2(x: Wq) -> Wq {
    w2tanh_core(Wq2::from_wq(x)).to_wq()
}

/// `asinh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid; never saturates.
///
/// ```
/// use swmath::{asinh_wide2, Wq};
/// assert_eq!(asinh_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(asinh_wide2(Wq::MAX).hi(), 44); // ln(2*MAX) = 44.36
/// ```
pub fn asinh_wide2(x: Wq) -> Wq {
    w2asinh_core(Wq2::from_wq(x)).to_wq()
}

/// `acosh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid; `x <= 1` clamps to 0 (the domain edge).
///
/// ```
/// use swmath::{acosh_wide2, Wq};
/// assert_eq!(acosh_wide2(Wq::ONE), Wq::ZERO);
/// assert_eq!(acosh_wide2(Wq::ZERO), Wq::ZERO);
/// ```
pub fn acosh_wide2(x: Wq) -> Wq {
    w2acosh_core(Wq2::from_wq(x)).to_wq()
}

/// `atanh` computed in the wide2 internal mode: `Wq -> Wq`, correctly
/// rounded at the Q63.64 grid; `|x| >= 1` saturates to +-MAX.
///
/// ```
/// use swmath::{atanh_wide2, Wq};
/// assert_eq!(atanh_wide2(Wq::ZERO), Wq::ZERO);
/// assert_eq!(atanh_wide2(Wq::ONE), Wq::MAX);
/// assert_eq!(atanh_wide2(Wq::MIN), Wq::MIN);
/// ```
pub fn atanh_wide2(x: Wq) -> Wq {
    w2atanh_core(Wq2::from_wq(x)).to_wq()
}

#[cfg(test)]
mod tests {
    use super::{
        acosh_wide2, asinh_wide2, atanh_wide2, cosh_wide2, exp_wide2, expm1_wide2, log1p_wide2,
        log_wide2, sinh_wide2, tanh_wide2, w2acosh_core, w2asinh_core, w2atanh_core, w2cosh_core,
        w2exp, w2expm1, w2log, w2log1p, w2sinh_core, w2tanh_core,
    };
    use crate::wq::Wq;
    use crate::wq2::Wq2;

    #[test]
    fn exp_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = exp_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (1, 0));
        let r = exp_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (1, 1));
        let r = exp_wide2(Wq::from_bits(0, 2));
        assert_eq!((r.hi(), r.lo()), (1, 2));
        let r = exp_wide2(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (2, 13249961062380153451));
        let r = exp_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (7, 7176818287289529101));
        let r = exp_wide2(Wq::from_bits(0, 8589934592));
        assert_eq!((r.hi(), r.lo()), (1, 8589934594));
        let r = exp_wide2(Wq::from_bits(-1, 0));
        assert_eq!((r.hi(), r.lo()), (0, 6786177901268885275));
        let r = exp_wide2(Wq::from_bits(-44, 0));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = exp_wide2(Wq::from_bits(44, 0));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = exp_wide2(Wq::from_bits(31, 0));
        assert_eq!((r.hi(), r.lo()), (29048849665247, 7844129009763572196));
        let r = exp_wide2(Wq::from_bits(-31, 0));
        assert_eq!((r.hi(), r.lo()), (0, 635025));
        let r = exp_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = exp_wide2(Wq::from_bits(0, 11674931555));
        assert_eq!((r.hi(), r.lo()), (1, 11674931559));
        let r = exp_wide2(Wq::from_bits(0, 13249961062380153451));
        assert_eq!((r.hi(), r.lo()), (2, 939056828779448852));

    }

    #[test]
    fn log_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = log_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (-45, 11779730023959860494));
        let r = log_wide2(Wq::from_bits(0, 2));
        assert_eq!((r.hi(), r.lo()), (-44, 6119294595452964537));
        let r = log_wide2(Wq::from_bits(0, 3));
        assert_eq!((r.hi(), r.lo()), (-44, 13598805675543248516));
        let r = log_wide2(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = log_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (0, 12786308645202655660));
        let r = log_wide2(Wq::from_bits(0, 8589934592));
        assert_eq!((r.hi(), r.lo()), (-22, 9452801620327810099));
        let r = log_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (42, 17987884906763483035));
        let r = log_wide2(Wq::from_bits(4611686018427387904, 0));
        assert_eq!((r.hi(), r.lo()), (42, 17987884906763483035));
        let r = log_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (43, 12327449478256587079));
        let r = log_wide2(Wq::from_bits(4611686018427387904, 0));
        assert_eq!((r.hi(), r.lo()), (42, 17987884906763483035));
        let r = log_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (2, 5581709770980765788));

    }

    #[test]
    fn expm1_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = expm1_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = expm1_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = expm1_wide2(Wq::from_bits(0, 2));
        assert_eq!((r.hi(), r.lo()), (0, 2));
        let r = expm1_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967297));
        let r = expm1_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 11966795255776918679));
        let r = expm1_wide2(Wq::from_bits(0, 9223372036854775809));
        assert_eq!((r.hi(), r.lo()), (0, 11966795255776918681));
        let r = expm1_wide2(Wq::from_bits(-1, 9223372036854775807));
        assert_eq!((r.hi(), r.lo()), (-1, 11188515852577165299));
        let r = expm1_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (22025, 8592397590362595242));
        let r = expm1_wide2(Wq::from_bits(21, 0));
        assert_eq!((r.hi(), r.lo()), (1318815733, 8913737852087902314));
        let r = expm1_wide2(Wq::from_bits(44, 0));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = expm1_wide2(Wq::from_bits(-44, 0));
        assert_eq!((r.hi(), r.lo()), (-1, 1));
        let r = expm1_wide2(Wq::from_bits(0, 11674931555));
        assert_eq!((r.hi(), r.lo()), (0, 11674931559));

    }

    #[test]
    fn log1p_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = log1p_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = log1p_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = log1p_wide2(Wq::from_bits(0, 2));
        assert_eq!((r.hi(), r.lo()), (0, 2));
        let r = log1p_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967296));
        let r = log1p_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 7479511080090283979));
        let r = log1p_wide2(Wq::from_bits(0, 9223372036854775809));
        assert_eq!((r.hi(), r.lo()), (0, 7479511080090283980));
        let r = log1p_wide2(Wq::from_bits(-1, 9223372036854775807));
        assert_eq!((r.hi(), r.lo()), (-1, 5660435428506895954));
        let r = log1p_wide2(Wq::from_bits(-1, 0));
        assert_eq!((r.hi(), r.lo()), (-9223372036854775808, 0));
        let r = log1p_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (43, 12327449478256587081));
        let r = log1p_wide2(Wq::from_bits(4611686018427387904, 5));
        assert_eq!((r.hi(), r.lo()), (42, 17987884906763483039));

    }

    #[test]
    fn sinh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = sinh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = sinh_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = sinh_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967296));
        let r = sinh_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 9612511738454652498));
        let r = sinh_wide2(Wq::from_bits(0, 9223372036854775809));
        assert_eq!((r.hi(), r.lo()), (0, 9612511738454652499));
        let r = sinh_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (3, 11563533513495145959));
        let r = sinh_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (11013, 4295780054738651147));
        let r = sinh_wide2(Wq::from_bits(21, 0));
        assert_eq!((r.hi(), r.lo()), (659407867, 4456868919050273575));
        let r = sinh_wide2(Wq::from_bits(21, 1));
        assert_eq!((r.hi(), r.lo()), (659407867, 4456868919709681443));
        let r = sinh_wide2(Wq::from_bits(22, 0));
        assert_eq!((r.hi(), r.lo()), (1792456423, 1213717927723230877));
        let r = sinh_wide2(Wq::from_bits(25, 0));
        assert_eq!((r.hi(), r.lo()), (36002449668, 12782417885867060098));
        let r = sinh_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = sinh_wide2(Wq::from_bits(-4611686018427387905, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (-9223372036854775808, 0));

    }

    #[test]
    fn cosh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = cosh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (1, 0));
        let r = cosh_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (1, 0));
        let r = cosh_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (1, 1));
        let r = cosh_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (1, 2354283517322266182));
        let r = cosh_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (3, 14060028847503934758));
        let r = cosh_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (11013, 4296617535623944095));
        let r = cosh_wide2(Wq::from_bits(21, 0));
        assert_eq!((r.hi(), r.lo()), (659407867, 4456868933037628739));
        let r = cosh_wide2(Wq::from_bits(21, 1));
        assert_eq!((r.hi(), r.lo()), (659407867, 4456868933697036606));
        let r = cosh_wide2(Wq::from_bits(25, 0));
        assert_eq!((r.hi(), r.lo()), (36002449668, 12782417886123247444));
        let r = cosh_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = cosh_wide2(Wq::from_bits(-4611686018427387905, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));

    }

    #[test]
    fn tanh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = tanh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = tanh_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = tanh_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967296));
        let r = tanh_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 8524556932045589908));
        let r = tanh_wide2(Wq::from_bits(0, 13835058055282163712));
        assert_eq!((r.hi(), r.lo()), (0, 11716430173373022522));
        let r = tanh_wide2(Wq::from_bits(0, 13835058055282163713));
        assert_eq!((r.hi(), r.lo()), (0, 11716430173373022522));
        let r = tanh_wide2(Wq::from_bits(5, 0));
        assert_eq!((r.hi(), r.lo()), (0, 18445069187978660264));
        let r = tanh_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (0, 18446743997666405033));
        let r = tanh_wide2(Wq::from_bits(30, 0));
        assert_eq!((r.hi(), r.lo()), (1, 0));
        let r = tanh_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (1, 0));
        let r = tanh_wide2(Wq::from_bits(-9223372036854775808, 0));
        assert_eq!((r.hi(), r.lo()), (-1, 0));
        let r = tanh_wide2(Wq::from_bits(-1, 18446744065119617024));
        assert_eq!((r.hi(), r.lo()), (-1, 18446744065119617024));

    }

    #[test]
    fn asinh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = asinh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = asinh_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = asinh_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967296));
        let r = asinh_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 8876791382117197395));
        let r = asinh_wide2(Wq::from_bits(0, 9223372036854775809));
        assert_eq!((r.hi(), r.lo()), (0, 8876791382117197396));
        let r = asinh_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (1, 8183630072642040569));
        let r = asinh_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (2, 18413963292649937572));
        let r = asinh_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (43, 12327449478256587079));
        let r = asinh_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (44, 6667014049749691122));
        let r = asinh_wide2(Wq::from_bits(-9223372036854775808, 0));
        assert_eq!((r.hi(), r.lo()), (-45, 11779730023959860494));

    }

    #[test]
    fn acosh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = acosh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = acosh_wide2(Wq::from_bits(0, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = acosh_wide2(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = acosh_wide2(Wq::from_bits(1, 1));
        assert_eq!((r.hi(), r.lo()), (0, 6074001000));
        let r = acosh_wide2(Wq::from_bits(1, 1099511627776));
        assert_eq!((r.hi(), r.lo()), (0, 6369051640890351));
        let r = acosh_wide2(Wq::from_bits(1, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 17753582764234394790));
        let r = acosh_wide2(Wq::from_bits(1, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (1, 5846841206713305534));
        let r = acosh_wide2(Wq::from_bits(2, 0));
        assert_eq!((r.hi(), r.lo()), (1, 5846841206713305534));
        let r = acosh_wide2(Wq::from_bits(4, 0));
        assert_eq!((r.hi(), r.lo()), (2, 1170207374702686046));
        let r = acosh_wide2(Wq::from_bits(10, 0));
        assert_eq!((r.hi(), r.lo()), (2, 18321727650654750713));
        let r = acosh_wide2(Wq::from_bits(4611686018427387903, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (43, 12327449478256587079));
        let r = acosh_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (44, 6667014049749691122));

    }

    #[test]
    fn atanh_wide2_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = atanh_wide2(Wq::from_bits(0, 0));
        assert_eq!((r.hi(), r.lo()), (0, 0));
        let r = atanh_wide2(Wq::from_bits(0, 1));
        assert_eq!((r.hi(), r.lo()), (0, 1));
        let r = atanh_wide2(Wq::from_bits(0, 4294967296));
        assert_eq!((r.hi(), r.lo()), (0, 4294967296));
        let r = atanh_wide2(Wq::from_bits(0, 9223372036854775808));
        assert_eq!((r.hi(), r.lo()), (0, 10132909862646469819));
        let r = atanh_wide2(Wq::from_bits(0, 9223372036854775809));
        assert_eq!((r.hi(), r.lo()), (0, 10132909862646469821));
        let r = atanh_wide2(Wq::from_bits(0, 18446744073709551614));
        assert_eq!((r.hi(), r.lo()), (22, 3333507024874845561));
        let r = atanh_wide2(Wq::from_bits(0, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (22, 9726661347476173391));
        let r = atanh_wide2(Wq::from_bits(1, 0));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = atanh_wide2(Wq::from_bits(1, 1));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));
        let r = atanh_wide2(Wq::from_bits(-2, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (-9223372036854775808, 0));
        let r = atanh_wide2(Wq::from_bits(9223372036854775807, 18446744073709551615));
        assert_eq!((r.hi(), r.lo()), (9223372036854775807, 18446744073709551615));

// Wq2-native cores (from_bits(hi, m2, m1, lo) quadruples)
        let r = w2exp(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 2, 13249961062380153450, 13794904443024896967)); // w2exp(1.0)
        let r = w2exp(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 7, 7176818287289529100, 16784502510167191201)); // w2exp(2.0)
        let r = w2log(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 12786308645202655659, 14547668686819489455)); // w2log(2.0)
        let r = w2log(Wq2::from_bits(0, 10, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 2, 5581709770980765787, 12203445119827585188)); // w2log(10.0)
        let r = w2expm1(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 13249961062380153450, 13794904443024896967)); // w2expm1(1.0)
        let r = w2log1p(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 7479511080090283978, 15723713079827531270)); // w2log1p(0.5)
        let r = w2sinh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 3231891580555634088, 164742571779685725)); // w2sinh(1.0)
        let r = w2cosh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 10018069481824519362, 13630161871245211243)); // w2cosh(1.0)
        let r = w2tanh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 14048932482948833964, 3573027179016202227)); // w2tanh(1.0)
        let r = w2asinh_core(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 8183630072642040568, 16731298672386851210)); // w2asinh(2.0)
        let r = w2acosh_core(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 5846841206713305534, 7515329207066611404)); // w2acosh(2.0)
        let r = w2atanh_core(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 10132909862646469819, 5912318846468734555)); // w2atanh(0.5)
        let r = w2exp(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 11966795255776918679, 3314362039126981042)); // w2exp(0.5)
        let r = w2log(Wq2::from_bits(0, 3, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 1819075651583388022, 11824637692937469110)); // w2log(3.0)
    }

    #[test]
    fn wq2_native_golden() {
        // bit-exact vectors from codegen/gen_wide2.py (mpmath-60 audited)
        let r = w2exp(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 2, 13249961062380153450, 13794904443024896967)); // w2exp(1.0)
        let r = w2exp(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 7, 7176818287289529100, 16784502510167191201)); // w2exp(2.0)
        let r = w2log(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 12786308645202655659, 14547668686819489455)); // w2log(2.0)
        let r = w2log(Wq2::from_bits(0, 10, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 2, 5581709770980765787, 12203445119827585188)); // w2log(10.0)
        let r = w2expm1(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 13249961062380153450, 13794904443024896967)); // w2expm1(1.0)
        let r = w2log1p(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 7479511080090283978, 15723713079827531270)); // w2log1p(0.5)
        let r = w2sinh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 3231891580555634088, 164742571779685725)); // w2sinh(1.0)
        let r = w2cosh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 10018069481824519362, 13630161871245211243)); // w2cosh(1.0)
        let r = w2tanh_core(Wq2::from_bits(0, 1, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 14048932482948833964, 3573027179016202227)); // w2tanh(1.0)
        let r = w2asinh_core(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 8183630072642040568, 16731298672386851210)); // w2asinh(2.0)
        let r = w2acosh_core(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 5846841206713305534, 7515329207066611404)); // w2acosh(2.0)
        let r = w2atanh_core(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 0, 10132909862646469819, 5912318846468734555)); // w2atanh(0.5)
        let r = w2exp(Wq2::from_bits(0, 0, 9223372036854775808, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 11966795255776918679, 3314362039126981042)); // w2exp(0.5)
        let r = w2log(Wq2::from_bits(0, 3, 0, 0));
        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), (0, 1, 1819075651583388022, 11824637692937469110)); // w2log(3.0)
    }
}
