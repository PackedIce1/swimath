//! The wide internal mode: Q63.64 fixed point on 128 software bits.
//!
//! [`Wq`] is the double-precision sibling of [`Fix`]: value `= bits * 2^-64`
//! held as a 128-bit two's complement integer (`Wide`, two 64-bit halves —
//! the same software-limb repr as every wide intermediate of the library,
//! never `i128`, never a float). One `Fix` grid step is `2^32` `Wq` steps,
//! so promoting a `Fix` into `Wq` is EXACT (a pure left shift) and rounding
//! a `Wq` result back to `Fix` loses at most half a Q31.32 ulp of what the
//! wider grid carried. That is what makes the `_wide` function family
//! (crate-level re-exports: `exp_wide`, `log_wide`, `sinh_wide`, ...)
//! correctly rounded at the Q31.32 boundary: the whole pipeline runs at
//! Q63.64 and rounds ONCE on the way out, instead of accumulating Q31.32
//! rounding at every step.
//!
//! Arithmetic follows the house rules exactly as `Fix` does: saturating
//! rails at `+-2^63` (values `=(2^63 - 2^-64)`), round-half-up toward
//! +infinity on every narrowing (magnitudes with a toward-+infinity tie
//! fold for division), `x / 0` rails by the numerator sign, `0 / 0` maps
//! to zero, and `sqrt` of a negative is the limit at zero from above. All
//! products run through the exact 256-bit limb multiply; `sqrt` is the
//! classic restoring digit-by-digit root over the exact 192-bit radicand
//! `raw * 2^64` — correctly rounded, ties impossible (a tie would need
//! `N - root^2 == root + 1/4`, impossible for integers — the same parity
//! argument as [`crate::sqrt`]).
//!
//! Everything here is bit-identical in debug and release on every target.

use crate::fix::Fix;
use crate::trig::Wide;

/// A Q63.64 fixed-point number: value `= bits * 2^-64` with the bits held
/// as a 128-bit two's complement integer (hi `i64`, lo `u64`).
///
/// Constructed from [`Fix`] (lossless), `f64`/`f32`/`i64` (round-half-even,
/// saturating, NaN -> zero — the documented `Fix` conversion rules), or the
/// raw halves. Arithmetic is saturating with the house rounding rule; the
/// rails are `Wq::MAX = (2^63 - 2^-64)` and `Wq::MIN = -2^63`.
///
/// ```
/// use swmath::{Fix, Wq};
///
/// // Fix -> Wq is exact; Wq -> Fix rounds once, half-up:
/// let a = Wq::from_fix(Fix::from_f64(0.1));
/// assert_eq!(a.hi(), 0);
/// assert_eq!(a.lo(), 0x1999_999A_0000_0000);
/// assert_eq!(a.to_fix(), Fix::from_f64(0.1));
/// // one Q31.32 ulp is 2^32 Wq steps; Wq resolves 2^32 times finer:
/// let one = Wq::ONE;
/// assert_eq!(one.sub(Wq::from_fix(Fix::from_f64(0.9999999998))).lo(), 4_294_967_296);
/// ```
#[derive(Clone, Copy)]
pub struct Wq(Wide);

impl core::fmt::Debug for Wq {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Wq")
            .field("hi", &self.0.0)
            .field("lo", &self.0.1)
            .finish()
    }
}

impl Wq {
    /// Zero.
    pub const ZERO: Wq = Wq(Wide(0, 0));
    /// One (`2^64` raw).
    pub const ONE: Wq = Wq(Wide(1, 0));
    /// The most negative value, `-2^63` exactly.
    pub const MIN: Wq = Wq(Wide(i64::MIN, 0));
    /// The most positive value, `2^63 - 2^-64`.
    pub const MAX: Wq = Wq(Wide(i64::MAX, u64::MAX));

    /// Builds from the raw two's complement halves (`hi * 2^64 + lo`).
    pub const fn from_bits(hi: i64, lo: u64) -> Wq {
        Wq(Wide(hi, lo))
    }

    /// The raw bits as a `Wide` (crate-internal bridge for the wide cores).
    pub(crate) const fn raw128(self) -> Wide {
        self.0
    }

    /// Builds from the raw bits (crate-internal bridge).
    pub(crate) const fn from_wide(w: Wide) -> Wq {
        Wq(w)
    }

    /// The high 64 bits of the two's complement raw.
    pub const fn hi(self) -> i64 {
        self.0.0
    }

    /// The low 64 bits of the two's complement raw.
    pub const fn lo(self) -> u64 {
        self.0.1
    }

    /// Lossless promotion from `Fix`: one `Fix` grid step is `2^32` `Wq`
    /// steps, so `raw * 2^32` is exact for every input including `MIN`.
    pub const fn from_fix(v: Fix) -> Wq {
        let r = v.raw();
        // r * 2^32: r < 2^63 -> the product is 96 bits, well inside 128.
        Wq(Wide(r >> 32, (r as u64) << 32))
    }

    /// Rounds to `Fix` with one round-half-up (toward +infinity) narrowing
    /// of `raw >> 32`, saturating at the Q31.32 rails.
    pub const fn to_fix(self) -> Fix {
        // q = (raw + 2^31) >> 32, the round-half-up narrowing. The add can
        // wrap the 128-bit two's complement in exactly one corner
        // (raw == MAX: lo_sum carries and hi_sum wraps to i64::MIN) — the
        // true sum 2^127 + 2^31 - 1 then narrows past the rail, which the
        // wrap arm resolves to Fix::MAX directly.
        let lo_sum = self.0.1.wrapping_add(1u64 << 31);
        let carry = (lo_sum < self.0.1) as i64;
        let hi_sum = self.0.0.wrapping_add(carry);
        if carry == 1 && self.0.0 == i64::MAX {
            return Fix::MAX;
        }
        // q is a 96-bit two's complement value (hi_sum, lo_sum) >> 32:
        let lo_q = ((hi_sum as u64) << 32) | (lo_sum >> 32);
        let hi_q = hi_sum >> 32;
        // the sign of the 96-bit value lives in hi_q (the full arithmetic
        // shift of hi_sum), not in lo_q's top bit; the value fits an i64
        // exactly when hi_q is 0 (positive, lo_q below 2^63) or -1
        // (negative, lo_q at or above 2^63) — anything wider saturates
        // toward its own sign
        if hi_q == 0 {
            if lo_q < (1u64 << 63) {
                Fix::from_raw(lo_q as i64)
            } else {
                Fix::MAX
            }
        } else if hi_q == -1 {
            if lo_q >= (1u64 << 63) {
                Fix::from_raw(lo_q as i64)
            } else {
                Fix::MIN
            }
        } else if hi_q > 0 {
            Fix::MAX
        } else {
            Fix::MIN
        }
    }

    /// Converts from `f64`: round to nearest, ties to even; saturates at
    /// the Q63.64 limits; NaN maps to zero. Deterministic integer bit math,
    /// the [`Fix::from_f64`] rules generalized by +64 fractional bits.
    pub fn from_f64(v: f64) -> Wq {
        let bits = v.to_bits();
        let neg = (bits >> 63) != 0;
        let e = ((bits >> 52) & 0x7FF) as u32;
        let frac = bits & ((1u64 << 52) - 1);
        if e == 0x7FF {
            return if frac != 0 {
                Wq::ZERO
            } else if neg {
                Wq::MIN
            } else {
                Wq::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-1074; scaled by 2^64 -> frac * 2^-1010.
            (frac, -1010i32)
        } else {
            // Normal: (frac | 2^52) * 2^(e - 1075); scaled by 2^64.
            (frac | (1u64 << 52), (e as i32) - 1011)
        };
        round_shift_w128(mant, sh, neg)
    }

    /// Converts from `f32`, same rules as [`Wq::from_f64`].
    pub fn from_f32(v: f32) -> Wq {
        let bits = v.to_bits();
        let neg = (bits >> 31) != 0;
        let e = (bits >> 23) & 0xFF;
        let frac = (bits & ((1u32 << 23) - 1)) as u64;
        if e == 0xFF {
            return if frac != 0 {
                Wq::ZERO
            } else if neg {
                Wq::MIN
            } else {
                Wq::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-149; scaled by 2^64 -> frac * 2^-85.
            (frac, -85i32)
        } else {
            // Normal: (frac | 2^23) * 2^(e - 150); scaled by 2^64.
            (frac | (1u64 << 23), (e as i32) - 86)
        };
        round_shift_w128(mant, sh, neg)
    }

    /// Exact conversion to `f64`, pure integer bit construction: the
    /// 53-bit significand is rounded from the 128-bit raw magnitude with
    /// round-to-nearest-ties-even, then the IEEE-754 pattern is assembled.
    /// Values beyond the f64 range saturate to `+-inf` (the honest limit;
    /// [`Fix::to_f64`] never needs this arm but `Wq` reaches `2^63`).
    pub fn to_f64(self) -> f64 {
        let (mag_hi, mag_lo, neg) = w128_mag(self.0);
        if mag_hi == 0 && mag_lo == 0 {
            return f64::from_bits(0);
        }
        // bit length: 65..=128 when hi != 0, else 1..=64
        let len: u32 = if mag_hi != 0 {
            128 - mag_hi.leading_zeros()
        } else {
            64 - mag_lo.leading_zeros()
        };
        // value = mag * 2^-64 in [2^(len-65), 2^(len-64)); unbiased
        // exponent = len - 65; biased = 1023 + len - 65 = 958 + len.
        let (e, frac) = if len <= 53 {
            // hi != 0 would mean len >= 65, so the magnitude is entirely
            // in lo and fits the significand without rounding
            (958 + len, mag_lo << (53 - len))
        } else {
            let k = len - 53;
            let (m, gt, eq) = round_top53(mag_hi, mag_lo, len, k);
            let m = if gt || (eq && (m & 1) == 1) {
                m + 1
            } else {
                m
            };
            if m == 1u64 << 53 {
                // rounding carried into the next binade
                (959 + len, 0)
            } else {
                (958 + len, m & ((1u64 << 52) - 1))
            }
        };
        if e >= 0x7FF {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        f64::from_bits(((neg as u64) << 63) | ((e as u64) << 52) | frac)
    }
}

/// Rounds the 128-bit magnitude `(hi:lo)` to its top `53` bits.
/// Returns the truncated significand plus two flags: the dropped
/// remainder is greater than half, or exactly half (the caller folds in
/// the ties-to-even rule). `len > 53`, `k = len - 53` dropped bits.
const fn round_top53(hi: u64, lo: u64, len: u32, k: u32) -> (u64, bool, bool) {
    if hi == 0 {
        let m = lo >> k;
        let rem = lo & ((1u64 << k) - 1);
        let half = 1u64 << (k - 1);
        return (m, rem > half, rem == half);
    }
    // hi != 0: hlen = len - 64 bits live in hi, k = len - 53 = hlen + 11
    let hlen = len - 64;
    if hlen >= 53 {
        // dropped bits: hi's low `drop = hlen - 53` bits and all of lo;
        // remainder = rem_hi * 2^64 + lo, half = 2^(k-1) = 2^(drop + 63)
        let drop = hlen - 53; // 0..=11
        let m = hi >> drop;
        let rem_hi = hi & ((1u64 << drop) - 1);
        if drop == 0 {
            // rem_hi == 0 always; half = 2^63 lives entirely in the low word
            return (m, lo > (1u64 << 63), lo == (1u64 << 63));
        }
        let half2 = 1u64 << (drop - 1); // 2^(drop-1); half = half2 * 2^64
        let gt = rem_hi > half2 || (rem_hi == half2 && lo > 0);
        let eq = rem_hi == half2 && lo == 0;
        (m, gt, eq)
    } else {
        // hlen < 53: m takes hlen bits from hi and (53 - hlen) from lo's
        // top; the dropped region (k = hlen + 11 <= 63 bits) covers all of
        // lo and none of hi (hlen < 53 < k), so the remainder is exactly
        // lo and half = 2^(k-1) fits a u64.
        let m = (hi << (53 - hlen)) | (lo >> (11 + hlen));
        let half = 1u64 << (k - 1);
        (m, lo > half, lo == half)
    }
}

// ---------- software wide arithmetic (no i128, no floats) ----------

/// Magnitude of a 128-bit two's complement value as `(hi, lo)` unsigned
/// plus the sign. `MIN`'s magnitude `2^127` is represented exactly.
pub(crate) const fn w128_mag(w: Wide) -> (u64, u64, bool) {
    if w.0 >= 0 {
        (w.0 as u64, w.1, false)
    } else {
        // -x = !x + 1 on both limbs; the low overflow carries into hi
        let (lo, ovf) = (!w.1).overflowing_add(1);
        let hi = (!w.0 as u64).wrapping_add(ovf as u64);
        (hi, lo, true)
    }
}

/// Builds a two's complement value from a magnitude and sign.
pub(crate) const fn w128_from_mag(hi: u64, lo: u64, neg: bool) -> Wide {
    if neg {
        // negate: !(hi,lo) + 1
        let (lo2, ovf) = (!lo).overflowing_add(1);
        let hi2 = (!hi).wrapping_add(ovf as u64) as i64;
        Wide(hi2, lo2)
    } else {
        Wide(hi as i64, lo)
    }
}

/// A 256-bit two's complement value, 8 little-endian 32-bit limbs. Only
/// the exact product / shifted-intermediate surface is exposed; every
/// narrowing back to `Wide` goes through `shr256_rnd`'s fit check.
pub(crate) type U256 = [u32; 8];

/// 4x4 32-bit-limb schoolbook product of the two magnitudes, sign folded
/// into a 256-bit two's complement result. The inner accumulator is
/// bounded by `(2^32-1)^2 + 2*(2^32-1) < 2^64`, so no limb overflows.
pub(crate) const fn mul_w128_signed(a: Wide, b: Wide) -> U256 {
    let (a_hi, a_lo, aneg) = w128_mag(a);
    let (b_hi, b_lo, bneg) = w128_mag(b);
    // little-endian limbs (limb 0 = bits 0..31), matching the helpers
    let x = [
        a_lo as u32,
        (a_lo >> 32) as u32,
        a_hi as u32,
        (a_hi >> 32) as u32,
    ];
    let y = [
        b_lo as u32,
        (b_lo >> 32) as u32,
        b_hi as u32,
        (b_hi >> 32) as u32,
    ];
    let mut r = [0u32; 8];
    let mut i = 0;
    while i < 4 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 4 {
            let cur = r[i + j] as u64 + x[i] as u64 * y[j] as u64 + carry;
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
    if aneg != bneg {
        u256_neg(r)
    } else {
        r
    }
}

/// Two's complement 256-bit negation.
pub(crate) const fn u256_neg(mut a: U256) -> U256 {
    let mut carry = 1u64;
    let mut i = 0;
    while i < 8 {
        let cur = (!a[i]) as u64 + carry;
        a[i] = cur as u32;
        carry = cur >> 32;
        i += 1;
    }
    a
}

/// Adds `1 << bit` to a 256-bit value (wrapping).
pub(crate) const fn u256_add_bit(mut a: U256, bit: u32) -> U256 {
    let mut i = (bit / 32) as usize;
    let mut cur = a[i] as u64 + (1u64 << (bit % 32));
    a[i] = cur as u32;
    cur >>= 32;
    while cur != 0 && i + 1 < 8 {
        i += 1;
        cur += a[i] as u64;
        a[i] = cur as u32;
        cur >>= 32;
    }
    a
}

/// Wrapping 256-bit two's complement addition.
pub(crate) const fn u256_add(a: U256, b: U256) -> U256 {
    let mut r = [0u32; 8];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 8 {
        let cur = a[i] as u64 + b[i] as u64 + carry;
        r[i] = cur as u32;
        carry = cur >> 32;
        i += 1;
    }
    r
}

/// Wrapping 256-bit two's complement subtraction.
pub(crate) const fn u256_sub(a: U256, b: U256) -> U256 {
    u256_add(a, u256_neg(b))
}

/// Unsigned magnitude comparison of two 256-bit limb arrays: `a >= b`.
/// Both operands are treated as magnitudes (the two's complement reading
/// is irrelevant); every call site keeps them inside `[0, 2^255)`.
pub(crate) const fn u256_ge(a: U256, b: U256) -> bool {
    let mut i = 7;
    while i > 0 {
        if a[i as usize] != b[i as usize] {
            return a[i as usize] > b[i as usize];
        }
        i -= 1;
    }
    a[0] >= b[0]
}

/// `a << 1 | bit` on a 256-bit limb array (the restoring-division shift;
/// the top limb's bit 31 shifts out — call sites keep the values small
/// enough that it is zero).
pub(crate) const fn u256_shl1_or(a: U256, bit: u32) -> U256 {
    let mut r = [0u32; 8];
    let mut carry = bit & 1;
    let mut i = 0;
    while i < 8 {
        r[i as usize] = (a[i as usize] << 1) | carry;
        carry = a[i as usize] >> 31;
        i += 1;
    }
    r
}

/// Magnitude schoolbook multiply: an 8-limb (256-bit) operand times a
/// 4-limb (128-bit) operand into 12 limbs. Both operands are magnitudes;
/// the 12-limb result holds the exact product (call sites prove the top
/// limbs are zero whenever they narrow it back to 8).
pub(crate) const fn mul_mag_limbs(a: U256, b: [u32; 4]) -> [u32; 12] {
    let mut r = [0u32; 12];
    let mut i = 0;
    while i < 8 {
        let ai = a[i as usize] as u64;
        if ai == 0 {
            i += 1;
            continue;
        }
        let mut carry = 0u64;
        let mut j = 0;
        while j < 4 {
            let cur = r[i as usize + j as usize] as u64 + ai * b[j as usize] as u64 + carry;
            r[i as usize + j as usize] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 4;
        while carry != 0 && k < 12 {
            let cur = r[k as usize] as u64 + carry;
            r[k as usize] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    r
}

/// Truncating division of two 256-bit magnitudes: returns
/// `(quotient, remainder)` with `num == q * den + r` and `r < den`.
/// `den` must be nonzero (call sites guarantee it; the debug assert turns
/// a broken bound into a loud failure). The restoring loop runs one step
/// per dividend bit, so the quotient carries at most 256 bits — every
/// call site bounds it far below that.
pub(crate) const fn divmod_mag256(num: U256, den: U256) -> (U256, U256) {
    debug_assert!(
        den[0] != 0
            || den[1] != 0
            || den[2] != 0
            || den[3] != 0
            || den[4] != 0
            || den[5] != 0
            || den[6] != 0
            || den[7] != 0,
        "divmod_mag256: zero divisor"
    );
    let mut q = [0u32; 8];
    let mut rem = [0u32; 8];
    let mut i = 255;
    while i >= 0 {
        let bit = (num[(i / 32) as usize] >> (i % 32)) & 1;
        rem = u256_shl1_or(rem, bit);
        if u256_ge(rem, den) {
            rem = u256_sub(rem, den);
            q[(i / 32) as usize] |= 1u32 << (i % 32);
        }
        i -= 1;
    }
    (q, rem)
}

/// A signed 128-bit value times 2^64 as a 256-bit two's complement
/// (sign-extended shift — the value always fits). The low word lands in
/// limbs 2..3 (weights 2^64, 2^96) and the high word in limbs 4..5
/// (weights 2^128, 2^160).
pub(crate) const fn w256_shl64(w: Wide) -> U256 {
    let sext = if w.0 < 0 { 0xFFFF_FFFFu32 } else { 0 };
    [
        0,
        0,
        w.1 as u32,
        (w.1 >> 32) as u32,
        w.0 as u32,
        (w.0 >> 32) as u32,
        sext,
        sext,
    ]
}

/// Limb `idx` of a 256-bit value with the sign extension beyond limb 7.
pub(crate) const fn u256_word(v: U256, idx: u32, ext: u32) -> u32 {
    if idx < 8 {
        v[idx as usize]
    } else {
        ext
    }
}

/// Arithmetic shift right by `s` (0..=255) of a 256-bit two's complement
/// value with round-half-up (toward +infinity): `2^(s-1)` is added before
/// the shift, the same rule as `Wide::rnd_shr`. The result must fit a
/// 128-bit two's complement (every call site's bounds guarantee it; the
/// debug assert turns a broken bound into a loud failure, and the release
/// path saturates defensively toward the sign).
pub(crate) const fn shr256_rnd(p: U256, s: u32) -> Wide {
    debug_assert!(s < 256, "shr256 shift out of range");
    let v = if s == 0 { p } else { u256_add_bit(p, s - 1) };
    let lw = s / 32;
    let rb = s % 32;
    let sign = (v[7] >> 31) != 0;
    let ext = if sign { 0xFFFF_FFFFu32 } else { 0 };
    let mut out = [0u32; 8];
    let mut i = 0u32;
    while i < 8 {
        if rb == 0 {
            out[i as usize] = u256_word(v, lw + i, ext);
        } else {
            out[i as usize] =
                (u256_word(v, lw + i, ext) >> rb) | (u256_word(v, lw + i + 1, ext) << (32 - rb));
        }
        i += 1;
    }
    // fit check: the shifted value's limbs 4..8 must all equal the sign
    // extension of its own bit 127 (limb 3's top bit)
    let sext = (out[3] >> 31) != 0;
    let rext = if sext { 0xFFFF_FFFFu32 } else { 0 };
    let mut fit = true;
    let mut j = 4;
    while j < 8 {
        if out[j] != rext {
            fit = false;
        }
        j += 1;
    }
    let lo = ((out[1] as u64) << 32) | out[0] as u64;
    let hi = ((out[3] as u64) << 32) | out[2] as u64;
    if fit {
        Wide(hi as i64, lo)
    } else if sign {
        Wide(i64::MIN, 0)
    } else {
        Wide(i64::MAX, u64::MAX)
    }
}

/// 128-bit magnitude compare: `a >= b`.
pub(crate) const fn mag4_ge(a: [u32; 4], b: [u32; 4]) -> bool {
    let mut i = 3;
    while i >= 0 {
        if a[i as usize] != b[i as usize] {
            return a[i as usize] > b[i as usize];
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    true
}

/// 128-bit magnitude subtract (`a >= b` guaranteed by the caller).
pub(crate) const fn mag4_sub(mut a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < 4 {
        let cur = (a[i] as u64).wrapping_sub(b[i] as u64).wrapping_sub(borrow);
        a[i] = cur as u32;
        borrow = (cur >> 63) & 1;
        i += 1;
    }
    a
}

/// 128-bit magnitude shift left by one, or-ing a bit in at the bottom.
pub(crate) const fn mag4_shl1_or(a: [u32; 4], bit: u32) -> [u32; 4] {
    // little-endian *2: bit i of limb_{i-1} becomes bit 0 of limb_i; the
    // pulled dividend bit enters at limb 0's bottom
    [
        (a[0] << 1) | bit,
        (a[1] << 1) | a[0] >> 31,
        (a[2] << 1) | a[1] >> 31,
        (a[3] << 1) | a[2] >> 31,
    ]
}

/// 256-bit magnitude shift left by one, or-ing a bit in at the bottom.
pub(crate) const fn mag8_shl1_or(mut a: [u32; 8], bit: u32) -> [u32; 8] {
    // little-endian *2: process high limbs first so each sees the OLD
    // low neighbour's top bit; the produced bit enters at limb 0
    let mut i = 7;
    while i > 0 {
        a[i] = (a[i] << 1) | a[i - 1] >> 31;
        i -= 1;
    }
    a[0] = (a[0] << 1) | bit;
    a
}

/// Exact floor square root of the 192-bit unsigned integer
/// `(hi, mid, lo)` (`hi * 2^128 + mid * 2^64 + lo`), returned as
/// `(root_hi, root_lo, rem_hi, rem_lo)` with
/// `root^2 + rem == radicand` and `rem <= 2 * root`. The classic restoring
/// digit-by-digit algorithm consumes the input two bits at a time (96
/// steps): each step shifts the partial remainder left by two, pulls in
/// the next pair, and conditionally subtracts `4 * root + 1`. Only
/// shifts, subtracts and compares on `u64` pairs — no multiplies. The
/// bounds that keep every intermediate inside the u64 pairs: after k
/// steps `root < 2^k` and `rem <= 2 * root`, so the shifted remainder is
/// `< 8 * root + 4 < 2^99` and the trial value `4 * root + 1 < 2^98` even
/// after the last step (root < 2^96, rem < 2^97: one spare bit each).
pub(crate) const fn isqrt_w192(hi: u64, mid: u64, lo: u64) -> (u64, u64, u64, u64) {
    let mut rhi = 0u64;
    let mut rlo = 0u64;
    let mut chi = 0u64;
    let mut clo = 0u64;
    let mut w = 0;
    while w < 3 {
        let word = if w == 0 { hi } else if w == 1 { mid } else { lo };
        let mut j = 0;
        while j < 32 {
            let pair = (word >> (62 - 2 * j)) & 3;
            // rem = rem * 4 + pair
            let rlo2 = (rlo << 2) | pair;
            let rhi2 = (rhi << 2) | (rlo >> 62);
            // trial = 4 * root + 1 (the OLD root's top bits feed the trial)
            let tlo = (clo << 2) | 1;
            let thi = (chi << 2) | (clo >> 62);
            let ge = rhi2 > thi || (rhi2 == thi && rlo2 >= tlo);
            if ge {
                // rem -= trial
                let (rlo3, b1) = rlo2.overflowing_sub(tlo);
                let rhi3 = rhi2.wrapping_sub(thi).wrapping_sub(b1 as u64);
                rhi = rhi3;
                rlo = rlo3;
                // root = root * 2 + 1 (carry from the OLD low word)
                let c = clo >> 63;
                clo = (clo << 1) | 1;
                chi = (chi << 1) | c;
            } else {
                rhi = rhi2;
                rlo = rlo2;
                // root = root * 2 (carry from the OLD low word)
                let c = clo >> 63;
                clo <<= 1;
                chi = (chi << 1) | c;
            }
            j += 1;
        }
        w += 1;
    }
    (chi, clo, rhi, rlo)
}

impl Wq {
    /// Saturating negation: `-MIN == MAX` (the IEEE-754 negate analogue),
    /// every other value negates exactly.
    pub const fn neg(self) -> Wq {
        if self.0.0 == i64::MIN && self.0.1 == 0 {
            Wq::MAX
        } else {
            // flip the magnitude's sign (mag returns the value's own sign)
            let (hi, lo, neg) = w128_mag(self.0);
            Wq(w128_from_mag(hi, lo, !neg))
        }
    }

    /// Saturating addition: `self + other`, clamped to the Q63.64 rails.
    /// Overflow is detected by the sign flip (`a` and `b` sharing a sign
    /// while the sum flips it), the same wrap semantics the 128-bit
    /// two's complement add gives.
    pub const fn add(self, o: Wq) -> Wq {
        let s = self.0.add_wide(o.0);
        let sa = self.0.0 < 0;
        let sb = o.0.0 < 0;
        let ss = s.0 < 0;
        if (sa == sb) && (ss != sa) {
            if sa {
                Wq::MIN
            } else {
                Wq::MAX
            }
        } else {
            Wq(s)
        }
    }

    /// Saturating subtraction: `self - other`, clamped to the Q63.64
    /// rails. The wrapping 128-bit difference is exact whenever the true
    /// value fits; overflow (the operands' signs differing while the
    /// result's sign differs from the minuend's) clamps toward the
    /// minuend's sign — the same semantics as [`Fix::sub`]'s
    /// `saturating_sub`, so `x - x == 0` for every `x`, including `MIN`
    /// (whose negation alone saturates to `MAX`).
    pub const fn sub(self, o: Wq) -> Wq {
        let d = self.0.sub_wide(o.0);
        let sa = self.0.0 < 0;
        let sb = o.0.0 < 0;
        let sd = d.0 < 0;
        if sa != sb && sd != sa {
            if sa {
                Wq::MIN
            } else {
                Wq::MAX
            }
        } else {
            Wq(d)
        }
    }

    /// Saturating multiplication, rounded with the house rule
    /// (round-half-up toward +infinity): the exact 256-bit product of the
    /// two raw values is narrowed to Q63.64 with one half-up bump and
    /// clamped to the rails. Ties are possible: a product sitting exactly
    /// halfway between two grid points rounds up, toward +infinity.
    pub const fn mul(self, o: Wq) -> Wq {
        let p = mul_w128_signed(self.0, o.0);
        let q = shr256_rnd(p, 64);
        // shr256_rnd saturates defensively on fit failure; the wrap corner
        // (product exactly at the rails after rounding) resolves the same
        // way Fix::mul does
        Wq(q)
    }

    /// Saturating division, rounded with the house rule (round-half-up
    /// toward +infinity): the quotient `self * 2^64 / other` is computed
    /// on the exact 256-bit dividend by a 192-step restoring divider and
    /// narrowed with one half-up bump — a magnitude tie rounds up for
    /// positive quotients and down for negative ones, toward +infinity.
    /// Division by zero saturates instead of failing: a positive numerator
    /// clamps to [`Wq::MAX`], a negative one to [`Wq::MIN`] (the +-infinity
    /// analogue), and `0 / 0` maps to [`Wq::ZERO`] exactly like NaN in
    /// [`Fix::from_f64`]. Quotients beyond the rails clamp too.
    pub const fn div(self, o: Wq) -> Wq {
        let zero = self.0.0 == 0 && self.0.1 == 0;
        let ozero = o.0.0 == 0 && o.0.1 == 0;
        if ozero {
            if zero {
                return Wq::ZERO;
            }
            // x / 0 rails by the numerator sign
            return if self.0.0 < 0 { Wq::MIN } else { Wq::MAX };
        }
        if zero {
            return Wq::ZERO;
        }
        let (n_hi, n_lo, nneg) = w128_mag(self.0);
        let (d_hi, d_lo, dneg) = w128_mag(o.0);
        let neg = nneg != dneg;
        let d: [u32; 4] = [
            d_lo as u32,
            (d_lo >> 32) as u32,
            d_hi as u32,
            (d_hi >> 32) as u32,
        ];
        // restoring division over the exact dividend N = n * 2^64
        // (192 bits: n_lo occupies 64..127, n_hi 128..191, 0..63 zero).
        // Both registers shift in on every one of the 192 iterations: the
        // remainder ends as the exact N mod d (the tie test needs it), and
        // the quotient register collects each produced bit at weight
        // 2^bitpos — which IS the quotient N/d, since the dividend's
        // 2^64 alignment carries the scale (N/d = n*2^64/d, bit for bit).
        let mut r = [0u32; 4];
        let mut q = [0u32; 8];
        let mut i = 0u32;
        while i < 192 {
            let bitpos = 191 - i;
            let bit = if bitpos >= 128 {
                (n_hi >> (bitpos - 128)) & 1
            } else if bitpos >= 64 {
                (n_lo >> (bitpos - 64)) & 1
            } else {
                0
            };
            r = mag4_shl1_or(r, bit as u32);
            if mag4_ge(r, d) {
                r = mag4_sub(r, d);
                q = mag8_shl1_or(q, 1);
            } else {
                q = mag8_shl1_or(q, 0);
            }
            i += 1;
        }
        // the quotient magnitude must fit 128 bits (|a/b| < 2^63 keeps it
        // under 2^127); anything wider is a rail corner
        if q[4] != 0 || q[5] != 0 || q[6] != 0 || q[7] != 0 {
            return if neg { Wq::MIN } else { Wq::MAX };
        }
        // house tie fold, spelled on halves so the remainder never
        // overflows: 2*rem >= d <=> rem >= (d+1)>>1 (ceil half) and
        // 2*rem > d <=> rem >= (d>>1) + 1 (strictly above the floor half).
        // d >> 1 shifts d_hi's bit 0 INTO half_lo's bit 63 (the old code
        // carried d_lo's bit 0 into half_hi instead — backwards — which
        // garbled the threshold for every divisor >= 2^64 with an odd
        // high word and silenced the bump on those divisions)
        let half_hi = d_hi >> 1;
        let half_lo = (d_lo >> 1) | ((d_hi & 1) << 63); // d >> 1
        let bump = if neg {
            let (lo1, ov) = half_lo.overflowing_add(1);
            let hi1 = half_hi.wrapping_add(ov as u64);
            // little-endian limbs, matching d's construction: limbs 0,1
            // carry lo1, limbs 2,3 carry hi1 (the old order here was
            // reversed, which for r < 2^96 made the top comparison limb
            // nonzero and silenced the bump on every division)
            mag4_ge(r, [lo1 as u32, (lo1 >> 32) as u32, hi1 as u32, (hi1 >> 32) as u32])
        } else {
            let (lo_c, c1) = half_lo.overflowing_add(d_lo & 1);
            let hi_c = half_hi.wrapping_add(c1 as u64); // (d + 1) >> 1
            mag4_ge(r, [
                lo_c as u32,
                (lo_c >> 32) as u32,
                hi_c as u32,
                (hi_c >> 32) as u32,
            ])
        };
        // limbs are little-endian: lo = limbs 0,1; hi = limbs 2,3
        let mut qhi = ((q[3] as u64) << 32) | q[2] as u64;
        let mut qlo = ((q[1] as u64) << 32) | q[0] as u64;
        if bump {
            let (lo, ovf) = qlo.overflowing_add(1);
            qlo = lo;
            qhi = qhi.wrapping_add(ovf as u64);
        }
        // magnitude must stay under 2^127 (hi <= 2^63 - 1); wider saturates
        if qhi >= (1u64 << 63) {
            return if neg { Wq::MIN } else { Wq::MAX };
        }
        Wq(w128_from_mag(qhi, qlo, neg))
    }

    /// Fused multiply-accumulate: `self * o + c` with the exact 256-bit
    /// product and the exact addend accumulated in the 256-bit register and
    /// one single round-half-up narrowing at the Q63.64 grid, saturating at
    /// the wide rails. The same single-rounding contract as [`Fix::fma`]
    /// at wide scale: bit-identical to `self.mul(o).add(c)` wherever the
    /// split form never clamps (the addend is an integer number of wide
    /// grid steps, so the two roundings compose exactly), correctly rounded
    /// wherever the true sum fits the type — the exact sum
    /// `a_raw * b_raw + c_raw * 2^64` is bounded by `2^254 + 2^191 < 2^255`,
    /// so nothing is rounded before the one half-up narrowing.
    ///
    /// ```
    /// use swmath::Wq;
    /// // 1.5 * 2.0 + 0.25 == 3.25, exact at the wide grid
    /// let x = Wq::from_f64(1.5).fma(Wq::from_f64(2.0), Wq::from_f64(0.25));
    /// assert_eq!(x, Wq::from_f64(3.25));
    /// // the product rails but the true sum fits — the fused form wins:
    /// let y = Wq::MAX.fma(Wq::from_f64(1.5), Wq::MIN);
    /// assert_eq!((y.hi(), y.lo()), ((1i64 << 62) - 1, u64::MAX)); // 2^62 - 2^-64
    /// assert_eq!(
    ///     Wq::MAX.mul(Wq::from_f64(1.5)).add(Wq::MIN),
    ///     Wq::from_bits(-1, u64::MAX) // the split form: -2^-64
    /// );
    /// ```
    pub const fn fma(self, o: Wq, c: Wq) -> Wq {
        // exact 256-bit product at scale 2^128, exact addend c_raw * 2^64
        // at the same scale (|c_raw| < 2^127, the sign-extended shift never
        // truncates), exact sum bounded by 2^254 + 2^191 < 2^255
        let p = mul_w128_signed(self.0, o.0);
        let s = u256_add(p, w256_shl64(c.0));
        // one round-half-up narrowing of the exact sum; shr256_rnd's fit
        // check saturates defensively toward the sign, which here is the
        // documented rail fold (a rounded sum of exactly -2^127 is the
        // representable MIN and takes the fit path)
        Wq(shr256_rnd(s, 64))
    }
}

impl Wq {
    /// Square root of `x`; correctly rounded for every non-negative input:
    /// the result is the nearest representable `Wq` to the true `sqrt(x)`
    /// (max error < 0.5 ulp; a rounding tie is impossible — a tie would
    /// need `N - root^2 == root + 1/4`, impossible for integers, the same
    /// parity argument as [`crate::sqrt`]), and perfect-square inputs —
    /// dyadic squares like `4.0` — are returned exactly. Negative inputs,
    /// including [`Wq::MIN`], return [`Wq::ZERO`], the limit of `sqrt` at
    /// 0 from above.
    ///
    /// ```
    /// use swmath::{Fix, Wq};
    /// assert_eq!(Wq::ZERO.sqrt(), Wq::ZERO);
    /// assert_eq!(Wq::ONE.sqrt(), Wq::ONE);
    /// assert_eq!(Wq::from_fix(Fix::from_f64(2.25)).sqrt(), Wq::from_fix(Fix::from_f64(1.5)));
    /// assert_eq!(Wq::MIN.sqrt(), Wq::ZERO); // the limit from above
    /// ```
    pub const fn sqrt(self) -> Wq {
        if self.0.0 < 0 || (self.0.0 == 0 && self.0.1 == 0) {
            return Wq::ZERO;
        }
        let (hi, lo, _) = w128_mag(self.0);
        // radicand N = raw * 2^64 = (hi, lo, 0) as a 192-bit integer:
        // root < 2^96, rem <= 2 * root; bump iff rem > root
        let (chi, clo, rhi, rlo) = isqrt_w192(hi, lo, 0);
        let gt = rhi > chi || (rhi == chi && rlo > clo);
        let (chi, clo) = if gt {
            let (lo2, ovf) = clo.overflowing_add(1);
            (chi.wrapping_add(ovf as u64), lo2)
        } else {
            (chi, clo)
        };
        // root < 2^96 fits the raw with hi = root >> 64 (<= 2^32)
        Wq(Wide(chi as i64, clo))
    }
}

impl PartialEq for Wq {
    fn eq(&self, o: &Wq) -> bool {
        self.0.0 == o.0.0 && self.0.1 == o.0.1
    }
}

impl Eq for Wq {}

impl PartialOrd for Wq {
    fn partial_cmp(&self, o: &Wq) -> Option<core::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Wq {
    fn cmp(&self, o: &Wq) -> core::cmp::Ordering {
        // two's complement order = lexicographic (hi: i64, lo: u64)
        (self.0.0, self.0.1).cmp(&(o.0.0, o.0.1))
    }
}

impl core::ops::Neg for Wq {
    type Output = Wq;

    fn neg(self) -> Wq {
        Wq::neg(self)
    }
}

/// The from-float narrowing into a 128-bit raw: round-half-even at the
/// Q63.64 grid, saturating, mirrors `fix::round_shift_i64` +32 bits.
const fn round_shift_w128(mant: u64, sh: i32, neg: bool) -> Wq {
    if sh >= 0 {
        // overflow iff mant * 2^sh >= 2^127 <=> mant >= 2^(127 - sh)
        // (mant <= 2^53, so only sh >= 64 with a wide-enough mant can hit)
        let over = if sh > 127 {
            true
        } else if sh >= 64 {
            mant >= (1u64 << (127 - sh))
        } else {
            false
        };
        if over {
            return if neg { Wq::MIN } else { Wq::MAX };
        }
        // fits: the raw is mant * 2^sh, below 2^127
        let (hi, lo) = if sh == 0 {
            (0u64, mant)
        } else if sh < 64 {
            (mant >> (64 - sh), mant << sh)
        } else {
            (mant << (sh - 64), 0u64)
        };
        return Wq(w128_from_mag(hi, lo, neg));
    }
    let k = (-(sh as i64)) as u32;
    // mant < 2^54: k >= 54 means the value is below half a raw step
    if k >= 54 {
        return Wq::ZERO;
    }
    let q0 = mant >> k;
    let rem = mant & ((1u64 << k) - 1);
    let half = 1u64 << (k - 1);
    let q0 = if rem > half || (rem == half && (q0 & 1) == 1) {
        q0 + 1
    } else {
        q0
    };
    Wq(w128_from_mag(0, q0, neg))
}


#[cfg(test)]
mod tests {
    use super::Wq;
    use crate::fix::Fix;

    #[test]
    fn wq_fix_round_trip() {
        // Fix -> Wq is the exact shift raw << 32
        let f = Fix::from_raw(429496730); // 0.1 on the Q31.32 grid
        let w = Wq::from_fix(f);
        assert_eq!(w.hi(), 0);
        assert_eq!(w.lo(), 1844674409088942080);
        assert_eq!(w.to_fix(), f);
        // negative side: two's complement halves
        let fneg = Fix::from_raw(-429496730);
        let wneg = Wq::from_fix(fneg);
        assert_eq!(wneg.hi(), -1);
        assert_eq!(wneg.lo(), 16602069664620609536);
        assert_eq!(wneg.to_fix(), fneg);
        // MIN survives (the raw << 32 never saturates)
        assert_eq!(Wq::from_fix(Fix::MIN).to_fix(), Fix::MIN);
        assert_eq!(Wq::from_fix(Fix::MAX).to_fix(), Fix::MAX);
        // the half-grid rounding: raw 2^63 -> 2^31
        assert_eq!(Wq::from_bits(0, 1u64 << 63).to_fix().raw(), 1i64 << 31);
        // MAX corner wraps in the add and resolves to the rail
        assert_eq!(Wq::MAX.to_fix(), Fix::MAX);
    }

    #[test]
    fn wq_from_f64_f32() {
        // 0.1's f64 mantissa times 2^9 is an integer: the conversion is
        // exact, no rounding at all
        let a = Wq::from_f64(0.1);
        assert_eq!(a.hi(), 0);
        assert_eq!(a.lo(), 1844674407370955264);
        // dyadic values are exact
        assert_eq!(Wq::from_f64(1.5), Wq::from_bits(1, 1u64 << 63));
        assert_eq!(Wq::from_f64(-0.5), Wq::from_bits(-1, 1u64 << 63));
        assert_eq!(Wq::from_f64(2.0), Wq::from_bits(2, 0));
        // sub-raw values round to zero, half-even at the boundary
        assert_eq!(Wq::from_f64(1e-30), Wq::ZERO);
        assert_eq!(Wq::from_f64(f64::NAN), Wq::ZERO);
        assert_eq!(Wq::from_f64(f64::NEG_INFINITY), Wq::MIN);
        assert_eq!(Wq::from_f64(f64::INFINITY), Wq::MAX);
        assert_eq!(Wq::from_f64(1e300), Wq::MAX); // saturates
        assert_eq!(Wq::from_f32(1.5f32), Wq::from_bits(1, 1u64 << 63));
        assert_eq!(Wq::from_f32(f32::NAN), Wq::ZERO);
        // round trip through the 53-bit significand
        assert_eq!(Wq::from_f64(1.0).to_f64(), 1.0);
        assert_eq!(Wq::from_f64(0.25).to_f64(), 0.25);
        assert_eq!(Wq::MAX.to_f64(), 9223372036854775808.0); // 2^63: f64 rounds up
        assert_eq!(Wq::MIN.to_f64(), -9223372036854775808.0);
    }

    #[test]
    fn wq_add_sub_neg_rails() {
        assert_eq!(Wq::ONE.add(Wq::ONE), Wq::from_bits(2, 0));
        assert_eq!(Wq::ONE.sub(Wq::ONE), Wq::ZERO);
        // the rails, not wrap
        assert_eq!(Wq::MAX.add(Wq::ONE), Wq::MAX);
        assert_eq!(Wq::MIN.sub(Wq::ONE), Wq::MIN);
        assert_eq!(Wq::MAX.add(Wq::MAX), Wq::MAX);
        assert_eq!(Wq::MIN.add(Wq::MIN), Wq::MIN);
        // saturating negate keeps a - b == a + (-b) for every pair
        assert_eq!(-Wq::MIN, Wq::MAX);
        assert_eq!(Wq::ONE.neg(), Wq::from_bits(-1, 0));
        assert_eq!(Wq::from_f64(-0.5), Wq::from_f64(0.5).neg());
        let a = Wq::from_f64(1.25);
        let b = Wq::from_f64(-0.75);
        assert_eq!(a.sub(b), a.add(b.neg()));
        assert_eq!(a.sub(b), Wq::from_f64(2.0));
    }

    #[test]
    fn wq_mul_golden() {
        // dyadic products are exact
        let w15 = Wq::from_fix(Fix::from_f64(1.5));
        let w2 = Wq::from_fix(Fix::from_f64(2.0));
        assert_eq!(w15.mul(w2), Wq::from_fix(Fix::from_i32(3)));
        assert_eq!(Wq::ONE.mul(Wq::ONE), Wq::ONE);
        assert_eq!(w15.mul(w15), Wq::from_f64(2.25));
        // half-grid ties round up (toward +infinity); see the raw tie below
        // raw 3 * raw 0.5 = raw 1.5, exactly halfway: half-up rounds to 2
        assert_eq!(
            Wq::from_bits(0, 3).mul(Wq::from_bits(0, 1u64 << 63)),
            Wq::from_bits(0, 2)
        );
        // rails: (2^63)^2 leaves the type
        assert_eq!(Wq::MAX.mul(Wq::MAX), Wq::MAX);
        assert_eq!(Wq::MIN.mul(Wq::from_f64(2.0)), Wq::MIN);
        // sign handling through MIN's magnitude corner
        assert_eq!(Wq::MIN.mul(Wq::MIN), Wq::MAX); // 2^126 saturates
    }

    #[test]
    fn wq_div_golden() {
        let two = Wq::from_bits(2, 0);
        assert_eq!(Wq::ONE.div(two), Wq::from_bits(0, 1u64 << 63)); // 0.5
        assert_eq!(Wq::MIN.div(Wq::MIN), Wq::ONE); // -2^63 / -2^63 = 1
        assert_eq!(Wq::MIN.div(Wq::MIN.neg()), -Wq::ONE); // MIN.neg() saturates to MAX: -2^63 / MAX = -1
        // exact half-grid tie rounds up for positive, down in magnitude
        // for negative: raw 3 / raw 2^65 = 1.5, exactly halfway
        let two = Wq::from_bits(2, 0); // raw 2^65
        assert_eq!(Wq::from_bits(0, 3).div(two), Wq::from_bits(0, 2)); // 1.5 -> 2
        assert_eq!(Wq::from_bits(0, 3).neg().div(two), Wq::from_bits(-1, u64::MAX)); // -1.5 raw -> -1 raw
        // x / 0 rails; 0 / 0 is zero
        assert_eq!(Wq::ONE.div(Wq::ZERO), Wq::MAX);
        assert_eq!(Wq::ONE.neg().div(Wq::ZERO), Wq::MIN);
        assert_eq!(Wq::ZERO.div(Wq::ZERO), Wq::ZERO);
        // MIN / -1 style rail corners
        assert_eq!(Wq::MIN.div(Wq::from_bits(-1, 0)), Wq::MAX);
    }

    #[test]
    fn wq_sqrt_golden() {
        assert_eq!(Wq::ZERO.sqrt(), Wq::ZERO);
        assert_eq!(Wq::ONE.sqrt(), Wq::ONE);
        assert_eq!(Wq::from_f64(2.25).sqrt(), Wq::from_f64(1.5)); // dyadic exact
        assert_eq!(Wq::from_f64(4.0).sqrt(), Wq::from_f64(2.0));
        assert_eq!(Wq::MIN.sqrt(), Wq::ZERO);
        assert_eq!(Wq::ONE.neg().sqrt(), Wq::ZERO);
        // sqrt(2): the radicand is 2^129, root = 2^64 * sqrt(2) = 2.6087e19
        // with a half-ulp remainder below the bump threshold
        let two = Wq::from_fix(Fix::from_f64(2.0));
        let r = two.sqrt();
        assert_eq!(r.hi(), 1);
        assert_eq!(r.lo(), 7640891576956012809);
        // the result squares back to within one wide ulp of 2.0
        let sq = r.mul(r);
        let d = sq.sub(Wq::from_f64(2.0));
        assert!(d < Wq::from_f64(1e-18) && Wq::from_f64(-1e-18) < d);
    }

    #[test]
    fn wq_ordering() {
        assert!(Wq::MIN < Wq::ZERO);
        assert!(Wq::ZERO < Wq::ONE);
        assert!(Wq::ONE < Wq::MAX);
        assert!(Wq::from_f64(-0.5) < Wq::ZERO);
        assert!(Wq::MAX > Wq::from_f64(1e18));
        assert_eq!(Wq::ONE, Wq::from_fix(Fix::ONE));
        // the -1/0 boundary orders correctly (two's complement halves)
        assert!(Wq::from_bits(-1, u64::MAX) < Wq::ZERO);
        assert!(Wq::from_bits(-1, 0) < Wq::from_bits(-1, 1));
    }
}

#[cfg(test)]
mod wide_helper_tests {
    use super::{divmod_mag256, mul_mag_limbs, mul_w128_signed, u256_add, u256_ge, u256_shl1_or, Wq};

    /// Deterministic LCG so the identities are exercised on a fixed
    /// vector set (the crate's no-float, no-unstable-iteration style).
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    fn u64_limbs(v: u64) -> [u32; 4] {
        [v as u32, (v >> 32) as u32, 0, 0]
    }

    // the test anchors stay far below 2^128, so four limbs suffice
    fn limbs_val8(l: [u32; 8]) -> u128 {
        (l[0] as u128)
            | (l[1] as u128) << 32
            | (l[2] as u128) << 64
            | (l[3] as u128) << 96
    }

    #[test]
    fn shl1_and_ge() {
        // 1 << 1 stays in limb 0; an injected bit lands in limb 0's bit 0
        let one = [1u32, 0, 0, 0, 0, 0, 0, 0];
        let s = u256_shl1_or(one, 0);
        assert_eq!(s[0], 2);
        assert_eq!(s[1], 0);
        let s2 = u256_shl1_or(one, 1);
        assert_eq!(s2[0], 3);
        // a full low limb shifts its top bit into the next limb
        let low = [0xFFFF_FFFFu32, 0xFFFF_FFFF, 0, 0, 0, 0, 0, 0];
        let sh = u256_shl1_or(low, 0);
        assert_eq!(sh[0], 0xFFFF_FFFE);
        assert_eq!(sh[1], 0xFFFF_FFFF);
        assert_eq!(sh[2], 1);
        let sh2 = u256_shl1_or(low, 1);
        assert_eq!(sh2[0], 0xFFFF_FFFF);
        // ordering reads limb-wise from the top
        let a = [0, 0, 0, 0, 0, 0, 1, 0];
        let b = [0xFFFF_FFFFu32, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0, 0, 0, 0];
        assert!(u256_ge(a, b));
        assert!(!u256_ge(b, a));
        assert!(u256_ge(a, a));
    }

    #[test]
    fn mul_mag_limbs_agrees_with_signed_multiply() {
        // magnitudes of 128-bit operands: the 8x4 limb product must equal
        // |a * b|, with the top four limbs zero
        let mut g = Lcg(0x11);
        for _ in 0..500 {
            let a = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let b = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let (ah, al, aneg) = super::w128_mag(a.raw128());
            let (bh, bl, bneg) = super::w128_mag(b.raw128());
            // keep both magnitudes inside 64 bits so the expected value
            // fits the u128 checker
            if ah != 0 || bh != 0 {
                continue;
            }
            let r = mul_mag_limbs(
                [al as u32, (al >> 32) as u32, 0, 0, 0, 0, 0, 0],
                u64_limbs(bl),
            );
            let p = mul_w128_signed(a.raw128(), b.raw128());
            let pv = (p[0] as u128)
                | (p[1] as u128) << 32
                | (p[2] as u128) << 64
                | (p[3] as u128) << 96;
            let mag = if aneg == bneg {
                pv
            } else {
                (!pv).wrapping_add(1)
            };
            let rv = (r[0] as u128)
                | (r[1] as u128) << 32
                | (r[2] as u128) << 64
                | (r[3] as u128) << 96;
            assert_eq!(rv, mag, "magnitude of {al} x {bl}");
            let mut k = 4;
            while k < 12 {
                assert_eq!(r[k], 0, "top limb {k} of {al} x {bl}");
                k += 1;
            }
        }
    }

    #[test]
    fn divmod_identity_and_anchors() {
        use crate::trig::Wide;
        // num = q * den + r with r < den, on the map_range shape
        // (num <= 2^128, den < 2^64); the product q * den is checked
        // against the limb multiplier
        let mut g = Lcg(0x22);
        for _ in 0..500 {
            let a = g.next_u64() | 1;
            let b = g.next_u64() | 1;
            let d = (g.next_u64() >> 1) | 1; // nonzero divisor
            let num = mul_w128_signed(Wide(0, a), Wide(0, b));
            let den = [
                d as u32,
                (d >> 32) as u32,
                0,
                0,
                0,
                0,
                0,
                0,
            ];
            let (q, r) = divmod_mag256(num, den);
            // the remainder is strictly below the divisor
            assert!(!u256_ge(r, den), "remainder >= divisor for a={a} b={b} d={d}");
            // q fits four limbs on this shape (q <= num <= 2^128)
            let mut k = 4;
            while k < 8 {
                assert_eq!(q[k], 0, "quotient limb {k} set for a={a} b={b} d={d}");
                k += 1;
            }
            // num == q * den + r
            let prod = mul_mag_limbs(den, [q[0], q[1], q[2], q[3]]);
            let mut p8 = [0u32; 8];
            let mut i = 0;
            while i < 8 {
                p8[i] = prod[i];
                i += 1;
            }
            let mut i = 8;
            while i < 12 {
                assert_eq!(prod[i], 0, "product overflow limb {i}");
                i += 1;
            }
            let total = u256_add(p8, r);
            assert_eq!(total, num, "identity broken for a={a} b={b} d={d}");
        }
        // hand anchors
        let (q, r) = divmod_mag256([7, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(limbs_val8(q), 3);
        assert_eq!(limbs_val8(r), 1);
        let (q, r) = divmod_mag256([0; 8], [5, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(limbs_val8(q), 0);
        assert_eq!(limbs_val8(r), 0);
        // the extreme: (2^64 - 1)^2 by one
        let num = mul_w128_signed(Wide(0, u64::MAX), Wide(0, u64::MAX));
        let (q, r) = divmod_mag256(num, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(q, num);
        assert_eq!(limbs_val8(r), 0);
        // a divisor with its high limb set exercises the compare path
        let (q, r) = divmod_mag256([1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(limbs_val8(q), 0);
        assert_eq!(limbs_val8(r), 1);
    }
}

#[cfg(test)]
mod fma_tests {
    use super::Wq;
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

    /// A tamed Wq operand with |raw| < 2^62 (so the exact product stays
    /// under 2^124 and the exact sum under 2^127 — the i128 oracle range).
    fn tamed(g: &mut Lcg) -> Wq {
        let r = (g.next_u64() >> 2) as i64;
        if r >= 0 {
            Wq::from_bits(0, r as u64)
        } else {
            Wq::from_bits(-1, (r as u128) as u64)
        }
    }

    /// Assembles the i128 value of a result whose magnitude fits (hi is
    /// the sign limb -1/0 for these bounded results).
    fn bits128(w: Wq) -> i128 {
        ((w.hi() as i128) << 64) + (w.lo() as i128)
    }

    /// Independent reference (test-only) for the tamed band: the exact
    /// sum fits i128, the shift floors (round-half-up toward +infinity).
    fn ref_fma128(a: Wq, b: Wq, c: Wq) -> i128 {
        let s = bits128(a) * bits128(b) + (bits128(c) << 64);
        (s + (1i128 << 63)) >> 64
    }

    #[test]
    fn wq_fma_exact_and_ties() {
        // dyadic sums are exact at the wide grid
        assert_eq!(
            Wq::from_f64(1.5).fma(Wq::from_f64(2.0), Wq::from_f64(0.25)),
            Wq::from_f64(3.25)
        );
        assert_eq!(
            Wq::from_f64(-0.75).fma(Wq::from_f64(4.0), Wq::from_f64(-2.0)),
            Wq::from_f64(-5.0)
        );
        // a * a - a is exact for small integers
        for k in -10i64..=10 {
            let x = Wq::from_fix(Fix::from_i32(k as i32));
            assert_eq!(x.fma(x, x.neg()), Wq::from_fix(Fix::from_i32((k * (k - 1)) as i32)));
        }
        // wide half-grid ties round up (toward +infinity): every odd low
        // word times raw 2^63 sits exactly halfway between wide grid
        // points, and RAW-integer addends preserve the rule (these stay
        // inside the i128 oracle band)
        let mut g = Lcg::new(0x64);
        for _ in 0..200 {
            let a = Wq::from_bits(0, (g.next_u64() | 1) & ((1u64 << 32) - 1));
            for c in [
                Wq::from_bits(0, 2),
                Wq::from_bits(0, 1),
                Wq::ZERO,
                Wq::from_bits(-1, u64::MAX),
                Wq::from_bits(-1, u64::MAX - 1),
            ] {
                let want = ref_fma128(a, Wq::from_bits(0, 1u64 << 63), c);
                assert_eq!(
                    bits128(a.fma(Wq::from_bits(0, 1u64 << 63), c)),
                    want,
                    "tie: a = {a:?}, c = {c:?}"
                );
            }
        }
        // the canonical wide tie: 3 raws * 0.5 - 2.0 == -0.5 raw, up to 0
        assert_eq!(
            Wq::from_bits(0, 3).fma(Wq::from_bits(0, 1u64 << 63), Wq::from_bits(-2, 0)),
            Wq::from_bits(-2, 2)
        );
    }

    #[test]
    fn wq_fma_matches_reference_tamed() {
        // tamed operands keep the exact sum inside the i128 oracle
        let mut g = Lcg::new(0x65);
        for _ in 0..4000 {
            let (a, b, c) = (tamed(&mut g), tamed(&mut g), tamed(&mut g));
            assert_eq!(
                bits128(a.fma(b, c)),
                ref_fma128(a, b, c),
                "a = {a:?}, b = {b:?}, c = {c:?}"
            );
            // the equivalence theorem holds unconditionally in this band
            // (neither the product nor the sum can leave the type)
            assert_eq!(a.fma(b, c), a.mul(b).add(c), "a = {a:?}, b = {b:?}, c = {c:?}");
        }
    }

    #[test]
    fn wq_fma_rail_anchors() {
        // the documented anchors: the product saturates but the fused sum
        // is the true value; the split form returns the railed product
        let y = Wq::MAX.fma(Wq::from_f64(1.5), Wq::MIN);
        assert_eq!((y.hi(), y.lo()), ((1i64 << 62) - 1, u64::MAX));
        assert_eq!(
            Wq::MAX.mul(Wq::from_f64(1.5)).add(Wq::MIN),
            Wq::from_bits(-1, u64::MAX)
        );
        // MIN survives intact (the negation corner of mul_w128_signed)
        assert_eq!(Wq::MIN.fma(Wq::ONE, Wq::ZERO), Wq::MIN);
        // MIN * ONE + ONE == -2^63 + 1, exactly on the wide grid
        assert_eq!(Wq::MIN.fma(Wq::ONE, Wq::ONE).hi(), i64::MIN + 1);
        assert_eq!(Wq::MIN.fma(Wq::ONE, Wq::ONE).lo(), 0);
        // MIN * MIN = 2^126 rails even with the MAX addend pulling back
        assert_eq!(Wq::MIN.fma(Wq::MIN, Wq::MAX), Wq::MAX);
        assert_eq!(Wq::MAX.fma(Wq::MAX, Wq::MIN), Wq::MAX);
        assert_eq!(Wq::MAX.fma(Wq::MAX, Wq::ZERO), Wq::MAX);
        assert_eq!(Wq::MIN.fma(Wq::from_f64(2.0), Wq::MAX), Wq::MIN);
        // identity family
        assert_eq!(Wq::ZERO.fma(Wq::MAX, Wq::MAX), Wq::MAX);
        assert_eq!(Wq::MAX.fma(Wq::ZERO, Wq::ZERO), Wq::ZERO);
        assert_eq!(Wq::ONE.fma(Wq::ONE, Wq::ZERO), Wq::ONE);
    }

    #[test]
    fn wq_fma_usable_in_const_contexts() {
        const FUSED: Wq = Wq::from_fix(Fix::from_i32(3))
            .fma(Wq::from_fix(Fix::from_i32(2)), Wq::ONE);
        assert_eq!(FUSED, Wq::from_fix(Fix::from_i32(7)));
    }

    /// One generated vector: the raw halves of a, b, c and the expected
    /// result (the 8-tuple keeps the generator's table flat; the alias
    /// exists for clippy's type-complexity lint).
    type WqFmaVector = (i64, u64, i64, u64, i64, u64, i64, u64);
    // ==== fma Wq golden section (generated by codegen/gen_fma.py) -- DO NOT EDIT ====
static FMA_WQ_GOLDEN: &[WqFmaVector] = &[
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 0, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 1, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, -1, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 0, 1, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 0, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 1, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -1, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 0, 1, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, 1, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 1, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 1, 0, -1, 0, 9223372036854775806, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 1, 0, -9223372036854775808, 0, -1, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 1, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (9223372036854775807, 18446744073709551615, 1, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, -1, 0, 0, 0, -9223372036854775808, 1),
    (9223372036854775807, 18446744073709551615, -1, 0, 1, 0, -9223372036854775807, 1),
    (9223372036854775807, 18446744073709551615, -1, 0, -1, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -1, 0, 9223372036854775807, 18446744073709551615, 0, 0),
    (9223372036854775807, 18446744073709551615, -1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -1, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -1, 0, 0, 1, -9223372036854775808, 2),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, 0, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, 1, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, -1, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -4611686018427387904, 0, 0, 1, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, 0, 1, 0, 0, 0, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, 0, 1, 1, 0, 1, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, 0, 1, -1, 0, -1, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 0, 1, -9223372036854775808, 0, -9223372036854775808, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, 0, 1, -1, 18446744073709551615, 0, 9223372036854775807),
    (9223372036854775807, 18446744073709551615, 0, 1, 0, 1, 0, 9223372036854775809),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 0, 0, -1, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 1, 0, 0, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -1, 0, -2, 9223372036854775808),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615, -1, 9223372036854775807),
    (9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 0, 1, -1, 9223372036854775809),
    (9223372036854775807, 18446744073709551615, 0, 0, 0, 0, 0, 0),
    (9223372036854775807, 18446744073709551615, 0, 0, 1, 0, 1, 0),
    (9223372036854775807, 18446744073709551615, 0, 0, -1, 0, -1, 0),
    (9223372036854775807, 18446744073709551615, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 0, 0, 0, 1, 0, 1),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 0, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 1, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -1, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 0, 1, -9223372036854775808, 0),
    (-9223372036854775808, 0, -9223372036854775808, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -9223372036854775808, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, 1, 0, 0, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 1, 0, 1, 0, -9223372036854775807, 0),
    (-9223372036854775808, 0, 1, 0, -1, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 1, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615),
    (-9223372036854775808, 0, 1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 1, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 1, 0, 0, 1, -9223372036854775808, 1),
    (-9223372036854775808, 0, -1, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -1, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -1, 0, -1, 0, 9223372036854775807, 0),
    (-9223372036854775808, 0, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -1, 0, -9223372036854775808, 0, 0, 0),
    (-9223372036854775808, 0, -1, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -1, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, 4611686018427387904, 0, 0, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, 1, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, -1, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 4611686018427387904, 0, 0, 1, -9223372036854775808, 0),
    (-9223372036854775808, 0, -4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, 0, 1, 0, 0, -1, 9223372036854775808),
    (-9223372036854775808, 0, 0, 1, 1, 0, 0, 9223372036854775808),
    (-9223372036854775808, 0, 0, 1, -1, 0, -2, 9223372036854775808),
    (-9223372036854775808, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 0, 1, -1, 18446744073709551615, -1, 9223372036854775807),
    (-9223372036854775808, 0, 0, 1, 0, 1, -1, 9223372036854775809),
    (-9223372036854775808, 0, -1, 18446744073709551615, 0, 0, 0, 9223372036854775808),
    (-9223372036854775808, 0, -1, 18446744073709551615, 1, 0, 1, 9223372036854775808),
    (-9223372036854775808, 0, -1, 18446744073709551615, -1, 0, -1, 9223372036854775808),
    (-9223372036854775808, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 9223372036854775808),
    (-9223372036854775808, 0, -1, 18446744073709551615, -1, 18446744073709551615, 0, 9223372036854775807),
    (-9223372036854775808, 0, -1, 18446744073709551615, 0, 1, 0, 9223372036854775809),
    (-9223372036854775808, 0, 0, 0, 0, 0, 0, 0),
    (-9223372036854775808, 0, 0, 0, 1, 0, 1, 0),
    (-9223372036854775808, 0, 0, 0, -1, 0, -1, 0),
    (-9223372036854775808, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-9223372036854775808, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-9223372036854775808, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (-9223372036854775808, 0, 0, 0, 0, 1, 0, 1),
    (1, 0, 9223372036854775807, 18446744073709551615, 0, 0, 9223372036854775807, 18446744073709551615),
    (1, 0, 9223372036854775807, 18446744073709551615, 1, 0, 9223372036854775807, 18446744073709551615),
    (1, 0, 9223372036854775807, 18446744073709551615, -1, 0, 9223372036854775806, 18446744073709551615),
    (1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (1, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -1, 18446744073709551615),
    (1, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (1, 0, 9223372036854775807, 18446744073709551615, 0, 1, 9223372036854775807, 18446744073709551615),
    (1, 0, -9223372036854775808, 0, 0, 0, -9223372036854775808, 0),
    (1, 0, -9223372036854775808, 0, 1, 0, -9223372036854775807, 0),
    (1, 0, -9223372036854775808, 0, -1, 0, -9223372036854775808, 0),
    (1, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615),
    (1, 0, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (1, 0, -9223372036854775808, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (1, 0, -9223372036854775808, 0, 0, 1, -9223372036854775808, 1),
    (1, 0, 1, 0, 0, 0, 1, 0),
    (1, 0, 1, 0, 1, 0, 2, 0),
    (1, 0, 1, 0, -1, 0, 0, 0),
    (1, 0, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (1, 0, 1, 0, -9223372036854775808, 0, -9223372036854775807, 0),
    (1, 0, 1, 0, -1, 18446744073709551615, 0, 18446744073709551615),
    (1, 0, 1, 0, 0, 1, 1, 1),
    (1, 0, -1, 0, 0, 0, -1, 0),
    (1, 0, -1, 0, 1, 0, 0, 0),
    (1, 0, -1, 0, -1, 0, -2, 0),
    (1, 0, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775806, 18446744073709551615),
    (1, 0, -1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (1, 0, -1, 0, -1, 18446744073709551615, -2, 18446744073709551615),
    (1, 0, -1, 0, 0, 1, -1, 1),
    (1, 0, 4611686018427387904, 0, 0, 0, 4611686018427387904, 0),
    (1, 0, 4611686018427387904, 0, 1, 0, 4611686018427387905, 0),
    (1, 0, 4611686018427387904, 0, -1, 0, 4611686018427387903, 0),
    (1, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (1, 0, 4611686018427387904, 0, -9223372036854775808, 0, -4611686018427387904, 0),
    (1, 0, 4611686018427387904, 0, -1, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (1, 0, 4611686018427387904, 0, 0, 1, 4611686018427387904, 1),
    (1, 0, -4611686018427387904, 0, 0, 0, -4611686018427387904, 0),
    (1, 0, -4611686018427387904, 0, 1, 0, -4611686018427387903, 0),
    (1, 0, -4611686018427387904, 0, -1, 0, -4611686018427387905, 0),
    (1, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (1, 0, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (1, 0, -4611686018427387904, 0, -1, 18446744073709551615, -4611686018427387905, 18446744073709551615),
    (1, 0, -4611686018427387904, 0, 0, 1, -4611686018427387904, 1),
    (1, 0, 0, 1, 0, 0, 0, 1),
    (1, 0, 0, 1, 1, 0, 1, 1),
    (1, 0, 0, 1, -1, 0, -1, 1),
    (1, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (1, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 1),
    (1, 0, 0, 1, -1, 18446744073709551615, 0, 0),
    (1, 0, 0, 1, 0, 1, 0, 2),
    (1, 0, -1, 18446744073709551615, 0, 0, -1, 18446744073709551615),
    (1, 0, -1, 18446744073709551615, 1, 0, 0, 18446744073709551615),
    (1, 0, -1, 18446744073709551615, -1, 0, -2, 18446744073709551615),
    (1, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (1, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (1, 0, -1, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551614),
    (1, 0, -1, 18446744073709551615, 0, 1, 0, 0),
    (1, 0, 0, 0, 0, 0, 0, 0),
    (1, 0, 0, 0, 1, 0, 1, 0),
    (1, 0, 0, 0, -1, 0, -1, 0),
    (1, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (1, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (1, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (1, 0, 0, 0, 0, 1, 0, 1),
    (-1, 0, 9223372036854775807, 18446744073709551615, 0, 0, -9223372036854775808, 1),
    (-1, 0, 9223372036854775807, 18446744073709551615, 1, 0, -9223372036854775807, 1),
    (-1, 0, 9223372036854775807, 18446744073709551615, -1, 0, -9223372036854775808, 0),
    (-1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 0, 0),
    (-1, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -9223372036854775808, 0),
    (-1, 0, 9223372036854775807, 18446744073709551615, 0, 1, -9223372036854775808, 2),
    (-1, 0, -9223372036854775808, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-1, 0, -9223372036854775808, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-1, 0, -9223372036854775808, 0, -1, 0, 9223372036854775807, 0),
    (-1, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, -9223372036854775808, 0, -9223372036854775808, 0, 0, 0),
    (-1, 0, -9223372036854775808, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, -9223372036854775808, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-1, 0, 1, 0, 0, 0, -1, 0),
    (-1, 0, 1, 0, 1, 0, 0, 0),
    (-1, 0, 1, 0, -1, 0, -2, 0),
    (-1, 0, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775806, 18446744073709551615),
    (-1, 0, 1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 0, 1, 0, -1, 18446744073709551615, -2, 18446744073709551615),
    (-1, 0, 1, 0, 0, 1, -1, 1),
    (-1, 0, -1, 0, 0, 0, 1, 0),
    (-1, 0, -1, 0, 1, 0, 2, 0),
    (-1, 0, -1, 0, -1, 0, 0, 0),
    (-1, 0, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, -1, 0, -9223372036854775808, 0, -9223372036854775807, 0),
    (-1, 0, -1, 0, -1, 18446744073709551615, 0, 18446744073709551615),
    (-1, 0, -1, 0, 0, 1, 1, 1),
    (-1, 0, 4611686018427387904, 0, 0, 0, -4611686018427387904, 0),
    (-1, 0, 4611686018427387904, 0, 1, 0, -4611686018427387903, 0),
    (-1, 0, 4611686018427387904, 0, -1, 0, -4611686018427387905, 0),
    (-1, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (-1, 0, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 0, 4611686018427387904, 0, -1, 18446744073709551615, -4611686018427387905, 18446744073709551615),
    (-1, 0, 4611686018427387904, 0, 0, 1, -4611686018427387904, 1),
    (-1, 0, -4611686018427387904, 0, 0, 0, 4611686018427387904, 0),
    (-1, 0, -4611686018427387904, 0, 1, 0, 4611686018427387905, 0),
    (-1, 0, -4611686018427387904, 0, -1, 0, 4611686018427387903, 0),
    (-1, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, -4611686018427387904, 0, -9223372036854775808, 0, -4611686018427387904, 0),
    (-1, 0, -4611686018427387904, 0, -1, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (-1, 0, -4611686018427387904, 0, 0, 1, 4611686018427387904, 1),
    (-1, 0, 0, 1, 0, 0, -1, 18446744073709551615),
    (-1, 0, 0, 1, 1, 0, 0, 18446744073709551615),
    (-1, 0, 0, 1, -1, 0, -2, 18446744073709551615),
    (-1, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (-1, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 0, 0, 1, -1, 18446744073709551615, -1, 18446744073709551614),
    (-1, 0, 0, 1, 0, 1, 0, 0),
    (-1, 0, -1, 18446744073709551615, 0, 0, 0, 1),
    (-1, 0, -1, 18446744073709551615, 1, 0, 1, 1),
    (-1, 0, -1, 18446744073709551615, -1, 0, -1, 1),
    (-1, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 1),
    (-1, 0, -1, 18446744073709551615, -1, 18446744073709551615, 0, 0),
    (-1, 0, -1, 18446744073709551615, 0, 1, 0, 2),
    (-1, 0, 0, 0, 0, 0, 0, 0),
    (-1, 0, 0, 0, 1, 0, 1, 0),
    (-1, 0, 0, 0, -1, 0, -1, 0),
    (-1, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (-1, 0, 0, 0, 0, 1, 0, 1),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 0, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 1, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -1, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 0, 1, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, -9223372036854775808, 0, 0, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, 1, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, -1, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (4611686018427387904, 0, -9223372036854775808, 0, 0, 1, -9223372036854775808, 0),
    (4611686018427387904, 0, 1, 0, 0, 0, 4611686018427387904, 0),
    (4611686018427387904, 0, 1, 0, 1, 0, 4611686018427387905, 0),
    (4611686018427387904, 0, 1, 0, -1, 0, 4611686018427387903, 0),
    (4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 1, 0, -9223372036854775808, 0, -4611686018427387904, 0),
    (4611686018427387904, 0, 1, 0, -1, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (4611686018427387904, 0, 1, 0, 0, 1, 4611686018427387904, 1),
    (4611686018427387904, 0, -1, 0, 0, 0, -4611686018427387904, 0),
    (4611686018427387904, 0, -1, 0, 1, 0, -4611686018427387903, 0),
    (4611686018427387904, 0, -1, 0, -1, 0, -4611686018427387905, 0),
    (4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (4611686018427387904, 0, -1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -1, 0, -1, 18446744073709551615, -4611686018427387905, 18446744073709551615),
    (4611686018427387904, 0, -1, 0, 0, 1, -4611686018427387904, 1),
    (4611686018427387904, 0, 4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, -4611686018427387904, 0, 0, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, 1, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, -1, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (4611686018427387904, 0, -4611686018427387904, 0, 0, 1, -9223372036854775808, 0),
    (4611686018427387904, 0, 0, 1, 0, 0, 0, 4611686018427387904),
    (4611686018427387904, 0, 0, 1, 1, 0, 1, 4611686018427387904),
    (4611686018427387904, 0, 0, 1, -1, 0, -1, 4611686018427387904),
    (4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 4611686018427387904),
    (4611686018427387904, 0, 0, 1, -1, 18446744073709551615, 0, 4611686018427387903),
    (4611686018427387904, 0, 0, 1, 0, 1, 0, 4611686018427387905),
    (4611686018427387904, 0, -1, 18446744073709551615, 0, 0, -1, 13835058055282163712),
    (4611686018427387904, 0, -1, 18446744073709551615, 1, 0, 0, 13835058055282163712),
    (4611686018427387904, 0, -1, 18446744073709551615, -1, 0, -2, 13835058055282163712),
    (4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 13835058055282163711),
    (4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, -1, 18446744073709551615, -1, 18446744073709551615, -1, 13835058055282163711),
    (4611686018427387904, 0, -1, 18446744073709551615, 0, 1, -1, 13835058055282163713),
    (4611686018427387904, 0, 0, 0, 0, 0, 0, 0),
    (4611686018427387904, 0, 0, 0, 1, 0, 1, 0),
    (4611686018427387904, 0, 0, 0, -1, 0, -1, 0),
    (4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (4611686018427387904, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (4611686018427387904, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (4611686018427387904, 0, 0, 0, 0, 1, 0, 1),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 0, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 1, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -1, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -9223372036854775808, 0),
    (-4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 0, 1, -9223372036854775808, 0),
    (-4611686018427387904, 0, -9223372036854775808, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -9223372036854775808, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, 1, 0, 0, 0, -4611686018427387904, 0),
    (-4611686018427387904, 0, 1, 0, 1, 0, -4611686018427387903, 0),
    (-4611686018427387904, 0, 1, 0, -1, 0, -4611686018427387905, 0),
    (-4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (-4611686018427387904, 0, 1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 1, 0, -1, 18446744073709551615, -4611686018427387905, 18446744073709551615),
    (-4611686018427387904, 0, 1, 0, 0, 1, -4611686018427387904, 1),
    (-4611686018427387904, 0, -1, 0, 0, 0, 4611686018427387904, 0),
    (-4611686018427387904, 0, -1, 0, 1, 0, 4611686018427387905, 0),
    (-4611686018427387904, 0, -1, 0, -1, 0, 4611686018427387903, 0),
    (-4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -1, 0, -9223372036854775808, 0, -4611686018427387904, 0),
    (-4611686018427387904, 0, -1, 0, -1, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (-4611686018427387904, 0, -1, 0, 0, 1, 4611686018427387904, 1),
    (-4611686018427387904, 0, 4611686018427387904, 0, 0, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, 1, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, -1, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0),
    (-4611686018427387904, 0, 4611686018427387904, 0, 0, 1, -9223372036854775808, 0),
    (-4611686018427387904, 0, -4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, 1, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, -1, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, 0, 1, 0, 0, -1, 13835058055282163712),
    (-4611686018427387904, 0, 0, 1, 1, 0, 0, 13835058055282163712),
    (-4611686018427387904, 0, 0, 1, -1, 0, -2, 13835058055282163712),
    (-4611686018427387904, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 13835058055282163711),
    (-4611686018427387904, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 0, 1, -1, 18446744073709551615, -1, 13835058055282163711),
    (-4611686018427387904, 0, 0, 1, 0, 1, -1, 13835058055282163713),
    (-4611686018427387904, 0, -1, 18446744073709551615, 0, 0, 0, 4611686018427387904),
    (-4611686018427387904, 0, -1, 18446744073709551615, 1, 0, 1, 4611686018427387904),
    (-4611686018427387904, 0, -1, 18446744073709551615, -1, 0, -1, 4611686018427387904),
    (-4611686018427387904, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 4611686018427387904),
    (-4611686018427387904, 0, -1, 18446744073709551615, -1, 18446744073709551615, 0, 4611686018427387903),
    (-4611686018427387904, 0, -1, 18446744073709551615, 0, 1, 0, 4611686018427387905),
    (-4611686018427387904, 0, 0, 0, 0, 0, 0, 0),
    (-4611686018427387904, 0, 0, 0, 1, 0, 1, 0),
    (-4611686018427387904, 0, 0, 0, -1, 0, -1, 0),
    (-4611686018427387904, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-4611686018427387904, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-4611686018427387904, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (-4611686018427387904, 0, 0, 0, 0, 1, 0, 1),
    (0, 1, 9223372036854775807, 18446744073709551615, 0, 0, 0, 9223372036854775808),
    (0, 1, 9223372036854775807, 18446744073709551615, 1, 0, 1, 9223372036854775808),
    (0, 1, 9223372036854775807, 18446744073709551615, -1, 0, -1, 9223372036854775808),
    (0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 9223372036854775808),
    (0, 1, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, 0, 9223372036854775807),
    (0, 1, 9223372036854775807, 18446744073709551615, 0, 1, 0, 9223372036854775809),
    (0, 1, -9223372036854775808, 0, 0, 0, -1, 9223372036854775808),
    (0, 1, -9223372036854775808, 0, 1, 0, 0, 9223372036854775808),
    (0, 1, -9223372036854775808, 0, -1, 0, -2, 9223372036854775808),
    (0, 1, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 9223372036854775807),
    (0, 1, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, -9223372036854775808, 0, -1, 18446744073709551615, -1, 9223372036854775807),
    (0, 1, -9223372036854775808, 0, 0, 1, -1, 9223372036854775809),
    (0, 1, 1, 0, 0, 0, 0, 1),
    (0, 1, 1, 0, 1, 0, 1, 1),
    (0, 1, 1, 0, -1, 0, -1, 1),
    (0, 1, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, 1, 0, -9223372036854775808, 0, -9223372036854775808, 1),
    (0, 1, 1, 0, -1, 18446744073709551615, 0, 0),
    (0, 1, 1, 0, 0, 1, 0, 2),
    (0, 1, -1, 0, 0, 0, -1, 18446744073709551615),
    (0, 1, -1, 0, 1, 0, 0, 18446744073709551615),
    (0, 1, -1, 0, -1, 0, -2, 18446744073709551615),
    (0, 1, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (0, 1, -1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, -1, 0, -1, 18446744073709551615, -1, 18446744073709551614),
    (0, 1, -1, 0, 0, 1, 0, 0),
    (0, 1, 4611686018427387904, 0, 0, 0, 0, 4611686018427387904),
    (0, 1, 4611686018427387904, 0, 1, 0, 1, 4611686018427387904),
    (0, 1, 4611686018427387904, 0, -1, 0, -1, 4611686018427387904),
    (0, 1, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 4611686018427387904),
    (0, 1, 4611686018427387904, 0, -1, 18446744073709551615, 0, 4611686018427387903),
    (0, 1, 4611686018427387904, 0, 0, 1, 0, 4611686018427387905),
    (0, 1, -4611686018427387904, 0, 0, 0, -1, 13835058055282163712),
    (0, 1, -4611686018427387904, 0, 1, 0, 0, 13835058055282163712),
    (0, 1, -4611686018427387904, 0, -1, 0, -2, 13835058055282163712),
    (0, 1, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 13835058055282163711),
    (0, 1, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, -4611686018427387904, 0, -1, 18446744073709551615, -1, 13835058055282163711),
    (0, 1, -4611686018427387904, 0, 0, 1, -1, 13835058055282163713),
    (0, 1, 0, 1, 0, 0, 0, 0),
    (0, 1, 0, 1, 1, 0, 1, 0),
    (0, 1, 0, 1, -1, 0, -1, 0),
    (0, 1, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, 0, 1, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 1, 0, 1, 0, 1, 0, 1),
    (0, 1, -1, 18446744073709551615, 0, 0, 0, 0),
    (0, 1, -1, 18446744073709551615, 1, 0, 1, 0),
    (0, 1, -1, 18446744073709551615, -1, 0, -1, 0),
    (0, 1, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, -1, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 1, -1, 18446744073709551615, 0, 1, 0, 1),
    (0, 1, 0, 0, 0, 0, 0, 0),
    (0, 1, 0, 0, 1, 0, 1, 0),
    (0, 1, 0, 0, -1, 0, -1, 0),
    (0, 1, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 1, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 1, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 1, 0, 0, 0, 1, 0, 1),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 0, 0, -1, 9223372036854775808),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 1, 0, 0, 9223372036854775808),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, -1, 0, -2, 9223372036854775808),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 9223372036854775807),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -1, 9223372036854775807),
    (-1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 0, 1, -1, 9223372036854775809),
    (-1, 18446744073709551615, -9223372036854775808, 0, 0, 0, 0, 9223372036854775808),
    (-1, 18446744073709551615, -9223372036854775808, 0, 1, 0, 1, 9223372036854775808),
    (-1, 18446744073709551615, -9223372036854775808, 0, -1, 0, -1, 9223372036854775808),
    (-1, 18446744073709551615, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 9223372036854775808),
    (-1, 18446744073709551615, -9223372036854775808, 0, -1, 18446744073709551615, 0, 9223372036854775807),
    (-1, 18446744073709551615, -9223372036854775808, 0, 0, 1, 0, 9223372036854775809),
    (-1, 18446744073709551615, 1, 0, 0, 0, -1, 18446744073709551615),
    (-1, 18446744073709551615, 1, 0, 1, 0, 0, 18446744073709551615),
    (-1, 18446744073709551615, 1, 0, -1, 0, -2, 18446744073709551615),
    (-1, 18446744073709551615, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551614),
    (-1, 18446744073709551615, 1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, 1, 0, -1, 18446744073709551615, -1, 18446744073709551614),
    (-1, 18446744073709551615, 1, 0, 0, 1, 0, 0),
    (-1, 18446744073709551615, -1, 0, 0, 0, 0, 1),
    (-1, 18446744073709551615, -1, 0, 1, 0, 1, 1),
    (-1, 18446744073709551615, -1, 0, -1, 0, -1, 1),
    (-1, 18446744073709551615, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, -1, 0, -9223372036854775808, 0, -9223372036854775808, 1),
    (-1, 18446744073709551615, -1, 0, -1, 18446744073709551615, 0, 0),
    (-1, 18446744073709551615, -1, 0, 0, 1, 0, 2),
    (-1, 18446744073709551615, 4611686018427387904, 0, 0, 0, -1, 13835058055282163712),
    (-1, 18446744073709551615, 4611686018427387904, 0, 1, 0, 0, 13835058055282163712),
    (-1, 18446744073709551615, 4611686018427387904, 0, -1, 0, -2, 13835058055282163712),
    (-1, 18446744073709551615, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 13835058055282163711),
    (-1, 18446744073709551615, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, 4611686018427387904, 0, -1, 18446744073709551615, -1, 13835058055282163711),
    (-1, 18446744073709551615, 4611686018427387904, 0, 0, 1, -1, 13835058055282163713),
    (-1, 18446744073709551615, -4611686018427387904, 0, 0, 0, 0, 4611686018427387904),
    (-1, 18446744073709551615, -4611686018427387904, 0, 1, 0, 1, 4611686018427387904),
    (-1, 18446744073709551615, -4611686018427387904, 0, -1, 0, -1, 4611686018427387904),
    (-1, 18446744073709551615, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 4611686018427387904),
    (-1, 18446744073709551615, -4611686018427387904, 0, -1, 18446744073709551615, 0, 4611686018427387903),
    (-1, 18446744073709551615, -4611686018427387904, 0, 0, 1, 0, 4611686018427387905),
    (-1, 18446744073709551615, 0, 1, 0, 0, 0, 0),
    (-1, 18446744073709551615, 0, 1, 1, 0, 1, 0),
    (-1, 18446744073709551615, 0, 1, -1, 0, -1, 0),
    (-1, 18446744073709551615, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, 0, 1, -1, 18446744073709551615, -1, 18446744073709551615),
    (-1, 18446744073709551615, 0, 1, 0, 1, 0, 1),
    (-1, 18446744073709551615, -1, 18446744073709551615, 0, 0, 0, 0),
    (-1, 18446744073709551615, -1, 18446744073709551615, 1, 0, 1, 0),
    (-1, 18446744073709551615, -1, 18446744073709551615, -1, 0, -1, 0),
    (-1, 18446744073709551615, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615),
    (-1, 18446744073709551615, -1, 18446744073709551615, 0, 1, 0, 1),
    (-1, 18446744073709551615, 0, 0, 0, 0, 0, 0),
    (-1, 18446744073709551615, 0, 0, 1, 0, 1, 0),
    (-1, 18446744073709551615, 0, 0, -1, 0, -1, 0),
    (-1, 18446744073709551615, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (-1, 18446744073709551615, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (-1, 18446744073709551615, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (-1, 18446744073709551615, 0, 0, 0, 1, 0, 1),
    (0, 0, 9223372036854775807, 18446744073709551615, 0, 0, 0, 0),
    (0, 0, 9223372036854775807, 18446744073709551615, 1, 0, 1, 0),
    (0, 0, 9223372036854775807, 18446744073709551615, -1, 0, -1, 0),
    (0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, 9223372036854775807, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, 9223372036854775807, 18446744073709551615, 0, 1, 0, 1),
    (0, 0, -9223372036854775808, 0, 0, 0, 0, 0),
    (0, 0, -9223372036854775808, 0, 1, 0, 1, 0),
    (0, 0, -9223372036854775808, 0, -1, 0, -1, 0),
    (0, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, -9223372036854775808, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, -9223372036854775808, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, -9223372036854775808, 0, 0, 1, 0, 1),
    (0, 0, 1, 0, 0, 0, 0, 0),
    (0, 0, 1, 0, 1, 0, 1, 0),
    (0, 0, 1, 0, -1, 0, -1, 0),
    (0, 0, 1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, 1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, 1, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, 1, 0, 0, 1, 0, 1),
    (0, 0, -1, 0, 0, 0, 0, 0),
    (0, 0, -1, 0, 1, 0, 1, 0),
    (0, 0, -1, 0, -1, 0, -1, 0),
    (0, 0, -1, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, -1, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, -1, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, -1, 0, 0, 1, 0, 1),
    (0, 0, 4611686018427387904, 0, 0, 0, 0, 0),
    (0, 0, 4611686018427387904, 0, 1, 0, 1, 0),
    (0, 0, 4611686018427387904, 0, -1, 0, -1, 0),
    (0, 0, 4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, 4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, 4611686018427387904, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, 4611686018427387904, 0, 0, 1, 0, 1),
    (0, 0, -4611686018427387904, 0, 0, 0, 0, 0),
    (0, 0, -4611686018427387904, 0, 1, 0, 1, 0),
    (0, 0, -4611686018427387904, 0, -1, 0, -1, 0),
    (0, 0, -4611686018427387904, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, -4611686018427387904, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, -4611686018427387904, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, -4611686018427387904, 0, 0, 1, 0, 1),
    (0, 0, 0, 1, 0, 0, 0, 0),
    (0, 0, 0, 1, 1, 0, 1, 0),
    (0, 0, 0, 1, -1, 0, -1, 0),
    (0, 0, 0, 1, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, 0, 1, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, 0, 1, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, 0, 1, 0, 1, 0, 1),
    (0, 0, -1, 18446744073709551615, 0, 0, 0, 0),
    (0, 0, -1, 18446744073709551615, 1, 0, 1, 0),
    (0, 0, -1, 18446744073709551615, -1, 0, -1, 0),
    (0, 0, -1, 18446744073709551615, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, -1, 18446744073709551615, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, -1, 18446744073709551615, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, -1, 18446744073709551615, 0, 1, 0, 1),
    (0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 1, 0, 1, 0),
    (0, 0, 0, 0, -1, 0, -1, 0),
    (0, 0, 0, 0, 9223372036854775807, 18446744073709551615, 9223372036854775807, 18446744073709551615),
    (0, 0, 0, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (0, 0, 0, 0, -1, 18446744073709551615, -1, 18446744073709551615),
    (0, 0, 0, 0, 0, 1, 0, 1),
    (9223372036854775807, 18446744073709551615, 1, 9223372036854775808, -9223372036854775808, 0, 4611686018427387903, 18446744073709551615),
    (-9223372036854775808, 0, 1, 9223372036854775808, 9223372036854775807, 18446744073709551615, -4611686018427387905, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 2, 0, -9223372036854775808, 1, 9223372036854775807, 18446744073709551615),
    (9223372036854775807, 18446744073709551615, 2, 0, -9223372036854775808, 0, 9223372036854775807, 18446744073709551614),
    (-9223372036854775808, 0, 2, 0, 9223372036854775807, 18446744073709551615, -9223372036854775808, 0),
    (-9223372036854775808, 0, 2, 0, -9223372036854775808, 0, -9223372036854775808, 0),
    (9223372036854775807, 18446744073709551615, 0, 9223372036854775808, -9223372036854775808, 0, -4611686018427387904, 0),
    (-9223372036854775808, 0, 0, 9223372036854775808, 9223372036854775807, 18446744073709551615, 4611686018427387903, 18446744073709551615),
    (1, 9223372036854775808, 2, 0, 0, 4611686018427387904, 3, 4611686018427387904),
    (1, 9223372036854775808, 2, 0, -1, 13835058055282163712, 2, 13835058055282163712),
    (-2, 9223372036854775808, 2, 0, 0, 4611686018427387904, -3, 4611686018427387904),
    (1, 9223372036854775808, -2, 0, 0, 4611686018427387904, -3, 4611686018427387904),
    (0, 3, 0, 9223372036854775808, -2, 0, -2, 2),
    (-1, 18446744073709551613, 0, 9223372036854775808, 2, 0, 1, 18446744073709551615),
    (-1, 18446744073709551515, 0, 9223372036854775808, -2, 0, -3, 18446744073709551566),
    (-1, 18446744073709551515, -1, 9223372036854775808, -2, 0, -2, 51),
    (-1, 18446744073709551515, 0, 9223372036854775808, -1, 0, -2, 18446744073709551566),
    (-1, 18446744073709551515, -1, 9223372036854775808, -1, 0, -1, 51),
    (-1, 18446744073709551515, 0, 9223372036854775808, 0, 0, -1, 18446744073709551566),
    (-1, 18446744073709551515, -1, 9223372036854775808, 0, 0, 0, 51),
    (-1, 18446744073709551515, 0, 9223372036854775808, 1, 0, 0, 18446744073709551566),
    (-1, 18446744073709551515, -1, 9223372036854775808, 1, 0, 1, 51),
    (-1, 18446744073709551515, 0, 9223372036854775808, 2, 0, 1, 18446744073709551566),
    (-1, 18446744073709551515, -1, 9223372036854775808, 2, 0, 2, 51),
    (-1, 18446744073709551517, 0, 9223372036854775808, -2, 0, -3, 18446744073709551567),
    (-1, 18446744073709551517, -1, 9223372036854775808, -2, 0, -2, 50),
    (-1, 18446744073709551517, 0, 9223372036854775808, -1, 0, -2, 18446744073709551567),
    (-1, 18446744073709551517, -1, 9223372036854775808, -1, 0, -1, 50),
    (-1, 18446744073709551517, 0, 9223372036854775808, 0, 0, -1, 18446744073709551567),
    (-1, 18446744073709551517, -1, 9223372036854775808, 0, 0, 0, 50),
    (-1, 18446744073709551517, 0, 9223372036854775808, 1, 0, 0, 18446744073709551567),
    (-1, 18446744073709551517, -1, 9223372036854775808, 1, 0, 1, 50),
    (-1, 18446744073709551517, 0, 9223372036854775808, 2, 0, 1, 18446744073709551567),
    (-1, 18446744073709551517, -1, 9223372036854775808, 2, 0, 2, 50),
    (-1, 18446744073709551519, 0, 9223372036854775808, -2, 0, -3, 18446744073709551568),
    (-1, 18446744073709551519, -1, 9223372036854775808, -2, 0, -2, 49),
    (-1, 18446744073709551519, 0, 9223372036854775808, -1, 0, -2, 18446744073709551568),
    (-1, 18446744073709551519, -1, 9223372036854775808, -1, 0, -1, 49),
    (-1, 18446744073709551519, 0, 9223372036854775808, 0, 0, -1, 18446744073709551568),
    (-1, 18446744073709551519, -1, 9223372036854775808, 0, 0, 0, 49),
    (-1, 18446744073709551519, 0, 9223372036854775808, 1, 0, 0, 18446744073709551568),
    (-1, 18446744073709551519, -1, 9223372036854775808, 1, 0, 1, 49),
    (-1, 18446744073709551519, 0, 9223372036854775808, 2, 0, 1, 18446744073709551568),
    (-1, 18446744073709551519, -1, 9223372036854775808, 2, 0, 2, 49),
    (-1, 18446744073709551521, 0, 9223372036854775808, -2, 0, -3, 18446744073709551569),
    (-1, 18446744073709551521, -1, 9223372036854775808, -2, 0, -2, 48),
    (-1, 18446744073709551521, 0, 9223372036854775808, -1, 0, -2, 18446744073709551569),
    (-1, 18446744073709551521, -1, 9223372036854775808, -1, 0, -1, 48),
    (-1, 18446744073709551521, 0, 9223372036854775808, 0, 0, -1, 18446744073709551569),
    (-1, 18446744073709551521, -1, 9223372036854775808, 0, 0, 0, 48),
    (-1, 18446744073709551521, 0, 9223372036854775808, 1, 0, 0, 18446744073709551569),
    (-1, 18446744073709551521, -1, 9223372036854775808, 1, 0, 1, 48),
    (-1, 18446744073709551521, 0, 9223372036854775808, 2, 0, 1, 18446744073709551569),
    (-1, 18446744073709551521, -1, 9223372036854775808, 2, 0, 2, 48),
    (-1, 18446744073709551523, 0, 9223372036854775808, -2, 0, -3, 18446744073709551570),
    (-1, 18446744073709551523, -1, 9223372036854775808, -2, 0, -2, 47),
    (-1, 18446744073709551523, 0, 9223372036854775808, -1, 0, -2, 18446744073709551570),
    (-1, 18446744073709551523, -1, 9223372036854775808, -1, 0, -1, 47),
    (-1, 18446744073709551523, 0, 9223372036854775808, 0, 0, -1, 18446744073709551570),
    (-1, 18446744073709551523, -1, 9223372036854775808, 0, 0, 0, 47),
    (-1, 18446744073709551523, 0, 9223372036854775808, 1, 0, 0, 18446744073709551570),
    (-1, 18446744073709551523, -1, 9223372036854775808, 1, 0, 1, 47),
    (-1, 18446744073709551523, 0, 9223372036854775808, 2, 0, 1, 18446744073709551570),
    (-1, 18446744073709551523, -1, 9223372036854775808, 2, 0, 2, 47),
    (-1, 18446744073709551525, 0, 9223372036854775808, -2, 0, -3, 18446744073709551571),
    (-1, 18446744073709551525, -1, 9223372036854775808, -2, 0, -2, 46),
    (-1, 18446744073709551525, 0, 9223372036854775808, -1, 0, -2, 18446744073709551571),
    (-1, 18446744073709551525, -1, 9223372036854775808, -1, 0, -1, 46),
    (-1, 18446744073709551525, 0, 9223372036854775808, 0, 0, -1, 18446744073709551571),
    (-1, 18446744073709551525, -1, 9223372036854775808, 0, 0, 0, 46),
    (-1, 18446744073709551525, 0, 9223372036854775808, 1, 0, 0, 18446744073709551571),
    (-1, 18446744073709551525, -1, 9223372036854775808, 1, 0, 1, 46),
    (-1, 18446744073709551525, 0, 9223372036854775808, 2, 0, 1, 18446744073709551571),
    (-1, 18446744073709551525, -1, 9223372036854775808, 2, 0, 2, 46),
    (-1, 18446744073709551527, 0, 9223372036854775808, -2, 0, -3, 18446744073709551572),
    (-1, 18446744073709551527, -1, 9223372036854775808, -2, 0, -2, 45),
    (-1, 18446744073709551527, 0, 9223372036854775808, -1, 0, -2, 18446744073709551572),
    (-1, 18446744073709551527, -1, 9223372036854775808, -1, 0, -1, 45),
    (-1, 18446744073709551527, 0, 9223372036854775808, 0, 0, -1, 18446744073709551572),
    (-1, 18446744073709551527, -1, 9223372036854775808, 0, 0, 0, 45),
    (-1, 18446744073709551527, 0, 9223372036854775808, 1, 0, 0, 18446744073709551572),
    (-1, 18446744073709551527, -1, 9223372036854775808, 1, 0, 1, 45),
    (-1, 18446744073709551527, 0, 9223372036854775808, 2, 0, 1, 18446744073709551572),
    (-1, 18446744073709551527, -1, 9223372036854775808, 2, 0, 2, 45),
    (-1, 18446744073709551529, 0, 9223372036854775808, -2, 0, -3, 18446744073709551573),
    (-1, 18446744073709551529, -1, 9223372036854775808, -2, 0, -2, 44),
    (-1, 18446744073709551529, 0, 9223372036854775808, -1, 0, -2, 18446744073709551573),
    (-1, 18446744073709551529, -1, 9223372036854775808, -1, 0, -1, 44),
    (-1, 18446744073709551529, 0, 9223372036854775808, 0, 0, -1, 18446744073709551573),
    (-1, 18446744073709551529, -1, 9223372036854775808, 0, 0, 0, 44),
    (-1, 18446744073709551529, 0, 9223372036854775808, 1, 0, 0, 18446744073709551573),
    (-1, 18446744073709551529, -1, 9223372036854775808, 1, 0, 1, 44),
    (-1, 18446744073709551529, 0, 9223372036854775808, 2, 0, 1, 18446744073709551573),
    (-1, 18446744073709551529, -1, 9223372036854775808, 2, 0, 2, 44),
    (-1, 18446744073709551531, 0, 9223372036854775808, -2, 0, -3, 18446744073709551574),
    (-1, 18446744073709551531, -1, 9223372036854775808, -2, 0, -2, 43),
    (-1, 18446744073709551531, 0, 9223372036854775808, -1, 0, -2, 18446744073709551574),
    (-1, 18446744073709551531, -1, 9223372036854775808, -1, 0, -1, 43),
    (-1, 18446744073709551531, 0, 9223372036854775808, 0, 0, -1, 18446744073709551574),
    (-1, 18446744073709551531, -1, 9223372036854775808, 0, 0, 0, 43),
    (-1, 18446744073709551531, 0, 9223372036854775808, 1, 0, 0, 18446744073709551574),
    (-1, 18446744073709551531, -1, 9223372036854775808, 1, 0, 1, 43),
    (-1, 18446744073709551531, 0, 9223372036854775808, 2, 0, 1, 18446744073709551574),
    (-1, 18446744073709551531, -1, 9223372036854775808, 2, 0, 2, 43),
    (-1, 18446744073709551533, 0, 9223372036854775808, -2, 0, -3, 18446744073709551575),
    (-1, 18446744073709551533, -1, 9223372036854775808, -2, 0, -2, 42),
    (-1, 18446744073709551533, 0, 9223372036854775808, -1, 0, -2, 18446744073709551575),
    (-1, 18446744073709551533, -1, 9223372036854775808, -1, 0, -1, 42),
    (-1, 18446744073709551533, 0, 9223372036854775808, 0, 0, -1, 18446744073709551575),
    (-1, 18446744073709551533, -1, 9223372036854775808, 0, 0, 0, 42),
    (-1, 18446744073709551533, 0, 9223372036854775808, 1, 0, 0, 18446744073709551575),
    (-1, 18446744073709551533, -1, 9223372036854775808, 1, 0, 1, 42),
    (-1, 18446744073709551533, 0, 9223372036854775808, 2, 0, 1, 18446744073709551575),
    (-1, 18446744073709551533, -1, 9223372036854775808, 2, 0, 2, 42),
    (-1, 18446744073709551535, 0, 9223372036854775808, -2, 0, -3, 18446744073709551576),
    (-1, 18446744073709551535, -1, 9223372036854775808, -2, 0, -2, 41),
    (-1, 18446744073709551535, 0, 9223372036854775808, -1, 0, -2, 18446744073709551576),
    (-1, 18446744073709551535, -1, 9223372036854775808, -1, 0, -1, 41),
    (-1, 18446744073709551535, 0, 9223372036854775808, 0, 0, -1, 18446744073709551576),
    (-1, 18446744073709551535, -1, 9223372036854775808, 0, 0, 0, 41),
    (-1, 18446744073709551535, 0, 9223372036854775808, 1, 0, 0, 18446744073709551576),
    (-1, 18446744073709551535, -1, 9223372036854775808, 1, 0, 1, 41),
    (-1, 18446744073709551535, 0, 9223372036854775808, 2, 0, 1, 18446744073709551576),
    (-1, 18446744073709551535, -1, 9223372036854775808, 2, 0, 2, 41),
    (-1, 18446744073709551537, 0, 9223372036854775808, -2, 0, -3, 18446744073709551577),
    (-1, 18446744073709551537, -1, 9223372036854775808, -2, 0, -2, 40),
    (-1, 18446744073709551537, 0, 9223372036854775808, -1, 0, -2, 18446744073709551577),
    (-1, 18446744073709551537, -1, 9223372036854775808, -1, 0, -1, 40),
    (-1, 18446744073709551537, 0, 9223372036854775808, 0, 0, -1, 18446744073709551577),
    (-1, 18446744073709551537, -1, 9223372036854775808, 0, 0, 0, 40),
    (-1, 18446744073709551537, 0, 9223372036854775808, 1, 0, 0, 18446744073709551577),
    (-1, 18446744073709551537, -1, 9223372036854775808, 1, 0, 1, 40),
    (-1, 18446744073709551537, 0, 9223372036854775808, 2, 0, 1, 18446744073709551577),
    (-1, 18446744073709551537, -1, 9223372036854775808, 2, 0, 2, 40),
    (-1, 18446744073709551539, 0, 9223372036854775808, -2, 0, -3, 18446744073709551578),
    (-1, 18446744073709551539, -1, 9223372036854775808, -2, 0, -2, 39),
    (-1, 18446744073709551539, 0, 9223372036854775808, -1, 0, -2, 18446744073709551578),
    (-1, 18446744073709551539, -1, 9223372036854775808, -1, 0, -1, 39),
    (-1, 18446744073709551539, 0, 9223372036854775808, 0, 0, -1, 18446744073709551578),
    (-1, 18446744073709551539, -1, 9223372036854775808, 0, 0, 0, 39),
    (-1, 18446744073709551539, 0, 9223372036854775808, 1, 0, 0, 18446744073709551578),
    (-1, 18446744073709551539, -1, 9223372036854775808, 1, 0, 1, 39),
    (-1, 18446744073709551539, 0, 9223372036854775808, 2, 0, 1, 18446744073709551578),
    (-1, 18446744073709551539, -1, 9223372036854775808, 2, 0, 2, 39),
    (-1, 18446744073709551541, 0, 9223372036854775808, -2, 0, -3, 18446744073709551579),
    (-1, 18446744073709551541, -1, 9223372036854775808, -2, 0, -2, 38),
    (-1, 18446744073709551541, 0, 9223372036854775808, -1, 0, -2, 18446744073709551579),
    (-1, 18446744073709551541, -1, 9223372036854775808, -1, 0, -1, 38),
    (-1, 18446744073709551541, 0, 9223372036854775808, 0, 0, -1, 18446744073709551579),
    (-1, 18446744073709551541, -1, 9223372036854775808, 0, 0, 0, 38),
    (-1, 18446744073709551541, 0, 9223372036854775808, 1, 0, 0, 18446744073709551579),
    (-1, 18446744073709551541, -1, 9223372036854775808, 1, 0, 1, 38),
    (-1, 18446744073709551541, 0, 9223372036854775808, 2, 0, 1, 18446744073709551579),
    (-1, 18446744073709551541, -1, 9223372036854775808, 2, 0, 2, 38),
    (-1, 18446744073709551543, 0, 9223372036854775808, -2, 0, -3, 18446744073709551580),
    (-1, 18446744073709551543, -1, 9223372036854775808, -2, 0, -2, 37),
    (-1, 18446744073709551543, 0, 9223372036854775808, -1, 0, -2, 18446744073709551580),
    (-1, 18446744073709551543, -1, 9223372036854775808, -1, 0, -1, 37),
    (-1, 18446744073709551543, 0, 9223372036854775808, 0, 0, -1, 18446744073709551580),
    (-1, 18446744073709551543, -1, 9223372036854775808, 0, 0, 0, 37),
    (-1, 18446744073709551543, 0, 9223372036854775808, 1, 0, 0, 18446744073709551580),
    (-1, 18446744073709551543, -1, 9223372036854775808, 1, 0, 1, 37),
    (-1, 18446744073709551543, 0, 9223372036854775808, 2, 0, 1, 18446744073709551580),
    (-1, 18446744073709551543, -1, 9223372036854775808, 2, 0, 2, 37),
    (-1, 18446744073709551545, 0, 9223372036854775808, -2, 0, -3, 18446744073709551581),
    (-1, 18446744073709551545, -1, 9223372036854775808, -2, 0, -2, 36),
    (-1, 18446744073709551545, 0, 9223372036854775808, -1, 0, -2, 18446744073709551581),
    (-1, 18446744073709551545, -1, 9223372036854775808, -1, 0, -1, 36),
    (-1, 18446744073709551545, 0, 9223372036854775808, 0, 0, -1, 18446744073709551581),
    (-1, 18446744073709551545, -1, 9223372036854775808, 0, 0, 0, 36),
    (-1, 18446744073709551545, 0, 9223372036854775808, 1, 0, 0, 18446744073709551581),
    (-1, 18446744073709551545, -1, 9223372036854775808, 1, 0, 1, 36),
    (-1, 18446744073709551545, 0, 9223372036854775808, 2, 0, 1, 18446744073709551581),
    (-1, 18446744073709551545, -1, 9223372036854775808, 2, 0, 2, 36),
    (-1, 18446744073709551547, 0, 9223372036854775808, -2, 0, -3, 18446744073709551582),
    (-1, 18446744073709551547, -1, 9223372036854775808, -2, 0, -2, 35),
    (-1, 18446744073709551547, 0, 9223372036854775808, -1, 0, -2, 18446744073709551582),
    (-1, 18446744073709551547, -1, 9223372036854775808, -1, 0, -1, 35),
    (-1, 18446744073709551547, 0, 9223372036854775808, 0, 0, -1, 18446744073709551582),
    (-1, 18446744073709551547, -1, 9223372036854775808, 0, 0, 0, 35),
    (-1, 18446744073709551547, 0, 9223372036854775808, 1, 0, 0, 18446744073709551582),
    (-1, 18446744073709551547, -1, 9223372036854775808, 1, 0, 1, 35),
    (-1, 18446744073709551547, 0, 9223372036854775808, 2, 0, 1, 18446744073709551582),
    (-1, 18446744073709551547, -1, 9223372036854775808, 2, 0, 2, 35),
    (-1, 18446744073709551549, 0, 9223372036854775808, -2, 0, -3, 18446744073709551583),
    (-1, 18446744073709551549, -1, 9223372036854775808, -2, 0, -2, 34),
    (-1, 18446744073709551549, 0, 9223372036854775808, -1, 0, -2, 18446744073709551583),
    (-1, 18446744073709551549, -1, 9223372036854775808, -1, 0, -1, 34),
    (-1, 18446744073709551549, 0, 9223372036854775808, 0, 0, -1, 18446744073709551583),
    (-1, 18446744073709551549, -1, 9223372036854775808, 0, 0, 0, 34),
    (-1, 18446744073709551549, 0, 9223372036854775808, 1, 0, 0, 18446744073709551583),
    (-1, 18446744073709551549, -1, 9223372036854775808, 1, 0, 1, 34),
    (-1, 18446744073709551549, 0, 9223372036854775808, 2, 0, 1, 18446744073709551583),
    (-1, 18446744073709551549, -1, 9223372036854775808, 2, 0, 2, 34),
    (-1, 18446744073709551551, 0, 9223372036854775808, -2, 0, -3, 18446744073709551584),
    (-1, 18446744073709551551, -1, 9223372036854775808, -2, 0, -2, 33),
    (-1, 18446744073709551551, 0, 9223372036854775808, -1, 0, -2, 18446744073709551584),
    (-1, 18446744073709551551, -1, 9223372036854775808, -1, 0, -1, 33),
    (-1, 18446744073709551551, 0, 9223372036854775808, 0, 0, -1, 18446744073709551584),
    (-1, 18446744073709551551, -1, 9223372036854775808, 0, 0, 0, 33),
    (-1, 18446744073709551551, 0, 9223372036854775808, 1, 0, 0, 18446744073709551584),
    (-1, 18446744073709551551, -1, 9223372036854775808, 1, 0, 1, 33),
    (-1, 18446744073709551551, 0, 9223372036854775808, 2, 0, 1, 18446744073709551584),
    (-1, 18446744073709551551, -1, 9223372036854775808, 2, 0, 2, 33),
    (-1, 18446744073709551553, 0, 9223372036854775808, -2, 0, -3, 18446744073709551585),
    (-1, 18446744073709551553, -1, 9223372036854775808, -2, 0, -2, 32),
    (-1, 18446744073709551553, 0, 9223372036854775808, -1, 0, -2, 18446744073709551585),
    (-1, 18446744073709551553, -1, 9223372036854775808, -1, 0, -1, 32),
    (-1, 18446744073709551553, 0, 9223372036854775808, 0, 0, -1, 18446744073709551585),
    (-1, 18446744073709551553, -1, 9223372036854775808, 0, 0, 0, 32),
    (-1, 18446744073709551553, 0, 9223372036854775808, 1, 0, 0, 18446744073709551585),
    (-1, 18446744073709551553, -1, 9223372036854775808, 1, 0, 1, 32),
    (-1, 18446744073709551553, 0, 9223372036854775808, 2, 0, 1, 18446744073709551585),
    (-1, 18446744073709551553, -1, 9223372036854775808, 2, 0, 2, 32),
    (-1, 18446744073709551555, 0, 9223372036854775808, -2, 0, -3, 18446744073709551586),
    (-1, 18446744073709551555, -1, 9223372036854775808, -2, 0, -2, 31),
    (-1, 18446744073709551555, 0, 9223372036854775808, -1, 0, -2, 18446744073709551586),
    (-1, 18446744073709551555, -1, 9223372036854775808, -1, 0, -1, 31),
    (-1, 18446744073709551555, 0, 9223372036854775808, 0, 0, -1, 18446744073709551586),
    (-1, 18446744073709551555, -1, 9223372036854775808, 0, 0, 0, 31),
    (-1, 18446744073709551555, 0, 9223372036854775808, 1, 0, 0, 18446744073709551586),
    (-1, 18446744073709551555, -1, 9223372036854775808, 1, 0, 1, 31),
    (-1, 18446744073709551555, 0, 9223372036854775808, 2, 0, 1, 18446744073709551586),
    (-1, 18446744073709551555, -1, 9223372036854775808, 2, 0, 2, 31),
    (-1, 18446744073709551557, 0, 9223372036854775808, -2, 0, -3, 18446744073709551587),
    (-1, 18446744073709551557, -1, 9223372036854775808, -2, 0, -2, 30),
    (-1, 18446744073709551557, 0, 9223372036854775808, -1, 0, -2, 18446744073709551587),
    (-1, 18446744073709551557, -1, 9223372036854775808, -1, 0, -1, 30),
    (-1, 18446744073709551557, 0, 9223372036854775808, 0, 0, -1, 18446744073709551587),
    (-1, 18446744073709551557, -1, 9223372036854775808, 0, 0, 0, 30),
    (-1, 18446744073709551557, 0, 9223372036854775808, 1, 0, 0, 18446744073709551587),
    (-1, 18446744073709551557, -1, 9223372036854775808, 1, 0, 1, 30),
    (-1, 18446744073709551557, 0, 9223372036854775808, 2, 0, 1, 18446744073709551587),
    (-1, 18446744073709551557, -1, 9223372036854775808, 2, 0, 2, 30),
    (-1, 18446744073709551559, 0, 9223372036854775808, -2, 0, -3, 18446744073709551588),
    (-1, 18446744073709551559, -1, 9223372036854775808, -2, 0, -2, 29),
    (-1, 18446744073709551559, 0, 9223372036854775808, -1, 0, -2, 18446744073709551588),
    (-1, 18446744073709551559, -1, 9223372036854775808, -1, 0, -1, 29),
    (-1, 18446744073709551559, 0, 9223372036854775808, 0, 0, -1, 18446744073709551588),
    (-1, 18446744073709551559, -1, 9223372036854775808, 0, 0, 0, 29),
    (-1, 18446744073709551559, 0, 9223372036854775808, 1, 0, 0, 18446744073709551588),
    (-1, 18446744073709551559, -1, 9223372036854775808, 1, 0, 1, 29),
    (-1, 18446744073709551559, 0, 9223372036854775808, 2, 0, 1, 18446744073709551588),
    (-1, 18446744073709551559, -1, 9223372036854775808, 2, 0, 2, 29),
    (-1, 18446744073709551561, 0, 9223372036854775808, -2, 0, -3, 18446744073709551589),
    (-1, 18446744073709551561, -1, 9223372036854775808, -2, 0, -2, 28),
    (-1, 18446744073709551561, 0, 9223372036854775808, -1, 0, -2, 18446744073709551589),
    (-1, 18446744073709551561, -1, 9223372036854775808, -1, 0, -1, 28),
    (-1, 18446744073709551561, 0, 9223372036854775808, 0, 0, -1, 18446744073709551589),
    (-1, 18446744073709551561, -1, 9223372036854775808, 0, 0, 0, 28),
    (-1, 18446744073709551561, 0, 9223372036854775808, 1, 0, 0, 18446744073709551589),
    (-1, 18446744073709551561, -1, 9223372036854775808, 1, 0, 1, 28),
    (-1, 18446744073709551561, 0, 9223372036854775808, 2, 0, 1, 18446744073709551589),
    (-1, 18446744073709551561, -1, 9223372036854775808, 2, 0, 2, 28),
    (-1, 18446744073709551563, 0, 9223372036854775808, -2, 0, -3, 18446744073709551590),
    (-1, 18446744073709551563, -1, 9223372036854775808, -2, 0, -2, 27),
    (-1, 18446744073709551563, 0, 9223372036854775808, -1, 0, -2, 18446744073709551590),
    (-1, 18446744073709551563, -1, 9223372036854775808, -1, 0, -1, 27),
    (-1, 18446744073709551563, 0, 9223372036854775808, 0, 0, -1, 18446744073709551590),
    (-1, 18446744073709551563, -1, 9223372036854775808, 0, 0, 0, 27),
    (-1, 18446744073709551563, 0, 9223372036854775808, 1, 0, 0, 18446744073709551590),
    (-1, 18446744073709551563, -1, 9223372036854775808, 1, 0, 1, 27),
    (-1, 18446744073709551563, 0, 9223372036854775808, 2, 0, 1, 18446744073709551590),
    (-1, 18446744073709551563, -1, 9223372036854775808, 2, 0, 2, 27),
    (-1, 18446744073709551565, 0, 9223372036854775808, -2, 0, -3, 18446744073709551591),
    (-1, 18446744073709551565, -1, 9223372036854775808, -2, 0, -2, 26),
    (-1, 18446744073709551565, 0, 9223372036854775808, -1, 0, -2, 18446744073709551591),
    (-1, 18446744073709551565, -1, 9223372036854775808, -1, 0, -1, 26),
    (-1, 18446744073709551565, 0, 9223372036854775808, 0, 0, -1, 18446744073709551591),
    (-1, 18446744073709551565, -1, 9223372036854775808, 0, 0, 0, 26),
    (-1, 18446744073709551565, 0, 9223372036854775808, 1, 0, 0, 18446744073709551591),
    (-1, 18446744073709551565, -1, 9223372036854775808, 1, 0, 1, 26),
    (-1, 18446744073709551565, 0, 9223372036854775808, 2, 0, 1, 18446744073709551591),
    (-1, 18446744073709551565, -1, 9223372036854775808, 2, 0, 2, 26),
    (-1, 18446744073709551567, 0, 9223372036854775808, -2, 0, -3, 18446744073709551592),
    (-1, 18446744073709551567, -1, 9223372036854775808, -2, 0, -2, 25),
    (-1, 18446744073709551567, 0, 9223372036854775808, -1, 0, -2, 18446744073709551592),
    (-1, 18446744073709551567, -1, 9223372036854775808, -1, 0, -1, 25),
    (-1, 18446744073709551567, 0, 9223372036854775808, 0, 0, -1, 18446744073709551592),
    (-1, 18446744073709551567, -1, 9223372036854775808, 0, 0, 0, 25),
    (-1, 18446744073709551567, 0, 9223372036854775808, 1, 0, 0, 18446744073709551592),
    (-1, 18446744073709551567, -1, 9223372036854775808, 1, 0, 1, 25),
    (-1, 18446744073709551567, 0, 9223372036854775808, 2, 0, 1, 18446744073709551592),
    (-1, 18446744073709551567, -1, 9223372036854775808, 2, 0, 2, 25),
    (-1, 18446744073709551569, 0, 9223372036854775808, -2, 0, -3, 18446744073709551593),
    (-1, 18446744073709551569, -1, 9223372036854775808, -2, 0, -2, 24),
    (-1, 18446744073709551569, 0, 9223372036854775808, -1, 0, -2, 18446744073709551593),
    (-1, 18446744073709551569, -1, 9223372036854775808, -1, 0, -1, 24),
    (-1, 18446744073709551569, 0, 9223372036854775808, 0, 0, -1, 18446744073709551593),
    (-1, 18446744073709551569, -1, 9223372036854775808, 0, 0, 0, 24),
    (-1, 18446744073709551569, 0, 9223372036854775808, 1, 0, 0, 18446744073709551593),
    (-1, 18446744073709551569, -1, 9223372036854775808, 1, 0, 1, 24),
    (-1, 18446744073709551569, 0, 9223372036854775808, 2, 0, 1, 18446744073709551593),
    (-1, 18446744073709551569, -1, 9223372036854775808, 2, 0, 2, 24),
    (-1, 18446744073709551571, 0, 9223372036854775808, -2, 0, -3, 18446744073709551594),
    (-1, 18446744073709551571, -1, 9223372036854775808, -2, 0, -2, 23),
    (-1, 18446744073709551571, 0, 9223372036854775808, -1, 0, -2, 18446744073709551594),
    (-1, 18446744073709551571, -1, 9223372036854775808, -1, 0, -1, 23),
    (-1, 18446744073709551571, 0, 9223372036854775808, 0, 0, -1, 18446744073709551594),
    (-1, 18446744073709551571, -1, 9223372036854775808, 0, 0, 0, 23),
    (-1, 18446744073709551571, 0, 9223372036854775808, 1, 0, 0, 18446744073709551594),
    (-1, 18446744073709551571, -1, 9223372036854775808, 1, 0, 1, 23),
    (-1, 18446744073709551571, 0, 9223372036854775808, 2, 0, 1, 18446744073709551594),
    (-1, 18446744073709551571, -1, 9223372036854775808, 2, 0, 2, 23),
    (-1, 18446744073709551573, 0, 9223372036854775808, -2, 0, -3, 18446744073709551595),
    (-1, 18446744073709551573, -1, 9223372036854775808, -2, 0, -2, 22),
    (-1, 18446744073709551573, 0, 9223372036854775808, -1, 0, -2, 18446744073709551595),
    (-1, 18446744073709551573, -1, 9223372036854775808, -1, 0, -1, 22),
    (-1, 18446744073709551573, 0, 9223372036854775808, 0, 0, -1, 18446744073709551595),
    (-1, 18446744073709551573, -1, 9223372036854775808, 0, 0, 0, 22),
    (-1, 18446744073709551573, 0, 9223372036854775808, 1, 0, 0, 18446744073709551595),
    (-1, 18446744073709551573, -1, 9223372036854775808, 1, 0, 1, 22),
    (-1, 18446744073709551573, 0, 9223372036854775808, 2, 0, 1, 18446744073709551595),
    (-1, 18446744073709551573, -1, 9223372036854775808, 2, 0, 2, 22),
    (-1, 18446744073709551575, 0, 9223372036854775808, -2, 0, -3, 18446744073709551596),
    (-1, 18446744073709551575, -1, 9223372036854775808, -2, 0, -2, 21),
    (-1, 18446744073709551575, 0, 9223372036854775808, -1, 0, -2, 18446744073709551596),
    (-1, 18446744073709551575, -1, 9223372036854775808, -1, 0, -1, 21),
    (-1, 18446744073709551575, 0, 9223372036854775808, 0, 0, -1, 18446744073709551596),
    (-1, 18446744073709551575, -1, 9223372036854775808, 0, 0, 0, 21),
    (-1, 18446744073709551575, 0, 9223372036854775808, 1, 0, 0, 18446744073709551596),
    (-1, 18446744073709551575, -1, 9223372036854775808, 1, 0, 1, 21),
    (-1, 18446744073709551575, 0, 9223372036854775808, 2, 0, 1, 18446744073709551596),
    (-1, 18446744073709551575, -1, 9223372036854775808, 2, 0, 2, 21),
    (-1, 18446744073709551577, 0, 9223372036854775808, -2, 0, -3, 18446744073709551597),
    (-1, 18446744073709551577, -1, 9223372036854775808, -2, 0, -2, 20),
    (-1, 18446744073709551577, 0, 9223372036854775808, -1, 0, -2, 18446744073709551597),
    (-1, 18446744073709551577, -1, 9223372036854775808, -1, 0, -1, 20),
    (-1, 18446744073709551577, 0, 9223372036854775808, 0, 0, -1, 18446744073709551597),
    (-1, 18446744073709551577, -1, 9223372036854775808, 0, 0, 0, 20),
    (-1, 18446744073709551577, 0, 9223372036854775808, 1, 0, 0, 18446744073709551597),
    (-1, 18446744073709551577, -1, 9223372036854775808, 1, 0, 1, 20),
    (-1, 18446744073709551577, 0, 9223372036854775808, 2, 0, 1, 18446744073709551597),
    (-1, 18446744073709551577, -1, 9223372036854775808, 2, 0, 2, 20),
    (-1, 18446744073709551579, 0, 9223372036854775808, -2, 0, -3, 18446744073709551598),
    (-1, 18446744073709551579, -1, 9223372036854775808, -2, 0, -2, 19),
    (-1, 18446744073709551579, 0, 9223372036854775808, -1, 0, -2, 18446744073709551598),
    (-1, 18446744073709551579, -1, 9223372036854775808, -1, 0, -1, 19),
    (-1, 18446744073709551579, 0, 9223372036854775808, 0, 0, -1, 18446744073709551598),
    (-1, 18446744073709551579, -1, 9223372036854775808, 0, 0, 0, 19),
    (-1, 18446744073709551579, 0, 9223372036854775808, 1, 0, 0, 18446744073709551598),
    (-1, 18446744073709551579, -1, 9223372036854775808, 1, 0, 1, 19),
    (-1, 18446744073709551579, 0, 9223372036854775808, 2, 0, 1, 18446744073709551598),
    (-1, 18446744073709551579, -1, 9223372036854775808, 2, 0, 2, 19),
    (-1, 18446744073709551581, 0, 9223372036854775808, -2, 0, -3, 18446744073709551599),
    (-1, 18446744073709551581, -1, 9223372036854775808, -2, 0, -2, 18),
    (-1, 18446744073709551581, 0, 9223372036854775808, -1, 0, -2, 18446744073709551599),
    (-1, 18446744073709551581, -1, 9223372036854775808, -1, 0, -1, 18),
    (-1, 18446744073709551581, 0, 9223372036854775808, 0, 0, -1, 18446744073709551599),
    (-1, 18446744073709551581, -1, 9223372036854775808, 0, 0, 0, 18),
    (-1, 18446744073709551581, 0, 9223372036854775808, 1, 0, 0, 18446744073709551599),
    (-1, 18446744073709551581, -1, 9223372036854775808, 1, 0, 1, 18),
    (-1, 18446744073709551581, 0, 9223372036854775808, 2, 0, 1, 18446744073709551599),
    (-1, 18446744073709551581, -1, 9223372036854775808, 2, 0, 2, 18),
    (-1, 18446744073709551583, 0, 9223372036854775808, -2, 0, -3, 18446744073709551600),
    (-1, 18446744073709551583, -1, 9223372036854775808, -2, 0, -2, 17),
    (-1, 18446744073709551583, 0, 9223372036854775808, -1, 0, -2, 18446744073709551600),
    (-1, 18446744073709551583, -1, 9223372036854775808, -1, 0, -1, 17),
    (-1, 18446744073709551583, 0, 9223372036854775808, 0, 0, -1, 18446744073709551600),
    (-1, 18446744073709551583, -1, 9223372036854775808, 0, 0, 0, 17),
    (-1, 18446744073709551583, 0, 9223372036854775808, 1, 0, 0, 18446744073709551600),
    (-1, 18446744073709551583, -1, 9223372036854775808, 1, 0, 1, 17),
    (-1, 18446744073709551583, 0, 9223372036854775808, 2, 0, 1, 18446744073709551600),
    (-1, 18446744073709551583, -1, 9223372036854775808, 2, 0, 2, 17),
    (-1, 18446744073709551585, 0, 9223372036854775808, -2, 0, -3, 18446744073709551601),
    (-1, 18446744073709551585, -1, 9223372036854775808, -2, 0, -2, 16),
    (-1, 18446744073709551585, 0, 9223372036854775808, -1, 0, -2, 18446744073709551601),
    (-1, 18446744073709551585, -1, 9223372036854775808, -1, 0, -1, 16),
    (-1, 18446744073709551585, 0, 9223372036854775808, 0, 0, -1, 18446744073709551601),
    (-1, 18446744073709551585, -1, 9223372036854775808, 0, 0, 0, 16),
    (-1, 18446744073709551585, 0, 9223372036854775808, 1, 0, 0, 18446744073709551601),
    (-1, 18446744073709551585, -1, 9223372036854775808, 1, 0, 1, 16),
    (-1, 18446744073709551585, 0, 9223372036854775808, 2, 0, 1, 18446744073709551601),
    (-1, 18446744073709551585, -1, 9223372036854775808, 2, 0, 2, 16),
    (-1, 18446744073709551587, 0, 9223372036854775808, -2, 0, -3, 18446744073709551602),
    (-1, 18446744073709551587, -1, 9223372036854775808, -2, 0, -2, 15),
    (-1, 18446744073709551587, 0, 9223372036854775808, -1, 0, -2, 18446744073709551602),
    (-1, 18446744073709551587, -1, 9223372036854775808, -1, 0, -1, 15),
    (-1, 18446744073709551587, 0, 9223372036854775808, 0, 0, -1, 18446744073709551602),
    (-1, 18446744073709551587, -1, 9223372036854775808, 0, 0, 0, 15),
    (-1, 18446744073709551587, 0, 9223372036854775808, 1, 0, 0, 18446744073709551602),
    (-1, 18446744073709551587, -1, 9223372036854775808, 1, 0, 1, 15),
    (-1, 18446744073709551587, 0, 9223372036854775808, 2, 0, 1, 18446744073709551602),
    (-1, 18446744073709551587, -1, 9223372036854775808, 2, 0, 2, 15),
    (-1, 18446744073709551589, 0, 9223372036854775808, -2, 0, -3, 18446744073709551603),
    (-1, 18446744073709551589, -1, 9223372036854775808, -2, 0, -2, 14),
    (-1, 18446744073709551589, 0, 9223372036854775808, -1, 0, -2, 18446744073709551603),
    (-1, 18446744073709551589, -1, 9223372036854775808, -1, 0, -1, 14),
    (-1, 18446744073709551589, 0, 9223372036854775808, 0, 0, -1, 18446744073709551603),
    (-1, 18446744073709551589, -1, 9223372036854775808, 0, 0, 0, 14),
    (-1, 18446744073709551589, 0, 9223372036854775808, 1, 0, 0, 18446744073709551603),
    (-1, 18446744073709551589, -1, 9223372036854775808, 1, 0, 1, 14),
    (-1, 18446744073709551589, 0, 9223372036854775808, 2, 0, 1, 18446744073709551603),
    (-1, 18446744073709551589, -1, 9223372036854775808, 2, 0, 2, 14),
    (-1, 18446744073709551591, 0, 9223372036854775808, -2, 0, -3, 18446744073709551604),
    (-1, 18446744073709551591, -1, 9223372036854775808, -2, 0, -2, 13),
    (-1, 18446744073709551591, 0, 9223372036854775808, -1, 0, -2, 18446744073709551604),
    (-1, 18446744073709551591, -1, 9223372036854775808, -1, 0, -1, 13),
    (-1, 18446744073709551591, 0, 9223372036854775808, 0, 0, -1, 18446744073709551604),
    (-1, 18446744073709551591, -1, 9223372036854775808, 0, 0, 0, 13),
    (-1, 18446744073709551591, 0, 9223372036854775808, 1, 0, 0, 18446744073709551604),
    (-1, 18446744073709551591, -1, 9223372036854775808, 1, 0, 1, 13),
    (-1, 18446744073709551591, 0, 9223372036854775808, 2, 0, 1, 18446744073709551604),
    (-1, 18446744073709551591, -1, 9223372036854775808, 2, 0, 2, 13),
    (-1, 18446744073709551593, 0, 9223372036854775808, -2, 0, -3, 18446744073709551605),
    (-1, 18446744073709551593, -1, 9223372036854775808, -2, 0, -2, 12),
    (-1, 18446744073709551593, 0, 9223372036854775808, -1, 0, -2, 18446744073709551605),
    (-1, 18446744073709551593, -1, 9223372036854775808, -1, 0, -1, 12),
    (-1, 18446744073709551593, 0, 9223372036854775808, 0, 0, -1, 18446744073709551605),
    (-1, 18446744073709551593, -1, 9223372036854775808, 0, 0, 0, 12),
    (-1, 18446744073709551593, 0, 9223372036854775808, 1, 0, 0, 18446744073709551605),
    (-1, 18446744073709551593, -1, 9223372036854775808, 1, 0, 1, 12),
    (-1, 18446744073709551593, 0, 9223372036854775808, 2, 0, 1, 18446744073709551605),
    (-1, 18446744073709551593, -1, 9223372036854775808, 2, 0, 2, 12),
    (-1, 18446744073709551595, 0, 9223372036854775808, -2, 0, -3, 18446744073709551606),
    (-1, 18446744073709551595, -1, 9223372036854775808, -2, 0, -2, 11),
    (-1, 18446744073709551595, 0, 9223372036854775808, -1, 0, -2, 18446744073709551606),
    (-1, 18446744073709551595, -1, 9223372036854775808, -1, 0, -1, 11),
    (-1, 18446744073709551595, 0, 9223372036854775808, 0, 0, -1, 18446744073709551606),
    (-1, 18446744073709551595, -1, 9223372036854775808, 0, 0, 0, 11),
    (-1, 18446744073709551595, 0, 9223372036854775808, 1, 0, 0, 18446744073709551606),
    (-1, 18446744073709551595, -1, 9223372036854775808, 1, 0, 1, 11),
    (-1, 18446744073709551595, 0, 9223372036854775808, 2, 0, 1, 18446744073709551606),
    (-1, 18446744073709551595, -1, 9223372036854775808, 2, 0, 2, 11),
    (-1, 18446744073709551597, 0, 9223372036854775808, -2, 0, -3, 18446744073709551607),
    (-1, 18446744073709551597, -1, 9223372036854775808, -2, 0, -2, 10),
    (-1, 18446744073709551597, 0, 9223372036854775808, -1, 0, -2, 18446744073709551607),
    (-1, 18446744073709551597, -1, 9223372036854775808, -1, 0, -1, 10),
    (-1, 18446744073709551597, 0, 9223372036854775808, 0, 0, -1, 18446744073709551607),
    (-1, 18446744073709551597, -1, 9223372036854775808, 0, 0, 0, 10),
    (-1, 18446744073709551597, 0, 9223372036854775808, 1, 0, 0, 18446744073709551607),
    (-1, 18446744073709551597, -1, 9223372036854775808, 1, 0, 1, 10),
    (-1, 18446744073709551597, 0, 9223372036854775808, 2, 0, 1, 18446744073709551607),
    (-1, 18446744073709551597, -1, 9223372036854775808, 2, 0, 2, 10),
    (-1, 18446744073709551599, 0, 9223372036854775808, -2, 0, -3, 18446744073709551608),
    (-1, 18446744073709551599, -1, 9223372036854775808, -2, 0, -2, 9),
    (-1, 18446744073709551599, 0, 9223372036854775808, -1, 0, -2, 18446744073709551608),
    (-1, 18446744073709551599, -1, 9223372036854775808, -1, 0, -1, 9),
    (-1, 18446744073709551599, 0, 9223372036854775808, 0, 0, -1, 18446744073709551608),
    (-1, 18446744073709551599, -1, 9223372036854775808, 0, 0, 0, 9),
    (-1, 18446744073709551599, 0, 9223372036854775808, 1, 0, 0, 18446744073709551608),
    (-1, 18446744073709551599, -1, 9223372036854775808, 1, 0, 1, 9),
    (-1, 18446744073709551599, 0, 9223372036854775808, 2, 0, 1, 18446744073709551608),
    (-1, 18446744073709551599, -1, 9223372036854775808, 2, 0, 2, 9),
    (-1, 18446744073709551601, 0, 9223372036854775808, -2, 0, -3, 18446744073709551609),
    (-1, 18446744073709551601, -1, 9223372036854775808, -2, 0, -2, 8),
    (-1, 18446744073709551601, 0, 9223372036854775808, -1, 0, -2, 18446744073709551609),
    (-1, 18446744073709551601, -1, 9223372036854775808, -1, 0, -1, 8),
    (-1, 18446744073709551601, 0, 9223372036854775808, 0, 0, -1, 18446744073709551609),
    (-1, 18446744073709551601, -1, 9223372036854775808, 0, 0, 0, 8),
    (-1, 18446744073709551601, 0, 9223372036854775808, 1, 0, 0, 18446744073709551609),
    (-1, 18446744073709551601, -1, 9223372036854775808, 1, 0, 1, 8),
    (-1, 18446744073709551601, 0, 9223372036854775808, 2, 0, 1, 18446744073709551609),
    (-1, 18446744073709551601, -1, 9223372036854775808, 2, 0, 2, 8),
    (-1, 18446744073709551603, 0, 9223372036854775808, -2, 0, -3, 18446744073709551610),
    (-1, 18446744073709551603, -1, 9223372036854775808, -2, 0, -2, 7),
    (-1, 18446744073709551603, 0, 9223372036854775808, -1, 0, -2, 18446744073709551610),
    (-1, 18446744073709551603, -1, 9223372036854775808, -1, 0, -1, 7),
    (-1, 18446744073709551603, 0, 9223372036854775808, 0, 0, -1, 18446744073709551610),
    (-1, 18446744073709551603, -1, 9223372036854775808, 0, 0, 0, 7),
    (-1, 18446744073709551603, 0, 9223372036854775808, 1, 0, 0, 18446744073709551610),
    (-1, 18446744073709551603, -1, 9223372036854775808, 1, 0, 1, 7),
    (-1, 18446744073709551603, 0, 9223372036854775808, 2, 0, 1, 18446744073709551610),
    (-1, 18446744073709551603, -1, 9223372036854775808, 2, 0, 2, 7),
    (-1, 18446744073709551605, 0, 9223372036854775808, -2, 0, -3, 18446744073709551611),
    (-1, 18446744073709551605, -1, 9223372036854775808, -2, 0, -2, 6),
    (-1, 18446744073709551605, 0, 9223372036854775808, -1, 0, -2, 18446744073709551611),
    (-1, 18446744073709551605, -1, 9223372036854775808, -1, 0, -1, 6),
    (-1, 18446744073709551605, 0, 9223372036854775808, 0, 0, -1, 18446744073709551611),
    (-1, 18446744073709551605, -1, 9223372036854775808, 0, 0, 0, 6),
    (-1, 18446744073709551605, 0, 9223372036854775808, 1, 0, 0, 18446744073709551611),
    (-1, 18446744073709551605, -1, 9223372036854775808, 1, 0, 1, 6),
    (-1, 18446744073709551605, 0, 9223372036854775808, 2, 0, 1, 18446744073709551611),
    (-1, 18446744073709551605, -1, 9223372036854775808, 2, 0, 2, 6),
    (-1, 18446744073709551607, 0, 9223372036854775808, -2, 0, -3, 18446744073709551612),
    (-1, 18446744073709551607, -1, 9223372036854775808, -2, 0, -2, 5),
    (-1, 18446744073709551607, 0, 9223372036854775808, -1, 0, -2, 18446744073709551612),
    (-1, 18446744073709551607, -1, 9223372036854775808, -1, 0, -1, 5),
    (-1, 18446744073709551607, 0, 9223372036854775808, 0, 0, -1, 18446744073709551612),
    (-1, 18446744073709551607, -1, 9223372036854775808, 0, 0, 0, 5),
    (-1, 18446744073709551607, 0, 9223372036854775808, 1, 0, 0, 18446744073709551612),
    (-1, 18446744073709551607, -1, 9223372036854775808, 1, 0, 1, 5),
    (-1, 18446744073709551607, 0, 9223372036854775808, 2, 0, 1, 18446744073709551612),
    (-1, 18446744073709551607, -1, 9223372036854775808, 2, 0, 2, 5),
    (-1, 18446744073709551609, 0, 9223372036854775808, -2, 0, -3, 18446744073709551613),
    (-1, 18446744073709551609, -1, 9223372036854775808, -2, 0, -2, 4),
    (-1, 18446744073709551609, 0, 9223372036854775808, -1, 0, -2, 18446744073709551613),
    (-1, 18446744073709551609, -1, 9223372036854775808, -1, 0, -1, 4),
    (-1, 18446744073709551609, 0, 9223372036854775808, 0, 0, -1, 18446744073709551613),
    (-1, 18446744073709551609, -1, 9223372036854775808, 0, 0, 0, 4),
    (-1, 18446744073709551609, 0, 9223372036854775808, 1, 0, 0, 18446744073709551613),
    (-1, 18446744073709551609, -1, 9223372036854775808, 1, 0, 1, 4),
    (-1, 18446744073709551609, 0, 9223372036854775808, 2, 0, 1, 18446744073709551613),
    (-1, 18446744073709551609, -1, 9223372036854775808, 2, 0, 2, 4),
    (-1, 18446744073709551611, 0, 9223372036854775808, -2, 0, -3, 18446744073709551614),
    (-1, 18446744073709551611, -1, 9223372036854775808, -2, 0, -2, 3),
    (-1, 18446744073709551611, 0, 9223372036854775808, -1, 0, -2, 18446744073709551614),
    (-1, 18446744073709551611, -1, 9223372036854775808, -1, 0, -1, 3),
    (-1, 18446744073709551611, 0, 9223372036854775808, 0, 0, -1, 18446744073709551614),
    (-1, 18446744073709551611, -1, 9223372036854775808, 0, 0, 0, 3),
    (-1, 18446744073709551611, 0, 9223372036854775808, 1, 0, 0, 18446744073709551614),
    (-1, 18446744073709551611, -1, 9223372036854775808, 1, 0, 1, 3),
    (-1, 18446744073709551611, 0, 9223372036854775808, 2, 0, 1, 18446744073709551614),
    (-1, 18446744073709551611, -1, 9223372036854775808, 2, 0, 2, 3),
    (-1, 18446744073709551613, 0, 9223372036854775808, -2, 0, -3, 18446744073709551615),
    (-1, 18446744073709551613, -1, 9223372036854775808, -2, 0, -2, 2),
    (-1, 18446744073709551613, 0, 9223372036854775808, -1, 0, -2, 18446744073709551615),
    (-1, 18446744073709551613, -1, 9223372036854775808, -1, 0, -1, 2),
    (-1, 18446744073709551613, 0, 9223372036854775808, 0, 0, -1, 18446744073709551615),
    (-1, 18446744073709551613, -1, 9223372036854775808, 0, 0, 0, 2),
    (-1, 18446744073709551613, 0, 9223372036854775808, 1, 0, 0, 18446744073709551615),
    (-1, 18446744073709551613, -1, 9223372036854775808, 1, 0, 1, 2),
    (-1, 18446744073709551613, -1, 9223372036854775808, 2, 0, 2, 2),
    (-1, 18446744073709551615, 0, 9223372036854775808, -2, 0, -2, 0),
    (-1, 18446744073709551615, -1, 9223372036854775808, -2, 0, -2, 1),
    (-1, 18446744073709551615, 0, 9223372036854775808, -1, 0, -1, 0),
    (-1, 18446744073709551615, -1, 9223372036854775808, -1, 0, -1, 1),
    (-1, 18446744073709551615, 0, 9223372036854775808, 0, 0, 0, 0),
    (-1, 18446744073709551615, -1, 9223372036854775808, 0, 0, 0, 1),
    (-1, 18446744073709551615, 0, 9223372036854775808, 1, 0, 1, 0),
    (-1, 18446744073709551615, -1, 9223372036854775808, 1, 0, 1, 1),
    (-1, 18446744073709551615, 0, 9223372036854775808, 2, 0, 2, 0),
    (-1, 18446744073709551615, -1, 9223372036854775808, 2, 0, 2, 1),
    (0, 1, 0, 9223372036854775808, -2, 0, -2, 1),
    (0, 1, -1, 9223372036854775808, -2, 0, -2, 0),
    (0, 1, 0, 9223372036854775808, -1, 0, -1, 1),
    (0, 1, -1, 9223372036854775808, -1, 0, -1, 0),
    (0, 1, 0, 9223372036854775808, 0, 0, 0, 1),
    (0, 1, -1, 9223372036854775808, 0, 0, 0, 0),
    (0, 1, 0, 9223372036854775808, 1, 0, 1, 1),
    (0, 1, -1, 9223372036854775808, 1, 0, 1, 0),
    (0, 1, 0, 9223372036854775808, 2, 0, 2, 1),
    (0, 1, -1, 9223372036854775808, 2, 0, 2, 0),
    (0, 3, -1, 9223372036854775808, -2, 0, -3, 18446744073709551615),
    (0, 3, 0, 9223372036854775808, -1, 0, -1, 2),
    (0, 3, -1, 9223372036854775808, -1, 0, -2, 18446744073709551615),
    (0, 3, 0, 9223372036854775808, 0, 0, 0, 2),
    (0, 3, -1, 9223372036854775808, 0, 0, -1, 18446744073709551615),
    (0, 3, 0, 9223372036854775808, 1, 0, 1, 2),
    (0, 3, -1, 9223372036854775808, 1, 0, 0, 18446744073709551615),
    (0, 3, 0, 9223372036854775808, 2, 0, 2, 2),
    (0, 3, -1, 9223372036854775808, 2, 0, 1, 18446744073709551615),
    (0, 5, 0, 9223372036854775808, -2, 0, -2, 3),
    (0, 5, -1, 9223372036854775808, -2, 0, -3, 18446744073709551614),
    (0, 5, 0, 9223372036854775808, -1, 0, -1, 3),
    (0, 5, -1, 9223372036854775808, -1, 0, -2, 18446744073709551614),
    (0, 5, 0, 9223372036854775808, 0, 0, 0, 3),
    (0, 5, -1, 9223372036854775808, 0, 0, -1, 18446744073709551614),
    (0, 5, 0, 9223372036854775808, 1, 0, 1, 3),
    (0, 5, -1, 9223372036854775808, 1, 0, 0, 18446744073709551614),
    (0, 5, 0, 9223372036854775808, 2, 0, 2, 3),
    (0, 5, -1, 9223372036854775808, 2, 0, 1, 18446744073709551614),
    (0, 7, 0, 9223372036854775808, -2, 0, -2, 4),
    (0, 7, -1, 9223372036854775808, -2, 0, -3, 18446744073709551613),
    (0, 7, 0, 9223372036854775808, -1, 0, -1, 4),
    (0, 7, -1, 9223372036854775808, -1, 0, -2, 18446744073709551613),
    (0, 7, 0, 9223372036854775808, 0, 0, 0, 4),
    (0, 7, -1, 9223372036854775808, 0, 0, -1, 18446744073709551613),
    (0, 7, 0, 9223372036854775808, 1, 0, 1, 4),
    (0, 7, -1, 9223372036854775808, 1, 0, 0, 18446744073709551613),
    (0, 7, 0, 9223372036854775808, 2, 0, 2, 4),
    (0, 7, -1, 9223372036854775808, 2, 0, 1, 18446744073709551613),
    (0, 9, 0, 9223372036854775808, -2, 0, -2, 5),
    (0, 9, -1, 9223372036854775808, -2, 0, -3, 18446744073709551612),
    (0, 9, 0, 9223372036854775808, -1, 0, -1, 5),
    (0, 9, -1, 9223372036854775808, -1, 0, -2, 18446744073709551612),
    (0, 9, 0, 9223372036854775808, 0, 0, 0, 5),
    (0, 9, -1, 9223372036854775808, 0, 0, -1, 18446744073709551612),
    (0, 9, 0, 9223372036854775808, 1, 0, 1, 5),
    (0, 9, -1, 9223372036854775808, 1, 0, 0, 18446744073709551612),
    (0, 9, 0, 9223372036854775808, 2, 0, 2, 5),
    (0, 9, -1, 9223372036854775808, 2, 0, 1, 18446744073709551612),
    (0, 11, 0, 9223372036854775808, -2, 0, -2, 6),
    (0, 11, -1, 9223372036854775808, -2, 0, -3, 18446744073709551611),
    (0, 11, 0, 9223372036854775808, -1, 0, -1, 6),
    (0, 11, -1, 9223372036854775808, -1, 0, -2, 18446744073709551611),
    (0, 11, 0, 9223372036854775808, 0, 0, 0, 6),
    (0, 11, -1, 9223372036854775808, 0, 0, -1, 18446744073709551611),
    (0, 11, 0, 9223372036854775808, 1, 0, 1, 6),
    (0, 11, -1, 9223372036854775808, 1, 0, 0, 18446744073709551611),
    (0, 11, 0, 9223372036854775808, 2, 0, 2, 6),
    (0, 11, -1, 9223372036854775808, 2, 0, 1, 18446744073709551611),
    (0, 13, 0, 9223372036854775808, -2, 0, -2, 7),
    (0, 13, -1, 9223372036854775808, -2, 0, -3, 18446744073709551610),
    (0, 13, 0, 9223372036854775808, -1, 0, -1, 7),
    (0, 13, -1, 9223372036854775808, -1, 0, -2, 18446744073709551610),
    (0, 13, 0, 9223372036854775808, 0, 0, 0, 7),
    (0, 13, -1, 9223372036854775808, 0, 0, -1, 18446744073709551610),
    (0, 13, 0, 9223372036854775808, 1, 0, 1, 7),
    (0, 13, -1, 9223372036854775808, 1, 0, 0, 18446744073709551610),
    (0, 13, 0, 9223372036854775808, 2, 0, 2, 7),
    (0, 13, -1, 9223372036854775808, 2, 0, 1, 18446744073709551610),
    (0, 15, 0, 9223372036854775808, -2, 0, -2, 8),
    (0, 15, -1, 9223372036854775808, -2, 0, -3, 18446744073709551609),
    (0, 15, 0, 9223372036854775808, -1, 0, -1, 8),
    (0, 15, -1, 9223372036854775808, -1, 0, -2, 18446744073709551609),
    (0, 15, 0, 9223372036854775808, 0, 0, 0, 8),
    (0, 15, -1, 9223372036854775808, 0, 0, -1, 18446744073709551609),
    (0, 15, 0, 9223372036854775808, 1, 0, 1, 8),
    (0, 15, -1, 9223372036854775808, 1, 0, 0, 18446744073709551609),
    (0, 15, 0, 9223372036854775808, 2, 0, 2, 8),
    (0, 15, -1, 9223372036854775808, 2, 0, 1, 18446744073709551609),
    (0, 17, 0, 9223372036854775808, -2, 0, -2, 9),
    (0, 17, -1, 9223372036854775808, -2, 0, -3, 18446744073709551608),
    (0, 17, 0, 9223372036854775808, -1, 0, -1, 9),
    (0, 17, -1, 9223372036854775808, -1, 0, -2, 18446744073709551608),
    (0, 17, 0, 9223372036854775808, 0, 0, 0, 9),
    (0, 17, -1, 9223372036854775808, 0, 0, -1, 18446744073709551608),
    (0, 17, 0, 9223372036854775808, 1, 0, 1, 9),
    (0, 17, -1, 9223372036854775808, 1, 0, 0, 18446744073709551608),
    (0, 17, 0, 9223372036854775808, 2, 0, 2, 9),
    (0, 17, -1, 9223372036854775808, 2, 0, 1, 18446744073709551608),
    (0, 19, 0, 9223372036854775808, -2, 0, -2, 10),
    (0, 19, -1, 9223372036854775808, -2, 0, -3, 18446744073709551607),
    (0, 19, 0, 9223372036854775808, -1, 0, -1, 10),
    (0, 19, -1, 9223372036854775808, -1, 0, -2, 18446744073709551607),
    (0, 19, 0, 9223372036854775808, 0, 0, 0, 10),
    (0, 19, -1, 9223372036854775808, 0, 0, -1, 18446744073709551607),
    (0, 19, 0, 9223372036854775808, 1, 0, 1, 10),
    (0, 19, -1, 9223372036854775808, 1, 0, 0, 18446744073709551607),
    (0, 19, 0, 9223372036854775808, 2, 0, 2, 10),
    (0, 19, -1, 9223372036854775808, 2, 0, 1, 18446744073709551607),
    (0, 21, 0, 9223372036854775808, -2, 0, -2, 11),
    (0, 21, -1, 9223372036854775808, -2, 0, -3, 18446744073709551606),
    (0, 21, 0, 9223372036854775808, -1, 0, -1, 11),
    (0, 21, -1, 9223372036854775808, -1, 0, -2, 18446744073709551606),
    (0, 21, 0, 9223372036854775808, 0, 0, 0, 11),
    (0, 21, -1, 9223372036854775808, 0, 0, -1, 18446744073709551606),
    (0, 21, 0, 9223372036854775808, 1, 0, 1, 11),
    (0, 21, -1, 9223372036854775808, 1, 0, 0, 18446744073709551606),
    (0, 21, 0, 9223372036854775808, 2, 0, 2, 11),
    (0, 21, -1, 9223372036854775808, 2, 0, 1, 18446744073709551606),
    (0, 23, 0, 9223372036854775808, -2, 0, -2, 12),
    (0, 23, -1, 9223372036854775808, -2, 0, -3, 18446744073709551605),
    (0, 23, 0, 9223372036854775808, -1, 0, -1, 12),
    (0, 23, -1, 9223372036854775808, -1, 0, -2, 18446744073709551605),
    (0, 23, 0, 9223372036854775808, 0, 0, 0, 12),
    (0, 23, -1, 9223372036854775808, 0, 0, -1, 18446744073709551605),
    (0, 23, 0, 9223372036854775808, 1, 0, 1, 12),
    (0, 23, -1, 9223372036854775808, 1, 0, 0, 18446744073709551605),
    (0, 23, 0, 9223372036854775808, 2, 0, 2, 12),
    (0, 23, -1, 9223372036854775808, 2, 0, 1, 18446744073709551605),
    (0, 25, 0, 9223372036854775808, -2, 0, -2, 13),
    (0, 25, -1, 9223372036854775808, -2, 0, -3, 18446744073709551604),
    (0, 25, 0, 9223372036854775808, -1, 0, -1, 13),
    (0, 25, -1, 9223372036854775808, -1, 0, -2, 18446744073709551604),
    (0, 25, 0, 9223372036854775808, 0, 0, 0, 13),
    (0, 25, -1, 9223372036854775808, 0, 0, -1, 18446744073709551604),
    (0, 25, 0, 9223372036854775808, 1, 0, 1, 13),
    (0, 25, -1, 9223372036854775808, 1, 0, 0, 18446744073709551604),
    (0, 25, 0, 9223372036854775808, 2, 0, 2, 13),
    (0, 25, -1, 9223372036854775808, 2, 0, 1, 18446744073709551604),
    (0, 27, 0, 9223372036854775808, -2, 0, -2, 14),
    (0, 27, -1, 9223372036854775808, -2, 0, -3, 18446744073709551603),
    (0, 27, 0, 9223372036854775808, -1, 0, -1, 14),
    (0, 27, -1, 9223372036854775808, -1, 0, -2, 18446744073709551603),
    (0, 27, 0, 9223372036854775808, 0, 0, 0, 14),
    (0, 27, -1, 9223372036854775808, 0, 0, -1, 18446744073709551603),
    (0, 27, 0, 9223372036854775808, 1, 0, 1, 14),
    (0, 27, -1, 9223372036854775808, 1, 0, 0, 18446744073709551603),
    (0, 27, 0, 9223372036854775808, 2, 0, 2, 14),
    (0, 27, -1, 9223372036854775808, 2, 0, 1, 18446744073709551603),
    (0, 29, 0, 9223372036854775808, -2, 0, -2, 15),
    (0, 29, -1, 9223372036854775808, -2, 0, -3, 18446744073709551602),
    (0, 29, 0, 9223372036854775808, -1, 0, -1, 15),
    (0, 29, -1, 9223372036854775808, -1, 0, -2, 18446744073709551602),
    (0, 29, 0, 9223372036854775808, 0, 0, 0, 15),
    (0, 29, -1, 9223372036854775808, 0, 0, -1, 18446744073709551602),
    (0, 29, 0, 9223372036854775808, 1, 0, 1, 15),
    (0, 29, -1, 9223372036854775808, 1, 0, 0, 18446744073709551602),
    (0, 29, 0, 9223372036854775808, 2, 0, 2, 15),
    (0, 29, -1, 9223372036854775808, 2, 0, 1, 18446744073709551602),
    (0, 31, 0, 9223372036854775808, -2, 0, -2, 16),
    (0, 31, -1, 9223372036854775808, -2, 0, -3, 18446744073709551601),
    (0, 31, 0, 9223372036854775808, -1, 0, -1, 16),
    (0, 31, -1, 9223372036854775808, -1, 0, -2, 18446744073709551601),
    (0, 31, 0, 9223372036854775808, 0, 0, 0, 16),
    (0, 31, -1, 9223372036854775808, 0, 0, -1, 18446744073709551601),
    (0, 31, 0, 9223372036854775808, 1, 0, 1, 16),
    (0, 31, -1, 9223372036854775808, 1, 0, 0, 18446744073709551601),
    (0, 31, 0, 9223372036854775808, 2, 0, 2, 16),
    (0, 31, -1, 9223372036854775808, 2, 0, 1, 18446744073709551601),
    (0, 33, 0, 9223372036854775808, -2, 0, -2, 17),
    (0, 33, -1, 9223372036854775808, -2, 0, -3, 18446744073709551600),
    (0, 33, 0, 9223372036854775808, -1, 0, -1, 17),
    (0, 33, -1, 9223372036854775808, -1, 0, -2, 18446744073709551600),
    (0, 33, 0, 9223372036854775808, 0, 0, 0, 17),
    (0, 33, -1, 9223372036854775808, 0, 0, -1, 18446744073709551600),
    (0, 33, 0, 9223372036854775808, 1, 0, 1, 17),
    (0, 33, -1, 9223372036854775808, 1, 0, 0, 18446744073709551600),
    (0, 33, 0, 9223372036854775808, 2, 0, 2, 17),
    (0, 33, -1, 9223372036854775808, 2, 0, 1, 18446744073709551600),
    (0, 35, 0, 9223372036854775808, -2, 0, -2, 18),
    (0, 35, -1, 9223372036854775808, -2, 0, -3, 18446744073709551599),
    (0, 35, 0, 9223372036854775808, -1, 0, -1, 18),
    (0, 35, -1, 9223372036854775808, -1, 0, -2, 18446744073709551599),
    (0, 35, 0, 9223372036854775808, 0, 0, 0, 18),
    (0, 35, -1, 9223372036854775808, 0, 0, -1, 18446744073709551599),
    (0, 35, 0, 9223372036854775808, 1, 0, 1, 18),
    (0, 35, -1, 9223372036854775808, 1, 0, 0, 18446744073709551599),
    (0, 35, 0, 9223372036854775808, 2, 0, 2, 18),
    (0, 35, -1, 9223372036854775808, 2, 0, 1, 18446744073709551599),
    (0, 37, 0, 9223372036854775808, -2, 0, -2, 19),
    (0, 37, -1, 9223372036854775808, -2, 0, -3, 18446744073709551598),
    (0, 37, 0, 9223372036854775808, -1, 0, -1, 19),
    (0, 37, -1, 9223372036854775808, -1, 0, -2, 18446744073709551598),
    (0, 37, 0, 9223372036854775808, 0, 0, 0, 19),
    (0, 37, -1, 9223372036854775808, 0, 0, -1, 18446744073709551598),
    (0, 37, 0, 9223372036854775808, 1, 0, 1, 19),
    (0, 37, -1, 9223372036854775808, 1, 0, 0, 18446744073709551598),
    (0, 37, 0, 9223372036854775808, 2, 0, 2, 19),
    (0, 37, -1, 9223372036854775808, 2, 0, 1, 18446744073709551598),
    (0, 39, 0, 9223372036854775808, -2, 0, -2, 20),
    (0, 39, -1, 9223372036854775808, -2, 0, -3, 18446744073709551597),
    (0, 39, 0, 9223372036854775808, -1, 0, -1, 20),
    (0, 39, -1, 9223372036854775808, -1, 0, -2, 18446744073709551597),
    (0, 39, 0, 9223372036854775808, 0, 0, 0, 20),
    (0, 39, -1, 9223372036854775808, 0, 0, -1, 18446744073709551597),
    (0, 39, 0, 9223372036854775808, 1, 0, 1, 20),
    (0, 39, -1, 9223372036854775808, 1, 0, 0, 18446744073709551597),
    (0, 39, 0, 9223372036854775808, 2, 0, 2, 20),
    (0, 39, -1, 9223372036854775808, 2, 0, 1, 18446744073709551597),
    (0, 41, 0, 9223372036854775808, -2, 0, -2, 21),
    (0, 41, -1, 9223372036854775808, -2, 0, -3, 18446744073709551596),
    (0, 41, 0, 9223372036854775808, -1, 0, -1, 21),
    (0, 41, -1, 9223372036854775808, -1, 0, -2, 18446744073709551596),
    (0, 41, 0, 9223372036854775808, 0, 0, 0, 21),
    (0, 41, -1, 9223372036854775808, 0, 0, -1, 18446744073709551596),
    (0, 41, 0, 9223372036854775808, 1, 0, 1, 21),
    (0, 41, -1, 9223372036854775808, 1, 0, 0, 18446744073709551596),
    (0, 41, 0, 9223372036854775808, 2, 0, 2, 21),
    (0, 41, -1, 9223372036854775808, 2, 0, 1, 18446744073709551596),
    (0, 43, 0, 9223372036854775808, -2, 0, -2, 22),
    (0, 43, -1, 9223372036854775808, -2, 0, -3, 18446744073709551595),
    (0, 43, 0, 9223372036854775808, -1, 0, -1, 22),
    (0, 43, -1, 9223372036854775808, -1, 0, -2, 18446744073709551595),
    (0, 43, 0, 9223372036854775808, 0, 0, 0, 22),
    (0, 43, -1, 9223372036854775808, 0, 0, -1, 18446744073709551595),
    (0, 43, 0, 9223372036854775808, 1, 0, 1, 22),
    (0, 43, -1, 9223372036854775808, 1, 0, 0, 18446744073709551595),
    (0, 43, 0, 9223372036854775808, 2, 0, 2, 22),
    (0, 43, -1, 9223372036854775808, 2, 0, 1, 18446744073709551595),
    (0, 45, 0, 9223372036854775808, -2, 0, -2, 23),
    (0, 45, -1, 9223372036854775808, -2, 0, -3, 18446744073709551594),
    (0, 45, 0, 9223372036854775808, -1, 0, -1, 23),
    (0, 45, -1, 9223372036854775808, -1, 0, -2, 18446744073709551594),
    (0, 45, 0, 9223372036854775808, 0, 0, 0, 23),
    (0, 45, -1, 9223372036854775808, 0, 0, -1, 18446744073709551594),
    (0, 45, 0, 9223372036854775808, 1, 0, 1, 23),
    (0, 45, -1, 9223372036854775808, 1, 0, 0, 18446744073709551594),
    (0, 45, 0, 9223372036854775808, 2, 0, 2, 23),
    (0, 45, -1, 9223372036854775808, 2, 0, 1, 18446744073709551594),
    (0, 47, 0, 9223372036854775808, -2, 0, -2, 24),
    (0, 47, -1, 9223372036854775808, -2, 0, -3, 18446744073709551593),
    (0, 47, 0, 9223372036854775808, -1, 0, -1, 24),
    (0, 47, -1, 9223372036854775808, -1, 0, -2, 18446744073709551593),
    (0, 47, 0, 9223372036854775808, 0, 0, 0, 24),
    (0, 47, -1, 9223372036854775808, 0, 0, -1, 18446744073709551593),
    (0, 47, 0, 9223372036854775808, 1, 0, 1, 24),
    (0, 47, -1, 9223372036854775808, 1, 0, 0, 18446744073709551593),
    (0, 47, 0, 9223372036854775808, 2, 0, 2, 24),
    (0, 47, -1, 9223372036854775808, 2, 0, 1, 18446744073709551593),
    (0, 49, 0, 9223372036854775808, -2, 0, -2, 25),
    (0, 49, -1, 9223372036854775808, -2, 0, -3, 18446744073709551592),
    (0, 49, 0, 9223372036854775808, -1, 0, -1, 25),
    (0, 49, -1, 9223372036854775808, -1, 0, -2, 18446744073709551592),
    (0, 49, 0, 9223372036854775808, 0, 0, 0, 25),
    (0, 49, -1, 9223372036854775808, 0, 0, -1, 18446744073709551592),
    (0, 49, 0, 9223372036854775808, 1, 0, 1, 25),
    (0, 49, -1, 9223372036854775808, 1, 0, 0, 18446744073709551592),
    (0, 49, 0, 9223372036854775808, 2, 0, 2, 25),
    (0, 49, -1, 9223372036854775808, 2, 0, 1, 18446744073709551592),
    (0, 51, 0, 9223372036854775808, -2, 0, -2, 26),
    (0, 51, -1, 9223372036854775808, -2, 0, -3, 18446744073709551591),
    (0, 51, 0, 9223372036854775808, -1, 0, -1, 26),
    (0, 51, -1, 9223372036854775808, -1, 0, -2, 18446744073709551591),
    (0, 51, 0, 9223372036854775808, 0, 0, 0, 26),
    (0, 51, -1, 9223372036854775808, 0, 0, -1, 18446744073709551591),
    (0, 51, 0, 9223372036854775808, 1, 0, 1, 26),
    (0, 51, -1, 9223372036854775808, 1, 0, 0, 18446744073709551591),
    (0, 51, 0, 9223372036854775808, 2, 0, 2, 26),
    (0, 51, -1, 9223372036854775808, 2, 0, 1, 18446744073709551591),
    (0, 53, 0, 9223372036854775808, -2, 0, -2, 27),
    (0, 53, -1, 9223372036854775808, -2, 0, -3, 18446744073709551590),
    (0, 53, 0, 9223372036854775808, -1, 0, -1, 27),
    (0, 53, -1, 9223372036854775808, -1, 0, -2, 18446744073709551590),
    (0, 53, 0, 9223372036854775808, 0, 0, 0, 27),
    (0, 53, -1, 9223372036854775808, 0, 0, -1, 18446744073709551590),
    (0, 53, 0, 9223372036854775808, 1, 0, 1, 27),
    (0, 53, -1, 9223372036854775808, 1, 0, 0, 18446744073709551590),
    (0, 53, 0, 9223372036854775808, 2, 0, 2, 27),
    (0, 53, -1, 9223372036854775808, 2, 0, 1, 18446744073709551590),
    (0, 55, 0, 9223372036854775808, -2, 0, -2, 28),
    (0, 55, -1, 9223372036854775808, -2, 0, -3, 18446744073709551589),
    (0, 55, 0, 9223372036854775808, -1, 0, -1, 28),
    (0, 55, -1, 9223372036854775808, -1, 0, -2, 18446744073709551589),
    (0, 55, 0, 9223372036854775808, 0, 0, 0, 28),
    (0, 55, -1, 9223372036854775808, 0, 0, -1, 18446744073709551589),
    (0, 55, 0, 9223372036854775808, 1, 0, 1, 28),
    (0, 55, -1, 9223372036854775808, 1, 0, 0, 18446744073709551589),
    (0, 55, 0, 9223372036854775808, 2, 0, 2, 28),
    (0, 55, -1, 9223372036854775808, 2, 0, 1, 18446744073709551589),
    (0, 57, 0, 9223372036854775808, -2, 0, -2, 29),
    (0, 57, -1, 9223372036854775808, -2, 0, -3, 18446744073709551588),
    (0, 57, 0, 9223372036854775808, -1, 0, -1, 29),
    (0, 57, -1, 9223372036854775808, -1, 0, -2, 18446744073709551588),
    (0, 57, 0, 9223372036854775808, 0, 0, 0, 29),
    (0, 57, -1, 9223372036854775808, 0, 0, -1, 18446744073709551588),
    (0, 57, 0, 9223372036854775808, 1, 0, 1, 29),
    (0, 57, -1, 9223372036854775808, 1, 0, 0, 18446744073709551588),
    (0, 57, 0, 9223372036854775808, 2, 0, 2, 29),
    (0, 57, -1, 9223372036854775808, 2, 0, 1, 18446744073709551588),
    (0, 59, 0, 9223372036854775808, -2, 0, -2, 30),
    (0, 59, -1, 9223372036854775808, -2, 0, -3, 18446744073709551587),
    (0, 59, 0, 9223372036854775808, -1, 0, -1, 30),
    (0, 59, -1, 9223372036854775808, -1, 0, -2, 18446744073709551587),
    (0, 59, 0, 9223372036854775808, 0, 0, 0, 30),
    (0, 59, -1, 9223372036854775808, 0, 0, -1, 18446744073709551587),
    (0, 59, 0, 9223372036854775808, 1, 0, 1, 30),
    (0, 59, -1, 9223372036854775808, 1, 0, 0, 18446744073709551587),
    (0, 59, 0, 9223372036854775808, 2, 0, 2, 30),
    (0, 59, -1, 9223372036854775808, 2, 0, 1, 18446744073709551587),
    (0, 61, 0, 9223372036854775808, -2, 0, -2, 31),
    (0, 61, -1, 9223372036854775808, -2, 0, -3, 18446744073709551586),
    (0, 61, 0, 9223372036854775808, -1, 0, -1, 31),
    (0, 61, -1, 9223372036854775808, -1, 0, -2, 18446744073709551586),
    (0, 61, 0, 9223372036854775808, 0, 0, 0, 31),
    (0, 61, -1, 9223372036854775808, 0, 0, -1, 18446744073709551586),
    (0, 61, 0, 9223372036854775808, 1, 0, 1, 31),
    (0, 61, -1, 9223372036854775808, 1, 0, 0, 18446744073709551586),
    (0, 61, 0, 9223372036854775808, 2, 0, 2, 31),
    (0, 61, -1, 9223372036854775808, 2, 0, 1, 18446744073709551586),
    (0, 63, 0, 9223372036854775808, -2, 0, -2, 32),
    (0, 63, -1, 9223372036854775808, -2, 0, -3, 18446744073709551585),
    (0, 63, 0, 9223372036854775808, -1, 0, -1, 32),
    (0, 63, -1, 9223372036854775808, -1, 0, -2, 18446744073709551585),
    (0, 63, 0, 9223372036854775808, 0, 0, 0, 32),
    (0, 63, -1, 9223372036854775808, 0, 0, -1, 18446744073709551585),
    (0, 63, 0, 9223372036854775808, 1, 0, 1, 32),
    (0, 63, -1, 9223372036854775808, 1, 0, 0, 18446744073709551585),
    (0, 63, 0, 9223372036854775808, 2, 0, 2, 32),
    (0, 63, -1, 9223372036854775808, 2, 0, 1, 18446744073709551585),
    (0, 65, 0, 9223372036854775808, -2, 0, -2, 33),
    (0, 65, -1, 9223372036854775808, -2, 0, -3, 18446744073709551584),
    (0, 65, 0, 9223372036854775808, -1, 0, -1, 33),
    (0, 65, -1, 9223372036854775808, -1, 0, -2, 18446744073709551584),
    (0, 65, 0, 9223372036854775808, 0, 0, 0, 33),
    (0, 65, -1, 9223372036854775808, 0, 0, -1, 18446744073709551584),
    (0, 65, 0, 9223372036854775808, 1, 0, 1, 33),
    (0, 65, -1, 9223372036854775808, 1, 0, 0, 18446744073709551584),
    (0, 65, 0, 9223372036854775808, 2, 0, 2, 33),
    (0, 65, -1, 9223372036854775808, 2, 0, 1, 18446744073709551584),
    (0, 67, 0, 9223372036854775808, -2, 0, -2, 34),
    (0, 67, -1, 9223372036854775808, -2, 0, -3, 18446744073709551583),
    (0, 67, 0, 9223372036854775808, -1, 0, -1, 34),
    (0, 67, -1, 9223372036854775808, -1, 0, -2, 18446744073709551583),
    (0, 67, 0, 9223372036854775808, 0, 0, 0, 34),
    (0, 67, -1, 9223372036854775808, 0, 0, -1, 18446744073709551583),
    (0, 67, 0, 9223372036854775808, 1, 0, 1, 34),
    (0, 67, -1, 9223372036854775808, 1, 0, 0, 18446744073709551583),
    (0, 67, 0, 9223372036854775808, 2, 0, 2, 34),
    (0, 67, -1, 9223372036854775808, 2, 0, 1, 18446744073709551583),
    (0, 69, 0, 9223372036854775808, -2, 0, -2, 35),
    (0, 69, -1, 9223372036854775808, -2, 0, -3, 18446744073709551582),
    (0, 69, 0, 9223372036854775808, -1, 0, -1, 35),
    (0, 69, -1, 9223372036854775808, -1, 0, -2, 18446744073709551582),
    (0, 69, 0, 9223372036854775808, 0, 0, 0, 35),
    (0, 69, -1, 9223372036854775808, 0, 0, -1, 18446744073709551582),
    (0, 69, 0, 9223372036854775808, 1, 0, 1, 35),
    (0, 69, -1, 9223372036854775808, 1, 0, 0, 18446744073709551582),
    (0, 69, 0, 9223372036854775808, 2, 0, 2, 35),
    (0, 69, -1, 9223372036854775808, 2, 0, 1, 18446744073709551582),
    (0, 71, 0, 9223372036854775808, -2, 0, -2, 36),
    (0, 71, -1, 9223372036854775808, -2, 0, -3, 18446744073709551581),
    (0, 71, 0, 9223372036854775808, -1, 0, -1, 36),
    (0, 71, -1, 9223372036854775808, -1, 0, -2, 18446744073709551581),
    (0, 71, 0, 9223372036854775808, 0, 0, 0, 36),
    (0, 71, -1, 9223372036854775808, 0, 0, -1, 18446744073709551581),
    (0, 71, 0, 9223372036854775808, 1, 0, 1, 36),
    (0, 71, -1, 9223372036854775808, 1, 0, 0, 18446744073709551581),
    (0, 71, 0, 9223372036854775808, 2, 0, 2, 36),
    (0, 71, -1, 9223372036854775808, 2, 0, 1, 18446744073709551581),
    (0, 73, 0, 9223372036854775808, -2, 0, -2, 37),
    (0, 73, -1, 9223372036854775808, -2, 0, -3, 18446744073709551580),
    (0, 73, 0, 9223372036854775808, -1, 0, -1, 37),
    (0, 73, -1, 9223372036854775808, -1, 0, -2, 18446744073709551580),
    (0, 73, 0, 9223372036854775808, 0, 0, 0, 37),
    (0, 73, -1, 9223372036854775808, 0, 0, -1, 18446744073709551580),
    (0, 73, 0, 9223372036854775808, 1, 0, 1, 37),
    (0, 73, -1, 9223372036854775808, 1, 0, 0, 18446744073709551580),
    (0, 73, 0, 9223372036854775808, 2, 0, 2, 37),
    (0, 73, -1, 9223372036854775808, 2, 0, 1, 18446744073709551580),
    (0, 75, 0, 9223372036854775808, -2, 0, -2, 38),
    (0, 75, -1, 9223372036854775808, -2, 0, -3, 18446744073709551579),
    (0, 75, 0, 9223372036854775808, -1, 0, -1, 38),
    (0, 75, -1, 9223372036854775808, -1, 0, -2, 18446744073709551579),
    (0, 75, 0, 9223372036854775808, 0, 0, 0, 38),
    (0, 75, -1, 9223372036854775808, 0, 0, -1, 18446744073709551579),
    (0, 75, 0, 9223372036854775808, 1, 0, 1, 38),
    (0, 75, -1, 9223372036854775808, 1, 0, 0, 18446744073709551579),
    (0, 75, 0, 9223372036854775808, 2, 0, 2, 38),
    (0, 75, -1, 9223372036854775808, 2, 0, 1, 18446744073709551579),
    (0, 77, 0, 9223372036854775808, -2, 0, -2, 39),
    (0, 77, -1, 9223372036854775808, -2, 0, -3, 18446744073709551578),
    (0, 77, 0, 9223372036854775808, -1, 0, -1, 39),
    (0, 77, -1, 9223372036854775808, -1, 0, -2, 18446744073709551578),
    (0, 77, 0, 9223372036854775808, 0, 0, 0, 39),
    (0, 77, -1, 9223372036854775808, 0, 0, -1, 18446744073709551578),
    (0, 77, 0, 9223372036854775808, 1, 0, 1, 39),
    (0, 77, -1, 9223372036854775808, 1, 0, 0, 18446744073709551578),
    (0, 77, 0, 9223372036854775808, 2, 0, 2, 39),
    (0, 77, -1, 9223372036854775808, 2, 0, 1, 18446744073709551578),
    (0, 79, 0, 9223372036854775808, -2, 0, -2, 40),
    (0, 79, -1, 9223372036854775808, -2, 0, -3, 18446744073709551577),
    (0, 79, 0, 9223372036854775808, -1, 0, -1, 40),
    (0, 79, -1, 9223372036854775808, -1, 0, -2, 18446744073709551577),
    (0, 79, 0, 9223372036854775808, 0, 0, 0, 40),
    (0, 79, -1, 9223372036854775808, 0, 0, -1, 18446744073709551577),
    (0, 79, 0, 9223372036854775808, 1, 0, 1, 40),
    (0, 79, -1, 9223372036854775808, 1, 0, 0, 18446744073709551577),
    (0, 79, 0, 9223372036854775808, 2, 0, 2, 40),
    (0, 79, -1, 9223372036854775808, 2, 0, 1, 18446744073709551577),
    (0, 81, 0, 9223372036854775808, -2, 0, -2, 41),
    (0, 81, -1, 9223372036854775808, -2, 0, -3, 18446744073709551576),
    (0, 81, 0, 9223372036854775808, -1, 0, -1, 41),
    (0, 81, -1, 9223372036854775808, -1, 0, -2, 18446744073709551576),
    (0, 81, 0, 9223372036854775808, 0, 0, 0, 41),
    (0, 81, -1, 9223372036854775808, 0, 0, -1, 18446744073709551576),
    (0, 81, 0, 9223372036854775808, 1, 0, 1, 41),
    (0, 81, -1, 9223372036854775808, 1, 0, 0, 18446744073709551576),
    (0, 81, 0, 9223372036854775808, 2, 0, 2, 41),
    (0, 81, -1, 9223372036854775808, 2, 0, 1, 18446744073709551576),
    (0, 83, 0, 9223372036854775808, -2, 0, -2, 42),
    (0, 83, -1, 9223372036854775808, -2, 0, -3, 18446744073709551575),
    (0, 83, 0, 9223372036854775808, -1, 0, -1, 42),
    (0, 83, -1, 9223372036854775808, -1, 0, -2, 18446744073709551575),
    (0, 83, 0, 9223372036854775808, 0, 0, 0, 42),
    (0, 83, -1, 9223372036854775808, 0, 0, -1, 18446744073709551575),
    (0, 83, 0, 9223372036854775808, 1, 0, 1, 42),
    (0, 83, -1, 9223372036854775808, 1, 0, 0, 18446744073709551575),
    (0, 83, 0, 9223372036854775808, 2, 0, 2, 42),
    (0, 83, -1, 9223372036854775808, 2, 0, 1, 18446744073709551575),
    (0, 85, 0, 9223372036854775808, -2, 0, -2, 43),
    (0, 85, -1, 9223372036854775808, -2, 0, -3, 18446744073709551574),
    (0, 85, 0, 9223372036854775808, -1, 0, -1, 43),
    (0, 85, -1, 9223372036854775808, -1, 0, -2, 18446744073709551574),
    (0, 85, 0, 9223372036854775808, 0, 0, 0, 43),
    (0, 85, -1, 9223372036854775808, 0, 0, -1, 18446744073709551574),
    (0, 85, 0, 9223372036854775808, 1, 0, 1, 43),
    (0, 85, -1, 9223372036854775808, 1, 0, 0, 18446744073709551574),
    (0, 85, 0, 9223372036854775808, 2, 0, 2, 43),
    (0, 85, -1, 9223372036854775808, 2, 0, 1, 18446744073709551574),
    (0, 87, 0, 9223372036854775808, -2, 0, -2, 44),
    (0, 87, -1, 9223372036854775808, -2, 0, -3, 18446744073709551573),
    (0, 87, 0, 9223372036854775808, -1, 0, -1, 44),
    (0, 87, -1, 9223372036854775808, -1, 0, -2, 18446744073709551573),
    (0, 87, 0, 9223372036854775808, 0, 0, 0, 44),
    (0, 87, -1, 9223372036854775808, 0, 0, -1, 18446744073709551573),
    (0, 87, 0, 9223372036854775808, 1, 0, 1, 44),
    (0, 87, -1, 9223372036854775808, 1, 0, 0, 18446744073709551573),
    (0, 87, 0, 9223372036854775808, 2, 0, 2, 44),
    (0, 87, -1, 9223372036854775808, 2, 0, 1, 18446744073709551573),
    (0, 89, 0, 9223372036854775808, -2, 0, -2, 45),
    (0, 89, -1, 9223372036854775808, -2, 0, -3, 18446744073709551572),
    (0, 89, 0, 9223372036854775808, -1, 0, -1, 45),
    (0, 89, -1, 9223372036854775808, -1, 0, -2, 18446744073709551572),
    (0, 89, 0, 9223372036854775808, 0, 0, 0, 45),
    (0, 89, -1, 9223372036854775808, 0, 0, -1, 18446744073709551572),
    (0, 89, 0, 9223372036854775808, 1, 0, 1, 45),
    (0, 89, -1, 9223372036854775808, 1, 0, 0, 18446744073709551572),
    (0, 89, 0, 9223372036854775808, 2, 0, 2, 45),
    (0, 89, -1, 9223372036854775808, 2, 0, 1, 18446744073709551572),
    (0, 91, 0, 9223372036854775808, -2, 0, -2, 46),
    (0, 91, -1, 9223372036854775808, -2, 0, -3, 18446744073709551571),
    (0, 91, 0, 9223372036854775808, -1, 0, -1, 46),
    (0, 91, -1, 9223372036854775808, -1, 0, -2, 18446744073709551571),
    (0, 91, 0, 9223372036854775808, 0, 0, 0, 46),
    (0, 91, -1, 9223372036854775808, 0, 0, -1, 18446744073709551571),
    (0, 91, 0, 9223372036854775808, 1, 0, 1, 46),
    (0, 91, -1, 9223372036854775808, 1, 0, 0, 18446744073709551571),
    (0, 91, 0, 9223372036854775808, 2, 0, 2, 46),
    (0, 91, -1, 9223372036854775808, 2, 0, 1, 18446744073709551571),
    (0, 93, 0, 9223372036854775808, -2, 0, -2, 47),
    (0, 93, -1, 9223372036854775808, -2, 0, -3, 18446744073709551570),
    (0, 93, 0, 9223372036854775808, -1, 0, -1, 47),
    (0, 93, -1, 9223372036854775808, -1, 0, -2, 18446744073709551570),
    (0, 93, 0, 9223372036854775808, 0, 0, 0, 47),
    (0, 93, -1, 9223372036854775808, 0, 0, -1, 18446744073709551570),
    (0, 93, 0, 9223372036854775808, 1, 0, 1, 47),
    (0, 93, -1, 9223372036854775808, 1, 0, 0, 18446744073709551570),
    (0, 93, 0, 9223372036854775808, 2, 0, 2, 47),
    (0, 93, -1, 9223372036854775808, 2, 0, 1, 18446744073709551570),
    (0, 95, 0, 9223372036854775808, -2, 0, -2, 48),
    (0, 95, -1, 9223372036854775808, -2, 0, -3, 18446744073709551569),
    (0, 95, 0, 9223372036854775808, -1, 0, -1, 48),
    (0, 95, -1, 9223372036854775808, -1, 0, -2, 18446744073709551569),
    (0, 95, 0, 9223372036854775808, 0, 0, 0, 48),
    (0, 95, -1, 9223372036854775808, 0, 0, -1, 18446744073709551569),
    (0, 95, 0, 9223372036854775808, 1, 0, 1, 48),
    (0, 95, -1, 9223372036854775808, 1, 0, 0, 18446744073709551569),
    (0, 95, 0, 9223372036854775808, 2, 0, 2, 48),
    (0, 95, -1, 9223372036854775808, 2, 0, 1, 18446744073709551569),
    (0, 97, 0, 9223372036854775808, -2, 0, -2, 49),
    (0, 97, -1, 9223372036854775808, -2, 0, -3, 18446744073709551568),
    (0, 97, 0, 9223372036854775808, -1, 0, -1, 49),
    (0, 97, -1, 9223372036854775808, -1, 0, -2, 18446744073709551568),
    (0, 97, 0, 9223372036854775808, 0, 0, 0, 49),
    (0, 97, -1, 9223372036854775808, 0, 0, -1, 18446744073709551568),
    (0, 97, 0, 9223372036854775808, 1, 0, 1, 49),
    (0, 97, -1, 9223372036854775808, 1, 0, 0, 18446744073709551568),
    (0, 97, 0, 9223372036854775808, 2, 0, 2, 49),
    (0, 97, -1, 9223372036854775808, 2, 0, 1, 18446744073709551568),
    (0, 99, 0, 9223372036854775808, -2, 0, -2, 50),
    (0, 99, -1, 9223372036854775808, -2, 0, -3, 18446744073709551567),
    (0, 99, 0, 9223372036854775808, -1, 0, -1, 50),
    (0, 99, -1, 9223372036854775808, -1, 0, -2, 18446744073709551567),
    (0, 99, 0, 9223372036854775808, 0, 0, 0, 50),
    (0, 99, -1, 9223372036854775808, 0, 0, -1, 18446744073709551567),
    (0, 99, 0, 9223372036854775808, 1, 0, 1, 50),
    (0, 99, -1, 9223372036854775808, 1, 0, 0, 18446744073709551567),
    (0, 99, 0, 9223372036854775808, 2, 0, 2, 50),
    (0, 99, -1, 9223372036854775808, 2, 0, 1, 18446744073709551567),
    (0, 101, 0, 9223372036854775808, -2, 0, -2, 51),
    (0, 101, -1, 9223372036854775808, -2, 0, -3, 18446744073709551566),
    (0, 101, 0, 9223372036854775808, -1, 0, -1, 51),
    (0, 101, -1, 9223372036854775808, -1, 0, -2, 18446744073709551566),
    (0, 101, 0, 9223372036854775808, 0, 0, 0, 51),
    (0, 101, -1, 9223372036854775808, 0, 0, -1, 18446744073709551566),
    (0, 101, 0, 9223372036854775808, 1, 0, 1, 51),
    (0, 101, -1, 9223372036854775808, 1, 0, 0, 18446744073709551566),
    (0, 101, 0, 9223372036854775808, 2, 0, 2, 51),
    (0, 101, -1, 9223372036854775808, 2, 0, 1, 18446744073709551566),
    (-5748851513098649166, 9852974318442595118, 4117435768998531378, 15583351850951048223, -4850913413858007521, 17504758064485475012, -9223372036854775808, 0),
    (4578735063840926945, 15238230624669787821, -3603169121648242780, 2409356361646361770, 967083112846895256, 2999148494435020747, -9223372036854775808, 0),
    (-1661107682625515135, 828731478107371104, 7906830989992417303, 14472366530245135097, -7237707128166857482, 13117013735997335910, -9223372036854775808, 0),
    (2700528731150209310, 12234303879178571703, -8466232732370577085, 854921331564700476, 4270852173441424237, 12849107496807422341, -9223372036854775808, 0),
    (-8233553971826089048, 11802061886639797602, 8864202902810812612, 10426526345917310947, -3533894302744252571, 9910258301738034520, -9223372036854775808, 0),
    (2120832154177199331, 3138022050511322705, -68778974673646150, 18194385708357815454, 7008399811620785546, 16278603335694795855, -9223372036854775808, 0),
    (-4113416426929232409, 7360771852063783092, 817554403654935161, 7095934010836608349, -7908668309351906004, 2503913366075869978, -9223372036854775808, 0),
    (4001248195012308336, 17326209020895244539, -7118338146304020791, 15774331733704743248, 1872376239847281199, 14547474218695375529, -9223372036854775808, 0),
    (-3732365249135514626, 11376311046690933974, 8330634658620552822, 1660328852186577383, -9143686412583101429, 5032993023648105260, -9223372036854775808, 0),
    (1769597373865964037, 11723567116536441397, -6238893229624130512, 12472207403992346066, 168416251027898012, 7126289015058328339, -9223372036854775808, 0),
    (-8853069349355626579, 16254000836027511368, 3728227632840419323, 13015503980822601729, -3944090657626116158, 15421439196706327054, -9223372036854775808, 0),
    (4942662139528690658, 11260787338637512831, -3161189422794241105, 9278862184923767460, 4464349997994162705, 1947803486802855949, -9223372036854775808, 0),
    (-4704548343769206604, 4395772350041357706, 6968486581266793544, 9721011279485646379, -7054893152948317679, 7118082885893263424, -9223372036854775808, 0),
    (3966321321479654983, 6687780052560154201, -7272514622579988218, 3696747872346678342, 2476354291651972558, 4680202475086260247, -9223372036854775808, 0),
    (-750664378332560173, 18323216350548391708, 3649823373068003997, 2769237675005664997, -5938759633875232072, 4432454056937331266, -9223372036854775808, 0),
    (4390782745025638004, 5606575191071191619, -1273531578796485131, 638848857785226040, 9189005559667504403, 12598492491585709489, -9223372036854775808, 0),
    (-5345357834433501238, 12259753367319903102, 4463664543151381562, 6471845885535477935, -5622759190930270345, 14121242308521713812, -9223372036854775808, 0),
    (2931969161287463849, 1215177455482769085, -4042948255526022596, 5013705966959469562, 7848714348747058464, 2404397890495971163, -9223372036854775808, 0),
    (-4148459046384780455, 13644303144634358576, 98370609676880991, 3900969055641470473, -59145042888393714, 1082081734845509558, -9223372036854775808, 0),
    (8546823349162825510, 14289725549460855367, -7629673303547587685, 15318674722445180684, 9150115825462052149, 5922260010790565781, -9223372036854775808, 0),
    (-436584823423539392, 5328739383270701746, 9096423397995671628, 9135830881099791731, -6341099264958541251, 7821548856800266280, -9223372036854775808, 0),
    (8428590703091811371, 12053931262367944545, -7558064342751644206, 9405565463575339246, 5062777065861426834, 11648369248679507167, -9223372036854775808, 0),
    (-1381698389829957313, 3510958868597502596, 7711822734034456385, 12386038021382551917, -7894013430698104380, 8479375587574840938, -9223372036854775808, 0),
    (1646682984713889784, 14395406691570158731, -1147479540146754911, 6488719056013965856, 4056387979661560951, 5424586070541476281, -9223372036854775808, 0),
    (-9122214314150632170, 12033631013668957990, 6602284967044715134, 3402065556612976759, -5998570901180331933, 2076782866757442300, -9223372036854775808, 0),
    (7292494765759463885, 17822763863260296261, -4802825682169599544, 4569523568928460578, 1618246730965107748, 13283123455218666659, -9223372036854775808, 0),
    (-675395109112327035, 8216565043037327640, 6989130185430144323, 5781446543478578449, -4527621075581773350, 9164588662121970270, -9223372036854775808, 0),
    (6761687251106083562, 15799894725726637327, -2923294979824951033, 14632343527701960820, 4822048791627091161, 3233909598471211037, -9223372036854775808, 0),
    (-4886944813717833908, 7469065406516235482, 4893670743917163728, 754485600599268795, -3440661482824474647, 18387743619922783504, -9223372036854775808, 0),
    (7331867346213637775, 12602103198405026153, -3975227567663913954, 6953591221210423958, 3621435478322823126, 500372923029949095, -9223372036854775808, 0),
    (-3024018260899912917, 6880552779629218540, 3105449168673300581, 18144856135971837173, -5111401794995248560, 4491432797262370706, -9223372036854775808, 0),
    (7766073675367999996, 16330850137638543315, -3504461923492471603, 3576198491591699976, 1452988626791196763, 4700407745222872769, -9223372036854775808, 0),
    (-6037854433090399262, 577227486059349966, 5533773049226848578, 17989294224083249471, -3143956255466217777, 13800188486508188260, -9223372036854775808, 0),
    (4222525013588241521, 12556091125083355853, -135545416158856492, 10520608831630659402, 4602998288004993960, 8872015308136936171, -9223372036854775808, 0),
    (-789031145705874639, 8626119441323668480, 3132235463920079527, 7065216683928208665, -9084167788095211226, 15528933207107013126, -9223372036854775808, 0),
    (4711851000640692014, 15627216764804958423, -5229448564687215629, 14159817815597256412, 8392549751872594173, 9842806891061385637, -9223372036854775808, 0),
    (-3534836702355287848, 1128206015261365250, 9196106961889255892, 16838803222040917763, -5147567392446223595, 9554311047959551736, -9223372036854775808, 0),
    (6670672210853428595, 8707305673535710321, -819648901889088534, 13094083925240826174, 6073312429161435546, 6714485037991971183, -9223372036854775808, 0),
    (-8505699103234817385, 4184294392652275796, 8618005195514555913, 2154409097671676285, -5336494071205710756, 2386666954125657530, -9223372036854775808, 0),
    (6144395385787303040, 11243181026265058331, -7930409994759562119, 6341427330672561904, 4837490018946652351, 12025226506707619017, -9223372036854775808, 0),
    (-3416436994520931282, 17969640556198847862, 5615880927023460486, 13892464864199641863, -5028186443140298053, 13226717788969379532, -9223372036854775808, 0),
    (3895706309056185237, 18170454378026074709, -2814779540863273632, 346184671845975154, 3290982970813229996, 14674421521400533555, -9223372036854775808, 0),
    (-1048100730137018531, 11068476619802534888, 8384262218791474315, 5992695580017024545, -692514175157564942, 4646150514875317934, -9223372036854775808, 0),
    (3923475536802900978, 5756571543561022879, -3648690919781495713, 16799367443018646084, 487441659077628321, 13055911861203815469, -9223372036854775808, 0),
    (-2399176283496471580, 9822018636589166634, 998420336576743256, 1197800488908482891, -4497987928025095231, 1553767767238082016, -9223372036854775808, 0),
    (2452735874742116567, 148442974198888569, -5847224583549688522, 2499100416708326630, 9044633848699253726, 14431051417087971639, -9223372036854775808, 0),
    (-7165312160976889981, 6660067295374054076, 964687236082812973, 14556871757982813957, -2330625214302941208, 14427374594615077090, -9223372036854775808, 0),
    (2958925147045119876, 4856010412750844259, -1919245909582472795, 1152607652462640344, 8585040932219579811, 3287361499116796881, -9223372036854775808, 0),
    (-8209578048294074886, 11341820743883106334, 6128469332765128778, 16609416064275486159, -5700651399763870681, 4745964292740429876, -9223372036854775808, 0),
    (6286675325398751033, 15943170819499977437, -3227269172301330068, 11663988570017975962, 4798925954655083568, 9651922233656265339, -9223372036854775808, 0),
    (-8936581561628856055, 15837430391194288336, 2828003561717148399, 3138651127120807977, -6475166911035327426, 5773137819570337878, -9223372036854775808, 0),
    (6503189959497738550, 8045229238731119463, -3087173505028224437, 12425533696885740204, 132567085698723525, 6884079761351606197, -9223372036854775808, 0),
    (-9186791229088030608, 8918607868384444754, 3600071400338371932, 6513048274387965075, -7068910820113991187, 7908300430683646408, -9223372036854775808, 0),
    (103125439291672763, 11059323037171531137, -8448627110394898430, 17715502126320420238, 9204551868402480802, 3855791711624856063, -9223372036854775808, 0),
    (-6814532536548126225, 4177515857500488228, 975005400813715153, 11198680769047686541, -3088072008736840460, 8239139321885352202, -9223372036854775808, 0),
    (6212124825173295880, 5537217412072894379, -8116699613961059247, 2797191966741567424, 2788587203438212871, 15524809936754719705, -9223372036854775808, 0),
    (-8324910825351665338, 1417310579600306118, 5304411854715801742, 9735962089309186455, -814938408432671981, 2762311041907713692, -9223372036854775808, 0),
    (7458403722828478301, 12376770552141255781, -6320700906858453256, 10363023398916312514, 4908938646389388596, 2679054315364727747, -9223372036854775808, 0),
    (-570845425231699915, 3711202907542891192, 6020299990375851475, 8044967942782952241, -6315973358052622326, 4700596317529462526, -9223372036854775808, 0),
    (6169163688619239162, 3493111015060894255, -4198053794189570633, 11692389195639889940, 5850095730339678313, 17852441128309052477, -9223372036854775808, 0),
    (-5082818196858358148, 5707196227825215354, 5992567944412543968, 4452695651443529947, -8283595053870490215, 5863367133910418096, -9223372036854775808, 0),
    (5063237457188177183, 11647029831884067721, -5664304973033821106, 15404388423083383606, 4500738481371851238, 16537507258302872519, -9223372036854775808, 0),
    (-8617045532644564517, 12414444127479123596, 1418054842840719861, 16709214787542256917, -6126914753243290752, 13117294550635793970, -9223372036854775808, 0),
    (2917648232051181324, 14044179070904641267, -7485102973364827011, 8034085835619418024, 3513745353687450859, 17618958110777879777, -9223372036854775808, 0),
    (-7568754395238728174, 17769872363387133038, 5439380792318740818, 13195598109280265823, -4204353053425160321, 17254544886627127812, -9223372036854775808, 0),
    (1592590273616770049, 12909565471313534701, -396355174612271612, 18047075004582109674, 9189208268043028152, 8919608724189218315, -9223372036854775808, 0),
    (-7368382625361068831, 18404097354161389984, 4422137904203339063, 12051618033414704953, -8928894265648626346, 7676443675559131814, -9223372036854775808, 0),
    (1178801176902628670, 11288279233507381751, -6233166692923554141, 6046769585819126396, 8096459100659691149, 11324314390914689477, -9223372036854775808, 0),
    (-6125585270983485944, 7617091983305573026, 8210953295084710628, 3377433012073780771, -4855118498466906427, 1249013790932789400, -9223372036854775808, 0),
    (4327924833211639299, 2803746363629427345, -5170904109337701862, 8936424957969913310, 7749375999104671146, 14634063380868783759, -9223372036854775808, 0),
    (-6503851622879463609, 7056335503274694644, 494951122872533401, 8471245323048242589, -9181518289982964852, 17124170358955102298, -9223372036854775808, 0),
    (2332157354065683344, 5487722801212946235, -2432870223807225303, 13347544671918642320, 6813988883095611215, 11099741336884997865, -9223372036854775808, 0),
    (-8344122972946271138, 11553855107085078038, 7150805408506524310, 641964802978802727, -9032785958111456917, 6801514101848644204, -9223372036854775808, 0),
    (6978035137814895909, 9687454150950791797, -6417566004815528304, 17301188961024895762, 1339137432732770492, 5687659554300086611, -9223372036854775808, 0),
    (-1577474596483336435, 17882273326712497544, 5267813306277841179, 17661712544543255617, -1377846643444483038, 11608669797860082510, -9223372036854775808, 0),
    (3289869552929383426, 3374485063670389439, -2094714683567446769, 8315656756685255140, 234944024412598577, 14252183932967772237, -9223372036854775808, 0),
    (-1660219108163588332, 4960310248854270666, 7902299518057730664, 13917044716466383979, -2754794874375828111, 3843227620741430144, -9223372036854775808, 0),
    (2758339829851667303, 9306008931834163865, -1799899237301896858, 11289661241740694918, 1960277987318751726, 9776363105126779479, -9223372036854775808, 0),
    (-3515143581523590605, 2210247722784652892, 8636737587202387389, 12967641055759781669, -2629434059756495592, 11768147975397574530, -9223372036854775808, 0),
    (8391804887612074132, 12546175474706284675, -5065340713351432875, 6309504948266890872, 8865027222955028019, 739473774110482929, -9223372036854775808, 0),
    (-6860282602811868118, 9639672059334894782, 5437199770192976986, 5047947654558604015, -2923374629332911913, 10394039046237118420, -9223372036854775808, 0),
    (9061368392799126217, 18252281643855632125, -6457320871980394340, 3463939543673194810, 8125909396343411520, 12087211884697822619, -9223372036854775808, 0),
    (-8649133546629103943, 14914625672271148656, 2080533371431588223, 841291439496665673, -5722269762859035538, 1137263202114769142, -9223372036854775808, 0),
    (3155283914246488902, 14075269477047315591, -3274264844359722757, 1595645530053064268, 6477329628212600917, 3071859750289856469, -9223372036854775808, 0),
    (-1934026553831231072, 259154550667827186, 7626615852955632236, 4986177914458700723, -6462517861128439395, 3533028826316856168, -9223372036854775808, 0),
    (2158937801139770699, 15713427542918085537, -3333798443955334606, 13871441954804611630, 2493820489639413426, 9068971663215517471, -9223372036854775808, 0),
    (-7710739101947874657, 13583323941156184516, 5158437980727440993, 7500082612984525229, -4855430041992251356, 4370388497326838698, -9223372036854775808, 0),
    (304936745168627224, 5469337898519782091, -1238242018538965503, 10390192022701589856, 7934917938634353047, 8645221794949850617, -9223372036854775808, 0),
    (-6158847696482990730, 17746056513040875622, 6448269339176834718, 6722627977606845111, -6230962914036787773, 15540640376035656252, -9223372036854775808, 0),
    (7901274637492663533, 18017306372421174405, -6290494921953510360, 11797011501550885986, 7943580515737448004, 6201348650239736547, -9223372036854775808, 0),
    (-3888206090543250459, 15326919602750641240, 7890587181826244195, 2531806502885587281, -6303054718990926278, 6752370723188032414, -9223372036854775808, 0),
    (305761751608632074, 5410353293099165519, -5915795163811900825, 3409387336662169524, 7929974615858088953, 4558364636122476637, -9223372036854775808, 0),
    (-4125689705071194708, 15750877445827695130, 4522316657558784752, 8858816513887265787, -2575719250754882743, 1960995600098486352, -9223372036854775808, 0),
    (8030007077844239279, 14040753785744119209, -1841027867666674562, 4231600427710899158, 8254413349605448694, 6183123460093803751, -9223372036854775808, 0),
    (-3945685476791977845, 2535016166998352428, 6065913169613695877, 6378393833366951221, -501408352168526672, 13813185471281698002, -9223372036854775808, 0),
    (2748035316680305692, 8579757118334844435, -2384699856219237331, 3977122308071481672, 8337764954646210939, 17827469001408273153, -9223372036854775808, 0),
    (-105802747192934334, 6877171930666418446, 3206027043665785186, 8334947124661941119, -4300544942392797137, 9048497273075851684, -9223372036854775808, 0),
    (1104375352297309073, 10393564633951507213, -6534612215560578764, 17443415293357835402, 968898872721457608, 17953029111791167787, -9223372036854775808, 0),
    (-5449569872902261103, 13125006815108177728, 3049911392915890119, 4024602794128238937, -8220659997517502074, 9669140582228474694, -9223372036854775808, 0),
    (5352312479701013326, 16722709280428960535, -6704501058288254637, 18130069328376944156, 3070271853940343837, 11500038920247953893, -9223372036854775808, 0),
    (-6275875780374678728, 6804457755468857666, 6951022922364189684, 4425253681152492867, -3984383548330448267, 79982921809429048, -9223372036854775808, 0),
    (6611256682656175763, 1733182923355185329, -1926736746184533942, 12494907376774754942, 8815486962365886906, 6940431760845013935, -9223372036854775808, 0),
    (-8320317174773005321, 17524921314505383828, 7185112190313176361, 14847866936598632893, -3256250888884135236, 15913977005840673530, -9223372036854775808, 0),
    (8500883096007379616, 12020114549323248219, -5861161723470118951, 15475642576900745776, 2576373228814335455, 13505116578815123721, -9223372036854775808, 0),
    (-1425122636833596274, 6973405236692125366, 1353338550001761446, 12417994505030819143, -2053478825296465893, 779661869985226252, -9223372036854775808, 0),
    (8367237878605299381, 16787687659496465045, -5800023887687917632, 8822845895357866418, 2669672161249664460, 4908953774419087475, -9223372036854775808, 0),
    (-5203685464362006851, 2456811059101775656, 8858591143761184171, 13577006425697978977, -7807907073681488302, 15982327121959131118, -9223372036854775808, 0),
    (5808787476044440594, 2489415301118007263, -6882083228298242625, 10123642340419875204, 205166711217297601, 2524527784669283437, -9223372036854775808, 0),
    (-6251367376108137916, 6603135519086724458, 4159237634745066872, 1731999380319960971, -3979033388774437087, 16210940808132413728, -9223372036854775808, 0),
    (5025080835007929847, 7284863287915773113, -834534257145698922, 16071087841842447910, 4489311870252111870, 13036895572166939511, -9223372036854775808, 0),
    (-4379969282064235293, 5690249417033529852, 6672787511073626957, 8102495614877392709, -5417594393341640120, 584016531071596066, -9223372036854775808, 0),
    (2892956962094944676, 6732818791526621091, -2606253995421456123, 17983202556441853976, 8397275044019058371, 6134926574500141073, -9223372036854775808, 0),
    (-8010588641110242726, 15808669561654964574, 4535172583550224490, 3756336119612485647, -616057639999664761, 17521653505346000756, -9223372036854775808, 0),
    (1019151500510672473, 159354248852951837, -8051798532114038836, 15908313086983115738, 3518712379345588816, 12446202686864036027, -9223372036854775808, 0),
    (-8257398134271810455, 7746842408367537168, 5166756067296067599, 6834213808209788009, -704460765975739234, 17428673155055909270, -9223372036854775808, 0),
    (896026549740971350, 778305106204052903, -44310562066661461, 11397440616921295340, 7930880926970010085, 11977375732613136373, -9223372036854775808, 0),
    (-5534028774529836336, 18176009934996045458, 6846950503638652796, 5864147806801818323, -1705001367955238579, 7394596987463589128, -9223372036854775808, 0),
    (4217239637158439387, 3026492851344591297, -6484371207442242462, 2330482994193055438, 2216214552871558850, 4320044907405757503, -9223372036854775808, 0),
    (-1012823521873777841, 5266253438266495332, 4884539803493004785, 6180427731379389901, -3576107582718074028, 5932359026560898634, -9223372036854775808, 0),
    (162471422512615720, 9757832939366114795, -7192618853118230607, 6987685259713921792, 8570110760823792679, 11773405378344230937, -9223372036854775808, 0),
    (-1957292626734810714, 8752192174935875846, 249136620778316974, 7909084226581466071, -8773138850533171085, 15941757690012560860, -9223372036854775808, 0),
    (8502256876042107517, 16934441222540919973, -2948803647380575912, 16786879618659138306, 9085641591375195988, 7702412469054556675, -9223372036854775808, 0),
    (-6902042257398956139, 15761694718004940280, 5290797446107062003, 8511474398611857265, -6541611946143165334, 18178580678739722302, -9223372036854775808, 0),
    (2824277838988502810, 15975996500468034671, -7610894945594446057, 13290259004854116180, 8236205303459731337, 6803636293192227965, -9223372036854775808, 0),
    (-4053969876009059108, 11512820842922626234, 3284517705540657664, 6778392273376149275, -6156505877121638151, 14565672730071227888, -9223372036854775808, 0),
    (1439789420107369023, 4887360524880897993, -3393644834178071378, 16951153747233782902, 286494677091325446, 10404873910998093319, -9223372036854775808, 0),
    (-4590616648157714629, 12069163471744943564, 6250817583950396693, 2845841049553415509, -2931107859308630560, 10669379789780102002, -9223372036854775808, 0),
    (8122915700958746924, 13441811113502003, -9139881687414770723, 8365448417658458856, 6425886903915501067, 9710382655907993889, -9223372036854775808, 0),
    (-9173069446879929742, 1873425467862758830, 905057809678377330, 5278796329102086303, -4943836135560587041, 808667901642555716, -9223372036854775808, 0),
    (3894884124818987809, 5394006789637904173, -8713386156425982876, 386458961401886506, 9162488280907810008, 5447464971077672011, -9223372036854775808, 0),
    (-9058347928610191295, 1069910428150861024, 6827729730712498775, 8702826591535289209, -2791112221928020554, 2650314980199287782, -9223372036854775808, 0),
    (1697196036745214302, 3746654976679318583, -2656448267787529213, 7880641646084420028, 9024528508870861229, 13257247174912457221, -9223372036854775808, 0),
    (-6839831392553670552, 5056170851899854818, 8002431325266613508, 16140294604182963299, -4625470969451123163, 13858903283389623256, -9223372036854775808, 0),
    (6575279143268618019, 109527983209576145, -7274070286920337798, 3099541748558028574, 9192665478100061642, 7503242490364246223, -9223372036854775808, 0),
    (-2821926371482867545, 5037433706422679348, 4175217733544804537, 2485170284011615709, -5174929385228987924, 10811538246341023130, -9223372036854775808, 0),
    (5793521208509413808, 14395368119808097659, -2908915559240272503, 1708325674449326032, 2510271786201799791, 1240378673664516905, -9223372036854775808, 0),
    (-5584426591933866818, 6617173955206893398, 4880904669713387190, 10430796206975639143, -5652050725061466421, 10425191760642568620, -9223372036854775808, 0),
    (5711862325198039109, 6844967900282464949, -3107238144159885072, 12685735997892733010, 5277230673053655772, 16075513794518312851, -9223372036854775808, 0),
    (-2783316181760479635, 12369528153676257480, 13688448234687035, 8847693131665537153, -5049094448099350398, 4037906502402243726, -9223372036854775808, 0),
    (4551161213161057314, 12654151798848513279, -817411081130828177, 13759945687613702436, 4973786828727601233, 3976615182865479821, -9223372036854775808, 0),
    (-802031611758621324, 7465906561400612874, 4013416305456251016, 80243159486489259, -5407864274175432495, 636569859565889216, -9223372036854775808, 0),
    (7100926725239097479, 17617400091298928345, -3339346938379982394, 8388787198016079558, 4324281044279219726, 6860779367948135575, -9223372036854775808, 0),
    (-8690138644330307693, 10739859695171945884, 4922541474264977629, 129933433501351781, -5773358990261256328, 6371765199731700930, -9223372036854775808, 0),
    (7194141489521590964, 7839351485701902019, -3141472026025397067, 16007213733191375288, 2822571217244440403, 10451166779148672561, -9223372036854775808, 0),
    (-5633264136753680246, 9947374720458755582, 6890571241876946042, 5171185371975685423, -8926945199251949001, 14026135077377908500, -9223372036854775808, 0),
    (1289805497704100329, 5998071781749874493, -6705391861566701828, 9257298295054708346, 6214580205385898336, 5015726648793664475, -9223372036854775808, 0),
    (-5678433392023526887, 6974276416881791408, 7153812675193288351, 9961521206926274185, -7419469092905349938, 15220880721154060854, -9223372036854775808, 0),
    (8695866908608024422, 11841881316528586439, -812179860923040165, 17002987473531760012, 2003919047939971957, 13642148498407012373, -9223372036854775808, 0),
    (-8621691613006930944, 14089265464446285106, 5162089574323827852, 15938613837384776179, -6440837140152549123, 17714362378376949416, -9223372036854775808, 0),
    (750494538744022635, 8733762944056879073, -3521264170370593134, 7168550972268122990, 6733638827418222290, 16717843636421183839, -9223372036854775808, 0),
    (-8506324350109090817, 15312232543037493508, 2622909221245304193, 12010278818977704429, -2716009182894741884, 4468956420833143018, -9223372036854775808, 0),
    (1834285085188146232, 4004254247381170443, -5124596331981266591, 3654532175793066144, 1937911288968947383, 1563772745140595257, -9223372036854775808, 0),
    (-841523366628751914, 8787662588058702246, 3489255314850134718, 1633830083816838391, -5719256019620904157, 825223232062941564, -9223372036854775808, 0),
    (7678829427420399629, 5441161602091144389, -682847887006765432, 2558894145258809762, 2517360032804157540, 13956134849736927523, -9223372036854775808, 0),
    (-2361864436155018427, 4349496466736289688, 3876042971258881923, 17246244231853036945, -4217910814525062502, 14442342234316901598, -9223372036854775808, 0),
    (8834328541002609450, 312815591661896079, -7155434277573975097, 6999598320017168116, 8097590080992340761, 8491920695417559197, -9223372036854775808, 0),
    (-7843194030074182644, 13779125280455612250, 6501468632167596304, 9180542563330501179, -2041205504778443095, 829648100474889104, -9223372036854775808, 0),
    (1587027807623321807, 10261920222487054825, -1014144731897457442, 5732079576869659926, 2918267457659836438, 10647888503135448871, -9223372036854775808, 0),
    (-7633844420080030229, 3402955669051881836, 2839311945511835301, 11391039605003212149, -8048092480554649840, 10430245397366739474, -9223372036854775808, 0),
    (4396869450765045308, 17777403647337241683, -1008182032438973555, 4410501023161029768, 6589549392114059931, 8777353568706881345, -9223372036854775808, 0),
    (-6928140865576416094, 6014414946908633678, 3849646510085872002, 3376218106054655423, -4897638146965376625, 9891579626751488228, -9223372036854775808, 0),
    (810231585924954801, 2205030771605187405, -1461474140439849068, 8906685233531320778, 1813707690599960552, 14261889688725364587, -9223372036854775808, 0),
    (-6247162129807904271, 16970405819455130240, 2640791359827545319, 7107420511739956633, -1165139489105135130, 6677769004042235014, -9223372036854775808, 0),
    (8499591227168417646, 12574063109739711831, -2041822644375650637, 3710202923905244508, 1654609569728137021, 16610926510766078501, -9223372036854775808, 0),
    (-4798677729343359592, 13802062761686429314, 4019208451714528788, 14254389261172052867, -7674077140009858603, 10645998239648327032, -9223372036854775808, 0),
    (7996263734346272691, 9202265040171113713, -2203507915370206038, 9159832742665509822, 5868030752726331866, 7777356338884345327, -9223372036854775808, 0),
    (-2999659334067133097, 16988303034532257492, 3706461266183302217, 10765116202443235837, -2231771577871376100, 5482413519522943034, -9223372036854775808, 0),
    (9040758723763269824, 5244206972383975579, -3631958489019038919, 12461307059158844784, 3357388194241118975, 18123154126957720905, -9223372036854775808, 0),
    (-5122832637391178514, 17272679974311946230, 5989154261250156742, 16438934279517237127, -48219981313788549, 4140997531344098636, -9223372036854775808, 0),
    (1882399179586722261, 16240135705151832789, -8085653864875726304, 1855389273807126258, 2427763402003296236, 6907617319220498099, -9223372036854775808, 0),
    (-2597593765585228259, 17913064413287795304, 1458709876693194443, 9326253628116530849, -3183943634527329614, 15375522622494945582, -9223372036854775808, 0),
    (6862419816945646642, 2926518781255467551, -67396937142075617, 5652349545692864708, 1654851354500120545, 7249707319192550573, -9223372036854775808, 0),
    (-7737651190169902940, 8992491954812934826, 456487680751444888, 10358096448733992395, -7884736964025230719, 5109561558397178976, -9223372036854775808, 0),
    (5131407902041406231, 17633653489165353209, -3877497517707573770, 9285478675917543270, 5313386076400475166, 9486229300875908535, -9223372036854775808, 0),
    (-7634632402009435581, 917940197061566780, 1415664712830357101, 531817474039459717, -5715053337984281432, 4765936503776035682, -9223372036854775808, 0),
    (6737780176782425028, 14536798154782887395, -3927129849097840539, 11068750178221982552, 7354965129056657379, 8093144377085129809, -9223372036854775808, 0),
    (-172533723094667590, 1444409441806252702, 7117055445825550474, 984246833390094927, -43409001206071577, 1063907760221763252, -9223372036854775808, 0),
    (5686704389031818617, 16258056063913130845, -2288610384220596692, 13335037949032601882, 6877913106994915440, 17431916730394711803, -9223372036854775808, 0),
    (-5819365399869540407, 12781771971761420112, 3464023920604476719, 16472055646970572969, -4881600421558866690, 4690408127593003734, -9223372036854775808, 0),
    (6180207031631380854, 14735203972959125479, -1282597098511543029, 7015619229024108844, 8811155656217437445, 2762301015415537717, -9223372036854775808, 0),
    (-3919178976690080464, 9882597039293348818, 6254501539194378652, 16231296618839052563, -1165534249407428435, 12835702534786338888, -9223372036854775808, 0),
    (7166548684074199803, 6040814104031761921, -234193822703169342, 8719626995200047118, 1773688850024900322, 10612560524305913471, -9223372036854775808, 0),
    (-8691514190572313425, 12724392089177170084, 7135206787232189713, 1840835436142485005, -4743778413282278988, 8733849957643881354, -9223372036854775808, 0),
    (5809523627774951240, 17967153316577385515, -5235309455594038511, 15262047214597615168, 4049341111368282439, 8261152231885587545, -9223372036854775808, 0),
    (-3351040248850798074, 17460375313138700870, 34711501003823310, 4903476377447673367, -3188560904166687277, 15104139139793859868, -9223372036854775808, 0),
    (6839514976608853405, 13375468252858430693, -3299898304634401864, 17500296777192302658, 7885693030225807732, 2625204337325774915, -9223372036854775808, 0),
    (-3545551485856973067, 13744538988578419000, 8322704142224848915, 14128280059998854065, -7053707187489748790, 696856119604537726, -9223372036854775808, 0),
    (6757490347996514106, 9582599521932453551, -5424034567801425801, 497344171354644116, 4047135387520714409, 5633253205794890941, -9223372036854775808, 0),
    (-6423509644229631172, 13901011020371997178, 2527755064601651232, 10269405815159088475, -7873557992901163943, 17495575391611369776, -9223372036854775808, 0),
    (735461739469795167, 8428862413819755529, -4267349588794327794, 8113847305218579894, 8791065635547882022, 13765664196644479047, -9223372036854775808, 0),
    (-3395351633646318437, 15199622231907892492, 6071290271809009717, 788376968586694037, -3726204017112754112, 5827075190208284850, -9223372036854775808, 0),
    (537985719966026572, 2835667801281454963, -6329788191804245187, 2023866959944820264, 7561928275680593707, 16596776884542522721, -9223372036854775808, 0),
    (-7420608588772469038, 13263324557211274990, 6023086775839463826, 1641559569840929503, -3121359900812680641, 11777316976085069956, -9223372036854775808, 0),
    (8164493142006522433, 2267022932067274605, -6246960925294069052, 2893017330433592426, 7233381558761661176, 7982110888281240203, -9223372036854775808, 0),
    (-2376591441752460383, 10699011682393020448, 5305701467383426935, 402280459800532921, -382396273948105194, 12015248531134864678, -9223372036854775808, 0),
    (1852529328764263806, 2488050698944583287, -8029657245763518109, 9254247141033023740, 6981075285446669517, 10608674573227543109, -9223372036854775808, 0),
    (-5938054515587540280, 15241587232963255586, 7169539594823163684, 16690724118266770083, -2303486927491334779, 17841693899705036568, -9223372036854775808, 0),
    (4724459470539741251, 3260927839466115857, -1526093689898255654, 13483075056004016222, 8411795505531510250, 5245622080857461519, -9223372036854775808, 0),
    (-7606304795579958777, 14649793397064947316, 7284614949745631193, 1281404414635171357, -1678107411346995124, 903822712798714586, -9223372036854775808, 0),
    (8841714426206629840, 1008960371253068731, -6684849921177687831, 16374764601658280720, 1770931709877285263, 1904140797372602217, -9223372036854775808, 0),
    (-9199013748911987426, 17902203941008658582, 2234775853949422294, 8267267190943387815, -488734540994323413, 16846932708777756908, -9223372036854775808, 0),
    (1715312669680194405, 2721305237453105909, -544672800683977904, 9943750966986220946, 2800356761677087996, 3803304107960976851, -9223372036854775808, 0),
    (-5540033775534160435, 14367442484397165576, 935800180018309979, 14290317436295152833, -9195929567360338718, 4159004645952959950, -9223372036854775808, 0),
    (7161744997741614146, 11572666031870291775, -4781691549128869937, 8350373425204564068, 4489278192861511537, 7669841352016515277, -9223372036854775808, 0),
    (-8815005031954707500, 1832991048771722570, 6454132572754923176, 16727319809397315819, -6927941005152672719, 5208765967472677376, -9223372036854775808, 0),
    (367750627708302759, 5391462921114155801, -6672641987151005146, 17159952445784569862, 4402525668311624238, 7519838461606137559, -9223372036854775808, 0),
    (-1585601950348026637, 7235236724245384412, 4619880842107474941, 599340580437880741, -4048168416205422120, 13995000717961568770, -9223372036854775808, 0),
    (5549804033843657940, 17735966282049838339, -4342446815826013163, 10915925508797988088, 8339155069329457267, 18335541152066558577, -9223372036854775808, 0),
    (-4572157914179435286, 9087071131410708286, 3770517096902294682, 4301452666139316079, -5974553253719876713, 1760011242479132244, -9223372036854775808, 0),
    (809101139761168649, 13633487380150757245, -9119021333217753764, 14224659135787226042, 2562961122489663360, 13151516316361830939, -9223372036854775808, 0),
    (-4247367496463637127, 6702192359206923504, 3659900614834191295, 3909790517777302217, -4751657664663624402, 10756678861070668662, -9223372036854775808, 0),
    (2299378841496664966, 8958759847459262727, -5501676498180422725, 18190972863143240908, 4373536156400826005, 2190143962057726037, -9223372036854775808, 0),
    (-3598482209955994016, 5645584546335937138, 2493496188591998636, 17688684655382149171, -8745874339049379747, 17520544316925002216, -9223372036854775808, 0),
    (4965945534266627979, 11782887888749941793, -5137159188790793486, 4329682871579192494, 5960603906978666226, 8154055011248665503, -9223372036854775808, 0),
    (-4669204129904417441, 16252928076231802948, 5417631690696631457, 7215849296923091501, -7734719037235006236, 12199893265239670314, -9223372036854775808, 0),
    (8545534824830747224, 4302017356194238283, -414422682112955199, 9358964085195840480, 1963429872120464343, 10928186500502695545, -9223372036854775808, 0),
    (-2007297394572237258, 588558992534364902, 6958169326390935262, 2923873820172228407, -8377971289132134269, 7696627752218284220, -9223372036854775808, 0),
    (5390565877078063917, 11536338316627748101, -1323808541020372760, 10977585162770364130, 7522642747848450692, 14221973347328907107, -9223372036854775808, 0),
    (-5395255351710399835, 11208550737598683864, 4651261181866946723, 2557287634558054865, -5073332260144994566, 18252209339932317214, -9223372036854775808, 0),
    (4386599619625739082, 2677864938902641615, -5053359016704338649, 17367820784959436340, 5941435786132580921, 15700339382247850205, -9223372036854775808, 0),
    (-731217731718669716, 7093953414534159514, 6285458270005892912, 12276753939089010811, -1432182219170350583, 8435212424108187344, -9223372036854775808, 0),
    (4157440417204145647, 11021961969605705257, -3762361620739097282, 6814017915226728022, 9047043888833999926, 580806672724336999, -9223372036854775808, 0),
    (-225537781864316085, 13014704487442059436, 6036521945000976837, 6458944831596385717, -6964035366881193616, 5865049005921488722, -9223372036854775808, 0),
    (3104975385095114844, 2232871912083962515, -2110302275083099411, 3435648009562392520, 571908954436979643, 9915181729837593473, -9223372036854775808, 0),
    (-5422984507518027518, 8561991641564214158, 4505957311455994274, 1999963198764173311, -6608842571321562385, 59773339714404388, -9223372036854775808, 0),
    (519364120755163601, 17448618933174961037, -2410362224418179596, 13510174864523882250, 9130650880942603784, 6102656543017096619, -9223372036854775808, 0),
    (-8201064532345893551, 4637073904495048128, 2609417520310393351, 11048867325981290969, -1673589171528193466, 6281979062330645958, -9223372036854775808, 0),
    (1285926993584249742, 10046392382956744599, -2426945477012235245, 12083863225205793948, 1516113045797972573, 876479343026891365, -9223372036854775808, 0),
    (-4698928081999063048, 12014683474203286466, 6793775540156436532, 8180215258604626371, -1350159450530805451, 17709437213182724280, -9223372036854775808, 0),
    (4009122126787225811, 2327096130006063409, -5182162611040968438, 6248024062407460094, 7119225246044951034, 9624618331619964975, -9223372036854775808, 0),
    (-4242376601255844169, 4150379138267225620, 7378121093958359913, 10998219243730922045, -902347703178803332, 15144227757063189882, -9223372036854775808, 0),
    (547120271855613664, 10807402559223447259, -1636351856741882215, 15545862001227260080, 4234290612679288863, 8104236069081909641, -9223372036854775808, 0),
    (-7730845559249638066, 14926710862946437430, 7410208349971018982, 2845071778868937159, -3570871910026388773, 10925937567980194956, -9223372036854775808, 0),
    (7825103670815134965, 2221132118821856021, -8485789560202832768, 7755785551158156338, 7888873151050834444, 1756597164205198579, -9223372036854775808, 0),
    (-9214012858792643203, 12884135810108202408, 3466166670122567659, 1252985232747045601, -7823575465259983086, 17522763208826325614, -9223372036854775808, 0),
    (1204684724967650386, 3757871349513464927, -293065749371664257, 9585639869497790468, 5822991681985644289, 8615325187203282157, -9223372036854775808, 0),
    (-4199590719447019772, 10288654956389806058, 7615815183048901048, 853104382277839883, -5240551824744921631, 15910924871485890464, -9223372036854775808, 0),
    (8271851077420890167, 8014016612302177593, -7126171030189095338, 758621881244461222, 5364747586205679678, 4215922220010264567, -9223372036854775808, 0),
    (-5990807555614589021, 16504674067450120316, 5176383176615944589, 4876351699345358789, -7029083263755368696, 14756163337901396130, -9223372036854775808, 0),
    (5696068131115927012, 9941709574966344739, -8053132556884351035, 8885270177533085336, 9090509018625485059, 9226761016689086609, -9223372036854775808, 0),
    (-7438601266794761446, 2546168057401820126, 1415113502766139562, 16223176636100748431, -1746176027940138937, 119457489564489204, -9223372036854775808, 0),
    (4063628242738697369, 1205990784234873757, -6635116291670455156, 13388881162667810394, 4064823973568781968, 8816729706490387771, -9223372036854775808, 0),
    (-5569447552154768599, 4824957824322368144, 2300952894058154575, 1540719264990635241, -9121141980639808162, 6666775948206881814, -9223372036854775808, 0),
    (9102531638126181782, 7580350971991978535, -4039329501953062293, 14503770399102130284, 3092553123374207013, 16989971312897458293, -9223372036854775808, 0),
    (-1445600922079760496, 1773004328530655506, 4981865651922992060, 10564651454334005075, -2837027393830133747, 4496738815741068168, -9223372036854775808, 0),
    (3205708608787500059, 17149122954343490113, -7299965642282263262, 6862571571933245774, 2749165191604375298, 4544925114295591103, -9223372036854775808, 0),
    (-4224486932829241841, 17440381771820412900, 5046460876104844337, 15161261013178480205, -7303414076381478892, 18420788463259861194, -9223372036854775808, 0),
    (8688850355719851368, 7280096235139076715, -1224035641741748623, 1820708574742010240, 3537318346989330023, 15107553654174460057, -9223372036854775808, 0),
    (-1996477667071903130, 6565321420507399046, 5835619079894330606, 16760806854257610839, -8929213715603834061, 7943534113999010908, -9223372036854775808, 0),
    (2878635068889407677, 4904678511202542885, -8414357307032220136, 2683233245202797954, 8175044806397084564, 1860202966096094851, -9223372036854775808, 0),
    (-5080926870205014443, 927802190278939768, 969807513848623411, 16928479432494782449, -2208134077537805014, 448636498840752830, -9223372036854775808, 0),
    (7296845900937578330, 12133269438920368367, -8798905361392610857, 15982151760639417812, 6578625862417438153, 16746786085242858749, -9223372036854775808, 0),
    (-8683729967614973540, 17785206776079046458, 8583262821878074944, 13746380035367799707, -8748369936409131079, 11261873089923077232, -9223372036854775808, 0),
    (8021028573364450431, 5160329695476961353, -8499201889285646994, 17022043919795568374, 3479577748218957382, 1330303336933634695, -9223372036854775808, 0),
    (-2911912990742621701, 6536827903670547532, 755167791726334805, 15944124287363329493, -1975954623371844960, 1517622469251868146, -9223372036854775808, 0),
    (4935811382080494956, 14436469528701510067, -5356617438119107939, 6741276615418493288, 4809065136477591627, 13144675894122918305, -9223372036854775808, 0),
    (-2525858730850979022, 5418426692055476270, 5454798288961188274, 13056088976789873951, -4988587051959170145, 17564986152692342724, -9223372036854775808, 0),
    (5399377797977803105, 6757098398046242733, -5076988751154902748, 8475709982010188202, 2424899959467073816, 6602018495854430411, -9223372036854775808, 0),
    (-539654735821209855, 17935454481682326368, 2494765108923993239, 12405618348597910521, -8516375124673722762, 10838773276574232166, -9223372036854775808, 0),
    (8573778843339006366, 13988156829878769847, -5592221923724079421, 9300488580334977084, 1605055467488438253, 17960694073522625157, -9223372036854775808, 0),
    (-3744348753730425560, 16207697720945093218, 3565433180509260100, 17204781178623058147, -1610536119601042203, 7131471892398256728, -9223372036854775808, 0),
    (8115905816019485027, 4994774039350669137, -445579535019598022, 13439513121181872542, 7844804093968862730, 5661193633081306447, -9223372036854775808, 0),
    (-432757862603756697, 7240411243590628788, 2968425429823053561, 17828737103349319261, -475485154111070548, 16505396876872294426, -9223372036854775808, 0),
    (5771005187306112496, 5346757149846522363, -5534073059066069943, 17056307332362733136, 6576437238507677359, 17243631726722288553, -9223372036854775808, 0),
    (-1467552391562769026, 604874871132721622, 1181870601879250678, 6118300198093193959, -955123853643992693, 11402225422923489324, -9223372036854775808, 0),
    (2493279624729534085, 11670894385974307637, -944885375538811472, 6343661906954248914, 9183568199109445404, 751043435344356371, -9223372036854775808, 0),
    (-9104675543391994579, 9200161364331249480, 2832965085820939387, 12145890421878345985, -4834626156803677886, 9860803448728432398, -9223372036854775808, 0),
    (1002079063030864994, 9393971188537833855, -5412822035218157265, 13339782696544591780, 850480119613871761, 7626178558357448973, -9223372036854775808, 0),
    (-5694420456465356236, 8990659186968187530, 253710905035111624, 3260784671710777131, -8356755994529874031, 14195143236546379072, -9223372036854775808, 0),
    (4398104288997589703, 14251429724890046297, -6685731203815986554, 3854768917724326214, 9115309755771002446, 14247092016956485911, -9223372036854775808, 0),
    (-8792505906093163949, 16491793547908912156, 3966723737652016925, 1116529969281933285, -2801487446047431624, 7255836907920183106, -9223372036854775808, 0),
    (2345982619138168564, 18349984920688569155, -5774643107061460107, 11180518861914628152, 2218734686322284947, 14362689305081992881, -9223372036854775808, 0),
    (-3711046245205739190, 15073996138158661758, 7173816555824159930, 16808400628869745071, -8523611562058539785, 7992141432946744724, -9223372036854775808, 0),
    (6530149849195311145, 10182338961924534205, -146234686526559300, 2405891103400540410, 3350166163651478944, 6597485149496023131, -9223372036854775808, 0),
    (-3877081323311724327, 3954034668820432944, 5801252844525707487, 6557233801219331849, -9082017930909180530, 2690967483962274998, -9223372036854775808, 0),
    (743302171947354022, 4387591655323329351, -1443368168114673381, 8697616199130124, 4487189015758877109, 6798350680979421333, -9223372036854775808, 0),
    (-5570417346908401472, 10291534435699978162, 4280683988066400460, 5522284236544783987, -5237971564719853635, 2057483219563124008, -9223372036854775808, 0),
    (7843634904101062827, 6817462437560451169, -2897541593963452590, 10281513684980401646, 1672262607368310546, 7297319754803076575, -9223372036854775808, 0),
    (-4381897709295194433, 12640903726911205252, 5778842344092412865, 7137956156544424557, -641380228646689980, 12765844170864350058, -9223372036854775808, 0),
    (8486895723212365944, 4127194754891441547, -267873476930398175, 4405622839328827168, 5590000042557407479, 12026905655498420921, -9223372036854775808, 0),
    (-5595843661898307946, 2204653186889643046, 2220672944992477950, 10847100327692769655, -6099650395146732061, 2260693377610741756, -9223372036854775808, 0),
    (579042997502119501, 1252316544501495109, -937391324469071032, 2105205550958003234, 1898401018739764388, 746857289824798115, -9223372036854775808, 0),
    (-8096751799717932539, 3949226019865452056, 7000754064984144323, 16714409955101462033, -8845771803758810278, 7546749914451271518, -9223372036854775808, 0),
    (3922140460158923626, 16003348234973214223, -1851817879491254649, 3350954622759622004, 6748479667865422169, 8973915059725297949, -9223372036854775808, 0),
    (-8525548771196677940, 10781765909656150490, 5909656481902660944, 3305340498649118395, -8002169295573062295, 12123801749141936656, -9223372036854775808, 0),
    (5551665686451266319, 4065671611295740521, -1741723652915051106, 11222234984721688470, 3793016098196942934, 15503804083700093863, -9223372036854775808, 0),
    (-9098495612678981461, 14686461090994792428, 5802752147912248549, 4032697012371887605, -2656900983850906672, 1232221913785126034, -9223372036854775808, 0),
    (1402366350189539964, 15310883009604720851, -5044321475536192947, 10313986998587996936, 3761758332343626971, 888851759590522817, -9223372036854775808, 0),
    (-4450585814805052062, 5280464852478864590, 5234763398920522178, 17120017764695904831, -4222303157856254897, 6510578442342387556, -9223372036854775808, 0),
    (3657919239458851057, 744035693833231309, -3917747034151324588, 2903260179589637194, 7165419889903619112, 1231804961524075499, -9223372036854775808, 0),
    (-6720397039765550927, 7822274109421478144, 1634430973901817639, 16133684033483200025, -9016361693021530, 17397281366774501126, -9223372036854775808, 0),
    (8922081243775594414, 5481309549857116631, -2010947193736193677, 10836363416487767004, 8723391959637093757, 3793283552281320101, -9223372036854775808, 0),
    (-903898903702513064, 13298273709575309570, 4868736005809834580, 4244955603660730371, -2599166150304978795, 12596350241722936312, -9223372036854775808, 0),
    (3817378496054829555, 4853860666400068977, -7779115826273667734, 2426637767145877054, 7508952737327026714, 12542487441183093359, -9223372036854775808, 0),
    (-826864682884282345, 8555921702773792084, 1335986659193399945, 16465942909565710973, -8186078327265620516, 10378011896427043514, -9223372036854775808, 0),
    (8350918977519262976, 3165119471508383003, -7300345954615170567, 1180491484648045552, 1714809709807955263, 2977788812655467977, -9223372036854775808, 0),
    (-5779671050916149842, 3154691198760872566, 5320706784435560710, 3378944223061332999, -2430655206803644357, 873395384115954636, -9223372036854775808, 0),
    (3460686807953534997, 17222753112760943445, -4910037759115288864, 17271802128141416818, 4107060802003743788, 18009202923071769395, -9223372036854775808, 0),
    (-2216335877913813795, 13293454277919682792, 2295096219058755851, 15397743548954840865, -523663745829454990, 3373874982096937902, -9223372036854775808, 0),
    (6426725448480787570, 10481038427866322591, -7731219708162117153, 4898208212193623876, 4693697863723216417, 12088995434491489581, -9223372036854775808, 0),
];
// ==== fma Wq golden section end ====

    #[test]
    fn wq_fma_golden_vectors() {
        // full-domain expectations recomputed from the exact integer spec
        // by codegen/gen_fma.py (Python big ints; the spec IS exact)
        for &(a_hi, a_lo, b_hi, b_lo, c_hi, c_lo, e_hi, e_lo) in FMA_WQ_GOLDEN {
            let got = Wq::from_bits(a_hi, a_lo).fma(
                Wq::from_bits(b_hi, b_lo),
                Wq::from_bits(c_hi, c_lo),
            );
            assert_eq!((got.hi(), got.lo()), (e_hi, e_lo),
                "a = ({a_hi:#x}, {a_lo:#x}), b = ({b_hi:#x}, {b_lo:#x}), c = ({c_hi:#x}, {c_lo:#x})");
        }
    }
}
