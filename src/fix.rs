//! The [`Fix`] type: 64-bit signed fixed point with 32 fractional bits.
//!
//! Value semantics: `value = raw * 2^-32` (Q31.32), so the representable
//! range is `[-2^31, 2^31)` with resolution `2^-32` (~9.6 decimal digits).
//!
//! Floating-point conversions never execute FP arithmetic: `from_f32` /
//! `from_f64` decompose the IEEE-754 bit pattern with integer operations
//! and round to nearest with ties to even; `to_f32` / `to_f64` use a single
//! correctly-rounded integer-to-float cast followed by an exact power-of-two
//! scaling. All of this is bit-identical on every platform.
//!
//! The arithmetic operators ([`Fix::add`]/[`Fix::sub`]/[`Fix::mul`]/
//! [`Fix::div`]/[`Fix::rem`] and the `core::ops` traits built on them) are
//! total like every library function: no panics, identical bits in debug
//! and release, saturating rails at the Q31.32 limits, and the two
//! narrowing operations round with the house rule (round-half-up toward
//! +infinity) — [`Fix::mul`] on the exact 128-bit product, [`Fix::div`]
//! through the same signed half-up division primitive `tan` uses.

use crate::trig::{mul_wide, sat_i64, udiv128_64, wn};

/// A 64-bit signed fixed-point number with 32 fractional bits (Q31.32).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Default, Hash)]
pub struct Fix(i64);

impl Fix {
    /// The fixed-point zero.
    pub const ZERO: Fix = Fix(0);
    /// The fixed-point representation of 1.0.
    pub const ONE: Fix = Fix(1 << 32);
    /// Largest value: `2^31 - 2^-32`.
    pub const MAX: Fix = Fix(i64::MAX);
    /// Smallest value: exactly `-2^31`.
    pub const MIN: Fix = Fix(i64::MIN);

    /// Reinterprets a raw `i64` as Q31.32 (the wire format of the library).
    #[inline]
    pub const fn from_raw(bits: i64) -> Fix {
        Fix(bits)
    }

    /// Returns the raw `i64` bit pattern (`value * 2^32`).
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }

    /// Exact conversion from a 32-bit integer (zero fractional part).
    #[inline]
    pub const fn from_i32(v: i32) -> Fix {
        Fix((v as i64) << 32)
    }

    /// Saturating conversion from a 64-bit integer.
    #[inline]
    pub fn from_i64_saturating(v: i64) -> Fix {
        Fix(v.saturating_mul(1i64 << 32))
    }

    /// Converts from `f64`: round to nearest, ties to even; saturates at the
    /// Q31.32 limits; NaN maps to zero. Deterministic integer bit math.
    pub fn from_f64(v: f64) -> Fix {
        let bits = v.to_bits();
        let neg = (bits >> 63) != 0;
        let e = ((bits >> 52) & 0x7FF) as u32;
        let frac = bits & ((1u64 << 52) - 1);
        if e == 0x7FF {
            // Infinity saturates, NaN maps to zero.
            return if frac != 0 {
                Fix::ZERO
            } else if neg {
                Fix::MIN
            } else {
                Fix::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-1074; scaled by 2^32 -> frac * 2^-1042.
            (frac, -1042i32)
        } else {
            // Normal: (frac | 2^52) * 2^(e - 1075); scaled by 2^32.
            (frac | (1u64 << 52), (e as i32) - 1043)
        };
        Fix(round_shift_i64(mant, sh, neg))
    }

    /// Converts from `f32`, same rules as [`Fix::from_f64`].
    pub fn from_f32(v: f32) -> Fix {
        let bits = v.to_bits();
        let neg = (bits >> 31) != 0;
        let e = (bits >> 23) & 0xFF;
        let frac = (bits & ((1u32 << 23) - 1)) as u64;
        if e == 0xFF {
            return if frac != 0 {
                Fix::ZERO
            } else if neg {
                Fix::MIN
            } else {
                Fix::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-149; scaled by 2^32 -> frac * 2^-117.
            (frac, -117i32)
        } else {
            // Normal: (frac | 2^23) * 2^(e - 150); scaled by 2^32.
            (frac | (1u64 << 23), (e as i32) - 118)
        };
        Fix(round_shift_i64(mant, sh, neg))
    }

    /// Exact conversion to `f64`, built by pure integer bit manipulation:
    /// the 53-bit significand is rounded from the raw integer with
    /// round-to-nearest-ties-even and the IEEE-754 bit pattern is assembled
    /// directly. No float arithmetic, no casts, no libm.
    pub fn to_f64(self) -> f64 {
        let v = self.0;
        if v == 0 {
            return f64::from_bits(0);
        }
        let neg = (v >> 63) != 0;
        let a = v.unsigned_abs(); // magnitude, 1..=2^63; value = a * 2^-32
        let len = 64 - a.leading_zeros(); // bit length, 1..=63
        // value lies in [2^(len-33), 2^(len-32)); biased exponent 990 + len.
        let (e, frac) = if len <= 53 {
            (990 + len, (a << (53 - len)) & ((1u64 << 52) - 1))
        } else {
            let k = len - 53;
            let m = a >> k;
            let rem = a & ((1u64 << k) - 1);
            let half = 1u64 << (k - 1);
            let m = if rem > half || (rem == half && (m & 1) == 1) {
                m + 1
            } else {
                m
            };
            if m == 1u64 << 53 {
                // rounding carried into the next binade
                (991 + len, 0)
            } else {
                (990 + len, m & ((1u64 << 52) - 1))
            }
        };
        f64::from_bits(((neg as u64) << 63) | ((e as u64) << 52) | frac)
    }

    /// Exact conversion to `f32`, same integer bit construction as
    /// [`Fix::to_f64`] with a 24-bit significand (single rounding).
    pub fn to_f32(self) -> f32 {
        let v = self.0;
        if v == 0 {
            return f32::from_bits(0);
        }
        let neg = (v >> 63) != 0;
        let a = v.unsigned_abs();
        let len = 64 - a.leading_zeros(); // unbiased exponent len - 33; biased 94 + len
        let (e, frac) = if len <= 24 {
            (94 + len, (a << (24 - len)) & ((1u64 << 23) - 1))
        } else {
            let k = len - 24;
            let m = a >> k;
            let rem = a & ((1u64 << k) - 1);
            let half = 1u64 << (k - 1);
            let m = if rem > half || (rem == half && (m & 1) == 1) {
                m + 1
            } else {
                m
            };
            if m == 1u64 << 24 {
                (95 + len, 0)
            } else {
                (94 + len, m & ((1u64 << 23) - 1))
            }
        };
        f32::from_bits(((neg as u32) << 31) | (e << 23) | frac as u32)
    }

    /// Truncating conversion toward zero.
    #[inline]
    pub const fn to_i64(self) -> i64 {
        let q = self.0 >> 32;
        if self.0 < 0 && (self.0 & 0xFFFF_FFFF) != 0 {
            q + 1
        } else {
            q
        }
    }

    /// Truncating conversion toward zero, saturating to the `i32` range.
    #[inline]
    pub fn to_i32(self) -> i32 {
        let q = self.to_i64();
        if q > i32::MAX as i64 {
            i32::MAX
        } else if q < i32::MIN as i64 {
            i32::MIN
        } else {
            q as i32
        }
    }

    /// Round to nearest integer, ties to even (always exact range).
    #[inline]
    pub const fn round_i64(self) -> i64 {
        let v = self.0;
        let f = v >> 32; // floor
        let rem = (v as u64) & 0xFFFF_FFFF; // distance above floor, 2^-32 units
        if rem == 0 || rem < 0x8000_0000 {
            return f;
        }
        if rem > 0x8000_0000 {
            return f + 1;
        }
        if f & 1 == 0 {
            f
        } else {
            f + 1
        }
    }
}

impl From<i32> for Fix {
    fn from(v: i32) -> Fix {
        Fix::from_i32(v)
    }
}

impl core::ops::Neg for Fix {
    type Output = Fix;
    /// Saturating negation — see [`Fix::neg`]. The single edge case is
    /// `-MIN`, which clamps to [`Fix::MAX`] instead of wrapping back to
    /// `MIN`, keeping `a - b == a + (-b)` true for every operand pair.
    #[inline]
    fn neg(self) -> Fix {
        Fix::neg(self)
    }
}

// --------------------------- arithmetic operators --------------------------
//
// Every method in this section is total: it never panics, behaves
// identically in debug and release builds, and returns the same bits on
// every platform. The saturating forms are the default (the `core::ops`
// trait impls delegate to them, matching the rails of `exp`/`tan`/`asin`);
// `checked_*` reports overflow as `None` instead of clamping, and the
// `wrapping_*` family exposes the raw modular behaviour. The modular
// forms all wrap the ROUNDED result: the wide-domain arithmetic runs
// exactly and only the final narrowing takes the low 64 bits, so
// overflow moves the value by a multiple of `2^32` — modular
// arithmetic, not the bit shifter a wrap of the *unshifted* Q62.64
// product or quotient would be (those low bits are scale-misaligned
// garbage, which is why no such variant exists).

impl Fix {
    /// Saturating negation. The only edge is [`Fix::MIN`] (value `-2^31`),
    /// whose negation `+2^31` is not representable and clamps to
    /// [`Fix::MAX`] — the IEEE-754 `negate` analogue. Saturating rather
    /// than wrapping keeps `a - b == a + (-b)` true for every pair.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!((-Fix::ONE).raw(), -(1i64 << 32));
    /// assert_eq!(-Fix::MIN, Fix::MAX);
    /// ```
    #[inline]
    pub const fn neg(self) -> Fix {
        if self.0 == i64::MIN {
            Fix(i64::MAX)
        } else {
            Fix(-self.0)
        }
    }

    /// Saturating addition: `self + other`, clamped to the Q31.32 rails
    /// ([`Fix::MAX`] above, [`Fix::MIN`] below) instead of wrapping or
    /// panicking. Identical in debug and release, on every platform.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(2).add(Fix::from_i32(3)), Fix::from_i32(5));
    /// assert_eq!(Fix::MAX + Fix::ONE, Fix::MAX); // the rail, not overflow
    /// ```
    #[inline]
    pub const fn add(self, other: Fix) -> Fix {
        Fix(self.0.saturating_add(other.0))
    }

    /// Saturating subtraction: `self - other` with the same rails as
    /// [`Fix::add`]. With the saturating [`core::ops::Neg`] this satisfies
    /// `a.sub(b) == a.add(b.neg())` for every pair, including `b == MIN`.
    #[inline]
    pub const fn sub(self, other: Fix) -> Fix {
        Fix(self.0.saturating_sub(other.0))
    }

    /// Saturating multiplication, rounded with the house rule
    /// (round-half-up toward +infinity). The exact Q62.64 product of the
    /// two raw values is formed without loss by the software 128-bit
    /// limb multiply, narrowed back to Q31.32 with one half-up bump, and
    /// clamped to the rails.
    ///
    /// Ties are possible (unlike `sqrt`): a product sitting exactly halfway
    /// between two grid points rounds up, e.g. `2^-32 * 0.5` becomes
    /// `2^-32`, while `-2^-32 * 0.5` becomes `0`.
    ///
    /// ```
    /// use swmath::Fix;
    /// // 1.5 * 2.0 = 3.0 exactly
    /// assert_eq!(Fix::from_f64(1.5) * Fix::from_f64(2.0), Fix::from_i32(3));
    /// // 0.5 * 0.5 = 0.25 exactly
    /// let half = Fix::from_raw(1i64 << 31);
    /// assert_eq!(half * half, Fix::from_raw(1i64 << 30));
    /// ```
    #[inline]
    pub const fn mul(self, other: Fix) -> Fix {
        let p = mul_wide(self.0, other.0).rnd_shr(32);
        // p fits an i64 exactly when the 128-bit value is sign-extended:
        // non-negative with hi limb 0, or negative with hi limb -1.
        if (p.0 == 0 && p.1 <= i64::MAX as u64) || (p.0 == -1 && p.1 > i64::MAX as u64) {
            Fix(p.1 as i64)
        } else if p.0 < 0 {
            Fix(i64::MIN)
        } else {
            Fix(i64::MAX)
        }
    }

    /// Saturating division, rounded with the house rule (round-half-up
    /// toward +infinity): the quotient `self * 2^32 / other` is computed on
    /// the exact 128-bit dividend and narrowed with one half-up bump — the
    /// same restoring-divider primitive every other narrowing step of the
    /// library uses, and the golden tests assert the signed spec
    /// `floor((2*num + den) / (2*den))` bit-for-bit.
    ///
    /// Division by zero saturates instead of failing: a positive numerator
    /// clamps to [`Fix::MAX`], a negative one to [`Fix::MIN`] (the
    /// ±infinity analogue), and `0 / 0` maps to [`Fix::ZERO`] exactly like
    /// NaN in [`Fix::from_f64`]. Quotients beyond the rails clamp too:
    /// `MIN / -1` (true value `+2^63`) returns [`Fix::MAX`], while
    /// `MIN / 1.0` is exactly [`Fix::MIN`].
    ///
    /// ```
    /// use swmath::Fix;
    /// // 1/3 on the Q31.32 grid: the fraction .33 stays below the half bump
    /// assert_eq!(Fix::ONE.div(Fix::from_i32(3)).raw(), 1_431_655_765);
    /// // 2/3 has fraction .67 and rounds up
    /// assert_eq!(Fix::from_i32(2).div(Fix::from_i32(3)).raw(), 2_863_311_531);
    /// // rails: x/0 saturates in the direction of the numerator
    /// assert_eq!(Fix::ONE.div(Fix::ZERO), Fix::MAX);
    /// assert_eq!(Fix::ZERO.div(Fix::ZERO), Fix::ZERO);
    /// ```
    #[inline]
    pub const fn div(self, other: Fix) -> Fix {
        if other.0 == 0 {
            // rails in the direction of the numerator; 0/0 -> ZERO (the
            // NaN analogue of from_f64)
            return if self.0 > 0 {
                Fix::MAX
            } else if self.0 < 0 {
                Fix::MIN
            } else {
                Fix::ZERO
            };
        }
        // The quotient magnitude is round(|a| * 2^32 / |b|); the sign is
        // folded in afterwards. Working on magnitudes keeps the restoring
        // divider's invariants (divisor <= 2^63, so the doubled remainder
        // never wraps u64) valid for EVERY operand pair — the signed
        // wrapper `tan` uses doubles its divisor and therefore only holds
        // for |den| <= 2^62. The half-up rule composes with the sign
        // exactly: toward +infinity means a magnitude tie (rem*2 == d)
        // rounds up for positive quotients and down for negative ones.
        let n = self.0.unsigned_abs(); // <= 2^63
        let d = other.0.unsigned_abs(); // 1..=2^63
        let neg = (self.0 < 0) != (other.0 < 0);
        if n >> 32 >= d {
            // integer part of |a/b| >= 2^32: |q| >= 2^64, past both rails
            return Fix::from_raw(sat_i64(u64::MAX, neg));
        }
        let (q, rem) = udiv128_64(n >> 32, n << 32, d);
        let bump = if neg { rem * 2 > d } else { rem * 2 >= d };
        Fix::from_raw(sat_i64(q + bump as u64, neg))
    }

    /// The exact remainder of truncating division: `self - other * q`
    /// where `q` is the quotient rounded toward zero. The Q31.32 scale
    /// cancels between the raw operands, so the raw `i64` remainder IS the
    /// value-space remainder — no rounding anywhere, and the result always
    /// fits (its magnitude is below `|other|`; the one `i64` edge,
    /// `MIN % -1`, is exactly zero anyway). The sign follows the dividend.
    ///
    /// Note the deliberate asymmetry: [`Fix::div`] rounds half-up per the
    /// house rule, so `a == b * (a / b) + (a % b)` does NOT hold in
    /// general — `%` pairs with truncation, not with `/`. A zero divisor
    /// maps to [`Fix::ZERO`], the NaN analogue used everywhere.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(7) % Fix::from_i32(3), Fix::from_i32(1));
    /// assert_eq!(Fix::from_i32(-7) % Fix::from_i32(3), Fix::from_i32(-1));
    /// assert_eq!(Fix::ONE.rem(Fix::ZERO), Fix::ZERO);
    /// ```
    #[inline]
    pub const fn rem(self, other: Fix) -> Fix {
        if other.0 == 0 {
            return Fix::ZERO;
        }
        // wrapping_rem never panics; its only modular edge (MIN % -1)
        // wraps to 0, which is the exact mathematical remainder.
        Fix(self.0.wrapping_rem(other.0))
    }

    /// Modular (wrapping) addition of the raw Q31.32 words — the escape
    /// hatch for callers that want `i64` semantics instead of the rails.
    /// The result is the low 64 bits of the true sum, reinterpreted as
    /// Q31.32 (so overflow moves the value by a multiple of `2^31`).
    #[inline]
    pub const fn wrapping_add(self, other: Fix) -> Fix {
        Fix(self.0.wrapping_add(other.0))
    }

    /// Modular (wrapping) subtraction of the raw Q31.32 words; see
    /// [`Fix::wrapping_add`] for the exact semantics.
    #[inline]
    pub const fn wrapping_sub(self, other: Fix) -> Fix {
        Fix(self.0.wrapping_sub(other.0))
    }

    /// `Some(self + other)`, or `None` when the sum leaves the Q31.32
    /// range (i.e. when [`Fix::add`] would clamp).
    #[inline]
    pub const fn checked_add(self, other: Fix) -> Option<Fix> {
        match self.0.checked_add(other.0) {
            Some(v) => Some(Fix(v)),
            None => None,
        }
    }

    /// `Some(self - other)`, or `None` when the difference leaves the
    /// Q31.32 range (i.e. when [`Fix::sub`] would clamp).
    #[inline]
    pub const fn checked_sub(self, other: Fix) -> Option<Fix> {
        match self.0.checked_sub(other.0) {
            Some(v) => Some(Fix(v)),
            None => None,
        }
    }

    /// `Some(self * other)` with the [`Fix::mul`] rounding, or `None` when
    /// the rounded product leaves the Q31.32 range.
    #[inline]
    pub const fn checked_mul(self, other: Fix) -> Option<Fix> {
        let p = mul_wide(self.0, other.0).rnd_shr(32);
        if (p.0 == 0 && p.1 <= i64::MAX as u64) || (p.0 == -1 && p.1 > i64::MAX as u64) {
            Some(Fix(p.1 as i64))
        } else {
            None
        }
    }

    /// `Some(self / other)` with the [`Fix::div`] rounding, or `None` when
    /// the divisor is zero or the rounded quotient leaves the Q31.32 range.
    ///
    /// The boundary test is exact and uses no division: with `n = |self|`
    /// and `d = |other|` in raw units, the rounded quotient escapes `i64`
    /// iff `n * 2^33 >= (2^64 - 1) * d` for a positive quotient, or
    /// `n * 2^33 > (2^64 + 1) * d` for a negative one — the asymmetry
    /// because the exact negative boundary `-2^63` (`MIN / 1.0`) is still
    /// representable while `+2^63` is not. Both sides are 128-bit, but
    /// only their 64-bit limb pairs are compared (no `u128`, no overflow,
    /// same bits on every target).
    #[inline]
    pub const fn checked_div(self, other: Fix) -> Option<Fix> {
        if other.0 == 0 {
            return None;
        }
        let n = self.0.unsigned_abs(); // <= 2^63
        let d = other.0.unsigned_abs(); // >= 1
        // A = n * 2^33 as a (hi, lo) limb pair: lo keeps the bits that
        // shift past 64, hi the rest.
        let a_hi = n >> 31;
        let a_lo = n << 33;
        let neg = (self.0 < 0) != (other.0 < 0); // quotient sign
        let over = if neg {
            // exact boundary -2^63 is representable: strictly greater only
            a_hi > d || (a_hi == d && a_lo > d)
        } else {
            // (2^64 - 1) * d = (d - 1) * 2^64 + (2^64 - d)
            a_hi > d - 1 || (a_hi == d - 1 && a_lo >= 0u64.wrapping_sub(d))
        };
        if over {
            None
        } else {
            Some(self.div(other))
        }
    }

    /// Saturating absolute value. The only edge is [`Fix::MIN`] (value
    /// `-2^31`), whose magnitude `+2^31` is not representable and clamps
    /// to [`Fix::MAX`] — the same single-corner rule as [`Fix::neg`], so
    /// `abs` is total and every non-MIN input is exact.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(-5).abs(), Fix::from_i32(5));
    /// assert_eq!(Fix::from_i32(7).abs(), Fix::from_i32(7));
    /// assert_eq!(Fix::MIN.abs(), Fix::MAX);
    /// ```
    #[inline]
    pub const fn abs(self) -> Fix {
        if self.0 < 0 {
            self.neg()
        } else {
            self
        }
    }

    /// Modular (wrapping) negation of the raw word: `-MIN` wraps back to
    /// [`Fix::MIN`] instead of clamping to MAX, so the map is an exact
    /// involution on all `2^64` raw words. Use [`Fix::neg`] when the
    /// saturating corner (and the `a - b == a + (-b)` identity it buys)
    /// is wanted; use this when the raw word is the contract.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(-5).wrapping_neg(), Fix::from_i32(5));
    /// assert_eq!(Fix::MIN.wrapping_neg(), Fix::MIN);
    /// ```
    #[inline]
    pub const fn wrapping_neg(self) -> Fix {
        Fix(self.0.wrapping_neg())
    }

    /// Modular (wrapping) absolute value: `abs(MIN)` wraps the magnitude
    /// `2^63` back to [`Fix::MIN`] (the raw word is its own absolute
    /// value), where the saturating [`Fix::abs`] clamps to MAX. Every
    /// other input matches [`Fix::abs`] bit-for-bit.
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(-5).wrapping_abs(), Fix::from_i32(5));
    /// assert_eq!(Fix::MIN.wrapping_abs(), Fix::MIN);
    /// ```
    #[inline]
    pub const fn wrapping_abs(self) -> Fix {
        Fix(self.0.wrapping_abs())
    }

    /// `Some(-self)`, or `None` for [`Fix::MIN`] (whose negation `+2^31`
    /// is not representable — i.e. when [`Fix::neg`] would clamp).
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(5).checked_neg(), Some(Fix::from_i32(-5)));
    /// assert_eq!(Fix::MIN.checked_neg(), None);
    /// ```
    #[inline]
    pub const fn checked_neg(self) -> Option<Fix> {
        if self.0 == i64::MIN {
            None
        } else {
            Some(Fix(-self.0))
        }
    }

    /// `Some(|self|)` with the [`Fix::abs`] corner resolved, or `None`
    /// for [`Fix::MIN`] (whose magnitude `+2^31` is not representable —
    /// i.e. when [`Fix::abs`] would clamp).
    ///
    /// ```
    /// use swmath::Fix;
    /// assert_eq!(Fix::from_i32(-5).checked_abs(), Some(Fix::from_i32(5)));
    /// assert_eq!(Fix::MIN.checked_abs(), None);
    /// ```
    #[inline]
    pub const fn checked_abs(self) -> Option<Fix> {
        if self.0 == i64::MIN {
            None
        } else {
            Some(Fix(self.0.wrapping_abs()))
        }
    }

    /// Modular (wrapping) multiplication: the SAME exact 128-bit product
    /// and round-half-up narrowing as [`Fix::mul`], but the final step
    /// takes the low 64 bits of the rounded 128-bit result instead of
    /// clamping to the rails. Wherever the rounded product fits an `i64`
    /// the two agree bit-for-bit; past the rails the result is the
    /// correctly rounded product modulo `2^64` raw words (`2^32` value
    /// units), so overflow moves the value by a multiple of `2^32` — the
    /// same modular structure as [`Fix::wrapping_add`]. The arithmetic
    /// itself never wraps: only the final narrowing does, which is what
    /// keeps the result scale-aligned (a wrap of the *unshifted* Q62.64
    /// product would be a bit shifter, not arithmetic). Total, no panics.
    ///
    /// ```
    /// use swmath::Fix;
    /// // in range: identical to the saturating operator
    /// assert_eq!(Fix::from_f64(1.5).wrapping_mul(Fix::from_f64(2.0)), Fix::from_i32(3));
    /// // MAX * 2.0: the true rounded product is 2^64 - 2, which wraps to -2
    /// assert_eq!(Fix::MAX.wrapping_mul(Fix::from_i32(2)).raw(), -2);
    /// // MIN * MIN: the rounded product is 2^94, a multiple of 2^64: zero
    /// assert_eq!(Fix::MIN.wrapping_mul(Fix::MIN), Fix::ZERO);
    /// ```
    #[inline]
    pub const fn wrapping_mul(self, other: Fix) -> Fix {
        Fix(mul_wide(self.0, other.0).rnd_shr(32).1 as i64)
    }

    /// Modular (wrapping) division: the same house rounding as
    /// [`Fix::div`] (round-half-up toward +infinity, signs folded through
    /// magnitudes), but the final step takes the rounded quotient modulo
    /// `2^64` raw words instead of clamping. Wherever the rounded
    /// quotient fits an `i64` the two agree bit-for-bit; past the rails
    /// the result is the correctly rounded quotient mod `2^64` — the one
    /// corner `i64` knows, a true quotient of `+2^63` (`MIN / 1.0`),
    /// wraps to [`Fix::MIN`], and `MIN / -1.0` (true `+2^95`) wraps to
    /// zero. Division by zero keeps the [`Fix::div`] rail rule (a
    /// positive numerator maps to MAX, a negative one to MIN, `0/0` to
    /// ZERO): those results are in range, so nothing wraps. Total, no
    /// panics.
    ///
    /// The low quotient word is formed without ever materializing the
    /// (possibly 96-bit) quotient: with `hi = |a| >> 32` split as
    /// `hi = h1 * d + h0`, the dividend's residue is `h0 * 2^64 + lo`
    /// (below `d * 2^64`, so the quotient word fits) and its division
    /// remainder is the true `N mod d` — the high chunk `h1 * 2^64` is a
    /// multiple of the modulus and drops out.
    ///
    /// ```
    /// use swmath::Fix;
    /// // in range: identical to the saturating operator
    /// assert_eq!(Fix::ONE.wrapping_div(Fix::from_i32(3)).raw(), 1_431_655_765);
    /// // 0.5 / 2^-32: the true quotient +2^63 wraps to MIN (div clamps to MAX)
    /// assert_eq!(Fix::from_raw(1i64 << 31).wrapping_div(Fix::from_raw(1)), Fix::MIN);
    /// assert_eq!(Fix::from_raw(1i64 << 31).div(Fix::from_raw(1)), Fix::MAX);
    /// // MIN / -2^-32 (raw -1): the true quotient +2^95 is a multiple of 2^64: zero
    /// assert_eq!(Fix::MIN.wrapping_div(Fix::from_raw(-1)), Fix::ZERO);
    /// ```
    #[inline]
    pub const fn wrapping_div(self, other: Fix) -> Fix {
        if other.0 == 0 {
            return if self.0 > 0 {
                Fix::MAX
            } else if self.0 < 0 {
                Fix::MIN
            } else {
                Fix::ZERO
            };
        }
        let n = self.0.unsigned_abs(); // <= 2^63
        let d = other.0.unsigned_abs(); // >= 1
        let neg = (self.0 < 0) != (other.0 < 0);
        let hi = n >> 32;
        let lo = n << 32;
        let h0 = hi % d;
        let (q_low, rem) = udiv128_64(h0, lo, d);
        let bump = if neg { rem * 2 > d } else { rem * 2 >= d };
        // q_low + bump <= 2^64: the extreme wraps to 0, which IS the
        // correct residue of a rounded quotient of exactly +-2^64
        let mag = q_low.wrapping_add(bump as u64);
        Fix(if neg { mag.wrapping_neg() as i64 } else { mag as i64 })
    }

    /// Fused multiply-accumulate: `self * b + c` with the product and the
    /// addend accumulated EXACTLY in the 128-bit register and one single
    /// round-half-up narrowing at the end, saturating at the Q31.32 rails.
    ///
    /// Wherever [`Fix::mul`] followed by [`Fix::add`] never clamps, the two
    /// forms agree bit-for-bit: the addend is an integer number of grid
    /// steps, so `round(p + c) == round(p) + c` and the second narrowing of
    /// the split form has nothing left to round (proven and property-tested;
    /// 12k draws, zero divergences). The fused form earns its keep
    /// in the saturation paths: the product is never narrowed first, so a
    /// product that leaves the type no longer rails before the addend can
    /// pull the true sum back — `MAX.fma(1.5, MIN)` returns the true sum
    /// `2^30 - 2^-32` where `MAX.mul(1.5).add(MIN)` returns `-2^-32`
    /// (`MAX * 1.5` saturated to `MAX` before the subtraction happened).
    ///
    /// Wherever the true `self * b + c` fits the type, the result is its
    /// *nearest* representable value (correctly rounded, ties toward
    /// +infinity): the exact sum `a_raw * b_raw + c_raw * 2^32` is bounded
    /// by `2^126 + 2^95 < 2^127`, one full bit inside the 128-bit register,
    /// so nothing is rounded before the single half-up narrowing. This is
    /// the same correctly-rounded contract as `lerp`, `hypot` and `sqrt`.
    ///
    /// ```
    /// use swmath::Fix;
    /// // dyadic sums are exact: 1.5 * 2.0 + 0.25 == 3.25
    /// let x = Fix::from_f64(1.5).fma(Fix::from_f64(2.0), Fix::from_f64(0.25));
    /// assert_eq!(x, Fix::from_f64(3.25));
    /// // half-grid ties round up (toward +infinity): 3 raw * 0.5 - 2 raw
    /// // == -0.5 raw, a tie rounding up to zero
    /// let t = Fix::from_raw(3).fma(Fix::from_raw(1 << 31), Fix::from_raw(-2));
    /// assert_eq!(t, Fix::ZERO);
    /// // the product rails but the true sum fits — the fused form wins:
    /// let y = Fix::MAX.fma(Fix::from_f64(1.5), Fix::MIN);
    /// assert_eq!(y.raw(), (1i64 << 62) - 1); // 2^30 - 2^-32, the true sum
    /// assert_eq!(Fix::MAX.mul(Fix::from_f64(1.5)).add(Fix::MIN).raw(), -1);
    /// ```
    #[inline]
    pub const fn fma(self, b: Fix, c: Fix) -> Fix {
        // exact product at scale 2^64 (Q62.64), exact addend at the same
        // scale (c_raw * 2^32 — |c_raw| < 2^63, the shift never truncates),
        // exact sum: |a_raw * b_raw| <= 2^126, |c_raw << 32| <= 2^95, so the
        // total stays below 2^127 with a full bit of headroom
        let p = mul_wide(self.0, b.0);
        let s = p.add_wide(wn(c.0).shl32());
        // one round-half-up narrowing of the exact sum, then the same fit
        // check and rail fold as mul (a rounded sum of exactly -2^63 is the
        // representable MIN; exactly +2^63 clamps to MAX)
        let q = s.rnd_shr(32);
        if (q.0 == 0 && q.1 <= i64::MAX as u64) || (q.0 == -1 && q.1 > i64::MAX as u64) {
            Fix(q.1 as i64)
        } else if q.0 < 0 {
            Fix(i64::MIN)
        } else {
            Fix(i64::MAX)
        }
    }

    /// `Some(self.fma(b, c))`, or `None` when the single-rounded sum leaves
    /// the Q31.32 range (i.e. when [`Fix::fma`] would clamp). The decision
    /// is exact — the 128-bit accumulation is rounded once and tested — so
    /// `checked_fma` is `Some` in exactly the cases where a product that
    /// leaves the type is pulled back in range by the addend
    /// (`checked_mul` reports `None` for the same inputs, which is why the
    /// `checked_mul(..).and_then(add)` composition cannot replace it).
    ///
    /// ```
    /// use swmath::Fix;
    /// // MAX * 1.5 leaves the type, MIN pulls the sum back in:
    /// assert_eq!(
    ///     Fix::MAX.checked_fma(Fix::from_f64(1.5), Fix::MIN).map(Fix::raw),
    ///     Some((1i64 << 62) - 1)
    /// );
    /// // the plain sum past the rails reports None, like checked_mul:
    /// assert_eq!(Fix::MAX.checked_fma(Fix::from_i32(2), Fix::ZERO), None);
    /// assert_eq!(Fix::MIN.checked_fma(Fix::MIN, Fix::MAX), None);
    /// ```
    #[inline]
    pub const fn checked_fma(self, b: Fix, c: Fix) -> Option<Fix> {
        let p = mul_wide(self.0, b.0);
        let s = p.add_wide(wn(c.0).shl32());
        let q = s.rnd_shr(32);
        if (q.0 == 0 && q.1 <= i64::MAX as u64) || (q.0 == -1 && q.1 > i64::MAX as u64) {
            Some(Fix(q.1 as i64))
        } else {
            None
        }
    }

    /// Modular (wrapping) fused multiply-accumulate: the SAME exact 128-bit
    /// sum and round-half-up narrowing as [`Fix::fma`], but the final step
    /// takes the low 64 bits of the rounded result instead of clamping —
    /// the M14 scale-aligned modular rule (overflow moves the value by a
    /// multiple of `2^32` value units, the same modular structure as
    /// [`Fix::wrapping_mul`], which this reduces to for `c == ZERO`).
    /// Total, no panics.
    ///
    /// ```
    /// use swmath::Fix;
    /// // in range: identical to the saturating form
    /// assert_eq!(
    ///     Fix::from_f64(1.5).wrapping_fma(Fix::from_f64(2.0), Fix::from_f64(0.25)),
    ///     Fix::from_f64(3.25)
    /// );
    /// // MAX * 2.0: the rounded sum 2^64 - 2 wraps to -2 (== wrapping_mul)
    /// assert_eq!(Fix::MAX.wrapping_fma(Fix::from_i32(2), Fix::ZERO).raw(), -2);
    /// // MIN * MIN: the rounded product 2^94 is a multiple of 2^64 and
    /// // drops out of the modulus; the addend survives:
    /// assert_eq!(Fix::MIN.wrapping_fma(Fix::MIN, Fix::ONE), Fix::ONE);
    /// ```
    #[inline]
    pub const fn wrapping_fma(self, b: Fix, c: Fix) -> Fix {
        let p = mul_wide(self.0, b.0);
        let s = p.add_wide(wn(c.0).shl32());
        Fix(s.rnd_shr(32).1 as i64)
    }
}

// The core::ops traits delegate to the saturating inherent methods, so
// operator syntax and explicit calls can never drift apart. (Trait methods
// cannot be `const fn` on stable Rust; const contexts use the inherent
// forms, see the tests.) Every operator is total: no panics, identical
// bits in debug and release, identical bits on every platform.

impl core::ops::Add for Fix {
    type Output = Fix;
    /// Saturating addition — see [`Fix::add`].
    #[inline]
    fn add(self, other: Fix) -> Fix {
        self.add(other)
    }
}

impl core::ops::Sub for Fix {
    type Output = Fix;
    /// Saturating subtraction — see [`Fix::sub`].
    #[inline]
    fn sub(self, other: Fix) -> Fix {
        self.sub(other)
    }
}

impl core::ops::Mul for Fix {
    type Output = Fix;
    /// Saturating, round-half-up multiplication — see [`Fix::mul`].
    #[inline]
    fn mul(self, other: Fix) -> Fix {
        self.mul(other)
    }
}

impl core::ops::Div for Fix {
    type Output = Fix;
    /// Saturating, round-half-up division — see [`Fix::div`].
    #[inline]
    fn div(self, other: Fix) -> Fix {
        self.div(other)
    }
}

impl core::ops::Rem for Fix {
    type Output = Fix;
    /// Exact truncating remainder — see [`Fix::rem`].
    #[inline]
    fn rem(self, other: Fix) -> Fix {
        self.rem(other)
    }
}

/// `round-half-even(mant * 2^sh)` as an `i64`, saturating at Q31.32 limits.
/// `mant` is a float significand (< 2^53); `sh` may be any i32 exponent.
fn round_shift_i64(mant: u64, sh: i32, neg: bool) -> i64 {
    if sh >= 0 {
        if sh >= 63 || mant > ((i64::MAX as u64) >> sh) {
            return saturate(neg);
        }
        let q = (mant << sh) as i64;
        return if neg { -q } else { q };
    }
    let k = (-(sh as i64)) as u32; // 1..=~1042
    if k >= 64 {
        // mant < 2^53, value*2^32 < 2^-11: rounds to zero.
        return 0;
    }
    let q0 = mant >> k;
    let rem = mant & ((1u64 << k) - 1);
    let half = 1u64 << (k - 1);
    let q0 = if rem > half || (rem == half && (q0 & 1) == 1) {
        q0 + 1
    } else {
        q0
    };
    let q = q0 as i64;
    if neg { -q } else { q }
}

#[inline]
fn saturate(neg: bool) -> i64 {
    if neg {
        i64::MIN
    } else {
        i64::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_f64_exact_dyadics() {
        assert_eq!(Fix::from_f64(0.0), Fix::ZERO);
        assert_eq!(Fix::from_f64(-0.0), Fix::ZERO);
        assert_eq!(Fix::from_f64(1.0), Fix::ONE);
        assert_eq!(Fix::from_f64(-1.0), Fix::from_raw(-1i64 << 32));
        assert_eq!(Fix::from_f64(0.5), Fix::from_raw(1i64 << 31));
        assert_eq!(Fix::from_f64(2.25), Fix::from_raw(9i64 << 30));
        assert_eq!(Fix::from_f64(2f64.powi(30)), Fix::from_raw(1i64 << 62));
    }

    #[test]
    fn from_f64_rounding_ties_to_even() {
        // 2^-33 * 2^32 = 0.5 ulp: tie, rounds to even (0).
        assert_eq!(Fix::from_f64(2f64.powi(-33)), Fix::ZERO);
        // 1.5 ulp: tie on odd -> up to 2.
        assert_eq!(Fix::from_f64(3.0 * 2f64.powi(-33)), Fix::from_raw(2));
        // 2.5 ulp: tie on even -> stays 2.
        assert_eq!(Fix::from_f64(5.0 * 2f64.powi(-33)), Fix::from_raw(2));
        // 3.5 ulp: tie on odd -> 4.
        assert_eq!(Fix::from_f64(7.0 * 2f64.powi(-33)), Fix::from_raw(4));
        // -1.5 ulp: tie on odd -> -2.
        assert_eq!(Fix::from_f64(-3.0 * 2f64.powi(-33)), Fix::from_raw(-2));
        // just above half -> 1.
        assert_eq!(Fix::from_f64(2f64.powi(-32) * 1.0000001), Fix::from_raw(1));
    }

    #[test]
    fn from_f64_saturation_and_nan() {
        assert_eq!(Fix::from_f64(f64::INFINITY), Fix::MAX);
        assert_eq!(Fix::from_f64(f64::NEG_INFINITY), Fix::MIN);
        assert_eq!(Fix::from_f64(f64::NAN), Fix::ZERO);
        assert_eq!(Fix::from_f64(-f64::NAN), Fix::ZERO);
        assert_eq!(Fix::from_f64(1e300), Fix::MAX);
        assert_eq!(Fix::from_f64(-1e300), Fix::MIN);
        // The exact Q31.32 boundary -2^31 is representable.
        assert_eq!(Fix::from_f64(-2147483648.0), Fix::MIN);
        // Largest f64 below 2^31 does not saturate.
        let x = 2147483520.0f64; // 2^31 - 2^7
        assert_eq!(Fix::from_f64(x), Fix::from_raw(2147483520i64 << 32));
        // f32::MAX saturates through from_f32.
        assert_eq!(Fix::from_f32(f32::MAX), Fix::MAX);
        assert_eq!(Fix::from_f32(f32::NAN), Fix::ZERO);
        assert_eq!(Fix::from_f32(1.5f32), Fix::from_raw(3i64 << 31));
        // f32 subnormal smallest: rounds to zero.
        assert_eq!(Fix::from_f32(f32::from_bits(1)), Fix::ZERO);
    }

    // the literal is deliberately a truncated pi (non-dyadic test value)
    #[allow(clippy::approx_constant)]
    #[test]
    fn f64_roundtrip_exact() {
        // For |x| < 2^31 dyadic with <= 53 significant bits the conversion is
        // exact both ways.
        let xs = [
            0.0, 1.0, -1.0, 0.5, 123456789.5, 2147483520.0, -2147483648.0, 0.15625, 2f64.powi(-30),
        ];
        for &x in &xs {
            assert_eq!(Fix::from_f64(x).to_f64(), x, "x = {x}");
        }
        // Non-dyadic values round to nearest: back-and-forth error <= half ulp.
        for &x in &[2.0e-9f64, 0.1, 3.14159265358979, -271828.1828] {
            let y = Fix::from_f64(x).to_f64();
            assert!((y - x).abs() <= 2f64.powi(-33), "x = {x}");
        }
        // Raw roundtrip: raw -> f64 -> raw is exact for every raw value that
        // fits in 53 bits.
        for raw in [1i64, 123456789012345, (1i64 << 52) - 1, -(1i64 << 52)] {
            let back = Fix::from_f64(Fix::from_raw(raw).to_f64()).raw();
            assert_eq!(back, raw, "raw = {raw}");
        }
    }

    #[test]
    fn integer_conversions() {
        assert_eq!(Fix::from_i32(-7).raw(), -7i64 << 32);
        assert_eq!(Fix::from_i64_saturating(1 << 30), Fix::from_raw(1i64 << 62));
        assert_eq!(Fix::from_i64_saturating(-(1i64 << 31)), Fix::MIN); // exact
        assert_eq!(Fix::from_i64_saturating(1i64 << 31), Fix::MAX);
        // trunc toward zero
        assert_eq!(Fix::from_raw(2 * (1i64 << 32) + (1i64 << 31)).to_i64(), 2);
        assert_eq!(Fix::from_raw(-(3i64 << 32) + 5).to_i64(), -2);
        assert_eq!(Fix::from_raw(-(3i64 << 32)).to_i64(), -3);
        // round to nearest, ties to even
        assert_eq!(Fix::from_raw(5 * (1i64 << 31)).round_i64(), 2); // 2.5 -> 2
        assert_eq!(Fix::from_raw(7 * (1i64 << 31)).round_i64(), 4); // 3.5 -> 4
        assert_eq!(Fix::from_raw(-5 * (1i64 << 31)).round_i64(), -2); // -2.5 -> -2
        assert_eq!(Fix::from_raw(-7 * (1i64 << 31)).round_i64(), -4); // -3.5 -> -4
        assert_eq!(Fix::from_raw(1i64 << 31).round_i64(), 0); // 0.5 -> 0
        assert_eq!(Fix::from_raw(-(1i64 << 31)).round_i64(), 0); // -0.5 -> 0
        assert_eq!(Fix::from_f64(1e10).to_i32(), i32::MAX);
        assert_eq!(Fix::from_f64(-1e10).to_i32(), i32::MIN);
    }

    // ---------------- M7: arithmetic operators ----------------

    /// Independent reference (test-only): `round_half_up((a*b) >> 32)`
    /// via exact `i128` floor division, saturating. The library core never
    /// touches `i128`; tests may, like the sqrt suite's u128 oracle.
    fn ref_mul_raw(a: i64, b: i64) -> i64 {
        let p = a as i128 * b as i128;
        let q = (2 * p + (1i128 << 32)).div_euclid(1i128 << 33);
        q.clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }

    /// Independent reference (test-only): `round_half_up((a << 32) / b)`
    /// via exact `i128` floor division, saturating; `b != 0`. Uses the
    /// same `floor((2*num + den) / (2*den))` spec the core implements,
    /// but derives it through a different (128-bit) arithmetic path.
    fn ref_div_q(a: i64, b: i64) -> i128 {
        let m = 2 * ((a as i128) << 32) + b as i128;
        let d = 2 * b as i128;
        // floor(m/d): div_euclid floors only for a positive divisor, so
        // negate both when d < 0 (floor(m/d) == floor((-m)/(-d))).
        if d < 0 {
            (-m).div_euclid(-d)
        } else {
            m.div_euclid(d)
        }
    }

    fn ref_div_raw(a: i64, b: i64) -> i64 {
        ref_div_q(a, b).clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }

    #[test]
    fn ops_add_sub_saturating_and_exact() {
        // exact arithmetic inside the range
        assert_eq!(Fix::from_i32(2).add(Fix::from_i32(3)), Fix::from_i32(5));
        assert_eq!(Fix::from_i32(2) + Fix::from_i32(3), Fix::from_i32(5));
        assert_eq!(Fix::from_i32(2) - Fix::from_i32(7), Fix::from_i32(-5));
        // halves are exact
        let half = Fix::from_raw(1i64 << 31);
        assert_eq!(half + half, Fix::ONE);
        // rails on both sides
        assert_eq!(Fix::MAX + Fix::ONE, Fix::MAX);
        assert_eq!(Fix::MAX + Fix::MAX, Fix::MAX);
        assert_eq!(Fix::MIN - Fix::ONE, Fix::MIN);
        assert_eq!(Fix::MIN + Fix::MIN, Fix::MIN);
        assert_eq!(Fix::MAX - Fix::MIN, Fix::MAX);
        // saturating Neg keeps a - b == a + (-b) for every pair
        assert_eq!(Fix::ZERO - Fix::MIN, Fix::MAX);
        assert_eq!(Fix::ZERO + (-Fix::MIN), Fix::MAX);
        assert_eq!(-Fix::MIN, Fix::MAX);
        assert_eq!(Fix::MIN.neg(), Fix::MAX);
        assert_eq!(-Fix::ONE, Fix::from_raw(-(1i64 << 32)));
        assert_eq!(-Fix::ZERO, Fix::ZERO);
        // wrapping variants are the raw modular ones (the modular sum of
        // MAX and ONE is MIN + 2^32 - 1, not MIN)
        assert_eq!(
            Fix::MAX.wrapping_add(Fix::ONE),
            Fix::from_raw(i64::MIN + (1i64 << 32) - 1)
        );
        assert_eq!(
            Fix::MIN.wrapping_sub(Fix::ONE),
            Fix::from_raw(i64::MAX - (1i64 << 32) + 1)
        );
        // checked variants
        assert_eq!(Fix::MAX.checked_add(Fix::ONE), None);
        assert_eq!(Fix::MAX.checked_add(Fix::ZERO), Some(Fix::MAX));
        assert_eq!(Fix::MIN.checked_sub(Fix::ONE), None);
        // MAX - MIN is 2^64 - 1 in value terms: past the positive rail
        assert_eq!(Fix::MAX.checked_sub(Fix::MIN), None);
        assert_eq!(Fix::MIN.checked_sub(Fix::MIN), Some(Fix::ZERO));
        assert_eq!(Fix::MIN.checked_add(Fix::MIN), None);
        assert_eq!(Fix::ZERO.checked_sub(Fix::MAX), Some(Fix::from_raw(-(i64::MAX))));
    }

    #[test]
    fn ops_mul_matches_reference() {
        // dense sweep over boundary-adjacent magnitudes, both signs
        let edge = [
            0i64,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            1 << 31,
            -(1 << 31),
            (1 << 31) + 1,
            -((1 << 31) + 1),
            (1 << 31) - 1,
            -(1 << 32),
            1 << 32,
            (1 << 32) - 1,
        ];
        for &a in &edge {
            for &b in &edge {
                assert_eq!(
                    Fix::from_raw(a).mul(Fix::from_raw(b)).raw(),
                    ref_mul_raw(a, b),
                    "a = {a}, b = {b}"
                );
                assert_eq!(
                    Fix::from_raw(a).checked_mul(Fix::from_raw(b)).map(Fix::raw),
                    {
                        let want = ref_mul_raw(a, b);
                        // Some exactly when the reference did not clamp
                        let p = a as i128 * b as i128;
                        let q = (2 * p + (1i128 << 32)).div_euclid(1i128 << 33);
                        if q >= i64::MIN as i128 && q <= i64::MAX as i128 {
                            Some(want)
                        } else {
                            None
                        }
                    },
                    "checked a = {a}, b = {b}"
                );
            }
        }
        // deterministic pseudo-random sweep over the whole raw space
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..4000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (state >> 1) as i64;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (state >> 1) as i64;
            assert_eq!(
                Fix::from_raw(a).mul(Fix::from_raw(b)).raw(),
                ref_mul_raw(a, b),
                "a = {a}, b = {b}"
            );
        }
    }

    #[test]
    fn ops_mul_ties_round_half_up() {
        // every odd raw times raw 2^31 lands exactly on a half-grid point:
        // half-up means toward +infinity, so negative ties go UP (toward
        // zero here) and positive ties go UP (away from zero)
        assert_eq!(Fix::from_raw(1).mul(Fix::from_raw(1 << 31)).raw(), 1);
        assert_eq!(Fix::from_raw(3).mul(Fix::from_raw(1 << 31)).raw(), 2);
        assert_eq!(Fix::from_raw(-1).mul(Fix::from_raw(1 << 31)).raw(), 0);
        assert_eq!(Fix::from_raw(-3).mul(Fix::from_raw(1 << 31)).raw(), -1);
        // the whole odd tie family against the reference
        for a in -999i64..=999 {
            if a % 2 == 0 {
                continue;
            }
            assert_eq!(
                Fix::from_raw(a).mul(Fix::from_raw(1 << 31)).raw(),
                ref_mul_raw(a, 1 << 31),
                "a = {a}"
            );
        }
        // value-level exactness: dyadic products never round
        let half = Fix::from_raw(1i64 << 31);
        assert_eq!(half * half, Fix::from_raw(1i64 << 30));
        assert_eq!(Fix::from_f64(1.5) * Fix::from_f64(2.0), Fix::from_i32(3));
        assert_eq!(Fix::from_f64(-0.75) * Fix::from_f64(4.0), Fix::from_i32(-3));
        // saturated products
        assert_eq!(Fix::MIN.mul(Fix::ONE), Fix::MIN); // exactly representable
        assert_eq!(Fix::MIN.mul(Fix::from_raw(-(1i64 << 32))), Fix::MAX); // +2^63
        assert_eq!(Fix::MIN.mul(Fix::from_i32(2)), Fix::MIN);
        assert_eq!(Fix::MIN.mul(Fix::from_i32(-2)), Fix::MAX);
        assert_eq!(Fix::MAX.mul(Fix::MAX), Fix::MAX);
        assert_eq!(Fix::ZERO.mul(Fix::MAX), Fix::ZERO);
        assert_eq!(Fix::from_i32(-3).mul(Fix::from_i32(-2)), Fix::from_i32(6));
        // checked agrees with the rails
        assert_eq!(Fix::MIN.checked_mul(Fix::ONE), Some(Fix::MIN));
        // MIN * (-1 raw ulp) = +0.5, exactly representable
        assert_eq!(
            Fix::MIN.checked_mul(Fix::from_raw(-1)),
            Some(Fix::from_raw(1 << 31))
        );
        // MIN * (-1.0) = +2^63, past the positive rail
        assert_eq!(Fix::MIN.checked_mul(Fix::from_raw(-(1i64 << 32))), None);
        assert_eq!(Fix::MAX.checked_mul(Fix::MAX), None);
        assert_eq!(
            Fix::from_raw(-1).checked_mul(Fix::from_raw(1 << 31)),
            Some(Fix::ZERO)
        );
    }

    #[test]
    fn ops_div_matches_reference() {
        // dense small sweep with mixed signs and fractional divisors
        let divisors = [-3i64, -2, -1, 1, 2, 3, 1 << 31, -(1 << 31), 1 << 32, -(1 << 32)];
        for a in -200i64..=200 {
            for &b in &divisors {
                assert_eq!(
                    Fix::from_raw(a).div(Fix::from_raw(b)).raw(),
                    ref_div_raw(a, b),
                    "a = {a}, b = {b}"
                );
            }
        }
        // deterministic pseudo-random sweep over the whole raw space,
        // covering the huge-quotient saturation paths
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..4000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (state >> 1) as i64;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (state >> 1) as i64;
            if b == 0 {
                continue;
            }
            assert_eq!(
                Fix::from_raw(a).div(Fix::from_raw(b)).raw(),
                ref_div_raw(a, b),
                "a = {a}, b = {b}"
            );
        }
    }

    #[test]
    fn ops_div_ties_round_half_up() {
        // every odd raw divided by raw 2^33 (value 2.0) has a quotient of
        // exactly (odd)/2 ulps: a true half-grid tie, bumped toward +inf
        assert_eq!(Fix::from_raw(3).div(Fix::from_raw(1 << 33)).raw(), 2);
        assert_eq!(Fix::from_raw(5).div(Fix::from_raw(1 << 33)).raw(), 3);
        assert_eq!(Fix::from_raw(1).div(Fix::from_raw(1 << 33)).raw(), 1);
        assert_eq!(Fix::from_raw(-1).div(Fix::from_raw(1 << 33)).raw(), 0);
        assert_eq!(Fix::from_raw(-3).div(Fix::from_raw(1 << 33)).raw(), -1);
        assert_eq!(Fix::from_raw(-5).div(Fix::from_raw(1 << 33)).raw(), -2);
        for a in -999i64..=999 {
            if a % 2 == 0 {
                continue;
            }
            assert_eq!(
                Fix::from_raw(a).div(Fix::from_raw(1 << 33)).raw(),
                ref_div_raw(a, 1 << 33),
                "a = {a}"
            );
        }
        // exact quotients do not round at all
        assert_eq!(Fix::from_raw(3).div(Fix::from_raw(2)), Fix::from_raw(3 * (1i64 << 31)));
        assert_eq!(Fix::from_raw(-3).div(Fix::from_raw(2)), Fix::from_raw(-3 * (1i64 << 31)));
        assert_eq!(Fix::ONE.div(Fix::from_raw(1 << 31)), Fix::from_i32(2));
    }

    #[test]
    fn ops_div_identities_and_rails() {
        // division by one is exact; self-division is exactly one
        let xs = [
            Fix::MAX,
            Fix::MIN,
            Fix::from_f64(0.1),
            Fix::from_raw(12345),
            Fix::from_i32(-7),
        ];
        for &x in &xs {
            assert_eq!(x.div(Fix::ONE), x, "x = {x:?}");
            if x != Fix::ZERO {
                assert_eq!(x.div(x), Fix::ONE, "x = {x:?}");
            }
        }
        // division by zero: rails by numerator sign, 0/0 = ZERO
        assert_eq!(Fix::ONE.div(Fix::ZERO), Fix::MAX);
        assert_eq!(Fix::from_i32(1).div(Fix::ZERO), Fix::MAX);
        assert_eq!(Fix::from_i32(-1).div(Fix::ZERO), Fix::MIN);
        assert_eq!(Fix::MAX.div(Fix::ZERO), Fix::MAX);
        assert_eq!(Fix::MIN.div(Fix::ZERO), Fix::MIN);
        assert_eq!(Fix::ZERO.div(Fix::ZERO), Fix::ZERO);
        // saturation edges: MIN / -1 = +2^63 clamps to MAX, while
        // MIN / 1.0 (exact -2^63) and MIN / 2.0 (exact -2^30) are exact
        assert_eq!(Fix::MIN.div(Fix::from_raw(-1)), Fix::MAX);
        assert_eq!(Fix::MIN.div(Fix::ONE), Fix::MIN);
        assert_eq!(
            Fix::MIN.div(Fix::from_i32(2)),
            Fix::from_raw(-4611686018427387904)
        );
        assert_eq!(Fix::MAX.div(Fix::ONE), Fix::MAX);
        // 1/3 stays below the half bump, 2/3 crosses it
        assert_eq!(Fix::ONE.div(Fix::from_i32(3)).raw(), 1_431_655_765);
        assert_eq!(Fix::ONE.div(Fix::from_i32(-3)).raw(), -1_431_655_765);
        assert_eq!(Fix::from_i32(2).div(Fix::from_i32(3)).raw(), 2_863_311_531);
        // the huge-quotient case: ONE / (3 raw ulps) = 2^32/3 * 2^32
        assert_eq!(
            Fix::ONE.div(Fix::from_raw(3)).raw(),
            6_148_914_691_236_517_205
        );
    }

    #[test]
    fn ops_checked_div_boundaries() {
        // exact Some at both rails
        assert_eq!(Fix::MAX.checked_div(Fix::ONE), Some(Fix::MAX));
        assert_eq!(Fix::MIN.checked_div(Fix::ONE), Some(Fix::MIN));
        assert_eq!(
            Fix::MIN.checked_div(Fix::from_i32(2)),
            Some(Fix::from_raw(-4611686018427387904))
        );
        assert_eq!(
            Fix::ONE.checked_div(Fix::from_raw(1 << 31)),
            Some(Fix::from_i32(2))
        );
        // and None exactly past them
        assert_eq!(Fix::MAX.checked_div(Fix::from_raw(1 << 31)), None); // 2^63-... > MAX
        assert_eq!(Fix::MIN.checked_div(Fix::from_raw(1 << 31)), None); // -2^64
        assert_eq!(Fix::MIN.checked_div(Fix::from_raw(-1)), None); // +2^63
        assert_eq!(Fix::MIN.checked_div(Fix::from_raw(-2)), None); // +2^62 * ... out
        // zero divisor
        assert_eq!(Fix::ONE.checked_div(Fix::ZERO), None);
        assert_eq!(Fix::ZERO.checked_div(Fix::ZERO), None);
        // checked agrees with the saturating op wherever it is Some, and
        // with the exact reference wherever it is None
        let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
        for _ in 0..4000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (state >> 1) as i64;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (state >> 1) as i64;
            if b == 0 {
                continue;
            }
            match Fix::from_raw(a).checked_div(Fix::from_raw(b)) {
                Some(v) => {
                    assert_eq!(v.raw(), ref_div_raw(a, b), "a = {a}, b = {b}")
                }
                None => {
                    let q = ref_div_q(a, b);
                    assert!(
                        q > i64::MAX as i128 || q < i64::MIN as i128,
                        "false None: a = {a}, b = {b}, q = {q}"
                    );
                }
            }
        }
    }

    #[test]
    fn ops_rem_is_exact_truncating() {
        // value-space remainder, sign follows the dividend
        assert_eq!(Fix::from_i32(7).rem(Fix::from_i32(3)), Fix::from_i32(1));
        assert_eq!(Fix::from_i32(-7).rem(Fix::from_i32(3)), Fix::from_i32(-1));
        assert_eq!(Fix::from_i32(7).rem(Fix::from_i32(-3)), Fix::from_i32(1));
        assert_eq!(Fix::from_i32(-7).rem(Fix::from_i32(-3)), Fix::from_i32(-1));
        assert_eq!(Fix::from_i32(7) % Fix::from_i32(3), Fix::from_i32(1));
        // the exact division identity holds against TRUNCATED division:
        // a == b * trunc(a/b) + (a % b) for every bounded pair
        for a in -500i64..=500 {
            for &b in &[-7i64, -3, -2, -1, 1, 2, 3, 7, 1 << 31, -(1 << 31)] {
                let r = Fix::from_raw(a).rem(Fix::from_raw(b)).raw();
                assert!(r.unsigned_abs() < b.unsigned_abs(), "|r| < |b|: a = {a}, b = {b}, r = {r}");
                let q = a / b; // i64 / truncates toward zero
                assert_eq!(
                    b.wrapping_mul(q).wrapping_add(r),
                    a,
                    "identity: a = {a}, b = {b}"
                );
            }
        }
        // MIN % -1 wraps to 0, which is the exact remainder
        assert_eq!(Fix::MIN.rem(Fix::from_raw(-1)), Fix::ZERO);
        // % by zero maps to ZERO like every NaN analogue in the library
        assert_eq!(Fix::ONE.rem(Fix::ZERO), Fix::ZERO);
        assert_eq!(Fix::ZERO.rem(Fix::ZERO), Fix::ZERO);
    }

    #[test]
    fn ops_usable_in_const_contexts() {
        // the inherent methods are const fn (the core::ops traits cannot
        // be): const evaluation is the deterministic-build escape hatch
        const SUM: Fix = Fix::ONE.add(Fix::from_i32(2));
        const QUOT: Fix = Fix::ONE.div(Fix::from_i32(3));
        const PROD: Fix = Fix::from_i32(3).mul(Fix::from_i32(2));
        const RAIL: Fix = Fix::MAX.add(Fix::ONE);
        assert_eq!(SUM, Fix::from_i32(3));
        assert_eq!(QUOT.raw(), 1_431_655_765);
        assert_eq!(PROD, Fix::from_i32(6));
        assert_eq!(RAIL, Fix::MAX);
    }
}

#[cfg(test)]
mod wrapping_tests {
    use super::Fix;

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
        fn signed_raw(&mut self) -> i64 {
            let m = (self.next_u64() >> 1) as i64;
            if self.next_u64() & 1 == 0 {
                m
            } else {
                -m
            }
        }
    }

    #[test]
    fn abs_family_corners() {
        // the saturating abs: exact everywhere except MIN, which clamps
        assert_eq!(Fix::from_i32(-5).abs(), Fix::from_i32(5));
        assert_eq!(Fix::from_i32(7).abs(), Fix::from_i32(7));
        assert_eq!(Fix::ZERO.abs(), Fix::ZERO);
        assert_eq!(Fix::MIN.abs(), Fix::MAX);
        assert_eq!(Fix::MAX.abs(), Fix::MAX);
        // the wrapping pair: MIN maps to itself, everything else matches
        assert_eq!(Fix::MIN.wrapping_neg(), Fix::MIN);
        assert_eq!(Fix::MIN.wrapping_abs(), Fix::MIN);
        assert_eq!(Fix::from_i32(-5).wrapping_neg(), Fix::from_i32(5));
        assert_eq!(Fix::from_i32(-5).wrapping_abs(), Fix::from_i32(5));
        // the checked pair: None exactly at the MIN corner
        assert_eq!(Fix::from_i32(-5).checked_neg(), Some(Fix::from_i32(5)));
        assert_eq!(Fix::from_i32(9).checked_abs(), Some(Fix::from_i32(9)));
        assert_eq!(Fix::MIN.checked_neg(), None);
        assert_eq!(Fix::MIN.checked_abs(), None);
        // wrapping_neg is an involution on every raw word
        let mut g = Lcg::new(0xD2);
        for _ in 0..1000 {
            let x = Fix::from_raw(g.next_u64() as i64);
            assert_eq!(x.wrapping_neg().wrapping_neg(), x);
            assert_eq!(x.wrapping_abs().wrapping_abs(), x.wrapping_abs());
        }
    }

    #[test]
    fn wrapping_mul_anchors() {
        // in range: identical to the saturating operator
        assert_eq!(
            Fix::from_f64(1.5).wrapping_mul(Fix::from_f64(2.0)),
            Fix::from_i32(3)
        );
        assert_eq!(
            Fix::from_raw(1i64 << 31).wrapping_mul(Fix::from_raw(1i64 << 31)),
            Fix::from_raw(1i64 << 30)
        );
        // MIN * MIN: the rounded product is 2^94, a multiple of 2^64 -> zero
        assert_eq!(Fix::MIN.wrapping_mul(Fix::MIN), Fix::ZERO);
        // MAX * 2.0: the rounded product 2^64 - 2 wraps to -2
        assert_eq!(Fix::MAX.wrapping_mul(Fix::from_i32(2)).raw(), -2);
        // MAX * MAX: the rounded product (2^64-1)^2 / 2^32 wraps to -2^32
        assert_eq!(Fix::MAX.wrapping_mul(Fix::MAX).raw(), -(1i64 << 32));
        // MIN * 1.0: the rounded product -2^63 fits, no wrap
        assert_eq!(Fix::MIN.wrapping_mul(Fix::ONE), Fix::MIN);
    }

    #[test]
    fn wrapping_div_anchors() {
        // in range: identical to the saturating operator
        assert_eq!(Fix::ONE.wrapping_div(Fix::from_i32(3)).raw(), 1_431_655_765);
        assert_eq!(Fix::from_i32(2).wrapping_div(Fix::from_i32(3)).raw(), 2_863_311_531);
        // the +2^63 corner (0.5 / 2^-32 and MIN / -1.0): wraps to MIN
        // where div clamps to MAX
        assert_eq!(
            Fix::from_raw(1i64 << 31).wrapping_div(Fix::from_raw(1)),
            Fix::MIN
        );
        assert_eq!(Fix::from_raw(1i64 << 31).div(Fix::from_raw(1)), Fix::MAX);
        assert_eq!(Fix::MIN.wrapping_div(-Fix::ONE), Fix::MIN);
        assert_eq!(Fix::MIN.div(-Fix::ONE), Fix::MAX);
        // MIN / -2^-32 (raw -1): the true quotient +2^95 is a multiple
        // of 2^64 -> zero
        assert_eq!(Fix::MIN.wrapping_div(Fix::from_raw(-1)), Fix::ZERO);
        // MAX / 2^-32: the true quotient (2^64-1)*2^32 wraps to -2^32
        assert_eq!(Fix::MAX.wrapping_div(Fix::from_raw(1)).raw(), -(1i64 << 32));
        // a plain fractional quotient: round(|half| * 2^64 / 3)
        assert_eq!(
            Fix::from_raw(1i64 << 31).wrapping_div(Fix::from_raw(3)).raw(),
            3_074_457_345_618_258_603i64
        );
        // divisor zero keeps the div rail rule (in range, nothing wraps)
        assert_eq!(Fix::ONE.wrapping_div(Fix::ZERO), Fix::MAX);
        assert_eq!((-Fix::ONE).wrapping_div(Fix::ZERO), Fix::MIN);
        assert_eq!(Fix::ZERO.wrapping_div(Fix::ZERO), Fix::ZERO);
    }

    #[test]
    fn wrapping_agrees_with_checked_in_range() {
        // wherever the checked form is Some, the wrapping form is the
        // same bits as the saturating form
        let mut g = Lcg::new(0xD3);
        for _ in 0..2000 {
            let a = Fix::from_raw(g.signed_raw());
            let b = Fix::from_raw(g.signed_raw());
            if let Some(p) = a.checked_mul(b) {
                assert_eq!(a.wrapping_mul(b), p);
            }
            if let Some(q) = a.checked_div(b) {
                assert_eq!(a.wrapping_div(b), q);
            }
            if a.raw() != i64::MIN {
                assert_eq!(a.wrapping_neg(), a.neg());
                assert_eq!(a.wrapping_abs(), a.abs());
            }
        }
        // the overflow bands agree with the rails' direction: for the
        // products that overflow, the wrapping result is the saturated
        // one shifted by a multiple of 2^32 (checked via the audit)
    }
}

#[cfg(test)]
mod fma_tests {
    use super::Fix;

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
        fn signed_raw(&mut self) -> i64 {
            let m = (self.next_u64() >> 1) as i64;
            if self.next_u64() & 1 == 0 {
                m
            } else {
                -m
            }
        }
    }

    /// Independent reference (test-only): the exact-integer fma spec.
    /// `s = a*b + (c << 32)` is the true sum at 2^64 fractional scale
    /// (|s| <= 2^126 + 2^95 < 2^127, inside i128), and
    /// `q = floor((s + 2^31) / 2^32)` is the house round-half-up toward
    /// +infinity (the arithmetic shift floors), saturated to the rails.
    /// The library core never touches i128; tests may, like the sqrt
    /// suite's u128 oracle.
    fn ref_fma_raw(a: i64, b: i64, c: i64) -> i64 {
        let s = a as i128 * b as i128 + ((c as i128) << 32);
        let q = (s + (1i128 << 31)) >> 32;
        q.clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }

    /// The UNSATURATED rounded product (the mul result before the rail
    /// fold), for the equivalence theorem: wherever this fits an i64, the
    /// split `mul.add` and the fused `fma` must agree bit-for-bit, because
    /// the addend is an integer number of grid steps and
    /// `round(p + c) == round(p) + c` exactly.
    fn ref_mul_unsat(a: i64, b: i64) -> i128 {
        (a as i128 * b as i128 + (1i128 << 31)) >> 32
    }

    #[test]
    fn fma_exact_dyadics_and_ties() {
        // dyadic sums come out exact (the exact sum is on-grid)
        let quarter = Fix::from_f64(0.25);
        assert_eq!(
            Fix::from_f64(1.5).fma(Fix::from_f64(2.0), quarter),
            Fix::from_f64(3.25)
        );
        assert_eq!(
            Fix::from_f64(-0.75).fma(Fix::from_f64(4.0), Fix::from_i32(-2)),
            Fix::from_i32(-5)
        );
        // a * a - a == a*(a-1): exact for small integers
        for k in -10i64..=10 {
            let x = Fix::from_i32(k as i32);
            assert_eq!(x.fma(x, x.neg()), Fix::from_i32((k * (k - 1)) as i32));
        }
        // half-grid ties round up (toward +infinity): every odd raw times
        // raw 2^31 sits exactly halfway between grid points, and integer
        // addends shift the tie without changing its rule
        for a in -201i64..=201 {
            if a % 2 == 0 {
                continue;
            }
            for c in [-2i64 << 32, -(1 << 32), -1, 0, 1, 1 << 32, 2 << 32] {
                assert_eq!(
                    Fix::from_raw(a)
                        .fma(Fix::from_raw(1 << 31), Fix::from_raw(c))
                        .raw(),
                    ref_fma_raw(a, 1 << 31, c),
                    "tie: a = {a}, c = {c}"
                );
            }
        }
        // the canonical tie: 3 raw ulps * 0.5 - 2 raw ulps == -0.5 raw,
        // a half-grid tie rounding up toward +infinity
        assert_eq!(
            Fix::from_raw(3).fma(Fix::from_raw(1 << 31), Fix::from_raw(-2)),
            Fix::ZERO
        );
    }

    #[test]
    fn fma_matches_reference_edges() {
        // dense boundary-adjacent magnitudes across all sign combinations,
        // including the rails and the MIN corners of every operand
        let edge = [
            0i64,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            1 << 31,
            -(1 << 31),
            (1 << 31) + 1,
            -((1 << 31) + 1),
            (1 << 31) - 1,
            -(1 << 32),
            1 << 32,
            (1 << 32) - 1,
            1 << 62,
            -(1 << 62),
            i64::MAX,
            i64::MIN,
            i64::MAX - 1,
            i64::MIN + 1,
        ];
        let addends = [0i64, 1, -1, 1 << 32, -(1 << 32), i64::MAX, i64::MIN];
        for &a in &edge {
            for &b in &edge {
                for &c in &addends {
                    assert_eq!(
                        Fix::from_raw(a)
                            .fma(Fix::from_raw(b), Fix::from_raw(c))
                            .raw(),
                        ref_fma_raw(a, b, c),
                        "a = {a}, b = {b}, c = {c}"
                    );
                }
            }
        }
        // deterministic pseudo-random sweep over the whole raw space
        let mut g = Lcg::new(0x60);
        for _ in 0..4000 {
            let (a, b, c) = (g.signed_raw(), g.signed_raw(), g.signed_raw());
            assert_eq!(
                Fix::from_raw(a)
                    .fma(Fix::from_raw(b), Fix::from_raw(c))
                    .raw(),
                ref_fma_raw(a, b, c),
                "a = {a}, b = {b}, c = {c}"
            );
        }
    }

    #[test]
    fn fma_agrees_with_mul_add_where_unclamped() {
        // the equivalence theorem: wherever the ROUNDED product fits an
        // i64 (so the split form's first narrowing never clamps), fma and
        // mul.add are the same bits — including when the SUM then rails
        // (both forms clamp in the same direction, since the true sum
        // leaves the range exactly when round(p) + c does)
        let mut g = Lcg::new(0x61);
        // tamed multipliers: |a*b| stays under 2^94, so the product never
        // rails and the theorem applies to EVERY draw (the addend stays
        // full-width, exercising the sum-rails-both-ways corner)
        for _ in 0..4000 {
            let a = g.signed_raw() >> 16;
            let b = g.signed_raw() >> 16;
            let c = g.signed_raw();
            let (x, y, z) = (Fix::from_raw(a), Fix::from_raw(b), Fix::from_raw(c));
            assert_eq!(
                x.fma(y, z),
                x.mul(y).add(z),
                "equivalence: a = {a}, b = {b}, c = {c}"
            );
        }
        // full-domain draws: the in-range band needs |a*b| < 2^95, which
        // for full-width LCG magnitudes (geometric bit lengths) is a
        // ~2^-32 event per draw — the guard asserts the property whenever
        // a draw lands there; the tamed loop above owns the band coverage
        let mut unclamped = 0;
        for _ in 0..8000 {
            let (a, b, c) = (g.signed_raw(), g.signed_raw(), g.signed_raw());
            let (x, y, z) = (Fix::from_raw(a), Fix::from_raw(b), Fix::from_raw(c));
            let rp = ref_mul_unsat(a, b);
            if rp <= i64::MAX as i128 && rp >= i64::MIN as i128 {
                unclamped += 1;
                assert_eq!(x.fma(y, z), x.mul(y).add(z), "a = {a}, b = {b}, c = {c}");
            }
        }
        // one constructed full-width pair inside the band (2^94 product
        // rounds to ~2^62 raw, the MIN addend keeps the sum in range)
        let a = (1i64 << 47) - 1;
        let b = (1i64 << 47) - 1;
        let (x, y, z) = (Fix::from_raw(a), Fix::from_raw(b), Fix::MIN);
        assert_eq!(x.fma(y, z), x.mul(y).add(z));
        let _ = unclamped; // informational: 0..=2 expected over 8000 draws
        // and where the product rails, the fused form sees the TRUE sum:
        // the documented anchors, exactly
        assert_eq!(
            Fix::MAX.fma(Fix::from_f64(1.5), Fix::MIN).raw(),
            (1i64 << 62) - 1
        );
        assert_eq!(
            Fix::MIN.fma(Fix::from_f64(1.5), Fix::MAX).raw(),
            -(1i64 << 62) - 1
        );
        assert_eq!(Fix::MAX.fma(Fix::from_i32(2), -Fix::MAX), Fix::MAX);
        assert_eq!(
            Fix::MAX.mul(Fix::from_f64(1.5)).add(Fix::MIN).raw(),
            -1
        );
        assert_eq!(
            Fix::MIN.mul(Fix::from_f64(1.5)).add(Fix::MAX).raw(),
            -1
        );
        assert_eq!(Fix::MAX.mul(Fix::from_i32(2)).add(-Fix::MAX), Fix::ZERO);
    }

    #[test]
    fn fma_checked_and_wrapping_contracts() {
        // checked_fma reports None exactly where the reference clamps
        let mut g = Lcg::new(0x62);
        for _ in 0..4000 {
            let (a, b, c) = (g.signed_raw(), g.signed_raw(), g.signed_raw());
            let want = ref_fma_raw(a, b, c);
            let got = Fix::from_raw(a).checked_fma(Fix::from_raw(b), Fix::from_raw(c));
            if (a as i128 * b as i128 + ((c as i128) << 32) + (1i128 << 31)) >> 32
                > i64::MAX as i128
                || (a as i128 * b as i128 + ((c as i128) << 32) + (1i128 << 31)) >> 32
                    < i64::MIN as i128
            {
                assert_eq!(got, None, "false Some: a = {a}, b = {b}, c = {c}");
            } else {
                assert_eq!(got.map(Fix::raw), Some(want), "a = {a}, b = {b}, c = {c}");
            }
        }
        // the documented Some-where-checked_mul-is-None anchor
        assert_eq!(
            Fix::MAX.checked_fma(Fix::from_f64(1.5), Fix::MIN).map(Fix::raw),
            Some((1i64 << 62) - 1)
        );
        assert_eq!(Fix::MAX.checked_fma(Fix::from_i32(2), Fix::ZERO), None);
        assert_eq!(Fix::MIN.checked_fma(Fix::MIN, Fix::MAX), None);
        assert_eq!(Fix::MAX.checked_fma(Fix::ONE, Fix::ZERO), Some(Fix::MAX));

        // wrapping_fma is the rounded sum mod 2^64 raw words, checked
        // against the exact reference's low word
        for _ in 0..4000 {
            let (a, b, c) = (g.signed_raw(), g.signed_raw(), g.signed_raw());
            let s = a as i128 * b as i128 + ((c as i128) << 32);
            let q = (s + (1i128 << 31)) >> 32;
            let want = q.rem_euclid(1i128 << 64) as u64;
            let got = Fix::from_raw(a)
                .wrapping_fma(Fix::from_raw(b), Fix::from_raw(c))
                .raw() as u64;
            assert_eq!(got, want, "wrap: a = {a}, b = {b}, c = {c}");
        }
        // the anchors: MAX * 2 wraps to -2 (== wrapping_mul), the 2^94
        // product of MIN * MIN is a multiple of the modulus and drops out,
        // the addend survives, and c == ZERO reduces to wrapping_mul
        assert_eq!(Fix::MAX.wrapping_fma(Fix::from_i32(2), Fix::ZERO).raw(), -2);
        assert_eq!(Fix::MIN.wrapping_fma(Fix::MIN, Fix::ONE), Fix::ONE);
        assert_eq!(Fix::MIN.wrapping_fma(Fix::MIN, Fix::ZERO), Fix::ZERO);
        let mut g2 = Lcg::new(0x63);
        for _ in 0..1000 {
            let (a, b) = (g2.signed_raw(), g2.signed_raw());
            let (x, y) = (Fix::from_raw(a), Fix::from_raw(b));
            assert_eq!(x.wrapping_fma(y, Fix::ZERO), x.wrapping_mul(y));
        }
    }

    #[test]
    fn fma_usable_in_const_contexts() {
        // the inherent methods are const fn (the core::ops traits cannot
        // be): const evaluation is the deterministic-build escape hatch
        const FUSED: Fix = Fix::from_i32(3).fma(Fix::from_i32(2), Fix::ONE);
        const CHECKED: Option<Fix> = Fix::MAX.checked_fma(Fix::from_i32(2), Fix::ZERO);
        const WRAPPED: Fix = Fix::MAX.wrapping_fma(Fix::from_i32(2), Fix::ZERO);
        assert_eq!(FUSED, Fix::from_i32(7));
        assert_eq!(CHECKED, None);
        assert_eq!(WRAPPED.raw(), -2);
    }

    // ==== fma Fix golden section (generated by codegen/gen_fma.py) -- DO NOT EDIT ====
static FMA_FIX_GOLDEN: &[(i64, i64, i64, i64)] = &[
    (9223372036854775807, 9223372036854775807, 0, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, 4294967296, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, -4294967296, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, -9223372036854775808, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, -1, 9223372036854775807),
    (9223372036854775807, 9223372036854775807, 1, 9223372036854775807),
    (9223372036854775807, -9223372036854775808, 0, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, 4294967296, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, -4294967296, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, 9223372036854775807, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, -1, -9223372036854775808),
    (9223372036854775807, -9223372036854775808, 1, -9223372036854775808),
    (9223372036854775807, 4294967296, 0, 9223372036854775807),
    (9223372036854775807, 4294967296, 4294967296, 9223372036854775807),
    (9223372036854775807, 4294967296, -4294967296, 9223372032559808511),
    (9223372036854775807, 4294967296, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 4294967296, -9223372036854775808, -1),
    (9223372036854775807, 4294967296, -1, 9223372036854775806),
    (9223372036854775807, 4294967296, 1, 9223372036854775807),
    (9223372036854775807, -4294967296, 0, -9223372036854775807),
    (9223372036854775807, -4294967296, 4294967296, -9223372032559808511),
    (9223372036854775807, -4294967296, -4294967296, -9223372036854775808),
    (9223372036854775807, -4294967296, 9223372036854775807, 0),
    (9223372036854775807, -4294967296, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, -4294967296, -1, -9223372036854775808),
    (9223372036854775807, -4294967296, 1, -9223372036854775806),
    (9223372036854775807, 2147483648, 0, 4611686018427387904),
    (9223372036854775807, 2147483648, 4294967296, 4611686022722355200),
    (9223372036854775807, 2147483648, -4294967296, 4611686014132420608),
    (9223372036854775807, 2147483648, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 2147483648, -9223372036854775808, -4611686018427387904),
    (9223372036854775807, 2147483648, -1, 4611686018427387903),
    (9223372036854775807, 2147483648, 1, 4611686018427387905),
    (9223372036854775807, -2147483648, 0, -4611686018427387903),
    (9223372036854775807, -2147483648, 4294967296, -4611686014132420607),
    (9223372036854775807, -2147483648, -4294967296, -4611686022722355199),
    (9223372036854775807, -2147483648, 9223372036854775807, 4611686018427387904),
    (9223372036854775807, -2147483648, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, -2147483648, -1, -4611686018427387904),
    (9223372036854775807, -2147483648, 1, -4611686018427387902),
    (9223372036854775807, 1, 0, 2147483648),
    (9223372036854775807, 1, 4294967296, 6442450944),
    (9223372036854775807, 1, -4294967296, -2147483648),
    (9223372036854775807, 1, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 1, -9223372036854775808, -9223372034707292160),
    (9223372036854775807, 1, -1, 2147483647),
    (9223372036854775807, 1, 1, 2147483649),
    (9223372036854775807, -1, 0, -2147483648),
    (9223372036854775807, -1, 4294967296, 2147483648),
    (9223372036854775807, -1, -4294967296, -6442450944),
    (9223372036854775807, -1, 9223372036854775807, 9223372034707292159),
    (9223372036854775807, -1, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, -1, -1, -2147483649),
    (9223372036854775807, -1, 1, -2147483647),
    (9223372036854775807, 0, 0, 0),
    (9223372036854775807, 0, 4294967296, 4294967296),
    (9223372036854775807, 0, -4294967296, -4294967296),
    (9223372036854775807, 0, 9223372036854775807, 9223372036854775807),
    (9223372036854775807, 0, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, 0, -1, -1),
    (9223372036854775807, 0, 1, 1),
    (-9223372036854775808, 9223372036854775807, 0, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, 4294967296, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, -4294967296, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, 9223372036854775807, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, -9223372036854775808, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, -1, -9223372036854775808),
    (-9223372036854775808, 9223372036854775807, 1, -9223372036854775808),
    (-9223372036854775808, -9223372036854775808, 0, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, 4294967296, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, -4294967296, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, -9223372036854775808, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, -1, 9223372036854775807),
    (-9223372036854775808, -9223372036854775808, 1, 9223372036854775807),
    (-9223372036854775808, 4294967296, 0, -9223372036854775808),
    (-9223372036854775808, 4294967296, 4294967296, -9223372032559808512),
    (-9223372036854775808, 4294967296, -4294967296, -9223372036854775808),
    (-9223372036854775808, 4294967296, 9223372036854775807, -1),
    (-9223372036854775808, 4294967296, -9223372036854775808, -9223372036854775808),
    (-9223372036854775808, 4294967296, -1, -9223372036854775808),
    (-9223372036854775808, 4294967296, 1, -9223372036854775807),
    (-9223372036854775808, -4294967296, 0, 9223372036854775807),
    (-9223372036854775808, -4294967296, 4294967296, 9223372036854775807),
    (-9223372036854775808, -4294967296, -4294967296, 9223372032559808512),
    (-9223372036854775808, -4294967296, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, -4294967296, -9223372036854775808, 0),
    (-9223372036854775808, -4294967296, -1, 9223372036854775807),
    (-9223372036854775808, -4294967296, 1, 9223372036854775807),
    (-9223372036854775808, 2147483648, 0, -4611686018427387904),
    (-9223372036854775808, 2147483648, 4294967296, -4611686014132420608),
    (-9223372036854775808, 2147483648, -4294967296, -4611686022722355200),
    (-9223372036854775808, 2147483648, 9223372036854775807, 4611686018427387903),
    (-9223372036854775808, 2147483648, -9223372036854775808, -9223372036854775808),
    (-9223372036854775808, 2147483648, -1, -4611686018427387905),
    (-9223372036854775808, 2147483648, 1, -4611686018427387903),
    (-9223372036854775808, -2147483648, 0, 4611686018427387904),
    (-9223372036854775808, -2147483648, 4294967296, 4611686022722355200),
    (-9223372036854775808, -2147483648, -4294967296, 4611686014132420608),
    (-9223372036854775808, -2147483648, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, -2147483648, -9223372036854775808, -4611686018427387904),
    (-9223372036854775808, -2147483648, -1, 4611686018427387903),
    (-9223372036854775808, -2147483648, 1, 4611686018427387905),
    (-9223372036854775808, 1, 0, -2147483648),
    (-9223372036854775808, 1, 4294967296, 2147483648),
    (-9223372036854775808, 1, -4294967296, -6442450944),
    (-9223372036854775808, 1, 9223372036854775807, 9223372034707292159),
    (-9223372036854775808, 1, -9223372036854775808, -9223372036854775808),
    (-9223372036854775808, 1, -1, -2147483649),
    (-9223372036854775808, 1, 1, -2147483647),
    (-9223372036854775808, -1, 0, 2147483648),
    (-9223372036854775808, -1, 4294967296, 6442450944),
    (-9223372036854775808, -1, -4294967296, -2147483648),
    (-9223372036854775808, -1, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, -1, -9223372036854775808, -9223372034707292160),
    (-9223372036854775808, -1, -1, 2147483647),
    (-9223372036854775808, -1, 1, 2147483649),
    (-9223372036854775808, 0, 0, 0),
    (-9223372036854775808, 0, 4294967296, 4294967296),
    (-9223372036854775808, 0, -4294967296, -4294967296),
    (-9223372036854775808, 0, 9223372036854775807, 9223372036854775807),
    (-9223372036854775808, 0, -9223372036854775808, -9223372036854775808),
    (-9223372036854775808, 0, -1, -1),
    (-9223372036854775808, 0, 1, 1),
    (4294967296, 9223372036854775807, 0, 9223372036854775807),
    (4294967296, 9223372036854775807, 4294967296, 9223372036854775807),
    (4294967296, 9223372036854775807, -4294967296, 9223372032559808511),
    (4294967296, 9223372036854775807, 9223372036854775807, 9223372036854775807),
    (4294967296, 9223372036854775807, -9223372036854775808, -1),
    (4294967296, 9223372036854775807, -1, 9223372036854775806),
    (4294967296, 9223372036854775807, 1, 9223372036854775807),
    (4294967296, -9223372036854775808, 0, -9223372036854775808),
    (4294967296, -9223372036854775808, 4294967296, -9223372032559808512),
    (4294967296, -9223372036854775808, -4294967296, -9223372036854775808),
    (4294967296, -9223372036854775808, 9223372036854775807, -1),
    (4294967296, -9223372036854775808, -9223372036854775808, -9223372036854775808),
    (4294967296, -9223372036854775808, -1, -9223372036854775808),
    (4294967296, -9223372036854775808, 1, -9223372036854775807),
    (4294967296, 4294967296, 0, 4294967296),
    (4294967296, 4294967296, 4294967296, 8589934592),
    (4294967296, 4294967296, -4294967296, 0),
    (4294967296, 4294967296, 9223372036854775807, 9223372036854775807),
    (4294967296, 4294967296, -9223372036854775808, -9223372032559808512),
    (4294967296, 4294967296, -1, 4294967295),
    (4294967296, 4294967296, 1, 4294967297),
    (4294967296, -4294967296, 0, -4294967296),
    (4294967296, -4294967296, 4294967296, 0),
    (4294967296, -4294967296, -4294967296, -8589934592),
    (4294967296, -4294967296, 9223372036854775807, 9223372032559808511),
    (4294967296, -4294967296, -9223372036854775808, -9223372036854775808),
    (4294967296, -4294967296, -1, -4294967297),
    (4294967296, -4294967296, 1, -4294967295),
    (4294967296, 2147483648, 0, 2147483648),
    (4294967296, 2147483648, 4294967296, 6442450944),
    (4294967296, 2147483648, -4294967296, -2147483648),
    (4294967296, 2147483648, 9223372036854775807, 9223372036854775807),
    (4294967296, 2147483648, -9223372036854775808, -9223372034707292160),
    (4294967296, 2147483648, -1, 2147483647),
    (4294967296, 2147483648, 1, 2147483649),
    (4294967296, -2147483648, 0, -2147483648),
    (4294967296, -2147483648, 4294967296, 2147483648),
    (4294967296, -2147483648, -4294967296, -6442450944),
    (4294967296, -2147483648, 9223372036854775807, 9223372034707292159),
    (4294967296, -2147483648, -9223372036854775808, -9223372036854775808),
    (4294967296, -2147483648, -1, -2147483649),
    (4294967296, -2147483648, 1, -2147483647),
    (4294967296, 1, 0, 1),
    (4294967296, 1, 4294967296, 4294967297),
    (4294967296, 1, -4294967296, -4294967295),
    (4294967296, 1, 9223372036854775807, 9223372036854775807),
    (4294967296, 1, -9223372036854775808, -9223372036854775807),
    (4294967296, 1, -1, 0),
    (4294967296, 1, 1, 2),
    (4294967296, -1, 0, -1),
    (4294967296, -1, 4294967296, 4294967295),
    (4294967296, -1, -4294967296, -4294967297),
    (4294967296, -1, 9223372036854775807, 9223372036854775806),
    (4294967296, -1, -9223372036854775808, -9223372036854775808),
    (4294967296, -1, -1, -2),
    (4294967296, -1, 1, 0),
    (4294967296, 0, 0, 0),
    (4294967296, 0, 4294967296, 4294967296),
    (4294967296, 0, -4294967296, -4294967296),
    (4294967296, 0, 9223372036854775807, 9223372036854775807),
    (4294967296, 0, -9223372036854775808, -9223372036854775808),
    (4294967296, 0, -1, -1),
    (4294967296, 0, 1, 1),
    (-4294967296, 9223372036854775807, 0, -9223372036854775807),
    (-4294967296, 9223372036854775807, 4294967296, -9223372032559808511),
    (-4294967296, 9223372036854775807, -4294967296, -9223372036854775808),
    (-4294967296, 9223372036854775807, 9223372036854775807, 0),
    (-4294967296, 9223372036854775807, -9223372036854775808, -9223372036854775808),
    (-4294967296, 9223372036854775807, -1, -9223372036854775808),
    (-4294967296, 9223372036854775807, 1, -9223372036854775806),
    (-4294967296, -9223372036854775808, 0, 9223372036854775807),
    (-4294967296, -9223372036854775808, 4294967296, 9223372036854775807),
    (-4294967296, -9223372036854775808, -4294967296, 9223372032559808512),
    (-4294967296, -9223372036854775808, 9223372036854775807, 9223372036854775807),
    (-4294967296, -9223372036854775808, -9223372036854775808, 0),
    (-4294967296, -9223372036854775808, -1, 9223372036854775807),
    (-4294967296, -9223372036854775808, 1, 9223372036854775807),
    (-4294967296, 4294967296, 0, -4294967296),
    (-4294967296, 4294967296, 4294967296, 0),
    (-4294967296, 4294967296, -4294967296, -8589934592),
    (-4294967296, 4294967296, 9223372036854775807, 9223372032559808511),
    (-4294967296, 4294967296, -9223372036854775808, -9223372036854775808),
    (-4294967296, 4294967296, -1, -4294967297),
    (-4294967296, 4294967296, 1, -4294967295),
    (-4294967296, -4294967296, 0, 4294967296),
    (-4294967296, -4294967296, 4294967296, 8589934592),
    (-4294967296, -4294967296, -4294967296, 0),
    (-4294967296, -4294967296, 9223372036854775807, 9223372036854775807),
    (-4294967296, -4294967296, -9223372036854775808, -9223372032559808512),
    (-4294967296, -4294967296, -1, 4294967295),
    (-4294967296, -4294967296, 1, 4294967297),
    (-4294967296, 2147483648, 0, -2147483648),
    (-4294967296, 2147483648, 4294967296, 2147483648),
    (-4294967296, 2147483648, -4294967296, -6442450944),
    (-4294967296, 2147483648, 9223372036854775807, 9223372034707292159),
    (-4294967296, 2147483648, -9223372036854775808, -9223372036854775808),
    (-4294967296, 2147483648, -1, -2147483649),
    (-4294967296, 2147483648, 1, -2147483647),
    (-4294967296, -2147483648, 0, 2147483648),
    (-4294967296, -2147483648, 4294967296, 6442450944),
    (-4294967296, -2147483648, -4294967296, -2147483648),
    (-4294967296, -2147483648, 9223372036854775807, 9223372036854775807),
    (-4294967296, -2147483648, -9223372036854775808, -9223372034707292160),
    (-4294967296, -2147483648, -1, 2147483647),
    (-4294967296, -2147483648, 1, 2147483649),
    (-4294967296, 1, 0, -1),
    (-4294967296, 1, 4294967296, 4294967295),
    (-4294967296, 1, -4294967296, -4294967297),
    (-4294967296, 1, 9223372036854775807, 9223372036854775806),
    (-4294967296, 1, -9223372036854775808, -9223372036854775808),
    (-4294967296, 1, -1, -2),
    (-4294967296, 1, 1, 0),
    (-4294967296, -1, 0, 1),
    (-4294967296, -1, 4294967296, 4294967297),
    (-4294967296, -1, -4294967296, -4294967295),
    (-4294967296, -1, 9223372036854775807, 9223372036854775807),
    (-4294967296, -1, -9223372036854775808, -9223372036854775807),
    (-4294967296, -1, -1, 0),
    (-4294967296, -1, 1, 2),
    (-4294967296, 0, 0, 0),
    (-4294967296, 0, 4294967296, 4294967296),
    (-4294967296, 0, -4294967296, -4294967296),
    (-4294967296, 0, 9223372036854775807, 9223372036854775807),
    (-4294967296, 0, -9223372036854775808, -9223372036854775808),
    (-4294967296, 0, -1, -1),
    (-4294967296, 0, 1, 1),
    (2147483648, 9223372036854775807, 0, 4611686018427387904),
    (2147483648, 9223372036854775807, 4294967296, 4611686022722355200),
    (2147483648, 9223372036854775807, -4294967296, 4611686014132420608),
    (2147483648, 9223372036854775807, 9223372036854775807, 9223372036854775807),
    (2147483648, 9223372036854775807, -9223372036854775808, -4611686018427387904),
    (2147483648, 9223372036854775807, -1, 4611686018427387903),
    (2147483648, 9223372036854775807, 1, 4611686018427387905),
    (2147483648, -9223372036854775808, 0, -4611686018427387904),
    (2147483648, -9223372036854775808, 4294967296, -4611686014132420608),
    (2147483648, -9223372036854775808, -4294967296, -4611686022722355200),
    (2147483648, -9223372036854775808, 9223372036854775807, 4611686018427387903),
    (2147483648, -9223372036854775808, -9223372036854775808, -9223372036854775808),
    (2147483648, -9223372036854775808, -1, -4611686018427387905),
    (2147483648, -9223372036854775808, 1, -4611686018427387903),
    (2147483648, 4294967296, 0, 2147483648),
    (2147483648, 4294967296, 4294967296, 6442450944),
    (2147483648, 4294967296, -4294967296, -2147483648),
    (2147483648, 4294967296, 9223372036854775807, 9223372036854775807),
    (2147483648, 4294967296, -9223372036854775808, -9223372034707292160),
    (2147483648, 4294967296, -1, 2147483647),
    (2147483648, 4294967296, 1, 2147483649),
    (2147483648, -4294967296, 0, -2147483648),
    (2147483648, -4294967296, 4294967296, 2147483648),
    (2147483648, -4294967296, -4294967296, -6442450944),
    (2147483648, -4294967296, 9223372036854775807, 9223372034707292159),
    (2147483648, -4294967296, -9223372036854775808, -9223372036854775808),
    (2147483648, -4294967296, -1, -2147483649),
    (2147483648, -4294967296, 1, -2147483647),
    (2147483648, 2147483648, 0, 1073741824),
    (2147483648, 2147483648, 4294967296, 5368709120),
    (2147483648, 2147483648, -4294967296, -3221225472),
    (2147483648, 2147483648, 9223372036854775807, 9223372036854775807),
    (2147483648, 2147483648, -9223372036854775808, -9223372035781033984),
    (2147483648, 2147483648, -1, 1073741823),
    (2147483648, 2147483648, 1, 1073741825),
    (2147483648, -2147483648, 0, -1073741824),
    (2147483648, -2147483648, 4294967296, 3221225472),
    (2147483648, -2147483648, -4294967296, -5368709120),
    (2147483648, -2147483648, 9223372036854775807, 9223372035781033983),
    (2147483648, -2147483648, -9223372036854775808, -9223372036854775808),
    (2147483648, -2147483648, -1, -1073741825),
    (2147483648, -2147483648, 1, -1073741823),
    (2147483648, 1, 0, 1),
    (2147483648, 1, 4294967296, 4294967297),
    (2147483648, 1, -4294967296, -4294967295),
    (2147483648, 1, 9223372036854775807, 9223372036854775807),
    (2147483648, 1, -9223372036854775808, -9223372036854775807),
    (2147483648, 1, -1, 0),
    (2147483648, 1, 1, 2),
    (2147483648, -1, 0, 0),
    (2147483648, -1, 4294967296, 4294967296),
    (2147483648, -1, -4294967296, -4294967296),
    (2147483648, -1, 9223372036854775807, 9223372036854775807),
    (2147483648, -1, -9223372036854775808, -9223372036854775808),
    (2147483648, -1, -1, -1),
    (2147483648, -1, 1, 1),
    (2147483648, 0, 0, 0),
    (2147483648, 0, 4294967296, 4294967296),
    (2147483648, 0, -4294967296, -4294967296),
    (2147483648, 0, 9223372036854775807, 9223372036854775807),
    (2147483648, 0, -9223372036854775808, -9223372036854775808),
    (2147483648, 0, -1, -1),
    (2147483648, 0, 1, 1),
    (-2147483648, 9223372036854775807, 0, -4611686018427387903),
    (-2147483648, 9223372036854775807, 4294967296, -4611686014132420607),
    (-2147483648, 9223372036854775807, -4294967296, -4611686022722355199),
    (-2147483648, 9223372036854775807, 9223372036854775807, 4611686018427387904),
    (-2147483648, 9223372036854775807, -9223372036854775808, -9223372036854775808),
    (-2147483648, 9223372036854775807, -1, -4611686018427387904),
    (-2147483648, 9223372036854775807, 1, -4611686018427387902),
    (-2147483648, -9223372036854775808, 0, 4611686018427387904),
    (-2147483648, -9223372036854775808, 4294967296, 4611686022722355200),
    (-2147483648, -9223372036854775808, -4294967296, 4611686014132420608),
    (-2147483648, -9223372036854775808, 9223372036854775807, 9223372036854775807),
    (-2147483648, -9223372036854775808, -9223372036854775808, -4611686018427387904),
    (-2147483648, -9223372036854775808, -1, 4611686018427387903),
    (-2147483648, -9223372036854775808, 1, 4611686018427387905),
    (-2147483648, 4294967296, 0, -2147483648),
    (-2147483648, 4294967296, 4294967296, 2147483648),
    (-2147483648, 4294967296, -4294967296, -6442450944),
    (-2147483648, 4294967296, 9223372036854775807, 9223372034707292159),
    (-2147483648, 4294967296, -9223372036854775808, -9223372036854775808),
    (-2147483648, 4294967296, -1, -2147483649),
    (-2147483648, 4294967296, 1, -2147483647),
    (-2147483648, -4294967296, 0, 2147483648),
    (-2147483648, -4294967296, 4294967296, 6442450944),
    (-2147483648, -4294967296, -4294967296, -2147483648),
    (-2147483648, -4294967296, 9223372036854775807, 9223372036854775807),
    (-2147483648, -4294967296, -9223372036854775808, -9223372034707292160),
    (-2147483648, -4294967296, -1, 2147483647),
    (-2147483648, -4294967296, 1, 2147483649),
    (-2147483648, 2147483648, 0, -1073741824),
    (-2147483648, 2147483648, 4294967296, 3221225472),
    (-2147483648, 2147483648, -4294967296, -5368709120),
    (-2147483648, 2147483648, 9223372036854775807, 9223372035781033983),
    (-2147483648, 2147483648, -9223372036854775808, -9223372036854775808),
    (-2147483648, 2147483648, -1, -1073741825),
    (-2147483648, 2147483648, 1, -1073741823),
    (-2147483648, -2147483648, 0, 1073741824),
    (-2147483648, -2147483648, 4294967296, 5368709120),
    (-2147483648, -2147483648, -4294967296, -3221225472),
    (-2147483648, -2147483648, 9223372036854775807, 9223372036854775807),
    (-2147483648, -2147483648, -9223372036854775808, -9223372035781033984),
    (-2147483648, -2147483648, -1, 1073741823),
    (-2147483648, -2147483648, 1, 1073741825),
    (-2147483648, 1, 0, 0),
    (-2147483648, 1, 4294967296, 4294967296),
    (-2147483648, 1, -4294967296, -4294967296),
    (-2147483648, 1, 9223372036854775807, 9223372036854775807),
    (-2147483648, 1, -9223372036854775808, -9223372036854775808),
    (-2147483648, 1, -1, -1),
    (-2147483648, 1, 1, 1),
    (-2147483648, -1, 0, 1),
    (-2147483648, -1, 4294967296, 4294967297),
    (-2147483648, -1, -4294967296, -4294967295),
    (-2147483648, -1, 9223372036854775807, 9223372036854775807),
    (-2147483648, -1, -9223372036854775808, -9223372036854775807),
    (-2147483648, -1, -1, 0),
    (-2147483648, -1, 1, 2),
    (-2147483648, 0, 0, 0),
    (-2147483648, 0, 4294967296, 4294967296),
    (-2147483648, 0, -4294967296, -4294967296),
    (-2147483648, 0, 9223372036854775807, 9223372036854775807),
    (-2147483648, 0, -9223372036854775808, -9223372036854775808),
    (-2147483648, 0, -1, -1),
    (-2147483648, 0, 1, 1),
    (1, 9223372036854775807, 0, 2147483648),
    (1, 9223372036854775807, 4294967296, 6442450944),
    (1, 9223372036854775807, -4294967296, -2147483648),
    (1, 9223372036854775807, 9223372036854775807, 9223372036854775807),
    (1, 9223372036854775807, -9223372036854775808, -9223372034707292160),
    (1, 9223372036854775807, -1, 2147483647),
    (1, 9223372036854775807, 1, 2147483649),
    (1, -9223372036854775808, 0, -2147483648),
    (1, -9223372036854775808, 4294967296, 2147483648),
    (1, -9223372036854775808, -4294967296, -6442450944),
    (1, -9223372036854775808, 9223372036854775807, 9223372034707292159),
    (1, -9223372036854775808, -9223372036854775808, -9223372036854775808),
    (1, -9223372036854775808, -1, -2147483649),
    (1, -9223372036854775808, 1, -2147483647),
    (1, 4294967296, 0, 1),
    (1, 4294967296, 4294967296, 4294967297),
    (1, 4294967296, -4294967296, -4294967295),
    (1, 4294967296, 9223372036854775807, 9223372036854775807),
    (1, 4294967296, -9223372036854775808, -9223372036854775807),
    (1, 4294967296, -1, 0),
    (1, 4294967296, 1, 2),
    (1, -4294967296, 0, -1),
    (1, -4294967296, 4294967296, 4294967295),
    (1, -4294967296, -4294967296, -4294967297),
    (1, -4294967296, 9223372036854775807, 9223372036854775806),
    (1, -4294967296, -9223372036854775808, -9223372036854775808),
    (1, -4294967296, -1, -2),
    (1, -4294967296, 1, 0),
    (1, 2147483648, 0, 1),
    (1, 2147483648, 4294967296, 4294967297),
    (1, 2147483648, -4294967296, -4294967295),
    (1, 2147483648, 9223372036854775807, 9223372036854775807),
    (1, 2147483648, -9223372036854775808, -9223372036854775807),
    (1, 2147483648, -1, 0),
    (1, 2147483648, 1, 2),
    (1, -2147483648, 0, 0),
    (1, -2147483648, 4294967296, 4294967296),
    (1, -2147483648, -4294967296, -4294967296),
    (1, -2147483648, 9223372036854775807, 9223372036854775807),
    (1, -2147483648, -9223372036854775808, -9223372036854775808),
    (1, -2147483648, -1, -1),
    (1, -2147483648, 1, 1),
    (1, 1, 0, 0),
    (1, 1, 4294967296, 4294967296),
    (1, 1, -4294967296, -4294967296),
    (1, 1, 9223372036854775807, 9223372036854775807),
    (1, 1, -9223372036854775808, -9223372036854775808),
    (1, 1, -1, -1),
    (1, 1, 1, 1),
    (1, -1, 0, 0),
    (1, -1, 4294967296, 4294967296),
    (1, -1, -4294967296, -4294967296),
    (1, -1, 9223372036854775807, 9223372036854775807),
    (1, -1, -9223372036854775808, -9223372036854775808),
    (1, -1, -1, -1),
    (1, -1, 1, 1),
    (1, 0, 0, 0),
    (1, 0, 4294967296, 4294967296),
    (1, 0, -4294967296, -4294967296),
    (1, 0, 9223372036854775807, 9223372036854775807),
    (1, 0, -9223372036854775808, -9223372036854775808),
    (1, 0, -1, -1),
    (1, 0, 1, 1),
    (-1, 9223372036854775807, 0, -2147483648),
    (-1, 9223372036854775807, 4294967296, 2147483648),
    (-1, 9223372036854775807, -4294967296, -6442450944),
    (-1, 9223372036854775807, 9223372036854775807, 9223372034707292159),
    (-1, 9223372036854775807, -9223372036854775808, -9223372036854775808),
    (-1, 9223372036854775807, -1, -2147483649),
    (-1, 9223372036854775807, 1, -2147483647),
    (-1, -9223372036854775808, 0, 2147483648),
    (-1, -9223372036854775808, 4294967296, 6442450944),
    (-1, -9223372036854775808, -4294967296, -2147483648),
    (-1, -9223372036854775808, 9223372036854775807, 9223372036854775807),
    (-1, -9223372036854775808, -9223372036854775808, -9223372034707292160),
    (-1, -9223372036854775808, -1, 2147483647),
    (-1, -9223372036854775808, 1, 2147483649),
    (-1, 4294967296, 0, -1),
    (-1, 4294967296, 4294967296, 4294967295),
    (-1, 4294967296, -4294967296, -4294967297),
    (-1, 4294967296, 9223372036854775807, 9223372036854775806),
    (-1, 4294967296, -9223372036854775808, -9223372036854775808),
    (-1, 4294967296, -1, -2),
    (-1, 4294967296, 1, 0),
    (-1, -4294967296, 0, 1),
    (-1, -4294967296, 4294967296, 4294967297),
    (-1, -4294967296, -4294967296, -4294967295),
    (-1, -4294967296, 9223372036854775807, 9223372036854775807),
    (-1, -4294967296, -9223372036854775808, -9223372036854775807),
    (-1, -4294967296, -1, 0),
    (-1, -4294967296, 1, 2),
    (-1, 2147483648, 0, 0),
    (-1, 2147483648, 4294967296, 4294967296),
    (-1, 2147483648, -4294967296, -4294967296),
    (-1, 2147483648, 9223372036854775807, 9223372036854775807),
    (-1, 2147483648, -9223372036854775808, -9223372036854775808),
    (-1, 2147483648, -1, -1),
    (-1, 2147483648, 1, 1),
    (-1, -2147483648, 0, 1),
    (-1, -2147483648, 4294967296, 4294967297),
    (-1, -2147483648, -4294967296, -4294967295),
    (-1, -2147483648, 9223372036854775807, 9223372036854775807),
    (-1, -2147483648, -9223372036854775808, -9223372036854775807),
    (-1, -2147483648, -1, 0),
    (-1, -2147483648, 1, 2),
    (-1, 1, 0, 0),
    (-1, 1, 4294967296, 4294967296),
    (-1, 1, -4294967296, -4294967296),
    (-1, 1, 9223372036854775807, 9223372036854775807),
    (-1, 1, -9223372036854775808, -9223372036854775808),
    (-1, 1, -1, -1),
    (-1, 1, 1, 1),
    (-1, -1, 0, 0),
    (-1, -1, 4294967296, 4294967296),
    (-1, -1, -4294967296, -4294967296),
    (-1, -1, 9223372036854775807, 9223372036854775807),
    (-1, -1, -9223372036854775808, -9223372036854775808),
    (-1, -1, -1, -1),
    (-1, -1, 1, 1),
    (-1, 0, 0, 0),
    (-1, 0, 4294967296, 4294967296),
    (-1, 0, -4294967296, -4294967296),
    (-1, 0, 9223372036854775807, 9223372036854775807),
    (-1, 0, -9223372036854775808, -9223372036854775808),
    (-1, 0, -1, -1),
    (-1, 0, 1, 1),
    (0, 9223372036854775807, 0, 0),
    (0, 9223372036854775807, 4294967296, 4294967296),
    (0, 9223372036854775807, -4294967296, -4294967296),
    (0, 9223372036854775807, 9223372036854775807, 9223372036854775807),
    (0, 9223372036854775807, -9223372036854775808, -9223372036854775808),
    (0, 9223372036854775807, -1, -1),
    (0, 9223372036854775807, 1, 1),
    (0, -9223372036854775808, 0, 0),
    (0, -9223372036854775808, 4294967296, 4294967296),
    (0, -9223372036854775808, -4294967296, -4294967296),
    (0, -9223372036854775808, 9223372036854775807, 9223372036854775807),
    (0, -9223372036854775808, -9223372036854775808, -9223372036854775808),
    (0, -9223372036854775808, -1, -1),
    (0, -9223372036854775808, 1, 1),
    (0, 4294967296, 0, 0),
    (0, 4294967296, 4294967296, 4294967296),
    (0, 4294967296, -4294967296, -4294967296),
    (0, 4294967296, 9223372036854775807, 9223372036854775807),
    (0, 4294967296, -9223372036854775808, -9223372036854775808),
    (0, 4294967296, -1, -1),
    (0, 4294967296, 1, 1),
    (0, -4294967296, 0, 0),
    (0, -4294967296, 4294967296, 4294967296),
    (0, -4294967296, -4294967296, -4294967296),
    (0, -4294967296, 9223372036854775807, 9223372036854775807),
    (0, -4294967296, -9223372036854775808, -9223372036854775808),
    (0, -4294967296, -1, -1),
    (0, -4294967296, 1, 1),
    (0, 2147483648, 0, 0),
    (0, 2147483648, 4294967296, 4294967296),
    (0, 2147483648, -4294967296, -4294967296),
    (0, 2147483648, 9223372036854775807, 9223372036854775807),
    (0, 2147483648, -9223372036854775808, -9223372036854775808),
    (0, 2147483648, -1, -1),
    (0, 2147483648, 1, 1),
    (0, -2147483648, 0, 0),
    (0, -2147483648, 4294967296, 4294967296),
    (0, -2147483648, -4294967296, -4294967296),
    (0, -2147483648, 9223372036854775807, 9223372036854775807),
    (0, -2147483648, -9223372036854775808, -9223372036854775808),
    (0, -2147483648, -1, -1),
    (0, -2147483648, 1, 1),
    (0, 1, 0, 0),
    (0, 1, 4294967296, 4294967296),
    (0, 1, -4294967296, -4294967296),
    (0, 1, 9223372036854775807, 9223372036854775807),
    (0, 1, -9223372036854775808, -9223372036854775808),
    (0, 1, -1, -1),
    (0, 1, 1, 1),
    (0, -1, 0, 0),
    (0, -1, 4294967296, 4294967296),
    (0, -1, -4294967296, -4294967296),
    (0, -1, 9223372036854775807, 9223372036854775807),
    (0, -1, -9223372036854775808, -9223372036854775808),
    (0, -1, -1, -1),
    (0, -1, 1, 1),
    (0, 0, 0, 0),
    (0, 0, 4294967296, 4294967296),
    (0, 0, -4294967296, -4294967296),
    (0, 0, 9223372036854775807, 9223372036854775807),
    (0, 0, -9223372036854775808, -9223372036854775808),
    (0, 0, -1, -1),
    (0, 0, 1, 1),
    (9223372036854775807, 6442450944, -9223372036854775808, 4611686018427387903),
    (-9223372036854775808, 6442450944, 9223372036854775807, -4611686018427387905),
    (9223372036854775807, 8589934592, -9223372036854775807, 9223372036854775807),
    (9223372036854775807, 8589934592, -9223372036854775808, 9223372036854775806),
    (-9223372036854775808, 8589934592, 9223372036854775807, -9223372036854775808),
    (-9223372036854775808, 8589934592, -9223372036854775808, -9223372036854775808),
    (9223372036854775807, 6442450944, 9223372036854775807, 9223372036854775807),
    (6442450944, 6442450944, 0, 9663676416),
    (6442450944, 6442450944, 1073741824, 10737418240),
    (6442450944, 6442450944, -1073741824, 8589934592),
    (6442450944, 6442450944, 4294967296, 13958643712),
    (6442450944, 6442450944, -4294967296, 5368709120),
    (6442450944, -6442450944, 0, -9663676416),
    (6442450944, -6442450944, 1073741824, -8589934592),
    (6442450944, -6442450944, -1073741824, -10737418240),
    (6442450944, -6442450944, 4294967296, -5368709120),
    (6442450944, -6442450944, -4294967296, -13958643712),
    (6442450944, 8589934592, 0, 12884901888),
    (6442450944, 8589934592, 1073741824, 13958643712),
    (6442450944, 8589934592, -1073741824, 11811160064),
    (6442450944, 8589934592, 4294967296, 17179869184),
    (6442450944, 8589934592, -4294967296, 8589934592),
    (6442450944, -8589934592, 0, -12884901888),
    (6442450944, -8589934592, 1073741824, -11811160064),
    (6442450944, -8589934592, -1073741824, -13958643712),
    (6442450944, -8589934592, 4294967296, -8589934592),
    (6442450944, -8589934592, -4294967296, -17179869184),
    (6442450944, 1073741824, 0, 1610612736),
    (6442450944, 1073741824, 1073741824, 2684354560),
    (6442450944, 1073741824, -1073741824, 536870912),
    (6442450944, 1073741824, 4294967296, 5905580032),
    (6442450944, 1073741824, -4294967296, -2684354560),
    (6442450944, -1073741824, 0, -1610612736),
    (6442450944, -1073741824, 1073741824, -536870912),
    (6442450944, -1073741824, -1073741824, -2684354560),
    (6442450944, -1073741824, 4294967296, 2684354560),
    (6442450944, -1073741824, -4294967296, -5905580032),
    (6442450944, 2147483648, 0, 3221225472),
    (6442450944, 2147483648, 1073741824, 4294967296),
    (6442450944, 2147483648, -1073741824, 2147483648),
    (6442450944, 2147483648, 4294967296, 7516192768),
    (6442450944, 2147483648, -4294967296, -1073741824),
    (6442450944, -2147483648, 0, -3221225472),
    (6442450944, -2147483648, 1073741824, -2147483648),
    (6442450944, -2147483648, -1073741824, -4294967296),
    (6442450944, -2147483648, 4294967296, 1073741824),
    (6442450944, -2147483648, -4294967296, -7516192768),
    (6442450944, 4611686018427387904, 0, 6917529027641081856),
    (6442450944, 4611686018427387904, 1073741824, 6917529028714823680),
    (6442450944, 4611686018427387904, -1073741824, 6917529026567340032),
    (6442450944, 4611686018427387904, 4294967296, 6917529031936049152),
    (6442450944, 4611686018427387904, -4294967296, 6917529023346114560),
    (6442450944, -4611686018427387904, 0, -6917529027641081856),
    (6442450944, -4611686018427387904, 1073741824, -6917529026567340032),
    (6442450944, -4611686018427387904, -1073741824, -6917529028714823680),
    (6442450944, -4611686018427387904, 4294967296, -6917529023346114560),
    (6442450944, -4611686018427387904, -4294967296, -6917529031936049152),
    (-6442450944, 6442450944, 0, -9663676416),
    (-6442450944, 6442450944, 1073741824, -8589934592),
    (-6442450944, 6442450944, -1073741824, -10737418240),
    (-6442450944, 6442450944, 4294967296, -5368709120),
    (-6442450944, 6442450944, -4294967296, -13958643712),
    (-6442450944, -6442450944, 0, 9663676416),
    (-6442450944, -6442450944, 1073741824, 10737418240),
    (-6442450944, -6442450944, -1073741824, 8589934592),
    (-6442450944, -6442450944, 4294967296, 13958643712),
    (-6442450944, -6442450944, -4294967296, 5368709120),
    (-6442450944, 8589934592, 0, -12884901888),
    (-6442450944, 8589934592, 1073741824, -11811160064),
    (-6442450944, 8589934592, -1073741824, -13958643712),
    (-6442450944, 8589934592, 4294967296, -8589934592),
    (-6442450944, 8589934592, -4294967296, -17179869184),
    (-6442450944, -8589934592, 0, 12884901888),
    (-6442450944, -8589934592, 1073741824, 13958643712),
    (-6442450944, -8589934592, -1073741824, 11811160064),
    (-6442450944, -8589934592, 4294967296, 17179869184),
    (-6442450944, -8589934592, -4294967296, 8589934592),
    (-6442450944, 1073741824, 0, -1610612736),
    (-6442450944, 1073741824, 1073741824, -536870912),
    (-6442450944, 1073741824, -1073741824, -2684354560),
    (-6442450944, 1073741824, 4294967296, 2684354560),
    (-6442450944, 1073741824, -4294967296, -5905580032),
    (-6442450944, -1073741824, 0, 1610612736),
    (-6442450944, -1073741824, 1073741824, 2684354560),
    (-6442450944, -1073741824, -1073741824, 536870912),
    (-6442450944, -1073741824, 4294967296, 5905580032),
    (-6442450944, -1073741824, -4294967296, -2684354560),
    (-6442450944, 2147483648, 0, -3221225472),
    (-6442450944, 2147483648, 1073741824, -2147483648),
    (-6442450944, 2147483648, -1073741824, -4294967296),
    (-6442450944, 2147483648, 4294967296, 1073741824),
    (-6442450944, 2147483648, -4294967296, -7516192768),
    (-6442450944, -2147483648, 0, 3221225472),
    (-6442450944, -2147483648, 1073741824, 4294967296),
    (-6442450944, -2147483648, -1073741824, 2147483648),
    (-6442450944, -2147483648, 4294967296, 7516192768),
    (-6442450944, -2147483648, -4294967296, -1073741824),
    (-6442450944, 4611686018427387904, 0, -6917529027641081856),
    (-6442450944, 4611686018427387904, 1073741824, -6917529026567340032),
    (-6442450944, 4611686018427387904, -1073741824, -6917529028714823680),
    (-6442450944, 4611686018427387904, 4294967296, -6917529023346114560),
    (-6442450944, 4611686018427387904, -4294967296, -6917529031936049152),
    (-6442450944, -4611686018427387904, 0, 6917529027641081856),
    (-6442450944, -4611686018427387904, 1073741824, 6917529028714823680),
    (-6442450944, -4611686018427387904, -1073741824, 6917529026567340032),
    (-6442450944, -4611686018427387904, 4294967296, 6917529031936049152),
    (-6442450944, -4611686018427387904, -4294967296, 6917529023346114560),
    (8589934592, 6442450944, 0, 12884901888),
    (8589934592, 6442450944, 1073741824, 13958643712),
    (8589934592, 6442450944, -1073741824, 11811160064),
    (8589934592, 6442450944, 4294967296, 17179869184),
    (8589934592, 6442450944, -4294967296, 8589934592),
    (8589934592, -6442450944, 0, -12884901888),
    (8589934592, -6442450944, 1073741824, -11811160064),
    (8589934592, -6442450944, -1073741824, -13958643712),
    (8589934592, -6442450944, 4294967296, -8589934592),
    (8589934592, -6442450944, -4294967296, -17179869184),
    (8589934592, 8589934592, 0, 17179869184),
    (8589934592, 8589934592, 1073741824, 18253611008),
    (8589934592, 8589934592, -1073741824, 16106127360),
    (8589934592, 8589934592, 4294967296, 21474836480),
    (8589934592, 8589934592, -4294967296, 12884901888),
    (8589934592, -8589934592, 0, -17179869184),
    (8589934592, -8589934592, 1073741824, -16106127360),
    (8589934592, -8589934592, -1073741824, -18253611008),
    (8589934592, -8589934592, 4294967296, -12884901888),
    (8589934592, -8589934592, -4294967296, -21474836480),
    (8589934592, 1073741824, 0, 2147483648),
    (8589934592, 1073741824, 1073741824, 3221225472),
    (8589934592, 1073741824, -1073741824, 1073741824),
    (8589934592, 1073741824, 4294967296, 6442450944),
    (8589934592, 1073741824, -4294967296, -2147483648),
    (8589934592, -1073741824, 0, -2147483648),
    (8589934592, -1073741824, 1073741824, -1073741824),
    (8589934592, -1073741824, -1073741824, -3221225472),
    (8589934592, -1073741824, 4294967296, 2147483648),
    (8589934592, -1073741824, -4294967296, -6442450944),
    (8589934592, 2147483648, 0, 4294967296),
    (8589934592, 2147483648, 1073741824, 5368709120),
    (8589934592, 2147483648, -1073741824, 3221225472),
    (8589934592, 2147483648, 4294967296, 8589934592),
    (8589934592, 2147483648, -4294967296, 0),
    (8589934592, -2147483648, 0, -4294967296),
    (8589934592, -2147483648, 1073741824, -3221225472),
    (8589934592, -2147483648, -1073741824, -5368709120),
    (8589934592, -2147483648, 4294967296, 0),
    (8589934592, -2147483648, -4294967296, -8589934592),
    (8589934592, 4611686018427387904, 0, 9223372036854775807),
    (8589934592, 4611686018427387904, 1073741824, 9223372036854775807),
    (8589934592, 4611686018427387904, -1073741824, 9223372035781033984),
    (8589934592, 4611686018427387904, 4294967296, 9223372036854775807),
    (8589934592, 4611686018427387904, -4294967296, 9223372032559808512),
    (8589934592, -4611686018427387904, 0, -9223372036854775808),
    (8589934592, -4611686018427387904, 1073741824, -9223372035781033984),
    (8589934592, -4611686018427387904, -1073741824, -9223372036854775808),
    (8589934592, -4611686018427387904, 4294967296, -9223372032559808512),
    (8589934592, -4611686018427387904, -4294967296, -9223372036854775808),
    (-8589934592, 6442450944, 0, -12884901888),
    (-8589934592, 6442450944, 1073741824, -11811160064),
    (-8589934592, 6442450944, -1073741824, -13958643712),
    (-8589934592, 6442450944, 4294967296, -8589934592),
    (-8589934592, 6442450944, -4294967296, -17179869184),
    (-8589934592, -6442450944, 0, 12884901888),
    (-8589934592, -6442450944, 1073741824, 13958643712),
    (-8589934592, -6442450944, -1073741824, 11811160064),
    (-8589934592, -6442450944, 4294967296, 17179869184),
    (-8589934592, -6442450944, -4294967296, 8589934592),
    (-8589934592, 8589934592, 0, -17179869184),
    (-8589934592, 8589934592, 1073741824, -16106127360),
    (-8589934592, 8589934592, -1073741824, -18253611008),
    (-8589934592, 8589934592, 4294967296, -12884901888),
    (-8589934592, 8589934592, -4294967296, -21474836480),
    (-8589934592, -8589934592, 0, 17179869184),
    (-8589934592, -8589934592, 1073741824, 18253611008),
    (-8589934592, -8589934592, -1073741824, 16106127360),
    (-8589934592, -8589934592, 4294967296, 21474836480),
    (-8589934592, -8589934592, -4294967296, 12884901888),
    (-8589934592, 1073741824, 0, -2147483648),
    (-8589934592, 1073741824, 1073741824, -1073741824),
    (-8589934592, 1073741824, -1073741824, -3221225472),
    (-8589934592, 1073741824, 4294967296, 2147483648),
    (-8589934592, 1073741824, -4294967296, -6442450944),
    (-8589934592, -1073741824, 0, 2147483648),
    (-8589934592, -1073741824, 1073741824, 3221225472),
    (-8589934592, -1073741824, -1073741824, 1073741824),
    (-8589934592, -1073741824, 4294967296, 6442450944),
    (-8589934592, -1073741824, -4294967296, -2147483648),
    (-8589934592, 2147483648, 0, -4294967296),
    (-8589934592, 2147483648, 1073741824, -3221225472),
    (-8589934592, 2147483648, -1073741824, -5368709120),
    (-8589934592, 2147483648, 4294967296, 0),
    (-8589934592, 2147483648, -4294967296, -8589934592),
    (-8589934592, -2147483648, 0, 4294967296),
    (-8589934592, -2147483648, 1073741824, 5368709120),
    (-8589934592, -2147483648, -1073741824, 3221225472),
    (-8589934592, -2147483648, 4294967296, 8589934592),
    (-8589934592, -2147483648, -4294967296, 0),
    (-8589934592, 4611686018427387904, 0, -9223372036854775808),
    (-8589934592, 4611686018427387904, 1073741824, -9223372035781033984),
    (-8589934592, 4611686018427387904, -1073741824, -9223372036854775808),
    (-8589934592, 4611686018427387904, 4294967296, -9223372032559808512),
    (-8589934592, 4611686018427387904, -4294967296, -9223372036854775808),
    (-8589934592, -4611686018427387904, 0, 9223372036854775807),
    (-8589934592, -4611686018427387904, 1073741824, 9223372036854775807),
    (-8589934592, -4611686018427387904, -1073741824, 9223372035781033984),
    (-8589934592, -4611686018427387904, 4294967296, 9223372036854775807),
    (-8589934592, -4611686018427387904, -4294967296, 9223372032559808512),
    (1073741824, 6442450944, 0, 1610612736),
    (1073741824, 6442450944, 1073741824, 2684354560),
    (1073741824, 6442450944, -1073741824, 536870912),
    (1073741824, 6442450944, 4294967296, 5905580032),
    (1073741824, 6442450944, -4294967296, -2684354560),
    (1073741824, -6442450944, 0, -1610612736),
    (1073741824, -6442450944, 1073741824, -536870912),
    (1073741824, -6442450944, -1073741824, -2684354560),
    (1073741824, -6442450944, 4294967296, 2684354560),
    (1073741824, -6442450944, -4294967296, -5905580032),
    (1073741824, 8589934592, 0, 2147483648),
    (1073741824, 8589934592, 1073741824, 3221225472),
    (1073741824, 8589934592, -1073741824, 1073741824),
    (1073741824, 8589934592, 4294967296, 6442450944),
    (1073741824, 8589934592, -4294967296, -2147483648),
    (1073741824, -8589934592, 0, -2147483648),
    (1073741824, -8589934592, 1073741824, -1073741824),
    (1073741824, -8589934592, -1073741824, -3221225472),
    (1073741824, -8589934592, 4294967296, 2147483648),
    (1073741824, -8589934592, -4294967296, -6442450944),
    (1073741824, 1073741824, 0, 268435456),
    (1073741824, 1073741824, 1073741824, 1342177280),
    (1073741824, 1073741824, -1073741824, -805306368),
    (1073741824, 1073741824, 4294967296, 4563402752),
    (1073741824, 1073741824, -4294967296, -4026531840),
    (1073741824, -1073741824, 0, -268435456),
    (1073741824, -1073741824, 1073741824, 805306368),
    (1073741824, -1073741824, -1073741824, -1342177280),
    (1073741824, -1073741824, 4294967296, 4026531840),
    (1073741824, -1073741824, -4294967296, -4563402752),
    (1073741824, 2147483648, 0, 536870912),
    (1073741824, 2147483648, 1073741824, 1610612736),
    (1073741824, 2147483648, -1073741824, -536870912),
    (1073741824, 2147483648, 4294967296, 4831838208),
    (1073741824, 2147483648, -4294967296, -3758096384),
    (1073741824, -2147483648, 0, -536870912),
    (1073741824, -2147483648, 1073741824, 536870912),
    (1073741824, -2147483648, -1073741824, -1610612736),
    (1073741824, -2147483648, 4294967296, 3758096384),
    (1073741824, -2147483648, -4294967296, -4831838208),
    (1073741824, 4611686018427387904, 0, 1152921504606846976),
    (1073741824, 4611686018427387904, 1073741824, 1152921505680588800),
    (1073741824, 4611686018427387904, -1073741824, 1152921503533105152),
    (1073741824, 4611686018427387904, 4294967296, 1152921508901814272),
    (1073741824, 4611686018427387904, -4294967296, 1152921500311879680),
    (1073741824, -4611686018427387904, 0, -1152921504606846976),
    (1073741824, -4611686018427387904, 1073741824, -1152921503533105152),
    (1073741824, -4611686018427387904, -1073741824, -1152921505680588800),
    (1073741824, -4611686018427387904, 4294967296, -1152921500311879680),
    (1073741824, -4611686018427387904, -4294967296, -1152921508901814272),
    (-1073741824, 6442450944, 0, -1610612736),
    (-1073741824, 6442450944, 1073741824, -536870912),
    (-1073741824, 6442450944, -1073741824, -2684354560),
    (-1073741824, 6442450944, 4294967296, 2684354560),
    (-1073741824, 6442450944, -4294967296, -5905580032),
    (-1073741824, -6442450944, 0, 1610612736),
    (-1073741824, -6442450944, 1073741824, 2684354560),
    (-1073741824, -6442450944, -1073741824, 536870912),
    (-1073741824, -6442450944, 4294967296, 5905580032),
    (-1073741824, -6442450944, -4294967296, -2684354560),
    (-1073741824, 8589934592, 0, -2147483648),
    (-1073741824, 8589934592, 1073741824, -1073741824),
    (-1073741824, 8589934592, -1073741824, -3221225472),
    (-1073741824, 8589934592, 4294967296, 2147483648),
    (-1073741824, 8589934592, -4294967296, -6442450944),
    (-1073741824, -8589934592, 0, 2147483648),
    (-1073741824, -8589934592, 1073741824, 3221225472),
    (-1073741824, -8589934592, -1073741824, 1073741824),
    (-1073741824, -8589934592, 4294967296, 6442450944),
    (-1073741824, -8589934592, -4294967296, -2147483648),
    (-1073741824, 1073741824, 0, -268435456),
    (-1073741824, 1073741824, 1073741824, 805306368),
    (-1073741824, 1073741824, -1073741824, -1342177280),
    (-1073741824, 1073741824, 4294967296, 4026531840),
    (-1073741824, 1073741824, -4294967296, -4563402752),
    (-1073741824, -1073741824, 0, 268435456),
    (-1073741824, -1073741824, 1073741824, 1342177280),
    (-1073741824, -1073741824, -1073741824, -805306368),
    (-1073741824, -1073741824, 4294967296, 4563402752),
    (-1073741824, -1073741824, -4294967296, -4026531840),
    (-1073741824, 2147483648, 0, -536870912),
    (-1073741824, 2147483648, 1073741824, 536870912),
    (-1073741824, 2147483648, -1073741824, -1610612736),
    (-1073741824, 2147483648, 4294967296, 3758096384),
    (-1073741824, 2147483648, -4294967296, -4831838208),
    (-1073741824, -2147483648, 0, 536870912),
    (-1073741824, -2147483648, 1073741824, 1610612736),
    (-1073741824, -2147483648, -1073741824, -536870912),
    (-1073741824, -2147483648, 4294967296, 4831838208),
    (-1073741824, -2147483648, -4294967296, -3758096384),
    (-1073741824, 4611686018427387904, 0, -1152921504606846976),
    (-1073741824, 4611686018427387904, 1073741824, -1152921503533105152),
    (-1073741824, 4611686018427387904, -1073741824, -1152921505680588800),
    (-1073741824, 4611686018427387904, 4294967296, -1152921500311879680),
    (-1073741824, 4611686018427387904, -4294967296, -1152921508901814272),
    (-1073741824, -4611686018427387904, 0, 1152921504606846976),
    (-1073741824, -4611686018427387904, 1073741824, 1152921505680588800),
    (-1073741824, -4611686018427387904, -1073741824, 1152921503533105152),
    (-1073741824, -4611686018427387904, 4294967296, 1152921508901814272),
    (-1073741824, -4611686018427387904, -4294967296, 1152921500311879680),
    (2147483648, 6442450944, 0, 3221225472),
    (2147483648, 6442450944, 1073741824, 4294967296),
    (2147483648, 6442450944, -1073741824, 2147483648),
    (2147483648, 6442450944, 4294967296, 7516192768),
    (2147483648, 6442450944, -4294967296, -1073741824),
    (2147483648, -6442450944, 0, -3221225472),
    (2147483648, -6442450944, 1073741824, -2147483648),
    (2147483648, -6442450944, -1073741824, -4294967296),
    (2147483648, -6442450944, 4294967296, 1073741824),
    (2147483648, -6442450944, -4294967296, -7516192768),
    (2147483648, 8589934592, 0, 4294967296),
    (2147483648, 8589934592, 1073741824, 5368709120),
    (2147483648, 8589934592, -1073741824, 3221225472),
    (2147483648, 8589934592, 4294967296, 8589934592),
    (2147483648, 8589934592, -4294967296, 0),
    (2147483648, -8589934592, 0, -4294967296),
    (2147483648, -8589934592, 1073741824, -3221225472),
    (2147483648, -8589934592, -1073741824, -5368709120),
    (2147483648, -8589934592, 4294967296, 0),
    (2147483648, -8589934592, -4294967296, -8589934592),
    (2147483648, 1073741824, 0, 536870912),
    (2147483648, 1073741824, 1073741824, 1610612736),
    (2147483648, 1073741824, -1073741824, -536870912),
    (2147483648, 1073741824, 4294967296, 4831838208),
    (2147483648, 1073741824, -4294967296, -3758096384),
    (2147483648, -1073741824, 0, -536870912),
    (2147483648, -1073741824, 1073741824, 536870912),
    (2147483648, -1073741824, -1073741824, -1610612736),
    (2147483648, -1073741824, 4294967296, 3758096384),
    (2147483648, -1073741824, -4294967296, -4831838208),
    (2147483648, 2147483648, 1073741824, 2147483648),
    (2147483648, 2147483648, -1073741824, 0),
    (2147483648, -2147483648, 1073741824, 0),
    (2147483648, -2147483648, -1073741824, -2147483648),
    (2147483648, 4611686018427387904, 0, 2305843009213693952),
    (2147483648, 4611686018427387904, 1073741824, 2305843010287435776),
    (2147483648, 4611686018427387904, -1073741824, 2305843008139952128),
    (2147483648, 4611686018427387904, 4294967296, 2305843013508661248),
    (2147483648, 4611686018427387904, -4294967296, 2305843004918726656),
    (2147483648, -4611686018427387904, 0, -2305843009213693952),
    (2147483648, -4611686018427387904, 1073741824, -2305843008139952128),
    (2147483648, -4611686018427387904, -1073741824, -2305843010287435776),
    (2147483648, -4611686018427387904, 4294967296, -2305843004918726656),
    (2147483648, -4611686018427387904, -4294967296, -2305843013508661248),
    (-2147483648, 6442450944, 0, -3221225472),
    (-2147483648, 6442450944, 1073741824, -2147483648),
    (-2147483648, 6442450944, -1073741824, -4294967296),
    (-2147483648, 6442450944, 4294967296, 1073741824),
    (-2147483648, 6442450944, -4294967296, -7516192768),
    (-2147483648, -6442450944, 0, 3221225472),
    (-2147483648, -6442450944, 1073741824, 4294967296),
    (-2147483648, -6442450944, -1073741824, 2147483648),
    (-2147483648, -6442450944, 4294967296, 7516192768),
    (-2147483648, -6442450944, -4294967296, -1073741824),
    (-2147483648, 8589934592, 0, -4294967296),
    (-2147483648, 8589934592, 1073741824, -3221225472),
    (-2147483648, 8589934592, -1073741824, -5368709120),
    (-2147483648, 8589934592, 4294967296, 0),
    (-2147483648, 8589934592, -4294967296, -8589934592),
    (-2147483648, -8589934592, 0, 4294967296),
    (-2147483648, -8589934592, 1073741824, 5368709120),
    (-2147483648, -8589934592, -1073741824, 3221225472),
    (-2147483648, -8589934592, 4294967296, 8589934592),
    (-2147483648, -8589934592, -4294967296, 0),
    (-2147483648, 1073741824, 0, -536870912),
    (-2147483648, 1073741824, 1073741824, 536870912),
    (-2147483648, 1073741824, -1073741824, -1610612736),
    (-2147483648, 1073741824, 4294967296, 3758096384),
    (-2147483648, 1073741824, -4294967296, -4831838208),
    (-2147483648, -1073741824, 0, 536870912),
    (-2147483648, -1073741824, 1073741824, 1610612736),
    (-2147483648, -1073741824, -1073741824, -536870912),
    (-2147483648, -1073741824, 4294967296, 4831838208),
    (-2147483648, -1073741824, -4294967296, -3758096384),
    (-2147483648, 2147483648, 1073741824, 0),
    (-2147483648, 2147483648, -1073741824, -2147483648),
    (-2147483648, -2147483648, 1073741824, 2147483648),
    (-2147483648, -2147483648, -1073741824, 0),
    (-2147483648, 4611686018427387904, 0, -2305843009213693952),
    (-2147483648, 4611686018427387904, 1073741824, -2305843008139952128),
    (-2147483648, 4611686018427387904, -1073741824, -2305843010287435776),
    (-2147483648, 4611686018427387904, 4294967296, -2305843004918726656),
    (-2147483648, 4611686018427387904, -4294967296, -2305843013508661248),
    (-2147483648, -4611686018427387904, 0, 2305843009213693952),
    (-2147483648, -4611686018427387904, 1073741824, 2305843010287435776),
    (-2147483648, -4611686018427387904, -1073741824, 2305843008139952128),
    (-2147483648, -4611686018427387904, 4294967296, 2305843013508661248),
    (-2147483648, -4611686018427387904, -4294967296, 2305843004918726656),
    (4611686018427387904, 6442450944, 0, 6917529027641081856),
    (4611686018427387904, 6442450944, 1073741824, 6917529028714823680),
    (4611686018427387904, 6442450944, -1073741824, 6917529026567340032),
    (4611686018427387904, 6442450944, 4294967296, 6917529031936049152),
    (4611686018427387904, 6442450944, -4294967296, 6917529023346114560),
    (4611686018427387904, -6442450944, 0, -6917529027641081856),
    (4611686018427387904, -6442450944, 1073741824, -6917529026567340032),
    (4611686018427387904, -6442450944, -1073741824, -6917529028714823680),
    (4611686018427387904, -6442450944, 4294967296, -6917529023346114560),
    (4611686018427387904, -6442450944, -4294967296, -6917529031936049152),
    (4611686018427387904, 8589934592, 0, 9223372036854775807),
    (4611686018427387904, 8589934592, 1073741824, 9223372036854775807),
    (4611686018427387904, 8589934592, -1073741824, 9223372035781033984),
    (4611686018427387904, 8589934592, 4294967296, 9223372036854775807),
    (4611686018427387904, 8589934592, -4294967296, 9223372032559808512),
    (4611686018427387904, -8589934592, 0, -9223372036854775808),
    (4611686018427387904, -8589934592, 1073741824, -9223372035781033984),
    (4611686018427387904, -8589934592, -1073741824, -9223372036854775808),
    (4611686018427387904, -8589934592, 4294967296, -9223372032559808512),
    (4611686018427387904, -8589934592, -4294967296, -9223372036854775808),
    (4611686018427387904, 1073741824, 0, 1152921504606846976),
    (4611686018427387904, 1073741824, 1073741824, 1152921505680588800),
    (4611686018427387904, 1073741824, -1073741824, 1152921503533105152),
    (4611686018427387904, 1073741824, 4294967296, 1152921508901814272),
    (4611686018427387904, 1073741824, -4294967296, 1152921500311879680),
    (4611686018427387904, -1073741824, 0, -1152921504606846976),
    (4611686018427387904, -1073741824, 1073741824, -1152921503533105152),
    (4611686018427387904, -1073741824, -1073741824, -1152921505680588800),
    (4611686018427387904, -1073741824, 4294967296, -1152921500311879680),
    (4611686018427387904, -1073741824, -4294967296, -1152921508901814272),
    (4611686018427387904, 2147483648, 0, 2305843009213693952),
    (4611686018427387904, 2147483648, 1073741824, 2305843010287435776),
    (4611686018427387904, 2147483648, -1073741824, 2305843008139952128),
    (4611686018427387904, 2147483648, 4294967296, 2305843013508661248),
    (4611686018427387904, 2147483648, -4294967296, 2305843004918726656),
    (4611686018427387904, -2147483648, 0, -2305843009213693952),
    (4611686018427387904, -2147483648, 1073741824, -2305843008139952128),
    (4611686018427387904, -2147483648, -1073741824, -2305843010287435776),
    (4611686018427387904, -2147483648, 4294967296, -2305843004918726656),
    (4611686018427387904, -2147483648, -4294967296, -2305843013508661248),
    (4611686018427387904, 4611686018427387904, 0, 9223372036854775807),
    (4611686018427387904, 4611686018427387904, 1073741824, 9223372036854775807),
    (4611686018427387904, 4611686018427387904, -1073741824, 9223372036854775807),
    (4611686018427387904, 4611686018427387904, 4294967296, 9223372036854775807),
    (4611686018427387904, 4611686018427387904, -4294967296, 9223372036854775807),
    (4611686018427387904, -4611686018427387904, 0, -9223372036854775808),
    (4611686018427387904, -4611686018427387904, 1073741824, -9223372036854775808),
    (4611686018427387904, -4611686018427387904, -1073741824, -9223372036854775808),
    (4611686018427387904, -4611686018427387904, 4294967296, -9223372036854775808),
    (4611686018427387904, -4611686018427387904, -4294967296, -9223372036854775808),
    (-4611686018427387904, 6442450944, 0, -6917529027641081856),
    (-4611686018427387904, 6442450944, 1073741824, -6917529026567340032),
    (-4611686018427387904, 6442450944, -1073741824, -6917529028714823680),
    (-4611686018427387904, 6442450944, 4294967296, -6917529023346114560),
    (-4611686018427387904, 6442450944, -4294967296, -6917529031936049152),
    (-4611686018427387904, -6442450944, 0, 6917529027641081856),
    (-4611686018427387904, -6442450944, 1073741824, 6917529028714823680),
    (-4611686018427387904, -6442450944, -1073741824, 6917529026567340032),
    (-4611686018427387904, -6442450944, 4294967296, 6917529031936049152),
    (-4611686018427387904, -6442450944, -4294967296, 6917529023346114560),
    (-4611686018427387904, 8589934592, 0, -9223372036854775808),
    (-4611686018427387904, 8589934592, 1073741824, -9223372035781033984),
    (-4611686018427387904, 8589934592, -1073741824, -9223372036854775808),
    (-4611686018427387904, 8589934592, 4294967296, -9223372032559808512),
    (-4611686018427387904, 8589934592, -4294967296, -9223372036854775808),
    (-4611686018427387904, -8589934592, 0, 9223372036854775807),
    (-4611686018427387904, -8589934592, 1073741824, 9223372036854775807),
    (-4611686018427387904, -8589934592, -1073741824, 9223372035781033984),
    (-4611686018427387904, -8589934592, 4294967296, 9223372036854775807),
    (-4611686018427387904, -8589934592, -4294967296, 9223372032559808512),
    (-4611686018427387904, 1073741824, 0, -1152921504606846976),
    (-4611686018427387904, 1073741824, 1073741824, -1152921503533105152),
    (-4611686018427387904, 1073741824, -1073741824, -1152921505680588800),
    (-4611686018427387904, 1073741824, 4294967296, -1152921500311879680),
    (-4611686018427387904, 1073741824, -4294967296, -1152921508901814272),
    (-4611686018427387904, -1073741824, 0, 1152921504606846976),
    (-4611686018427387904, -1073741824, 1073741824, 1152921505680588800),
    (-4611686018427387904, -1073741824, -1073741824, 1152921503533105152),
    (-4611686018427387904, -1073741824, 4294967296, 1152921508901814272),
    (-4611686018427387904, -1073741824, -4294967296, 1152921500311879680),
    (-4611686018427387904, 2147483648, 0, -2305843009213693952),
    (-4611686018427387904, 2147483648, 1073741824, -2305843008139952128),
    (-4611686018427387904, 2147483648, -1073741824, -2305843010287435776),
    (-4611686018427387904, 2147483648, 4294967296, -2305843004918726656),
    (-4611686018427387904, 2147483648, -4294967296, -2305843013508661248),
    (-4611686018427387904, -2147483648, 0, 2305843009213693952),
    (-4611686018427387904, -2147483648, 1073741824, 2305843010287435776),
    (-4611686018427387904, -2147483648, -1073741824, 2305843008139952128),
    (-4611686018427387904, -2147483648, 4294967296, 2305843013508661248),
    (-4611686018427387904, -2147483648, -4294967296, 2305843004918726656),
    (-4611686018427387904, 4611686018427387904, 0, -9223372036854775808),
    (-4611686018427387904, 4611686018427387904, 1073741824, -9223372036854775808),
    (-4611686018427387904, 4611686018427387904, -1073741824, -9223372036854775808),
    (-4611686018427387904, 4611686018427387904, 4294967296, -9223372036854775808),
    (-4611686018427387904, 4611686018427387904, -4294967296, -9223372036854775808),
    (-4611686018427387904, -4611686018427387904, 0, 9223372036854775807),
    (-4611686018427387904, -4611686018427387904, 1073741824, 9223372036854775807),
    (-4611686018427387904, -4611686018427387904, -1073741824, 9223372036854775807),
    (-4611686018427387904, -4611686018427387904, 4294967296, 9223372036854775807),
    (-4611686018427387904, -4611686018427387904, -4294967296, 9223372036854775807),
    (-101, 2147483648, -4294967296, -4294967346),
    (-101, -2147483648, -4294967296, -4294967245),
    (-101, 2147483648, -2147483648, -2147483698),
    (-101, -2147483648, -2147483648, -2147483597),
    (-101, 2147483648, -1, -51),
    (-101, -2147483648, -1, 50),
    (-101, 2147483648, 0, -50),
    (-101, -2147483648, 0, 51),
    (-101, 2147483648, 1, -49),
    (-101, -2147483648, 1, 52),
    (-101, 2147483648, 2147483648, 2147483598),
    (-101, -2147483648, 2147483648, 2147483699),
    (-101, 2147483648, 4294967296, 4294967246),
    (-101, -2147483648, 4294967296, 4294967347),
    (-99, 2147483648, -4294967296, -4294967345),
    (-99, -2147483648, -4294967296, -4294967246),
    (-99, 2147483648, -2147483648, -2147483697),
    (-99, -2147483648, -2147483648, -2147483598),
    (-99, 2147483648, -1, -50),
    (-99, -2147483648, -1, 49),
    (-99, 2147483648, 0, -49),
    (-99, -2147483648, 0, 50),
    (-99, 2147483648, 1, -48),
    (-99, -2147483648, 1, 51),
    (-99, 2147483648, 2147483648, 2147483599),
    (-99, -2147483648, 2147483648, 2147483698),
    (-99, 2147483648, 4294967296, 4294967247),
    (-99, -2147483648, 4294967296, 4294967346),
    (-97, 2147483648, -4294967296, -4294967344),
    (-97, -2147483648, -4294967296, -4294967247),
    (-97, 2147483648, -2147483648, -2147483696),
    (-97, -2147483648, -2147483648, -2147483599),
    (-97, 2147483648, -1, -49),
    (-97, -2147483648, -1, 48),
    (-97, 2147483648, 0, -48),
    (-97, -2147483648, 0, 49),
    (-97, 2147483648, 1, -47),
    (-97, -2147483648, 1, 50),
    (-97, 2147483648, 2147483648, 2147483600),
    (-97, -2147483648, 2147483648, 2147483697),
    (-97, 2147483648, 4294967296, 4294967248),
    (-97, -2147483648, 4294967296, 4294967345),
    (-95, 2147483648, -4294967296, -4294967343),
    (-95, -2147483648, -4294967296, -4294967248),
    (-95, 2147483648, -2147483648, -2147483695),
    (-95, -2147483648, -2147483648, -2147483600),
    (-95, 2147483648, -1, -48),
    (-95, -2147483648, -1, 47),
    (-95, 2147483648, 0, -47),
    (-95, -2147483648, 0, 48),
    (-95, 2147483648, 1, -46),
    (-95, -2147483648, 1, 49),
    (-95, 2147483648, 2147483648, 2147483601),
    (-95, -2147483648, 2147483648, 2147483696),
    (-95, 2147483648, 4294967296, 4294967249),
    (-95, -2147483648, 4294967296, 4294967344),
    (-93, 2147483648, -4294967296, -4294967342),
    (-93, -2147483648, -4294967296, -4294967249),
    (-93, 2147483648, -2147483648, -2147483694),
    (-93, -2147483648, -2147483648, -2147483601),
    (-93, 2147483648, -1, -47),
    (-93, -2147483648, -1, 46),
    (-93, 2147483648, 0, -46),
    (-93, -2147483648, 0, 47),
    (-93, 2147483648, 1, -45),
    (-93, -2147483648, 1, 48),
    (-93, 2147483648, 2147483648, 2147483602),
    (-93, -2147483648, 2147483648, 2147483695),
    (-93, 2147483648, 4294967296, 4294967250),
    (-93, -2147483648, 4294967296, 4294967343),
    (-91, 2147483648, -4294967296, -4294967341),
    (-91, -2147483648, -4294967296, -4294967250),
    (-91, 2147483648, -2147483648, -2147483693),
    (-91, -2147483648, -2147483648, -2147483602),
    (-91, 2147483648, -1, -46),
    (-91, -2147483648, -1, 45),
    (-91, 2147483648, 0, -45),
    (-91, -2147483648, 0, 46),
    (-91, 2147483648, 1, -44),
    (-91, -2147483648, 1, 47),
    (-91, 2147483648, 2147483648, 2147483603),
    (-91, -2147483648, 2147483648, 2147483694),
    (-91, 2147483648, 4294967296, 4294967251),
    (-91, -2147483648, 4294967296, 4294967342),
    (-89, 2147483648, -4294967296, -4294967340),
    (-89, -2147483648, -4294967296, -4294967251),
    (-89, 2147483648, -2147483648, -2147483692),
    (-89, -2147483648, -2147483648, -2147483603),
    (-89, 2147483648, -1, -45),
    (-89, -2147483648, -1, 44),
    (-89, 2147483648, 0, -44),
    (-89, -2147483648, 0, 45),
    (-89, 2147483648, 1, -43),
    (-89, -2147483648, 1, 46),
    (-89, 2147483648, 2147483648, 2147483604),
    (-89, -2147483648, 2147483648, 2147483693),
    (-89, 2147483648, 4294967296, 4294967252),
    (-89, -2147483648, 4294967296, 4294967341),
    (-87, 2147483648, -4294967296, -4294967339),
    (-87, -2147483648, -4294967296, -4294967252),
    (-87, 2147483648, -2147483648, -2147483691),
    (-87, -2147483648, -2147483648, -2147483604),
    (-87, 2147483648, -1, -44),
    (-87, -2147483648, -1, 43),
    (-87, 2147483648, 0, -43),
    (-87, -2147483648, 0, 44),
    (-87, 2147483648, 1, -42),
    (-87, -2147483648, 1, 45),
    (-87, 2147483648, 2147483648, 2147483605),
    (-87, -2147483648, 2147483648, 2147483692),
    (-87, 2147483648, 4294967296, 4294967253),
    (-87, -2147483648, 4294967296, 4294967340),
    (-85, 2147483648, -4294967296, -4294967338),
    (-85, -2147483648, -4294967296, -4294967253),
    (-85, 2147483648, -2147483648, -2147483690),
    (-85, -2147483648, -2147483648, -2147483605),
    (-85, 2147483648, -1, -43),
    (-85, -2147483648, -1, 42),
    (-85, 2147483648, 0, -42),
    (-85, -2147483648, 0, 43),
    (-85, 2147483648, 1, -41),
    (-85, -2147483648, 1, 44),
    (-85, 2147483648, 2147483648, 2147483606),
    (-85, -2147483648, 2147483648, 2147483691),
    (-85, 2147483648, 4294967296, 4294967254),
    (-85, -2147483648, 4294967296, 4294967339),
    (-83, 2147483648, -4294967296, -4294967337),
    (-83, -2147483648, -4294967296, -4294967254),
    (-83, 2147483648, -2147483648, -2147483689),
    (-83, -2147483648, -2147483648, -2147483606),
    (-83, 2147483648, -1, -42),
    (-83, -2147483648, -1, 41),
    (-83, 2147483648, 0, -41),
    (-83, -2147483648, 0, 42),
    (-83, 2147483648, 1, -40),
    (-83, -2147483648, 1, 43),
    (-83, 2147483648, 2147483648, 2147483607),
    (-83, -2147483648, 2147483648, 2147483690),
    (-83, 2147483648, 4294967296, 4294967255),
    (-83, -2147483648, 4294967296, 4294967338),
    (-81, 2147483648, -4294967296, -4294967336),
    (-81, -2147483648, -4294967296, -4294967255),
    (-81, 2147483648, -2147483648, -2147483688),
    (-81, -2147483648, -2147483648, -2147483607),
    (-81, 2147483648, -1, -41),
    (-81, -2147483648, -1, 40),
    (-81, 2147483648, 0, -40),
    (-81, -2147483648, 0, 41),
    (-81, 2147483648, 1, -39),
    (-81, -2147483648, 1, 42),
    (-81, 2147483648, 2147483648, 2147483608),
    (-81, -2147483648, 2147483648, 2147483689),
    (-81, 2147483648, 4294967296, 4294967256),
    (-81, -2147483648, 4294967296, 4294967337),
    (-79, 2147483648, -4294967296, -4294967335),
    (-79, -2147483648, -4294967296, -4294967256),
    (-79, 2147483648, -2147483648, -2147483687),
    (-79, -2147483648, -2147483648, -2147483608),
    (-79, 2147483648, -1, -40),
    (-79, -2147483648, -1, 39),
    (-79, 2147483648, 0, -39),
    (-79, -2147483648, 0, 40),
    (-79, 2147483648, 1, -38),
    (-79, -2147483648, 1, 41),
    (-79, 2147483648, 2147483648, 2147483609),
    (-79, -2147483648, 2147483648, 2147483688),
    (-79, 2147483648, 4294967296, 4294967257),
    (-79, -2147483648, 4294967296, 4294967336),
    (-77, 2147483648, -4294967296, -4294967334),
    (-77, -2147483648, -4294967296, -4294967257),
    (-77, 2147483648, -2147483648, -2147483686),
    (-77, -2147483648, -2147483648, -2147483609),
    (-77, 2147483648, -1, -39),
    (-77, -2147483648, -1, 38),
    (-77, 2147483648, 0, -38),
    (-77, -2147483648, 0, 39),
    (-77, 2147483648, 1, -37),
    (-77, -2147483648, 1, 40),
    (-77, 2147483648, 2147483648, 2147483610),
    (-77, -2147483648, 2147483648, 2147483687),
    (-77, 2147483648, 4294967296, 4294967258),
    (-77, -2147483648, 4294967296, 4294967335),
    (-75, 2147483648, -4294967296, -4294967333),
    (-75, -2147483648, -4294967296, -4294967258),
    (-75, 2147483648, -2147483648, -2147483685),
    (-75, -2147483648, -2147483648, -2147483610),
    (-75, 2147483648, -1, -38),
    (-75, -2147483648, -1, 37),
    (-75, 2147483648, 0, -37),
    (-75, -2147483648, 0, 38),
    (-75, 2147483648, 1, -36),
    (-75, -2147483648, 1, 39),
    (-75, 2147483648, 2147483648, 2147483611),
    (-75, -2147483648, 2147483648, 2147483686),
    (-75, 2147483648, 4294967296, 4294967259),
    (-75, -2147483648, 4294967296, 4294967334),
    (-73, 2147483648, -4294967296, -4294967332),
    (-73, -2147483648, -4294967296, -4294967259),
    (-73, 2147483648, -2147483648, -2147483684),
    (-73, -2147483648, -2147483648, -2147483611),
    (-73, 2147483648, -1, -37),
    (-73, -2147483648, -1, 36),
    (-73, 2147483648, 0, -36),
    (-73, -2147483648, 0, 37),
    (-73, 2147483648, 1, -35),
    (-73, -2147483648, 1, 38),
    (-73, 2147483648, 2147483648, 2147483612),
    (-73, -2147483648, 2147483648, 2147483685),
    (-73, 2147483648, 4294967296, 4294967260),
    (-73, -2147483648, 4294967296, 4294967333),
    (-71, 2147483648, -4294967296, -4294967331),
    (-71, -2147483648, -4294967296, -4294967260),
    (-71, 2147483648, -2147483648, -2147483683),
    (-71, -2147483648, -2147483648, -2147483612),
    (-71, 2147483648, -1, -36),
    (-71, -2147483648, -1, 35),
    (-71, 2147483648, 0, -35),
    (-71, -2147483648, 0, 36),
    (-71, 2147483648, 1, -34),
    (-71, -2147483648, 1, 37),
    (-71, 2147483648, 2147483648, 2147483613),
    (-71, -2147483648, 2147483648, 2147483684),
    (-71, 2147483648, 4294967296, 4294967261),
    (-71, -2147483648, 4294967296, 4294967332),
    (-69, 2147483648, -4294967296, -4294967330),
    (-69, -2147483648, -4294967296, -4294967261),
    (-69, 2147483648, -2147483648, -2147483682),
    (-69, -2147483648, -2147483648, -2147483613),
    (-69, 2147483648, -1, -35),
    (-69, -2147483648, -1, 34),
    (-69, 2147483648, 0, -34),
    (-69, -2147483648, 0, 35),
    (-69, 2147483648, 1, -33),
    (-69, -2147483648, 1, 36),
    (-69, 2147483648, 2147483648, 2147483614),
    (-69, -2147483648, 2147483648, 2147483683),
    (-69, 2147483648, 4294967296, 4294967262),
    (-69, -2147483648, 4294967296, 4294967331),
    (-67, 2147483648, -4294967296, -4294967329),
    (-67, -2147483648, -4294967296, -4294967262),
    (-67, 2147483648, -2147483648, -2147483681),
    (-67, -2147483648, -2147483648, -2147483614),
    (-67, 2147483648, -1, -34),
    (-67, -2147483648, -1, 33),
    (-67, 2147483648, 0, -33),
    (-67, -2147483648, 0, 34),
    (-67, 2147483648, 1, -32),
    (-67, -2147483648, 1, 35),
    (-67, 2147483648, 2147483648, 2147483615),
    (-67, -2147483648, 2147483648, 2147483682),
    (-67, 2147483648, 4294967296, 4294967263),
    (-67, -2147483648, 4294967296, 4294967330),
    (-65, 2147483648, -4294967296, -4294967328),
    (-65, -2147483648, -4294967296, -4294967263),
    (-65, 2147483648, -2147483648, -2147483680),
    (-65, -2147483648, -2147483648, -2147483615),
    (-65, 2147483648, -1, -33),
    (-65, -2147483648, -1, 32),
    (-65, 2147483648, 0, -32),
    (-65, -2147483648, 0, 33),
    (-65, 2147483648, 1, -31),
    (-65, -2147483648, 1, 34),
    (-65, 2147483648, 2147483648, 2147483616),
    (-65, -2147483648, 2147483648, 2147483681),
    (-65, 2147483648, 4294967296, 4294967264),
    (-65, -2147483648, 4294967296, 4294967329),
    (-63, 2147483648, -4294967296, -4294967327),
    (-63, -2147483648, -4294967296, -4294967264),
    (-63, 2147483648, -2147483648, -2147483679),
    (-63, -2147483648, -2147483648, -2147483616),
    (-63, 2147483648, -1, -32),
    (-63, -2147483648, -1, 31),
    (-63, 2147483648, 0, -31),
    (-63, -2147483648, 0, 32),
    (-63, 2147483648, 1, -30),
    (-63, -2147483648, 1, 33),
    (-63, 2147483648, 2147483648, 2147483617),
    (-63, -2147483648, 2147483648, 2147483680),
    (-63, 2147483648, 4294967296, 4294967265),
    (-63, -2147483648, 4294967296, 4294967328),
    (-61, 2147483648, -4294967296, -4294967326),
    (-61, -2147483648, -4294967296, -4294967265),
    (-61, 2147483648, -2147483648, -2147483678),
    (-61, -2147483648, -2147483648, -2147483617),
    (-61, 2147483648, -1, -31),
    (-61, -2147483648, -1, 30),
    (-61, 2147483648, 0, -30),
    (-61, -2147483648, 0, 31),
    (-61, 2147483648, 1, -29),
    (-61, -2147483648, 1, 32),
    (-61, 2147483648, 2147483648, 2147483618),
    (-61, -2147483648, 2147483648, 2147483679),
    (-61, 2147483648, 4294967296, 4294967266),
    (-61, -2147483648, 4294967296, 4294967327),
    (-59, 2147483648, -4294967296, -4294967325),
    (-59, -2147483648, -4294967296, -4294967266),
    (-59, 2147483648, -2147483648, -2147483677),
    (-59, -2147483648, -2147483648, -2147483618),
    (-59, 2147483648, -1, -30),
    (-59, -2147483648, -1, 29),
    (-59, 2147483648, 0, -29),
    (-59, -2147483648, 0, 30),
    (-59, 2147483648, 1, -28),
    (-59, -2147483648, 1, 31),
    (-59, 2147483648, 2147483648, 2147483619),
    (-59, -2147483648, 2147483648, 2147483678),
    (-59, 2147483648, 4294967296, 4294967267),
    (-59, -2147483648, 4294967296, 4294967326),
    (-57, 2147483648, -4294967296, -4294967324),
    (-57, -2147483648, -4294967296, -4294967267),
    (-57, 2147483648, -2147483648, -2147483676),
    (-57, -2147483648, -2147483648, -2147483619),
    (-57, 2147483648, -1, -29),
    (-57, -2147483648, -1, 28),
    (-57, 2147483648, 0, -28),
    (-57, -2147483648, 0, 29),
    (-57, 2147483648, 1, -27),
    (-57, -2147483648, 1, 30),
    (-57, 2147483648, 2147483648, 2147483620),
    (-57, -2147483648, 2147483648, 2147483677),
    (-57, 2147483648, 4294967296, 4294967268),
    (-57, -2147483648, 4294967296, 4294967325),
    (-55, 2147483648, -4294967296, -4294967323),
    (-55, -2147483648, -4294967296, -4294967268),
    (-55, 2147483648, -2147483648, -2147483675),
    (-55, -2147483648, -2147483648, -2147483620),
    (-55, 2147483648, -1, -28),
    (-55, -2147483648, -1, 27),
    (-55, 2147483648, 0, -27),
    (-55, -2147483648, 0, 28),
    (-55, 2147483648, 1, -26),
    (-55, -2147483648, 1, 29),
    (-55, 2147483648, 2147483648, 2147483621),
    (-55, -2147483648, 2147483648, 2147483676),
    (-55, 2147483648, 4294967296, 4294967269),
    (-55, -2147483648, 4294967296, 4294967324),
    (-53, 2147483648, -4294967296, -4294967322),
    (-53, -2147483648, -4294967296, -4294967269),
    (-53, 2147483648, -2147483648, -2147483674),
    (-53, -2147483648, -2147483648, -2147483621),
    (-53, 2147483648, -1, -27),
    (-53, -2147483648, -1, 26),
    (-53, 2147483648, 0, -26),
    (-53, -2147483648, 0, 27),
    (-53, 2147483648, 1, -25),
    (-53, -2147483648, 1, 28),
    (-53, 2147483648, 2147483648, 2147483622),
    (-53, -2147483648, 2147483648, 2147483675),
    (-53, 2147483648, 4294967296, 4294967270),
    (-53, -2147483648, 4294967296, 4294967323),
    (-51, 2147483648, -4294967296, -4294967321),
    (-51, -2147483648, -4294967296, -4294967270),
    (-51, 2147483648, -2147483648, -2147483673),
    (-51, -2147483648, -2147483648, -2147483622),
    (-51, 2147483648, -1, -26),
    (-51, -2147483648, -1, 25),
    (-51, 2147483648, 0, -25),
    (-51, -2147483648, 0, 26),
    (-51, 2147483648, 1, -24),
    (-51, -2147483648, 1, 27),
    (-51, 2147483648, 2147483648, 2147483623),
    (-51, -2147483648, 2147483648, 2147483674),
    (-51, 2147483648, 4294967296, 4294967271),
    (-51, -2147483648, 4294967296, 4294967322),
    (-49, 2147483648, -4294967296, -4294967320),
    (-49, -2147483648, -4294967296, -4294967271),
    (-49, 2147483648, -2147483648, -2147483672),
    (-49, -2147483648, -2147483648, -2147483623),
    (-49, 2147483648, -1, -25),
    (-49, -2147483648, -1, 24),
    (-49, 2147483648, 0, -24),
    (-49, -2147483648, 0, 25),
    (-49, 2147483648, 1, -23),
    (-49, -2147483648, 1, 26),
    (-49, 2147483648, 2147483648, 2147483624),
    (-49, -2147483648, 2147483648, 2147483673),
    (-49, 2147483648, 4294967296, 4294967272),
    (-49, -2147483648, 4294967296, 4294967321),
    (-47, 2147483648, -4294967296, -4294967319),
    (-47, -2147483648, -4294967296, -4294967272),
    (-47, 2147483648, -2147483648, -2147483671),
    (-47, -2147483648, -2147483648, -2147483624),
    (-47, 2147483648, -1, -24),
    (-47, -2147483648, -1, 23),
    (-47, 2147483648, 0, -23),
    (-47, -2147483648, 0, 24),
    (-47, 2147483648, 1, -22),
    (-47, -2147483648, 1, 25),
    (-47, 2147483648, 2147483648, 2147483625),
    (-47, -2147483648, 2147483648, 2147483672),
    (-47, 2147483648, 4294967296, 4294967273),
    (-47, -2147483648, 4294967296, 4294967320),
    (-45, 2147483648, -4294967296, -4294967318),
    (-45, -2147483648, -4294967296, -4294967273),
    (-45, 2147483648, -2147483648, -2147483670),
    (-45, -2147483648, -2147483648, -2147483625),
    (-45, 2147483648, -1, -23),
    (-45, -2147483648, -1, 22),
    (-45, 2147483648, 0, -22),
    (-45, -2147483648, 0, 23),
    (-45, 2147483648, 1, -21),
    (-45, -2147483648, 1, 24),
    (-45, 2147483648, 2147483648, 2147483626),
    (-45, -2147483648, 2147483648, 2147483671),
    (-45, 2147483648, 4294967296, 4294967274),
    (-45, -2147483648, 4294967296, 4294967319),
    (-43, 2147483648, -4294967296, -4294967317),
    (-43, -2147483648, -4294967296, -4294967274),
    (-43, 2147483648, -2147483648, -2147483669),
    (-43, -2147483648, -2147483648, -2147483626),
    (-43, 2147483648, -1, -22),
    (-43, -2147483648, -1, 21),
    (-43, 2147483648, 0, -21),
    (-43, -2147483648, 0, 22),
    (-43, 2147483648, 1, -20),
    (-43, -2147483648, 1, 23),
    (-43, 2147483648, 2147483648, 2147483627),
    (-43, -2147483648, 2147483648, 2147483670),
    (-43, 2147483648, 4294967296, 4294967275),
    (-43, -2147483648, 4294967296, 4294967318),
    (-41, 2147483648, -4294967296, -4294967316),
    (-41, -2147483648, -4294967296, -4294967275),
    (-41, 2147483648, -2147483648, -2147483668),
    (-41, -2147483648, -2147483648, -2147483627),
    (-41, 2147483648, -1, -21),
    (-41, -2147483648, -1, 20),
    (-41, 2147483648, 0, -20),
    (-41, -2147483648, 0, 21),
    (-41, 2147483648, 1, -19),
    (-41, -2147483648, 1, 22),
    (-41, 2147483648, 2147483648, 2147483628),
    (-41, -2147483648, 2147483648, 2147483669),
    (-41, 2147483648, 4294967296, 4294967276),
    (-41, -2147483648, 4294967296, 4294967317),
    (-39, 2147483648, -4294967296, -4294967315),
    (-39, -2147483648, -4294967296, -4294967276),
    (-39, 2147483648, -2147483648, -2147483667),
    (-39, -2147483648, -2147483648, -2147483628),
    (-39, 2147483648, -1, -20),
    (-39, -2147483648, -1, 19),
    (-39, 2147483648, 0, -19),
    (-39, -2147483648, 0, 20),
    (-39, 2147483648, 1, -18),
    (-39, -2147483648, 1, 21),
    (-39, 2147483648, 2147483648, 2147483629),
    (-39, -2147483648, 2147483648, 2147483668),
    (-39, 2147483648, 4294967296, 4294967277),
    (-39, -2147483648, 4294967296, 4294967316),
    (-37, 2147483648, -4294967296, -4294967314),
    (-37, -2147483648, -4294967296, -4294967277),
    (-37, 2147483648, -2147483648, -2147483666),
    (-37, -2147483648, -2147483648, -2147483629),
    (-37, 2147483648, -1, -19),
    (-37, -2147483648, -1, 18),
    (-37, 2147483648, 0, -18),
    (-37, -2147483648, 0, 19),
    (-37, 2147483648, 1, -17),
    (-37, -2147483648, 1, 20),
    (-37, 2147483648, 2147483648, 2147483630),
    (-37, -2147483648, 2147483648, 2147483667),
    (-37, 2147483648, 4294967296, 4294967278),
    (-37, -2147483648, 4294967296, 4294967315),
    (-35, 2147483648, -4294967296, -4294967313),
    (-35, -2147483648, -4294967296, -4294967278),
    (-35, 2147483648, -2147483648, -2147483665),
    (-35, -2147483648, -2147483648, -2147483630),
    (-35, 2147483648, -1, -18),
    (-35, -2147483648, -1, 17),
    (-35, 2147483648, 0, -17),
    (-35, -2147483648, 0, 18),
    (-35, 2147483648, 1, -16),
    (-35, -2147483648, 1, 19),
    (-35, 2147483648, 2147483648, 2147483631),
    (-35, -2147483648, 2147483648, 2147483666),
    (-35, 2147483648, 4294967296, 4294967279),
    (-35, -2147483648, 4294967296, 4294967314),
    (-33, 2147483648, -4294967296, -4294967312),
    (-33, -2147483648, -4294967296, -4294967279),
    (-33, 2147483648, -2147483648, -2147483664),
    (-33, -2147483648, -2147483648, -2147483631),
    (-33, 2147483648, -1, -17),
    (-33, -2147483648, -1, 16),
    (-33, 2147483648, 0, -16),
    (-33, -2147483648, 0, 17),
    (-33, 2147483648, 1, -15),
    (-33, -2147483648, 1, 18),
    (-33, 2147483648, 2147483648, 2147483632),
    (-33, -2147483648, 2147483648, 2147483665),
    (-33, 2147483648, 4294967296, 4294967280),
    (-33, -2147483648, 4294967296, 4294967313),
    (-31, 2147483648, -4294967296, -4294967311),
    (-31, -2147483648, -4294967296, -4294967280),
    (-31, 2147483648, -2147483648, -2147483663),
    (-31, -2147483648, -2147483648, -2147483632),
    (-31, 2147483648, -1, -16),
    (-31, -2147483648, -1, 15),
    (-31, 2147483648, 0, -15),
    (-31, -2147483648, 0, 16),
    (-31, 2147483648, 1, -14),
    (-31, -2147483648, 1, 17),
    (-31, 2147483648, 2147483648, 2147483633),
    (-31, -2147483648, 2147483648, 2147483664),
    (-31, 2147483648, 4294967296, 4294967281),
    (-31, -2147483648, 4294967296, 4294967312),
    (-29, 2147483648, -4294967296, -4294967310),
    (-29, -2147483648, -4294967296, -4294967281),
    (-29, 2147483648, -2147483648, -2147483662),
    (-29, -2147483648, -2147483648, -2147483633),
    (-29, 2147483648, -1, -15),
    (-29, -2147483648, -1, 14),
    (-29, 2147483648, 0, -14),
    (-29, -2147483648, 0, 15),
    (-29, 2147483648, 1, -13),
    (-29, -2147483648, 1, 16),
    (-29, 2147483648, 2147483648, 2147483634),
    (-29, -2147483648, 2147483648, 2147483663),
    (-29, 2147483648, 4294967296, 4294967282),
    (-29, -2147483648, 4294967296, 4294967311),
    (-27, 2147483648, -4294967296, -4294967309),
    (-27, -2147483648, -4294967296, -4294967282),
    (-27, 2147483648, -2147483648, -2147483661),
    (-27, -2147483648, -2147483648, -2147483634),
    (-27, 2147483648, -1, -14),
    (-27, -2147483648, -1, 13),
    (-27, 2147483648, 0, -13),
    (-27, -2147483648, 0, 14),
    (-27, 2147483648, 1, -12),
    (-27, -2147483648, 1, 15),
    (-27, 2147483648, 2147483648, 2147483635),
    (-27, -2147483648, 2147483648, 2147483662),
    (-27, 2147483648, 4294967296, 4294967283),
    (-27, -2147483648, 4294967296, 4294967310),
    (-25, 2147483648, -4294967296, -4294967308),
    (-25, -2147483648, -4294967296, -4294967283),
    (-25, 2147483648, -2147483648, -2147483660),
    (-25, -2147483648, -2147483648, -2147483635),
    (-25, 2147483648, -1, -13),
    (-25, -2147483648, -1, 12),
    (-25, 2147483648, 0, -12),
    (-25, -2147483648, 0, 13),
    (-25, 2147483648, 1, -11),
    (-25, -2147483648, 1, 14),
    (-25, 2147483648, 2147483648, 2147483636),
    (-25, -2147483648, 2147483648, 2147483661),
    (-25, 2147483648, 4294967296, 4294967284),
    (-25, -2147483648, 4294967296, 4294967309),
    (-23, 2147483648, -4294967296, -4294967307),
    (-23, -2147483648, -4294967296, -4294967284),
    (-23, 2147483648, -2147483648, -2147483659),
    (-23, -2147483648, -2147483648, -2147483636),
    (-23, 2147483648, -1, -12),
    (-23, -2147483648, -1, 11),
    (-23, 2147483648, 0, -11),
    (-23, -2147483648, 0, 12),
    (-23, 2147483648, 1, -10),
    (-23, -2147483648, 1, 13),
    (-23, 2147483648, 2147483648, 2147483637),
    (-23, -2147483648, 2147483648, 2147483660),
    (-23, 2147483648, 4294967296, 4294967285),
    (-23, -2147483648, 4294967296, 4294967308),
    (-21, 2147483648, -4294967296, -4294967306),
    (-21, -2147483648, -4294967296, -4294967285),
    (-21, 2147483648, -2147483648, -2147483658),
    (-21, -2147483648, -2147483648, -2147483637),
    (-21, 2147483648, -1, -11),
    (-21, -2147483648, -1, 10),
    (-21, 2147483648, 0, -10),
    (-21, -2147483648, 0, 11),
    (-21, 2147483648, 1, -9),
    (-21, -2147483648, 1, 12),
    (-21, 2147483648, 2147483648, 2147483638),
    (-21, -2147483648, 2147483648, 2147483659),
    (-21, 2147483648, 4294967296, 4294967286),
    (-21, -2147483648, 4294967296, 4294967307),
    (-19, 2147483648, -4294967296, -4294967305),
    (-19, -2147483648, -4294967296, -4294967286),
    (-19, 2147483648, -2147483648, -2147483657),
    (-19, -2147483648, -2147483648, -2147483638),
    (-19, 2147483648, -1, -10),
    (-19, -2147483648, -1, 9),
    (-19, 2147483648, 0, -9),
    (-19, -2147483648, 0, 10),
    (-19, 2147483648, 1, -8),
    (-19, -2147483648, 1, 11),
    (-19, 2147483648, 2147483648, 2147483639),
    (-19, -2147483648, 2147483648, 2147483658),
    (-19, 2147483648, 4294967296, 4294967287),
    (-19, -2147483648, 4294967296, 4294967306),
    (-17, 2147483648, -4294967296, -4294967304),
    (-17, -2147483648, -4294967296, -4294967287),
    (-17, 2147483648, -2147483648, -2147483656),
    (-17, -2147483648, -2147483648, -2147483639),
    (-17, 2147483648, -1, -9),
    (-17, -2147483648, -1, 8),
    (-17, 2147483648, 0, -8),
    (-17, -2147483648, 0, 9),
    (-17, 2147483648, 1, -7),
    (-17, -2147483648, 1, 10),
    (-17, 2147483648, 2147483648, 2147483640),
    (-17, -2147483648, 2147483648, 2147483657),
    (-17, 2147483648, 4294967296, 4294967288),
    (-17, -2147483648, 4294967296, 4294967305),
    (-15, 2147483648, -4294967296, -4294967303),
    (-15, -2147483648, -4294967296, -4294967288),
    (-15, 2147483648, -2147483648, -2147483655),
    (-15, -2147483648, -2147483648, -2147483640),
    (-15, 2147483648, -1, -8),
    (-15, -2147483648, -1, 7),
    (-15, 2147483648, 0, -7),
    (-15, -2147483648, 0, 8),
    (-15, 2147483648, 1, -6),
    (-15, -2147483648, 1, 9),
    (-15, 2147483648, 2147483648, 2147483641),
    (-15, -2147483648, 2147483648, 2147483656),
    (-15, 2147483648, 4294967296, 4294967289),
    (-15, -2147483648, 4294967296, 4294967304),
    (-13, 2147483648, -4294967296, -4294967302),
    (-13, -2147483648, -4294967296, -4294967289),
    (-13, 2147483648, -2147483648, -2147483654),
    (-13, -2147483648, -2147483648, -2147483641),
    (-13, 2147483648, -1, -7),
    (-13, -2147483648, -1, 6),
    (-13, 2147483648, 0, -6),
    (-13, -2147483648, 0, 7),
    (-13, 2147483648, 1, -5),
    (-13, -2147483648, 1, 8),
    (-13, 2147483648, 2147483648, 2147483642),
    (-13, -2147483648, 2147483648, 2147483655),
    (-13, 2147483648, 4294967296, 4294967290),
    (-13, -2147483648, 4294967296, 4294967303),
    (-11, 2147483648, -4294967296, -4294967301),
    (-11, -2147483648, -4294967296, -4294967290),
    (-11, 2147483648, -2147483648, -2147483653),
    (-11, -2147483648, -2147483648, -2147483642),
    (-11, 2147483648, -1, -6),
    (-11, -2147483648, -1, 5),
    (-11, 2147483648, 0, -5),
    (-11, -2147483648, 0, 6),
    (-11, 2147483648, 1, -4),
    (-11, -2147483648, 1, 7),
    (-11, 2147483648, 2147483648, 2147483643),
    (-11, -2147483648, 2147483648, 2147483654),
    (-11, 2147483648, 4294967296, 4294967291),
    (-11, -2147483648, 4294967296, 4294967302),
    (-9, 2147483648, -4294967296, -4294967300),
    (-9, -2147483648, -4294967296, -4294967291),
    (-9, 2147483648, -2147483648, -2147483652),
    (-9, -2147483648, -2147483648, -2147483643),
    (-9, 2147483648, -1, -5),
    (-9, -2147483648, -1, 4),
    (-9, 2147483648, 0, -4),
    (-9, -2147483648, 0, 5),
    (-9, 2147483648, 1, -3),
    (-9, -2147483648, 1, 6),
    (-9, 2147483648, 2147483648, 2147483644),
    (-9, -2147483648, 2147483648, 2147483653),
    (-9, 2147483648, 4294967296, 4294967292),
    (-9, -2147483648, 4294967296, 4294967301),
    (-7, 2147483648, -4294967296, -4294967299),
    (-7, -2147483648, -4294967296, -4294967292),
    (-7, 2147483648, -2147483648, -2147483651),
    (-7, -2147483648, -2147483648, -2147483644),
    (-7, 2147483648, -1, -4),
    (-7, -2147483648, -1, 3),
    (-7, 2147483648, 0, -3),
    (-7, -2147483648, 0, 4),
    (-7, 2147483648, 1, -2),
    (-7, -2147483648, 1, 5),
    (-7, 2147483648, 2147483648, 2147483645),
    (-7, -2147483648, 2147483648, 2147483652),
    (-7, 2147483648, 4294967296, 4294967293),
    (-7, -2147483648, 4294967296, 4294967300),
    (-5, 2147483648, -4294967296, -4294967298),
    (-5, -2147483648, -4294967296, -4294967293),
    (-5, 2147483648, -2147483648, -2147483650),
    (-5, -2147483648, -2147483648, -2147483645),
    (-5, 2147483648, -1, -3),
    (-5, -2147483648, -1, 2),
    (-5, 2147483648, 0, -2),
    (-5, -2147483648, 0, 3),
    (-5, 2147483648, 1, -1),
    (-5, -2147483648, 1, 4),
    (-5, 2147483648, 2147483648, 2147483646),
    (-5, -2147483648, 2147483648, 2147483651),
    (-5, 2147483648, 4294967296, 4294967294),
    (-5, -2147483648, 4294967296, 4294967299),
    (-3, 2147483648, -4294967296, -4294967297),
    (-3, -2147483648, -4294967296, -4294967294),
    (-3, 2147483648, -2147483648, -2147483649),
    (-3, -2147483648, -2147483648, -2147483646),
    (-3, 2147483648, -1, -2),
    (-3, -2147483648, -1, 1),
    (-3, 2147483648, 0, -1),
    (-3, -2147483648, 0, 2),
    (-3, 2147483648, 1, 0),
    (-3, -2147483648, 1, 3),
    (-3, 2147483648, 2147483648, 2147483647),
    (-3, -2147483648, 2147483648, 2147483650),
    (-3, 2147483648, 4294967296, 4294967295),
    (-3, -2147483648, 4294967296, 4294967298),
    (-1, 2147483648, -2147483648, -2147483648),
    (-1, -2147483648, -2147483648, -2147483647),
    (-1, 2147483648, 2147483648, 2147483648),
    (-1, -2147483648, 2147483648, 2147483649),
    (1, 2147483648, -2147483648, -2147483647),
    (1, -2147483648, -2147483648, -2147483648),
    (1, 2147483648, 2147483648, 2147483649),
    (1, -2147483648, 2147483648, 2147483648),
    (3, 2147483648, -4294967296, -4294967294),
    (3, -2147483648, -4294967296, -4294967297),
    (3, 2147483648, -2147483648, -2147483646),
    (3, -2147483648, -2147483648, -2147483649),
    (3, 2147483648, -1, 1),
    (3, -2147483648, -1, -2),
    (3, 2147483648, 0, 2),
    (3, -2147483648, 0, -1),
    (3, 2147483648, 1, 3),
    (3, -2147483648, 1, 0),
    (3, 2147483648, 2147483648, 2147483650),
    (3, -2147483648, 2147483648, 2147483647),
    (3, 2147483648, 4294967296, 4294967298),
    (3, -2147483648, 4294967296, 4294967295),
    (5, 2147483648, -4294967296, -4294967293),
    (5, -2147483648, -4294967296, -4294967298),
    (5, 2147483648, -2147483648, -2147483645),
    (5, -2147483648, -2147483648, -2147483650),
    (5, 2147483648, -1, 2),
    (5, -2147483648, -1, -3),
    (5, 2147483648, 0, 3),
    (5, -2147483648, 0, -2),
    (5, 2147483648, 1, 4),
    (5, -2147483648, 1, -1),
    (5, 2147483648, 2147483648, 2147483651),
    (5, -2147483648, 2147483648, 2147483646),
    (5, 2147483648, 4294967296, 4294967299),
    (5, -2147483648, 4294967296, 4294967294),
    (7, 2147483648, -4294967296, -4294967292),
    (7, -2147483648, -4294967296, -4294967299),
    (7, 2147483648, -2147483648, -2147483644),
    (7, -2147483648, -2147483648, -2147483651),
    (7, 2147483648, -1, 3),
    (7, -2147483648, -1, -4),
    (7, 2147483648, 0, 4),
    (7, -2147483648, 0, -3),
    (7, 2147483648, 1, 5),
    (7, -2147483648, 1, -2),
    (7, 2147483648, 2147483648, 2147483652),
    (7, -2147483648, 2147483648, 2147483645),
    (7, 2147483648, 4294967296, 4294967300),
    (7, -2147483648, 4294967296, 4294967293),
    (9, 2147483648, -4294967296, -4294967291),
    (9, -2147483648, -4294967296, -4294967300),
    (9, 2147483648, -2147483648, -2147483643),
    (9, -2147483648, -2147483648, -2147483652),
    (9, 2147483648, -1, 4),
    (9, -2147483648, -1, -5),
    (9, 2147483648, 0, 5),
    (9, -2147483648, 0, -4),
    (9, 2147483648, 1, 6),
    (9, -2147483648, 1, -3),
    (9, 2147483648, 2147483648, 2147483653),
    (9, -2147483648, 2147483648, 2147483644),
    (9, 2147483648, 4294967296, 4294967301),
    (9, -2147483648, 4294967296, 4294967292),
    (11, 2147483648, -4294967296, -4294967290),
    (11, -2147483648, -4294967296, -4294967301),
    (11, 2147483648, -2147483648, -2147483642),
    (11, -2147483648, -2147483648, -2147483653),
    (11, 2147483648, -1, 5),
    (11, -2147483648, -1, -6),
    (11, 2147483648, 0, 6),
    (11, -2147483648, 0, -5),
    (11, 2147483648, 1, 7),
    (11, -2147483648, 1, -4),
    (11, 2147483648, 2147483648, 2147483654),
    (11, -2147483648, 2147483648, 2147483643),
    (11, 2147483648, 4294967296, 4294967302),
    (11, -2147483648, 4294967296, 4294967291),
    (13, 2147483648, -4294967296, -4294967289),
    (13, -2147483648, -4294967296, -4294967302),
    (13, 2147483648, -2147483648, -2147483641),
    (13, -2147483648, -2147483648, -2147483654),
    (13, 2147483648, -1, 6),
    (13, -2147483648, -1, -7),
    (13, 2147483648, 0, 7),
    (13, -2147483648, 0, -6),
    (13, 2147483648, 1, 8),
    (13, -2147483648, 1, -5),
    (13, 2147483648, 2147483648, 2147483655),
    (13, -2147483648, 2147483648, 2147483642),
    (13, 2147483648, 4294967296, 4294967303),
    (13, -2147483648, 4294967296, 4294967290),
    (15, 2147483648, -4294967296, -4294967288),
    (15, -2147483648, -4294967296, -4294967303),
    (15, 2147483648, -2147483648, -2147483640),
    (15, -2147483648, -2147483648, -2147483655),
    (15, 2147483648, -1, 7),
    (15, -2147483648, -1, -8),
    (15, 2147483648, 0, 8),
    (15, -2147483648, 0, -7),
    (15, 2147483648, 1, 9),
    (15, -2147483648, 1, -6),
    (15, 2147483648, 2147483648, 2147483656),
    (15, -2147483648, 2147483648, 2147483641),
    (15, 2147483648, 4294967296, 4294967304),
    (15, -2147483648, 4294967296, 4294967289),
    (17, 2147483648, -4294967296, -4294967287),
    (17, -2147483648, -4294967296, -4294967304),
    (17, 2147483648, -2147483648, -2147483639),
    (17, -2147483648, -2147483648, -2147483656),
    (17, 2147483648, -1, 8),
    (17, -2147483648, -1, -9),
    (17, 2147483648, 0, 9),
    (17, -2147483648, 0, -8),
    (17, 2147483648, 1, 10),
    (17, -2147483648, 1, -7),
    (17, 2147483648, 2147483648, 2147483657),
    (17, -2147483648, 2147483648, 2147483640),
    (17, 2147483648, 4294967296, 4294967305),
    (17, -2147483648, 4294967296, 4294967288),
    (19, 2147483648, -4294967296, -4294967286),
    (19, -2147483648, -4294967296, -4294967305),
    (19, 2147483648, -2147483648, -2147483638),
    (19, -2147483648, -2147483648, -2147483657),
    (19, 2147483648, -1, 9),
    (19, -2147483648, -1, -10),
    (19, 2147483648, 0, 10),
    (19, -2147483648, 0, -9),
    (19, 2147483648, 1, 11),
    (19, -2147483648, 1, -8),
    (19, 2147483648, 2147483648, 2147483658),
    (19, -2147483648, 2147483648, 2147483639),
    (19, 2147483648, 4294967296, 4294967306),
    (19, -2147483648, 4294967296, 4294967287),
    (21, 2147483648, -4294967296, -4294967285),
    (21, -2147483648, -4294967296, -4294967306),
    (21, 2147483648, -2147483648, -2147483637),
    (21, -2147483648, -2147483648, -2147483658),
    (21, 2147483648, -1, 10),
    (21, -2147483648, -1, -11),
    (21, 2147483648, 0, 11),
    (21, -2147483648, 0, -10),
    (21, 2147483648, 1, 12),
    (21, -2147483648, 1, -9),
    (21, 2147483648, 2147483648, 2147483659),
    (21, -2147483648, 2147483648, 2147483638),
    (21, 2147483648, 4294967296, 4294967307),
    (21, -2147483648, 4294967296, 4294967286),
    (23, 2147483648, -4294967296, -4294967284),
    (23, -2147483648, -4294967296, -4294967307),
    (23, 2147483648, -2147483648, -2147483636),
    (23, -2147483648, -2147483648, -2147483659),
    (23, 2147483648, -1, 11),
    (23, -2147483648, -1, -12),
    (23, 2147483648, 0, 12),
    (23, -2147483648, 0, -11),
    (23, 2147483648, 1, 13),
    (23, -2147483648, 1, -10),
    (23, 2147483648, 2147483648, 2147483660),
    (23, -2147483648, 2147483648, 2147483637),
    (23, 2147483648, 4294967296, 4294967308),
    (23, -2147483648, 4294967296, 4294967285),
    (25, 2147483648, -4294967296, -4294967283),
    (25, -2147483648, -4294967296, -4294967308),
    (25, 2147483648, -2147483648, -2147483635),
    (25, -2147483648, -2147483648, -2147483660),
    (25, 2147483648, -1, 12),
    (25, -2147483648, -1, -13),
    (25, 2147483648, 0, 13),
    (25, -2147483648, 0, -12),
    (25, 2147483648, 1, 14),
    (25, -2147483648, 1, -11),
    (25, 2147483648, 2147483648, 2147483661),
    (25, -2147483648, 2147483648, 2147483636),
    (25, 2147483648, 4294967296, 4294967309),
    (25, -2147483648, 4294967296, 4294967284),
    (27, 2147483648, -4294967296, -4294967282),
    (27, -2147483648, -4294967296, -4294967309),
    (27, 2147483648, -2147483648, -2147483634),
    (27, -2147483648, -2147483648, -2147483661),
    (27, 2147483648, -1, 13),
    (27, -2147483648, -1, -14),
    (27, 2147483648, 0, 14),
    (27, -2147483648, 0, -13),
    (27, 2147483648, 1, 15),
    (27, -2147483648, 1, -12),
    (27, 2147483648, 2147483648, 2147483662),
    (27, -2147483648, 2147483648, 2147483635),
    (27, 2147483648, 4294967296, 4294967310),
    (27, -2147483648, 4294967296, 4294967283),
    (29, 2147483648, -4294967296, -4294967281),
    (29, -2147483648, -4294967296, -4294967310),
    (29, 2147483648, -2147483648, -2147483633),
    (29, -2147483648, -2147483648, -2147483662),
    (29, 2147483648, -1, 14),
    (29, -2147483648, -1, -15),
    (29, 2147483648, 0, 15),
    (29, -2147483648, 0, -14),
    (29, 2147483648, 1, 16),
    (29, -2147483648, 1, -13),
    (29, 2147483648, 2147483648, 2147483663),
    (29, -2147483648, 2147483648, 2147483634),
    (29, 2147483648, 4294967296, 4294967311),
    (29, -2147483648, 4294967296, 4294967282),
    (31, 2147483648, -4294967296, -4294967280),
    (31, -2147483648, -4294967296, -4294967311),
    (31, 2147483648, -2147483648, -2147483632),
    (31, -2147483648, -2147483648, -2147483663),
    (31, 2147483648, -1, 15),
    (31, -2147483648, -1, -16),
    (31, 2147483648, 0, 16),
    (31, -2147483648, 0, -15),
    (31, 2147483648, 1, 17),
    (31, -2147483648, 1, -14),
    (31, 2147483648, 2147483648, 2147483664),
    (31, -2147483648, 2147483648, 2147483633),
    (31, 2147483648, 4294967296, 4294967312),
    (31, -2147483648, 4294967296, 4294967281),
    (33, 2147483648, -4294967296, -4294967279),
    (33, -2147483648, -4294967296, -4294967312),
    (33, 2147483648, -2147483648, -2147483631),
    (33, -2147483648, -2147483648, -2147483664),
    (33, 2147483648, -1, 16),
    (33, -2147483648, -1, -17),
    (33, 2147483648, 0, 17),
    (33, -2147483648, 0, -16),
    (33, 2147483648, 1, 18),
    (33, -2147483648, 1, -15),
    (33, 2147483648, 2147483648, 2147483665),
    (33, -2147483648, 2147483648, 2147483632),
    (33, 2147483648, 4294967296, 4294967313),
    (33, -2147483648, 4294967296, 4294967280),
    (35, 2147483648, -4294967296, -4294967278),
    (35, -2147483648, -4294967296, -4294967313),
    (35, 2147483648, -2147483648, -2147483630),
    (35, -2147483648, -2147483648, -2147483665),
    (35, 2147483648, -1, 17),
    (35, -2147483648, -1, -18),
    (35, 2147483648, 0, 18),
    (35, -2147483648, 0, -17),
    (35, 2147483648, 1, 19),
    (35, -2147483648, 1, -16),
    (35, 2147483648, 2147483648, 2147483666),
    (35, -2147483648, 2147483648, 2147483631),
    (35, 2147483648, 4294967296, 4294967314),
    (35, -2147483648, 4294967296, 4294967279),
    (37, 2147483648, -4294967296, -4294967277),
    (37, -2147483648, -4294967296, -4294967314),
    (37, 2147483648, -2147483648, -2147483629),
    (37, -2147483648, -2147483648, -2147483666),
    (37, 2147483648, -1, 18),
    (37, -2147483648, -1, -19),
    (37, 2147483648, 0, 19),
    (37, -2147483648, 0, -18),
    (37, 2147483648, 1, 20),
    (37, -2147483648, 1, -17),
    (37, 2147483648, 2147483648, 2147483667),
    (37, -2147483648, 2147483648, 2147483630),
    (37, 2147483648, 4294967296, 4294967315),
    (37, -2147483648, 4294967296, 4294967278),
    (39, 2147483648, -4294967296, -4294967276),
    (39, -2147483648, -4294967296, -4294967315),
    (39, 2147483648, -2147483648, -2147483628),
    (39, -2147483648, -2147483648, -2147483667),
    (39, 2147483648, -1, 19),
    (39, -2147483648, -1, -20),
    (39, 2147483648, 0, 20),
    (39, -2147483648, 0, -19),
    (39, 2147483648, 1, 21),
    (39, -2147483648, 1, -18),
    (39, 2147483648, 2147483648, 2147483668),
    (39, -2147483648, 2147483648, 2147483629),
    (39, 2147483648, 4294967296, 4294967316),
    (39, -2147483648, 4294967296, 4294967277),
    (41, 2147483648, -4294967296, -4294967275),
    (41, -2147483648, -4294967296, -4294967316),
    (41, 2147483648, -2147483648, -2147483627),
    (41, -2147483648, -2147483648, -2147483668),
    (41, 2147483648, -1, 20),
    (41, -2147483648, -1, -21),
    (41, 2147483648, 0, 21),
    (41, -2147483648, 0, -20),
    (41, 2147483648, 1, 22),
    (41, -2147483648, 1, -19),
    (41, 2147483648, 2147483648, 2147483669),
    (41, -2147483648, 2147483648, 2147483628),
    (41, 2147483648, 4294967296, 4294967317),
    (41, -2147483648, 4294967296, 4294967276),
    (43, 2147483648, -4294967296, -4294967274),
    (43, -2147483648, -4294967296, -4294967317),
    (43, 2147483648, -2147483648, -2147483626),
    (43, -2147483648, -2147483648, -2147483669),
    (43, 2147483648, -1, 21),
    (43, -2147483648, -1, -22),
    (43, 2147483648, 0, 22),
    (43, -2147483648, 0, -21),
    (43, 2147483648, 1, 23),
    (43, -2147483648, 1, -20),
    (43, 2147483648, 2147483648, 2147483670),
    (43, -2147483648, 2147483648, 2147483627),
    (43, 2147483648, 4294967296, 4294967318),
    (43, -2147483648, 4294967296, 4294967275),
    (45, 2147483648, -4294967296, -4294967273),
    (45, -2147483648, -4294967296, -4294967318),
    (45, 2147483648, -2147483648, -2147483625),
    (45, -2147483648, -2147483648, -2147483670),
    (45, 2147483648, -1, 22),
    (45, -2147483648, -1, -23),
    (45, 2147483648, 0, 23),
    (45, -2147483648, 0, -22),
    (45, 2147483648, 1, 24),
    (45, -2147483648, 1, -21),
    (45, 2147483648, 2147483648, 2147483671),
    (45, -2147483648, 2147483648, 2147483626),
    (45, 2147483648, 4294967296, 4294967319),
    (45, -2147483648, 4294967296, 4294967274),
    (47, 2147483648, -4294967296, -4294967272),
    (47, -2147483648, -4294967296, -4294967319),
    (47, 2147483648, -2147483648, -2147483624),
    (47, -2147483648, -2147483648, -2147483671),
    (47, 2147483648, -1, 23),
    (47, -2147483648, -1, -24),
    (47, 2147483648, 0, 24),
    (47, -2147483648, 0, -23),
    (47, 2147483648, 1, 25),
    (47, -2147483648, 1, -22),
    (47, 2147483648, 2147483648, 2147483672),
    (47, -2147483648, 2147483648, 2147483625),
    (47, 2147483648, 4294967296, 4294967320),
    (47, -2147483648, 4294967296, 4294967273),
    (49, 2147483648, -4294967296, -4294967271),
    (49, -2147483648, -4294967296, -4294967320),
    (49, 2147483648, -2147483648, -2147483623),
    (49, -2147483648, -2147483648, -2147483672),
    (49, 2147483648, -1, 24),
    (49, -2147483648, -1, -25),
    (49, 2147483648, 0, 25),
    (49, -2147483648, 0, -24),
    (49, 2147483648, 1, 26),
    (49, -2147483648, 1, -23),
    (49, 2147483648, 2147483648, 2147483673),
    (49, -2147483648, 2147483648, 2147483624),
    (49, 2147483648, 4294967296, 4294967321),
    (49, -2147483648, 4294967296, 4294967272),
    (51, 2147483648, -4294967296, -4294967270),
    (51, -2147483648, -4294967296, -4294967321),
    (51, 2147483648, -2147483648, -2147483622),
    (51, -2147483648, -2147483648, -2147483673),
    (51, 2147483648, -1, 25),
    (51, -2147483648, -1, -26),
    (51, 2147483648, 0, 26),
    (51, -2147483648, 0, -25),
    (51, 2147483648, 1, 27),
    (51, -2147483648, 1, -24),
    (51, 2147483648, 2147483648, 2147483674),
    (51, -2147483648, 2147483648, 2147483623),
    (51, 2147483648, 4294967296, 4294967322),
    (51, -2147483648, 4294967296, 4294967271),
    (53, 2147483648, -4294967296, -4294967269),
    (53, -2147483648, -4294967296, -4294967322),
    (53, 2147483648, -2147483648, -2147483621),
    (53, -2147483648, -2147483648, -2147483674),
    (53, 2147483648, -1, 26),
    (53, -2147483648, -1, -27),
    (53, 2147483648, 0, 27),
    (53, -2147483648, 0, -26),
    (53, 2147483648, 1, 28),
    (53, -2147483648, 1, -25),
    (53, 2147483648, 2147483648, 2147483675),
    (53, -2147483648, 2147483648, 2147483622),
    (53, 2147483648, 4294967296, 4294967323),
    (53, -2147483648, 4294967296, 4294967270),
    (55, 2147483648, -4294967296, -4294967268),
    (55, -2147483648, -4294967296, -4294967323),
    (55, 2147483648, -2147483648, -2147483620),
    (55, -2147483648, -2147483648, -2147483675),
    (55, 2147483648, -1, 27),
    (55, -2147483648, -1, -28),
    (55, 2147483648, 0, 28),
    (55, -2147483648, 0, -27),
    (55, 2147483648, 1, 29),
    (55, -2147483648, 1, -26),
    (55, 2147483648, 2147483648, 2147483676),
    (55, -2147483648, 2147483648, 2147483621),
    (55, 2147483648, 4294967296, 4294967324),
    (55, -2147483648, 4294967296, 4294967269),
    (57, 2147483648, -4294967296, -4294967267),
    (57, -2147483648, -4294967296, -4294967324),
    (57, 2147483648, -2147483648, -2147483619),
    (57, -2147483648, -2147483648, -2147483676),
    (57, 2147483648, -1, 28),
    (57, -2147483648, -1, -29),
    (57, 2147483648, 0, 29),
    (57, -2147483648, 0, -28),
    (57, 2147483648, 1, 30),
    (57, -2147483648, 1, -27),
    (57, 2147483648, 2147483648, 2147483677),
    (57, -2147483648, 2147483648, 2147483620),
    (57, 2147483648, 4294967296, 4294967325),
    (57, -2147483648, 4294967296, 4294967268),
    (59, 2147483648, -4294967296, -4294967266),
    (59, -2147483648, -4294967296, -4294967325),
    (59, 2147483648, -2147483648, -2147483618),
    (59, -2147483648, -2147483648, -2147483677),
    (59, 2147483648, -1, 29),
    (59, -2147483648, -1, -30),
    (59, 2147483648, 0, 30),
    (59, -2147483648, 0, -29),
    (59, 2147483648, 1, 31),
    (59, -2147483648, 1, -28),
    (59, 2147483648, 2147483648, 2147483678),
    (59, -2147483648, 2147483648, 2147483619),
    (59, 2147483648, 4294967296, 4294967326),
    (59, -2147483648, 4294967296, 4294967267),
    (61, 2147483648, -4294967296, -4294967265),
    (61, -2147483648, -4294967296, -4294967326),
    (61, 2147483648, -2147483648, -2147483617),
    (61, -2147483648, -2147483648, -2147483678),
    (61, 2147483648, -1, 30),
    (61, -2147483648, -1, -31),
    (61, 2147483648, 0, 31),
    (61, -2147483648, 0, -30),
    (61, 2147483648, 1, 32),
    (61, -2147483648, 1, -29),
    (61, 2147483648, 2147483648, 2147483679),
    (61, -2147483648, 2147483648, 2147483618),
    (61, 2147483648, 4294967296, 4294967327),
    (61, -2147483648, 4294967296, 4294967266),
    (63, 2147483648, -4294967296, -4294967264),
    (63, -2147483648, -4294967296, -4294967327),
    (63, 2147483648, -2147483648, -2147483616),
    (63, -2147483648, -2147483648, -2147483679),
    (63, 2147483648, -1, 31),
    (63, -2147483648, -1, -32),
    (63, 2147483648, 0, 32),
    (63, -2147483648, 0, -31),
    (63, 2147483648, 1, 33),
    (63, -2147483648, 1, -30),
    (63, 2147483648, 2147483648, 2147483680),
    (63, -2147483648, 2147483648, 2147483617),
    (63, 2147483648, 4294967296, 4294967328),
    (63, -2147483648, 4294967296, 4294967265),
    (65, 2147483648, -4294967296, -4294967263),
    (65, -2147483648, -4294967296, -4294967328),
    (65, 2147483648, -2147483648, -2147483615),
    (65, -2147483648, -2147483648, -2147483680),
    (65, 2147483648, -1, 32),
    (65, -2147483648, -1, -33),
    (65, 2147483648, 0, 33),
    (65, -2147483648, 0, -32),
    (65, 2147483648, 1, 34),
    (65, -2147483648, 1, -31),
    (65, 2147483648, 2147483648, 2147483681),
    (65, -2147483648, 2147483648, 2147483616),
    (65, 2147483648, 4294967296, 4294967329),
    (65, -2147483648, 4294967296, 4294967264),
    (67, 2147483648, -4294967296, -4294967262),
    (67, -2147483648, -4294967296, -4294967329),
    (67, 2147483648, -2147483648, -2147483614),
    (67, -2147483648, -2147483648, -2147483681),
    (67, 2147483648, -1, 33),
    (67, -2147483648, -1, -34),
    (67, 2147483648, 0, 34),
    (67, -2147483648, 0, -33),
    (67, 2147483648, 1, 35),
    (67, -2147483648, 1, -32),
    (67, 2147483648, 2147483648, 2147483682),
    (67, -2147483648, 2147483648, 2147483615),
    (67, 2147483648, 4294967296, 4294967330),
    (67, -2147483648, 4294967296, 4294967263),
    (69, 2147483648, -4294967296, -4294967261),
    (69, -2147483648, -4294967296, -4294967330),
    (69, 2147483648, -2147483648, -2147483613),
    (69, -2147483648, -2147483648, -2147483682),
    (69, 2147483648, -1, 34),
    (69, -2147483648, -1, -35),
    (69, 2147483648, 0, 35),
    (69, -2147483648, 0, -34),
    (69, 2147483648, 1, 36),
    (69, -2147483648, 1, -33),
    (69, 2147483648, 2147483648, 2147483683),
    (69, -2147483648, 2147483648, 2147483614),
    (69, 2147483648, 4294967296, 4294967331),
    (69, -2147483648, 4294967296, 4294967262),
    (71, 2147483648, -4294967296, -4294967260),
    (71, -2147483648, -4294967296, -4294967331),
    (71, 2147483648, -2147483648, -2147483612),
    (71, -2147483648, -2147483648, -2147483683),
    (71, 2147483648, -1, 35),
    (71, -2147483648, -1, -36),
    (71, 2147483648, 0, 36),
    (71, -2147483648, 0, -35),
    (71, 2147483648, 1, 37),
    (71, -2147483648, 1, -34),
    (71, 2147483648, 2147483648, 2147483684),
    (71, -2147483648, 2147483648, 2147483613),
    (71, 2147483648, 4294967296, 4294967332),
    (71, -2147483648, 4294967296, 4294967261),
    (73, 2147483648, -4294967296, -4294967259),
    (73, -2147483648, -4294967296, -4294967332),
    (73, 2147483648, -2147483648, -2147483611),
    (73, -2147483648, -2147483648, -2147483684),
    (73, 2147483648, -1, 36),
    (73, -2147483648, -1, -37),
    (73, 2147483648, 0, 37),
    (73, -2147483648, 0, -36),
    (73, 2147483648, 1, 38),
    (73, -2147483648, 1, -35),
    (73, 2147483648, 2147483648, 2147483685),
    (73, -2147483648, 2147483648, 2147483612),
    (73, 2147483648, 4294967296, 4294967333),
    (73, -2147483648, 4294967296, 4294967260),
    (75, 2147483648, -4294967296, -4294967258),
    (75, -2147483648, -4294967296, -4294967333),
    (75, 2147483648, -2147483648, -2147483610),
    (75, -2147483648, -2147483648, -2147483685),
    (75, 2147483648, -1, 37),
    (75, -2147483648, -1, -38),
    (75, 2147483648, 0, 38),
    (75, -2147483648, 0, -37),
    (75, 2147483648, 1, 39),
    (75, -2147483648, 1, -36),
    (75, 2147483648, 2147483648, 2147483686),
    (75, -2147483648, 2147483648, 2147483611),
    (75, 2147483648, 4294967296, 4294967334),
    (75, -2147483648, 4294967296, 4294967259),
    (77, 2147483648, -4294967296, -4294967257),
    (77, -2147483648, -4294967296, -4294967334),
    (77, 2147483648, -2147483648, -2147483609),
    (77, -2147483648, -2147483648, -2147483686),
    (77, 2147483648, -1, 38),
    (77, -2147483648, -1, -39),
    (77, 2147483648, 0, 39),
    (77, -2147483648, 0, -38),
    (77, 2147483648, 1, 40),
    (77, -2147483648, 1, -37),
    (77, 2147483648, 2147483648, 2147483687),
    (77, -2147483648, 2147483648, 2147483610),
    (77, 2147483648, 4294967296, 4294967335),
    (77, -2147483648, 4294967296, 4294967258),
    (79, 2147483648, -4294967296, -4294967256),
    (79, -2147483648, -4294967296, -4294967335),
    (79, 2147483648, -2147483648, -2147483608),
    (79, -2147483648, -2147483648, -2147483687),
    (79, 2147483648, -1, 39),
    (79, -2147483648, -1, -40),
    (79, 2147483648, 0, 40),
    (79, -2147483648, 0, -39),
    (79, 2147483648, 1, 41),
    (79, -2147483648, 1, -38),
    (79, 2147483648, 2147483648, 2147483688),
    (79, -2147483648, 2147483648, 2147483609),
    (79, 2147483648, 4294967296, 4294967336),
    (79, -2147483648, 4294967296, 4294967257),
    (81, 2147483648, -4294967296, -4294967255),
    (81, -2147483648, -4294967296, -4294967336),
    (81, 2147483648, -2147483648, -2147483607),
    (81, -2147483648, -2147483648, -2147483688),
    (81, 2147483648, -1, 40),
    (81, -2147483648, -1, -41),
    (81, 2147483648, 0, 41),
    (81, -2147483648, 0, -40),
    (81, 2147483648, 1, 42),
    (81, -2147483648, 1, -39),
    (81, 2147483648, 2147483648, 2147483689),
    (81, -2147483648, 2147483648, 2147483608),
    (81, 2147483648, 4294967296, 4294967337),
    (81, -2147483648, 4294967296, 4294967256),
    (83, 2147483648, -4294967296, -4294967254),
    (83, -2147483648, -4294967296, -4294967337),
    (83, 2147483648, -2147483648, -2147483606),
    (83, -2147483648, -2147483648, -2147483689),
    (83, 2147483648, -1, 41),
    (83, -2147483648, -1, -42),
    (83, 2147483648, 0, 42),
    (83, -2147483648, 0, -41),
    (83, 2147483648, 1, 43),
    (83, -2147483648, 1, -40),
    (83, 2147483648, 2147483648, 2147483690),
    (83, -2147483648, 2147483648, 2147483607),
    (83, 2147483648, 4294967296, 4294967338),
    (83, -2147483648, 4294967296, 4294967255),
    (85, 2147483648, -4294967296, -4294967253),
    (85, -2147483648, -4294967296, -4294967338),
    (85, 2147483648, -2147483648, -2147483605),
    (85, -2147483648, -2147483648, -2147483690),
    (85, 2147483648, -1, 42),
    (85, -2147483648, -1, -43),
    (85, 2147483648, 0, 43),
    (85, -2147483648, 0, -42),
    (85, 2147483648, 1, 44),
    (85, -2147483648, 1, -41),
    (85, 2147483648, 2147483648, 2147483691),
    (85, -2147483648, 2147483648, 2147483606),
    (85, 2147483648, 4294967296, 4294967339),
    (85, -2147483648, 4294967296, 4294967254),
    (87, 2147483648, -4294967296, -4294967252),
    (87, -2147483648, -4294967296, -4294967339),
    (87, 2147483648, -2147483648, -2147483604),
    (87, -2147483648, -2147483648, -2147483691),
    (87, 2147483648, -1, 43),
    (87, -2147483648, -1, -44),
    (87, 2147483648, 0, 44),
    (87, -2147483648, 0, -43),
    (87, 2147483648, 1, 45),
    (87, -2147483648, 1, -42),
    (87, 2147483648, 2147483648, 2147483692),
    (87, -2147483648, 2147483648, 2147483605),
    (87, 2147483648, 4294967296, 4294967340),
    (87, -2147483648, 4294967296, 4294967253),
    (89, 2147483648, -4294967296, -4294967251),
    (89, -2147483648, -4294967296, -4294967340),
    (89, 2147483648, -2147483648, -2147483603),
    (89, -2147483648, -2147483648, -2147483692),
    (89, 2147483648, -1, 44),
    (89, -2147483648, -1, -45),
    (89, 2147483648, 0, 45),
    (89, -2147483648, 0, -44),
    (89, 2147483648, 1, 46),
    (89, -2147483648, 1, -43),
    (89, 2147483648, 2147483648, 2147483693),
    (89, -2147483648, 2147483648, 2147483604),
    (89, 2147483648, 4294967296, 4294967341),
    (89, -2147483648, 4294967296, 4294967252),
    (91, 2147483648, -4294967296, -4294967250),
    (91, -2147483648, -4294967296, -4294967341),
    (91, 2147483648, -2147483648, -2147483602),
    (91, -2147483648, -2147483648, -2147483693),
    (91, 2147483648, -1, 45),
    (91, -2147483648, -1, -46),
    (91, 2147483648, 0, 46),
    (91, -2147483648, 0, -45),
    (91, 2147483648, 1, 47),
    (91, -2147483648, 1, -44),
    (91, 2147483648, 2147483648, 2147483694),
    (91, -2147483648, 2147483648, 2147483603),
    (91, 2147483648, 4294967296, 4294967342),
    (91, -2147483648, 4294967296, 4294967251),
    (93, 2147483648, -4294967296, -4294967249),
    (93, -2147483648, -4294967296, -4294967342),
    (93, 2147483648, -2147483648, -2147483601),
    (93, -2147483648, -2147483648, -2147483694),
    (93, 2147483648, -1, 46),
    (93, -2147483648, -1, -47),
    (93, 2147483648, 0, 47),
    (93, -2147483648, 0, -46),
    (93, 2147483648, 1, 48),
    (93, -2147483648, 1, -45),
    (93, 2147483648, 2147483648, 2147483695),
    (93, -2147483648, 2147483648, 2147483602),
    (93, 2147483648, 4294967296, 4294967343),
    (93, -2147483648, 4294967296, 4294967250),
    (95, 2147483648, -4294967296, -4294967248),
    (95, -2147483648, -4294967296, -4294967343),
    (95, 2147483648, -2147483648, -2147483600),
    (95, -2147483648, -2147483648, -2147483695),
    (95, 2147483648, -1, 47),
    (95, -2147483648, -1, -48),
    (95, 2147483648, 0, 48),
    (95, -2147483648, 0, -47),
    (95, 2147483648, 1, 49),
    (95, -2147483648, 1, -46),
    (95, 2147483648, 2147483648, 2147483696),
    (95, -2147483648, 2147483648, 2147483601),
    (95, 2147483648, 4294967296, 4294967344),
    (95, -2147483648, 4294967296, 4294967249),
    (97, 2147483648, -4294967296, -4294967247),
    (97, -2147483648, -4294967296, -4294967344),
    (97, 2147483648, -2147483648, -2147483599),
    (97, -2147483648, -2147483648, -2147483696),
    (97, 2147483648, -1, 48),
    (97, -2147483648, -1, -49),
    (97, 2147483648, 0, 49),
    (97, -2147483648, 0, -48),
    (97, 2147483648, 1, 50),
    (97, -2147483648, 1, -47),
    (97, 2147483648, 2147483648, 2147483697),
    (97, -2147483648, 2147483648, 2147483600),
    (97, 2147483648, 4294967296, 4294967345),
    (97, -2147483648, 4294967296, 4294967248),
    (99, 2147483648, -4294967296, -4294967246),
    (99, -2147483648, -4294967296, -4294967345),
    (99, 2147483648, -2147483648, -2147483598),
    (99, -2147483648, -2147483648, -2147483697),
    (99, 2147483648, -1, 49),
    (99, -2147483648, -1, -50),
    (99, 2147483648, 0, 50),
    (99, -2147483648, 0, -49),
    (99, 2147483648, 1, 51),
    (99, -2147483648, 1, -48),
    (99, 2147483648, 2147483648, 2147483698),
    (99, -2147483648, 2147483648, 2147483599),
    (99, 2147483648, 4294967296, 4294967346),
    (99, -2147483648, 4294967296, 4294967247),
    (101, 2147483648, -4294967296, -4294967245),
    (101, -2147483648, -4294967296, -4294967346),
    (101, 2147483648, -2147483648, -2147483597),
    (101, -2147483648, -2147483648, -2147483698),
    (101, 2147483648, -1, 50),
    (101, -2147483648, -1, -51),
    (101, 2147483648, 0, 51),
    (101, -2147483648, 0, -50),
    (101, 2147483648, 1, 52),
    (101, -2147483648, 1, -49),
    (101, 2147483648, 2147483648, 2147483699),
    (101, -2147483648, 2147483648, 2147483598),
    (101, 2147483648, 4294967296, 4294967347),
    (101, -2147483648, 4294967296, 4294967246),
    (2566783401175252663, 4529549462264483100, 2537702146526603273, 9223372036854775807),
    (471425687026356926, 5460257289651339899, 5786699822488039040, 9223372036854775807),
    (6046960751003492365, 7379320502494872162, 2980599727341843135, 9223372036854775807),
    (7105349157117055076, 7955680437181533329, 5553894877066312326, 9223372036854775807),
    (8137128873685344131, 2746868720024355528, 2973219377480449429, 9223372036854775807),
    (8544937189002791722, 3556167999173679303, 1477988117509363116, 9223372036854775807),
    (7248239030975120153, 1195820826501940302, 1955311613089754763, 9223372036854775807),
    (5586305821831682320, 4323587195969924381, 367386051491296754, 9223372036854775807),
    (472634152161964239, 3013935721734020340, 3319099614079306657, 9223372036854775807),
    (8964389667169480726, 4139069757616238483, 1772074257739854168, 9223372036854775807),
    (5396691364027625125, 2237748337962304186, 5055365263172172503, 9223372036854775807),
    (1166948129674012220, 9158753476892485161, 38759301603605982, 9223372036854775807),
    (2230118211242255003, 1950975789635177376, 2309339523815719469, 9223372036854775807),
    (5374832381653594498, 1605815899286370015, 7209611209783505284, 9223372036854775807),
    (6553802889392558769, 3122658605971713446, 4009074045703702435, 9223372036854775807),
    (7453358583573669864, 8531732229959149493, 7462501528415421002, 9223372036854775807),
    (8782677955953943783, 5454875413155118796, 3585899210990637369, 9223372036854775807),
    (877024746205904750, 4334906648446131883, 6269646381295978032, 9223372036854775807),
    (4405184444392333117, 7210943846116717842, 4023525880252187887, 9223372036854775807),
    (6969331749654089236, 502896344533508545, 4190575467828163382, 9223372036854775807),
    (1381848194131830707, 3202919161894807160, 6924019386572810437, 9223372036854775807),
    (298103675968113114, 7095877835974219511, 7523682524608028508, 9223372036854775807),
    (5127743918185382985, 7768823750779291902, 8382205308622480059, 9223372036854775807),
    (8861450023992821952, 7559015901560751181, 8112384400332734626, 9223372036854775807),
    (5573468170737408767, 4337327537164300964, 2922105119038142673, 9223372036854775807),
    (905044085273084102, 1839592779341942723, 5947666992732433672, 9223372036854775807),
    (7834243942402765269, 4950397801621510506, 2022002609632514311, 9223372036854775807),
    (5643443922580948972, 8233032192017235801, 5510701704920537742, 9223372036854775807),
    (650146952845635275, 4824608251993805648, 2316859318298734941, 9223372036854775807),
    (473583107344602162, 9213789579160959247, 8087670263834648372, 9223372036854775807),
    (7295124969334380513, 2906009646913214038, 8584713844572045267, 9223372036854775807),
    (6360064560719051672, 7512069180900410085, 9005380557840183546, 9223372036854775807),
    (2640685387228140311, 2872385324998998140, 5913068114320573033, 9223372036854775807),
    (4393597333247194142, 2059203155465208539, 4830548501420615136, 9223372036854775807),
    (2753730059472496237, 5887197516451606466, 3091536716554264351, 9223372036854775807),
    (4211215165566718916, 4074313697453014769, 4922109021890933734, 9223372036854775807),
    (6246492040002303971, 8221583604957286952, 2141407560950225909, 9223372036854775807),
    (124755025723658378, 5575762317939531047, 6947819203730157836, 9223372036854775807),
    (3852137824359533945, 4374696622833325486, 3239444997354036971, 9223372036854775807),
    (8804120808398979184, 406640158626554749, 7503019347408573266, 9223372036854775807),
    (7490187049432304943, 1693018504016269396, 1124373538798710273, 9223372036854775807),
    (6374390482385410422, 2004708528433231859, 5000372725749608632, 9223372036854775807),
    (7090762590524210437, 6248688660027586586, 8394907552127659831, 9223372036854775807),
    (101092539280470428, 8902746584864104585, 5403768374530916158, 9223372036854775807),
    (8838484662875652859, 3017800821245567744, 711760763026876557, 9223372036854775807),
    (5956990347800428258, 3146433352738145087, 8097707336688243940, 9223372036854775807),
    (4453490497616782609, 4606611510360065798, 3150306326896132099, 9223372036854775807),
    (3967322318676776776, 8463706830900897301, 5526982769691584426, 9223372036854775807),
    (4341017067153967431, 8074133357893007916, 4611848467366919065, 9223372036854775807),
    (2149004806556627150, 3649492116571729675, 4963860529556475280, 9223372036854775807),
    (2354488415539262877, 3414737814410179186, 8039156331415011663, 9223372036854775807),
    (329805786013540724, 669621170335867937, 1016388557738376342, 9223372036854775807),
    (228048431866040339, 1954887389215802840, 8383346843102254885, 9223372036854775807),
    (230975706077437754, 286769559350487895, 4910302265872632508, 9223372036854775807),
    (7353932083089120937, 9174558518718507614, 537349091675284251, 9223372036854775807),
    (7006924057062555680, 8733031561600895661, 5919349234999471618, 9223372036854775807),
    (8938272981221623647, 1917774213120112132, 8765531431989177137, 9223372036854775807),
    (6336090616529795622, 3946381409965123619, 8401120953155402856, 9223372036854775807),
    (1410632698894569525, 405103313668660938, 733608001883690343, 9223372036854775807),
    (3887848410283467596, 571179083032480185, 4104267441470548974, 9223372036854775807),
    (5386433492868947755, 4896145340736518832, 3299297895925147581, 9223372036854775807),
    (5979595318663885202, 1143466988648027503, 1030077706750907028, 9223372036854775807),
    (1007121521193630273, 7110024057938542518, 7435557348337862707, 9223372036854775807),
    (7407386799985605368, 5357852426414281029, 1120278623195014746, 9223372036854775807),
    (5673307180769298295, 8640698854429131740, 6014693975042276553, 9223372036854775807),
    (7779999167706215806, 987690049333650235, 6256686992738434368, 9223372036854775807),
    (5521714258195516621, 1595150883789618466, 6577471981305244543, 9223372036854775807),
    (8228029566315067172, 786674819850785105, 7609102006846541126, 9223372036854775807),
    (3482318507954024515, 8945759815702495624, 3370733801514900053, 9223372036854775807),
    (7512531222774019562, 1036067038177198471, 3932282137807072364, 9223372036854775807),
    (8079955117149059033, 4499679952892806926, 6035078039303565131, 9223372036854775807),
    (2531797131540678608, 3062921359214475741, 414439967304470706, 9223372036854775807),
    (1008022225314171279, 2881489771771667380, 3174443208468410465, 9223372036854775807),
    (8943389208417051350, 2847764207747719251, 8616772626634592280, 9223372036854775807),
    (6883505910843124581, 4137338186929917306, 81720263330661271, 9223372036854775807),
    (8039193422572608764, 3262981948366158569, 6677645520873939102, 9223372036854775807),
    (8669286549460665179, 5021436073498925664, 1306396754736197357, 9223372036854775807),
    (8170054544720325698, 1189367687911878559, 1265422379099904068, 9223372036854775807),
    (3422136163866728305, 6197006418121195622, 1873696893855488099, 9223372036854775807),
    (635154012358796968, 501757225805612149, 5274988976981159178, 9223372036854775807),
    (7398423618287553959, 6228676581225534860, 7725800244279657977, 9223372036854775807),
    (8535567525297979950, 956859606480002923, 4279471948331939056, 9223372036854775807),
    (1839748623378426877, 6022080596601606098, 7663610708589305263, 9223372036854775807),
    (5369469397874414804, 7880544355060926081, 255615709444498934, 9223372036854775807),
    (7631667905709054067, 7865650699829478712, 4808536429825631621, 9223372036854775807),
    (1454464516383642778, 6685646695946444727, 1459914506786199068, 9223372036854775807),
    (8370605774239848713, 1751555677328649150, 3256167837675045755, 9223372036854775807),
    (6856031116352919424, 3328680386599678221, 1864947402676484962, 9223372036854775807),
    (5752187590076257215, 4063489367894514020, 8663947650613411217, 9223372036854775807),
    (2558971219075748742, 2689162964937318531, 5262112188054481864, 9223372036854775807),
    (728609379381972629, 7448016777137652778, 9015732342929734087, 9223372036854775807),
    (6134573040959069868, 5609138867897152537, 607888598910164302, 9223372036854775807),
    (72760616128491403, 8953267225576358416, 4589807610170310173, 9223372036854775807),
    (8636970341934427890, 6564415081571094991, 3283166584437876212, 9223372036854775807),
    (2193926076003220641, 2949576516387293462, 4602598421995876499, 9223372036854775807),
    (6362373710917261912, 895842349757382565, 5692895644128541626, 9223372036854775807),
    (5811476503945173975, 5536346003889712956, 8008586228482266921, 9223372036854775807),
    (2857785824887379678, 1065068480670655387, 8252990349289387168, 9223372036854775807),
    (6324820048582136621, 5306719110961736322, 980004334558123999, 9223372036854775807),
    (6424456711759428228, 1123781468051391409, 2230548508451194534, 9223372036854775807),
    (3798909229178554531, 8489685538865156328, 8073759642601994421, 9223372036854775807),
    (8280707113424714570, 5205476373505426919, 2439263885869008844, 9223372036854775807),
    (4088281470377935417, 4502071093576128622, 5426392049123745707, 9223372036854775807),
    (1412699166993133360, 7338970546754613309, 1647645858460069394, 9223372036854775807),
    (6897090682573088239, 5504028593063581460, 7240240876215751361, 9223372036854775807),
    (2376002657251085366, 4869280290228824243, 7820471766774992760, 9223372036854775807),
    (6444642859244157381, 5548130136258380506, 1945431721226598391, 9223372036854775807),
    (316072015921260636, 1330260097881699657, 1631682775234781694, 9223372036854775807),
    (6796996745404130235, 1925255136767144384, 803654907770656077, 9223372036854775807),
    (7121006276292491682, 6771992107793218559, 8920108938151410596, 9223372036854775807),
    (5974473862788295121, 8755292129962908102, 8709781706009317571, 9223372036854775807),
    (483418943285007880, 3545201737537880789, 792599718781751914, 9223372036854775807),
    (3180124137435230727, 2074422660996075756, 2483897243519742041, 9223372036854775807),
    (5311175607993955214, 985359130278342603, 7698242322914032720, 9223372036854775807),
    (5459294808066556509, 2514553203677990194, 2021234516671453711, 9223372036854775807),
    (5844584578976950324, 8215529944888002785, 3048955820064141142, 9223372036854775807),
    (4473725278804869331, 7064775267931579544, 4519058511644972005, 9223372036854775807),
    (6962858668573829626, 7722170340770755607, 8303336399811608956, 9223372036854775807),
    (3913436322513990505, 4983026998418558238, 6416687483893679067, 9223372036854775807),
    (1777199795086167776, 3453292544848426861, 8093573105831045314, 9223372036854775807),
    (2226773356999868447, 2338095934322449604, 2206089500641636337, 9223372036854775807),
    (34718993603366118, 5505748916770060515, 3556381852442377000, 9223372036854775807),
    (6666186683992370421, 1375354433391446410, 179564136935341607, 9223372036854775807),
    (8677112915733838348, 2964068849791188601, 3231312841743740590, 9223372036854775807),
    (8444885061459779563, 3497049387533134192, 1744766635475088509, 9223372036854775807),
    (6241454770853399634, 5244696603393912367, 2431565790227044692, 9223372036854775807),
    (5378847999354691329, 5130070830257091190, 658537847607769331, 9223372036854775807),
    (5106353881024928184, 5360988316886846981, 1978313221057507610, 9223372036854775807),
    (1829420832719343671, 7875005805439580828, 6159091665718546825, 9223372036854775807),
    (8979877323980838974, 746601158656230395, 2455262505040333824, 9223372036854775807),
    (5634387932320479629, 8937491520151500770, 5375554105468757055, 9223372036854775807),
    (7890841315573571044, 5576810545963882001, 3181599581117865990, 9223372036854775807),
    (1168889202341183747, 294815698961039432, 8112251079520286485, 9223372036854775807),
    (7013290478679826602, 8050845855063386695, 994963256840094508, 9223372036854775807),
    (8360339210589023385, 1301111617187056078, 6849091131860168715, 9223372036854775807),
    (5034890386518488720, 3626931013390730909, 5585151334862728050, 9223372036854775807),
    (2848379580591710799, 7636005333407738484, 2718763645233632545, 9223372036854775807),
    (8696102363616777622, 9115759032880664851, 2200518017323658968, 9223372036854775807),
    (5052472697828010021, 4848600741359736890, 3079345060153887831, 9223372036854775807),
    (1807294464140481468, 3177145828581871529, 2265368332897092446, 9223372036854775807),
    (7870997358185587739, 812973186124982560, 5701490736148945837, 9223372036854775807),
    (6040172040324884226, 8127662657007151199, 1438781174580985604, 9223372036854775807),
    (755479378281045041, 7109152011646784294, 7671083340657387811, 9223372036854775807),
    (756098883301336424, 8948765218658525493, 7413536422449780682, 9223372036854775807),
    (5424429061831013991, 1662859508450405452, 971003226992786105, 9223372036854775807),
    (8159037993158837486, 4989892496764330027, 490034744272397232, 9223372036854775807),
    (1180733994673371325, 7179911470432725650, 622408780521109103, 9223372036854775807),
    (2082176550691527572, 2325111223883983681, 7536200659929209014, 9223372036854775807),
    (7430473348146366771, 5718320569949316088, 1063339999286633029, 9223372036854775807),
    (2160525957877030746, 8598172847153522807, 1330757750811905244, 9223372036854775807),
    (3358142087332179401, 7447206142014885502, 1644942308507051067, 9223372036854775807),
    (6016812394981336640, 7275244294002482637, 8529907545394853410, 9223372036854775807),
    (8406899668154338431, 8454107087964569636, 3977649269570208337, 9223372036854775807),
    (7796879264028157510, 7659650962001686851, 797855452325866120, 9223372036854775807),
    (7663070991026056021, 1398309425739411178, 89892011747369607, 9223372036854775807),
    (7144954543699752300, 4394204789977573593, 847628418767429646, 9223372036854775807),
    (4446989714089193547, 296569198610657488, 2887095106601781981, 9223372036854775807),
    (2728959722522790322, 1216632639747844751, 710628909840739508, 9223372036854775807),
    (1016236832619061601, 1094788269623753686, 8939407403917844819, 9223372036854775807),
    (8957491339955697944, 8488220399406054501, 7272016395845731962, 9223372036854775807),
    (7560096305667695767, 2031553805037348348, 8145850872955333609, 9223372036854775807),
    (5184754628512528798, 4939997891136603227, 4218666467392602976, 9223372036854775807),
    (6244643185359831021, 73714637181347138, 5604697064952909983, 9223372036854775807),
    (3897615648793289028, 4887262217138079857, 3864286245019720038, 9223372036854775807),
    (3652988564025907555, 954618252513054632, 9075423428538586485, 9223372036854775807),
    (6111173518629430794, 8321638522325479079, 3886869167656001164, 9223372036854775807),
    (697849119487375097, 7137099732492049198, 8490020795646025835, 9223372036854775807),
    (7395141623396490736, 5510385667575266557, 4295170507490232530, 9223372036854775807),
    (945301308780674735, 4571425733319237076, 6524568286031181697, 9223372036854775807),
    (141520653815742198, 3138618078561556851, 781671996038164024, 9223372036854775807),
    (4636110008531580549, 5859736037476781466, 7496093931309514935, 9223372036854775807),
    (2552699395297419036, 3948516905829911049, 3056188809576252606, 9223372036854775807),
    (5161860475699905659, 2823811758891466880, 807771354775945741, 9223372036854775807),
    (1708401279932609634, 3025994990514959551, 580244788172710500, 9223372036854775807),
    (8933890015869939345, 2197229360137399430, 7937064942579245443, 9223372036854775807),
    (8553255354376672456, 2391584265229393813, 3778109477163613482, 9223372036854775807),
    (18659890521414343, 2880895261129729964, 3271389581707355417, 9223372036854775807),
    (7978039978241832526, 3785480617921294475, 5942869008231377680, 9223372036854775807),
    (7339132775300927261, 5997912737812932594, 4757893968006034127, 9223372036854775807),
    (1711156649741987572, 615461427451899297, 4055656467358343702, 9223372036854775807),
    (8365673108902621587, 3719058163876037464, 8642672055630925989, 9223372036854775807),
    (5947430771690976442, 3290825450534386903, 8674424777294821436, 9223372036854775807),
    (208941470538123305, 6308573074695581662, 7517103464514348187, 9223372036854775807),
    (4988042742609108384, 5825053537704174637, 6931006843659133826, 9223372036854775807),
    (7969356757707307231, 1687073320455701380, 7396320078076671153, 9223372036854775807),
    (3443773884473204646, 7903541563880884643, 3404443774991710696, 9223372036854775807),
    (5539711472057911733, 3654372804129403978, 8402203202966234855, 9223372036854775807),
    (8706111330429112524, 6937952821236282169, 8634769599088636270, 9223372036854775807),
    (954182172916867243, 4736386595535296560, 1100043036192997693, 9223372036854775807),
    (4206622241146038034, 5053676144580888303, 7579071959872823316, 9223372036854775807),
    (181047093299348417, 3704982658566481206, 5172224061926189491, 9223372036854775807),
    (2106817697503279224, 7019215081346157253, 2264022166617635802, 9223372036854775807),
    (5754022147977795831, 4552063454052086108, 2385481835546601033, 9223372036854775807),
    (387702377671752446, 8856442318074094779, 7091074690433735360, 9223372036854775807),
    (8948035563207779917, 5302461458226000546, 3941940716784000255, 9223372036854775807),
    (2732865182843782308, 8780387734588873425, 4065881698052567750, 9223372036854775807),
    (8439732670769811907, 6510642161271914248, 7762242669512872917, 9223372036854775807),
    (2488961740904123242, 5801858209503957767, 7431860280728213996, 9223372036854775807),
    (379710896812777817, 2167507072474696846, 969948264289317067, 9223372036854775807),
    (7887161521176585552, 5065119594036466525, 7713337242897974834, 9223372036854775807),
    (1450619850121411343, 8556320602627551540, 721764568087034337, 9223372036854775807),
    (1641678270505814102, 724060574591402451, 2331750705362111896, 9223372036854775807),
    (983825314120017125, 8351074470859989754, 9150967453715600663, 9223372036854775807),
    (4322964270621575804, 4592705605615035497, 2110155283519055390, 9223372036854775807),
    (45805129508914395, 3558730230503012320, 1983364891058079853, 9223372036854775807),
    (8752877378286182850, 942999472974897439, 9163153964845671876, 9223372036854775807),
    (167010691172229361, 7822234775231014374, 6255417929899702755, 9223372036854775807),
    (6155231557957379112, 4450822767366749685, 7302613757831709322, 9223372036854775807),
    (7140017366256656167, 4738650018802090764, 6874323233948151673, 9223372036854775807),
    (3182545865793963950, 5727110258320744683, 8954966198539965040, 9223372036854775807),
    (8710048288085394813, 8565763338143843666, 2574581815417179951, 9223372036854775807),
    (6559509742525194836, 3985852035547041793, 6749855690534407030, 9223372036854775807),
    (6479603878394460659, 8354898070169174712, 1780743609169190661, 9223372036854775807),
    (7773825542536702490, 743434463938539831, 4451851106108162972, 9223372036854775807),
    (5945932472311382665, 8061549853283283262, 5665242419898746107, 9223372036854775807),
    (4159006156978009344, 1896556865415563917, 6306100105205854434, 9223372036854775807),
    (4577630829464339775, 1227218184854152932, 4540129502904846097, 9223372036854775807),
    (4969854679424628998, 2368408431039398403, 5328798420496984392, 9223372036854775807),
    (6923519937089554453, 656558837310577066, 7256907236157328199, 9223372036854775807),
    (342427910419369004, 1742277737920175513, 34099273687687886, 9223372036854775807),
    (8942792771371708683, 5594157289732415376, 6735776959332849565, 9223372036854775807),
    (6452113867020051570, 8580710328742921039, 5264137571907580788, 9223372036854775807),
    (1801514213762385441, 8902221288272277142, 8851545813883834899, 9223372036854775807),
    (2384925427145086936, 5414105150095833381, 913836704239784250, 9223372036854775807),
    (7017825635489017175, 754663798545374396, 1619506616097374377, 9223372036854775807),
    (3152229685787090014, 6120856172153677083, 6639355619276558880, 9223372036854775807),
    (5836091287068355757, 5831290942715830274, 5322764872341326175, 9223372036854775807),
    (1416069664830703620, 5825103353615600945, 8905229839649336358, 9223372036854775807),
    (4479285232321997347, 4809147236340108904, 4383137400191513141, 9223372036854775807),
    (7596261978630148298, 6160275023939180391, 8474952011411289420, 9223372036854775807),
    (9156033225679875001, 8008706034380463598, 7322898590083080491, 9223372036854775807),
    (6403133006275972272, 2423149753550244285, 6590745916716983186, 9223372036854775807),
    (3095010304117872495, 2160222814975812756, 2579887219076766785, 9223372036854775807),
    (6052744649371136438, 5638810512689580595, 4424208500662439160, 9223372036854775807),
    (8198119232706704197, 3309138241345689690, 7562406240535972215, 9223372036854775807),
    (5762456026010097116, 3391578428064308937, 876637670575466366, 9223372036854775807),
    (4612512788847617339, 8228944379979239232, 2108295615656832717, 9223372036854775807),
    (917134382319808290, 8562866291623325055, 5459422778545670436, 9223372036854775807),
    (4512671389999346513, 2463832436333543238, 941688765063606851, 9223372036854775807),
    (5995262196154274696, 5175224114654231637, 1485116667487610858, 9223372036854775807),
    (431403520737854343, 5894524079280504428, 738177617183693273, 9223372036854775807),
    (2500563009986492686, 439574834969129291, 3973184490850195920, 9223372036854775807),
    (1946881831729208285, 5617175550947967666, 4016583288786062223, 9223372036854775807),
    (6841437245631968692, 4805322975668179553, 1700743995139151062, 9223372036854775807),
    (8077790233601663571, 792855566082875928, 6927772980710853989, 9223372036854775807),
    (1387542860006506362, 1806595982761346455, 4392768876574633724, 9223372036854775807),
    (8403436675791150313, 6118129683855250078, 5643857678449755483, 9223372036854775807),
    (3484902287013260384, 4541989495995715821, 7641383939911376450, 9223372036854775807),
    (8414837562557460895, 1350057200774244932, 7880831026499729777, 9223372036854775807),
    (8114259170418635366, 1020844863243803235, 9220815923441744040, 9223372036854775807),
    (845697308325619317, 6214820531600137994, 5792411479772336039, 9223372036854775807),
    (4801841634488985484, 4668282468533020665, 2330712178232636462, 9223372036854775807),
    (5414016608386490731, 1119264483118073584, 5134258834063248893, 9223372036854775807),
    (713642950696042962, 3565973243889885103, 6777798134925534932, 9223372036854775807),
    (8602799233982015617, 3648102829546543094, 2901370216993659507, 9223372036854775807),
    (4433719692361193272, 3566962147018721157, 2871850946328692378, 9223372036854775807),
    (8855664158632681911, 339298696568432668, 3187971910396623625, 9223372036854775807),
    (5784380316096126398, 6108385510383502715, 1277782446626204032, 9223372036854775807),
    (6200732016980431629, 4719653821203066210, 4358264394566800831, 9223372036854775807),
    (8021924614709373796, 940500604488245137, 526983208817624454, 9223372036854775807),
    (7854555270584148611, 4025410353951342024, 3175110033575129237, 9223372036854775807),
    (7491872427804653098, 2901570753543240647, 7619711580748853420, 9223372036854775807),
    (6220494121586955801, 3819785907262426958, 4123842934820057483, 9223372036854775807),
    (4336970781642069008, 459788452820164637, 4192008938125058290, 9223372036854775807),
    (8429145452568859599, 7042005363922843636, 1980779643901828769, 9223372036854775807),
    (1936943643222899478, 227308947068744339, 4821834403195399256, 9223372036854775807),
    (8986679053014852005, 7846865224398138810, 4320945641064701399, 9223372036854775807),
    (3525243599627911484, 93974552522930473, 2630655360626510046, 9223372036854775807),
    (834070783153792411, 3783563224327505568, 8960773152711963949, 9223372036854775807),
    (204832350685011074, 5195663237891971551, 3050588586082995332, 9223372036854775807),
    (1876909019610490289, 269474077785913510, 4974280335034649251, 9223372036854775807),
    (5507810086624125672, 2301162710511966901, 7628492089923431754, 9223372036854775807),
    (5120491748408461287, 8729580524463774156, 6946367886583800889, 9223372036854775807),
    (3485435631975893614, 1214539842574246315, 2292977428513259824, 9223372036854775807),
    (2042990589234188861, 1929747180481470482, 5770843371028555759, 9223372036854775807),
    (5287561878242978068, 8227643927426020545, 7618019918673280566, 9223372036854775807),
    (255478041265760947, 1106035135889842552, 5698242579971054533, 9223372036854775807),
    (5485136525667300570, 3265722782791481847, 4962368802176776796, 9223372036854775807),
    (4081721698799867721, 8476976396368860158, 6774906358997296571, 9223372036854775807),
    (3335835652446569408, 1854120702190057293, 7492478339015224226, 9223372036854775807),
    (4066721794611133951, 7655427406456049060, 3693220724176686033, 9223372036854775807),
    (7155754557718432710, 2656296462272631491, 8723830799929698312, 9223372036854775807),
    (718177851490215125, 7169784264600978538, 6581013992580625415, 9223372036854775807),
    (7649495131877188332, 3280740251105284697, 8276646695947052430, 9223372036854775807),
    (4565426970980757963, 4802221773658852944, 2701658915374572637, 9223372036854775807),
    (8502196227686727474, 6014932537255533583, 5390332127941474868, 9223372036854775807),
    (6544490099189132001, 5721629768784519510, 9207214174729667283, 9223372036854775807),
    (821722633249830552, 7076466836221228517, 2277112986031299578, 9223372036854775807),
    (2630671355826632215, 6110418033902490492, 3861962473502119273, 9223372036854775807),
    (7564766175620431646, 1663076185466504667, 9180801647896223968, 9223372036854775807),
    (3189650011362498925, 1617937715455253186, 2780086858482795039, 9223372036854775807),
    (69690321790971588, 2673745105442574833, 5933372927097192166, 9223372036854775807),
    (8211313171936688867, 2875177405452160296, 3546939063195242229, 9223372036854775807),
    (3366089487738911626, 4683967354978959399, 443948871697337356, 9223372036854775807),
    (7365786555267457145, 8349961427012804782, 420864128381362667, 9223372036854775807),
    (7913441737347218288, 5343302813659059837, 5225197072342793810, 9223372036854775807),
    (2000534408205447215, 226967445396106068, 1471555535118909697, 9223372036854775807),
    (926718839823950966, 6661577535594969843, 7170147965861489592, 9223372036854775807),
    (2385370732451328005, 6906859664440615706, 6094073679615250999, 9223372036854775807),
    (6116644617622260892, 645906427633202057, 4561498942401694270, 9223372036854775807),
    (7282724760344233467, 7803087010686606848, 7069865664888626061, 9223372036854775807),
    (2923737056016869858, 11400153883665983, 3956499262032719844, 9223372036854775807),
    (2995272996778129425, 2595450806883717638, 7987706494046667523, 9223372036854775807),
    (4873928882702864968, 4571463058350643477, 5571586294821524138, 9223372036854775807),
    (7543279319083805767, 1472262831875724588, 4609953660866498201, 9223372036854775807),
    (378939966097996750, 6926629272212713995, 2061545593702221968, 9223372036854775807),
    (2135416496541575325, 1573314735971081586, 23245258567541839, 9223372036854775807),
    (3943422912739130484, 2462512634866562849, 4688289792574572438, 9223372036854775807),
    (8556827274268611347, 1718697817614762200, 3499987401991293477, 9223372036854775807),
    (677450991514208826, 6139707699213651543, 195031411822044604, 9223372036854775807),
    (7069314165190259113, 6549933747319846238, 5653178731067057691, 9223372036854775807),
    (2603889141172435744, 44788634106052013, 3983167915024685314, 9223372036854775807),
    (7796078443003882079, 9101828432529871108, 9024762567047282225, 9223372036854775807),
    (5794449681590650150, 5052508268000471843, 386233453512636264, 9223372036854775807),
    (621744381443883829, 5392448409654954442, 3758350983139162215, 9223372036854775807),
    (2314038718752931404, 3058717183355100345, 4120078788378670830, 9223372036854775807),
    (6192709249235837483, 4200559054430696880, 3785366039486536381, 9223372036854775807),
    (1576083551779953810, 3875417177779189871, 4235076431934254484, 9223372036854775807),
    (84759122778475841, 8579891458414627510, 3496385944921443123, 9223372036854775807),
    (5469477971379336696, 5695305790599349317, 7706329797523591514, 9223372036854775807),
    (3325348594851605111, 7817123670946635484, 6499864606706241481, 9223372036854775807),
    (2781908681768386686, 5904617535174600251, 4317661317587040320, 9223372036854775807),
    (3812728529243455437, 2150769051445045282, 6253852553144405631, 9223372036854775807),
    (1887263606611022372, 700695769026028625, 8490722735302121542, 9223372036854775807),
    (2022809289220977475, 5582642053486951560, 4623751304099073365, 9223372036854775807),
    (7734400128642556138, 3330675983229166727, 7600366077368797036, 9223372036854775807),
    (9141934574821624537, 8040877828244460046, 31445412195873355, 9223372036854775807),
    (4903017072632824528, 2205599185041272029, 365324187096366002, 9223372036854775807),
    (1326017874563771535, 2613708899163061940, 9182921967681782625, 9223372036854775807),
    (137175813218069974, 3473009789349897043, 8401430761604172568, 9223372036854775807),
    (9220613076214685285, 3258516167286257786, 6700081960623908503, 9223372036854775807),
    (4118289298056198140, 3593396862201351657, 8282516963497405342, 9223372036854775807),
    (862594675664438875, 2656703011161412960, 726451207733436909, 9223372036854775807),
    (5811259065789896514, 7042340017108849311, 7192932456799597380, 9223372036854775807),
    (381733979157260913, 8828017576416660326, 5293517994835549027, 9223372036854775807),
    (3959749224482496936, 2273678244374673269, 621055205563357194, 9223372036854775807),
    (2592102513034424487, 3860775638449614988, 6476081313582094585, 9223372036854775807),
    (3482519013249387822, 3327333506236883563, 418671901422170096, 9223372036854775807),
    (1176770780110675709, 1842904989268690, 4786429007478898863, 9223372036854775807),
    (8571170178191765460, 2617591915890956673, 6007377626327855350, 9223372036854775807),
    (485494916699151219, 2618923038854217784, 1652304593289287813, 9223372036854775807),
    (410574774280994714, 7741330783545655991, 8387317484724105500, 9223372036854775807),
    (4122562515536489481, 9112027893433546430, 6608884040230094459, 9223372036854775807),
    (7319100946468885120, 6997464621303276557, 4608151451730093666, 9223372036854775807),
    (1737771444140291775, 8793352123944760420, 587379106527678609, 9223372036854775807),
    (853473991842766470, 86050873017492355, 3742371514580313800, 9223372036854775807),
    (2513487884282691989, 2214684582967914282, 5019142728931040455, 9223372036854775807),
    (5726306849296742828, 7482128428354012953, 1657672952665532494, 9223372036854775807),
    (3438177075270070923, 5290070845652532496, 2896174722672963869, 9223372036854775807),
    (8345550463261759986, 6523572995225384143, 3429351166279237876, 9223372036854775807),
    (4219006410085502881, 1941462061391287318, 986345952798585747, 9223372036854775807),
    (6057446800030127448, 6238255756328448677, 2684677738822215354, 9223372036854775807),
    (5498689795112271575, 4740671420413758012, 4214940089599306281, 9223372036854775807),
    (9110268150178554334, 2433715171527452315, 8993635665625558944, 9223372036854775807),
    (7394666582448571949, 6919591518023619970, 7145319480241814239, 9223372036854775807),
    (4996408780660413828, 3976535374614156977, 6356084433412624806, 9223372036854775807),
    (4845698416363654051, 2512734638505659368, 2249225842267696053, 9223372036854775807),
    (2958880035602409034, 1529275916939520231, 3316879365097562828, 9223372036854775807),
    (854617599115728185, 3876769830305915758, 8566857016255210155, 9223372036854775807),
    (7992004412245895728, 6625412966775071549, 5485625131912222994, 9223372036854775807),
    (6235506449033873647, 2652389697658286612, 3158687243507328449, 9223372036854775807),
    (1863502394653906742, 8033399525866417075, 2896405794649590392, 9223372036854775807),
    (8604788307130346693, 1436661017647263194, 6140179150187862775, 9223372036854775807),
    (8801224305765286748, 6879902212983736393, 2095768386783194366, 9223372036854775807),
    (5952046063293572795, 8449016543543143616, 2495019277685426253, 9223372036854775807),
    (1123752650498942114, 6795580567468269311, 6636297148793935524, 9223372036854775807),
    (4940596293240962257, 42499063978501318, 2226604195833697219, 9223372036854775807),
    (7730493097994653960, 1654083019660031445, 1226677311531335018, 9223372036854775807),
    (628475544339911943, 5881882760584457196, 7604958633869362009, 9223372036854775807),
    (8382378002753977998, 5977545702361182923, 388365237215426384, 9223372036854775807),
    (4170098849021703517, 2903767872200013874, 3632672309871262991, 9223372036854775807),
    (6438115675209122612, 9107296924829146081, 4145022482542574166, 9223372036854775807),
    (7791678701649609683, 5835965532425838488, 778219914748479205, 9223372036854775807),
    (5397002567534040314, 5412720728952133399, 6211340554731084924, 9223372036854775807),
    (2999020686344586857, 169100319814637598, 3953531002488096475, 9223372036854775807),
    (5846234178710817248, 6798016705725639277, 3873249609255015362, 9223372036854775807),
    (5241344379455398687, 8198019824374626244, 2747941379336618737, 9223372036854775807),
    (6850013895189747686, 7377739483729066979, 5858831938887759400, 9223372036854775807),
    (5789838938526277621, 1122152039070889098, 7394220554032963879, 9223372036854775807),
    (910488220135347468, 8762587323854983545, 1126596260529060270, 9223372036854775807),
    (3724174505666683627, 1968244329031312496, 5347095193259632509, 9223372036854775807),
    (31419439747807058, 7771170408953893167, 8869837341203477588, 9223372036854775807),
    (7227126490117632513, 1250087720304311670, 890853416569306099, 9223372036854775807),
    (4978929357563368632, 5620575655368605957, 9059145203087023130, 9223372036854775807),
    (1727971514268889911, 7624841143580251548, 3834590245498872969, 9223372036854775807),
    (2044627514870145854, 6040634161272915707, 1515986719727617792, 9223372036854775807),
    (4342250891319012493, 1192360128116892386, 8246259198055974719, 9223372036854775807),
    (2050377420124633316, 131989641471289617, 6866380978327726854, 9223372036854775807),
    (1593520725826356227, 5702044252313221960, 5926394618682305045, 9223372036854775807),
    (186669303390063530, 158046858617179463, 722166374104522284, 9223372036854775807),
    (8185554679135305625, 36045198043092174, 9046785269358703371, 9223372036854775807),
    (2128934177190932880, 8996794180260444573, 4879161620662654578, 9223372036854775807),
    (6509784737010910543, 7631112685842122100, 7851956239703222305, 9223372036854775807),
    (2968354210747441302, 1545688487543624723, 3862931996579064280, 9223372036854775807),
    (2425115129634216741, 2606242851993715514, 6880143174359887703, 9223372036854775807),
    (5959633231266934460, 2279137979899437737, 9001664966418206302, 9223372036854775807),
    (1576464698556360475, 6408747475891905568, 9118806287542210221, 9223372036854775807),
    (5568430751064494594, 2517261537100057439, 6613131139426277892, 9223372036854775807),
    (8084404110352658225, 5054941493462179366, 5877510346425248803, 9223372036854775807),
    (7164659930894033000, 808550808831431733, 6290182842704904906, 9223372036854775807),
    (3253957262902759406, 1811424099405161259, 4333768316002262704, 9223372036854775807),
    (3424485641804590013, 1797834676373460370, 7789045380340832623, 9223372036854775807),
    (3439680081211575347, 4229319632043892472, 8764565310940157253, 9223372036854775807),
    (8469415441155197530, 5261535916171905911, 2156880695917062108, 9223372036854775807),
    (7390651948239479104, 1723801277481504973, 2569456043681784098, 9223372036854775807),
    (1715109291655376767, 7802886110015200036, 6133908411833783633, 9223372036854775807),
    (7323499122136265030, 8647790131143586883, 7202461232059377032, 9223372036854775807),
    (5001425106346823788, 3729145394670386137, 7749357317387496206, 9223372036854775807),
    (3379726743230870625, 3035336217176114902, 5911644903043294291, 9223372036854775807),
    (6335113374659114008, 4141725942431641445, 2789232140341260666, 9223372036854775807),
    (1566593212026635422, 9052183203060303707, 884922090021584480, 9223372036854775807),
    (4836956648773546733, 5547521095916507202, 6422271815862924191, 9223372036854775807),
    (1332619957380480068, 3387832162150390641, 6492703535337464934, 9223372036854775807),
    (7059347138974126346, 4281445724512539047, 1325514162459982220, 9223372036854775807),
    (5395635017225734649, 8734751522213619246, 7516260651717174123, 9223372036854775807),
    (7020616298562144758, 2600056602085203059, 1686575646746880312, 9223372036854775807),
    (1263883778929551749, 6633099394554001562, 3765607578573497271, 9223372036854775807),
    (5795154509479911266, 4754434447279806399, 2927602817149435236, 9223372036854775807),
    (6455963367651168200, 8318255866391810709, 1846390428163467306, 9223372036854775807),
    (6341852229745720775, 8149834521160762028, 4204294821079709721, 9223372036854775807),
    (3320049804165923150, 8341630123720455051, 6540372722420803088, 9223372036854775807),
    (6935236758537912861, 4688008471167357682, 3912665135672169935, 9223372036854775807),
    (3026463559688352915, 1942346257432215128, 1219248694220522405, 9223372036854775807),
    (6937774679372685242, 3859257330945220567, 3901095894018495292, 9223372036854775807),
    (4387120083121937193, 5502831246437153502, 247708338934835099, 9223372036854775807),
    (3039780767041099936, 6786241920740890413, 4432479657184890498, 9223372036854775807),
    (4257137452053470175, 6506762437205794436, 8642336181032945585, 9223372036854775807),
    (7039107906772609702, 6978909681106488483, 6727558812496213224, 9223372036854775807),
    (7980001959364295861, 8094210539245002570, 2182476359254559207, 9223372036854775807),
    (2298918673728957388, 5568504092427552313, 5689546104682200174, 9223372036854775807),
    (2306063639192167339, 3400648058718737200, 8634189588774859837, 9223372036854775807),
    (3468656448006198977, 6853654283746291766, 3107840613250722995, 9223372036854775807),
    (2466005369330660216, 4637953415538458053, 5864740465745913562, 9223372036854775807),
    (6122496856665720318, 5809995074376214459, 962747897276929472, 9223372036854775807),
    (6077638265912202435, 6833086473370417672, 1594066895480702677, 9223372036854775807),
    (5067078907044716047, 9176904066828192820, 3178890449778838753, 9223372036854775807),
    (3872330174242411350, 7361011012313449683, 2674692450284177560, 9223372036854775807),
    (4194956661198886885, 1499925899752934906, 4707664575495682071, 9223372036854775807),
    (5851396675894289788, 5554448310599186281, 3856761758936117534, 9223372036854775807),
    (1677675463280658395, 2718492652008354528, 3311720400279845741, 9223372036854775807),
    (8886445500150674417, 2515444592640815334, 3690101022075206883, 9223372036854775807),
    (3575744013091725096, 5289800000165720309, 6054773616741395850, 9223372036854775807),
    (1362213481696838183, 6058208010776616460, 2354154697648407161, 9223372036854775807),
    (2385581522887676590, 1429861304949023723, 9021799139098266992, 9223372036854775807),
    (4953933102759591155, 4722068502096526776, 6021868945673327109, 9223372036854775807),
    (2222588306876978569, 1949508350429494334, 2276852866256439291, 9223372036854775807),
    (6020393305454243840, 4131734065344675213, 2032244998656629730, 9223372036854775807),
    (1485468674642028607, 2804001251233055204, 2554345019244485137, 9223372036854775807),
    (1779093344759858182, 3992873570777761027, 6193194492550620232, 9223372036854775807),
    (2252464869828279061, 1907776126690002090, 8999356168014540359, 9223372036854775807),
    (4684027087427843083, 5912832885398854288, 3658721597765503645, 9223372036854775807),
    (7120024574632024353, 6991447773032642966, 6978674054882792723, 9223372036854775807),
    (6253402488239515486, 4154268488028301339, 729325260291394848, 9223372036854775807),
    (8148723302031220653, 5725331615645666050, 6309720725085809759, 9223372036854775807),
    (3286282028536914692, 5996134371751223345, 1777041307451406118, 9223372036854775807),
    (5409846049312013258, 1301438219759499879, 972800686214893644, 9223372036854775807),
    (5851837850613284537, 7192626382899734766, 8726823858344977451, 9223372036854775807),
    (8999366590914119600, 4287103791628303549, 4252382263223193234, 9223372036854775807),
    (2016999293871160502, 5595690965227965747, 7996963873645398008, 9223372036854775807),
    (8550185779807580380, 7768000537321992649, 994061403675095678, 9223372036854775807),
    (8281409455754373179, 6450617971475302976, 6193015477284299213, 9223372036854775807),
    (8856530996598872610, 1401307853957812351, 1967063200155804708, 9223372036854775807),
    (6529731511810377297, 3740769845258897990, 8713182193558091075, 9223372036854775807),
    (8818495142573936264, 2796251285610868565, 831237836489102058, 9223372036854775807),
    (7786985407134066311, 2281596408535751020, 57003199619837145, 9223372036854775807),
    (1155704011276289038, 9031391193405469771, 3937895446806418640, 9223372036854775807),
    (3652246798954287284, 7033030677868979553, 1392022686702936022, 9223372036854775807),
];
// ==== fma Fix golden section end ====

    #[test]
    fn fma_golden_vectors() {
        // every expectation recomputed from the exact integer spec by
        // codegen/gen_fma.py (no floats anywhere: the spec IS exact)
        for &(a, b, c, want) in FMA_FIX_GOLDEN {
            assert_eq!(
                Fix::from_raw(a)
                    .fma(Fix::from_raw(b), Fix::from_raw(c))
                    .raw(),
                want,
                "a = {a}, b = {b}, c = {c}"
            );
        }
    }
}
