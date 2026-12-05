//! The Q127.128 internal mode: [`Wq2`], the quadruple-wide sibling of
//! [`Fix`] and [`Wq`].
//!
//! `Wq2` is a Q127.128 fixed-point number: value `= bits * 2^-128` held as
//! a 256-bit two's complement integer (four 64-bit words — the same
//! software-limb repr as every wide intermediate of the library, never
//! `i128`, never a float, the same determinism contract as everything
//! else). One `Wq` grid step is `2^64` `Wq2` steps, so promoting a `Wq`
//! into `Wq2` is EXACT (a pure left shift) and rounding a `Wq2` result
//! back to `Wq` loses at most half a Q63.64 ulp of what the wider grid
//! carried. That is what makes the `*_wide2` function family
//! (crate-level re-exports: `exp_wide2`, `log_wide2`, `sinh_wide2`, ...)
//! correctly rounded at the Q63.64 boundary: the whole pipeline runs at
//! Q127.128 and rounds ONCE on the way out, instead of accumulating the
//! Q63.64 cores' 1-2 wide-ulp floors at every step.
//!
//! Arithmetic follows the house rules exactly as `Fix` and `Wq` do:
//! saturating rails at `+-2^127` (values `=(2^127 - 2^-128)`),
//! round-half-up toward +infinity on every narrowing (magnitudes with a
//! toward-+infinity tie fold for division), `x / 0` rails by the numerator
//! sign, `0 / 0` maps to zero, and `sqrt` of a negative is the limit at
//! zero from above. All products run through the exact 512-bit limb
//! multiply; `sqrt` is the classic restoring digit-by-digit root over the
//! exact 384-bit radicand `raw * 2^128` — correctly rounded, ties
//! impossible (a tie would need `N - root^2 == root + 1/4`, impossible for
//! integers — the same parity argument as [`crate::sqrt`]).
//!
//! Everything here is bit-identical in debug and release on every target.

use crate::fix::Fix;
use crate::wq::{mag8_shl1_or, Wq};

/// 256-bit (8-limb) magnitude compare: `a >= b`.
pub(crate) const fn mag8_ge(a: [u32; 8], b: [u32; 8]) -> bool {
    let mut i = 7;
    while i > 0 {
        if a[i as usize] != b[i as usize] {
            return a[i as usize] > b[i as usize];
        }
        i -= 1;
    }
    a[0] >= b[0]
}

/// 256-bit (8-limb) magnitude subtract (`a >= b` guaranteed by the caller).
pub(crate) const fn mag8_sub(mut a: [u32; 8], b: [u32; 8]) -> [u32; 8] {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < 8 {
        let cur = (a[i as usize] as u64)
            .wrapping_sub(b[i as usize] as u64)
            .wrapping_sub(borrow);
        a[i as usize] = cur as u32;
        borrow = (cur >> 63) & 1;
        i += 1;
    }
    a
}

/// A 256-bit two's complement value as four 64-bit words (`hi` signed, the
/// rest unsigned): value `= hi * 2^192 + m2 * 2^128 + m1 * 2^64 + lo`.
#[derive(Clone, Copy)]
pub(crate) struct W256(pub(crate) i64, pub(crate) u64, pub(crate) u64, pub(crate) u64);

/// A 512-bit two's complement value, 16 little-endian 32-bit limbs. Only
/// the exact product / shifted-intermediate surface is exposed; every
/// narrowing back to `W256` goes through `shr512_rnd`'s fit check.
pub(crate) type U512 = [u32; 16];

impl W256 {
    /// The zero value.
    pub(crate) const ZERO: W256 = W256(0, 0, 0, 0);
    /// The most negative value, `-2^255` exactly.
    pub(crate) const MIN: W256 = W256(i64::MIN, 0, 0, 0);
    /// The most positive value, `2^255 - 1`.
    pub(crate) const MAX: W256 = W256(i64::MAX, u64::MAX, u64::MAX, u64::MAX);

    pub(crate) const fn is_zero(self) -> bool {
        self.0 == 0 && self.1 == 0 && self.2 == 0 && self.3 == 0
    }

    /// Wrapping two's complement addition on the four words. The carry
    /// chain: the low pair sum's overflow feeds the m1 sum, the m1 sum's
    /// own overflow AND the carry from absorbing it both feed the m2 sum,
    /// and the m2 sum's overflow plus its absorb carry feed the hi word.
    pub(crate) const fn add_words(self, o: W256) -> W256 {
        let (l0, ov0) = self.3.overflowing_add(o.3);
        let (s1, ov1) = self.2.overflowing_add(o.2);
        let (l1, c1) = s1.overflowing_add(ov0 as u64);
        let (s2, ov2) = self.1.overflowing_add(o.1);
        let (l2, c2) = s2.overflowing_add(ov1 as u64 + c1 as u64);
        let hi = self
            .0
            .wrapping_add(o.0)
            .wrapping_add((ov2 as i64) + (c2 as i64));
        W256(hi, l2, l1, l0)
    }

    /// Magnitude of a 256-bit two's complement value as four unsigned
    /// words plus the sign. `MIN`'s magnitude `2^255` is represented
    /// exactly.
    pub(crate) const fn mag(w: W256) -> (u64, u64, u64, u64, bool) {
        if w.0 >= 0 {
            (w.0 as u64, w.1, w.2, w.3, false)
        } else {
            // -x = !x + 1 on all four words; the carry walks upward
            let (lo, c0) = (!w.3).overflowing_add(1);
            let (m1, c1) = (!w.2).overflowing_add(c0 as u64);
            let (m2, c2) = (!w.1).overflowing_add(c1 as u64);
            let hi = (!w.0 as u64).wrapping_add(c2 as u64);
            (hi, m2, m1, lo, true)
        }
    }

    /// Builds a two's complement value from a magnitude and sign.
    pub(crate) const fn from_mag(hi: u64, m2: u64, m1: u64, lo: u64, neg: bool) -> W256 {
        if neg {
            // negate: !x + 1 on all four words
            let (lo, c0) = (!lo).overflowing_add(1);
            let (m1, c1) = (!m1).overflowing_add(c0 as u64);
            let (m2, c2) = (!m2).overflowing_add(c1 as u64);
            let hi = (!hi as i64).wrapping_add(c2 as i64);
            W256(hi, m2, m1, lo)
        } else {
            W256(hi as i64, m2, m1, lo)
        }
    }

    /// Two's complement negation (`-MIN == MAX`, the IEEE-754 analogue).
    pub(crate) const fn neg(w: W256) -> W256 {
        if w.0 == i64::MIN && w.1 == 0 && w.2 == 0 && w.3 == 0 {
            return W256::MAX;
        }
        let (hi, m2, m1, lo, neg) = W256::mag(w);
        W256::from_mag(hi, m2, m1, lo, !neg)
    }

    /// Lexicographic two's complement order (the word tuple compares
    /// exactly like the value).
    pub(crate) const fn lt(a: W256, b: W256) -> bool {
        if a.0 != b.0 {
            return a.0 < b.0;
        }
        if a.1 != b.1 {
            return a.1 < b.1;
        }
        if a.2 != b.2 {
            return a.2 < b.2;
        }
        a.3 < b.3
    }

    /// Saturating addition on the raw words: overflow is detected by the
    /// sign flip (same-sign operands flipping the sum's sign), the same
    /// wrap semantics the 256-bit two's complement add gives.
    pub(crate) const fn sat_add(a: W256, b: W256) -> W256 {
        let s = a.add_words(b);
        let sa = a.0 < 0;
        let sb = b.0 < 0;
        let ss = s.0 < 0;
        if (sa == sb) && (ss != sa) {
            if sa {
                W256::MIN
            } else {
                W256::MAX
            }
        } else {
            s
        }
    }

    /// Saturating subtraction on the raw words: the DIRECT borrow-chain
    /// difference (going through the negation would saturate `MIN`'s
    /// negation to `MAX` and turn `MIN - MIN` into `-1`). Overflow is
    /// detected the standard way: the operand signs differ AND the
    /// result's sign differs from the minuend's.
    pub(crate) const fn sat_sub(a: W256, b: W256) -> W256 {
        let (l0, b0) = a.3.overflowing_sub(b.3);
        let (s1, ov1) = a.2.overflowing_sub(b.2);
        let (l1, c1) = s1.overflowing_sub(b0 as u64);
        let (s2, ov2) = a.1.overflowing_sub(b.1);
        // the total borrow out of word 1 is ov1 + c1, feeding l2; the
        // total borrow out of word 2 is ov2 + c2, feeding hi
        let (l2, c2) = s2.overflowing_sub((ov1 as u64) + (c1 as u64));
        let hi = a
            .0
            .wrapping_sub(b.0)
            .wrapping_sub(((ov2 as u64) + (c2 as u64)) as i64);
        let sa = a.0 < 0;
        let sb = b.0 < 0;
        let ds = hi < 0;
        if (sa != sb) && (ds != sa) {
            if sa {
                W256::MIN
            } else {
                W256::MAX
            }
        } else {
            W256(hi, l2, l1, l0)
        }
    }
}

/// Two's complement negation of a 512-bit limb value.
pub(crate) const fn u512_neg(mut a: U512) -> U512 {
    let mut i = 0;
    while i < 16 {
        a[i] = !a[i];
        i += 1;
    }
    let mut carry = 1u64;
    i = 0;
    while i < 16 && carry != 0 {
        let cur = a[i] as u64 + carry;
        a[i] = cur as u32;
        carry = cur >> 32;
        i += 1;
    }
    a
}

/// Wrapping 512-bit two's complement addition.
pub(crate) const fn u512_add(a: U512, b: U512) -> U512 {
    let mut r = [0u32; 16];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 16 {
        let cur = a[i] as u64 + b[i] as u64 + carry;
        r[i] = cur as u32;
        carry = cur >> 32;
        i += 1;
    }
    r
}

/// Wrapping 512-bit two's complement subtraction.
pub(crate) const fn u512_sub(a: U512, b: U512) -> U512 {
    u512_add(a, u512_neg(b))
}

/// Adds `1 << bit` to a 512-bit value (wrapping) — the half-up bump of
/// `shr512_rnd`, mirroring `u256_add_bit`'s bit-position semantics.
pub(crate) const fn u512_add_bit(mut a: U512, bit: u32) -> U512 {
    debug_assert!(bit < 512, "u512_add_bit out of range");
    let mut i = (bit / 32) as usize;
    let mut cur = a[i] as u64 + (1u64 << (bit % 32));
    a[i] = cur as u32;
    cur >>= 32;
    while cur != 0 && i + 1 < 16 {
        i += 1;
        cur += a[i] as u64;
        a[i] = cur as u32;
        cur >>= 32;
    }
    a
}

/// A signed 256-bit value as a 512-bit two's complement (sign-extended).
pub(crate) const fn w512_from_w256(w: W256) -> U512 {
    let sext = if w.0 < 0 { 0xFFFF_FFFFu32 } else { 0 };
    [
        w.3 as u32,
        (w.3 >> 32) as u32,
        w.2 as u32,
        (w.2 >> 32) as u32,
        w.1 as u32,
        (w.1 >> 32) as u32,
        w.0 as u32,
        (w.0 >> 32) as u32,
        sext,
        sext,
        sext,
        sext,
        sext,
        sext,
        sext,
        sext,
    ]
}

/// A signed 256-bit value times 2^128 as a 512-bit two's complement
/// (sign-extended shift — the value always fits).
pub(crate) const fn w512_shl128(w: W256) -> U512 {
    let sext = if w.0 < 0 { 0xFFFF_FFFFu32 } else { 0 };
    [
        0,
        0,
        0,
        0,
        w.3 as u32,
        (w.3 >> 32) as u32,
        w.2 as u32,
        (w.2 >> 32) as u32,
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

/// Limb `idx` of a 512-bit value with the sign extension beyond limb 15.
const fn u512_word(v: U512, idx: usize, ext: u32) -> u32 {
    if idx < 16 {
        v[idx]
    } else {
        ext
    }
}

/// Arithmetic shift right by `s` (0..=511) of a 512-bit two's complement
/// value with round-half-up (toward +infinity): `2^(s-1)` is added before
/// the shift, the same rule as `shr256_rnd`. The result must fit a 256-bit
/// two's complement (every call site's bounds guarantee it; the debug
/// assert turns a broken bound into a loud failure, and the release path
/// saturates defensively toward the sign).
pub(crate) const fn shr512_rnd(p: U512, s: u32) -> W256 {
    debug_assert!(s < 512, "shr512 shift out of range");
    let v = if s == 0 { p } else { u512_add_bit(p, s - 1) };
    let lw = (s / 32) as usize;
    let rb = s % 32;
    let sign = (v[15] >> 31) != 0;
    let ext = if sign { 0xFFFF_FFFFu32 } else { 0 };
    let mut out = [0u32; 16];
    let mut i = 0usize;
    while i < 16 {
        if rb == 0 {
            out[i] = u512_word(v, lw + i, ext);
        } else {
            out[i] =
                (u512_word(v, lw + i, ext) >> rb) | (u512_word(v, lw + i + 1, ext) << (32 - rb));
        }
        i += 1;
    }
    // fit check: the shifted value's limbs 8..16 must all equal the sign
    // extension of its own bit 255 (limb 7's top bit)
    let sext = (out[7] >> 31) != 0;
    let rext = if sext { 0xFFFF_FFFFu32 } else { 0 };
    let mut fit = true;
    let mut j = 8;
    while j < 16 {
        if out[j] != rext {
            fit = false;
        }
        j += 1;
    }
    let lo = ((out[1] as u64) << 32) | out[0] as u64;
    let m1 = ((out[3] as u64) << 32) | out[2] as u64;
    let m2 = ((out[5] as u64) << 32) | out[4] as u64;
    let hi = ((out[7] as u64) << 32) | out[6] as u64;
    if fit {
        W256(hi as i64, m2, m1, lo)
    } else if sign {
        W256::MIN
    } else {
        W256::MAX
    }
}

/// 8x8 32-bit-limb schoolbook product of the two magnitudes, sign folded
/// into a 512-bit two's complement result. The inner accumulator is
/// bounded by `(2^32-1)^2 + 2*(2^32-1) < 2^64`, so no limb overflows.
pub(crate) const fn mul_w256_signed(a: W256, b: W256) -> U512 {
    let (a3, a2, a1, a0, aneg) = W256::mag(a);
    let (b3, b2, b1, b0, bneg) = W256::mag(b);
    // little-endian limbs (limb 0 = bits 0..31), matching the helpers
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
    let y = [
        b0 as u32,
        (b0 >> 32) as u32,
        b1 as u32,
        (b1 >> 32) as u32,
        b2 as u32,
        (b2 >> 32) as u32,
        b3 as u32,
        (b3 >> 32) as u32,
    ];
    let mut r = [0u32; 16];
    let mut i = 0;
    while i < 8 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 8 {
            let cur = r[i + j] as u64 + x[i] as u64 * y[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 8;
        while carry != 0 && k < 16 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    if aneg != bneg {
        u512_neg(r)
    } else {
        r
    }
}

/// A signed 256-bit value times an unsigned 256-bit magnitude (8 limbs),
/// sign folded into a 512-bit two's complement result. Used for the
/// `k * ln2` products against the `ln2 * 2^256` constant, whose value
/// `>= 2^255` does not fit a signed 256-bit word (the M11 two-piece
/// lesson, generalized to one unsigned table).
pub(crate) const fn mul_w256_by_mag8(w: W256, mag: [u32; 8]) -> U512 {
    let (a3, a2, a1, a0, wneg) = W256::mag(w);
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
    let mut r = [0u32; 16];
    let mut i = 0;
    while i < 8 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 8 {
            let cur = r[i + j] as u64 + x[i] as u64 * mag[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 8;
        while carry != 0 && k < 16 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    if wneg {
        u512_neg(r)
    } else {
        r
    }
}

/// An 8-limb magnitude times a 9-limb magnitude (the wide2 octave
/// product: the guarded input magnitude below `2^134.5` by the
/// 257-bit `log2(e) * 2^256` constant). The product is bounded by
/// `2^134.5 * 2^257 < 2^391.5`, so limbs 13..17 of the exact product are
/// zero — asserted, and the 512-bit register holds it exactly.
pub(crate) const fn mul_mag8_mag9(a: [u32; 8], b: [u32; 9]) -> U512 {
    let mut r = [0u32; 17];
    let mut i = 0;
    while i < 8 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < 9 {
            let cur = r[i + j] as u64 + a[i] as u64 * b[j] as u64 + carry;
            r[i + j] = cur as u32;
            carry = cur >> 32;
            j += 1;
        }
        let mut k = i + 9;
        while carry != 0 && k < 17 {
            let cur = r[k] as u64 + carry;
            r[k] = cur as u32;
            carry = cur >> 32;
            k += 1;
        }
        i += 1;
    }
    debug_assert!(r[13] == 0 && r[14] == 0 && r[15] == 0 && r[16] == 0, "octave product out of range");
    [
        r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], 0, 0, 0,
    ]
}

/// 12-limb (384-bit) magnitude shift left by one, or-ing a bit in at the
/// bottom (the wide2 restoring-division quotient register).
const fn mag12_shl1_or(mut a: [u32; 12], bit: u32) -> [u32; 12] {
    let mut i = 11;
    while i > 0 {
        a[i] = (a[i] << 1) | a[i - 1] >> 31;
        i -= 1;
    }
    a[0] = (a[0] << 1) | bit;
    a
}

/// Exact floor square root of the 384-bit unsigned integer
/// `(w5 * 2^320 + w4 * 2^256 + w3 * 2^192 + w2 * 2^128 + w1 * 2^64 + w0)`,
/// returned as `(root words (3), remainder words (4))` with
/// `root^2 + rem == radicand` and `rem <= 2 * root`. The classic restoring
/// digit-by-digit algorithm consumes the input two bits at a time (192
/// steps): each step shifts the partial remainder left by two, pulls in
/// the next pair, and conditionally subtracts `4 * root + 1`. Only
/// shifts, subtracts and compares on `u64` words — no multiplies. The
/// bounds that keep every intermediate inside the registers: after k
/// steps `root < 2^k` and `rem <= 2 * root`, so the shifted remainder is
/// `< 8 * root + 4 < 2^195` and the trial value `4 * root + 1 < 2^194`
/// even after the last step (root < 2^192, rem < 2^193: the four-word
/// remainder register holds 256 bits).
pub(crate) const fn isqrt_w384(w5: u64, w4: u64, w3: u64, w2: u64, w1: u64, w0: u64) -> ([u64; 3], [u64; 4]) {
    let mut r = [0u64; 4];
    let mut c = [0u64; 3];
    let mut w = 0;
    while w < 6 {
        let word = if w == 0 {
            w5
        } else if w == 1 {
            w4
        } else if w == 2 {
            w3
        } else if w == 3 {
            w2
        } else if w == 4 {
            w1
        } else {
            w0
        };
        let mut j = 0;
        while j < 32 {
            let pair = (word >> (62 - 2 * j)) & 3;
            // rem = rem * 4 + pair (four-word shift by two)
            let r0 = (r[0] << 2) | pair;
            let r1 = (r[1] << 2) | (r[0] >> 62);
            let r2 = (r[2] << 2) | (r[1] >> 62);
            let r3 = (r[3] << 2) | (r[2] >> 62);
            // trial = 4 * root + 1 (the OLD root's top bits feed the trial)
            let t0 = (c[0] << 2) | 1;
            let t1 = (c[1] << 2) | (c[0] >> 62);
            let t2 = (c[2] << 2) | (c[1] >> 62);
            let t3 = c[2] >> 62;
            let ge = t3 < r3 || (t3 == r3 && (t2 < r2 || (t2 == r2 && (t1 < r1 || (t1 == r1 && t0 <= r0)))));
            if ge {
                // rem -= trial (four-word subtract with borrow)
                let (d0, b0) = r0.overflowing_sub(t0);
                let (s1, ov1) = r1.overflowing_sub(t1);
                let (d1, b1) = s1.overflowing_sub(b0 as u64);
                let (s2, ov2) = r2.overflowing_sub(t2);
                // the total borrow out of word 1 is ov1 + b1, feeding d2;
                // the total borrow out of word 2 is ov2 + b2, feeding d3
                let (d2, b2) = s2.overflowing_sub((ov1 as u64) + (b1 as u64));
                let d3 = r3.wrapping_sub(t3).wrapping_sub((ov2 as u64) + (b2 as u64));
                r = [d0, d1, d2, d3];
                // root = root * 2 + 1 (carry from the OLD low word)
                let cbit0 = c[0] >> 63;
                let cbit1 = c[1] >> 63;
                c[0] = (c[0] << 1) | 1;
                c[1] = (c[1] << 1) | cbit0;
                c[2] = (c[2] << 1) | cbit1;
            } else {
                r = [r0, r1, r2, r3];
                let cbit0 = c[0] >> 63;
                let cbit1 = c[1] >> 63;
                c[0] <<= 1;
                c[1] = (c[1] << 1) | cbit0;
                c[2] = (c[2] << 1) | cbit1;
            }
            j += 1;
        }
        w += 1;
    }
    (c, r)
}

/// Restoring division of the exact 384-bit dividend `(n5..n0)` by the
/// 256-bit divisor `(d3..d0)`: both registers shift in on every one of
/// the 384 iterations, the quotient register collects each produced bit
/// at weight `2^bitpos` — which IS the quotient when the dividend's limb
/// alignment carries the scale — and the remainder ends as the exact
/// `N mod d` (the tie test needs it). Shared by `Wq2::div`'s shape and
/// the wide2 log's `s` division. The remainder register holds
/// `rem * 2 + bit < 2 * d <= 2^256 - 1`, inside the 8-limb (256-bit)
/// word; the quotient carries at most 383 bits, inside the 12-limb
/// (384-bit) register.
pub(crate) const fn udiv384(n: [u64; 6], d: [u64; 4]) -> ([u32; 12], [u32; 8]) {
    debug_assert!((d[0] | d[1] | d[2] | d[3]) != 0, "udiv384: zero divisor");
    let dl: [u32; 8] = [
        d[0] as u32,
        (d[0] >> 32) as u32,
        d[1] as u32,
        (d[1] >> 32) as u32,
        d[2] as u32,
        (d[2] >> 32) as u32,
        d[3] as u32,
        (d[3] >> 32) as u32,
    ];
    let mut r = [0u32; 8];
    let mut q = [0u32; 12];
    let mut i = 0u32;
    while i < 384 {
        let bitpos = 383 - i;
        let bit = (n[(bitpos / 64) as usize] >> (bitpos % 64)) & 1;
        r = mag8_shl1_or(r, bit as u32);
        if mag8_ge(r, dl) {
            r = mag8_sub(r, dl);
            q = mag12_shl1_or(q, 1);
        } else {
            q = mag12_shl1_or(q, 0);
        }
        i += 1;
    }
    (q, r)
}

/// A Q127.128 fixed-point number: value `= bits * 2^-128` with the bits
/// held as a 256-bit two's complement integer (hi `i64`, then three
/// `u64` words).
///
/// Constructed from [`Wq`] (lossless), [`Fix`] (lossless), `f64`/`f32`
/// (round-half-even, saturating, NaN -> zero — the documented `Fix`
/// conversion rules), or the raw words. Arithmetic is saturating with the
/// house rounding rule; the rails are `Wq2::MAX = (2^127 - 2^-128)` and
/// `Wq2::MIN = -2^127`.
///
/// ```
/// use swmath::{Fix, Wq, Wq2};
///
/// // Wq -> Wq2 is exact; Wq2 -> Wq rounds once, half-up:
/// let a = Wq2::from_wq(Wq::from_fix(Fix::from_f64(0.1)));
/// assert_eq!(a.hi(), 0);
/// assert_eq!(a.m1(), 0x1999_999A_0000_0000);
/// assert_eq!(a.lo(), 0);
/// assert_eq!(a.to_wq(), Wq::from_fix(Fix::from_f64(0.1)));
/// // one Q63.64 ulp is 2^64 Wq2 steps; Wq2 resolves 2^64 times finer:
/// let one = Wq2::from_wq(Wq::ONE);
/// let step = Wq2::from_wq(Wq::from_bits(0, 1)); // 2^-64
/// assert_eq!(one.sub(step).m1(), u64::MAX);
/// assert_eq!(one.sub(step).lo(), 0);
/// ```
#[derive(Clone, Copy)]
pub struct Wq2(pub(crate) W256);

impl core::fmt::Debug for Wq2 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Wq2")
            .field("hi", &self.0.0)
            .field("m2", &self.0.1)
            .field("m1", &self.0.2)
            .field("lo", &self.0.3)
            .finish()
    }
}

impl Wq2 {
    /// Zero.
    pub const ZERO: Wq2 = Wq2(W256::ZERO);
    /// One (`2^128` raw).
    pub const ONE: Wq2 = Wq2(W256(0, 1, 0, 0));
    /// The most negative value, `-2^127` exactly.
    pub const MIN: Wq2 = Wq2(W256::MIN);
    /// The most positive value, `2^127 - 2^-128`.
    pub const MAX: Wq2 = Wq2(W256::MAX);

    /// Builds from the raw two's complement words
    /// (`hi * 2^192 + m2 * 2^128 + m1 * 2^64 + lo`).
    pub const fn from_bits(hi: i64, m2: u64, m1: u64, lo: u64) -> Wq2 {
        Wq2(W256(hi, m2, m1, lo))
    }

    /// The raw bits as the crate-internal 256-bit word tuple
    /// (crate-internal bridge for the wide2 cores).
    pub(crate) const fn raw256(self) -> W256 {
        self.0
    }

    /// Builds from the raw bits (crate-internal bridge).
    pub(crate) const fn from_w256(w: W256) -> Wq2 {
        Wq2(w)
    }

    /// The top 64 bits of the two's complement raw (signed).
    pub const fn hi(self) -> i64 {
        self.0.0
    }

    /// The second 64-bit word of the raw.
    pub const fn m2(self) -> u64 {
        self.0.1
    }

    /// The third 64-bit word of the raw.
    pub const fn m1(self) -> u64 {
        self.0.2
    }

    /// The low 64 bits of the raw.
    pub const fn lo(self) -> u64 {
        self.0.3
    }

    /// Lossless promotion from `Wq`: one `Wq` grid step is `2^64` `Wq2`
    /// steps, so `raw * 2^64` is exact for every input including `MIN`
    /// (the 128-bit raw's words land at bits 64..191 of the 256-bit word).
    pub const fn from_wq(v: Wq) -> Wq2 {
        Wq2(W256(
            if v.hi() < 0 { -1i64 } else { 0i64 },
            v.hi() as u64,
            v.lo(),
            0,
        ))
    }

    /// Rounds to `Wq` with one round-half-up (toward +infinity) narrowing
    /// of `raw >> 64`, saturating at the Q63.64 rails.
    pub const fn to_wq(self) -> Wq {
        // q = (raw + 2^63) >> 64, the round-half-up narrowing. Only raw ==
        // MAX word-wraps in the add (the carry flips the top word's sign);
        // the true sum 2^255 + 2^63 - 1 then narrows past the rail, which
        // the corner resolves to Wq::MAX directly.
        if self.0.0 == i64::MAX && self.0.1 == u64::MAX && self.0.2 == u64::MAX && self.0.3 == u64::MAX {
            return Wq::MAX;
        }
        let (_lo, c0) = self.0.3.overflowing_add(1u64 << 63);
        let (m1, c1) = self.0.2.overflowing_add(c0 as u64);
        let (m2, c2) = self.0.1.overflowing_add(c1 as u64);
        let hi = self.0.0.wrapping_add(c2 as i64);
        // the 192-bit quotient V = (hi, m2, m1): it fits a signed 128-bit
        // exactly when hi equals the sign extension of m2's top bit (the
        // 128-bit value's own sign lives in m2's top bit)
        let sext = if (m2 >> 63) == 1 { -1i64 } else { 0i64 };
        if hi == sext {
            Wq::from_bits(m2 as i64, m1)
        } else if hi < 0 {
            Wq::MIN
        } else {
            Wq::MAX
        }
    }

    /// Lossless promotion from `Fix`: one `Fix` grid step is `2^96` `Wq2`
    /// steps, so `raw * 2^96` is exact for every input including `MIN`.
    pub const fn from_fix(v: Fix) -> Wq2 {
        let r = v.raw();
        // r * 2^96: r < 2^63 -> the product is 160 bits, well inside 256
        Wq2(W256(r >> 63, (r >> 32) as u64, (r as u64) << 32, 0))
    }

    /// Rounds to `Fix` with one round-half-up (toward +infinity) narrowing
    /// of `raw >> 96`, saturating at the Q31.32 rails.
    pub const fn to_fix(self) -> Fix {
        // q = (raw + 2^95) >> 96, the round-half-up narrowing. Only raw ==
        // MAX word-wraps in the add; the corner resolves to Fix::MAX.
        if self.0.0 == i64::MAX && self.0.1 == u64::MAX && self.0.2 == u64::MAX && self.0.3 == u64::MAX {
            return Fix::MAX;
        }
        let (l1, c0) = self.0.2.overflowing_add(1u64 << 31);
        let (m1, c1) = l1.overflowing_add(c0 as u64);
        let (m2, c2) = self.0.1.overflowing_add(c1 as u64);
        let hi = self.0.0.wrapping_add(c2 as i64);
        // the 160-bit quotient V: its low 64 bits are the narrowed raw
        // lo_q = (m2 << 32) | (m1 >> 32), and it fits an i64 exactly when
        // the words above the raw — bits 64..95 (m2's low half) and
        // bits 96..159 (hi) — all equal the sign extension of lo_q's top
        // bit
        let lo_q = (m2 << 32) | (m1 >> 32);
        let sext = if (lo_q >> 63) == 1 { -1i64 } else { 0i64 };
        let mid = ((m2 >> 32) as u32) as i32 as i64;
        if hi == sext && mid == sext {
            Fix::from_raw(lo_q as i64)
        } else if hi < 0 {
            Fix::MIN
        } else {
            Fix::MAX
        }
    }

    /// Converts from `f64`: round to nearest, ties to even; saturates at
    /// the Q127.128 limits; NaN maps to zero. Deterministic integer bit
    /// math, the [`Fix::from_f64`] rules generalized by +128 fractional
    /// bits.
    pub fn from_f64(v: f64) -> Wq2 {
        let bits = v.to_bits();
        let neg = (bits >> 63) != 0;
        let e = ((bits >> 52) & 0x7FF) as u32;
        let frac = bits & ((1u64 << 52) - 1);
        if e == 0x7FF {
            return if frac != 0 {
                Wq2::ZERO
            } else if neg {
                Wq2::MIN
            } else {
                Wq2::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-1074; scaled by 2^128 -> frac * 2^-946.
            (frac, -946i32)
        } else {
            // Normal: (frac | 2^52) * 2^(e - 1075); scaled by 2^128.
            (frac | (1u64 << 52), (e as i32) - 947)
        };
        round_shift_w256(mant, sh, neg)
    }

    /// Converts from `f32`, same rules as [`Wq2::from_f64`].
    pub fn from_f32(v: f32) -> Wq2 {
        let bits = v.to_bits();
        let neg = (bits >> 31) != 0;
        let e = (bits >> 23) & 0xFF;
        let frac = (bits & ((1u32 << 23) - 1)) as u64;
        if e == 0xFF {
            return if frac != 0 {
                Wq2::ZERO
            } else if neg {
                Wq2::MIN
            } else {
                Wq2::MAX
            };
        }
        let (mant, sh) = if e == 0 {
            // Subnormal: frac * 2^-149; scaled by 2^128 -> frac * 2^-21.
            (frac, -21i32)
        } else {
            // Normal: (frac | 2^23) * 2^(e - 150); scaled by 2^128.
            (frac | (1u64 << 23), (e as i32) - 22)
        };
        round_shift_w256(mant, sh, neg)
    }

    /// Exact conversion to `f64`, pure integer bit construction: the
    /// 53-bit significand is rounded from the 256-bit raw magnitude with
    /// round-to-nearest-ties-even, then the IEEE-754 pattern is assembled.
    /// The Q127.128 range (up to `2^127`) sits far inside the f64
    /// exponent range, so the conversion never saturates and every result
    /// is a normal number.
    pub fn to_f64(self) -> f64 {
        let (m3, m2, m1, m0, neg) = W256::mag(self.0);
        if m3 == 0 && m2 == 0 && m1 == 0 && m0 == 0 {
            return f64::from_bits(0);
        }
        // bit length: 193..=255 when m3 != 0, 129..=192 when m2 != 0,
        // 65..=128 when m1 != 0, else 1..=64
        let len: u32 = if m3 != 0 {
            256 - m3.leading_zeros()
        } else if m2 != 0 {
            192 - m2.leading_zeros()
        } else if m1 != 0 {
            128 - m1.leading_zeros()
        } else {
            64 - m0.leading_zeros()
        };
        // value = mag * 2^-128 in [2^(len-129), 2^(len-128)); unbiased
        // exponent = len - 129; biased = 1023 + len - 129 = 894 + len.
        let (e, frac) = if len <= 53 {
            // the magnitude is entirely in the low word and fits the
            // significand without rounding
            (894 + len, m0 << (53 - len))
        } else {
            let (m, gt, eq) = round_top53_256(m3, m2, m1, m0, len);
            // ties to even
            let m = if gt || (eq && (m & 1) == 1) { m + 1 } else { m };
            if m == 1u64 << 53 {
                // rounding carried into the next binade
                (895 + len, 0)
            } else {
                (894 + len, m & ((1u64 << 52) - 1))
            }
        };
        debug_assert!(e < 0x7FF, "wq2 to_f64 exponent out of range");
        f64::from_bits(((neg as u64) << 63) | ((e as u64) << 52) | frac)
    }

    /// Saturating negation: `-MIN == MAX` (the IEEE-754 negate analogue),
    /// every other value negates exactly.
    pub const fn neg(self) -> Wq2 {
        Wq2(W256::neg(self.0))
    }

    /// Saturating addition: `self + other`, clamped to the Q127.128 rails.
    /// Overflow is detected by the sign flip (`a` and `b` sharing a sign
    /// while the sum flips it), the same wrap semantics the 256-bit
    /// two's complement add gives.
    pub const fn add(self, o: Wq2) -> Wq2 {
        Wq2(W256::sat_add(self.0, o.0))
    }

    /// Saturating subtraction: `self - other`, clamped to the Q127.128
    /// rails. The wrapping 256-bit difference is exact whenever the true
    /// value fits; overflow clamps toward the minuend's sign — the same
    /// semantics as [`Wq::sub`], so `x - x == 0` for every `x`, including
    /// `MIN` (whose negation alone saturates to `MAX`).
    pub const fn sub(self, o: Wq2) -> Wq2 {
        Wq2(W256::sat_sub(self.0, o.0))
    }

    /// Saturating multiplication, rounded with the house rule
    /// (round-half-up toward +infinity): the exact 512-bit product of the
    /// two raw values is narrowed to Q127.128 with one half-up bump and
    /// clamped to the rails. Ties are possible: a product sitting exactly
    /// halfway between two grid points rounds up, toward +infinity.
    pub const fn mul(self, o: Wq2) -> Wq2 {
        let p = mul_w256_signed(self.0, o.0);
        let q = shr512_rnd(p, 128);
        // shr512_rnd saturates defensively on fit failure; the wrap corner
        // (product exactly at the rails after rounding) resolves the same
        // way Wq::mul does
        Wq2(q)
    }

    /// Saturating division, rounded with the house rule (round-half-up
    /// toward +infinity): the quotient `self * 2^128 / other` is computed
    /// on the exact 384-bit dividend by a 384-step restoring divider and
    /// narrowed with one half-up bump — a magnitude tie rounds up for
    /// positive quotients and down for negative ones, toward +infinity.
    /// Division by zero saturates instead of failing: a positive numerator
    /// clamps to [`Wq2::MAX`], a negative one to [`Wq2::MIN`] (the
    /// +-infinity analogue), and `0 / 0` maps to [`Wq2::ZERO`] exactly
    /// like NaN in [`Fix::from_f64`]. Quotients beyond the rails clamp
    /// too.
    pub const fn div(self, o: Wq2) -> Wq2 {
        let zero = self.0.is_zero();
        let ozero = o.0.is_zero();
        if ozero {
            if zero {
                return Wq2::ZERO;
            }
            // x / 0 rails by the numerator sign
            return if self.0.0 < 0 { Wq2::MIN } else { Wq2::MAX };
        }
        if zero {
            return Wq2::ZERO;
        }
        let (a3, a2, a1, a0, nneg) = W256::mag(self.0);
        let (b3, b2, b1, b0, dneg) = W256::mag(o.0);
        let neg = nneg != dneg;
        // restoring division over the exact dividend N = n * 2^128
        // (384 bits: the magnitude's words land at dividend words 2..5)
        let (q, r) = udiv384([0, 0, a0, a1, a2, a3], [b0, b1, b2, b3]);
        // the quotient magnitude must fit 256 bits (|a/b| < 2^127 keeps it
        // under 2^255); anything wider is a rail corner
        if q[8] != 0 || q[9] != 0 || q[10] != 0 || q[11] != 0 {
            return if neg { Wq2::MIN } else { Wq2::MAX };
        }
        // house tie fold, spelled on limbs so the remainder never
        // overflows: 2*rem >= d <=> rem >= (d+1)>>1 (the positive
        // quotient's tie rounds up) and 2*rem > d <=> rem >= (d>>1) + 1
        // (the negative quotient's tie rounds down — toward +infinity)
        let dl: [u32; 8] = [
            b0 as u32,
            (b0 >> 32) as u32,
            b1 as u32,
            (b1 >> 32) as u32,
            b2 as u32,
            (b2 >> 32) as u32,
            b3 as u32,
            (b3 >> 32) as u32,
        ];
        let mut half = [0u32; 8];
        let mut i = 0;
        while i < 7 {
            half[i] = (dl[i] >> 1) | (dl[i + 1] << 31);
            i += 1;
        }
        half[7] = dl[7] >> 1;
        let bump = if neg {
            mag8_ge(r, add1_limb8(half))
        } else {
            // (d + 1) >> 1 = (d >> 1) + (d & 1): d's bit 0 enters the sum
            if b0 & 1 == 1 {
                mag8_ge(r, add1_limb8(half))
            } else {
                mag8_ge(r, half)
            }
        };
        let mut qlo = ((q[1] as u64) << 32) | q[0] as u64;
        let mut qm1 = ((q[3] as u64) << 32) | q[2] as u64;
        let mut qm2 = ((q[5] as u64) << 32) | q[4] as u64;
        let mut qhi = ((q[7] as u64) << 32) | q[6] as u64;
        if bump {
            let (lo, ovf) = qlo.overflowing_add(1);
            qlo = lo;
            let (m1, ovf1) = qm1.overflowing_add(ovf as u64);
            qm1 = m1;
            let (m2, ovf2) = qm2.overflowing_add(ovf1 as u64);
            qm2 = m2;
            qhi = qhi.wrapping_add(ovf2 as u64);
        }
        // magnitude must stay under 2^255 (hi <= 2^63 - 1); wider saturates
        if qhi >= (1u64 << 63) {
            return if neg { Wq2::MIN } else { Wq2::MAX };
        }
        Wq2(W256::from_mag(qhi, qm2, qm1, qlo, neg))
    }

    /// Fused multiply-accumulate: `self * o + c` with the exact 512-bit
    /// product and the exact addend accumulated in the 512-bit register
    /// and one single round-half-up narrowing at the Q127.128 grid,
    /// saturating at the wide2 rails. The same single-rounding contract
    /// as [`Wq::fma`] at wide2 scale: bit-identical to
    /// `self.mul(o).add(c)` wherever the split form never clamps (the
    /// addend is an integer number of wide2 grid steps, so the two
    /// roundings compose exactly), correctly rounded wherever the true
    /// sum fits the type — the exact sum
    /// `a_raw * b_raw + c_raw * 2^128` is bounded by
    /// `2^510 + 2^383 < 2^511`, so nothing is rounded before the one
    /// half-up narrowing.
    ///
    /// ```
    /// use swmath::Wq2;
    /// // 1.5 * 2.0 + 0.25 == 3.25, exact at the wide2 grid
    /// let x = Wq2::from_f64(1.5).fma(Wq2::from_f64(2.0), Wq2::from_f64(0.25));
    /// assert_eq!(x, Wq2::from_f64(3.25));
    /// ```
    pub const fn fma(self, o: Wq2, c: Wq2) -> Wq2 {
        // exact 512-bit product at scale 2^256, exact addend c_raw * 2^128
        // at the same scale (|c_raw| < 2^255, the sign-extended shift never
        // truncates), exact sum bounded by 2^510 + 2^383 < 2^511
        let p = mul_w256_signed(self.0, o.0);
        let s = u512_add(p, w512_shl128(c.0));
        // one round-half-up narrowing of the exact sum; shr512_rnd's fit
        // check saturates defensively toward the sign, which here is the
        // documented rail fold (a rounded sum of exactly -2^255 is the
        // representable MIN and takes the fit path)
        Wq2(shr512_rnd(s, 128))
    }
}

/// Adds one to an 8-limb magnitude (the tie-fold half threshold).
pub(crate) const fn add1_limb8(mut h: [u32; 8]) -> [u32; 8] {
    let (l0, mut ov) = h[0].overflowing_add(1);
    h[0] = l0;
    let mut j = 1;
    while ov && j < 8 {
        let (lj, ovj) = h[j].overflowing_add(1);
        h[j] = lj;
        ov = ovj;
        j += 1;
    }
    h
}

impl Wq2 {
    /// Square root of `x`; correctly rounded for every non-negative input:
    /// the result is the nearest representable `Wq2` to the true `sqrt(x)`
    /// (max error < 0.5 ulp; a rounding tie is impossible — a tie would
    /// need `N - root^2 == root + 1/4`, impossible for integers, the same
    /// parity argument as [`crate::sqrt`]), and perfect-square inputs —
    /// dyadic squares like `4.0` — are returned exactly. Negative inputs,
    /// including [`Wq2::MIN`], return [`Wq2::ZERO`], the limit of `sqrt`
    /// at 0 from above.
    ///
    /// ```
    /// use swmath::{Fix, Wq, Wq2};
    /// assert_eq!(Wq2::ZERO.sqrt(), Wq2::ZERO);
    /// assert_eq!(Wq2::ONE.sqrt(), Wq2::ONE);
    /// assert_eq!(Wq2::from_fix(Fix::from_f64(2.25)).sqrt(), Wq2::from_fix(Fix::from_f64(1.5)));
    /// assert_eq!(Wq2::MIN.sqrt(), Wq2::ZERO); // the limit from above
    /// ```
    pub const fn sqrt(self) -> Wq2 {
        if self.0.0 < 0 || self.0.is_zero() {
            return Wq2::ZERO;
        }
        let (a3, a2, a1, a0, _) = W256::mag(self.0);
        // radicand N = raw * 2^128 = (a3, a2, a1, a0, 0, 0) as a 384-bit
        // integer: root < 2^192, rem <= 2 * root; bump iff rem > root
        let (c, r) = isqrt_w384(a3, a2, a1, a0, 0, 0);
        // rem (4 words) vs root (3 words, bit 192 and up zero): aligned at
        // bit 0, so the top comparison is r[3] against the root's implicit
        // zero word
        let gt = if r[3] != 0 {
            true
        } else if r[2] != c[2] {
            r[2] > c[2]
        } else if r[1] != c[1] {
            r[1] > c[1]
        } else {
            r[0] > c[0]
        };
        let (c0, c1, c2) = if gt {
            let (c0, ov0) = c[0].overflowing_add(1);
            let (c1, ov1) = c[1].overflowing_add(ov0 as u64);
            let c2 = c[2].wrapping_add(ov1 as u64);
            (c0, c1, c2)
        } else {
            (c[0], c[1], c[2])
        };
        // root < 2^192 fits the raw with hi = 0, m2 = root >> 128
        Wq2(W256(0, c2, c1, c0))
    }
}

impl PartialEq for Wq2 {
    fn eq(&self, o: &Wq2) -> bool {
        self.0.0 == o.0.0 && self.0.1 == o.0.1 && self.0.2 == o.0.2 && self.0.3 == o.0.3
    }
}

impl Eq for Wq2 {}

impl PartialOrd for Wq2 {
    fn partial_cmp(&self, o: &Wq2) -> Option<core::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Wq2 {
    fn cmp(&self, o: &Wq2) -> core::cmp::Ordering {
        // two's complement order = lexicographic over the word tuple
        (self.0.0, self.0.1, self.0.2, self.0.3).cmp(&(o.0.0, o.0.1, o.0.2, o.0.3))
    }
}

impl core::ops::Neg for Wq2 {
    type Output = Wq2;

    fn neg(self) -> Wq2 {
        Wq2::neg(self)
    }
}

/// The from-float narrowing into a 256-bit raw: round-half-even at the
/// Q127.128 grid, saturating, mirrors `wq::round_shift_w128` +64 bits.
const fn round_shift_w256(mant: u64, sh: i32, neg: bool) -> Wq2 {
    if sh >= 0 {
        // overflow iff mant * 2^sh >= 2^255 <=> mant >= 2^(255 - sh)
        // (mant < 2^54, so only sh >= 202 with a wide-enough mant can hit)
        let over = if sh > 255 {
            true
        } else if sh >= 202 {
            mant >= (1u64 << (255 - sh))
        } else {
            false
        };
        if over {
            return if neg { Wq2::MIN } else { Wq2::MAX };
        }
        // fits: the raw is mant * 2^sh, below 2^255
        let (hi, m2, m1, lo) = if sh == 0 {
            (0u64, 0u64, 0u64, mant)
        } else if sh < 64 {
            (0u64, mant >> (64 - sh), 0, mant << sh)
        } else if sh < 128 {
            let k = sh - 64;
            (0u64, mant >> (128 - sh), mant << k, 0)
        } else if sh < 192 {
            let k = sh - 128;
            (mant >> (192 - sh), mant << k, 0, 0)
        } else {
            let k = sh - 192;
            (mant << k, 0, 0, 0)
        };
        return Wq2(W256::from_mag(hi, m2, m1, lo, neg));
    }
    let k = (-(sh as i64)) as u32;
    // mant < 2^54: k >= 54 means the value is below half a raw step
    if k >= 54 {
        return Wq2::ZERO;
    }
    let q0 = mant >> k;
    let rem = mant & ((1u64 << k) - 1);
    let half = 1u64 << (k - 1);
    let q0 = if rem > half || (rem == half && (q0 & 1) == 1) {
        q0 + 1
    } else {
        q0
    };
    Wq2(W256::from_mag(0, 0, 0, q0, neg))
}

/// Rounds the 256-bit magnitude `(m3, m2, m1, m0)` to its top `53` bits.
/// Returns the truncated significand plus two flags: the dropped
/// remainder is greater than half, or exactly half (the caller folds in
/// the ties-to-even rule). `len > 53`, `k = len - 53` dropped bits.
const fn round_top53_256(m3: u64, m2: u64, m1: u64, m0: u64, len: u32) -> (u64, bool, bool) {
    if len <= 64 {
        // everything in m0, k <= 63
        let k = len - 53;
        let m = m0 >> k;
        let rem = m0 & ((1u64 << k) - 1);
        let half = 1u64 << (k - 1);
        return (m, rem > half, rem == half);
    }
    if len <= 128 {
        // the significand spans m1/m0; the dropped region covers all of
        // the words below the window (m0 only) — mirrors round_top53
        let hlen = len - 64;
        if hlen >= 53 {
            let drop = hlen - 53; // 0..=11
            let m = m1 >> drop;
            let rem_hi = m1 & ((1u64 << drop) - 1);
            if drop == 0 {
                return (m, m0 > (1u64 << 63), m0 == (1u64 << 63));
            }
            let half2 = 1u64 << (drop - 1); // half = half2 * 2^64
            let gt = rem_hi > half2 || (rem_hi == half2 && m0 > 0);
            let eq = rem_hi == half2 && m0 == 0;
            return (m, gt, eq);
        }
        // hlen < 53: m takes hlen bits from m1 and (53 - hlen) from m0's
        // top; the dropped region (k = hlen + 11 <= 63 bits) covers m0's
        // low k bits only — the compare must use the MASKED remainder,
        // not the full word (the full word carries significand bits,
        // which would bias every value in this band upward)
        let m = (m1 << (53 - hlen)) | (m0 >> (11 + hlen));
        let rem = m0 & ((1u64 << (11 + hlen)) - 1);
        let half = 1u64 << (hlen + 11 - 1);
        return (m, rem > half, rem == half);
    }
    if len <= 192 {
        // the significand spans m2/m1/m0
        let hlen = len - 128;
        if hlen >= 53 {
            let drop = hlen - 53; // 0..=11
            let m = m2 >> drop;
            let rem_hi = m2 & ((1u64 << drop) - 1);
            if drop == 0 {
                // half = 2^191 = m1's top bit; the low 128 bits are (m1, m0)
                let gt = m1 > (1u64 << 63) || (m1 == (1u64 << 63) && m0 > 0);
                let eq = m1 == (1u64 << 63) && m0 == 0;
                return (m, gt, eq);
            }
            let half2 = 1u64 << (drop - 1); // half = half2 * 2^192
            let gt = rem_hi > half2
                || (rem_hi == half2 && (m1 > 0 || m0 > 0));
            let eq = rem_hi == half2 && m1 == 0 && m0 == 0;
            return (m, gt, eq);
        }
        // hlen < 53: m takes hlen bits from m2 and (53 - hlen) from m1's
        // top; the dropped region (k = hlen + 75, 76..=127 bits) covers
        // all of m0 and m1's low (hlen + 11) bits
        let m = (m2 << (53 - hlen)) | (m1 >> (11 + hlen));
        let rem1 = m1 & ((1u64 << (11 + hlen)) - 1);
        let half = 1u64 << (hlen + 11 - 1); // k = hlen + 75 <= 127
        let gt = rem1 > half || (rem1 == half && m0 > 0);
        let eq = rem1 == half && m0 == 0;
        return (m, gt, eq);
    }
    // len > 192: the significand spans m3/m2/m1
    let hlen = len - 192;
    if hlen >= 53 {
        let drop = hlen - 53; // 0..=10
        let m = m3 >> drop;
        let rem_hi = m3 & ((1u64 << drop) - 1);
        if drop == 0 {
            // half = 2^255 - 53 = 2^191·... = m2's top bit; the low
            // 192 bits are (m2, m1, m0)
            let gt = m2 > (1u64 << 63)
                || (m2 == (1u64 << 63) && (m1 > 0 || m0 > 0));
            let eq = m2 == (1u64 << 63) && m1 == 0 && m0 == 0;
            return (m, gt, eq);
        }
        let half2 = 1u64 << (drop - 1); // half = half2 * 2^256
        let gt = rem_hi > half2
            || (rem_hi == half2 && (m2 > 0 || m1 > 0 || m0 > 0));
        let eq = rem_hi == half2 && m2 == 0 && m1 == 0 && m0 == 0;
        return (m, gt, eq);
    }
    // hlen < 53: m takes hlen bits from m3 and (53 - hlen) from m2's top;
    // the dropped region (k = hlen + 139, 140..=191 bits) covers all of
    // m0, m1 and m2's low (hlen + 11) bits
    let m = (m3 << (53 - hlen)) | (m2 >> (11 + hlen));
    let rem2 = m2 & ((1u64 << (11 + hlen)) - 1);
    let half = 1u64 << (hlen + 11 - 1); // k = hlen + 139 <= 191
    let gt = rem2 > half || (rem2 == half && (m1 > 0 || m0 > 0));
    let eq = rem2 == half && m1 == 0 && m0 == 0;
    (m, gt, eq)
}

#[cfg(test)]
mod tests {
    use super::Wq2;
    use crate::fix::Fix;
    use crate::wq::Wq;

    const fn const_wrapped() -> Wq2 {
        // const-eval: the whole arithmetic layer must build at compile time
        Wq2::from_bits(0, 3, 0, 0).mul(Wq2::from_bits(0, 2, 0, 0))
    }

    #[test]
    fn const_eval() {
        let a = const_wrapped();
        assert_eq!((a.hi(), a.m2(), a.m1(), a.lo()), (0, 6, 0, 0)); // 3.0 * 2.0 = 6.0
    }

    #[test]
    fn word_round_trip() {
        let a = Wq2::from_bits(-7, 12, 34, 56);
        assert_eq!((a.hi(), a.m2(), a.m1(), a.lo()), (-7, 12, 34, 56));
        assert_eq!(Wq2::ZERO.hi(), 0);
        assert_eq!(Wq2::ONE.m2(), 1); // 2^128 = 1.0 lives in the m2 word
        assert_eq!(Wq2::MIN.hi(), i64::MIN);
        assert_eq!(Wq2::MAX.hi(), i64::MAX);
    }

    #[test]
    fn wq_round_trip() {
        // from_wq is exact for every word pair incl. both rails
        for &(hi, lo) in &[
            (0i64, 0u64),
            (0, 1),
            (1, 0),
            (-1, 0),
            (i64::MAX, u64::MAX),
            (i64::MIN, 0),
            (42, 7),
            (-42, 7),
        ] {
            let v = Wq::from_bits(hi, lo);
            let w = Wq2::from_wq(v);
            assert_eq!((w.m2(), w.m1(), w.lo()), (hi as u64, lo, 0));
            assert_eq!(w.to_wq(), v);
        }
    }

    #[test]
    fn to_wq_rounding() {
        // half-up at the Q63.64 boundary: raw 2^64 (half a Wq ulp) bumps up
        let a = Wq2::from_bits(0, 0, 0, 1u64 << 63); // 2^-64 * 0.5
        assert_eq!(a.to_wq(), Wq::from_bits(0, 1));
        // just below half stays
        let b = Wq2::from_bits(0, 0, 0, (1u64 << 63) - 1);
        assert_eq!(b.to_wq(), Wq::from_bits(0, 0));
        // the MAX corner resolves to Wq::MAX (not the wrapped negative)
        assert_eq!(Wq2::MAX.to_wq(), Wq::MAX);
        assert_eq!(Wq2::MIN.to_wq(), Wq::MIN);
    }

    #[test]
    fn fix_round_trip() {
        let v = Fix::from_f64(1.2345678);
        let w = Wq2::from_fix(v);
        assert_eq!(w.to_fix(), v);
        assert_eq!(Wq2::MAX.to_fix(), Fix::MAX);
        assert_eq!(Wq2::MIN.to_fix(), Fix::MIN);
    }

    #[test]
    fn from_f64_basics() {
        assert_eq!(Wq2::from_f64(0.0), Wq2::ZERO);
        assert_eq!(Wq2::from_f64(1.0), Wq2::ONE);
        assert_eq!(Wq2::from_f64(-1.0), -Wq2::ONE);
        assert_eq!(Wq2::from_f64(f64::NAN), Wq2::ZERO);
        assert_eq!(Wq2::from_f64(f64::INFINITY), Wq2::MAX);
        assert_eq!(Wq2::from_f64(f64::NEG_INFINITY), Wq2::MIN);
        assert_eq!(Wq2::from_f64(2.25).to_f64(), 2.25);
    }

    #[test]
    fn to_f64_round_trip() {
        // exact only while the raw carries >= 53 bits, i.e. |v| >= 2^-75:
        // a fixed-point grid's relative precision DEGRADES toward zero
        // (1e-30 has ~28 raw bits, coarser than the f64 significand — the
        // conversion still lands within one raw step, but not on the
        // original f64)
        for v in [0.5f64, 1.0, -2.75, 1234.5678, 1e30, -1e-20, 2f64.powi(-74)] {
            let w = Wq2::from_f64(v);
            assert_eq!(w.to_f64(), v);
        }
        // and the small-value contract: within one raw step (2^-128) of
        // the true value
        let w = Wq2::from_f64(-1e-30);
        let back = w.to_f64();
        assert!((back - -1e-30).abs() <= 2f64.powi(-128) + f64::EPSILON);
    }

    #[test]
    fn add_sub_rails() {
        assert_eq!(Wq2::MAX.add(Wq2::ONE), Wq2::MAX);
        assert_eq!(Wq2::MIN.sub(Wq2::ONE), Wq2::MIN);
        assert_eq!(Wq2::MIN.add(Wq2::MIN), Wq2::MIN);
        assert_eq!(Wq2::MAX.add(Wq2::MAX), Wq2::MAX);
        assert_eq!(Wq2::ONE.sub(Wq2::ONE), Wq2::ZERO);
        assert_eq!(Wq2::MIN.sub(Wq2::MIN), Wq2::ZERO); // exact, no clamp
        assert_eq!(Wq2::ONE.add(Wq2::ONE).m2(), 2);
        assert_eq!(Wq2::ONE.neg(), -Wq2::ONE);
        assert_eq!(Wq2::MIN.neg(), Wq2::MAX); // the IEEE negate analogue
    }

    #[test]
    fn mul_exact_and_tie() {
        // 2.0 * 3.0 = 6.0 exact
        let p = Wq2::from_bits(0, 2, 0, 0).mul(Wq2::from_bits(0, 3, 0, 0));
        assert_eq!((p.hi(), p.m2(), p.m1(), p.lo()), (0, 6, 0, 0));
        // raw 3 * 0.5 = raw 1.5 -> round-half-up -> raw 2 (the generator's
        // tie anchor)
        let t = Wq2::from_bits(0, 0, 0, 3).mul(Wq2::from_bits(0, 0, 1u64 << 63, 0));
        assert_eq!(t, Wq2::from_bits(0, 0, 0, 2));
        // rails: MIN * -1 == MAX (the product 2^255 saturates), MAX * MAX
        // clamps to MAX
        assert_eq!(Wq2::MIN.mul(-Wq2::ONE), Wq2::MAX);
        assert_eq!(Wq2::MAX.mul(Wq2::MAX), Wq2::MAX);
        assert_eq!(Wq2::ZERO.mul(Wq2::MAX), Wq2::ZERO);
    }

    #[test]
    fn div_exact_ties_and_rails() {
        // 6.0 / 3.0 = 2.0 exact
        let q = Wq2::from_bits(0, 6, 0, 0).div(Wq2::from_bits(0, 3, 0, 0));
        assert_eq!((q.hi(), q.m2(), q.m1(), q.lo()), (0, 2, 0, 0));
        // the generator's tie anchor: raw 1 / 2.0 -> raw 0.5, half-up -> raw 1
        let t = Wq2::from_bits(0, 0, 0, 1).div(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!(t, Wq2::from_bits(0, 0, 0, 1));
        // the negative tie rounds the magnitude DOWN (toward +infinity):
        // -raw 1 / 2.0 -> -0.5 -> -0 == 0
        let tn = Wq2::from_bits(0, 0, 0, 1).neg().div(Wq2::from_bits(0, 2, 0, 0));
        assert_eq!(tn, Wq2::ZERO);
        // x / 0 rails by the numerator sign; 0 / 0 is zero
        assert_eq!(Wq2::ONE.div(Wq2::ZERO), Wq2::MAX);
        assert_eq!(Wq2::ONE.neg().div(Wq2::ZERO), Wq2::MIN);
        assert_eq!(Wq2::ZERO.div(Wq2::ZERO), Wq2::ZERO);
        // quotients beyond the rails clamp
        assert_eq!(Wq2::MAX.div(Wq2::from_bits(0, 0, 0, 1)), Wq2::MAX);
        assert_eq!(Wq2::MIN.div(Wq2::from_bits(0, 0, 0, 1)), Wq2::MIN);
    }

    #[test]
    fn sqrt_goldens() {
        assert_eq!(Wq2::ZERO.sqrt(), Wq2::ZERO);
        assert_eq!(Wq2::ONE.sqrt(), Wq2::ONE);
        assert_eq!(Wq2::MIN.sqrt(), Wq2::ZERO);
        assert_eq!(Wq2::from_f64(2.25).sqrt(), Wq2::from_f64(1.5)); // perfect square
        // the generator's correctly-rounded anchor for sqrt(2.0)
        let r2 = Wq2::from_f64(2.0).sqrt();
        assert_eq!(
            (r2.hi(), r2.m2(), r2.m1(), r2.lo()),
            (0, 1, 7640891576956012808, 12896923290648804670)
        );
        assert_eq!(Wq2::from_f64(4.0).sqrt(), Wq2::from_f64(2.0));
        assert_eq!(Wq2::from_f64(9.0).sqrt(), Wq2::from_f64(3.0));
    }

    #[test]
    fn fma_single_rounding() {
        // 1.5 * 2.0 + 0.25 == 3.25, exact at the wide2 grid
        let r = Wq2::from_f64(1.5).fma(Wq2::from_f64(2.0), Wq2::from_f64(0.25));
        assert_eq!(r, Wq2::from_f64(3.25));
        // identical to the split form wherever the split never clamps
        let (a, b, c) = (Wq2::from_f64(1.234), Wq2::from_f64(-9.876), Wq2::from_f64(3.5));
        assert_eq!(a.fma(b, c), a.mul(b).add(c));
        // the fma keeps the exact 512-bit product across the rail: the
        // product alone clamps to MAX, but with the addend MIN + 1 raw the
        // exact sum ((2^255 - 1) * 2 - 2^255 + 1) lands ON MAX exactly,
        // while the split form (clamped mul, then add) collapses to 0
        let c = Wq2::from_bits(i64::MIN, 0, 0, 1); // MIN + 1 raw
        let p = Wq2::MAX.fma(Wq2::from_bits(0, 2, 0, 0), c);
        assert_eq!(p, Wq2::MAX);
        assert_eq!(Wq2::MAX.mul(Wq2::from_bits(0, 2, 0, 0)).add(c), Wq2::ZERO);
    }

    #[test]
    fn ordering_and_neg() {
        assert!(Wq2::MIN < Wq2::ZERO);
        assert!(Wq2::ZERO < Wq2::ONE);
        assert!(Wq2::ONE <= Wq2::ONE);
        assert!(Wq2::MAX > Wq2::ONE);
        assert_eq!((-Wq2::ONE).lo(), Wq2::ONE.lo());
        assert_eq!((-Wq2::ONE).m2(), u64::MAX); // -1.0 = (hi=-1, m2=MAX, ...)
    }
}
