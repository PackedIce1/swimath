#!/usr/bin/env python3
"""
swmath coefficient generator: minimax (Chebyshev) polynomials for sin/cos on
[-pi/4, pi/4], quantized to 64-bit integer fixed point.

Representation contract (mirrored 1:1 by the Rust crate):
  - I/O and storage type: i64 "raw" repr, value = raw * 2^-32  (Q31.32)
  - coefficients stored as i64, value = raw * 2^-62       (Q1.62)
  - intermediate products use 128-bit integers (i128 in Rust)
  - every narrowing shift is arithmetic with round-half-up (toward +infinity):
        rnd(v, s) == (v + (1 << (s-1))) >> s      [Python >> floors == Rust >>]

Outputs (under /home/z/my-project/download/swmath/):
  src/consts.rs               quantized constants (i64 literals)
  tests/golden.rs             exact golden vectors + ulp audit table
  codegen/gen_sin_coeffs.py   copy of this script

The integer simulator below is an exact mirror of the Rust pipeline, so the
golden vectors produced here are bit-exact expectations for every platform.
"""
import math
import os
import random
import shutil
import sys

from mpmath import mp, mpf, pi
from mpmath import sin as msin, cos as mcos, tan as mtan
from mpmath import asin as masin, acos as macos, atan as matan, atan2 as matan2
from mpmath import sqrt as msqrt
from mpmath import exp as mexp, log as mlog

try:
    from mpmath import chebyfit
except ImportError:  # older layouts
    from mpmath.calculus.approximation import chebyfit

mp.dps = 60

OUT = "/home/z/my-project/download/swmath"
A32 = 1 << 32          # Q31.32 scale
CS = 1 << 62           # coefficient scale (Q1.62)

random.seed(20261130)


def rnd(v, s):
    """Arithmetic shift right by s with round-half-up (toward +inf)."""
    return (v + (1 << (s - 1))) >> s


def q62(c):
    """Quantize a real coefficient to its Q1.62 integer repr (round-half-up)."""
    return int(mp.floor(c * CS + mpf('0.5')))


def _horner(coeffs, x):
    p = mpf(0)
    for c in reversed(coeffs):
        p = p * x + c
    return p


def _clenshaw(coeffs, y):
    b1 = b2 = mpf(0)
    for c in reversed(coeffs[1:]):
        b1, b2 = 2 * y * b1 - b2 + c, b1
    return coeffs[0] + y * b1 - b2


def _poly_mul(A, B):
    out = [mpf(0)] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            out[i + j] += a * b
    return out


def _poly_sub(A, B):
    n = max(len(A), len(B))
    return [(A[i] if i < len(A) else mpf(0)) - (B[i] if i < len(B) else mpf(0))
            for i in range(n)]


def _cheb_to_monomial(coeffs, a, b):
    """Convert Chebyshev-basis coeffs (over mapped y=(2x-a-b)/(b-a)) to monomial in x."""
    from math import comb
    N = len(coeffs)
    T = [[mpf(1)], [mpf(0), mpf(1)]]
    for i in range(2, N):
        T.append(_poly_sub(_poly_mul([mpf(0), 2 * mpf(1)], T[i - 1]), T[i - 2]))
    p = [mpf(0)] * N
    for i, c in enumerate(coeffs):
        for j, t in enumerate(T[i]):
            p[j] += c * t
    s, d = a + b, b - a
    out = [mpf(0)] * N
    for j in range(N):
        if p[j] == 0:
            continue
        for k in range(j + 1):
            out[k] += p[j] * mpf(comb(j, k)) * (mpf(2) ** k) * ((-s) ** (j - k)) / (d ** j)
    return out


def _worst(g, f, a, b, npts=121):
    worst = mpf(0)
    for k in range(npts):
        x = a + (b - a) * (mpf(k) + mpf('0.5')) / npts
        worst = max(worst, abs(g(x) - f(x)))
    return worst


def fit(f, a, b, n):
    """Minimax fit of f on [a,b] by a degree n-1 polynomial, returned in
    monomial basis (ascending). Identifies chebyfit's basis empirically."""
    coeffs, err = chebyfit(f, [a, b], n, error=True)
    coeffs = [mpf(c) for c in coeffs]
    y = lambda x: (2 * x - (a + b)) / (b - a)
    cand = [(coeffs, False), (list(reversed(coeffs)), False),
            (coeffs, True), (list(reversed(coeffs)), True)]
    scored = []
    for cs, cheb in cand:
        g = (lambda x: _clenshaw(cs, y(x))) if cheb else (lambda x: _horner(cs, x))
        scored.append((_worst(g, f, a, b), cs, cheb))
    scored.sort(key=lambda t: t[0])
    worst, cs, cheb = scored[0]
    assert worst <= err + mpf('1e-48'), ("basis check failed", worst, err)
    if cheb:
        cs = _cheb_to_monomial(cs, a, b)
        assert _worst(lambda x: _horner(cs, x), f, a, b) <= err + mpf('1e-40'), \
            "monomial conversion failed"
    return cs, err


# ---------------------------------------------------------------- constants

def build_pi_constants():
    # pi/2 truncated at 128 fractional bits (four 32-bit limbs):
    #   pi/2 = HP0*2^-32 + HP1*2^-64 + HP2*2^-96 + HP3*2^-128 + eps,  eps in [0, 2^-128)
    # with |n| <= 2^31*2/pi the reduction tail error n*eps < 2^-97.
    B = int(mp.floor((pi / 2) * (1 << 128)))
    hp0 = B >> 96
    hp1 = (B >> 64) & 0xFFFFFFFF
    hp2 = (B >> 32) & 0xFFFFFFFF
    hp3 = B & 0xFFFFFFFF
    assert 0 < hp0 < (1 << 33)   # value hp0*2^-32 < 2, fits Q31.32 with room
    # 2/pi ROUNDED at 192 fractional bits (six 32-bit limbs, little-endian).
    # Used only for the quadrant count n = round_half_up(x*2/pi), computed
    # from the EXACT 64x192-bit product X*B192 (Payne-Hanek style): the
    # constant's own error is |x|*2^-193 <= 2^-162, ~69 bits below the
    # closest half-integer approach found by the convergent search
    # (see ph_worst), so n is correctly rounded for every i64 input.
    B2 = int(mp.floor((2 / pi) * (1 << 192) + mpf('0.5')))
    assert 0 < B2 < (1 << 192)
    ph = tuple((B2 >> (32 * i)) & 0xFFFFFFFF for i in range(6))
    assert ph[5] != 0 and (B2 >> 192) == 0
    return (hp0, hp1, hp2, hp3), ph, B2


(HP0, HP1, HP2, HP3), (PH0, PH1, PH2, PH3, PH4, PH5), B192 = build_pi_constants()


def build_exp_constants():
    # ln2 truncated at 128 fractional bits (four 32-bit limbs, like HP):
    #   ln2 = LN2_0*2^-32 + LN2_1*2^-64 + LN2_2*2^-96 + LN2_3*2^-128 + eps,
    # eps in [0, 2^-128); with |k| <= 35 the exp reduction tail k*eps < 2^-123.
    Bl = int(mp.floor(mlog(2) * (1 << 128)))
    ln2_0 = Bl >> 96
    ln2_1 = (Bl >> 64) & 0xFFFFFFFF
    ln2_2 = (Bl >> 32) & 0xFFFFFFFF
    ln2_3 = Bl & 0xFFFFFFFF
    assert 0 < ln2_0 < (1 << 32)
    # log2(e) ROUNDED at 128 fractional bits (five 32-bit limbs,
    # little-endian) for the octave count k = round_half_up(x*log2(e)) via
    # the EXACT 64x128-bit product V*LOG2E -- same scheme as the trig
    # PH_LIMBS path, no truncation error enters the product. The constant's
    # error contributes |x|*2^-129 <= 2^-125 in x*log2(e) units; the codegen
    # pins the nearest integer to every in-domain half-integer target
    # (exp_k_targets) and reports the actual closest approach as the margin.
    Be = int(mp.floor((1 / mlog(2)) * (1 << 128) + mpf('0.5')))
    assert 0 < Be < (1 << 129)
    limbs = tuple((Be >> (32 * i)) & 0xFFFFFFFF for i in range(5))
    assert limbs[4] == 1            # log2(e)*2^128 in [2^128, 2^129)
    # ln2 rounded at 2^-62 for log()'s octave term k*ln2: |k| <= 30, so the
    # quantization error |k|*2^-63 <= 2^-58 sits ~25 bits below the final ulp.
    ln2_62 = int(mp.floor(mlog(2) * (1 << 62) + mpf('0.5')))
    return (ln2_0, ln2_1, ln2_2, ln2_3), limbs, ln2_62, Be


(LN2_0, LN2_1, LN2_2, LN2_3), (EL0, EL1, EL2, EL3, EL4), LN2_62, LOG2E_128 = \
    build_exp_constants()

# exp saturates outside |x| = 24: e^24*2^32 > 2^63 (i64 overflow) and
# e^-24*2^32 < 0.5 (rounds to exact zero); inside the rails |k| <= 35 keeps
# every intermediate product inside i64.
EXP_SAT_HI = 24 * A32
EXP_SAT_LO = -24 * A32


# ---------------------------------------------------------------- simulator

class Poly:
    """Ascending monomial coefficients + their Q1.62 reprs."""
    def __init__(self, name, coefs):
        self.name = name
        self.raw = coefs
        self.repr = [q62(c) for c in coefs]
        for c, r in zip(coefs, self.repr):
            assert abs(c) < 2 and abs(r) < (1 << 63), (name, c, r)  # repr fits i64
        self.quant_err = max(abs(mpf(r) / CS - c) for r, c in zip(self.repr, coefs))


def poly_eval(T, r, p, mul_by_r):
    """Horner in t=r^2 on Q1.62 reprs, 128-bit intermediate products.
    Returns (rounded, pre): the Q31.32 result and the UNROUNDED value --
    sin path: r*A at 2^-94 scale (value sin(r)*2^94);
    cos path: A at 2^-62 scale (value cos(r)*2^62). The unrounded forms
    feed tan's extended-precision division."""
    rep = p.repr
    H = rep[-1]
    for c in reversed(rep[1:-1]):
        prod = T * H
        # bound: T < 2^64 (atan feeds t = u^2 up to (2^32-1)^2) and |H| < 2^62.1,
        # so |prod| < 2^126.1 -- still exact bignum math here and < 2^127 in the
        # Rust Wide path (hi < 2^63); sin/cos stay below 2^124.8.
        assert abs(prod) < (1 << 127), "Horner product out of range"
        H = c + rnd(prod, 64)
    A = rep[0] + rnd(T * H, 64)
    assert abs(A) < (1 << 63), "accumulator out of range"
    if mul_by_r:
        pre = r * A
        return rnd(pre, 62), pre
    return rnd(A, 30), A


I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)


def ph_n(X):
    """Exact quadrant count n = round_half_up(x*2/pi) for the raw magnitude X
    (0 <= X <= 2^63). Payne-Hanek style: X times the 192-fractional-bit 2/pi
    constant is an EXACT integer product (bignum here, 32-bit-limb schoolbook
    in Rust); the integer part sits in bits 224.. and the half-up bump is
    decided by the remainder against 2^224. The constant error contributes
    |x|*2^-193 <= 2^-162 -- far below the closest half-integer approach
    (audited by ph_worst), so this n is correctly rounded for every input."""
    prod = X * B192
    q = prod >> 224
    rem = prod & ((1 << 224) - 1)
    return q + (1 if 2 * rem >= (1 << 224) else 0)


def old_n_sim(X):
    """The pre-PH quadrant count (two 64-fractional-bit limbs of 2/pi,
    truncated, one-sided error) -- kept only to demonstrate the misrounding
    window the PH path removes."""
    prod = X * 2734261102 + rnd(X * 1313084713, 32)
    return rnd(prod, 64)


def reduce_sim(V):
    """Shared argument reduction on the magnitude (exact mirror of Rust).
    Returns (n, r, neg, r_neg): quadrant n >= 0, reduced argument r (Q31.32,
    |r| <= pi/4 + eps), the sign bit of the input, and the sign of the
    UNROUNDED reduced argument (R64 < 0). r_neg is needed by tan at its
    poles, where r itself rounds to 0 and the approach direction is lost."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    neg = V < 0
    X = -V if neg else V                      # magnitude repr, <= 2^63 (exact, incl. i64::MIN)

    # n = round_half_up(x * 2/pi), exact via the 192-bit constant
    n = ph_n(X)

    # r = x - n*(pi/2), exact in two steps (96 fractional bits of pi/2, tail < 2^-97*n)
    r_hi = X - n * HP0                        # = (x - n*pi/2_hi) * 2^32, exact
    assert abs(r_hi) < (1 << 33), "r_hi out of range"
    R64 = (r_hi << 32) - n * HP1 - rnd(n * HP2, 32) - rnd(n * HP3, 64)   # r * 2^64
    assert abs(R64) < (1 << 66), "R64 out of range"
    r_neg = R64 < 0
    r = rnd(R64, 32)                          # Q31.32 reduced argument
    assert abs(r) < int(0.80 * A32) + 8, "reduced argument outside poly interval"
    assert abs(R64) < (1 << 64), "R64 out of range"
    return n, r, neg, R64


def sim_sin(V, sin_p, cos_p):
    n, r, neg, R64 = reduce_sim(V)
    T = r * r
    assert abs(T) < (1 << 126), "t out of range"
    v, _ = poly_eval(T, r, sin_p, mul_by_r=True)
    w, _ = poly_eval(T, r, cos_p, mul_by_r=False)
    q = n & 3
    res = v if q == 0 else w if q == 1 else (-v if q == 2 else -w)
    return -res if neg else res


def sim_cos(V, sin_p, cos_p):
    n, r, neg, R64 = reduce_sim(V)
    T = r * r
    assert abs(T) < (1 << 126), "t out of range"
    v, _ = poly_eval(T, r, sin_p, mul_by_r=True)
    w, _ = poly_eval(T, r, cos_p, mul_by_r=False)
    q = n & 3
    # cos(n*pi/2 + r): 0 -> cos r, 1 -> -sin r, 2 -> -cos r, 3 -> sin r
    res = w if q == 0 else (-v if q == 1 else (-w if q == 2 else v))
    return res                                # even function: sign never applied


def sat_i64(qmag, negative):
    """Saturate a non-negative magnitude to the i64 range with a sign."""
    if negative:
        return -min(qmag, 1 << 63)            # i64::MIN = -2^63
    return min(qmag, I64_MAX)


def tan_div(num, den, neg):
    """floor((2*num + den) / (2*den)) -- round-half-up of num/den -- with
    i64 saturation; the input sign bit `neg` is folded into the saturation
    sign (never negate after saturating). den != 0."""
    M = 2 * num + den
    D = 2 * den
    if D < 0:                                 # floor(M/D) invariant under negating both
        M, D = -M, -D
    if M < 0:                                 # floor(M/D) = -ceil(|M|/D), NOT -floor(|M|/D)
        qmag = (-M + D - 1) // D
        q_neg = True
    else:
        qmag = M // D
        q_neg = False
    return sat_i64(qmag, q_neg != neg)


def sim_tan(V, sin_p, cos_p):
    """tan(x) = tan(r) for even n, -cot(r_true) for odd n, where r_true is
    the UNROUNDED reduced argument (R64). Both parities build extended-
    precision sin/cos of the true reduced argument at 2^-62 scale (so every
    intermediate fits i64, exactly like the Rust code):
      s62 = sin(r)*2^62 (unrounded product, shifted)
      c_A = cos(r)*2^62 (unrounded Horner accumulator)
      s_ext = s62 + r_lo*cos(r),  c_ext = c_A - r_lo*sin(r)   (first order)
    then tan = s_ext/c_ext (even n) or -c_ext/s_ext (odd n), rounded
    half-up, saturating at the i64 limits (poles and |tan| overflow)."""
    n, r, neg, R64 = reduce_sim(V)
    T = r * r
    assert abs(T) < (1 << 126), "t out of range"
    _, s_pre = poly_eval(T, r, sin_p, mul_by_r=True)         # sin(r)*2^94
    c_rounded, c_A = poly_eval(T, r, cos_p, mul_by_r=False)  # cos(r)*2^62
    s62 = rnd(s_pre, 32)                     # sin(r)*2^62, |s62| < 2^61.5
    r_lo = R64 - r * A32                     # sub-ulp residue * 2^32, |r_lo| < 2^32
    assert abs(r_lo) < (1 << 32), "r_lo out of range"
    corr_s = rnd(r_lo * c_A, 64)             # r_lo*cos(r) in 2^-62 units
    corr_c = rnd(r_lo * s62, 64)             # r_lo*sin(r) in 2^-62 units
    s_ext = s62 + corr_s                     # sin(r_true)*2^62, |s_ext| < 2^61.5
    c_ext = c_A - corr_c                     # cos(r_true)*2^62, |c_ext| <= 2^62
    assert abs(s_ext) < (1 << 62) and abs(c_ext) <= (1 << 62), "ext out of range"
    if (n & 1) == 0:
        # tan = s/c:  (s_ext*2^-62)*2^32 / (c61*2^-61) = s_ext*2^31 / c61
        return tan_div(s_ext * (1 << 31), rnd(c_ext, 1), neg)
    # tan = -c/s:  -(c_ext*2^-62)*2^32 / (s_ext*2^-62) = -c_ext*2^32 / s_ext
    return tan_div(-c_ext * (1 << 32), s_ext, neg)


def exp_k_sim(V):
    """k = round_half_up(x * log2(e)) from the EXACT 64x128-bit product
    V*LOG2E/2^160 (mirror of the Rust mul_2x5 limb path: integer part in
    bits 160.., half-up bump from the remainder against 2^160). A rounding
    tie would make log2(e) rational, so it cannot occur; rounding the
    magnitude and flipping the sign is then exact."""
    neg = V < 0
    X = -V if neg else V
    prod = X * LOG2E_128
    q = prod >> 160
    rem = prod & ((1 << 160) - 1)
    k = q + (1 if 2 * rem >= (1 << 160) else 0)
    return -k if neg else k


def sim_exp(V, rep):
    """Exact mirror of the Rust exp(): saturation rails at |x| = 24, exact
    octave count k, r = x - k*ln2 against the 128-fractional-bit constant
    (tail < 2^-123), minimax Horner-in-r at Q1.62, power-of-two scaling by
    k with one final round-half-up."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    if V >= EXP_SAT_HI:
        return I64_MAX
    if V <= EXP_SAT_LO:
        return 0
    k = exp_k_sim(V)
    assert -35 <= k <= 35, "octave count out of range"
    # r = x - k*ln2, exact in two steps (like the trig reduction)
    r_hi = V - k * LN2_0                      # r * 2^32
    assert abs(r_hi) < (1 << 31), "exp r_hi out of range"
    R64 = (r_hi << 32) - k * LN2_1 - rnd(k * LN2_2, 32) - rnd(k * LN2_3, 64)
    assert abs(R64) < int(0.35 * (1 << 64)), "exp r64 out of range"
    r = rnd(R64, 32)
    assert abs(r) < int(0.35 * A32) + 4, "exp reduced argument out of range"
    # E = exp(r) * 2^62 via Horner in r: r carries 2^32 and H carries 2^62,
    # so the product r*H (scale 2^94) returns to Q1.62 with shift 32
    # (|r| < 2^30.6, |H| < 2^62.5 -> |prod| < 2^93.2, fit inside Wide in Rust)
    H = rep[-1]
    for c in reversed(rep[1:-1]):
        prod = r * H
        assert abs(prod) < (1 << 94), "exp Horner product out of range"
        assert abs(H) < int(1.42 * (1 << 62)), "exp Horner accumulator"
        H = c + rnd(prod, 32)
    E = rep[0] + rnd(r * H, 32)
    assert int(0.70 * (1 << 62)) < E < int(1.42 * (1 << 62)), "exp(r) out of range"
    # scale by 2^k: result = round_half_up(exp(r) * 2^(k-30))
    if k >= 32:
        return I64_MAX
    if k == 31:
        # e^x*2^32 >= 2^63 <=> exp(r) >= 1 <=> E >= 2^62 (exact boundary)
        return I64_MAX if E >= (1 << 62) else E << 1
    if k <= -34:
        return 0
    if k == 30:
        return E                    # no shift left: E already is the result
    return rnd(E, 30 - k)


def sim_log(V, log_repr):
    """Exact mirror of the Rust log(): saturation to i64::MIN for
    non-positive input, EXACT power-of-two normalization x = 2^k*m with
    m in [1,2), s = (m-1)/(m+1) at 2^-62 (round-half-up division),
    t = round(s^2*2^64), R(t) = sum t^n/(2n+1) with exact rational
    coefficients (degree 20 in s), log(m) = 2*s*R, total = k*ln2 + log(m)
    at 2^-62, one final round-half-up to Q31.32."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    if V <= 0:
        return I64_MIN
    k = V.bit_length() - 1 - 32               # floor(log2(x)), in [-32, 30]
    assert -32 <= k <= 30, "log octave out of range"
    m_raw = V >> k if k >= 0 else V << (-k)   # m * 2^32, in [2^32, 2^33)
    assert (1 << 32) <= m_raw < (1 << 33), "normalization out of range"
    num = m_raw - (1 << 32)
    den = m_raw + (1 << 32)
    p = num << 62
    s62 = p // den
    s62 += 1 if 2 * (p - s62 * den) >= den else 0   # round-half-up
    assert 0 <= s62 <= int((1 / 3) * (1 << 62)) + 2, "s out of range"
    T = s62 * s62
    t = T >> 60
    if 2 * (T - (t << 60)) >= (1 << 60):
        t += 1                                # t = round(s^2 * 2^64)
    assert t < (1 << 61), "t out of range"
    H = log_repr[-1]
    for c in reversed(log_repr[1:-1]):
        prod = t * H
        assert prod < (1 << 123), "log Horner product out of range"
        H = c + rnd(prod, 64)
    A = log_repr[0] + rnd(t * H, 64)          # R * 2^62 in [2^62, 1.0625*2^62]
    assert (1 << 62) <= A < int(1.063 * (1 << 62)), "R out of range"
    logm62 = rnd(s62 * A, 61)                 # log(m) * 2^62, < ln2 * 2^62
    assert 0 <= logm62 < int(mlog(2) * (1 << 62)) + 2, "log(m) out of range"
    total = k * LN2_62 + logm62               # log(x) * 2^62, |.| < 22.2*2^62
    assert abs(total) < int(23 * (1 << 62)), "log total out of range"
    return rnd(total, 30)


def sqrt_rhu_sim(n):
    """Mirror of the Rust sqrt_rhu: floor sqrt via math.isqrt (identical to
    the shift-subtract bit loop), then round-half-up: r+1 iff n - r^2 > r
    (a tie r + 0.5 is impossible for integer n, so this is exact)."""
    r = math.isqrt(n)
    return r + 1 if n - r * r > r else r


def div_rhu32_sim(a, b):
    """Mirror of the Rust div_rhu32: round-half-up (a*2^32)/b for 0 <= a <= b.
    q = floor(a*2^32/b) exactly (bignum); half-up bump iff 2*rem >= b."""
    assert 0 <= a <= b and b > 0, "div_rhu32 precondition"
    q, rem = divmod(a << 32, b)
    return q + (1 if 2 * rem >= b else 0)


A32U = 1 << 32          # raw repr of 1.0
PI_RAW = HP0 + HP0      # atan2's pi constant: floor(pi*2^32) (truncated, like HP0)
P62 = HP0 << 30         # pi/2 in 2^-62 units for asin's extended-precision tail


def sim_asin(V, ap):
    """asin(x) for the raw input V; exact mirror of the planned Rust asin.
    |x| > 1 saturates at +-pi/2. |x| <= 0.5: asin(x) = x*R(x^2) directly.
    |x| > 0.5: asin(|x|) = pi/2 - 2*asin(s), s = sqrt_rhu((1-|x|)/2), with
    the inner asin kept at 2^-62 scale (unrounded product >> 32) before the
    single final rounding."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    neg = V < 0
    mag = -V if neg else V
    if mag > A32U:                                   # outside the real domain
        return -HP0 if neg else HP0
    if mag <= (A32U >> 1):                           # |x| <= 0.5
        T = mag * mag
        v, _ = poly_eval(T, mag, ap, mul_by_r=True)
        return -v if neg else v
    m32 = A32U - mag                                 # 2*(1-x)/2 raw, exact
    n64 = m32 << 31                                  # (1-x)/2 * 2^64, exact < 2^62
    s = sqrt_rhu_sim(n64)                            # Q31.32, s <= 0.5
    T = s * s
    _, pre = poly_eval(T, s, ap, mul_by_r=True)      # asin(s) * 2^94
    v62 = rnd(pre, 32)                               # asin(s) * 2^62
    res = rnd(P62 - 2 * v62, 30)                     # pi/2 - 2*asin(s)
    return -res if neg else res


def sim_acos(V, ap):
    """acos(x) = pi/2 - asin(x); exact integer subtraction, so it inherits
    asin's error 1:1 and keeps asin + acos == HP0 exactly."""
    return HP0 - sim_asin(V, ap)


def sim_atan(V, tp):
    """atan(x) on the full domain; exact mirror of the planned Rust atan.
    |x| < 1: poly directly (t = x^2 < 2^64). x = +-1: exact pi/4 constant.
    |x| > 1: atan(x) = pi/2 - atan(1/x) with 1/x = div_rhu32(2^32, |x|)."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    neg = V < 0
    mag = -V if neg else V
    if mag == A32U:
        res = rnd(HP0, 1)                            # pi/4 = round((pi/2)*2^32 / 2)
    elif mag < A32U:
        T = mag * mag
        res, _ = poly_eval(T, mag, tp, mul_by_r=True)
    else:
        inv = div_rhu32_sim(A32U, mag)               # 1/x in Q31.32, < 1
        T = inv * inv
        v, _ = poly_eval(T, inv, tp, mul_by_r=True)
        res = HP0 - v
    return -res if neg else res


def sim_atan2(Y, X, tp):
    """atan2(y, x) with IEEE quadrant semantics adapted to signed-zero-free
    fixed point: y == 0 -> 0 (x > 0) or pi (x < 0, including x == 0 edge
    documented as 0); otherwise compute on magnitudes:
      |y| > |x|:  res = pi/2 - atan(|x|/|y|)   (in [pi/4, pi/2])
      |y| <= |x|: res = atan(|y|/|x|) if x > 0 else pi - atan(|y|/|x|)
    sign of the result follows the sign of y."""
    assert -(1 << 63) <= Y < (1 << 63) and -(1 << 63) <= X < (1 << 63)
    if Y == 0:
        return PI_RAW if X < 0 else 0
    yneg = Y < 0
    ay = -Y if yneg else Y
    xneg = X < 0
    ax = -X if xneg else X
    if ay > ax:
        u = div_rhu32_sim(ax, ay)                    # ax/ay < 1 (ax may be 0)
        r = sim_atan(u, tp)                          # r in [0, pi/4)
        # x > 0: angle = pi/2 - atan(ax/ay) in (pi/4, pi/2];
        # x < 0: mirror into (pi/2, 3pi/4) = pi/2 + atan(ax/ay)
        res = (HP0 + r) if xneg else (HP0 - r)
    else:
        u = div_rhu32_sim(ay, ax)                    # ay/ax <= 1 (incl. exactly 1)
        r = sim_atan(u, tp)
        res = r if not xneg else PI_RAW - r
    return -res if yneg else res


def ref_sin(V):
    """60-digit reference: sin of the EXACT fixed-point input value."""
    return msin(mpf(V) / A32)


def ref_asin(V):
    """60-digit reference: asin of the EXACT fixed-point input value."""
    return masin(mpf(V) / A32)


def ref_acos(V):
    return macos(mpf(V) / A32)


def ref_atan(V):
    return matan(mpf(V) / A32)


def ref_atan2(Y, X):
    return matan2(mpf(Y) / A32, mpf(X) / A32)


def ref_cos(V):
    return mcos(mpf(V) / A32)


def ref_tan(V):
    return mtan(mpf(V) / A32)


def ulps(res, ref):
    return float(abs(mpf(res) - ref * A32))


def tan_audit_row(V, res):
    """(ok, scaled_ulps) for one tan result. Contract: 6 absolute ulps for
    |tan| <= 1 and 6 ulps relative to |tan| near the poles, i.e.
    |res - true| <= 6 + 6*|true|*2^-32 raw units. Values beyond the i64
    range must saturate with the correct sign (no ulp statistic)."""
    t = ref_tan(V) * A32
    if t > I64_MAX or t < I64_MIN:
        want = I64_MAX if t > 0 else I64_MIN
        return (res == want, None)
    err = abs(mpf(res) - t)
    allowed = mpf(6) + abs(t) * 6 / A32
    if err > allowed:
        return (False, None)
    scaled = err / max(mpf(1), abs(t) / A32)
    return (True, int(scaled + mpf('0.999999')))


def ref_exp(V):
    """60-digit reference: exp of the EXACT fixed-point input value."""
    return mexp(mpf(V) / A32)


def ref_log(V):
    """60-digit reference: log of the EXACT fixed-point input value."""
    return mlog(mpf(V) / A32)


def exp_audit_row(V, res):
    """(ok, scaled_ulps) for one exp result: the tan contract (6 absolute
    ulps for |result| <= 1, 6 relative ulps above 1). Where the true value
    leaves the i64 range the result must saturate to i64::MAX (no ulp
    statistic); underflow to exact 0 is an ordinary row."""
    t = ref_exp(V) * A32
    if t > I64_MAX:
        return (res == I64_MAX, None)
    err = abs(mpf(res) - t)
    allowed = mpf(6) + abs(t) * 6 / A32
    if err > allowed:
        return (False, None)
    scaled = err / max(mpf(1), abs(t) / A32)
    return (True, int(scaled + mpf('0.999999')))


def log_audit_row(V, res):
    """(ok, scaled_ulps) for one log result. Non-positive inputs saturate
    to i64::MIN (no ulp statistic); the real-domain result always fits."""
    if V <= 0:
        return (res == I64_MIN, None)
    t = ref_log(V) * A32
    err = abs(mpf(res) - t)
    allowed = mpf(6) + abs(t) * 6 / A32
    if err > allowed:
        return (False, None)
    scaled = err / max(mpf(1), abs(t) / A32)
    return (True, int(scaled + mpf('0.999999')))


# ---------------------------------------------------------------- audit grid

def specials():
    s = [0, 1, -1, 2, -2, 3, -3, 1 << 10, 1 << 20, 1 << 30, -(1 << 30),
         1 << 31, -(1 << 31), (1 << 31) - 1, -((1 << 31) - 1),
         1 << 32, -(1 << 32), (1 << 32) + 1, (1 << 32) - 1,
         1 << 62, (1 << 62) + 12345, (1 << 63) - 1, (1 << 63) - 2,
         -((1 << 63) - 1), -((1 << 63) - 2), -(1 << 63)]
    pir = int(mp.floor(pi * A32 + mpf('0.5')))
    p4r = int(mp.floor((pi / 4) * A32 + mpf('0.5')))
    for base in (pir, pir - 1, pir + 1, p4r, HP0, HP0 + 1, HP0 - 1):
        s += [base, -base]
    return s


def boundaries():
    """Around quadrant edges (r ~ 0) and n-rounding ties (r ~ +-pi/4)."""
    out = []
    for n in range(-8, 9):
        b0 = int(mp.floor((mpf(n) * pi / 2) * A32 + mpf('0.5')))
        b1 = int(mp.floor((mpf(n + 1) / 2 * pi) * A32 + mpf('0.5')))  # (n+0.5)*pi/2
        for b in (b0, b1):
            for d in (-3, -2, -1, 0, 1, 2, 3):
                out.append(b + d)
    return out


def ph_worst():
    """The inputs most likely to expose a reduction error: raw magnitudes X
    where x*(2/pi) sits closest to a half-integer m/2 (m odd), i.e. where a
    truncated 2/pi constant would misround the quadrant count n. The record
    minima of ||m*gamma|| (gamma = pi*2^30, so X ~= m*gamma) over m <= 2^32
    are attained at the convergent/semiconvergent denominators of gamma --
    best rational approximations of the second kind -- so enumerating them
    is an exhaustive search for the worst approaches. Returns
    (raw_list, min_dist) with both signs of each magnitude; raw_list is
    sorted worst-first."""
    saved = mp.dps
    mp.dps = 120
    try:
        gamma = pi * (1 << 30)
        # continued fraction of gamma (about 40 terms suffice for q <= 2^32)
        cf = []
        y = mp.mpf(gamma)
        for _ in range(60):
            a = int(mp.floor(y))
            cf.append(a)
            frac = y - a
            if frac == 0:
                break
            y = 1 / frac
        # convergents and semiconvergents (p, q)
        fracs = [(cf[0], 1)]
        p0, q0 = 1, 0
        p1, q1 = cf[0], 1
        for i in range(1, len(cf)):
            for k in range(1, cf[i] + 1):
                fracs.append((p0 + k * p1, q0 + k * q1))
                if q0 + k * q1 > (1 << 32):
                    break
            p0, q0, p1, q1 = p1, q1, cf[i] * p1 + p0, cf[i] * q1 + q0
            if q1 > (1 << 32):
                break
        two_over_pi = 2 / pi
        cands = {}
        for (p, q) in fracs:
            if q <= 1 or q > (1 << 32) or q % 2 == 0:
                continue
            xstar = q * gamma                       # ideal raw magnitude
            xb = int(mp.floor(xstar + mpf('0.5')))
            if xb <= 0 or xb >= (1 << 63):
                continue
            for x in (xb - 1, xb, xb + 1):
                if x <= 0 or x >= (1 << 63):
                    continue
                d = abs(mpf(x) * two_over_pi / (1 << 32) - mpf(q) / 2)
                if x not in cands or d < cands[x]:
                    cands[x] = d
        ranked = sorted(cands.items(), key=lambda kv: kv[1])
        worst = [x for x, _ in ranked[:24]]
        min_d = ranked[0][1]
        raw = []
        for x in worst:
            raw += [x, -x]
        return raw, min_d
    finally:
        mp.dps = saved


def exp_specials():
    s = [0, 1, -1, 2, -2, A32, -A32, 2 * A32, -2 * A32, 3 * A32, -3 * A32,
         10 * A32, -10 * A32, 20 * A32, -20 * A32, 23 * A32, -23 * A32,
         EXP_SAT_HI - 1, EXP_SAT_HI, EXP_SAT_HI + 1,
         EXP_SAT_LO - 1, EXP_SAT_LO, EXP_SAT_LO + 1,
         (1 << 62), (1 << 63) - 1, -(1 << 63)]
    er = int(mp.floor(mexp(1) * A32 + mpf('0.5')))    # e
    l1 = int(mp.floor(A32 / mexp(1) + mpf('0.5')))    # 1/e
    for base in (er, er - 1, er + 1, l1, l1 - 1, l1 + 1):
        s.append(base)
    return s


def exp_k_targets():
    """The octave-count boundaries: x* = (j+1/2)*ln2 for every j with x*
    inside the saturation rails (j = -35..34). The nearest integer to each
    target is the closest ANY input gets to that boundary, so enumerating
    the nearest integers (+-3 neighbors) is an EXHAUSTIVE adversarial set
    for a truncated log2(e) constant. Returns (neighbors, exact, min_dist):
    neighbors = +-3 around each target (grid rows), exact = the nearest
    integers themselves (forced into the ulp audit), min_dist = the
    smallest |nearest_integer - x*| over all targets, in x*log2(e) units."""
    neighbors, exact = [], []
    min_d = None
    for j in range(-35, 35):
        xstar = (mpf(j) + mpf('0.5')) * mlog(2)
        t = int(mp.floor(xstar * A32 + mpf('0.5')))
        for d in (-3, -2, -1, 0, 1, 2, 3):
            neighbors.append(t + d)
        exact.append(t)
        d = abs(mpf(t) / A32 - xstar) * (1 / mlog(2))
        min_d = d if min_d is None else min(min_d, d)
    return neighbors, exact, min_d


def exp_grid():
    """Returns (grid, nfix): the first nfix rows are the structural points
    (specials, k-boundary neighborhoods, saturation rails, r = 0 points),
    the rest are uniform random draws over the unsaturated domain."""
    g = []
    g += exp_specials()
    neighbors, _, _ = exp_k_targets()
    g += neighbors
    for base in (31 * mlog(2), -33 * mlog(2)):
        b = int(mp.floor(base * A32 + mpf('0.5')))
        g += [b + d for d in (-3, -2, -1, 0, 1, 2, 3)]
    for k in range(-34, 35):                  # x = k*ln2: exact r = 0 points
        g.append(int(mp.floor(mpf(k) * mlog(2) * A32 + mpf('0.5'))))
    nfix = len(g)
    for _ in range(12000):
        g.append(random.randint(EXP_SAT_LO + 1, EXP_SAT_HI - 1))
    return g, nfix


def log_powers():
    """x = 2^j for every representable j in [-32, 30], +-2 ulps: the exact
    normalization boundary of the log pipeline (m = 1, s = 0)."""
    out = []
    for j in range(-32, 31):
        b = 1 << (j + 32)
        for d in (-2, -1, 0, 1, 2):
            if b + d >= 1:
                out.append(b + d)
    return out


def log_specials():
    s = [1, 2, 3, 1 << 20, 1 << 40, (1 << 62), (1 << 62) + 12345,
         (1 << 63) - 1, (1 << 63) - 2]
    er = int(mp.floor(mexp(1) * A32 + mpf('0.5')))    # e
    s += [er, er - 1, er + 1]
    for j in (-31, -15, 0, 10, 20, 29):       # x = 1.5 * 2^j
        s.append(3 << (j + 31))
    s += [0, -1, -(1 << 32), -((1 << 32) + 1), -(1 << 40), -(1 << 63),
          I64_MIN + 1, I64_MAX]
    return s


def log_grid():
    """Returns (grid, nfix): structural points first, then random draws
    biased toward small magnitudes (where log's relative structure lives)."""
    g = []
    g += log_specials()
    g += log_powers()
    nfix = len(g)
    for _ in range(6000):                     # full positive domain
        g.append(random.randint(1, (1 << 63) - 1))
    for _ in range(4000):                     # |x| < 1
        g.append(random.randint(1, (1 << 32) - 1))
    for _ in range(2000):                     # tiny values
        g.append(random.randint(1, (1 << 16) - 1))
    for _ in range(1000):                     # the last few ulps above zero
        g.append(random.randint(1, 255))
    return g, nfix


def audit_grid():
    g = []
    g += specials()
    g += boundaries()
    g += ph_worst()[0]
    for _ in range(15000):                       # full domain
        g.append(random.randint(-(1 << 63), (1 << 63) - 1))
    for _ in range(8000):                        # medium magnitudes
        g.append(random.randint(-(1 << 40), (1 << 40) - 1))
    for _ in range(8000):                        # around |x| <= 8
        g.append(random.randint(-(1 << 34), (1 << 34) - 1))
    step = 1 << 23                               # dense sweep of the poly interval
    x = -(1 << 32)
    while x <= (1 << 32):
        g.append(x)
        x += step
    return g


def inv_specials():
    """asin/acos domain corners: 0, +-1, +-0.5, clamp candidates, ulp dust."""
    s = [0, 1, -1, 2, -2, 3, -3, 1 << 10, 1 << 20, 1 << 30, -(1 << 30),
         (1 << 30) - 1, -((1 << 30) - 1), (1 << 30) + 1, -((1 << 30) + 1),
         (1 << 32) - 1, -((1 << 32) - 1), 1 << 32, -(1 << 32),
         (1 << 32) + 1, -((1 << 32) + 1), (1 << 32) + 2, -(1 << 32) - 2,
         (1 << 32) - 2, -(1 << 32) + 2, 1 << 40, -(1 << 40), 1 << 62,
         -((1 << 63) - 1), (1 << 63) - 1, -(1 << 63)]
    h = HP0  # pi/2 raw
    for base in (h - 2, h - 1, h, h + 1, h + 2):
        if abs(base) <= (1 << 63) - 1:
            s += [base, -base]
    return s


def inv_boundaries():
    """Dense dust around the asin branch points |x| = 0.5 and |x| = 1."""
    out = []
    for b in (1 << 30, 1 << 32):
        for d in range(-4, 5):
            out += [b + d, -(b + d)]
    return out


def inv_grid():
    g = []
    g += inv_specials()
    g += inv_boundaries()
    for _ in range(4000):                        # random over [-1, 1]
        g.append(random.randint(-(1 << 32), (1 << 32) - 1))
    step = 1 << 20                               # dense sweep of the domain
    x = -(1 << 32)
    while x <= (1 << 32):
        g.append(x)
        x += step
    return g


def atan_extras():
    """Dust around atan's exact-constant point x = +-1 and its reciprocal
    boundary |x| = 1, plus a few whole-domain magnitudes."""
    out = []
    for d in range(-4, 5):
        out += [(1 << 32) + d, -((1 << 32) + d)]
    pir = int(mp.floor(pi * A32 + mpf('0.5')))
    out += [pir, -pir, pir - 1, pir + 1]
    return out


def atan2_grid():
    """(y, x) pairs covering all quadrants, axes, the |y| == |x| quadrant
    boundary, extreme magnitudes and random configurations."""
    out = [(0, 0), (0, 1), (0, -1), (0, 1 << 31), (0, -1 << 31),
           (0, (1 << 63) - 1), (0, -(1 << 63)),
           (1, 0), (-1, 0), (1 << 31, 0), (-(1 << 31), 0),
           ((1 << 63) - 1, 0), (-(1 << 63), 0),
           (1, 1), (1, -1), (-1, 1), (-1, -1),
           (1 << 32, 1 << 32), (1 << 32, -(1 << 32)),
           (-(1 << 32), 1 << 32), (-(1 << 32), -(1 << 32)),
           (1 << 20, 1 << 20), (1 << 20, -(1 << 20)),
           (-(1 << 20), 1 << 20), (-(1 << 20), -(1 << 20)),
           ((1 << 63) - 1, (1 << 63) - 1), (-(1 << 63), -(1 << 63)),
           ((1 << 63) - 1, -(1 << 63)), (-(1 << 63), (1 << 63) - 1),
           (1 << 32, 1), (1, 1 << 32), (-(1 << 32), -1), (-1, -(1 << 32)),
           (1 << 62, 1 << 61), (1 << 61, 1 << 62)]
    for _ in range(4000):                        # random, full domain
        out.append((random.randint(-(1 << 63), (1 << 63) - 1),
                    random.randint(-(1 << 63), (1 << 63) - 1)))
    for _ in range(1000):                        # near the quadrant boundary
        k = random.randint(1, (1 << 63) - 1)
        s = random.choice((1, -1))
        t = random.choice((1, -1))
        out.append((s * k, t * k))
        out.append((s * k, t * (k + 1)))
    for _ in range(800):                         # small y, large x and vice versa
        out.append((random.randint(-99, 99),
                    random.randint(-(1 << 63), (1 << 63) - 1)))
        out.append((random.randint(-(1 << 63), (1 << 63) - 1),
                    random.randint(-99, 99)))
    return out


def audit_inv(ap, tp, igrid, agrid, pairs, collect=False):
    """Audits asin/acos/atan/atan2 against the 60-digit references.
    Returns (stats, g_inv, g_atan, g_at2, aud_inv); aud_at2 rows with ulps
    are derived from g_at2 in main() when thinning."""
    stats = {"asin": [0.0, None], "acos": [0.0, None],
             "atan": [0.0, None], "atan2": [0.0, None]}
    g_inv, g_atan, g_at2 = [], [], []
    aud_inv, aud_at2 = [], []
    for V in igrid:
        ra = sim_asin(V, ap)
        rco = sim_acos(V, ap)
        # exact construction identities must hold bit-exactly
        if V != -(1 << 63):
            assert sim_asin(-V, ap) == -ra, "asin symmetry broken at %d" % V
        assert ra + rco == HP0, "asin+acos != pi/2 at %d" % V
        if collect:
            g_inv.append((V, ra, rco))
        if abs(V) > A32U:
            # clamped out-of-domain point: exact by construction, and the
            # mpmath reference would be complex -- no ulp statistic
            want_a = HP0 if V > 0 else -HP0
            want_c = 0 if V > 0 else PI_RAW
            assert ra == want_a and rco == want_c, \
                "asin/acos clamp wrong at %d" % V
            continue
        ua = ulps(ra, ref_asin(V))
        uco = ulps(rco, ref_acos(V))
        for name, u in (("asin", ua), ("acos", uco)):
            if u > stats[name][0]:
                stats[name][0], stats[name][1] = u, V
        if collect:
            aud_inv.append((V, ra, rco, ua, uco))
    for V in agrid:
        rt = sim_atan(V, tp)
        if V != -(1 << 63):
            assert sim_atan(-V, tp) == -rt, "atan symmetry broken at %d" % V
        ut = ulps(rt, ref_atan(V))
        if ut > stats["atan"][0]:
            stats["atan"][0], stats["atan"][1] = ut, V
        if collect:
            g_atan.append((V, rt))
    for (Y, X) in pairs:
        r2 = sim_atan2(Y, X, tp)
        if Y == 0 and X == 0:
            assert r2 == 0, "atan2(0,0) must be 0"
            continue
        if Y != 0 and Y != -(1 << 63):
            assert sim_atan2(-Y, X, tp) == -r2, \
                "atan2 sign symmetry broken at %d,%d" % (Y, X)
        u2 = ulps(r2, ref_atan2(Y, X))
        if u2 > stats["atan2"][0]:
            stats["atan2"][0], stats["atan2"][1] = u2, (Y, X)
        if collect:
            g_at2.append((Y, X, r2))
    return stats, g_inv, g_atan, g_at2, aud_inv


def audit(sin_p, cos_p, grid, collect_golden=False):
    """Audits sin, cos and tan over the grid. Returns
    (stats, golden, audrows) where stats maps fn -> (max_ulp, worst_V)."""
    stats = {"sin": [0.0, None], "cos": [0.0, None], "tan": [0.0, None]}
    golden, audrows = [], []
    for V in grid:
        rs = sim_sin(V, sin_p, cos_p)
        rc = sim_cos(V, sin_p, cos_p)
        rt = sim_tan(V, sin_p, cos_p)
        us = ulps(rs, ref_sin(V))
        uc = ulps(rc, ref_cos(V))
        ok, ut = tan_audit_row(V, rt)
        assert ok, "tan saturation wrong at %d" % V
        for name, u in (("sin", us), ("cos", uc), ("tan", ut)):
            if u is not None and u > stats[name][0]:
                stats[name][0], stats[name][1] = u, V
        if collect_golden:
            golden.append((V, rs, rc, rt))
            audrows.append((V, rs, rc, rt, us, uc, ut))
    # symmetry spot-checks: sin/tan odd (tan relaxed at saturated poles), cos even
    for V in random.sample(grid, 200):
        assert sim_sin(-V, sin_p, cos_p) == -sim_sin(V, sin_p, cos_p)
        assert sim_cos(-V, sin_p, cos_p) == sim_cos(V, sin_p, cos_p)
        a, b = sim_tan(V, sin_p, cos_p), sim_tan(-V, sin_p, cos_p)
        if not ((a == I64_MIN and b == I64_MAX) or (a == I64_MAX and b == I64_MIN)):
            assert b == -a, "tan(-x) != -tan(x) at %d" % V
    return stats, golden, audrows


def audit_explog(exp_repr, log_repr, egrid, lgrid):
    """Audits exp and log over their grids. Returns
    (stats, egold, lgold, aud_e, aud_l): stats maps fn -> (max_ulp, worst_V);
    golden rows are (V, result) pairs, audit rows (V, result, ulps) with
    ulps = None on saturated rows."""
    stats = {"exp": [0, None], "log": [0, None]}
    egold, lgold, aud_e, aud_l = [], [], [], []
    for V in egrid:
        re_ = sim_exp(V, exp_repr)
        ok, ue = exp_audit_row(V, re_)
        assert ok, "exp wrong at %d" % V
        if ue is not None and ue > stats["exp"][0]:
            stats["exp"][0], stats["exp"][1] = ue, V
        egold.append((V, re_))
        aud_e.append((V, re_, ue))
    for V in lgrid:
        rl = sim_log(V, log_repr)
        ok, ul = log_audit_row(V, rl)
        assert ok, "log wrong at %d" % V
        if ul is not None and ul > stats["log"][0]:
            stats["log"][0], stats["log"][1] = ul, V
        lgold.append((V, rl))
        aud_l.append((V, rl, ul))
    return stats, egold, lgold, aud_e, aud_l


# ---------------------------------------------------------------- emitters

HDR = "// Generated by codegen/gen_sin_coeffs.py -- do not edit by hand.\n"

def emit_consts(path, sin_p, cos_p, asin_p, atan_p, stats, deg_s, deg_c,
                deg_a, deg_t, npts, npts_inv, ph_limbs, margin_bits,
                exp_repr, log_repr, ln2_limbs, log2e_limbs, ln2_62,
                elstats, deg_e, npts_e, npts_l):
    lines = [HDR,
             "//! Hardcoded integer constants for the trigonometric pipeline.\n",
             "//! Reduced-argument polynomials are minimax (Chebyshev) fits computed at\n",
             "//! 60 decimal digits and quantized to Q1.62 (value = raw * 2^-62):\n",
             "//!   sin/cos of degree %d/%d on [-pi/4, pi/4],\n" % (deg_s, deg_c),
             "//!   asin of degree %d on [0, 1/4] (form x*R(x^2), R = asin(sqrt t)/sqrt t),\n" % deg_a,
             "//!   atan of degree %d on [0, 1] (form x*R(x^2), R = atan(sqrt t)/sqrt t).\n" % deg_t,
             "//! Range reduction (sin/cos/tan): quadrant count n = round_half_up(x*2/pi)\n",
             "//! from the exact 64x192-bit product with PH_LIMBS (Payne-Hanek style,\n",
             "//! correct for every input), then r = x - n*(pi/2) against HALF_PI_*.\n",
             "//! End-to-end fixed-point accuracy of this exact configuration was audited\n",
             "//! against a 60-digit reference (1 ulp = 2^-32) over %d forward points:\n" % npts,
             "//! sin: max %.2f ulps, cos: max %.2f ulps, tan: max %.2f ulps\n"
             % (stats["sin"][0], stats["cos"][0], stats["tan"][0]),
             "//! and over %d inverse-function points:\n" % npts_inv,
             "//! asin: max %.2f ulps, acos: max %.2f ulps, atan: max %.2f ulps,\n"
             % (stats["asin"][0], stats["acos"][0], stats["atan"][0]),
             "//! atan2: max %.2f ulps\n" % stats["atan2"][0],
             "//! exp/log: exp(x) = 2^k * minimax(r) with k = round_half_up(x*log2(e))\n",
             "//! from the EXACT 64x128-bit product with LOG2E_LIMBS (correct for every\n",
             "//! input), r = x - k*ln2 against LN2_* (128 fractional bits), degree-%d\n" % deg_e,
             "//! minimax in r on [-ln2/2, ln2/2], saturating outside |x| = 24; log(x)\n",
             "//! normalizes x = 2^k*m exactly (m in [1,2)) and evaluates\n",
             "//! log(m) = 2*atanh((m-1)/(m+1)) with EXACT coefficients 1/(2n+1)\n",
             "//! (degree 20 in s); non-positive inputs saturate to i64::MIN.\n",
             "//! Audited over %d exp and %d log points (1 ulp = 2^-32, absolute for\n" % (npts_e, npts_l),
             "//! |result| <= 1, relative above): exp: max %d ulps, log: max %d ulps\n"
             % (elstats["exp"][0], elstats["log"][0]),
             "\n// pi/2 truncated at 128 fractional bits (four limbs):\n",
             "// pi/2 ~= HP0*2^-32 + HP1*2^-64 + HP2*2^-96 + HP3*2^-128, bias < 2^-128\n",
             "pub(crate) const HALF_PI_0: i64 = %d;\n" % HP0,
             "pub(crate) const HALF_PI_1: i64 = %d;\n" % HP1,
             "pub(crate) const HALF_PI_2: i64 = %d;\n" % HP2,
             "pub(crate) const HALF_PI_3: i64 = %d;\n" % HP3,
             "\n// 2/pi rounded at 192 fractional bits (six 32-bit limbs, little-endian:\n",
             "// value = sum PH_LIMBS[i] * 2^(32*i) / 2^192), used ONLY for the quadrant\n",
             "// count n = round_half_up(x*2/pi) via the EXACT 64x192-bit product\n",
             "// X*B192 (Payne-Hanek style; no truncation error enters the product).\n",
             "// The constant's own error contributes |x|*2^-193 <= 2^-162 in x*2/pi\n",
             "// units -- %d bits below the closest half-integer approach found by the\n" % margin_bits,
             "// convergent search in codegen -- so n is correctly rounded for every\n",
             "// i64 input and the reduction is total, not just empirically checked.\n",
             "pub(crate) const PH_LIMBS: [u32; 6] = [%d, %d, %d, %d, %d, %d];\n"
             % ph_limbs,
             "\n// ln2 truncated at 128 fractional bits (four limbs), exp reduction:\n",
             "// ln2 ~= LN2_0*2^-32 + LN2_1*2^-64 + LN2_2*2^-96 + LN2_3*2^-128,\n",
             "// bias < 2^-128; with |k| <= 35 the tail error k*eps < 2^-123\n",
             "pub(crate) const LN2_0: i64 = %d;\n" % ln2_limbs[0],
             "pub(crate) const LN2_1: i64 = %d;\n" % ln2_limbs[1],
             "pub(crate) const LN2_2: i64 = %d;\n" % ln2_limbs[2],
             "pub(crate) const LN2_3: i64 = %d;\n" % ln2_limbs[3],
             "\n// log2(e) rounded at 128 fractional bits (five 32-bit limbs,\n",
             "// little-endian: value = sum LOG2E_LIMBS[i] * 2^(32*i) / 2^128), used\n",
             "// ONLY for the octave count k = round_half_up(x*log2(e)) via the EXACT\n",
             "// 64x128-bit product (same scheme as the trig quadrant count; a tie\n",
             "// is impossible because log2(e) is irrational). The constant's error\n",
             "// contributes |x|*2^-129 <= 2^-125 in x*log2(e) units, far below the\n",
             "// closest half-integer approach pinned by the codegen target search.\n",
             "pub(crate) const LOG2E_LIMBS: [u32; 5] = [%d, %d, %d, %d, %d];\n"
             % log2e_limbs,
             "\n// ln2 rounded at 2^-62 for log()'s octave term k*ln2\n",
             "// (|k| <= 30, so the quantization error |k|*2^-63 <= 2^-58)\n",
             "pub(crate) const LN2_62: i64 = %d;\n" % ln2_62,
             "\n// Minimax coefficients, Q1.62 (value = raw * 2^-62), ascending powers:\n",
             "// sin(r) = r * (c1 + r^2*(c3 + r^2*(c5 + ...)))\n",
             "pub(crate) const SIN_COEFFS: [i64; %d] = [%s];\n"
             % (len(sin_p.repr), ", ".join(str(x) for x in sin_p.repr)),
             "// cos(r) = d0 + r^2*(d2 + r^2*(d4 + ...))\n",
             "pub(crate) const COS_COEFFS: [i64; %d] = [%s];\n"
             % (len(cos_p.repr), ", ".join(str(x) for x in cos_p.repr)),
             "// asin(x) = x * (a0 + x^2*(a2 + ...)) on |x| <= 1/2\n",
             "pub(crate) const ASIN_COEFFS: [i64; %d] = [%s];\n"
             % (len(asin_p.repr), ", ".join(str(x) for x in asin_p.repr)),
             "// atan(x) = x * (e0 + x^2*(e2 + ...)) on |x| <= 1\n",
             "pub(crate) const ATAN_COEFFS: [i64; %d] = [%s];\n"
             % (len(atan_p.repr), ", ".join(str(x) for x in atan_p.repr)),
             "// exp(r) minimax on [-ln2/2, ln2/2], Q1.62, ascending powers of r:\n",
             "// exp(x) = 2^k * (c0 + r*(c1 + r*(c2 + ...))), r = x - k*ln2\n",
             "pub(crate) const EXP_COEFFS: [i64; %d] = [%s];\n"
             % (len(exp_repr), ", ".join(str(x) for x in exp_repr)),
             "// log(m) = 2*s*(c0 + s^2*(c1 + s^2*(...))), s = (m-1)/(m+1):\n",
             "// EXACT atanh coefficients c_n = 1/(2n+1) quantized to Q1.62\n",
             "pub(crate) const LOG_COEFFS: [i64; %d] = [%s];\n"
             % (len(log_repr), ", ".join(str(x) for x in log_repr))]
    with open(path, "w") as f:
        f.writelines(lines)


def emit_golden(path, gold, aud, limits, ginv, gatan, gat2, audinv, audatan,
                audat2, inv_limits, gold_e, aud_e, gold_l, aud_l, el_limits):
    def rows2(t):
        return "".join("    (%d, %d),\n" % (a, b) for a, b in t)

    def rows3(t):
        return "".join("    (%d, %d, %d),\n" % x for x in t)

    def rows4(t):
        return "".join("    (%d, %d, %d, %d),\n" % x for x in t)

    def rows5(t):
        return "".join("    (%d, %d, %d, %d, %d),\n" % x for x in t)

    def rows7(t):
        return "".join("    (%d, %d, %d, %d, %d, %d, %d),\n" % x for x in t)

    s_lim, c_lim, t_lim = limits
    a_lim, ac_lim, at_lim, a2_lim = inv_limits
    e_lim, l_lim = el_limits
    body = [HDR,
            "//! Golden vectors: exact expected outputs of the swmath functions\n",
            "//! (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`)\n",
            "//! for the raw\n",
            "//! Q31.32 inputs below, generated with an integer\n",
            "//! simulator that mirrors the Rust pipeline op-for-op and cross-checked\n",
            "//! against a 60-digit mpmath reference. If these tests pass, the library\n",
            "//! is bit-identical on this platform.\n",
            "use swmath::{acos, asin, atan, atan2, cos, exp, log, sin, tan, Fix};\n\n",
            "/// (input_raw, expected_raw) pairs, exact equality required.\n",
            "static GOLDEN_SIN: &[(i64, i64)] = &[\n",
            rows2([(a, b) for a, b, _, _ in gold]), "];\n\n",
            "static GOLDEN_COS: &[(i64, i64)] = &[\n",
            rows2([(a, c) for a, _, c, _ in gold]), "];\n\n",
            "/// tan saturates at its poles (odd multiples of pi/2): those vectors\n",
            "/// expect exactly i64::MIN or i64::MAX.\n",
            "static GOLDEN_TAN: &[(i64, i64)] = &[\n",
            rows2([(a, t) for a, _, _, t in gold]), "];\n\n",
            "/// (input_raw, sin, cos, tan, ulps_sin, ulps_cos, ulps_tan) vs the\n",
            "/// 60-digit reference; tan rows are pole-free by construction.\n",
            "static AUDIT: &[(i64, i64, i64, i64, u32, u32, u32)] = &[\n",
            rows7(aud), "];\n\n",
            "/// asin saturates at +-pi/2 for |x| > 1 (outside the real domain);\n",
            "/// acos correspondingly clamps to 0 / pi.\n",
            "static GOLDEN_ASIN: &[(i64, i64)] = &[\n",
            rows2((a, b) for a, b, _ in ginv), "];\n\n",
            "static GOLDEN_ACOS: &[(i64, i64)] = &[\n",
            rows2((a, c) for a, _, c in ginv), "];\n\n",
            "static GOLDEN_ATAN: &[(i64, i64)] = &[\n",
            rows2(gatan), "];\n\n",
            "/// (y_raw, x_raw, expected_raw); atan2(0, <0) = pi, atan2(0, >=0) = 0,\n",
            "/// atan2(0, 0) = 0 (no signed zero in fixed point).\n",
            "static GOLDEN_ATAN2: &[(i64, i64, i64)] = &[\n",
            rows3(gat2), "];\n\n",
            "/// (x, asin, acos, ulps_asin, ulps_acos) vs the 60-digit reference.\n",
            "static AUDIT_INV: &[(i64, i64, i64, u32, u32)] = &[\n",
            rows5(audinv), "];\n\n",
            "/// (x, atan, ulps) vs the 60-digit reference.\n",
            "static AUDIT_ATAN: &[(i64, i64, u32)] = &[\n",
            rows3(audatan), "];\n\n",
            "/// (y, x, expected, ulps) vs the 60-digit reference.\n",
            "static AUDIT_ATAN2: &[(i64, i64, i64, u32)] = &[\n",
            rows4(audat2), "];\n\n",
            "/// exp saturates to i64::MAX where e^x*2^32 leaves the i64 range\n",
            "/// (x >= 31*ln2) and underflows to exact 0 below x = -33*ln2.\n",
            "static GOLDEN_EXP: &[(i64, i64)] = &[\n",
            rows2(gold_e), "];\n\n",
            "/// log of non-positive input saturates to i64::MIN.\n",
            "static GOLDEN_LOG: &[(i64, i64)] = &[\n",
            rows2(gold_l), "];\n\n",
            "/// (x, exp, ulps) vs the 60-digit reference (saturated rows dropped).\n",
            "static AUDIT_EXP: &[(i64, i64, u32)] = &[\n",
            rows3(aud_e), "];\n\n",
            "/// (x, log, ulps) vs the 60-digit reference (saturated rows dropped).\n",
            "static AUDIT_LOG: &[(i64, i64, u32)] = &[\n",
            rows3(aud_l), "];\n\n",
            "#[test]\nfn golden_exact() {\n",
            "    for &(x, want) in GOLDEN_SIN {\n",
            "        assert_eq!(sin(Fix::from_raw(x)).raw(), want, \"sin raw mismatch for {x}\");\n    }\n",
            "    for &(x, want) in GOLDEN_COS {\n",
            "        assert_eq!(cos(Fix::from_raw(x)).raw(), want, \"cos raw mismatch for {x}\");\n    }\n",
            "    for &(x, want) in GOLDEN_TAN {\n",
            "        assert_eq!(tan(Fix::from_raw(x)).raw(), want, \"tan raw mismatch for {x}\");\n    }\n}\n\n",
            "#[test]\nfn odd_symmetry() {\n",
            "    for &(x, _) in GOLDEN_SIN {\n",
            "        if x == i64::MIN { continue; } // wrapping_neg(MIN) == MIN\n",
            "        let a = sin(Fix::from_raw(x)).raw();\n",
            "        let b = sin(Fix::from_raw(x.wrapping_neg())).raw();\n",
            "        assert_eq!(a, -b, \"sin(-x) != -sin(x) for input {x}\");\n    }\n",
            "    for &(x, _) in GOLDEN_TAN {\n",
            "        if x == i64::MIN { continue; }\n",
            "        let a = tan(Fix::from_raw(x)).raw();\n",
            "        let b = tan(Fix::from_raw(x.wrapping_neg())).raw();\n",
            "        if a == i64::MIN || a == i64::MAX || b == i64::MIN || b == i64::MAX {\n",
            "            // saturated pole pair (MIN <-> MAX); never negate i64::MIN\n",
            "            assert!((a == i64::MIN && b == i64::MAX)\n",
            "                || (a == i64::MAX && b == i64::MIN), \"tan pole pair broken for {x}\");\n",
            "        } else {\n",
            "            assert_eq!(b, -a, \"tan(-x) != -tan(x) for {x}\");\n",
            "        }\n    }\n}\n\n",
            "#[test]\nfn even_symmetry_cos() {\n",
            "    for &(x, _) in GOLDEN_COS {\n",
            "        let a = cos(Fix::from_raw(x)).raw();\n",
            "        let b = cos(Fix::from_raw(x.wrapping_neg())).raw();\n",
            "        assert_eq!(a, b, \"cos(-x) != cos(x) for input {x}\");\n    }\n}\n\n",
            "#[test]\nfn accuracy_audit() {\n",
            "    let (mut ms, mut mc, mut mt) = (0u32, 0u32, 0u32);\n",
            "    for &(x, s, c, t, us, uc, ut) in AUDIT {\n",
            "        assert_eq!(sin(Fix::from_raw(x)).raw(), s);\n",
            "        assert_eq!(cos(Fix::from_raw(x)).raw(), c);\n",
            "        assert_eq!(tan(Fix::from_raw(x)).raw(), t);\n",
            "        ms = ms.max(us);\n        mc = mc.max(uc);\n        mt = mt.max(ut);\n    }\n",
            "    assert!(ms <= %d, \"sin ulp {{ms}} exceeds bound\");\n" % s_lim,
            "    assert!(mc <= %d, \"cos ulp {{mc}} exceeds bound\");\n" % c_lim,
            "    assert!(mt <= %d, \"tan ulp {{mt}} exceeds bound\");\n}\n\n" % t_lim,
            "#[test]\nfn golden_exact_inverse() {\n",
            "    for &(x, want) in GOLDEN_ASIN {\n",
            "        assert_eq!(asin(Fix::from_raw(x)).raw(), want, \"asin raw mismatch for {x}\");\n    }\n",
            "    for &(x, want) in GOLDEN_ACOS {\n",
            "        assert_eq!(acos(Fix::from_raw(x)).raw(), want, \"acos raw mismatch for {x}\");\n    }\n",
            "    for &(x, want) in GOLDEN_ATAN {\n",
            "        assert_eq!(atan(Fix::from_raw(x)).raw(), want, \"atan raw mismatch for {x}\");\n    }\n",
            "    for &(y, x, want) in GOLDEN_ATAN2 {\n",
            "        assert_eq!(atan2(Fix::from_raw(y), Fix::from_raw(x)).raw(), want,\n",
            "            \"atan2 raw mismatch for {y},{x}\");\n    }\n}\n\n",
            "#[test]\nfn inverse_identities() {\n",
            "    // exact construction identities over every golden input\n",
            "    let hp = asin(Fix::from_raw(1i64 << 32)).raw(); // pi/2\n",
            "    let pi = acos(Fix::from_raw(-(1i64 << 32))).raw(); // pi\n",
            "    for &(x, _) in GOLDEN_ASIN {\n",
            "        if x == i64::MIN { continue; } // wrapping_neg(MIN) == MIN\n",
            "        let a = asin(Fix::from_raw(x)).raw();\n",
            "        let c = acos(Fix::from_raw(x)).raw();\n",
            "        assert_eq!(a + c, hp, \"asin+acos != pi/2 for {x}\");\n",
            "        let n = x.wrapping_neg();\n",
            "        assert_eq!(asin(Fix::from_raw(n)).raw(), -a, \"asin(-x) != -asin(x) for {x}\");\n",
            "        assert_eq!(acos(Fix::from_raw(n)).raw(), pi - c, \"acos(-x) != pi-acos(x) for {x}\");\n",
            "    }\n",
            "    for &(x, _) in GOLDEN_ATAN {\n",
            "        if x == i64::MIN { continue; }\n",
            "        let a = atan(Fix::from_raw(x)).raw();\n",
            "        assert_eq!(atan(Fix::from_raw(x.wrapping_neg())).raw(), -a,\n",
            "            \"atan(-x) != -atan(x) for {x}\");\n",
            "    }\n",
            "    for &(y, x, _) in GOLDEN_ATAN2 {\n",
            "        if y == 0 || y == i64::MIN { continue; }\n",
            "        let a = atan2(Fix::from_raw(y), Fix::from_raw(x)).raw();\n",
            "        let b = atan2(Fix::from_raw(y.wrapping_neg()), Fix::from_raw(x)).raw();\n",
            "        assert_eq!(b, -a, \"atan2(-y,x) != -atan2(y,x) for {y},{x}\");\n",
            "    }\n}\n\n",
            "#[test]\nfn accuracy_audit_inverse() {\n",
            "    let (mut ma, mut mc, mut mt, mut m2) = (0u32, 0u32, 0u32, 0u32);\n",
            "    for &(x, a, c, ua, uc) in AUDIT_INV {\n",
            "        assert_eq!(asin(Fix::from_raw(x)).raw(), a);\n",
            "        assert_eq!(acos(Fix::from_raw(x)).raw(), c);\n",
            "        ma = ma.max(ua);\n        mc = mc.max(uc);\n    }\n",
            "    for &(x, t, ut) in AUDIT_ATAN {\n",
            "        assert_eq!(atan(Fix::from_raw(x)).raw(), t);\n",
            "        mt = mt.max(ut);\n    }\n",
            "    for &(y, x, r, u2) in AUDIT_ATAN2 {\n",
            "        assert_eq!(atan2(Fix::from_raw(y), Fix::from_raw(x)).raw(), r);\n",
            "        m2 = m2.max(u2);\n    }\n",
            "    assert!(ma <= %d, \"asin ulp {{ma}} exceeds bound\");\n" % a_lim,
            "    assert!(mc <= %d, \"acos ulp {{mc}} exceeds bound\");\n" % ac_lim,
            "    assert!(mt <= %d, \"atan ulp {{mt}} exceeds bound\");\n" % at_lim,
            "    assert!(m2 <= %d, \"atan2 ulp {{m2}} exceeds bound\");\n}\n\n" % a2_lim,
            "#[test]\nfn golden_exact_explog() {\n",
            "    for &(x, want) in GOLDEN_EXP {\n",
            "        assert_eq!(exp(Fix::from_raw(x)).raw(), want, \"exp raw mismatch for {x}\");\n    }\n",
            "    for &(x, want) in GOLDEN_LOG {\n",
            "        assert_eq!(log(Fix::from_raw(x)).raw(), want, \"log raw mismatch for {x}\");\n    }\n",
            "    // exact corner cases\n",
            "    assert_eq!(exp(Fix::ZERO).raw(), 1i64 << 32);\n",
            "    assert_eq!(log(Fix::ONE).raw(), 0);\n",
            "    assert_eq!(log(Fix::ZERO), Fix::MIN);\n",
            "    assert_eq!(log(Fix::from_raw(-1)), Fix::MIN);\n",
            "}\n\n",
            "#[test]\nfn accuracy_audit_explog() {\n",
            "    let (mut me, mut ml) = (0u32, 0u32);\n",
            "    for &(x, e, ue) in AUDIT_EXP {\n",
            "        assert_eq!(exp(Fix::from_raw(x)).raw(), e);\n",
            "        me = me.max(ue);\n    }\n",
            "    for &(x, l, ul) in AUDIT_LOG {\n",
            "        assert_eq!(log(Fix::from_raw(x)).raw(), l);\n",
            "        ml = ml.max(ul);\n    }\n",
            "    assert!(me <= %d, \"exp ulp {{me}} exceeds bound\");\n" % e_lim,
            "    assert!(ml <= %d, \"log ulp {{ml}} exceeds bound\");\n}\n" % l_lim]
    with open(path, "w") as f:
        f.writelines(body)


# ---------------------------------------------------------------- main

def main():
    os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tests"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "codegen"), exist_ok=True)

    grid = audit_grid()
    print("audit grid: %d points" % len(grid), flush=True)

    # sin on [-pi/4, pi/4]: degree 9 (N=10) and degree 11 (N=12)
    # cos on [-pi/4, pi/4]: degree 10 (N=11) and degree 12 (N=13)
    cands = {}
    for ns, nc, tag in ((10, 11, "9/10"), (12, 13, "11/12")):
        cs, es = fit(msin, -pi / 4, pi / 4, ns)
        cc, ec = fit(mcos, -pi / 4, pi / 4, nc)
        cands[tag] = (cs, es, cc, ec)
        print("chebyfit deg %s: sin_err=%s cos_err=%s" %
              (tag, mp.nstr(es, 3), mp.nstr(ec, 3)), flush=True)

    chosen = None
    for tag in ("9/10", "11/12"):
        cs, es, cc, ec = cands[tag]
        keep_s = [c for i, c in enumerate(cs) if i % 2 == 1]
        keep_c = [c for i, c in enumerate(cc) if i % 2 == 0]
        assert len(keep_s) == len(cs) // 2 and len(keep_c) == len(cc) // 2 + 1
        sp = Poly("sin_deg" + tag.split("/")[0], keep_s)
        cp = Poly("cos_deg" + tag.split("/")[1], keep_c)
        print("simulating degree pair %s (coeff quant err <= %s)..." %
              (tag, mp.nstr(max(sp.quant_err, cp.quant_err), 3)), flush=True)
        stats, golden, audrows = audit(sp, cp, grid, collect_golden=True)
        print("degree pair %s: sin %.3f ulps (at %d), cos %.3f ulps (at %d), "
              "tan %.3f ulps (at %d)"
              % (tag, stats["sin"][0], stats["sin"][1],
                 stats["cos"][0], stats["cos"][1],
                 stats["tan"][0], stats["tan"][1]), flush=True)
        if (stats["sin"][0] <= 2.0 and stats["cos"][0] <= 2.0
                and stats["tan"][0] <= 6.0) or tag == "11/12":
            chosen = (tag, sp, cp, stats, golden, audrows)
            if stats["sin"][0] <= 2.0 and stats["cos"][0] <= 2.0:
                break

    tag, sp, cp, stats, golden, audrows = chosen
    deg_s, deg_c = (int(t) for t in tag.split("/"))
    limits = (int(stats["sin"][0]) + 2, int(stats["cos"][0]) + 2,
              int(stats["tan"][0]) + 3)
    print("chosen: sin deg %d, cos deg %d; bounds sin %d, cos %d, tan %d ulps"
          % (deg_s, deg_c, limits[0], limits[1], limits[2]))

    # thin the golden set: all specials/boundaries/PH-worst + a random sample
    ph_raw, ph_min_d = ph_worst()
    # guaranteed margin: constant error 2^-162 vs closest approach; ceil makes
    # it a lower bound (min_d <= 2^-ceil(-log2(min_d)) is false -> use ceil:
    # min_d >= 2^-ceil(-log2(min_d)) holds, so margin >= 162 - ceil(.))
    margin_bits = 162 - int(mp.ceil(-mp.log(ph_min_d, 2)))
    ph_set = set(ph_raw)
    mis = sum(1 for x in ph_raw if old_n_sim(abs(x)) != ph_n(abs(x)))
    print("PH adversarial audit: %d raws, closest half-integer approach "
          "2^%.1f in x*2/pi units (constant error 2^-162 -> %d bits of "
          "margin); the old two-limb n misrounds %d of them"
          % (len(ph_raw), float(mp.log(ph_min_d, 2)), margin_bits, mis),
          flush=True)
    nfix = len(specials()) + len(boundaries()) + len(ph_raw)
    gold = golden[:nfix]
    rest = golden[nfix:]
    gold += random.sample(rest, min(80, len(rest)))
    # audit rows must be pole-free (tan ulp defined) -> drop saturated rows
    pole_free = [r for r in audrows
                 if not (r[3] == I64_MAX or r[3] == I64_MIN)]
    # every adversarial reduction point is forced into the audit table
    # every adversarial reduction point is forced into the audit table,
    # topped up with a random sample of the ordinary rows
    aud = [r for r in pole_free if r[0] in ph_set]
    rest_rows = [r for r in pole_free if r[0] not in ph_set]
    aud += random.sample(rest_rows, max(0, 72 - len(aud)))

    # ---- inverse trigonometric functions ------------------------------------
    # asin(x) = x*R(x^2), R(t) = asin(sqrt t)/sqrt t on t in [0, 1/4]
    # atan(x) = x*R(x^2), R(t) = atan(sqrt t)/sqrt t on t in [0, 1]
    def r_asin(t):
        return masin(msqrt(t)) / msqrt(t) if t else mpf(1)

    def r_atan(t):
        return matan(msqrt(t)) / msqrt(t) if t else mpf(1)

    thresh = mpf(2) ** (-37)

    def fit_best(f, a, b, degs, label):
        best = None
        for N in degs:
            cs, err = fit(f, a, b, N)
            print("chebyfit %s deg %d: err=%s"
                  % (label, N - 1, mp.nstr(err, 3)), flush=True)
            best = (N, cs, err)
            if err <= thresh:
                break
        return best

    na, ca, ea = fit_best(r_asin, 0, mpf(1) / 4, (9, 11, 13, 15), "asin")
    nt, ct, et = fit_best(r_atan, 0, mpf(1), (13, 15, 17, 19), "atan")
    ap = Poly("asin_deg%d" % (na - 1), ca)
    tp = Poly("atan_deg%d" % (nt - 1), ct)
    print("inverse fits: asin deg %d (err %s), atan deg %d (err %s); "
          "quant err <= %s" % (na - 1, mp.nstr(ea, 3), nt - 1, mp.nstr(et, 3),
                               mp.nstr(max(ap.quant_err, tp.quant_err), 3)),
          flush=True)

    igrid = inv_grid()
    agrid = grid + atan_extras()
    pairs = atan2_grid()
    print("inverse grids: %d asin/acos, %d atan, %d atan2 points"
          % (len(igrid), len(agrid), len(pairs)), flush=True)
    istats, ginv, gatan, gat2, audinv = audit_inv(ap, tp, igrid, agrid,
                                                  pairs, collect=True)
    print("inverse audit: asin %.3f ulps (at %d), acos %.3f (at %d), "
          "atan %.3f (at %d), atan2 %.3f (at %s)"
          % (istats["asin"][0], istats["asin"][1], istats["acos"][0],
             istats["acos"][1], istats["atan"][0], istats["atan"][1],
             istats["atan2"][0], istats["atan2"][1]), flush=True)

    inv_limits = (int(istats["asin"][0]) + 2, int(istats["acos"][0]) + 2,
                  int(istats["atan"][0]) + 2, int(istats["atan2"][0]) + 2)
    print("chosen: asin deg %d, atan deg %d; inverse bounds asin %d, acos %d, "
          "atan %d, atan2 %d ulps"
          % (na - 1, nt - 1, inv_limits[0], inv_limits[1], inv_limits[2],
             inv_limits[3]))

    # thin the inverse golden sets: corners + handpicked dust + random sample
    audatan = [(V, rt, ulps(rt, ref_atan(V)))
               for (V, rt) in random.sample(gatan, min(50, len(gatan)))]
    audat2 = [(Y, X, r2, ulps(r2, ref_atan2(Y, X)))
              for (Y, X, r2) in random.sample(gat2, min(40, len(gat2)))]
    nfix_inv = len(inv_specials()) + len(inv_boundaries())
    ginv = (ginv[:nfix_inv]
            + random.sample(ginv[nfix_inv:], min(150, len(ginv) - nfix_inv)))
    nex = len(atan_extras())
    gatan = (gatan[:nfix] + gatan[len(gatan) - nex:]
             + random.sample(gatan[nfix:len(gatan) - nex], 120))
    nfix_2 = 35  # fixed atan2 pairs minus (0, 0), which is asserted, not kept
    gat2 = (gat2[:nfix_2]
            + random.sample(gat2[nfix_2:], min(120, len(gat2) - nfix_2)))
    audinv = random.sample(audinv, min(50, len(audinv)))

    # ---- exp / log -----------------------------------------------------------
    # exp(x) = 2^k * exp(r), k = round_half_up(x*log2(e)) (exact product),
    # r = x - k*ln2 in [-ln2/2, ln2/2], minimax in r
    l2h = mlog(2) / 2
    thresh_el = mpf(2) ** (-37)
    best = None
    for N in (10, 11, 12, 13):
        cs, err = fit(mexp, -l2h, l2h, N)
        print("chebyfit exp deg %d: err=%s" % (N - 1, mp.nstr(err, 3)),
              flush=True)
        best = (N, cs, err)
        if err <= thresh_el:
            break
    ne, ce, ee = best
    ep = Poly("exp_deg%d" % (ne - 1), ce)
    # log(m) = 2*s*R(s^2) with EXACT atanh coefficients 1/(2n+1), n = 0..10
    log_repr = [int(mp.floor(CS / (2 * n + 1) + mpf('0.5'))) for n in range(11)]
    tail = 2 * (mpf(1) / 3) * (mpf(1) / 9) ** 11 / (23 * (1 - mpf(1) / 9))
    print("exp fit: deg %d (err %s, quant err %s); log series degree 20 in s "
          "(tail <= %s)" % (ne - 1, mp.nstr(ee, 3), mp.nstr(ep.quant_err, 3),
                            mp.nstr(tail, 3)), flush=True)

    egrid, nfix_e = exp_grid()
    lgrid, nfix_l = log_grid()
    print("exp/log grids: %d exp (%d structural), %d log (%d structural)"
          % (len(egrid), nfix_e, len(lgrid), nfix_l), flush=True)
    elstats, egold, lgold, aud_e, aud_l = audit_explog(ep.repr, log_repr,
                                                       egrid, lgrid)
    targets_n, targets_x, tmin = exp_k_targets()
    margin_k = 124 - int(mp.ceil(-mp.log(tmin, 2)))
    mis_k = sum(1 for t in targets_x
                if exp_k_sim(t) != int(mp.floor(mpf(t) / A32 / mlog(2)
                                                + mpf('0.5'))))
    print("exp k-boundary audit: %d target neighborhoods, closest approach "
          "2^%.1f in x*log2(e) units (constant error 2^-125 -> %d bits of "
          "margin); %d/%d target rows disagree with the 60-digit k"
          % (len(targets_n), float(mp.log(tmin, 2)), margin_k, mis_k,
             len(targets_x)), flush=True)
    print("exp/log audit: exp %d ulps (at %d), log %d ulps (at %d)"
          % (elstats["exp"][0], elstats["exp"][1], elstats["log"][0],
             elstats["log"][1]), flush=True)
    el_limits = (int(elstats["exp"][0]) + 2, int(elstats["log"][0]) + 2)

    # thin the exp/log golden sets: structural rows + a random sample;
    # force the k-boundary and normalization-boundary rows into the audits
    egold = egold[:nfix_e] + random.sample(egold[nfix_e:],
                                           min(80, len(egold) - nfix_e))
    lgold = lgold[:nfix_l] + random.sample(lgold[nfix_l:],
                                           min(80, len(lgold) - nfix_l))
    xset = set(targets_x)
    aud_e_f = [r for r in aud_e if r[0] in xset and r[2] is not None]
    rest_e = [r for r in aud_e if r[0] not in xset and r[2] is not None]
    aud_e = aud_e_f + random.sample(rest_e, max(0, 96 - len(aud_e_f)))
    pset = set(1 << (j + 32) for j in range(-32, 31))
    aud_l_f = [r for r in aud_l if r[0] in pset and r[2] is not None]
    rest_l = [r for r in aud_l if r[0] not in pset and r[2] is not None]
    aud_l = aud_l_f + random.sample(rest_l, max(0, 96 - len(aud_l_f)))

    allstats = dict(stats)
    allstats.update(istats)
    emit_consts(os.path.join(OUT, "src", "consts.rs"), sp, cp, ap, tp,
                allstats, deg_s, deg_c, na - 1, nt - 1, len(grid), len(igrid),
                (PH0, PH1, PH2, PH3, PH4, PH5), margin_bits,
                ep.repr, log_repr, (LN2_0, LN2_1, LN2_2, LN2_3),
                (EL0, EL1, EL2, EL3, EL4), LN2_62, elstats, ne - 1,
                len(egrid), len(lgrid))
    emit_golden(os.path.join(OUT, "tests", "golden.rs"), gold, aud, limits,
                ginv, gatan, gat2, audinv, audatan, audat2, inv_limits,
                egold, aud_e, lgold, aud_l, el_limits)
    shutil.copy2(os.path.abspath(__file__),
                 os.path.join(OUT, "codegen", "gen_sin_coeffs.py"))

    print("wrote src/consts.rs (%d/%d/%d/%d/%d/%d sin/cos/asin/atan/exp/log "
          "coeffs), tests/golden.rs (%d forward vectors x3 fns, %d audit rows,"
          " %d inv pairs, %d atan vectors, %d atan2 vectors, %d exp vectors, "
          "%d log vectors, %d/%d exp/log audit rows)"
          % (len(sp.repr), len(cp.repr), len(ap.repr), len(tp.repr),
             len(ep.repr), len(log_repr), len(gold), len(aud), len(ginv),
             len(gatan), len(gat2), len(egold), len(lgold), len(aud_e),
             len(aud_l)))
    print("HP0=%d HP1=%d HP2=%d PH_LIMBS=%d/%d/%d/%d/%d/%d B192=%d"
          % (HP0, HP1, HP2, PH0, PH1, PH2, PH3, PH4, PH5, B192))
    print("SIN_REPR=%s" % sp.repr)
    print("COS_REPR=%s" % cp.repr)
    print("ASIN_REPR=%s" % ap.repr)
    print("ATAN_REPR=%s" % tp.repr)


if __name__ == "__main__":
    sys.exit(main())
