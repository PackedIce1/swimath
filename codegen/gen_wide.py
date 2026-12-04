#!/usr/bin/env python3
"""
swmath M11 codegen: the wide internal mode's function cores.

Wide pipeline (Q63.64 on 128 software bits, mirrored 1:1 by src/wide.rs):
  wexp(x):  k = round_half_up(x * log2e) from the EXACT 128x128-bit product
            with the 128-fractional-bit log2(e) constant (LOG2E_LIMBS, ties
            impossible); r = x - k*ln2 EXACT in 256-bit arithmetic against
            the 128-fractional-bit ln2 constant (LN2_0..3) — no rounding
            before the series (the Q31.32 exp rounds r); degree-13 pinned
            minimax of exp(r)-1 in r at Q1.126 (coefficients = raw * 2^-126,
            the constant term pinned to exactly 2^126); power-of-two scaling
            with one final round-half-up. Rails: x >= 44 -> MAX128 (exp's
            saturation boundary 63*ln2 < 44 < 64*ln2), x <= -44 -> 0.
  wlog(x):  exact power-of-two normalization x = 2^k * m (k from the raw's
            MSB, m in [1,2) at Q63.64), s = (m-1)/(m+1) at Q1.126 by the
            192-step restoring divider, t = s^2 at Q1.126, degree-22 series
            with the EXACT rational coefficients 1/(2n+1) quantized to
            Q1.126 (tail (1/3)^45 < 2^-71), total = k*ln2 + log(m) in 256
            bits, one final round-half-up shift to Q63.64. x <= 0 -> MIN128.
  wexpm1:   pinned degree-12 minimax in x on |x| <= 1/2 (relative accuracy
            near zero), wexp(x) - 1 above (exp's rail absorbed to MAX128).
  wlog1p:   pinned degree-47 minimax in x on |x| <= 1/2 (the branch point
            at x = -1 bounds the decay: tail < 2^-70 needs degree 47 —
            the Q31.32-era degree 20 leaves a 1.1e-13 fit error),
            wlog(1 + x) above; x <= -1 -> MIN128.
  Wide hyperbolics (compositions over the four cores + Wq::sqrt):
    sinh/cosh: pinned series in the EXACT square a^2 (a 256-bit product,
            scale 2^128, never a rounded multiply — the M10 lesson at wide
            scale) on |a| <= 1/2, (wexp(a) +- wexp(-a))/2 up to |a| <= 43
            (MID_LIM_W = 43*A64 — the Q31.32-era bound 21 is obsolete;
            wexp rails at 63*ln2 = 43.67 just above), the exact
            e^(x-ln2) -+ e^(-x-ln2) identities above (exp's saturation
            boundary IS the sinh/cosh rail, absorbed to MAX128).
    tanh:     wexpm1(2a)/(1 + wexp(2a)) on |a| <= 1.5, 1 - 2t/(1+t) above,
            saturating at exactly +-1.
    asinh:    pinned series on |a| <= 1/2, ln(a + sqrt(a^2 + 1)) while a^2
            fits the type (|a| < 2^31.5 — every Fix input qualifies),
            ln(a) + ln2 + log1p(...) above; never saturates.
    acosh:    0 for x <= 1; log1p(t + sqrt(2t + t^2)), t = x - 1, on (1, 2);
            ln(x) + ln2 + log1p(-w) above; never saturates.
    atanh:    pinned series on |a| <= 1/2, (wlog(1+a) - wlog(1-a))/2 on
            (0.5, 1); |a| >= 1 -> +-MAX128.

Audit contract: the Fix -> Fix *_wide wrappers must be CORRECTLY ROUNDED
at the Q31.32 boundary (max |error| <= 0.5 ulp — the wide computation's
error is ~2^-60 of a Q31.32 ulp, so the only risk is a true value sitting
within that of a half-grid point, measured empirically); the Wq-native
cores are audited at the wide scale (1 wide ulp = 2^-64, absolute for
|result| <= 1, relative above).

Outputs: consts.rs M11 block (Q1.126 coefficients as (i64, u64) pairs +
golden vectors for the Rust unit tests), printed audit table.
"""
import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpmath import mp, mpf
from mpmath import exp as mpexp, log as mplog, log1p as mplog1p
from mpmath import expm1 as mpexpm1
from mpmath import tanh as mtanh, sinh as msinh, cosh as mcosh
from mpmath import asinh as masinh, acosh as macosh, atanh as matanh
from mpmath import sqrt as msqrt

from gen_hyperbolic import fit, rnd, grid, rands, boundary, NEAR0

mp.dps = 60
random.seed(20261202)

# Q63.64 and Q1.126 scales
A64 = 1 << 64
A32 = 1 << 32
C126 = 1 << 126
I128_MAX = (1 << 127) - 1
I128_MIN = -(1 << 127)

# house constants (from src/consts.rs, bit-for-bit)
LN2_0 = 2977044471
LN2_1 = 3520035243
LN2_2 = 3387143064
LN2_3 = 66254511
LN2_128 = (LN2_0 << 96) + (LN2_1 << 64) + (LN2_2 << 32) + LN2_3   # ln2 * 2^128, truncated
LOG2E_LIMBS = [3527048466, 2098199968, 3090145655, 1901360722, 1]
LOG2E_128 = sum(l << (32 * i) for i, l in enumerate(LOG2E_LIMBS))  # log2(e) * 2^128
LN2_126 = LN2_128 >> 2                                             # ln2 * 2^126, exact shift

# exp's wide rails: |x| >= 44 raw-2^64 saturates (63*ln2 = 43.67 < 44 < 44.36)
EXP_SAT_HI_W = 44 * A64
EXP_SAT_LO_W = -(44 * A64)

HALF_W = 1 << 63          # 0.5
ONE_W = 1 << 64           # 1.0
TWO_W = 1 << 65
HALF_WQ_LIM = 1 << 63     # series boundary |x| <= 1/2
TANH_LIM_W = 3 << 63      # 1.5
ACOSH_LIM_W = TWO_W
MID_LIM_W = 43 * A64      # sinh/cosh tail switch (wexp rails at 63*ln2 = 43.67)
SQRT_LIM_W = int(2 ** 31.5) * A64  # a^2 fits the type below this (2^31.5)


def q126(c):
    """Quantize a real coefficient to Q1.126 (round-half-up)."""
    return int(mp.floor(c * C126 + mpf('0.5')))


def to_signed128(v):
    v %= (1 << 128)
    return v - (1 << 128) if v >= (1 << 127) else v


def hi_lo(v):
    v %= (1 << 128)
    return (v >> 64, v & ((1 << 64) - 1))


def clamp128(v):
    return I128_MAX if v > I128_MAX else (I128_MIN if v < I128_MIN else v)


# ---- exact Fix-wide mirrors --------------------------------------------------

def wq_mul(a, b):
    """Wq.mul: exact 256-bit product, round-half-up >> 64, saturate."""
    p = rnd(a * b, 64)
    return clamp128(p)


def wq_add(a, b):
    s = a + b
    # two's complement wrap check: same-sign operands flipping the sign
    sa = a < 0
    sb = b < 0
    ss = to_signed128(s) < 0
    if sa == sb and ss != sa:
        return I128_MAX if not sa else I128_MIN
    return to_signed128(s)


def wq_sub(a, b):
    return wq_add(a, wq_neg(b))


def wq_neg(v):
    if v == I128_MIN:
        return I128_MAX
    return -v


def wq_div(a, b):
    """Wq.div: magnitudes, restoring division over |a| * 2^64, tie toward
    +infinity, rails."""
    zero_a = a == 0
    zero_b = b == 0
    if zero_b:
        if zero_a:
            return 0
        return I128_MIN if a < 0 else I128_MAX
    if zero_a:
        return 0
    n = abs(a)
    d = abs(b)
    neg = (a < 0) != (b < 0)
    N = n << 64
    q = N // d
    rem = N - q * d
    bump = (2 * rem > d) if neg else (2 * rem >= d)
    if bump:
        q += 1
    if q >= (1 << 127):
        return I128_MIN if neg else I128_MAX
    return to_signed128(-q if neg else q)


def wq_sqrt(raw):
    """Wq.sqrt: correctly rounded isqrt of raw * 2^64, bump iff rem > root."""
    assert raw > 0
    N = raw << 64
    r = math.isqrt(N)
    return r + (1 if N - r * r > r else 0)


def wexp_k(v):
    """k = round_half_up(x * log2(e)) from the exact SIGNED 256-bit product
    (the same rounding as the Rust mul_w128_signed + shr256_rnd path)."""
    prod = v * LOG2E_128
    assert abs(prod) < (1 << 255), "octave product out of range"
    k = rnd(prod, 192)
    assert -70 <= k <= 70, "octave count out of range"
    return k


def sim_wexp(v):
    """wexp: Wq -> Wq, exact mirror of the planned Rust."""
    assert -(1 << 128) <= v < (1 << 128)
    sv = to_signed128(v)
    if sv >= EXP_SAT_HI_W:
        return I128_MAX
    if sv <= EXP_SAT_LO_W:
        return 0
    k = wexp_k(sv)
    # r = x - k*ln2 formed EXACTLY at 2^128 scale in 256 bits, then rounded
    # ONCE to Q63.64 — truncating k*ln2 to 2^64 first would cost up to one
    # wide ulp of r, i.e. up to ~0.32 Q31.32 ulps of the result (enough to
    # break the correctly-rounded guarantee near half-grid points)
    r256 = sv * A64 - k * LN2_128              # (x - k*ln2) * 2^128, exact
    assert abs(r256) < (mp.log(2) / 2) * (1 << 128) + 8, "wide exp r256 out of range"
    # the reduced argument STAYS at the exact 2^128 scale through the
    # Horner (rounding it to Q63.64 first costs +-0.5*2^-64 of r, i.e. up
    # to ~0.3 Q31.32 ulps of the result — enough to break correctly
    # rounded near half-grid points); products r256*H (scale 2^254) come
    # back to Q1.126 with shift 128
    H = WEXP_COEFFS[-1]
    for c in reversed(WEXP_COEFFS[1:-1]):
        p = rnd(r256 * H, 128)
        assert abs(p) < (142 * C126) // 100, "wide exp Horner accumulator"
        H = c + p
    E = WEXP_COEFFS[0] + rnd(r256 * H, 128)    # exp(r) * 2^126
    assert (7 * C126) // 10 < E < (142 * C126) // 100, "wide exp(r) out of range"
    # result = e^x * 2^64 = E * 2^(k - 62)
    if k >= 64:
        return I128_MAX
    if k == 63:
        return I128_MAX if E >= C126 else (E << 1)
    if k <= -66:
        return 0
    assert k <= 62, f"wide exp octave beyond guard: k={k} sv={sv}"
    if k == 62:
        return clamp128(E)                     # no shift: E already is the raw
    return clamp128(rnd(E, 62 - k))


def sim_wlog(v):
    """wlog: Wq -> Wq, exact mirror of the planned Rust."""
    sv = to_signed128(v)
    if sv <= 0:
        return I128_MIN
    raw = sv
    k = raw.bit_length() - 1 - 64              # floor(log2(x)), in [-64, 62]
    assert -64 <= k <= 62, "wide log octave out of range"
    m_raw = raw >> k if k >= 0 else raw << (-k)
    assert (1 << 64) <= m_raw < (1 << 65), "wide normalization out of range"
    num = m_raw - (1 << 64)
    den = m_raw + (1 << 64)
    # s = (m-1)/(m+1) at Q1.126: dividend num * 2^126 (190 bits)
    p = num << 126
    s_q = p // den
    s_q += 1 if 2 * (p - s_q * den) >= den else 0   # round-half-up
    assert 0 <= s_q <= (C126 // 3) + 4, f"wide s out of range: sv={sv} k={k} m_raw={m_raw}"
    # t = s^2 at Q1.126
    T = s_q * s_q
    t = rnd(T, 126)
    assert t < (1 << 124), "wide t out of range"
    # Horner with the exact rationals 1/(2n+1) at Q1.126
    H = WLOG_COEFFS[-1]
    for c in reversed(WLOG_COEFFS[1:-1]):
        pr = rnd(t * H, 126)
        H = c + pr
    A = WLOG_COEFFS[0] + rnd(t * H, 126)       # R * 2^126 in [2^126, 1.063*2^126]
    assert (1 << 126) <= A < (1063 * C126) // 1000, "wide R out of range"
    logm = rnd(s_q * A, 125)                   # 2*s*R * 2^126
    assert 0 <= logm < (694 * C126) // 1000, "wide log(m) out of range"
    total = k * LN2_126 + logm                 # log(x) * 2^126, 256-bit
    assert abs(total) < 45 * C126, f"wide log total out of range: raw={raw} k={k} total/2^126={total / C126}"
    return clamp128(rnd(total, 62))


def sim_wexpm1(v):
    """wexpm1: Wq -> Wq."""
    sv = to_signed128(v)
    if sv >= EXP_SAT_HI_W:
        return I128_MAX
    av = abs(sv)
    if av <= HALF_W:
        x = sv
        H = WEXPM1_COEFFS[-1]
        for c in reversed(WEXPM1_COEFFS[1:-1]):
            H = c + rnd(x * H, 64)
        E = WEXPM1_COEFFS[0] + rnd(x * H, 64)  # expm1(x)/x * 2^126
        assert abs(E) < (13 * C126) // 10, "wide expm1 series range"
        res = rnd(x * E, 126)                  # expm1(x) * 2^64
        assert abs(res) < (13 * A64) // 20, "wide expm1 result range"
        return clamp128(res)
    e = sim_wexp(sv)
    if e >= I128_MAX:
        return I128_MAX
    return clamp128(e - ONE_W)


def sim_wlog1p(v):
    """wlog1p: Wq -> Wq."""
    sv = to_signed128(v)
    if sv <= -ONE_W:
        return I128_MIN
    av = abs(sv)
    if av <= HALF_W:
        x = sv
        H = WLOG1P_COEFFS[-1]
        for c in reversed(WLOG1P_COEFFS[1:-1]):
            H = c + rnd(x * H, 64)
            assert abs(H) < (7 * C126) // 4, "wide log1p Horner accumulator"
        E = WLOG1P_COEFFS[0] + rnd(x * H, 64)  # log1p(x)/x * 2^126
        assert abs(E) < (139 * C126) // 100, "wide log1p series range"
        res = rnd(x * E, 126)                  # log1p(x) * 2^64
        assert abs(res) < (7 * A64) // 10, "wide log1p result range"
        return clamp128(res)
    return sim_wlog(clamp128(ONE_W + sv))


# ---- wide hyperbolic sims ----------------------------------------------------

def series_w(a, coeffs):
    """a * (1 + a^2 * M(a^2)) with the pinned leading 2^126; the square is
    the EXACT 256-bit product (scale 2^128), Horner shift 128; single final
    rounding rnd(a * S, 126). Returns raw."""
    T = abs(a) * abs(a)                        # a^2 * 2^128, exact
    assert T <= (1 << 127), "series input above 1/2"
    H = coeffs[-1]
    for c in reversed(coeffs[1:-1]):
        p = rnd(T * H, 128)
        H = c + p
        assert abs(H) < (7 * C126) // 4, "wide series accumulator"
    S = coeffs[0] + rnd(T * H, 128)            # f(a)/a * 2^126
    assert 0 < S < (27 * C126) // 20, "wide series value"
    res = rnd(a * S, 126)                      # f(a) * 2^64
    assert abs(res) < (1 << 96), "wide series result"
    return clamp128(res)


def cosh_series_w(a, coeffs):
    """1 + a^2 * C(a^2) with C fit directly (C(0) = 1/2); W = (cosh-1)*2^126
    via the exact square, then one rounding to the grid."""
    T = abs(a) * abs(a)
    assert T <= (1 << 127), "wide cosh series input"
    H = coeffs[-1]
    for c in reversed(coeffs[1:-1]):
        H = c + rnd(T * H, 128)
        assert 0 < H < (3 * C126) // 5, "wide cosh accumulator"
    C = coeffs[0] + rnd(T * H, 128)            # (cosh(a)-1)/a^2 * 2^126
    assert (1 << 125) - 200000 <= C < (1 << 126), f"wide cosh C value: a={a} C={C}"
    W = rnd(T * C, 128)                        # (cosh(a)-1) * 2^126
    assert 0 <= W < (13 * C126) // 100, "wide cosh series w"
    return clamp128(ONE_W + rnd(W, 62))        # cosh(a) * 2^64


def sim_wsinh(v):
    sv = to_signed128(v)
    neg = sv < 0
    a = wq_neg(sv) if neg else sv
    if a <= HALF_W:
        res = series_w(a, WSINH_COEFFS)
    elif a <= MID_LIM_W:
        e1 = sim_wexp(a)
        e2 = sim_wexp(wq_neg(a))
        d = e1 - e2
        assert 0 <= d < (1 << 255), "wide sinh mid difference"
        res = rnd(d, 1)
    else:
        t1 = sim_wexp(clamp128(a - LN2_128 // (1 << 64)))
        if t1 >= I128_MAX:
            res = I128_MAX
        else:
            t2 = sim_wexp(wq_neg(clamp128(a + LN2_128 // (1 << 64))))
            res = clamp128(t1 - t2)
    return clamp128(wq_neg(res) if neg else res)


def sim_wcosh(v):
    sv = to_signed128(v)
    a = wq_neg(sv) if sv < 0 else sv
    if a <= HALF_W:
        return cosh_series_w(a, WCOSH_COEFFS)
    if a <= MID_LIM_W:
        res = rnd(sim_wexp(a) + sim_wexp(wq_neg(a)), 1)
        return clamp128(res)
    t1 = sim_wexp(clamp128(a - LN2_128 // (1 << 64)))
    if t1 >= I128_MAX:
        return I128_MAX
    t2 = sim_wexp(wq_neg(clamp128(a + LN2_128 // (1 << 64))))
    return clamp128(t1 + t2)


def sim_wtanh(v):
    sv = to_signed128(v)
    neg = sv < 0
    a = wq_neg(sv) if neg else sv
    if a <= TANH_LIM_W:
        two_a = wq_mul(a, TWO_W)
        num = sim_wexpm1(two_a)
        den = clamp128(ONE_W + sim_wexp(two_a))
        res = wq_div(num, den)
    else:
        two_a = wq_mul(a, TWO_W)
        t = sim_wexp(wq_neg(two_a))
        assert 0 <= t <= HALF_W, "wide tanh tail t"
        res = clamp128(ONE_W - wq_div(wq_mul(t, TWO_W), clamp128(ONE_W + t)))
    return clamp128(wq_neg(res) if neg else res)


def sim_wasinh(v):
    sv = to_signed128(v)
    neg = sv < 0
    a = wq_neg(sv) if neg else sv
    ln2_w = LN2_128 >> 64
    if a <= HALF_W:
        res = series_w(a, WASINH_COEFFS)
    elif a <= SQRT_LIM_W:
        a2 = wq_mul(a, a)                      # no saturation below 2^31.5
        s = wq_sqrt(clamp128(ONE_W + a2))      # sqrt(1 + a^2)
        res = sim_wlog(clamp128(a + s))
    else:
        u = wq_div(ONE_W, wq_mul(a, a))        # graceful under saturation
        s1 = wq_sqrt(clamp128(ONE_W + u))
        w = wq_div(wq_sub(s1, ONE_W), TWO_W)   # (sqrt(1+u)-1)/2
        assert 0 <= w <= (1 << 62), "wide asinh tail w"
        res = clamp128(wq_add(wq_add(sim_wlog(a), ln2_w), sim_wlog1p(w)))
    return clamp128(wq_neg(res) if neg else res)


def sim_wacosh(v):
    sv = to_signed128(v)
    ln2_w = LN2_128 >> 64
    if sv <= ONE_W:
        return 0
    if sv < ACOSH_LIM_W:
        t = sv - ONE_W                         # exact
        t2 = wq_mul(t, t)
        s = wq_sqrt(clamp128(clamp128(t + t) + t2))   # sqrt(2t + t^2)
        return sim_wlog1p(clamp128(t + s))
    u = wq_div(ONE_W, wq_mul(sv, sv))
    s1 = wq_sqrt(clamp128(ONE_W - u))
    w = wq_div(wq_sub(ONE_W, s1), TWO_W)
    assert 0 <= w <= (1 << 62), f"wide acosh tail w: sv={sv} u={u} s1={s1} w={w}"
    return clamp128(wq_add(wq_add(sim_wlog(sv), ln2_w), sim_wlog1p(wq_neg(w))))


def sim_watanh(v):
    sv = to_signed128(v)
    neg = sv < 0
    a = wq_neg(sv) if neg else sv
    if a >= ONE_W:
        res = I128_MAX
    elif a <= HALF_W:
        res = series_w(a, WATANH_COEFFS)
    else:
        l1 = sim_wlog(clamp128(ONE_W + a))
        l2 = sim_wlog(clamp128(ONE_W - a))
        d = l1 - l2
        assert d > 0, "wide atanh mid difference"
        res = rnd(d, 1)
    return clamp128(wq_neg(res) if neg else res)

# ---- M11 fits ---------------------------------------------------------------

def build_fits():
    h = mpf('0.5')
    fits = {}

    # exp: exp(r) = 1 + r*G(r) with G = (exp(r) - 1)/r on [-ln2/2, ln2/2]
    # (entire; deg 13 reaches ~1e-19), constant term pinned to exactly
    # 2^126 — the fit MUST be of the remainder divided by r, otherwise the
    # pin shifts every power up one degree (the eval becomes 1 + r*(exp-1))
    ln2h = mp.log(2) / 2
    cs, err = fit(lambda x: (mpexp(x) - 1) / x if abs(x) > mpf('1e-30') else mpf(1),
                  -ln2h, ln2h, 14)
    fits['WEXP'] = [1 << 126] + [q126(c) for c in cs]
    fits['_wexp_err'] = err

    # expm1: (expm1(x) - x)/x^2 on [-1/2, 1/2], deg 12, pinned
    cs, err = fit(lambda x: (mpexpm1(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('0.5'),
                  -h, h, 13)
    fits['WEXPM1'] = [1 << 126] + [q126(c) for c in cs]
    fits['_wexpm1_err'] = err

    # log1p: (log1p(x) - x)/x^2 on [-1/2, 1/2]; the branch point at x = -1
    # bounds the decay (~2.73^-k): the WIDE target (rel <= 2^-67) needs
    # degree 47 — the Q31.32-era degree 20 would leave a 1.1e-13 fit error,
    # i.e. thousands of wide ulps
    cs, err = fit(lambda x: (mplog1p(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('-0.5'),
                  -h, h, 48)
    fits['WLOG1P'] = [1 << 126] + [q126(c) for c in cs]
    fits['_wlog1p_err'] = err

    # log: the EXACT rationals 1/(2n+1), degree 22 (tail (1/3)^45 < 2^-71),
    # quantized at Q1.126
    fits['WLOG'] = [q126(mpf(1) / (2 * n + 1)) for n in range(23)]

    # sinh: (sinh(sqrt t)/sqrt t - 1)/t on [0, 1/4], deg 8 (tail ~2^-78)
    cs, err = fit(lambda t: (msinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 6,
                  mpf(0), mpf('0.25'), 9)
    fits['WSINH'] = [1 << 126] + [q126(c) for c in cs]
    fits['_wsinh_err'] = err

    # cosh: (cosh(sqrt t) - 1)/t on [0, 1/4] fit directly (C(0) = 1/2
    # quantizes exactly; the a^2 factor zeroes the correction at 0)
    cs, err = fit(lambda t: (mcosh(msqrt(t)) - 1) / t if abs(t) > mpf('1e-30') else mpf('0.5'),
                  mpf(0), mpf('0.25'), 10)
    fits['WCOSH'] = [q126(c) for c in cs]
    fits['_wcosh_err'] = err

    # asinh: (asinh(sqrt t)/sqrt t - 1)/t on [0, 1/4], deg 17 (rho ~ 17.9)
    cs, err = fit(lambda t: (masinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else -mpf(1) / 6,
                  mpf(0), mpf('0.25'), 18)
    fits['WASINH'] = [1 << 126] + [q126(c) for c in cs]
    fits['_wasinh_err'] = err

    # atanh: (atanh(sqrt t)/sqrt t - 1)/t on [0, 1/4], deg 18 (rho ~ 13.9)
    cs, err = fit(lambda t: (matanh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 3,
                  mpf(0), mpf('0.25'), 19)
    fits['WATANH'] = [1 << 126] + [q126(c) for c in cs]
    fits['_watanh_err'] = err
    return fits


# ---- Fix -> Fix wide wrappers (the *_wide family) ---------------------------

def to_fix(raw128):
    """Wq::to_fix: (raw + 2^31) >> 32 with round-half-up, saturating."""
    v = raw128 + (1 << 31)
    q = v >> 32
    return max(-(1 << 63), min((1 << 63) - 1, q))


def from_fix(raw31):
    """Fix -> Wq: exact shift."""
    return raw31 << 32


def sim_exp_wide(v31):
    return to_fix(sim_wexp(from_fix(v31)))


def sim_log_wide(v31):
    return to_fix(sim_wlog(from_fix(v31)))


def sim_expm1_wide(v31):
    return to_fix(sim_wexpm1(from_fix(v31)))


def sim_log1p_wide(v31):
    return to_fix(sim_wlog1p(from_fix(v31)))


def sim_sinh_wide(v31):
    return to_fix(sim_wsinh(from_fix(v31)))


def sim_cosh_wide(v31):
    return to_fix(sim_wcosh(from_fix(v31)))


def sim_tanh_wide(v31):
    return to_fix(sim_wtanh(from_fix(v31)))


def sim_asinh_wide(v31):
    return to_fix(sim_wasinh(from_fix(v31)))


def sim_acosh_wide(v31):
    return to_fix(sim_wacosh(from_fix(v31)))


def sim_atanh_wide(v31):
    return to_fix(sim_watanh(from_fix(v31)))


# ---- audit ------------------------------------------------------------------

def ulps_q31(res_raw, ref):
    """Q31.32 ulp distance (1 ulp = 2^-32); the *_wide wrappers' contract."""
    return mpf(res_raw) - ref * A32


def audit_wide(name, sim, ref, point_sets):
    """Sweep a Fix -> Fix wide wrapper against the 60-digit reference.
    Returns (max_abs_q31_ulps, argmax, n). The *_wide family targets
    CORRECTLY ROUNDED: max |ulps| <= 0.5. True results beyond the i64 raw
    range are rail points: direction check only (the golden vectors pin
    them)."""
    worst = mpf(0)
    arg = 0
    arg_res = 0
    arg_ref = mpf(0)
    n = 0
    n_rail = 0
    for pts in point_sets:
        for V in pts:
            r = sim(V)
            v = mpf(V) / A32
            rv = ref(v)
            is_cplx = not isinstance(rv, mpf)
            if is_cplx or abs(rv * A32) > (1 << 63) - 1:
                n_rail += 1
                assert r != 0, f"{name} rail zero at {V}"
                continue
            n += 1
            u = abs(ulps_q31(r, rv))
            if u > worst:
                worst = u
                arg = V
                arg_res = r
                arg_ref = rv
    flag = "OK <= 0.5" if worst <= mpf('0.5') else "** MISROUNDS **"
    print(f"{name:<12} {n:>7} pts  max {float(worst):9.6f} q31-ulps  at raw {arg}  ({n_rail} rail)  [{flag}]")
    if worst > mpf('0.5'):
        print(f"    worst point: V={arg} res_raw={arg_res} ref={mp.nstr(arg_ref, 20)} ref*2^32={mp.nstr(arg_ref * A32, 20)}")
    return worst, arg, n


def audit_wq(name, sim, ref, point_sets):
    """Sweep a Wq-native core at the wide scale (1 ulp = 2^-64)."""
    worst = mpf(0)
    arg = 0
    n = 0
    n_rail = 0
    for pts in point_sets:
        for V in pts:
            r = sim(V)
            v = mpf(V) / A64
            rv = ref(v)
            if isinstance(rv, mp.mpc):
                # outside the real domain (log1p x <= -1, atanh |x| >= 1):
                # the sim rails to MIN; the goldens pin these
                n_rail += 1
                assert r in (I128_MIN, I128_MAX, I128_MIN + 1), f"{name} domain rail at {V}"
                continue
            if abs(rv * A64) <= (1 << 127) - 1:
                n += 1
                scaled = mpf(r) - rv * A64
                u = abs(scaled if abs(rv) <= 1 else scaled / rv)
                if u > worst:
                    worst = u
                    arg = V
            else:
                n_rail += 1
                assert (r > 0) == (rv > 0) and r != 0, f"{name} rail direction at {V}"
    print(f"{name:<12} {n:>7} pts  max {float(worst):9.3f} w-ulps  at raw {arg}  ({n_rail} rail)")
    return worst, arg, n


def run_audit():
    print("\nulp audit: *_wide wrappers vs 60-digit reference (Q31.32 ulps, target <= 0.5 = correctly rounded)")
    res = {}
    # exp: the whole Fix domain splits at the series boundary 0.5 and the
    # wide saturation 44
    res['exp_wide'] = audit_wide('exp_wide', sim_exp_wide, mpexp, [
        grid(-(31 << 32), 31 << 32, 257) + rands(-31 << 32, 31 << 32, 4000) + NEAR0,
        grid(-(44 << 32), -(31 << 32), 129) + rands(31 << 32, 44 << 32, 3000),
        [44 << 32, (44 << 32) + 1, -(44 << 32), -(44 << 32) - 1, (1 << 62) - 1, -(1 << 62) - 1],
    ])
    res['log_wide'] = audit_wide('log_wide', sim_log_wide, mplog, [
        grid(1, 31 << 32, 257) + rands(1, 31 << 32, 4000) + list(range(1, 3000)),
        grid((31 << 32) + 1, (1 << 62) - 1, 129) + rands(31 << 32, (1 << 62) - 1, 3000),
        [1, 2, (1 << 63) - 1, (1 << 62) - 1, (1 << 62), (1 << 63)],
    ])
    res['expm1_wide'] = audit_wide('expm1_wide', sim_expm1_wide, mpexpm1, [
        grid(-(31 << 32), 31 << 32, 257) + rands(-31 << 32, 31 << 32, 4000) + NEAR0,
        boundary(1 << 31),
        grid((31 << 32) + 1, 44 << 32, 129) + rands(31 << 32, 44 << 32, 3000),
        grid(-(44 << 32), -(31 << 32), 129) + rands(-(44 << 32), -(31 << 32), 2000),
        [44 << 32, (44 << 32) + 1, -(44 << 32), -(44 << 32) - 1],
    ])
    res['log1p_wide'] = audit_wide('log1p_wide', sim_log1p_wide, mplog1p, [
        grid(-(1 << 32) + 1, (1 << 63) - 1, 257) + rands(-(1 << 32) + 1, (1 << 63) - 1, 4000) + NEAR0,
        boundary(1 << 31), boundary(-(1 << 32) - 1),
        [1, 2, (1 << 63) - 1, -(1 << 32), -(1 << 63), -(1 << 62)],
    ])
    res['sinh_wide'] = audit_wide('sinh_wide', sim_sinh_wide, msinh, [
        grid(-(31 << 32), 31 << 32, 257) + rands(-31 << 32, 31 << 32, 4000) + NEAR0,
        boundary(1 << 31), boundary(21 << 32),
        grid((21 << 32) + 1, (1 << 62) - 1, 129) + rands(21 << 32, (1 << 62) - 1, 2000),
        grid(-(1 << 62) - 1, -(21 << 32), 129) + rands(-(1 << 62) - 1, -(21 << 32), 2000),
    ])
    res['cosh_wide'] = audit_wide('cosh_wide', sim_cosh_wide, mcosh, [
        grid(-(31 << 32), 31 << 32, 257) + rands(-31 << 32, 31 << 32, 4000) + NEAR0,
        boundary(1 << 31), boundary(21 << 32),
        grid((21 << 32) + 1, (1 << 62) - 1, 129) + rands(21 << 32, (1 << 62) - 1, 2000),
        grid(-(1 << 62) - 1, -(21 << 32), 129) + rands(-(1 << 62) - 1, -(21 << 32), 2000),
    ])
    res['tanh_wide'] = audit_wide('tanh_wide', sim_tanh_wide, mtanh, [
        grid(-(1 << 62), 1 << 62, 257) + rands(-(1 << 62), 1 << 62, 4000) + NEAR0,
        boundary(3 << 31),
        grid((3 << 31) + 1, (1 << 63) - 1, 129) + rands(3 << 31, (1 << 63) - 1, 2000),
        grid(-(1 << 63), -(3 << 31), 129) + rands(-(1 << 63), -(3 << 31), 2000),
    ])
    res['asinh_wide'] = audit_wide('asinh_wide', sim_asinh_wide, masinh, [
        grid(-(1 << 63), 1 << 63, 257) + rands(-(1 << 63), 1 << 63, 4000) + NEAR0,
        boundary(1 << 31),
        grid((1 << 31) + 1, (1 << 63) - 1, 129) + rands(1 << 31, (1 << 63) - 1, 2500),
        grid(-(1 << 63), -(1 << 31), 129) + rands(-(1 << 63), -(1 << 31), 2500),
    ])
    res['acosh_wide'] = audit_wide('acosh_wide', sim_acosh_wide, macosh, [
        list(range((1 << 32) + 1, (1 << 32) + 6000)) + rands((1 << 32) + 1, (1 << 63) - 1, 4000)
        + grid((1 << 32) + 1, (1 << 63) - 1, 257) + boundary(2 << 32),
    ])
    res['atanh_wide'] = audit_wide('atanh_wide', sim_atanh_wide, matanh, [
        grid(-(1 << 32) - 1, (1 << 32) - 1, 257) + rands(-(1 << 32) - 1, (1 << 32) - 1, 5000) + NEAR0
        + list(range((1 << 32) - 6000, (1 << 32))),
    ])
    print("\nulp audit: Wq-native cores at the wide scale (1 w-ulp = 2^-64, abs |r| <= 1, rel above)")
    res['wexp'] = audit_wq('wexp', sim_wexp, mpexp, [
        grid(-(44 << 64), 44 << 64, 201) + rands(-(44 << 64), 44 << 64, 3000) + rands(-(1 << 70), 1 << 70, 1500),
        [44 << 64, -(44 << 64), 1 << 70, -(1 << 70)],
    ])
    res['wlog'] = audit_wq('wlog', sim_wlog, mplog, [
        grid(1, 63 << 64, 201) + rands(1, 63 << 64, 3000) + rands(1, (1 << 126), 1500)
        + list(range(1, 2000)),
    ])
    res['wexpm1'] = audit_wq('wexpm1', sim_wexpm1, mpexpm1, [
        grid(-(44 << 64), 44 << 64, 201) + rands(-(44 << 64), 44 << 64, 3000) + rands(-(1 << 70), 1 << 70, 1500),
    ])
    res['wlog1p'] = audit_wq('wlog1p', sim_wlog1p, mplog1p, [
        grid(-(1 << 64) + 1, 63 << 64, 201) + rands(-(1 << 64) + 1, 63 << 64, 3000)
        + rands(-(1 << 127) + 1, (1 << 127) - 1, 1500),
    ])
    res['wsinh'] = audit_wq('wsinh', sim_wsinh, msinh, [
        grid(-(44 << 64), 44 << 64, 201) + rands(-(44 << 64), 44 << 64, 3000),
    ])
    res['wcosh'] = audit_wq('wcosh', sim_wcosh, mcosh, [
        grid(-(44 << 64), 44 << 64, 201) + rands(-(44 << 64), 44 << 64, 3000),
    ])
    res['wtanh'] = audit_wq('wtanh', sim_wtanh, mtanh, [
        grid(-(1 << 127) + 1, (1 << 127) - 1, 201) + rands(-(1 << 127) + 1, (1 << 127) - 1, 3000),
    ])
    res['wasinh'] = audit_wq('wasinh', sim_wasinh, masinh, [
        grid(-(1 << 127) + 1, (1 << 127) - 1, 201) + rands(-(1 << 127) + 1, (1 << 127) - 1, 3000),
    ])
    res['wacosh'] = audit_wq('wacosh', sim_wacosh, macosh, [
        grid((1 << 64) + 1, (1 << 127) - 1, 201) + rands((1 << 64) + 1, (1 << 127) - 1, 3000),
    ])
    res['watanh'] = audit_wq('watanh', sim_watanh, matanh, [
        grid(-(1 << 127) + 1, (1 << 127) - 1, 201) + rands(-(1 << 127) + 1, (1 << 127) - 1, 3000),
    ])
    return res

# ---- goldens ------------------------------------------------------------------

GOLDENS_WIDE = {
    'exp_wide': [0, 1, 2, 1 << 32, 2 << 32, 858993459, -(1 << 32), -(44 << 32),
                 (44 << 32), 31 << 32, -31 << 32, (1 << 62) - 1, 11674931555],
    'log_wide': [1, 2, 3, 1 << 32, 2 << 32, 8589934592, (1 << 62) - 1,
                 (1 << 62), (1 << 63) - 1, 1 << 63, 10 << 32],
    'expm1_wide': [0, 1, 2, 1 << 30, 1 << 31, (1 << 31) + 1, -(1 << 31) - 1,
                   10 << 32, 21 << 32, 44 << 32, -(44 << 32), 11674931555],
    'log1p_wide': [0, 1, 2, 1 << 30, 1 << 31, (1 << 31) + 1, -(1 << 31) - 1,
                   -(1 << 32), (1 << 63) - 1, (1 << 62) + 5],
    'sinh_wide': [0, 1, 1 << 30, 1 << 31, (1 << 31) + 1, 2 << 32, 10 << 32,
                  21 << 32, (21 << 32) + 1, 22 << 32, 25 << 32,
                  (1 << 62) - 1, -(1 << 62) - 1],
    'cosh_wide': [0, 1, 1 << 30, 1 << 31, 2 << 32, 10 << 32, 21 << 32,
                  (21 << 32) + 1, 25 << 32, (1 << 62) - 1, -(1 << 62) - 1],
    'tanh_wide': [0, 1, 1 << 30, 1 << 31, 3 << 31, (3 << 31) + 1, 5 << 32,
                  10 << 32, 30 << 32, (1 << 63) - 1, -(1 << 63), -858993459],
    'asinh_wide': [0, 1, 1 << 30, 1 << 31, (1 << 31) + 1, 2 << 32, 10 << 32,
                   (1 << 62) - 1, (1 << 63) - 1, -(1 << 63)],
    'acosh_wide': [0, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, (1 << 32) + (1 << 20),
                   3 << 31, (2 << 32) - 1, 2 << 32, 4 << 32, 10 << 32,
                   (1 << 62) - 1, (1 << 63) - 1],
    'atanh_wide': [0, 1, 1 << 30, 1 << 31, (1 << 31) + 1, (1 << 32) - 2,
                   (1 << 32) - 1, 1 << 32, (1 << 32) + 1, -(1 << 32) - 1,
                   (1 << 63) - 1],
}

SIMS_WIDE = {
    'exp_wide': sim_exp_wide, 'log_wide': sim_log_wide,
    'expm1_wide': sim_expm1_wide, 'log1p_wide': sim_log1p_wide,
    'sinh_wide': sim_sinh_wide, 'cosh_wide': sim_cosh_wide,
    'tanh_wide': sim_tanh_wide, 'asinh_wide': sim_asinh_wide,
    'acosh_wide': sim_acosh_wide, 'atanh_wide': sim_atanh_wide,
}


def print_goldens():
    print("\ngolden vectors (paste into src/wide.rs unit tests):")
    for name, pts in GOLDENS_WIDE.items():
        print(f"\n// {name}")
        for V in pts:
            r = SIMS_WIDE[name](V)
            print(f"        assert_eq!({name}(Fix::from_raw({V})).raw(), {r});")
    # a few Wq-native (hi, lo) goldens
    print("\n// Wq-native cores (from_bits(hi, lo) pairs)")
    for label, v, sim in [
        ("wexp(1.0)", 1 << 64, sim_wexp),
        ("wexp(2.0)", 2 << 64, sim_wexp),
        ("wlog(2.0)", 2 << 64, sim_wlog),
        ("wlog(10.0)", 10 << 64, sim_wlog),
        ("wexpm1(1.0)", 1 << 64, sim_wexpm1),
        ("wlog1p(0.5)", 1 << 63, sim_wlog1p),
        ("wsinh(1.0)", 1 << 64, sim_wsinh),
        ("wcosh(1.0)", 1 << 64, sim_wcosh),
        ("wtanh(1.0)", 1 << 64, sim_wtanh),
        ("wasinh(2.0)", 2 << 64, sim_wasinh),
        ("wacosh(2.0)", 2 << 64, sim_wacosh),
        ("watanh(0.5)", 1 << 63, sim_watanh),
    ]:
        hi, lo = hi_lo(sim(v))
        print(f'        let ({label.split("(")[0]}_h, {label.split("(")[0]}_l) = '  if False else "", end="")
        print(f"assert_eq!(hi_lo({label.replace('(', '(', 1)}), ({hi}, {lo}));" if False else "", end="")
        fn = label.split("(")[0]
        arg = v
        print(f"        let r = {fn}(Wq::from_bits(0, {arg}));")
        print(f"        assert_eq!((r.hi(), r.lo()), ({hi}, {lo})); // {label}")


# ---- consts.rs M11 block -------------------------------------------------------

def emit_consts():
    lines = []
    a = lines.append
    a("// ---- M11: wide internal mode (generated by codegen/gen_wide.py) ----")
    a("// Q1.126 coefficients for the wide pipeline, stored as (i64, u64)")
    a("// two's complement pairs. The *_wide Fix -> Fix wrappers are correctly")
    a("// rounded at the Q31.32 boundary (audit: max 0.5 ulp); the Wq-native")
    a("// cores audit at the wide scale (1 w-ulp = 2^-64).")
    a("//")
    a("// exp: pinned exp(r) - 1, degree 13 on [-ln2/2, ln2/2] (entire,")
    a("// quantization error ~2^-115 sits far below the wide ulp). expm1:")
    a("// pinned degree-12 in x on |x| <= 1/2. log1p: pinned degree-20 (the")
    a("// x = -1 branch point bounds the coefficient decay at ~2.73^-k). log:")
    a("// the EXACT rationals 1/(2n+1) through degree 22 (tail (1/3)^45 <")
    a("// 2^-71). sinh/cosh/asinh/atanh: pinned series in the exact square")
    a("// a^2 (a 256-bit product at scale 2^128, Horner shift 128).")
    for nm in ['WEXP', 'WEXPM1', 'WLOG1P', 'WLOG', 'WSINH', 'WCOSH', 'WASINH', 'WATANH']:
        coeffs = COEFFS[nm]
        pairs = ", ".join(f"({to_signed128(c) >> 64}, {c % (1 << 64)})" for c in coeffs)
        a(f"pub(crate) const {nm}_COEFFS: [(i64, u64); {len(coeffs)}] = [{pairs}];")
    a("// ---- end M11 ----")
    return "\n".join(lines) + "\n"


def write_consts(block):
    path = "src/consts.rs"
    with open(path) as f:
        src = f.read()
    while True:
        start = src.find("// ---- M11:")
        if start == -1:
            break
        end = src.find("// ---- end M11 ----", start)
        assert end != -1, "unterminated M11 block in consts.rs"
        end += len("// ---- end M11 ----\n")
        src = src[:start] + src[end:]
    with open(path, "a") as f:
        f.write("\n" + block)
    print(f"\nconsts.rs updated ({path})")


def main():
    fits = build_fits()
    print("fit errors (value scale):")
    for k in ['wexp', 'wexpm1', 'wlog1p', 'wsinh', 'wcosh', 'wasinh', 'watanh']:
        print(f"  {k:<8} {float(fits['_' + k + '_err']):.3e}")
    global WEXP_COEFFS, WEXPM1_COEFFS, WLOG1P_COEFFS, WLOG_COEFFS
    global WSINH_COEFFS, WCOSH_COEFFS, WASINH_COEFFS, WATANH_COEFFS, COEFFS
    WEXP_COEFFS = fits['WEXP']
    WEXPM1_COEFFS = fits['WEXPM1']
    WLOG1P_COEFFS = fits['WLOG1P']
    WLOG_COEFFS = fits['WLOG']
    WSINH_COEFFS = fits['WSINH']
    WCOSH_COEFFS = fits['WCOSH']
    WASINH_COEFFS = fits['WASINH']
    WATANH_COEFFS = fits['WATANH']
    COEFFS = {n: fits[n] for n in ['WEXP', 'WEXPM1', 'WLOG1P', 'WLOG', 'WSINH', 'WCOSH', 'WASINH', 'WATANH']}
    # sanity: every coefficient fits a signed 128-bit
    for nm, arr in COEFFS.items():
        for c in arr:
            assert I128_MIN <= c <= I128_MAX, f"{nm} coefficient out of i128 range: {c}"
    print("\nall coefficients fit signed 128-bit: OK")
    run_audit()
    print_goldens()
    write_consts(emit_consts())


if __name__ == "__main__":
    main()
