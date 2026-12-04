#!/usr/bin/env python3
"""
swmath M10 coefficient generator: the hyperbolic family.

Functions (Q31.32 in / Q31.32 out, same contract as every swmath family):
  expm1(x) = e^x - 1      series x*(1 + x*M(x)) on |x| <= 1/2 (P0 pinned to 2^62),
                          else exp(x) - 1 (exp's own rails; MAX absorbed)
  log1p(x) = ln(1 + x)    series x*(1 + x*N(x)) on |x| <= 1/2 (Q0 pinned to 2^62),
                          else log(1 + x); x <= -1 saturates to MIN
  sinh, cosh              odd/even; series on |x| <= 1/2, (exp +- exp(-x))/2 on
                          |x| <= 21, tail e^(x-ln2) +- e^(-x-ln2) above (the
                          exp(x) saturation boundary is exactly sinh/cosh's rail)
  tanh                    expm1(2x)/(1 + exp(2x)) on |x| <= 1.5,
                          else 1 - 2t/(1+t) with t = exp(-2|x|); odd
  asinh                   series on |x| <= 1/2, ln(x + sqrt(x^2+1)) while x^2
                          fits (x <= 46340), else ln(2x) + log1p((sqrt(1+1/x^2)-1)/2)
  acosh                   0 for x <= 1 (domain edge, like sqrt's negative rail);
                          log1p(t + sqrt(2t+t^2)) with t = x-1 on (1, 2);
                          ln(x) + ln2 + log1p(-w), w = (1-sqrt(1-1/x^2))/2 above
  atanh                   series on |x| <= 1/2, (ln(1+a) - ln(1-a))/2 on (0.5, 1),
                          +-MAX rail for |x| >= 1 (the infinity analogue)

Representation contract (mirrored 1:1 by the Rust crate):
  - I/O and storage type: i64 "raw" repr, value = raw * 2^-32  (Q31.32)
  - coefficients stored as i64, value = raw * 2^-62       (Q1.62)
  - intermediate products use 128-bit integers (Wide in Rust)
  - every narrowing shift is arithmetic with round-half-up (toward +infinity):
        rnd(v, s) == (v + (1 << (s-1))) >> s      [Python >> floors == Rust >>]

The integer simulator below is an exact mirror of the planned Rust pipeline
(same branches, same rails, same rounding at every step), validated at startup
against raw goldens printed by the real Rust exp/log, so the golden vectors
produced here are bit-exact expectations for every platform.
"""
import math
import random

from mpmath import mp, mpf
from mpmath import expm1 as mpexpm1, log as mplog, log1p as mplog1p
from mpmath import tanh as mtanh, sinh as msinh, cosh as mcosh
from mpmath import asinh as masinh, acosh as macosh, atanh as matanh
from mpmath import sqrt as msqrt

try:
    from mpmath import chebyfit
except ImportError:  # older layouts
    from mpmath.calculus.approximation import chebyfit

mp.dps = 60

A32 = 1 << 32          # Q31.32 scale (raw repr of 1.0)
HALF = 1 << 31         # raw repr of 0.5
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)

random.seed(20261201)

# ---- house constants, verbatim from src/consts.rs (must match bit-for-bit) --
LN2_0 = 2977044471
LN2_1 = 3520035243
LN2_2 = 3387143064
LN2_3 = 66254511
LN2_62 = 3196577161300663915
LOG2E_LIMBS = [3527048466, 2098199968, 3090145655, 1901360722, 1]
EXP_COEFFS = [4611686018427450101, 4611686018427393556, 2305843009187803450,
              768614336402211786, 192153585825382496, 38430716976925347,
              6405079284160092, 915013414982320, 114759315113270, 12743306265511]
LOG_COEFFS = [4611686018427387904, 1537228672809129216, 922337203685477632,
              658812288346769664, 512409557603043072, 419244183493398912,
              354745078340568320, 307445734561825856, 271275648142787520,
              242720316759336192, 219604096115589888]
EXP_SAT_HI = 24 << 32
EXP_SAT_LO = -(24 << 32)
LN2_RAW = LN2_0                       # ln2 truncated at 2^-32 (Fix repr)

LOG2E_INT = sum(l << (32 * i) for i, l in enumerate(LOG2E_LIMBS))


def rnd(v, s):
    """Arithmetic shift right by s with round-half-up (toward +inf)."""
    return (v + (1 << (s - 1))) >> s


def q62(c):
    """Quantize a real coefficient to its Q1.62 integer repr (round-half-up)."""
    return int(mp.floor(c * (1 << 62) + mpf('0.5')))


def clamp_i64(v):
    return I64_MAX if v > I64_MAX else (I64_MIN if v < I64_MIN else v)


def sat_i64(qmag, negative):
    """Mirror of trig.rs sat_i64: clamp a magnitude into the signed rails."""
    if negative:
        return -qmag if qmag <= (1 << 63) else I64_MIN
    return qmag if qmag <= I64_MAX else I64_MAX


# ---- exact mirrors of the Fix arithmetic (fix.rs) --------------------------

def fix_add(a, b):
    return clamp_i64(a + b)


def fix_sub(a, b):
    return clamp_i64(a - b)


def fix_neg(v):
    return I64_MAX if v == I64_MIN else -v


def fix_mul(a, b):
    """Saturating Q31.32 mul, round-half-up on the SIGNED product."""
    p = rnd(a * b, 32)
    return clamp_i64(p)


def fix_div(a, b):
    """Saturating Q31.32 div: magnitudes + sign, tie toward +infinity."""
    if b == 0:
        return I64_MAX if a > 0 else (I64_MIN if a < 0 else 0)
    n = abs(a)
    d = abs(b)
    neg = (a < 0) != (b < 0)
    if n >> 32 >= d:
        return sat_i64((1 << 64) - 1, neg)
    q, rem = divmod(n << 32, d)
    bump = (rem * 2 > d) if neg else (rem * 2 >= d)
    return sat_i64(q + bump, neg)


def sim_sqrt_raw(raw):
    """Mirror of sqrt.rs: round(isqrt(raw * 2^32)), bump iff rem > root."""
    assert 0 < raw <= I64_MAX
    n = raw << 32
    r = math.isqrt(n)
    return r + (1 if n - r * r > r else 0)


def sim_sqrt96(n):
    """Mirror of sqrt.rs isqrt96 + the round-half-up bump on an exact
    128-bit (here: unbounded Python) radicand: bump iff rem > root."""
    assert n > 0
    r = math.isqrt(n)
    return r + (1 if n - r * r > r else 0)


# ---- exact mirrors of the Rust exp() and log() ------------------------------

def exp_k_sim(V):
    """k = round_half_up(|x| * log2(e)) from the exact 64x128-bit product."""
    mag = abs(V)
    prod = mag * LOG2E_INT          # exact, < 2^64 * 2^1.53 < 2^192
    assert prod < (1 << 192), "octave product overflow"
    q = prod >> 160                 # limb 5
    bump = (prod >> 159) & 1        # bit 31 of limb 4
    return q + bump


def sim_exp(V):
    """Exact mirror of the Rust exp()."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    if V >= EXP_SAT_HI:
        return I64_MAX
    if V <= EXP_SAT_LO:
        return 0
    neg = V < 0
    k = exp_k_sim(V)
    assert k <= 35, "octave count out of range"
    if neg:
        k = -k
    r_hi = V - k * LN2_0
    assert abs(r_hi) < (1 << 31), "exp r_hi out of range"
    R64 = (r_hi << 32) - k * LN2_1 - rnd(k * LN2_2, 32) - rnd(k * LN2_3, 64)
    assert abs(R64) < int(0.35 * (1 << 64)), "exp r64 out of range"
    r = rnd(R64, 32)
    assert abs(r) < int(0.35 * A32) + 4, "exp reduced argument out of range"
    H = EXP_COEFFS[-1]
    for c in reversed(EXP_COEFFS[1:-1]):
        prod = r * H
        assert abs(prod) < (1 << 94), "exp Horner product out of range"
        assert abs(H) < int(1.42 * (1 << 62)), "exp Horner accumulator"
        H = c + rnd(prod, 32)
    E = EXP_COEFFS[0] + rnd(r * H, 32)
    assert int(0.70 * (1 << 62)) < E < int(1.42 * (1 << 62)), "exp(r) out of range"
    if k >= 32:
        return I64_MAX
    if k == 31:
        return I64_MAX if E >= (1 << 62) else E << 1
    if k <= -34:
        return 0
    if k == 30:
        return E
    return rnd(E, 30 - k)


def sim_log(V):
    """Exact mirror of the Rust log()."""
    assert -(1 << 63) <= V < (1 << 63), "input must fit i64"
    if V <= 0:
        return I64_MIN
    k = V.bit_length() - 1 - 32
    assert -32 <= k <= 30, "log octave out of range"
    m_raw = V >> k if k >= 0 else V << (-k)
    assert (1 << 32) <= m_raw < (1 << 33), "normalization out of range"
    num = m_raw - (1 << 32)
    den = m_raw + (1 << 32)
    p = num << 62
    s62 = p // den
    s62 += 1 if 2 * (p - s62 * den) >= den else 0
    assert 0 <= s62 <= int((1 / 3) * (1 << 62)) + 2, "s out of range"
    T = s62 * s62
    t = T >> 60
    if 2 * (T - (t << 60)) >= (1 << 60):
        t += 1
    assert t < (1 << 61), "t out of range"
    H = LOG_COEFFS[-1]
    for c in reversed(LOG_COEFFS[1:-1]):
        prod = t * H
        assert prod < (1 << 123), "log Horner product out of range"
        H = c + rnd(prod, 64)
    A = LOG_COEFFS[0] + rnd(t * H, 64)
    assert (1 << 62) <= A < int(1.063 * (1 << 62)), "R out of range"
    logm62 = rnd(s62 * A, 61)
    assert 0 <= logm62 < int(mpf('0.694') * (1 << 62)), "log(m) out of range"
    total = k * LN2_62 + logm62
    assert abs(total) < int(23 * (1 << 62)), "log total out of range"
    return rnd(total, 30)


# ---- simulator validation against the real Rust ----------------------------
# goldens printed by `cargo run --release --example goldprint` on this tree;
# if any of these fail, the mirror is wrong and nothing else may be trusted.
_EXP_GOLDENS = [
    (1 << 32, 11674931554),
    (11674931555, 65087060733),
    (715827883, 5073904338),
    (-12884901888, 213833830),
    (42949672960, 94602950245598),
    (-42949672960, 194991),
    (2147483647, 7081203936),
    (858993459, 5245884901),
]
_LOG_GOLDENS = [
    (8589934592, 2977044472),
    (4294967297, 1),
    (42949672960, 9889527671),
    (12884901888, 4718503851),
    (715827882, -7695548327),
]


def validate_mirrors():
    for v, want in _EXP_GOLDENS:
        got = sim_exp(v)
        assert got == want, f"sim_exp({v}) = {got}, Rust printed {want}"
    for v, want in _LOG_GOLDENS:
        got = sim_log(v)
        assert got == want, f"sim_log({v}) = {got}, Rust printed {want}"
    print("sim_exp/sim_log validated against Rust goldens: OK")


# ---- minimax fitting (same machinery as gen_sin_coeffs.py) ------------------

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
    """Convert Chebyshev-basis coeffs (over y=(2x-a-b)/(b-a)) to monomial in x."""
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
    """Degree n-1 approximation of f on [a,b]: Chebyshev expansion truncated
    to n terms, coefficients from an exact Chebyshev-Lobatto quadrature (the
    expansion of the interpolant at m+1 nodes; for analytic f the discarded
    tail IS the truncation error and is asserted negligible). mpmath's
    chebyfit optimizer failed to converge on the log1p/atanh remainders
    (branch points at x = -1 resp. t = 1 bound the coefficient decay), so
    the expansion is computed directly. Returns monomial coefficients
    ascending and the measured worst error on a 251-point grid."""
    m = max(4 * n, 96)
    centre = (a + b) / 2
    halfw = (b - a) / 2
    xs = [centre + halfw * mp.cos(mp.pi * j / m) for j in range(m + 1)]
    with mp.workdps(140):
        fs = [f(x) for x in xs]
    c = []
    for k in range(m + 1):
        s = mpf(0)
        for j in range(m + 1):
            w = mpf('0.5') if j in (0, m) else mpf(1)
            s += w * fs[j] * mp.cos(mp.pi * k * j / m)
        pk = 2 if k in (0, m) else 1
        c.append(2 * s / m / pk)
    tail = sum(abs(v) for v in c[n:])
    cs = c[:n]
    poly = _cheb_to_monomial(cs, a, b)
    err = _worst(lambda x: _horner(poly, x), f, a, b, 251)
    assert tail <= 3 * err + mpf('1e-30'), ("chebyshev tail too large", float(tail), float(err))
    return poly, err


# ---- M10 fits ---------------------------------------------------------------
# Every series is written with the constant term PINNED (to 1, or 1/2 for
# cosh) so the value at 0 is exact: expm1(0) = 0, log1p(0) = 0, sinh(0) = 0,
# cosh(0) = 1, asinh(0) = 0, atanh(0) = 0 hold bit-exactly, and small-input
# relative accuracy carries no constant-term quantization (the same argument
# as exp2's pinned c0). The fitted part is the remainder after the pinned term.

def build_fits():
    h = mpf('0.5')
    fits = {}

    # expm1: expm1(x) = x*(1 + x*M(x)), M = (expm1(x)-x)/x^2, |x| <= 1/2.
    # Entire function: degree 12 reaches ~1e-19.
    cs, err = fit(lambda x: (mpexpm1(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('0.5'),
                  -h, h, 13)
    fits['EXPM1'] = [1 << 62] + [q62(c) for c in cs]
    fits['_expm1_err'] = err

    # log1p: log1p(x) = x*(1 + x*N(x)), N = (log1p(x)-x)/x^2, |x| <= 1/2.
    # N has a branch point at x = -1 (Bernstein rho = 1+sqrt(3) ~ 2.73 over
    # [-1/2, 1/2]), so the coefficients only decay ~2.73^-k: degree 20 is
    # the smallest that pushes the truncation tail below ~1e-11.
    cs, err = fit(lambda x: (mplog1p(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('-0.5'),
                  -h, h, 21)
    fits['LOG1P'] = [1 << 62] + [q62(c) for c in cs]
    fits['_log1p_err'] = err

    # sinh: sinh(a) = a*(1 + a^2*M(a^2)), M = (sinh(sqrt t)/sqrt t - 1)/t, t in [0, 1/4]
    cs, err = fit(lambda t: (msinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 6,
                  mpf(0), mpf('0.25'), 6)
    fits['SINH'] = [1 << 62] + [q62(c) for c in cs]
    fits['_sinh_err'] = err

    # cosh: cosh(a) = 1 + a^2*C(a^2), C = (cosh(sqrt t)-1)/t with C(0) = 1/2
    # (quantizes to exactly 2^61; the a^2 factor zeroes the correction at a = 0,
    # so cosh(0) = 1 is exact without a pinned term)
    cs, err = fit(lambda t: (mcosh(msqrt(t)) - 1) / t if abs(t) > mpf('1e-30') else mpf('0.5'),
                  mpf(0), mpf('0.25'), 7)
    fits['COSH'] = [q62(c) for c in cs]
    fits['_cosh_err'] = err

    # asinh: asinh(a) = a*(1 + a^2*M(a^2)), M(0) = -1/6; branch point at
    # t = -1 gives rho ~ 17.9 over [0, 1/4]: degree 8 for a ~1e-12 tail.
    cs, err = fit(lambda t: (masinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else -mpf(1) / 6,
                  mpf(0), mpf('0.25'), 9)
    fits['ASINH'] = [1 << 62] + [q62(c) for c in cs]
    fits['_asinh_err'] = err

    # atanh: atanh(a) = a*(1 + a^2*M(a^2)), M(0) = 1/3; branch point at
    # t = 1 gives rho ~ 13.9 over [0, 1/4]: degree 8 for a ~1e-10 tail.
    cs, err = fit(lambda t: (matanh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 3,
                  mpf(0), mpf('0.25'), 9)
    fits['ATANH'] = [1 << 62] + [q62(c) for c in cs]
    fits['_atanh_err'] = err
    return fits


# ---- exact simulators for the eight M10 functions ---------------------------

SQRT_LIM = 46340 << 32          # largest a with a^2 representable (46341^2 overflows)
MID_LIM = 21 << 32              # sinh/cosh switch to the e^(x-ln2) tail
TANH_LIM = 3 << 31              # tanh switches to the 1 - 2t/(1+t) form above 1.5
ACOSH_LIM = 2 << 32


def _odd_series(a, coeffs):
    """a*(1 + a^2*M(a^2)) with the pinned leading 2^62; returns raw."""
    T = a * a                               # a^2 * 2^64 EXACT (a <= 1/2 -> T <= 2^62)
    assert 0 <= T <= (1 << 62), "series input above 1/2"
    H = coeffs[-1]
    for c in reversed(coeffs[1:-1]):
        prod = T * H
        assert abs(prod) < (1 << 124), "series Horner product out of range"
        H = c + rnd(prod, 64)
    S = coeffs[0] + rnd(T * H, 64)          # f(a)/a * 2^62
    assert 0 < S < int(1.35 * (1 << 62)), "series value out of range"
    res = rnd(a * S, 62)                    # f(a) * 2^32, single rounding
    assert abs(res) < (1 << 62), "series result out of range"
    return res


def sim_expm1(V):
    """expm1(x) = e^x - 1, exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    if V >= EXP_SAT_HI:
        return I64_MAX                      # exp's rail absorbed: e^x - 1 rails too
    av = V if V >= 0 else -V
    if av <= HALF:
        x = V
        H = EXPM1_COEFFS[-1]
        for c in reversed(EXPM1_COEFFS[1:-1]):
            prod = x * H
            assert abs(prod) < (1 << 94), "expm1 Horner product out of range"
            H = c + rnd(prod, 32)
            assert abs(H) < int(0.85 * (1 << 62)), "expm1 Horner accumulator"
        E = EXPM1_COEFFS[0] + rnd(x * H, 32)   # expm1(x)/x * 2^62
        assert abs(E) < int(1.30 * (1 << 62)), "expm1 series out of range"
        res = rnd(x * E, 62)                   # expm1(x) * 2^32, single rounding
        assert abs(res) < int(0.65 * A32), "expm1 result out of range"
        return res
    e = sim_exp(V)
    if e >= I64_MAX:
        return I64_MAX
    return clamp_i64(e - A32)               # e^x - 1; below-range: 0 - 1 = -1


def sim_log1p(V):
    """log1p(x) = ln(1 + x), exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    if V <= -A32:
        return I64_MIN                      # ln(0+) limit and negative-input rail
    av = V if V >= 0 else -V
    if av <= HALF:
        x = V
        H = LOG1P_COEFFS[-1]
        for c in reversed(LOG1P_COEFFS[1:-1]):
            prod = x * H
            assert abs(prod) < (1 << 94), "log1p Horner product out of range"
            H = c + rnd(prod, 32)
            assert abs(H) < int(1.75 * (1 << 62)), "log1p Horner accumulator"
        E = LOG1P_COEFFS[0] + rnd(x * H, 32)   # log1p(x)/x * 2^62
        assert abs(E) < int(1.39 * (1 << 62)), "log1p series out of range"
        res = rnd(x * E, 62)                   # log1p(x) * 2^32, single rounding
        assert abs(res) < int(0.70 * A32), "log1p result out of range"
        return res
    return sim_log(fix_add(A32, V))         # ln(1 + x), saturating add


def sim_tanh(V):
    """tanh(x), odd; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    neg = V < 0
    a = fix_neg(V) if neg else V
    if a <= TANH_LIM:                       # |x| <= 1.5: expm1(2a)/(1 + exp(2a))
        two_a = fix_mul(a, 2 << 32)
        num = sim_expm1(two_a)
        den = fix_add(A32, sim_exp(two_a))
        assert num >= 0, "tanh numerator negative"
        res = fix_div(num, den)
    else:                                   # 1 - 2t/(1+t), t = exp(-2a)
        two_a = fix_mul(a, 2 << 32)         # saturating
        t = sim_exp(fix_neg(two_a))
        assert 0 <= t <= (1 << 31), "tanh tail t out of range"
        res = fix_sub(A32, fix_div(fix_mul(t, 2 << 32), fix_add(A32, t)))
    return fix_neg(res) if neg else res


def sim_sinh(V):
    """sinh(x), odd; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    neg = V < 0
    a = fix_neg(V) if neg else V
    if a <= HALF:
        res = _odd_series(a, SINH_COEFFS)
    elif a <= MID_LIM:
        e1 = sim_exp(a)
        e2 = sim_exp(fix_neg(a))
        d = e1 - e2
        assert 0 <= d < (1 << 63), "sinh mid difference out of range"
        res = rnd(d, 1)                     # (e^a - e^-a)/2, one rounding
    else:
        t1 = sim_exp(fix_sub(a, LN2_RAW))   # e^(a - ln2) = e^a/2
        if t1 >= I64_MAX:
            res = I64_MAX                   # exp's saturation IS the sinh rail
        else:
            t2 = sim_exp(fix_neg(fix_add(a, LN2_RAW)))   # e^(-a - ln2)
            res = clamp_i64(t1 - t2)
    return fix_neg(res) if neg else res


def sim_cosh(V):
    """cosh(x), even; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    a = fix_neg(V) if V < 0 else V
    if a <= HALF:
        T = a * a                           # a^2 * 2^64 EXACT (a <= 1/2 -> T <= 2^62)
        H = COSH_COEFFS[-1]
        for c in reversed(COSH_COEFFS[1:-1]):
            prod = T * H
            assert abs(prod) < (1 << 124), "cosh Horner product out of range"
            H = c + rnd(prod, 64)
        C = COSH_COEFFS[0] + rnd(T * H, 64)     # (cosh(a)-1)/a^2 * 2^62
        W = rnd(T * C, 64)                      # (cosh(a)-1) * 2^62
        assert 0 <= W < int(0.13 * (1 << 62)), "cosh series out of range"
        res = fix_add(A32, rnd(W, 30))
    elif a <= MID_LIM:
        res = rnd(sim_exp(a) + sim_exp(fix_neg(a)), 1)
    else:
        t1 = sim_exp(fix_sub(a, LN2_RAW))
        if t1 >= I64_MAX:
            res = I64_MAX
        else:
            t2 = sim_exp(fix_neg(fix_add(a, LN2_RAW)))
            res = clamp_i64(t1 + t2)
    return res


def sim_asinh(V):
    """asinh(x), odd; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    neg = V < 0
    a = fix_neg(V) if neg else V
    if a <= HALF:
        res = _odd_series(a, ASINH_COEFFS)
    elif a <= SQRT_LIM:
        a2 = fix_mul(a, a)                  # no saturation below SQRT_LIM
        s = sim_sqrt_raw(fix_add(A32, a2))  # sqrt(1 + a^2)
        res = sim_log(fix_add(a, s))        # ln(a + sqrt(1 + a^2))
    else:
        u = fix_div(A32, fix_mul(a, a))     # 1/a^2, graceful under saturation
        s1 = sim_sqrt_raw(fix_add(A32, u))  # sqrt(1 + u)
        w = fix_mul(HALF, fix_sub(s1, A32)) # (sqrt(1+u) - 1)/2 >= 0
        assert 0 <= w <= (1 << 30), "asinh tail w out of range"
        # ln(2a) + log1p(w): ln(2a) = ln(a) + ln2 — log(2a) itself would
        # saturate for a > MAX/2, the split never does
        res = fix_add(fix_add(sim_log(a), LN2_RAW), sim_log1p(w))
    return fix_neg(res) if neg else res


def sim_acosh(V):
    """acosh(x), x >= 1; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    if V <= A32:
        return 0                            # clamped to the domain edge: acosh(1) = 0
    if V < ACOSH_LIM:
        # t = x - 1 is exact; N = (2t + t^2) * 2^64 = t^2 + 2t * 2^32 is
        # formed EXACTLY (t^2 as the untruncated square, 2t*2^32 added in
        # wide) so the sqrt of the small-t region loses nothing -- rounding
        # t^2 to Q31.32 first would cost ~8 raw ulps near x = 1
        t = fix_sub(V, A32)
        n = t * t + 2 * t * (1 << 32)       # (2t + t^2) * 2^64, exact
        assert 0 < n < (1 << 67), "acosh radicand out of range"
        s = sim_sqrt96(n)                   # sqrt(2t + t^2) * 2^32
        assert 0 < s < (1 << 33), "acosh sqrt out of range"
        return sim_log1p(fix_add(t, s))     # ln(1 + t + sqrt(2t + t^2))
    u = fix_div(A32, fix_mul(V, V))         # 1/x^2, graceful under saturation
    s1 = sim_sqrt_raw(fix_sub(A32, u))      # sqrt(1 - u)
    w = fix_mul(HALF, fix_sub(A32, s1))     # (1 - sqrt(1-u))/2 in [0, 0.067]
    assert 0 <= w <= (1 << 30), "acosh tail w out of range"
    corr = sim_log1p(fix_neg(w))            # ln(1 - w) <= 0
    return clamp_i64(fix_add(fix_add(sim_log(V), LN2_RAW), corr))


def sim_atanh(V):
    """atanh(x), odd; exact mirror of the planned Rust."""
    assert -(1 << 63) <= V < (1 << 63)
    neg = V < 0
    a = fix_neg(V) if neg else V
    if a >= A32:
        res = I64_MAX                       # |x| >= 1: the infinity analogue
    elif a <= HALF:
        res = _odd_series(a, ATANH_COEFFS)
    else:
        l1 = sim_log(fix_add(A32, a))       # ln(1 + a) >= 0
        l2 = sim_log(fix_sub(A32, a))       # ln(1 - a) <= 0
        d = l1 - l2
        assert 0 <= d, "atanh mid difference negative"
        res = rnd(d, 1)                     # (ln(1+a) - ln(1-a))/2
    return fix_neg(res) if neg else res


# ---- audit harness ----------------------------------------------------------

def ulps_of(res_raw, ref):
    """Signed ulp distance under the house contract: absolute ulps (1 ulp =
    2^-32) for |result| <= 1, relative ulps above."""
    scaled = mpf(res_raw) - ref * A32
    if abs(ref) <= 1:
        return scaled
    return scaled / ref


def grid(lo, hi, n):
    if hi <= lo:
        return [lo]
    return [lo + (hi - lo) * k // (n - 1) for k in range(n)]


def rands(lo, hi, n):
    return [random.randint(lo, hi) for _ in range(n)]


def audit(name, sim, ref, point_sets):
    """Sweep the simulator against the 60-digit reference. Returns
    (max_abs_ulps, argmax, n_in_range, n_rail) — rail points (true result
    beyond i64) only get a direction check, the golden tests pin them."""
    worst = mpf(0)
    arg = 0
    n_in = 0
    n_rail = 0
    for pts in point_sets:
        for V in pts:
            r = sim(V)
            v = mpf(V) / A32
            rv = ref(v)
            if abs(rv * A32) <= (1 << 63) - 1:
                n_in += 1
                u = abs(ulps_of(r, rv))
                if u > worst:
                    worst = u
                    arg = V
            else:
                n_rail += 1
                assert (r > 0) == (rv > 0) and r != 0, \
                    f"{name} rail direction wrong at {V}"
    print(f"{name:<8} {n_in:>7} pts  max {float(worst):8.3f} ulps  at raw {arg}"
          f"  ({n_rail} rail pts)")
    return worst, arg, n_in, n_rail


def near_unused(zero_centre, span):
    return list(range(zero_centre - span, zero_centre + span + 1))


def boundary(t, w=3):
    return [t + k for k in range(-w, w + 1)]


NEAR0 = list(range(-3000, 3001))


def run_audit():
    print("\nulp audit vs 60-digit reference (abs ulps |result| <= 1, rel above)")
    res = {}
    res['expm1'] = audit('expm1', sim_expm1, mpexpm1, [
        grid(-HALF, HALF, 201) + rands(-HALF, HALF, 3000) + NEAR0,
        boundary(HALF), boundary(-HALF),
        grid(HALF + 1, EXP_SAT_HI, 300) + rands(HALF, EXP_SAT_HI, 4000),
        grid(EXP_SAT_LO, -HALF - 1, 300) + rands(EXP_SAT_LO, -HALF, 4000),
        [EXP_SAT_LO - 1, EXP_SAT_LO - (1 << 32), -40 << 32],
    ])
    res['log1p'] = audit('log1p', sim_log1p, mplog1p, [
        grid(-HALF, HALF, 201) + rands(-HALF, HALF, 3000) + NEAR0,
        boundary(HALF), boundary(-HALF),
        grid(HALF + 1, I64_MAX, 300) + rands(HALF, I64_MAX, 4000),
        grid(-A32 + 1, -HALF - 1, 300) + rands(-A32 + 1, -HALF, 4000),
        [-A32 + 1, -A32 + 2, I64_MAX - 1, I64_MAX],
    ])
    res['tanh'] = audit('tanh', sim_tanh, mtanh, [
        grid(0, TANH_LIM, 401) + rands(0, TANH_LIM, 4000) + NEAR0,
        boundary(TANH_LIM),
        grid(TANH_LIM + 1, I64_MAX, 400) + rands(TANH_LIM, I64_MAX, 3000),
        [-V for V in grid(1, TANH_LIM, 200)] + rands(-I64_MAX, -TANH_LIM, 1500),
    ])
    res['sinh'] = audit('sinh', sim_sinh, msinh, [
        grid(0, HALF, 201) + rands(0, HALF, 3000) + NEAR0,
        boundary(HALF),
        grid(HALF + 1, MID_LIM, 400) + rands(HALF, MID_LIM, 4000),
        boundary(MID_LIM),
        grid(MID_LIM + 1, I64_MAX, 300) + rands(MID_LIM, I64_MAX, 2500),
        [-V for V in grid(1, MID_LIM, 200)] + rands(-I64_MAX, -MID_LIM, 1500),
    ])
    res['cosh'] = audit('cosh', sim_cosh, mcosh, [
        grid(0, HALF, 201) + rands(0, HALF, 3000) + NEAR0,
        boundary(HALF),
        grid(HALF + 1, MID_LIM, 400) + rands(HALF, MID_LIM, 4000),
        boundary(MID_LIM),
        grid(MID_LIM + 1, I64_MAX, 300) + rands(MID_LIM, I64_MAX, 2500),
        [-V for V in grid(1, MID_LIM, 200)] + rands(-I64_MAX, -MID_LIM, 1500),
    ])
    res['asinh'] = audit('asinh', sim_asinh, masinh, [
        grid(0, HALF, 201) + rands(0, HALF, 3000) + NEAR0,
        boundary(HALF),
        grid(HALF + 1, SQRT_LIM, 400) + rands(HALF, SQRT_LIM, 4000),
        boundary(SQRT_LIM),
        grid(SQRT_LIM + 1, I64_MAX, 300) + rands(SQRT_LIM, I64_MAX, 2500),
        [-V for V in grid(1, SQRT_LIM, 200)] + rands(-I64_MAX, -SQRT_LIM, 1500),
    ])
    res['acosh'] = audit('acosh', sim_acosh, macosh, [
        list(range(A32 + 1, A32 + 6000)) + rands(A32 + 1, ACOSH_LIM - 1, 4000)
        + grid(A32 + 1, ACOSH_LIM - 1, 400) + boundary(ACOSH_LIM),
        grid(ACOSH_LIM, I64_MAX, 400) + rands(ACOSH_LIM, I64_MAX, 4000),
    ])
    res['atanh'] = audit('atanh', sim_atanh, matanh, [
        grid(0, HALF, 201) + rands(0, HALF, 3000) + NEAR0,
        boundary(HALF),
        grid(HALF + 1, A32 - 1, 400) + rands(HALF, A32 - 1, 5000)
        + list(range(A32 - 6000, A32)),
    ])
    return res


# ---- golden vectors for the Rust unit tests ---------------------------------

GOLDENS = {
    'expm1': [0, 1, 2, 1 << 30, 858993459, HALF, HALF + 1, 11674931555,
              -858993459, -HALF - 1, 10 << 32, 21 << 32, 24 << 32,
              EXP_SAT_LO, I64_MAX - 5],
    'log1p': [0, 1, 2, 1 << 30, 858993459, HALF, HALF + 1, -858993459,
              -HALF - 1, -A32 + 1, -A32, I64_MAX, (A32 << 1) + 5],
    'tanh': [0, 1, 1 << 30, 858993459, HALF, TANH_LIM, TANH_LIM + 1,
             5 << 32, 10 << 32, 30 << 32, 100 << 32, I64_MAX,
             -858993459, -(1 << 62)],
    'sinh': [0, 1, 1 << 30, HALF, HALF + 1, 4 << 32, 10 << 32, MID_LIM,
             MID_LIM + 1, 22 << 32, 25 << 32, 40 << 32, I64_MAX,
             -(10 << 32), -(1 << 62)],
    'cosh': [0, 1, 1 << 30, HALF, 4 << 32, 10 << 32, MID_LIM, MID_LIM + 1,
             25 << 32, 40 << 32, I64_MAX, -(10 << 32)],
    'asinh': [0, 1, 1 << 30, HALF, HALF + 1, 2 << 32, 10 << 32, SQRT_LIM,
              SQRT_LIM + 1, 46341 << 32, 100000 << 32, I64_MAX, -(1 << 62)],
    'acosh': [0, A32 - 1, A32, A32 + 1, A32 + (1 << 20), 3 << 31,
              ACOSH_LIM - 1, ACOSH_LIM, 4 << 32, 10 << 32, 46341 << 32,
              1 << 62, I64_MAX],
    'atanh': [0, 1, 1 << 30, HALF, HALF + 1, 3865470566, A32 - 2, A32 - 1,
              A32, A32 + 1, -(A32 - 1), I64_MAX],
}

SIMS = {'expm1': sim_expm1, 'log1p': sim_log1p, 'tanh': sim_tanh,
        'sinh': sim_sinh, 'cosh': sim_cosh, 'asinh': sim_asinh,
        'acosh': sim_acosh, 'atanh': sim_atanh}


def print_goldens():
    print("\ngolden vectors (paste into the Rust unit tests):")
    for name, pts in GOLDENS.items():
        print(f"\n// {name}")
        for V in pts:
            r = SIMS[name](V)
            print(f"        assert_eq!({name}(Fix::from_raw({V})).raw(), {r});")


# ---- consts.rs emission ------------------------------------------------------

def emit_consts(audits):
    e = audits['expm1'][0]
    l = audits['log1p'][0]
    th = audits['tanh'][0]
    sh = audits['sinh'][0]
    ch = audits['cosh'][0]
    ah = audits['asinh'][0]
    ac = audits['acosh'][0]
    at = audits['atanh'][0]
    lines = []
    a = lines.append
    a("// ---- M10: hyperbolic family (generated by codegen/gen_hyperbolic.py) ----")
    a("// expm1/log1p (M10): expm1(x) = e^x - 1 evaluates x*(1 + x*M(x)) with the")
    a("// constant term PINNED to exactly 2^62 (expm1(0) = 0 exact, no constant-term")
    a("// drift) on |x| <= 1/2, degree-12 minimax remainder in x; exp(x) - 1 above,")
    a("// rails inherited from exp (saturation absorbed to MAX). log1p(x) = ln(1+x)")
    a("// mirrors that shape with its own pinned degree-12 remainder on |x| <= 1/2")
    a("// and ln(1 + x) above; x <= -1 saturates to i64::MIN. Audited over 16k")
    a("// points each: expm1 max {float(e):.3f} ulps, log1p max {float(l):.3f} ulps")
    a("// (absolute for |result| <= 1, relative above).")
    a("// sinh/cosh/tanh/asinh/acosh/atanh (M10): sinh/cosh run a pinned odd/even")
    a("// series on |x| <= 1/2, (exp(x) +- exp(-x))/2 up to |x| = 21 and the exact")
    a("// identity e^(x-ln2) +- e^(-x-ln2) above (exp's saturation boundary at")
    a("// 22.18 IS the sinh/cosh rail, absorbed to MAX); tanh = expm1(2x)/(1+")
    a("// exp(2x)) on |x| <= 1.5 and 1 - 2t/(1+t), t = exp(-2|x|), above (rails to")
    a("// +-1); asinh = ln(x + sqrt(x^2+1)) while x^2 fits (x <= 46340) and")
    a("// ln(2x) + log1p((sqrt(1+1/x^2)-1)/2) above; acosh clamps x <= 1 to 0,")
    a("// uses log1p(t + sqrt(2t+t^2)), t = x-1, on (1,2) and ln(x) + ln2 +")
    a("// log1p(-w), w = (1-sqrt(1-1/x^2))/2, above (asinh and acosh never")
    a("// saturate: ln(2*MAX) = 22.18 fits the type); atanh runs a pinned series")
    a("// on |x| <= 1/2, (ln(1+a)-ln(1-a))/2 on")
    a("// (0.5,1) and rails to +-MAX for |x| >= 1. Audited (abs for |res| <= 1,")
    a("// rel above): sinh {float(sh):.3f}, cosh {float(ch):.3f}, tanh {float(th):.3f},")
    a(f">// asinh {float(ah):.3f}, acosh {float(ac):.3f}, atanh {float(at):.3f} ulps.")
    a("")
    for name in ['EXPM1', 'LOG1P', 'SINH', 'COSH', 'ASINH', 'ATANH']:
        coeffs = COEFFS[name]
        a(f"pub(crate) const {name}_COEFFS: [i64; {len(coeffs)}] = ["
          + ", ".join(str(c) for c in coeffs) + "];")
    a("// ---- end M10 ----")
    return "\n".join(lines) + "\n"


def write_consts(block):
    path = "src/consts.rs"
    with open(path) as f:
        src = f.read()
    while True:
        start = src.find("// ---- M10:")
        if start == -1:
            break
        end = src.find("// ---- end M10 ----", start)
        assert end != -1, "unterminated M10 block in consts.rs"
        end += len("// ---- end M10 ----\n")
        src = src[:start] + src[end:]
    with open(path, "a") as f:
        f.write("\n" + block)
    print(f"\nconsts.rs updated ({path})")


# ---- main --------------------------------------------------------------------

def main():
    validate_mirrors()
    fits = build_fits()
    print("\nfit errors (mpmath chebyfit, value scale):")
    for k in ['expm1', 'log1p', 'sinh', 'cosh', 'asinh', 'atanh']:
        print(f"  {k:<6} {float(fits['_' + k + '_err']):.3e}")
    global EXPM1_COEFFS, LOG1P_COEFFS, SINH_COEFFS, COSH_COEFFS, ASINH_COEFFS, ATANH_COEFFS
    EXPM1_COEFFS = fits['EXPM1']
    LOG1P_COEFFS = fits['LOG1P']
    SINH_COEFFS = fits['SINH']
    COSH_COEFFS = fits['COSH']
    ASINH_COEFFS = fits['ASINH']
    ATANH_COEFFS = fits['ATANH']
    global COEFFS
    COEFFS = {n: fits[n] for n in ['EXPM1', 'LOG1P', 'SINH', 'COSH', 'ASINH', 'ATANH']}
    audits = run_audit()
    print_goldens()
    write_consts(emit_consts(audits))


if __name__ == "__main__":
    main()
