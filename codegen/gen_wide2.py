#!/usr/bin/env python3
"""
swmath M33 codegen: the Q127.128 internal mode's function cores.

Wide2 pipeline (Q127.128 on 256 software bits, mirrored 1:1 by src/wide2.rs;
the `Wq2` type and its arithmetic live in src/wq2.rs):
  w2exp(x):  k = round_half_up(x * log2e) from the EXACT 256x257-bit product
             with the 256-fractional-bit log2(e) constant (LOG2E_256, ties
             impossible: log2(e) is irrational; the closest half-integer
             approach over the whole guarded domain is pinned by the
             convergent search below); r = x - k*ln2 formed EXACTLY at the
             2^256 scale in 512-bit arithmetic against the 256-fractional-bit
             ln2 constant (LN2_256) — no rounding before the series; pinned
             degree-22 minimax of exp(r)-1 in r at Q1.251 (coefficients =
             raw * 2^-251, the constant term pinned to exactly 2^251; the
             M33 tables live at 2^251 because the log1p/atanh monomial
             minimax coefficients reach ~9.1 — past the signed-256 word at
             Q1.254 — and 2^-252 quantization sits ~120 bits below the
             accuracy budget);
             power-of-two scaling with one final round-half-up. Rails:
             x >= 89 -> MAX256 (exp's saturation boundary 127*ln2 = 88.03
             < 89 < 88.72), x <= -89 -> 0.
  w2log(x):  exact power-of-two normalization x = 2^k * m (k from the raw's
             MSB, m in [1,2) at Q127.128), s = (m-1)/(m+1) at Q1.254 by the
             384-step restoring divider, t = s^2 at Q1.254, degree-39 series
             with the EXACT rational coefficients 1/(2n+1) quantized to
             Q1.251 (tail (1/3)^81 < 2^-133), total = k*ln2 + log(m) in 512
             bits, one final round-half-up shift to Q127.128. x <= 0 ->
             MIN256.
  w2expm1:   pinned degree-23 minimax in x on |x| <= 1/2 (relative accuracy
             near zero), w2exp(x) - 1 above (exp's rail absorbed to MAX256).
  w2log1p:   pinned degree-67 minimax in x on |x| <= 1/2 (the branch point
             at x = -1 bounds the decay: the Q127.128 target needs degree
             67 — the M11-era degree 47 leaves a 1.9e-27 fit error),
             w2log(1 + x) above; x <= -1 -> MIN256.
  Wide2 hyperbolics (compositions over the four cores + Wq2::sqrt):
    sinh/cosh: pinned series in the EXACT square a^2 (a 512-bit product,
            scale 2^256, never a rounded multiply — the M10/M11 lesson at
            wide2 scale) on |a| <= 1/2, (w2exp(a) +- w2exp(-a))/2 up to
            |a| <= 88 (w2exp rails at 127*ln2 = 88.03 just above), the exact
            e^(x-ln2) -+ e^(-x-ln2) identities above (exp's saturation
            boundary IS the sinh/cosh rail at 88.72, absorbed to MAX256).
    tanh:     w2expm1(2a)/(1 + w2exp(2a)) on |a| <= 1.5, 1 - 2t/(1+t) above
            (2a saturates for |a| > 2^126.9, whose w2exp(-2a) is 0 — the
            rail composition lands on exactly +-1), saturating at +-1.
    asinh:    pinned series on |a| <= 1/2, ln(a + sqrt(a^2 + 1)) while a^2
            fits the type (|a| < 2^63.5 — every Wq input qualifies),
            ln(a) + ln2 + log1p(...) above; never saturates.
    acosh:    0 for x <= 1; log1p(t + sqrt(2t + t^2)), t = x - 1, on (1, 2);
            ln(x) + ln2 + log1p(-w) above; never saturates.
    atanh:    pinned series on |a| <= 1/2, (w2log(1+a) - w2log(1-a))/2 on
            (0.5, 1); |a| >= 1 -> +-MAX256.

Audit contract: the Wq -> Wq *_wide2 wrappers must be CORRECTLY ROUNDED at
the Q63.64 boundary (max |error| <= 0.5 wide ulp — the wide2 computation's
error is ~2^-64 of a Q63.64 ulp, so the only risk is a true value sitting
within that of a half-grid point, measured empirically over the sweeps); the
Wq2-native cores are audited at the wide2 scale (1 wide2 ulp = 2^-128,
absolute for |result| <= 1, relative above).

Outputs: consts.rs M33 block (Q1.254 coefficients as (i64, u64, u64, u64)
two's complement quadruples + the golden vectors for the Rust unit tests),
printed audit table, adversarial octave pins.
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
random.seed(20261205)

# Q127.128 and Q1.254 scales
A128 = 1 << 128
A64 = 1 << 64
A32 = 1 << 32
C254 = 1 << 254
C251 = 1 << 251
I256_MAX = (1 << 255) - 1
I256_MIN = -(1 << 255)
I128_MAX = (1 << 127) - 1
I128_MIN = -(1 << 127)

# house constants: ln2 and log2(e) truncated at 256 fractional bits.
# ln2 * 2^256 < 2^256 (unsigned 8-limb magnitude; it does NOT fit a signed
# 256-bit word, so every k*ln2 use runs through magnitude multiplies —
# the M11 two-piece lesson, generalized). log2(e) * 2^256 needs 257 bits
# (nine 32-bit limbs). Both are computed at 160 dps: 256 bits is 78 decimal
# digits, beyond the module's 60-dps default.
with mp.workdps(160):
    LN2_256 = int(mp.floor(mp.log(2) * (1 << 256)))
    LOG2E_256 = int(mp.floor((1 / mp.log(2)) * (1 << 256)))
assert 0 < LN2_256 < (1 << 256)
assert (1 << 256) <= LOG2E_256 < (1 << 257)
LN2_254 = LN2_256 >> 2                # ln2 * 2^254 (fits signed 256)
LN2_WQ2 = LN2_256 >> 128              # ln2 as a Q127.128 raw (fits signed 256)
LOG2E_VAL = mp.mpf(1) / mp.log(2)

# exp's wide2 rails: |x| >= 89 raw-2^128 saturates
# (127*ln2 = 88.03 < 89 < asinh(2^127) = 88.72)
EXP_SAT_HI = 89 * A128
EXP_SAT_LO = -(89 * A128)

HALF = A128 >> 1          # 0.5
ONE = A128                # 1.0
TWO = 2 * A128
TANH_LIM = 3 * (A128 >> 1)            # 1.5
ACOSH_LIM = TWO
MID_LIM = 88 * A128                   # sinh/cosh tail switch (w2exp rails at 88.03)
# a^2 fits the type below this (a <= isqrt(2^127 - 1) keeps a^2 <= 2^127-1);
# the exact integer, not a float truncation of 2^63.5
SQRT_LIM_INT = math.isqrt((1 << 127) - 1)
SQRT_LIM = SQRT_LIM_INT * A128
assert SQRT_LIM_INT ** 2 < (1 << 127) and (SQRT_LIM_INT + 1) ** 2 >= (1 << 127)


def q251(c):
    """Quantize a real coefficient to Q1.251 (round-half-up). The M33
    tables live at 2^251, not 2^254: the log1p and atanh minimax monomial
    coefficients reach ~9.1 in value (the x = -1 / t = 1 branch points),
    past the signed-256 word at Q1.254 — and the 2^-252 quantization sits
    ~120 bits below the accuracy budget, so the coarser scale costs
    nothing."""
    return int(mp.floor(c * C251 + mpf('0.5')))


def to_signed256(v):
    v %= (1 << 256)
    return v - (1 << 256) if v >= (1 << 255) else v


def clamp256(v):
    return I256_MAX if v > I256_MAX else (I256_MIN if v < I256_MIN else v)


def clamp128(v):
    return I128_MAX if v > I128_MAX else (I128_MIN if v < I128_MIN else v)


def w256_limbs(v):
    """Little-endian 32-bit limbs (8) of a two's complement 256-bit value."""
    v %= (1 << 256)
    return [(v >> (32 * i)) & 0xFFFFFFFF for i in range(8)]


def w256_words(v):
    """(hi, m2, m1, lo) 64-bit words of a two's complement 256-bit value."""
    v %= (1 << 256)
    return (to_signed256(v >> 192), (v >> 128) & ((1 << 64) - 1),
            (v >> 64) & ((1 << 64) - 1), v & ((1 << 64) - 1))


def from_w256_words(hi, m2, m1, lo):
    v = (hi % (1 << 64)) << 192 | m2 << 128 | m1 << 64 | lo
    return to_signed256(v)


# ---- Wq2 arithmetic mirrors --------------------------------------------------

def wq2_neg(v):
    if v == I256_MIN:
        return I256_MAX
    return -v


def wq2_add(a, b):
    s = a + b
    sa = a < 0
    sb = b < 0
    ss = to_signed256(s) < 0
    if sa == sb and ss != sa:
        return I256_MAX if not sa else I256_MIN
    return to_signed256(s)


def wq2_sub(a, b):
    return wq2_add(a, wq2_neg(b))


def wq2_mul(a, b):
    """Wq2.mul: exact 512-bit product, round-half-up >> 128, saturate."""
    return clamp256(rnd(a * b, 128))


def wq2_div(a, b):
    """Wq2.div: magnitudes, restoring division over |a| * 2^128, tie toward
    +infinity, rails."""
    if b == 0:
        if a == 0:
            return 0
        return I256_MIN if a < 0 else I256_MAX
    if a == 0:
        return 0
    n = abs(a)
    d = abs(b)
    neg = (a < 0) != (b < 0)
    N = n << 128
    q = N // d
    rem = N - q * d
    bump = (2 * rem > d) if neg else (2 * rem >= d)
    if bump:
        q += 1
    if q >= (1 << 255):
        return I256_MIN if neg else I256_MAX
    return to_signed256(-q if neg else q)


def wq2_sqrt(raw):
    """Wq2.sqrt: correctly rounded isqrt of raw * 2^128, bump iff rem > root."""
    assert raw > 0
    N = raw << 128
    r = math.isqrt(N)
    return r + (1 if N - r * r > r else 0)


def to_wq(raw256):
    """Wq2::to_wq: (raw + 2^63) >> 64 with round-half-up, saturating at the
    Q63.64 rails."""
    return clamp128(rnd(raw256, 64))


def from_wq(raw128):
    """Wq -> Wq2: exact shift."""
    return raw128 << 64


def to_fix256(raw256):
    """Wq2::to_fix: (raw + 2^95) >> 96 with round-half-up, saturating."""
    return clamp128(rnd(raw256, 96))


# ---- exact wide2 core mirrors ------------------------------------------------

def w2exp_k(v):
    """k = round_half_up(x * log2(e)) from the exact SIGNED 512-bit product
    (the same rounding as the Rust magnitude multiply + shr512_rnd path).
    prod = v * LOG2E_256; k = floor(prod / 2^384) with the half-up bump."""
    prod = v * LOG2E_256
    assert abs(prod) < (1 << 392), "wide2 octave product out of range"
    k = rnd(prod, 384)
    assert -128 <= k <= 128, f"wide2 octave count out of range: {k}"
    return k


def sim_w2exp(v):
    """w2exp: Wq2 -> Wq2, exact mirror of the planned Rust."""
    assert -(1 << 255) <= v < (1 << 255)
    sv = to_signed256(v)
    if sv >= EXP_SAT_HI:
        return I256_MAX
    if sv <= EXP_SAT_LO:
        return 0
    k = w2exp_k(sv)
    # r = x - k*ln2 formed EXACTLY at the 2^256 scale in 512 bits (x*2^256
    # is the exact shift x_raw << 128; k*LN2_256 is the exact magnitude
    # product; the constant's truncation bias stays below |k| units at that
    # scale, i.e. below 2^-248 in value — invisible at both output grids)
    r512 = sv * A128 - k * LN2_256
    assert abs(r512) < (mp.log(2) / 2) * (1 << 256) + 300, "wide2 exp r512 out of range"
    # the reduced argument STAYS at the exact 2^256 scale through the Horner
    # (products r512*H at scale 2^510 come back to Q1.254 with shift 256)
    H = W2EXP_COEFFS[-1]
    for c in reversed(W2EXP_COEFFS[1:-1]):
        p = rnd(r512 * H, 256)
        assert abs(p) < (142 * C251) // 100, "wide2 exp Horner accumulator"
        H = c + p
    E = W2EXP_COEFFS[0] + rnd(r512 * H, 256)    # exp(r) * 2^251
    assert (7 * C251) // 10 < E < (142 * C251) // 100, "wide2 exp(r) out of range"
    # result = e^x * 2^128 = E * 2^(k - 123); k in [124, 126] are exact
    # left shifts (no rounding — the E >= 2^251 saturation check runs first
    # on the k = 127 branch and the shifted E stays inside the signed word)
    if k >= 128:
        return I256_MAX
    if k == 127:
        return I256_MAX if E >= C251 else clamp256(E << 4)
    if k <= -130:
        return 0
    assert -129 <= k <= 126, f"wide2 exp octave beyond guard: k={k} sv={sv}"
    if k == 126:
        return clamp256(E << 3)
    if k == 125:
        return clamp256(E << 2)
    if k == 124:
        return clamp256(E << 1)
    if k == 123:
        return clamp256(E)
    return clamp256(rnd(E, 123 - k))


def sim_w2log(v):
    """w2log: Wq2 -> Wq2, exact mirror of the planned Rust."""
    sv = to_signed256(v)
    if sv <= 0:
        return I256_MIN
    raw = sv
    k = raw.bit_length() - 1 - 128              # floor(log2(x)), in [-128, 126]
    assert -128 <= k <= 126, "wide2 log octave out of range"
    m_raw = raw >> k if k >= 0 else raw << (-k)
    assert (1 << 128) <= m_raw < (1 << 129), "wide2 normalization out of range"
    num = m_raw - (1 << 128)
    den = m_raw + (1 << 128)
    # s = (m-1)/(m+1) at Q1.254: dividend num * 2^254 (382 bits)
    p = num << 254
    s_q = p // den
    s_q += 1 if 2 * (p - s_q * den) >= den else 0   # round-half-up
    assert 0 <= s_q <= (C254 // 3) + 4, f"wide2 s out of range: sv={sv} k={k}"
    # t = s^2 at Q1.254
    T = s_q * s_q
    t = rnd(T, 254)
    assert t < (1 << 252), "wide2 t out of range"
    # Horner with the exact rationals 1/(2n+1) at Q1.254
    H = W2LOG_COEFFS[-1]
    for c in reversed(W2LOG_COEFFS[1:-1]):
        pr = rnd(t * H, 254)
        H = c + pr
    A = W2LOG_COEFFS[0] + rnd(t * H, 254)       # R * 2^251 in [2^251, 1.063*2^251]
    assert (1 << 251) <= A < (1063 * C251) // 1000, "wide2 R out of range"
    logm = rnd(s_q * A, 250)                    # 2*s*R * 2^254 (s at 2^254, R at 2^251)
    assert 0 <= logm < (694 * C254) // 1000, "wide2 log(m) out of range"
    total = k * LN2_254 + logm                  # log(x) * 2^254, 512-bit
    assert abs(total) < 90 * C254, f"wide2 log total out of range: raw={raw}"
    return clamp256(rnd(total, 126))


def sim_w2expm1(v):
    """w2expm1: Wq2 -> Wq2."""
    sv = to_signed256(v)
    if sv >= EXP_SAT_HI:
        return I256_MAX
    av = abs(sv)
    if av <= HALF:
        x = sv
        H = W2EXPM1_COEFFS[-1]
        for c in reversed(W2EXPM1_COEFFS[1:-1]):
            H = c + rnd(x * H, 128)
        E = W2EXPM1_COEFFS[0] + rnd(x * H, 128)  # expm1(x)/x * 2^254
        assert abs(E) < (13 * C251) // 10, "wide2 expm1 series range"
        res = rnd(x * E, 251)                    # expm1(x) * 2^128
        assert abs(res) < (13 * A128) // 20, "wide2 expm1 result range"
        return clamp256(res)
    e = sim_w2exp(sv)
    if e >= I256_MAX:
        return I256_MAX
    return clamp256(e - ONE)


def sim_w2log1p(v):
    """w2log1p: Wq2 -> Wq2."""
    sv = to_signed256(v)
    if sv <= -ONE:
        return I256_MIN
    av = abs(sv)
    if av <= HALF:
        x = sv
        H = W2LOG1P_COEFFS[-1]
        for c in reversed(W2LOG1P_COEFFS[1:-1]):
            H = c + rnd(x * H, 128)
            assert abs(H) < (23 * C251) // 2, "wide2 log1p Horner accumulator"  # measured peak 10.71
        E = W2LOG1P_COEFFS[0] + rnd(x * H, 128)  # log1p(x)/x * 2^254
        assert abs(E) < (139 * C251) // 100, "wide2 log1p series range"
        res = rnd(x * E, 251)                    # log1p(x) * 2^128
        assert abs(res) < (7 * A128) // 10, "wide2 log1p result range"
        return clamp256(res)
    return sim_w2log(clamp256(ONE + sv))


# ---- wide2 hyperbolic sims ---------------------------------------------------

def series_w2(a, coeffs):
    """a * (1 + a^2 * M(a^2)) with the pinned leading 2^254; the square is
    the EXACT 512-bit product (scale 2^256), Horner shift 256; single final
    rounding rnd(a * S, 254). Returns raw."""
    T = abs(a) * abs(a)                         # a^2 * 2^256, exact
    assert T <= (1 << 255), "wide2 series input above 1/2"
    H = coeffs[-1]
    for c in reversed(coeffs[1:-1]):
        p = rnd(T * H, 256)
        H = c + p
        assert abs(H) < 9 * C251, "wide2 series accumulator"  # measured peak 8.10 (atanh)
    S = coeffs[0] + rnd(T * H, 256)             # f(a)/a * 2^254
    assert 0 < S < (27 * C251) // 20, "wide2 series value"
    res = rnd(a * S, 251)                       # f(a) * 2^128
    assert abs(res) < (1 << 224), "wide2 series result"
    return clamp256(res)


def cosh_series_w2(a, coeffs):
    """1 + a^2 * C(a^2) with C(0) = 1/2 pinned to exactly 2^250; W =
    (cosh-1)*2^251 via the exact square, then one rounding to the grid."""
    T = abs(a) * abs(a)
    assert T <= (1 << 255), "wide2 cosh series input"
    H = coeffs[-1]
    for c in reversed(coeffs[1:-1]):
        H = c + rnd(T * H, 256)
        assert 0 < H < (3 * C251) // 5, "wide2 cosh accumulator"
    C = coeffs[0] + rnd(T * H, 256)             # (cosh(a)-1)/a^2 * 2^251
    assert (1 << 250) <= C < (1 << 251), f"wide2 cosh C value: a={a} C={C}"
    W = rnd(T * C, 256)                         # (cosh(a)-1) * 2^251
    assert 0 <= W < (13 * C251) // 100, "wide2 cosh series w"
    return clamp256(ONE + rnd(W, 123))          # cosh(a) * 2^128


def sim_w2sinh(v):
    sv = to_signed256(v)
    neg = sv < 0
    a = wq2_neg(sv) if neg else sv
    if a <= HALF:
        res = series_w2(a, W2SINH_COEFFS)
    elif a <= MID_LIM:
        e1 = sim_w2exp(a)
        e2 = sim_w2exp(wq2_neg(a))
        d = e1 - e2
        assert 0 <= d < (1 << 511), "wide2 sinh mid difference"
        res = rnd(d, 1)
    else:
        t1 = sim_w2exp(clamp256(a - LN2_WQ2))
        if t1 >= I256_MAX:
            res = I256_MAX
        else:
            t2 = sim_w2exp(wq2_neg(clamp256(a + LN2_WQ2)))
            res = clamp256(t1 - t2)
    return clamp256(wq2_neg(res) if neg else res)


def sim_w2cosh(v):
    sv = to_signed256(v)
    a = wq2_neg(sv) if sv < 0 else sv
    if a <= HALF:
        return cosh_series_w2(a, W2COSH_COEFFS)
    if a <= MID_LIM:
        res = rnd(sim_w2exp(a) + sim_w2exp(wq2_neg(a)), 1)
        return clamp256(res)
    t1 = sim_w2exp(clamp256(a - LN2_WQ2))
    if t1 >= I256_MAX:
        return I256_MAX
    t2 = sim_w2exp(wq2_neg(clamp256(a + LN2_WQ2)))
    return clamp256(t1 + t2)


def sim_w2tanh(v):
    sv = to_signed256(v)
    neg = sv < 0
    a = wq2_neg(sv) if neg else sv
    if a <= TANH_LIM:
        two_a = wq2_mul(a, TWO)
        num = sim_w2expm1(two_a)
        den = clamp256(ONE + sim_w2exp(two_a))
        res = wq2_div(num, den)
    else:
        two_a = wq2_mul(a, TWO)
        t = sim_w2exp(wq2_neg(two_a))
        assert 0 <= t <= HALF, "wide2 tanh tail t"
        res = clamp256(ONE - wq2_div(wq2_mul(t, TWO), clamp256(ONE + t)))
    return clamp256(wq2_neg(res) if neg else res)


def sim_w2asinh(v):
    sv = to_signed256(v)
    neg = sv < 0
    a = wq2_neg(sv) if neg else sv
    if a <= HALF:
        res = series_w2(a, W2ASINH_COEFFS)
    elif a <= SQRT_LIM:
        a2 = wq2_mul(a, a)                      # no saturation below 2^63.5
        s = wq2_sqrt(clamp256(ONE + a2))        # sqrt(1 + a^2)
        res = sim_w2log(clamp256(a + s))
    else:
        u = wq2_div(ONE, wq2_mul(a, a))         # graceful under saturation
        s1 = wq2_sqrt(clamp256(ONE + u))
        w = wq2_div(wq2_sub(s1, ONE), TWO)      # (sqrt(1+u)-1)/2
        assert 0 <= w <= (1 << 126), "wide2 asinh tail w"
        res = clamp256(wq2_add(wq2_add(sim_w2log(a), LN2_WQ2), sim_w2log1p(w)))
    return clamp256(wq2_neg(res) if neg else res)


def sim_w2acosh(v):
    sv = to_signed256(v)
    if sv <= ONE:
        return 0
    if sv < ACOSH_LIM:
        t = sv - ONE                            # exact
        t2 = wq2_mul(t, t)
        s = wq2_sqrt(clamp256(clamp256(t + t) + t2))   # sqrt(2t + t^2)
        return sim_w2log1p(clamp256(t + s))
    u = wq2_div(ONE, wq2_mul(sv, sv))
    s1 = wq2_sqrt(clamp256(ONE - u))
    w = wq2_div(wq2_sub(ONE, s1), TWO)
    assert 0 <= w <= (1 << 126), f"wide2 acosh tail w: sv={sv}"
    return clamp256(wq2_add(wq2_add(sim_w2log(sv), LN2_WQ2), sim_w2log1p(wq2_neg(w))))


def sim_w2atanh(v):
    sv = to_signed256(v)
    neg = sv < 0
    a = wq2_neg(sv) if neg else sv
    if a >= ONE:
        res = I256_MAX
    elif a <= HALF:
        res = series_w2(a, W2ATANH_COEFFS)
    else:
        l1 = sim_w2log(clamp256(ONE + a))
        l2 = sim_w2log(clamp256(ONE - a))
        d = l1 - l2
        assert d > 0, "wide2 atanh mid difference"
        res = rnd(d, 1)
    return clamp256(wq2_neg(res) if neg else res)

# ---- M33 fits ---------------------------------------------------------------

def build_fits():
    h = mpf('0.5')
    fits = {}

    # exp: exp(r) = 1 + r*G(r) with G = (exp(r) - 1)/r on [-ln2/2, ln2/2]
    # (entire; degree 22 reaches ~1e-41), constant term pinned to exactly
    # 2^251 — the fit MUST be of the remainder divided by r, otherwise the
    # pin shifts every power up one degree (the eval becomes 1 + r*(exp-1))
    ln2h = mp.log(2) / 2
    cs, err = fit(lambda x: (mpexp(x) - 1) / x if abs(x) > mpf('1e-30') else mpf(1),
                  -ln2h, ln2h, 23)
    fits['W2EXP'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2exp_err'] = err

    # expm1: (expm1(x) - x)/x^2 on [-1/2, 1/2], degree 23, pinned
    cs, err = fit(lambda x: (mpexpm1(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('0.5'),
                  -h, h, 24)
    fits['W2EXPM1'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2expm1_err'] = err

    # log1p: (log1p(x) - x)/x^2 on [-1/2, 1/2]; the branch point at x = -1
    # bounds the decay: the Q127.128 target (rel <= 2^-129) needs degree 67 —
    # the M11-era degree 47 leaves a ~1.9e-27 fit error, i.e. thousands of
    # wide2 ulps
    cs, err = fit(lambda x: (mplog1p(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('-0.5'),
                  -h, h, 68)
    fits['W2LOG1P'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2log1p_err'] = err

    # log: the EXACT rationals 1/(2n+1), degree 39 (tail (1/3)^81 < 2^-133),
    # quantized at Q1.254
    fits['W2LOG'] = [q251(mpf(1) / (2 * n + 1)) for n in range(40)]

    # sinh: (sinh(sqrt t)/sqrt t - 1)/t on [0, 1/4], degree 11 (tail ~2^-140)
    cs, err = fit(lambda t: (msinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 6,
                  mpf(0), mpf('0.25'), 12)
    fits['W2SINH'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2sinh_err'] = err

    # cosh: (cosh(sqrt t) - 1)/t on [0, 1/4] with the constant term PINNED
    # to exactly 2^250 (C(0) = 1/2; the M11 table fit c0 directly and its
    # fit noise stayed under the assert slack — at the Q1.251 scale the
    # same relative noise is 6.4e32 units, so the pin is the honest form;
    # the a^2 factor keeps cosh(0) = 1 exact either way)
    cs, err = fit(lambda t: ((mcosh(msqrt(t)) - 1) / t - mpf('0.5')) / t
                  if abs(t) > mpf('1e-30') else mpf(1) / 24,
                  mpf(0), mpf('0.25'), 12)
    fits['W2COSH'] = [1 << 250] + [q251(c) for c in cs]
    fits['_w2cosh_err'] = err

    # asinh: (asinh(sqrt t)/sqrt t - 1)/t on [0, 1/4], degree 29 (rho ~ 0.17)
    cs, err = fit(lambda t: (masinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else -mpf(1) / 6,
                  mpf(0), mpf('0.25'), 30)
    fits['W2ASINH'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2asinh_err'] = err

    # atanh: (atanh(sqrt t)/sqrt t - 1)/t on [0, 1/4], degree 33
    cs, err = fit(lambda t: (matanh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 3,
                  mpf(0), mpf('0.25'), 34)
    fits['W2ATANH'] = [1 << 251] + [q251(c) for c in cs]
    fits['_w2atanh_err'] = err
    return fits


# ---- octave-count adversarial analysis --------------------------------------

def octave_convergents():
    """The exact worst-case analysis of the octave count
    k = round_half_up(x * log2(e)) over the whole guarded domain
    |x| < 89 (|x_raw| < 89 * 2^128).

    The Rust computes k from the exact integer product
    P = x_raw * LOG2E_256 = x_raw * (log2(e) * 2^256 - delta), delta in
    [0, 1), and rounds half-up at the 2^384 boundary. The count flips
    against the true value only if the true product sits within the
    constant's deficit x_raw * delta < x_raw of an odd multiple of 2^383:

        2^384 * D(m) < m <= 89 * 2^128,
        D(m) = |m * log2(e) - nearest half integer|.

    Writing the flip condition as a rational approximation of log2(e),
    |log2(e) - (2j+1)/(2m)| < D(m)/m, the CLASSICAL continued-fraction
    bound (valid for every numerator, parity included) gives
    |log2(e) - p/q| >= 1/((a+2) q^2) whenever q sits between the k-th and
    (k+1)-st convergent denominators and a is the next partial quotient.
    With q = 2m <= 2^131.2 this yields the RIGOROUS lower bound

        D(m) >= 1 / (4 (a+2) m) >= 1 / (4 (a+2) 2^130.2),

    so the count is provably correct for every input as soon as every
    partial quotient of log2(e) up to that depth satisfies
    4 (a+2) 2^130.2 < 2^249.5 — i.e. a < 2^115 (asserted below; log2(e)'s
    known partial quotients never exceed a few thousand at these depths).
    The search also pins the exact worst half-integer approaches for the
    adversarial tables: every integer |m| < 89 (brute-forced exactly) and
    the convergent denominators below 89."""
    with mp.workdps(340):
        beta = 1 / mp.log(2)
        x = beta
        cf = []
        den_prev, den_cur = 0, 1
        for _ in range(200):
            a = mp.floor(x)
            ai = int(a)
            cf.append(ai)
            den_next = ai * den_cur + den_prev
            if x - a < mp.mpf(10) ** (-320) or den_next > (1 << 133):
                break
            den_prev, den_cur = den_cur, den_next
            x = 1 / (x - a)
        max_a = max(cf)
        depth_den = den_cur
        # the rigorous bound: D(m) >= 1/((max_a + 2) 4 m) over m <= 2^130.2
        bound = 1 / (4 * (max_a + 2) * mpf(2) ** 131)
        thresh = mpf(89) * mpf(2) ** -256
        print(f"octave-count proof: log2(e) CF max partial quotient {max_a} "
              f"up to denominator {depth_den} ({len(cf)} terms); "
              f"D(m) >= {mp.nstr(bound, 6)} vs flip threshold {mp.nstr(thresh, 6)} "
              f"({float(bound / thresh):.3e}x margin)")
        assert bound > 4 * thresh, \
            "octave capture window too close: extend LOG2E to 288 fractional bits"
        # adversarial pins: the exact worst integer |m| < 89 (brute forced),
        # the convergent denominators below 89, and their neighborhoods
        best, best_m = mpf(10) ** 40, 0
        for m in range(1, 89):
            t = m * beta
            d = abs(t - mp.floor(t + mpf('0.5')))
            if d < best:
                best, best_m = d, m
        print(f"octave-count pins: worst integer approach m={best_m} "
              f"d={mp.nstr(best, 8)} ({float(-mp.log(best, 2)):.1f} bits)")
        pins_w2 = []
        pins_wq = []
        for mm in (best_m, best_m + 1, best_m - 1, 2 * best_m, best_m // 2):
            if mm and mm < 89:
                for sign in (1, -1):
                    pins_w2 += [sign * mm * A128, sign * mm * A128 + sign]
                    pins_wq += [sign * mm * A64, sign * mm * A64 + sign]
        pins_w2 += [A128, -A128, 2 * A128, -2 * A128]
        pins_wq += [A64, -A64, 2 * A64, -2 * A64]
        return pins_w2, pins_wq


# ---- Wq -> Wq wide2 wrappers (the *_wide2 family) ---------------------------

def sim_exp_wide2(v64):
    return to_wq(sim_w2exp(from_wq(v64)))


def sim_log_wide2(v64):
    return to_wq(sim_w2log(from_wq(v64)))


def sim_expm1_wide2(v64):
    return to_wq(sim_w2expm1(from_wq(v64)))


def sim_log1p_wide2(v64):
    return to_wq(sim_w2log1p(from_wq(v64)))


def sim_sinh_wide2(v64):
    return to_wq(sim_w2sinh(from_wq(v64)))


def sim_cosh_wide2(v64):
    return to_wq(sim_w2cosh(from_wq(v64)))


def sim_tanh_wide2(v64):
    return to_wq(sim_w2tanh(from_wq(v64)))


def sim_asinh_wide2(v64):
    return to_wq(sim_w2asinh(from_wq(v64)))


def sim_acosh_wide2(v64):
    return to_wq(sim_w2acosh(from_wq(v64)))


def sim_atanh_wide2(v64):
    return to_wq(sim_w2atanh(from_wq(v64)))


# ---- audit ------------------------------------------------------------------

def ulps_w64(res_raw, ref):
    """Q63.64 ulp distance (1 ulp = 2^-64); the *_wide2 wrappers' contract."""
    return mpf(res_raw) - ref * A64


def audit_wide2(name, sim, ref, point_sets):
    """Sweep a Wq -> Wq wide2 wrapper against the 60-digit reference.
    Returns (max_abs_w_ulps, argmax, n). The *_wide2 family targets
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
            v = mpf(V) / A64
            rv = ref(v)
            is_cplx = not isinstance(rv, mpf)
            if is_cplx or abs(rv * A64) > (1 << 127) - 1:
                n_rail += 1
                assert r != 0 or ref in (mplog, mplog1p), f"{name} rail zero at {V}"
                continue
            n += 1
            u = abs(ulps_w64(r, rv))
            if u > worst:
                worst = u
                arg = V
                arg_res = r
                arg_ref = rv
    flag = "OK <= 0.5" if worst <= mpf('0.5') else "** MISROUNDS **"
    print(f"{name:<12} {n:>7} pts  max {float(worst):9.6f} w-ulps  at raw {arg}  ({n_rail} rail)  [{flag}]")
    if worst > mpf('0.5'):
        print(f"    worst point: V={arg} res_raw={arg_res} ref={mp.nstr(arg_ref, 20)} ref*2^64={mp.nstr(arg_ref * A64, 20)}")
    return worst, arg, n


def audit_wq2(name, sim, ref, point_sets):
    """Sweep a Wq2-native core at the wide2 scale (1 ulp = 2^-128)."""
    worst = mpf(0)
    arg = 0
    n = 0
    n_rail = 0
    for pts in point_sets:
        for V in pts:
            r = sim(V)
            v = mpf(V) / A128
            rv = ref(v)
            if isinstance(rv, mp.mpc):
                # outside the real domain (log1p x <= -1, atanh |x| >= 1,
                # acosh x <= 1): the sim rails to MIN/MAX, and acosh's
                # domain edge clamps to ZERO (the sqrt convention — the
                # goldens pin these)
                n_rail += 1
                assert r in (I256_MIN, I256_MAX, I256_MIN + 1, 0), f"{name} domain rail at {V}"
                continue
            if abs(rv * A128) <= (1 << 255) - 1:
                n += 1
                scaled = mpf(r) - rv * A128
                u = abs(scaled if abs(rv) <= 1 else scaled / rv)
                if u > worst:
                    worst = u
                    arg = V
            else:
                n_rail += 1
                assert (r > 0) == (rv > 0) and r != 0, f"{name} rail direction at {V}"
    print(f"{name:<12} {n:>7} pts  max {float(worst):9.3f} w2-ulps  at raw {arg}  ({n_rail} rail)")
    return worst, arg, n


def run_audit(pins_w2, pins_wq):
    WQ_MAX_RAW = (1 << 127) - 1
    WQ_MIN_RAW = -(1 << 127)
    print("\nulp audit: *_wide2 wrappers vs 60-digit reference (Q63.64 ulps, target <= 0.5 = correctly rounded)")
    res = {}
    # exp: the whole Wq domain splits at the series boundary 0.5 and the
    # Q63.64-visible saturation 63*ln2 = 43.67
    res['exp_wide2'] = audit_wide2('exp_wide2', sim_exp_wide2, mpexp, [
        grid(-63 * A64, 63 * A64, 257) + rands(-63 * A64, 63 * A64, 4000) + NEAR0 + pins_wq,
        grid(43 * A64, 63 * A64, 129) + rands(43 * A64, WQ_MAX_RAW, 3000),
        grid(-63 * A64, -43 * A64, 129) + rands(WQ_MIN_RAW, -43 * A64, 3000),
        [43 * A64, 63 * A64, WQ_MAX_RAW, WQ_MIN_RAW, 1 << 70, -(1 << 70)] + pins_w2,
    ])
    res['log_wide2'] = audit_wide2('log_wide2', sim_log_wide2, mplog, [
        grid(1, 63 * A64, 257) + rands(1, 63 * A64, 4000) + list(range(1, 3000)),
        grid(43 * A64, WQ_MAX_RAW, 129) + rands(43 * A64, WQ_MAX_RAW, 3000),
        rands(1, 1 << 128, 1500) + [1, 2, WQ_MAX_RAW, WQ_MAX_RAW - 1],
    ])
    res['expm1_wide2'] = audit_wide2('expm1_wide2', sim_expm1_wide2, mpexpm1, [
        grid(-63 * A64, 63 * A64, 257) + rands(-63 * A64, 63 * A64, 4000) + NEAR0,
        boundary(1 << 63),
        grid(43 * A64, 63 * A64, 129) + rands(43 * A64, WQ_MAX_RAW, 2000),
        grid(-63 * A64, -43 * A64, 129) + rands(WQ_MIN_RAW, -43 * A64, 2000),
    ])
    res['log1p_wide2'] = audit_wide2('log1p_wide2', sim_log1p_wide2, mplog1p, [
        grid(-A64 + 1, WQ_MAX_RAW, 257) + rands(-A64 + 1, WQ_MAX_RAW, 4000) + NEAR0,
        boundary(1 << 63), boundary(-A64 - 1),
        [1, 2, WQ_MAX_RAW, -A64, WQ_MIN_RAW, -(1 << 63)],
    ])
    res['sinh_wide2'] = audit_wide2('sinh_wide2', sim_sinh_wide2, msinh, [
        grid(-63 * A64, 63 * A64, 257) + rands(-63 * A64, 63 * A64, 4000) + NEAR0,
        boundary(1 << 63), boundary(21 * A64),
        grid(21 * A64, WQ_MAX_RAW, 129) + rands(21 * A64, WQ_MAX_RAW, 2000),
        grid(WQ_MIN_RAW, -21 * A64, 129) + rands(WQ_MIN_RAW, -21 * A64, 2000),
    ])
    res['cosh_wide2'] = audit_wide2('cosh_wide2', sim_cosh_wide2, mcosh, [
        grid(-63 * A64, 63 * A64, 257) + rands(-63 * A64, 63 * A64, 4000) + NEAR0,
        boundary(1 << 63), boundary(21 * A64),
        grid(21 * A64, WQ_MAX_RAW, 129) + rands(21 * A64, WQ_MAX_RAW, 2000),
        grid(WQ_MIN_RAW, -21 * A64, 129) + rands(WQ_MIN_RAW, -21 * A64, 2000),
    ])
    res['tanh_wide2'] = audit_wide2('tanh_wide2', sim_tanh_wide2, mtanh, [
        grid(WQ_MIN_RAW + 1, WQ_MAX_RAW, 257) + rands(WQ_MIN_RAW + 1, WQ_MAX_RAW, 4000) + NEAR0,
        boundary(3 << 62),
        grid(3 << 62, WQ_MAX_RAW, 129) + rands(3 << 62, WQ_MAX_RAW, 1500),
        grid(WQ_MIN_RAW, -(3 << 62), 129) + rands(WQ_MIN_RAW, -(3 << 62), 1500),
    ])
    res['asinh_wide2'] = audit_wide2('asinh_wide2', sim_asinh_wide2, masinh, [
        grid(WQ_MIN_RAW + 1, WQ_MAX_RAW, 257) + rands(WQ_MIN_RAW + 1, WQ_MAX_RAW, 4000) + NEAR0,
        boundary(1 << 63),
        grid(1 << 63, WQ_MAX_RAW, 129) + rands(1 << 63, WQ_MAX_RAW, 2500),
        grid(WQ_MIN_RAW, -(1 << 63), 129) + rands(WQ_MIN_RAW, -(1 << 63), 2500),
    ])
    res['acosh_wide2'] = audit_wide2('acosh_wide2', sim_acosh_wide2, macosh, [
        list(range((1 << 64) + 1, (1 << 64) + 6000)) + rands((1 << 64) + 1, WQ_MAX_RAW, 4000)
        + grid((1 << 64) + 1, WQ_MAX_RAW, 257) + boundary(2 << 64),
    ])
    res['atanh_wide2'] = audit_wide2('atanh_wide2', sim_atanh_wide2, matanh, [
        grid(-A64 - 1, A64 - 1, 257) + rands(-A64 - 1, A64 - 1, 5000) + NEAR0
        + list(range(A64 - 6000, A64)),
    ])
    print("\nulp audit: Wq2-native cores at the wide2 scale (1 w2-ulp = 2^-128, abs |r| <= 1, rel above)")
    res['w2exp'] = audit_wq2('w2exp', sim_w2exp, mpexp, [
        grid(-89 * A128, 89 * A128, 201) + rands(-89 * A128, 89 * A128, 3000)
        + rands(-(1 << 198), 1 << 198, 1500) + pins_w2,
        [89 * A128, -(89 * A128), 1 << 198, -(1 << 198)],
    ])
    res['w2log'] = audit_wq2('w2log', sim_w2log, mplog, [
        grid(1, 126 * A128, 201) + rands(1, 126 * A128, 3000) + rands(1, 1 << 255, 1500)
        + list(range(1, 2000)),
    ])
    res['w2expm1'] = audit_wq2('w2expm1', sim_w2expm1, mpexpm1, [
        grid(-89 * A128, 89 * A128, 201) + rands(-89 * A128, 89 * A128, 3000)
        + rands(-(1 << 198), 1 << 198, 1500),
    ])
    res['w2log1p'] = audit_wq2('w2log1p', sim_w2log1p, mplog1p, [
        grid(-A128 + 1, 126 * A128, 201) + rands(-A128 + 1, 126 * A128, 3000)
        + rands(-(1 << 255) + 1, (1 << 255) - 1, 1500),
    ])
    res['w2sinh'] = audit_wq2('w2sinh', sim_w2sinh, msinh, [
        grid(-89 * A128, 89 * A128, 201) + rands(-89 * A128, 89 * A128, 3000),
        grid(-5 * A128, 5 * A128, 201) + rands(-5 * A128, 5 * A128, 3000) + NEAR0,
    ])
    res['w2cosh'] = audit_wq2('w2cosh', sim_w2cosh, mcosh, [
        grid(-89 * A128, 89 * A128, 201) + rands(-89 * A128, 89 * A128, 3000),
        grid(-5 * A128, 5 * A128, 201) + rands(-5 * A128, 5 * A128, 3000) + NEAR0,
    ])
    res['w2tanh'] = audit_wq2('w2tanh', sim_w2tanh, mtanh, [
        grid(-3 * A128, 3 * A128, 201) + rands(-3 * A128, 3 * A128, 4000) + NEAR0,
        grid(1 << 127, 3 * A128, 129) + rands(1 << 127, 3 * A128, 1500),
        grid(-3 * A128, -(1 << 127), 129) + rands(-3 * A128, -(1 << 127), 1500),
        rands(-(1 << 255) + 1, (1 << 255) - 1, 1000),
        [A128, -A128, 2 * A128, -2 * A128, (1 << 255) - 1, -(1 << 255)],
    ])
    res['w2asinh'] = audit_wq2('w2asinh', sim_w2asinh, masinh, [
        grid(-(1 << 255) + 1, (1 << 255) - 1, 201) + rands(-(1 << 255) + 1, (1 << 255) - 1, 3000),
        grid(-2 * A128, 2 * A128, 201) + rands(-2 * A128, 2 * A128, 3000) + NEAR0,
        [SQRT_LIM_INT * A128 + k for k in range(-3, 4)],
    ])
    res['w2acosh'] = audit_wq2('w2acosh', sim_w2acosh, macosh, [
        grid((1 << 128) + 1, (1 << 255) - 1, 201) + rands((1 << 128) + 1, (1 << 255) - 1, 3000),
        grid((1 << 128) + 1, 3 * A128, 201) + rands((1 << 128) + 1, 3 * A128, 3000),
        [A128 + k for k in range(-3, 5)] + [2 * A128 + k for k in range(-3, 4)] + boundary(2 * A128),
    ])
    res['w2atanh'] = audit_wq2('w2atanh', sim_w2atanh, matanh, [
        grid(-A128 + 1, A128 - 1, 257) + rands(-A128 + 1, A128 - 1, 5000) + NEAR0
        + list(range(A128 - 6000, A128)),
    ])
    return res

# ---- goldens ------------------------------------------------------------------

GOLDENS_WIDE2 = {
    'exp_wide2': [0, 1, 2, 1 << 64, 2 << 64, 8589934592, -(1 << 64), -(44 << 64),
                  (44 << 64), 31 << 64, -31 << 64, (1 << 126) - 1, 11674931555,
                  13249961062380153451],
    'log_wide2': [1, 2, 3, 1 << 64, 2 << 64, 8589934592, (1 << 126) - 1,
                  (1 << 126), (1 << 127) - 1, 10 << 64],
    'expm1_wide2': [0, 1, 2, 1 << 32, 1 << 63, (1 << 63) + 1, -(1 << 63) - 1,
                    10 << 64, 21 << 64, 44 << 64, -(44 << 64), 11674931555],
    'log1p_wide2': [0, 1, 2, 1 << 32, 1 << 63, (1 << 63) + 1, -(1 << 63) - 1,
                    -(1 << 64), (1 << 127) - 1, (1 << 126) + 5],
    'sinh_wide2': [0, 1, 1 << 32, 1 << 63, (1 << 63) + 1, 2 << 64, 10 << 64,
                   21 << 64, (21 << 64) + 1, 22 << 64, 25 << 64,
                   (1 << 126) - 1, -(1 << 126) - 1],
    'cosh_wide2': [0, 1, 1 << 32, 1 << 63, 2 << 64, 10 << 64, 21 << 64,
                   (21 << 64) + 1, 25 << 64, (1 << 126) - 1, -(1 << 126) - 1],
    'tanh_wide2': [0, 1, 1 << 32, 1 << 63, 3 << 62, (3 << 62) + 1, 5 << 64,
                   10 << 64, 30 << 64, (1 << 127) - 1, -(1 << 127), -8589934592],
    'asinh_wide2': [0, 1, 1 << 32, 1 << 63, (1 << 63) + 1, 2 << 64, 10 << 64,
                    (1 << 126) - 1, (1 << 127) - 1, -(1 << 127)],
    'acosh_wide2': [0, (1 << 64) - 1, 1 << 64, (1 << 64) + 1, (1 << 64) + (1 << 40),
                    3 << 63, (2 << 64) - 1, 2 << 64, 4 << 64, 10 << 64,
                    (1 << 126) - 1, (1 << 127) - 1],
    'atanh_wide2': [0, 1, 1 << 32, 1 << 63, (1 << 63) + 1, (1 << 64) - 2,
                    (1 << 64) - 1, 1 << 64, (1 << 64) + 1, -(1 << 64) - 1,
                    (1 << 127) - 1],
}

SIMS_WIDE2 = {
    'exp_wide2': sim_exp_wide2, 'log_wide2': sim_log_wide2,
    'expm1_wide2': sim_expm1_wide2, 'log1p_wide2': sim_log1p_wide2,
    'sinh_wide2': sim_sinh_wide2, 'cosh_wide2': sim_cosh_wide2,
    'tanh_wide2': sim_tanh_wide2, 'asinh_wide2': sim_asinh_wide2,
    'acosh_wide2': sim_acosh_wide2, 'atanh_wide2': sim_atanh_wide2,
}


def hi_lo_w_signed(v):
    """A Wq raw (128-bit) as (hi, lo) with the hi word SIGNED (the Wq
    accessors' convention)."""
    v %= (1 << 128)
    hi = v >> 64
    if hi >= (1 << 63):
        hi -= (1 << 64)
    return (hi, v & ((1 << 64) - 1))


def print_goldens():
    print("\ngolden vectors (paste into src/wide2.rs unit tests):")
    for name, pts in GOLDENS_WIDE2.items():
        print(f"\n// {name}")
        for V in pts:
            ihi, ilo = hi_lo_w_signed(V)
            ohi, olo = hi_lo_w_signed(SIMS_WIDE2[name](V))
            print(f"        let r = {name}(Wq::from_bits({ihi}, {ilo}));")
            print(f"        assert_eq!((r.hi(), r.lo()), ({ohi}, {olo}));")
    # a few Wq2-native (hi, m2, m1, lo) goldens
    print("\n// Wq2-native cores (from_bits(hi, m2, m1, lo) quadruples)")
    for label, v, sim in [
        ("w2exp(1.0)", 1 << 128, sim_w2exp),
        ("w2exp(2.0)", 2 << 128, sim_w2exp),
        ("w2log(2.0)", 2 << 128, sim_w2log),
        ("w2log(10.0)", 10 << 128, sim_w2log),
        ("w2expm1(1.0)", 1 << 128, sim_w2expm1),
        ("w2log1p(0.5)", 1 << 127, sim_w2log1p),
        ("w2sinh(1.0)", 1 << 128, sim_w2sinh),
        ("w2cosh(1.0)", 1 << 128, sim_w2cosh),
        ("w2tanh(1.0)", 1 << 128, sim_w2tanh),
        ("w2asinh(2.0)", 2 << 128, sim_w2asinh),
        ("w2acosh(2.0)", 2 << 128, sim_w2acosh),
        ("w2atanh(0.5)", 1 << 127, sim_w2atanh),
        ("w2exp(0.5)", 1 << 127, sim_w2exp),
        ("w2log(3.0)", 3 << 128, sim_w2log),
    ]:
        fn = label.split("(")[0]
        iw = w256_words(v)
        ow = w256_words(sim(v))
        print(f"        let r = {fn}(Wq2::from_bits({iw[0]}, {iw[1]}, {iw[2]}, {iw[3]}));")
        print(f"        assert_eq!((r.hi(), r.m2(), r.m1(), r.lo()), ({ow[0]}, {ow[1]}, {ow[2]}, {ow[3]})); // {label}")


def hi_lo_w(v):
    """A Wq result raw (128-bit) as (hi, lo)."""
    v %= (1 << 128)
    return (v >> 64, v & ((1 << 64) - 1))


# ---- consts.rs M33 block -------------------------------------------------------

def emit_consts():
    lines = []
    a = lines.append
    a("// ---- M33: Q127.128 internal mode (generated by codegen/gen_wide2.py) ----")
    a("// Q1.251 coefficients for the wide2 pipeline, stored as (i64, u64, u64,")
    a("// u64) two's complement quadruples (hi word signed). The M33 tables")
    a("// live at 2^251, not 2^254: the log1p/atanh monomial minimax")
    a("// coefficients reach ~9.1 in value (the x = -1 / t = 1 branch points),")
    a("// past the signed-256 word at Q1.254 — and the 2^-252 quantization")
    a("// sits ~120 bits below the accuracy budget. The *_wide2")
    a("// Wq -> Wq wrappers are correctly rounded at the Q63.64 boundary")
    a("// (audit: max 0.5 w-ulp); the Wq2-native cores audit at the wide2")
    a("// scale (1 w2-ulp = 2^-128).")
    a("//")
    a("// exp: pinned exp(r) - 1, degree 22 on [-ln2/2, ln2/2] (entire,")
    a("// quantization error ~2^-243 sits far below the wide2 ulp). expm1:")
    a("// pinned degree-23 in x on |x| <= 1/2. log1p: pinned degree-67 (the")
    a("// x = -1 branch point bounds the coefficient decay). log: the EXACT")
    a("// rationals 1/(2n+1) through degree 39 (tail (1/3)^81 < 2^-133).")
    a("// sinh/cosh/asinh/atanh: pinned series in the exact square a^2 (a")
    a("// 512-bit product at scale 2^256, Horner shift 256).")
    for nm in ['W2EXP', 'W2EXPM1', 'W2LOG1P', 'W2LOG', 'W2SINH', 'W2COSH', 'W2ASINH', 'W2ATANH']:
        coeffs = COEFFS[nm]
        quads = ", ".join(f"({to_signed256(c) >> 192}, {(c % (1 << 256)) >> 128 & ((1 << 64) - 1)}, {(c % (1 << 256)) >> 64 & ((1 << 64) - 1)}, {c % (1 << 64)})"
                          for c in coeffs)
        a(f"pub(crate) const {nm}_COEFFS: [(i64, u64, u64, u64); {len(coeffs)}] = [{quads}];")
    a("// ---- end M33 ----")
    return "\n".join(lines) + "\n"


def emit_limb_consts():
    """The ln2 / log2(e) 256-fractional-bit constants as limb tables."""
    lines = []
    a = lines.append
    a("// ln2 truncated at 256 fractional bits (eight 32-bit limbs,")
    a("// little-endian UNSIGNED magnitude: value = sum LN2_256_LIMBS[i] *")
    a("// 2^(32*i) / 2^256). The value ln2 * 2^256 >= 2^255 does NOT fit a")
    a("// signed 256-bit word, so the wide2 exp keeps it as a magnitude and")
    a("// forms k*ln2 through a signed-by-magnitude product (the M11")
    a("// two-piece lesson, generalized to one unsigned table). The constant's")
    a("// own truncation bias stays below |k| <= 128 units at the 2^256 scale")
    a("// of the reduced argument — under 2^-248 in value, invisible at both")
    a("// output grids.")
    a(f"pub(crate) const LN2_256_LIMBS: [u32; 8] = {w256_limbs(LN2_256)};")
    a("")
    a("// log2(e) truncated at 256 fractional bits (nine 32-bit limbs:")
    a("// log2(e) * 2^256 needs 257 bits). Used ONLY for the octave count")
    a("// k = round_half_up(x*log2(e)) via the EXACT magnitude product with")
    a("// the guarded |x| < 89 raw — the convergent search in the codegen")
    a("// pins the closest half-integer approaches and proves the count")
    a("// correct for every input.")
    a(f"pub(crate) const LOG2E_256_LIMBS: [u32; 9] = {[(LOG2E_256 >> (32 * i)) & 0xFFFFFFFF for i in range(9)]};")
    return "\n".join(lines) + "\n"


def write_consts():
    path = "src/consts.rs"
    with open(path) as f:
        src = f.read()
    while True:
        start = src.find("// ---- M33:")
        if start == -1:
            break
        end = src.find("// ---- end M33 ----", start)
        assert end != -1, "unterminated M33 block in consts.rs"
        end += len("// ---- end M33 ----\n")
        src = src[:start] + src[end:]
    with open(path, "a") as f:
        f.write("\n" + emit_limb_consts() + "\n" + emit_consts())
    print(f"\nconsts.rs updated ({path})")


def self_check_anchors():
    """Documentation anchors, recomputed exactly (the doc-test values)."""
    checks = []
    # w2exp(1) = e at Q127.128; w2log(2); w2expm1(1); w2log1p(0.5)
    checks.append(("w2exp(1)", sim_w2exp(1 << 128)))
    checks.append(("w2log(2)", sim_w2log(2 << 128)))
    checks.append(("w2expm1(1)", sim_w2expm1(1 << 128)))
    checks.append(("w2log1p(0.5)", sim_w2log1p(1 << 127)))
    # the wrapper anchors at the Q63.64 grid
    checks.append(("exp_wide2(1.0)", sim_exp_wide2(1 << 64)))
    # Wq2 arithmetic anchors
    checks.append(("wq2_mul tie: raw 3 * 0.5", wq2_mul(3, HALF)))
    checks.append(("wq2_div tie: raw 1 / 2", wq2_div(1, TWO)))
    checks.append(("wq2_sqrt(2.25)", wq2_sqrt(int(2.25 * A128))))
    checks.append(("wq2_sqrt(2)", wq2_sqrt(2 * A128)))
    for name, v in checks:
        print(f"  anchor {name}: {v}")
    return checks


def main():
    fits = build_fits()
    print("fit errors (value scale):")
    for k in ['w2exp', 'w2expm1', 'w2log1p', 'w2sinh', 'w2cosh', 'w2asinh', 'w2atanh']:
        print(f"  {k:<8} {float(fits['_' + k + '_err']):.3e}")
    global W2EXP_COEFFS, W2EXPM1_COEFFS, W2LOG1P_COEFFS, W2LOG_COEFFS
    global W2SINH_COEFFS, W2COSH_COEFFS, W2ASINH_COEFFS, W2ATANH_COEFFS, COEFFS
    W2EXP_COEFFS = fits['W2EXP']
    W2EXPM1_COEFFS = fits['W2EXPM1']
    W2LOG1P_COEFFS = fits['W2LOG1P']
    W2LOG_COEFFS = fits['W2LOG']
    W2SINH_COEFFS = fits['W2SINH']
    W2COSH_COEFFS = fits['W2COSH']
    W2ASINH_COEFFS = fits['W2ASINH']
    W2ATANH_COEFFS = fits['W2ATANH']
    COEFFS = {n: fits[n] for n in ['W2EXP', 'W2EXPM1', 'W2LOG1P', 'W2LOG', 'W2SINH', 'W2COSH', 'W2ASINH', 'W2ATANH']}
    # sanity: every coefficient fits a signed 256-bit
    for nm, arr in COEFFS.items():
        for c in arr:
            assert -(1 << 255) <= c < (1 << 255), f"{nm} coefficient out of signed 256-bit range: {c}"
    print("\nall coefficients fit signed 256-bit: OK")
    print("\ncoefficients per table:", {n: len(v) for n, v in COEFFS.items()})
    pins_w2, pins_wq = octave_convergents()
    self_check_anchors()
    run_audit(pins_w2, pins_wq)
    print_goldens()
    write_consts()


if __name__ == "__main__":
    main()
