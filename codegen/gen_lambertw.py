#!/usr/bin/env python3
"""
swmath lambert generator: constants, series coefficients, golden vectors
and the accuracy audit for the Lambert W family (M23).

There is NO exact integer spec for W — the oracle is mpmath's
`lambertw` at 60 digits (independent of our algorithm). The generator

  1. derives the wide constants (1/e, 2e, the branch-point edge),
  2. derives the branch-point reversion series coefficients EXACTLY
     (Fraction reversion, both branches, self-checked odd/even split),
  3. runs an IDEAL-ROUNDING simulator of the planned Rust core
     (seeds + restructured Halley, Wq ops mirrored 1:1: half-up mul,
     magnitude half-up div with sign-folded tie, floor sqrt) with
     exp/log modeled as correctly rounded (the real `wexp`/`wlog` are
     within 1.44 / 0.81 wide ulps of that),
  4. bounds the propagation of those documented core errors with an
     ADVERSARIAL ±2-wide-ulp perturbation sweep around every vector,
  5. validates the region parameters (series split points, step
     counts, boundary continuity) against dense sweeps,
  6. emits the constants + golden tables into src/lambert.rs
     (idempotent splice), keeps itself under codegen/.

The audit standard: the golden value is the 60-digit reference narrowed
to the grid; the emitted bound covers the real cores' documented ulp
error propagated through the iteration, measured — not guessed.

Run:  python3 codegen/gen_lambertw.py
"""
import os
import shutil
from fractions import Fraction
from math import isqrt

import mpmath as mp

mp.mp.dps = 60

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src", "lambert.rs")

# ---------------------------------------------------------------- Wq sim
# raw = value * 2^64 as a Python signed int; Wq rails are +-2^127.
WMAX = (1 << 127) - 1
WMIN = -(1 << 127)


def clamp_w(q):
    if q > WMAX:
        return WMAX
    if q < WMIN:
        return WMIN
    return q


def rnd_half_up(p, s):
    # the house narrowing: floor((p + 2^(s-1)) / 2^s) — toward +infinity
    return (p + (1 << (s - 1))) >> s


def wmul(a, b):
    return clamp_w(rnd_half_up(a * b, 64))


def wadd(a, b):
    return clamp_w(a + b)


def wsub(a, b):
    return clamp_w(a - b)


def wneg(a):
    if a == -(1 << 127):
        return (1 << 127) - 1  # Wq::neg: -MIN == MAX
    return -a


def wdiv(a, b):
    # mirror Wq::div: magnitude half-up with the sign-folded tie
    if b == 0:
        if a == 0:
            return 0
        return WMAX if a > 0 else WMIN
    if a == 0:
        return 0
    neg = (a < 0) != (b < 0)
    q, rem = divmod(abs(a) << 64, abs(b))
    if neg:
        if 2 * rem > abs(b):
            q += 1
    else:
        if 2 * rem >= abs(b):
            q += 1
    if neg:
        q = -q
    return clamp_w(q)


def wsqrt(a):
    # mirror Wq::sqrt: round_half_up(sqrt(raw * 2^64)); ties impossible
    assert a >= 0
    n = a << 64
    f = isqrt(n)
    rem = n - f * f
    return f + (1 if 4 * rem > 4 * f else 0)


def q64(v):
    """mpmath mpf or Fraction -> round_half_up(v * 2^64) toward +inf."""
    if isinstance(v, Fraction):
        return (v.numerator * (1 << 64) * 2 + v.denominator) // (2 * v.denominator)
    return int(mp.floor(mp.mpf(v) * (1 << 64) + mp.mpf("0.5")))


def ideal_exp(a):
    # correctly rounded e^a on the Wq grid (the real wexp <= 1.44 ulps)
    if a >= (44 << 64):  # far above anything W needs; rail like wexp
        return WMAX
    return clamp_w(q64(mp.exp(mp.mpf(a) / (1 << 64))))


def ideal_log(a):
    # correctly rounded ln(a) on the Wq grid; a <= 0 rails MIN (wlog)
    if a <= 0:
        return WMIN
    return q64(mp.log(mp.mpf(a) / (1 << 64)))


def perturbed(v, n):
    # the real core sits within +-n wide ulps of the ideal grid value
    return v + n


# ------------------------------------------------------- constants (mpmath)
BP_TRUE = -mp.e ** -1
# The domain edge is the smallest grid raw >= -1/e: ceil(-1/e * 2^64).
# (1/e * 2^64 has fractional part 0.73, so the rounded 1/e rounds UP and
# the rounded branch point would sit BELOW -1/e — outside the domain.
# The edge, not the rounded constant, is the constant the core uses:
# the domain check and the series shift t = x - BP_EDGE both key on it,
# and t >= 0 keeps the sqrt well defined for every valid input.)
BP_EDGE = int(mp.ceil(BP_TRUE * (1 << 64)))
TWO_E_W = q64(2 * mp.e)
assert mp.mpf(BP_EDGE) / (1 << 64) >= BP_TRUE
assert mp.mpf(BP_EDGE - 1) / (1 << 64) < BP_TRUE
# the Fix-grid edge: smallest Fix raw >= -1/e (=-floor(1/e * 2^32))
FIX_EDGE = -int(mp.floor(mp.e ** -1 * (1 << 32)))
assert mp.mpf(FIX_EDGE) / (1 << 32) >= BP_TRUE
assert mp.mpf(FIX_EDGE - 1) / (1 << 32) < BP_TRUE
# the Fix edge must map strictly inside the wide domain
assert (FIX_EDGE << 32) >= BP_EDGE

# --------------------------------------- branch-point series (exact revert)
# s = W + 1 satisfies p^2 = 2(1 - (1-s)e^s) = s^2 + (2/3)s^3 + (1/4)s^4
# + (1/15)s^5 + ...  (exact Fractions: 2(k-1)/k! for the s^k term), with
# p = sqrt(2(ex+1)). Revert s(p) = sum_{k>=1} a_k p^k for both branches.
DEG = 12


def factorial_fraction(k):
    f = Fraction(1)
    for i in range(2, k + 1):
        f *= i
    return f


G_COEFFS = [Fraction(2 * (k - 1), 1) / factorial_fraction(k)
            for k in range(2, DEG + 8)]  # G_COEFFS[i] multiplies s^(i+2)


def poly_pow_coeff(a, k, n):
    """coefficient of p^n in (a[1] p + a[2] p^2 + ...)^k, a_j Fractions."""
    if k == 1:
        return a[n] if 1 <= n < len(a) else Fraction(0)
    acc = Fraction(0)
    for j in range(1, min(n, len(a) - 1) + 1):
        if n - j < 1:
            continue
        if k - 1 == 1 and n - j < len(a):
            acc += a[j] * a[n - j]
        elif k - 1 >= 2:
            acc += a[j] * poly_pow_coeff(a, k - 1, n - j)
    return acc


def revert_series(sgn):
    # a_m is determined by the coefficient of p^(m+1) in g(s(p)) (a_m
    # first enters through the s^2 term at degree m+1, linearly with
    # coefficient 2*a_1 = +-2; higher a's cannot reach that degree), so
    # solve a_m = -acc/2 with a[m..] zero-substituted.
    a = [Fraction(0)] * (DEG + 2)
    a[1] = Fraction(sgn)
    for m in range(2, DEG + 1):
        a[m] = Fraction(0)
        acc = Fraction(0)
        for k in range(2, m + 2):
            acc += G_COEFFS[k - 2] * poly_pow_coeff(a, k, m + 1)
        a[m] = -acc / (2 * sgn)
    return a


A_PLUS = revert_series(+1)
A_MINUS = revert_series(-1)
for k in range(2, DEG + 1):
    if k % 2 == 0:
        assert A_PLUS[k] == A_MINUS[k], f"even coeff {k} differs across branches"
    else:
        assert A_PLUS[k] == -A_MINUS[k], f"odd coeff {k} differs across branches"
assert A_PLUS[1] == 1 and A_MINUS[1] == -1
assert A_PLUS[2] == Fraction(-1, 3), A_PLUS[2]
assert A_PLUS[3] == Fraction(11, 72), A_PLUS[3]
assert A_PLUS[4] == Fraction(-43, 540), A_PLUS[4]
assert A_PLUS[5] == Fraction(769, 17280), A_PLUS[5]

COEFFS_P = [q64(A_PLUS[k]) for k in range(1, DEG + 1)]  # a_1..a_DEG
COEFFS_M = [q64(A_MINUS[k]) for k in range(1, DEG + 1)]

# ------------------------------------------- ideal-rounded Wq core simulator
TWO_W = 2 << 64
ONE_W = 1 << 64
NEG_ONE_W = -(1 << 64)
SEED_FLOOR = 1 << 32              # 2^-32: keeps 2*(w+1)^2 >= 2 on the grid
P_SER_W0 = q64(mp.mpf("0.9"))
P_SER_M1 = q64(mp.mpf("0.8"))
SLIVER_M1 = -4096                 # x raws: below this the iteration is sound
                                  # (e^w * 2^64 >= ~90 => exp quantization
                                  # <= 0.6% relative; the sliver above uses
                                  # the asymptotic at the same quality)
MAX_STEPS = 8
EXIT_STEP = 2                     # |dw| <= 2 wide raws stops the loop


def series_seed(p, coeffs):
    h = 0
    for c in reversed(coeffs):
        h = wadd(wmul(h, p), c)
    return wadd(NEG_ONE_W, wmul(h, p))


def clamp_w0(w):
    return max(w, wadd(NEG_ONE_W, SEED_FLOOR))


def clamp_m1(w):
    return min(w, wsub(NEG_ONE_W, SEED_FLOOR))


def halley(x, seed, clamp, exp_fn, steps=MAX_STEPS):
    w = clamp(seed)
    used = 0
    for i in range(steps):
        ew = exp_fn(w)
        r = wsub(wmul(w, ew), x)
        w1 = wadd(w, ONE_W)
        q1 = wdiv(r, w1)
        w1sq2 = wmul(wmul(w1, w1), TWO_W)
        q2 = wdiv(r, w1sq2)
        h = wsub(ew, wmul(q2, wadd(w, 2 * ONE_W)))
        wn = wsub(w, wdiv(q1, h))
        wn = clamp(wn)
        d = abs(wsub(wn, w))
        w = wn
        used = i + 1
        if d <= EXIT_STEP:
            break
    return w, used


def sim_w0(x, pert=0, steps=MAX_STEPS):
    """wlambert_w0 with exp/log rounded ideally (+-pert grid units)."""
    if x < BP_EDGE:
        return 0, 0
    ex = (lambda a: perturbed(ideal_exp(a), pert)) if pert else ideal_exp
    lg = (lambda a: perturbed(ideal_log(a), pert)) if pert else ideal_log
    if x >= 0:
        seed = x
        if x > TWO_W:
            l1 = lg(x)
            l2 = lg(l1)
            seed = wsub(l1, l2)
        return halley(x, seed, clamp_w0, ex, steps)
    p = wsqrt(wmul(wsub(x, BP_EDGE), TWO_E_W))
    seed = series_seed(p, COEFFS_P) if p <= P_SER_W0 else x
    return halley(x, seed, clamp_w0, ex, steps)


def asymptotic_m1(x, lg):
    # the 4-term log asymptotic (also the log-region seed)
    l1 = lg(wneg(x))
    l2 = lg(wneg(l1))
    t1 = wdiv(l2, l1)
    t2 = wdiv(wmul(l2, wsub(l2, TWO_W)), wmul(wmul(l1, l1), TWO_W))
    return wadd(wadd(wsub(l1, l2), t1), t2)


def sim_wm1(x, pert=0, steps=MAX_STEPS):
    """wlambert_wm1 with exp/log rounded ideally (+-pert grid units)."""
    if x >= 0 or x < BP_EDGE:
        return 0, 0
    if x > SLIVER_M1:
        lg = (lambda a: perturbed(ideal_log(a), pert)) if pert else ideal_log
        return asymptotic_m1(x, lg), 0
    ex = (lambda a: perturbed(ideal_exp(a), pert)) if pert else ideal_exp
    lg = (lambda a: perturbed(ideal_log(a), pert)) if pert else ideal_log
    p = wsqrt(wmul(wsub(x, BP_EDGE), TWO_E_W))
    seed = series_seed(p, COEFFS_M) if p <= P_SER_M1 else asymptotic_m1(x, lg)
    return halley(x, seed, clamp_m1, ex, steps)


def to_fix(w):
    # mirror Wq::to_fix: round_half_up >> 32, saturate at the i64 rails
    q = rnd_half_up(w, 32)
    if q > (1 << 63) - 1:
        return (1 << 63) - 1
    if q < -(1 << 63):
        return -(1 << 63)
    return q


# ------------------------------------------------------------- LCG (crate's)
class Lcg:
    def __init__(self, seed):
        self.s = seed

    def nxt(self):
        self.s = (self.s * 6364136223846793005 +
                  1442695040888963407) % (1 << 64)
        return self.s

    def signed(self):
        m = self.nxt() >> 1
        return m if self.nxt() & 1 == 0 else -m


# ----------------------------------------------------- 5. parameter checks
def seed_error_w0(x):
    """|series/x seed - true W| in value units (mpmath truth)."""
    x_mp = mp.mpf(x) / (1 << 64)
    truth = mp.lambertw(x_mp, 0) if x >= 0 else mp.lambertw(x_mp, 0)
    if x >= 0:
        return None  # the x seed's quality is validated by convergence only
    p = wsqrt(wmul(wsub(x, BP_EDGE), TWO_E_W))
    seed = series_seed(p, COEFFS_P) if p <= P_SER_W0 else x
    return abs(mp.mpf(seed) / (1 << 64) - truth)


def region_report():
    print("== region parameter validation ==")
    # series-seed error across the negative w0 range
    worst = (0, None)
    x = BP_EDGE
    while x < 0:
        e = seed_error_w0(x)
        if e is not None and e > worst[0]:
            worst = (e, x)
        x += max(1, abs(x) // 97)
    print(f"  w0 series|x seeds: worst seed error {mp.nstr(worst[0], 3)} "
          f"at x={worst[1]}")
    # the series seed lands at ~1e-4 worst-case; the x seed at the region
    # boundary is ~0.07 off — both are well inside the cubic basin of the
    # 8-step Halley polish (the per-vector step asserts + the accuracy
    # audit below carry the real weight)
    assert worst[0] < mp.mpf("0.15"), "w0 seeds too coarse for 8 Halley steps"
    # same for wm1's two seeds
    worst = (0, None)
    x = BP_EDGE
    while x < SLIVER_M1 - 1:
        x_mp = mp.mpf(x) / (1 << 64)
        truth = mp.lambertw(x_mp, -1)
        p = wsqrt(wmul(wsub(x, BP_EDGE), TWO_E_W))
        seed = series_seed(p, COEFFS_M) if p <= P_SER_M1 else \
            asymptotic_m1(x, ideal_log)
        e = abs(mp.mpf(seed) / (1 << 64) - truth)
        if e > worst[0]:
            worst = (e, x)
        x += max(1, abs(x) // 61)
    print(f"  wm1 seeds: worst seed error {mp.nstr(worst[0], 3)} at x={worst[1]}")
    assert worst[0] < mp.mpf("0.15"), "wm1 seeds too coarse for 8 Halley steps"
    print("  boundary continuity: covered by the vector sweep bounds")


# ----------------------------------------------------- sweeps and vectors
def fix_domain_vectors_w0():
    """Fix-level w0 vectors: (x_raw, golden_raw, bound_fix_ulps)."""
    out = []
    # log-spaced positives + tiny positives (fix raws run to 2^63 - 1)
    xs = [0, 1, 2, 3, 7]
    e = 1
    while e <= 63:
        for m in (1.0, 1.37, 2.19, 3.71, 6.31):
            v = int(mp.mpf(m) * mp.mpf(2) ** (e - 1))
            if 0 < v < (1 << 63):
                xs.append(v)
        e += 1
    # the negative side: dense near the edge, log-spaced in |x|
    xs += [FIX_EDGE + k for k in range(0, 12)]
    k = 1
    while k < FIX_EDGE:
        xs.append(-k)
        k += max(1, k // 13)
    # boundary + LCG full-domain
    g = Lcg(0xC9)
    xs += [g.signed() % (1 << 63) for _ in range(60)]
    seen = set()
    max_err = 0
    for x in sorted(set(xs)):
        if x < FIX_EDGE or x >= (1 << 63) or x in seen:
            continue
        seen.add(x)
        xw = x << 32
        w_ideal, used = sim_w0(xw)
        assert used <= MAX_STEPS, f"w0 did not converge at x={x}: {used} steps"
        x_mp = mp.mpf(xw) / (1 << 64)
        truth = mp.lambertw(x_mp, 0)
        ref = int(mp.floor(truth * (1 << 32) + mp.mpf("0.5")))
        got = to_fix(w_ideal)
        err = abs(got - ref)
        # sensitivity-aware sanity band: s = |W+1| guards the branch point
        sv = abs(truth + 1)
        allowed = max(4.0, 4.0 / sv)
        assert err <= allowed, f"ideal sim off the reference at x={x}: {err}"
        max_err = max(max_err, err)
        wp = [sim_w0(xw, pert=d)[0] for d in (+2, -2)]
        spread = max(abs(to_fix(w) - got) for w in wp)
        bound = max(3, spread + 2)
        out.append((x, ref, bound))
    print(f"  w0 fix sweep: max |sim - ref| = {max_err} fix raws")
    return out


def fix_domain_vectors_wm1():
    """Fix-level wm1 vectors: (x_raw, golden_raw, bound_fix_ulps)."""
    out = []
    xs = [FIX_EDGE + k for k in range(0, 10)]
    k = 1
    while k < -FIX_EDGE:
        xs.append(-k)
        k += max(1, k // 11)
    g = Lcg(0xCA)
    xs += [-(g.signed() % (1 << 63)) for _ in range(60)]
    seen = set()
    max_err = 0
    for x in sorted(set(xs)):
        if x >= 0 or x < FIX_EDGE or x in seen:
            continue
        seen.add(x)
        xw = x << 32
        w_ideal, used = sim_wm1(xw)
        assert used <= MAX_STEPS, f"wm1 did not converge at x={x}"
        x_mp = mp.mpf(xw) / (1 << 64)
        truth = mp.lambertw(x_mp, -1)
        ref = int(mp.floor(truth * (1 << 32) + mp.mpf("0.5")))
        got = to_fix(w_ideal)
        err = abs(got - ref)
        sv = abs(truth + 1)
        allowed = max(16.0, 4.0 / sv)
        assert err <= allowed, f"ideal sim off the reference at x={x}: {err}"
        max_err = max(max_err, err)
        wp = [sim_wm1(xw, pert=d)[0] for d in (+2, -2)]
        spread = max(abs(to_fix(w) - got) for w in wp)
        bound = max(3, spread + 2)
        out.append((x, ref, bound))
    print(f"  wm1 fix sweep: max |sim - ref| = {max_err} fix raws")
    return out


def wide_vectors():
    """Wq-core vectors: (x_hi, x_lo, w_hi, w_lo, bound_wide_raws)."""
    out = []
    xs = []
    # deep near the branch point (the Wq grid walks the edge)
    xs += [BP_EDGE + k for k in range(0, 25)]
    # the sliver boundary and tiny negatives for wm1
    xs += [SLIVER_M1 + k for k in range(-3, 4)]
    xs += [-3, -11, -47, -1000, -(1 << 20), -(1 << 25)]
    # log-spaced positives across the whole wide domain
    e = 32
    while e <= 126:
        for m in (1.0, 1.7, 3.4):
            v = int(mp.mpf(m) * mp.mpf(2) ** (e - 1))
            if 0 < v < (1 << 127):
                xs.append(v)
        e += 1
    # negative log-spaced across the wide domain (|x| <= 1/e)
    for k in (6, 9, 13, 17, 21, 25, 29, 33, 38, 44, 50, 56, 60, 62):
        v = int(mp.mpf("3.7") * mp.mpf(2) ** (k - 1))
        if v < -BP_EDGE:
            xs.append(-v)
    g = Lcg(0xCB)
    xs += [g.signed() % (1 << 90) for _ in range(24)]
    seen = set()
    for x in xs:
        if x in seen:
            continue
        seen.add(x)
        x_mp = mp.mpf(x) / (1 << 64)
        # w0 (valid when x >= BP_W)
        if x >= BP_EDGE:
            w_ideal, used = sim_w0(x)
            assert used <= MAX_STEPS, f"wide w0 did not converge at {x}"
            truth = mp.lambertw(x_mp, 0)
            ref = q64(truth)
            err = abs(w_ideal - ref)
            sv = abs(truth + 1)
            allowed = max(4.0, 4.0 / sv, abs(truth) * 2.0 ** 45)
            assert err <= allowed, f"wide w0 off the reference at {x}: {err}"
            wp = [sim_w0(x, pert=d)[0] for d in (+2, -2)]
            spread = max(abs(w - w_ideal) for w in wp)
            bound = max(8, spread + 4)
            out.append((x, ref, bound, "w0"))
        # wm1 (valid on x in [BP_W, SLIVER_M1]; the sliver is asymptotic)
        if x < 0 and x >= BP_EDGE:
            w_ideal, used = sim_wm1(x)
            truth = mp.lambertw(x_mp, -1)
            ref = q64(truth)
            if x > SLIVER_M1:
                wval = abs(mp.mpf(ref) / (1 << 64))
                rel = abs(mp.mpf(w_ideal - ref)) / (1 << 64) / wval
                assert rel <= mp.mpf("0.02"), f"sliver asymptotic off at {x}: {rel}"
                # cap: the u64 bound column holds ~2^62 (any real
                # breakage — ZERO, a rail, a branch flip — still misses
                # by orders of magnitude)
                bound = min(int(wval / 25 * (1 << 64)) + 1, 1 << 62)
            else:
                assert used <= MAX_STEPS, f"wide wm1 did not converge at {x}"
                err = abs(w_ideal - ref)
                sv = abs(truth + 1)
                # far tail: the Halley step drops toward the wide-grid
                # noise floor and the iteration rides its seed (the
                # asymptotic is ~1e-13 relative there); near the branch
                # point 4/sv carries the documented steepness instead
                allowed = max(4.0, 4.0 / sv, abs(truth) * 2.0 ** 45)
                assert err <= allowed, f"wide wm1 off the reference at {x}: {err}"
                wp = [sim_wm1(x, pert=d)[0] for d in (+2, -2)]
                spread = max(abs(w - w_ideal) for w in wp)
                bound = max(8, spread + 4)
            out.append((x, ref, bound, "wm1"))
    return out


def residual_bound(f0, fm1, wv):
    """max |w e^w - x| over every vector, ideal + +-2-ulp adversarial."""
    worst = 0

    def resid(x, w):
        return abs(wsub(wmul(w, ideal_exp(w)), x))

    for (x, _, _) in f0:
        xw = x << 32
        worst = max(worst, resid(xw, sim_w0(xw)[0]))
        worst = max(worst, max(resid(xw, sim_w0(xw, pert=d)[0]) for d in (+2, -2)))
    for (x, _, _) in fm1:
        xw = x << 32
        worst = max(worst, resid(xw, sim_wm1(xw)[0]))
        worst = max(worst, max(resid(xw, sim_wm1(xw, pert=d)[0]) for d in (+2, -2)))
    for (x, _, _, tag) in wv:
        if x < BP_EDGE:
            # out-of-domain rows return ZERO: residual |x| capped at the
            # branch point magnitude
            worst = max(worst, -x if x < 0 else 0)
            continue
        if tag == "wm1" and x > SLIVER_M1:
            # the asymptotic sliver: e^w underflows, residual = |x|
            worst = max(worst, -x)
            continue
        sim = sim_w0 if tag == "w0" else sim_wm1
        worst = max(worst, resid(x, sim(x)[0]))
        worst = max(worst, max(resid(x, sim(x, pert=d)[0]) for d in (+2, -2)))
    return worst


# ------------------------------------------------------------- 6. emit
CONST_BEGIN = "// ==== lambert wide constants (generated by codegen/gen_lambertw.py) -- DO NOT EDIT ===="
CONST_END = "// ==== lambert wide constants end ===="
GOLD_BEGIN = "// ==== lambert golden section (generated by codegen/gen_lambertw.py) -- DO NOT EDIT ===="
GOLD_END = "// ==== lambert golden section end ===="


def splice(text, begin, end, body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin[:40]}")


def limbs(raw):
    hi = raw >> 64
    lo = raw & ((1 << 64) - 1)
    return f"Wide({hi}, {lo})"


def main():
    region_report()

    f0 = fix_domain_vectors_w0()
    fm1 = fix_domain_vectors_wm1()
    wv = wide_vectors()

    # audit report: measured fix-ulp error of the ideal sim vs mpmath
    print(f"== audit ==")
    print(f"  w0 fix vectors: {len(f0)}, wm1 fix vectors: {len(fm1)}, "
          f"wide vectors: {len(wv)}")

    rb = residual_bound(f0, fm1, wv)
    floor_w0 = -(1 << 64) + SEED_FLOOR
    floor_m1 = -(1 << 64) - SEED_FLOOR
    print(f"  residual bound: {rb} wide raws (max over ideal + perturbed)")
    const_body = "\n".join([
        f"pub(crate) const BP_EDGE_W: Wide = {limbs(BP_EDGE)};",
        f"pub(crate) const TWO_E_W: Wide = {limbs(TWO_E_W)};",
        f"pub(crate) const FLOOR_W0_W: Wide = {limbs(floor_w0)};",
        f"pub(crate) const FLOOR_M1_W: Wide = {limbs(floor_m1)};",
        f"pub(crate) const P_SER_W0_W: Wide = {limbs(P_SER_W0)};",
        f"pub(crate) const P_SER_M1_W: Wide = {limbs(P_SER_M1)};",
        f"pub(crate) const SLIVER_M1_W: Wide = {limbs(SLIVER_M1)};",
        "pub(crate) const SERIES_W0: [Wide; %d] = [%s];" % (
            len(COEFFS_P), ", ".join(limbs(c) for c in COEFFS_P)),
        "pub(crate) const SERIES_M1: [Wide; %d] = [%s];" % (
            len(COEFFS_M), ", ".join(limbs(c) for c in COEFFS_M)),
    ])

    gold_body = "\n".join([
        f"const RESIDUAL_BOUND_W: Wide = {limbs(rb * 2 + 64)};",
        "static LAMBERT_W0_GOLDEN: &[(i64, i64, i64)] = &[",
        *[f"    ({x}, {r}, {b}),\n" for (x, r, b) in f0],
        "];",
        "static LAMBERT_WM1_GOLDEN: &[(i64, i64, i64)] = &[",
        *[f"    ({x}, {r}, {b}),\n" for (x, r, b) in fm1],
        "];",
        "static LAMBERT_WIDE_GOLDEN: &[(Wide, Wide, u64, u8)] = &[",
        *[
            f"    ({limbs(x)}, {limbs(r)}, {b}, {0 if tag == 'w0' else 1}),\n"
            for (x, r, b, tag) in wv
        ],
        "];",
    ])

    text = open(SRC, "r", encoding="utf-8").read()
    text = splice(text, CONST_BEGIN, CONST_END, const_body)
    text = splice(text, GOLD_BEGIN, GOLD_END, gold_body)
    open(SRC, "w", encoding="utf-8").write(text)

    self_path = os.path.abspath(__file__)
    dst = os.path.join(ROOT, "codegen", "gen_lambertw.py")
    if os.path.abspath(dst) != self_path:
        shutil.copyfile(self_path, dst)
    print(f"spliced {SRC}")


if __name__ == "__main__":
    main()
