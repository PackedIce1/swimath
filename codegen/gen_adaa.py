#!/usr/bin/env python3
"""
swmath ADAA generator: constants and golden vectors for the
antiderivative anti-aliasing integrals (src/adaa.rs).

The argument computations of every shipped composition are pure
mul/add/sub/div on raws that Python mirrors op-for-op (same operand
order, house half-up rules, saturation); the final exp/log/sin/cos/
atan/tanh steps are house-audited functions (<= 1-2 ulps, not
mirrorable in Python), so every golden is a 60-digit mpmath truth AT
THE MIRRORED ARGUMENTS (or the exact closed-form divided difference
at the mirrored grid points), tested within the measured audited
floor plus slack.

This script
  1. recomputes the grid ln 2 at 60 digits and re-splices it into
     src/adaa.rs between the markers (idempotent),
  2. recomputes every expectation through the mirrored integer
     simulator with 60-digit truth at the mirrored arguments,
  3. self-checks the documentation anchors against the spec,
  4. splices the golden tables into the `adaa_tests` module of
     src/adaa.rs between BEGIN/END markers (idempotent).

Floors measured by scripts/verify_m30.py (the tolerances below carry
them plus slack): ln_cosh 1.0 raw, atan_antideriv 3.0 raws (|x|<=4),
adaa1_sin 8, adaa1_tanh 11, adaa1_atan 18, adaa2 equal 39, adaa2
unequal 135 raws (spacings >= 2^-6).

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_adaa.py
"""
import math
import os
import random

FMAX = (1 << 63) - 1
FMIN = -(1 << 63)
Q = 1 << 32
ONE = Q
TWO = 2 * Q
HALF = 1 << 31
GUARD1_RAW = 1 << 12
GUARD2_RAW = 1 << 20

try:
    from mpmath import mp, mpf, exp as mexp, log as mlog, sin as msin, cos as mcos, atan as matan, cosh as mcosh
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rng = random.Random(0x300)

# ---------------- exact op simulators (house semantics, mirrored) ----------------

def sat(r):
    return max(FMIN, min(FMAX, r))

def fmul(a, b):
    return sat((a * b + (1 << 31)) >> 32)

def fadd(a, b): return sat(a + b)
def fsub(a, b): return sat(a - b)

def fdiv(a, b):
    if b == 0:
        return FMAX if a > 0 else (FMIN if a < 0 else 0)
    n, d = abs(a), abs(b)
    neg = (a < 0) != (b < 0)
    if (n >> 32) >= d:
        return sat(-(1 << 63)) if neg else sat(1 << 63)
    q, rem = divmod(n << 32, d)
    bump = (rem * 2 >= d) if not neg else (rem * 2 > d)
    return sat((-(q + bump)) if neg else (q + bump))

def truth_sin(t_raw):
    return sat(int(mp.floor(msin(mpf(t_raw) / Q) * Q + mpf("0.5"))))

def truth_cos(t_raw):
    return sat(int(mp.floor(mcos(mpf(t_raw) / Q) * Q + mpf("0.5"))))

def truth_exp(t_raw):
    return sat(int(mp.floor(mexp(mpf(t_raw) / Q) * Q + mpf("0.5"))))

def truth_log(t_raw):
    return sat(int(mp.floor(mlog(mpf(t_raw) / Q) * Q + mpf("0.5"))))

def truth_atan(t_raw):
    return sat(int(mp.floor(matan(mpf(t_raw) / Q) * Q + mpf("0.5"))))

def truth_tanh(t_raw):
    v = mpf(t_raw) / Q
    return sat(int(mp.floor((1 - mexp(-2 * v)) / (1 + mexp(-2 * v)) * Q + mpf("0.5"))))

def sinc_ratio(t_raw):
    if t_raw == 0:
        return ONE
    return fdiv(truth_sin(t_raw), t_raw)

LN2_GRID = int(mp.floor(mlog(2) * Q + mpf("0.5"))) if HAVE_MP else 2977044472

# ---------------- mirrored compositions (the planned Rust, op for op) ----------------

def sim_ln_cosh(x):
    ax = abs(x)
    e = truth_exp(-fmul(TWO, ax))
    return fsub(fadd(ax, truth_log(fadd(ONE, e))), LN2_GRID)

def sim_atan_F(x):
    ax = abs(x)
    xat = fmul(x, truth_atan(x))
    t = fmul(ax, ax)
    if ax >= ONE:
        ln_term = fadd(fmul(TWO, truth_log(ax)), truth_log(fadd(ONE, fdiv(ONE, t))))
    else:
        ln_term = truth_log(fadd(ONE, t))
    return fsub(xat, fmul(ln_term, HALF))

def sim_adaa1_sin(x1, x0):
    dx = fsub(x1, x0)
    ratio = sinc_ratio(fmul(dx, HALF))
    xm = fmul(fadd(x1, x0), HALF)
    return fmul(truth_sin(xm), ratio)

def sim_adaa1_tanh(x1, x0):
    dx = fsub(x1, x0)
    if abs(dx) < GUARD1_RAW:
        return truth_tanh(x1)
    return fdiv(fsub(sim_ln_cosh(x1), sim_ln_cosh(x0)), dx)

def sim_adaa1_atan(x1, x0):
    dx = fsub(x1, x0)
    if abs(dx) < GUARD1_RAW:
        return truth_atan(x1)
    return fdiv(fsub(sim_atan_F(x1), sim_atan_F(x0)), dx)

def sim_adaa2_sin(x2, x1, x0):
    h1 = fsub(x1, x0)
    h2 = fsub(x2, x1)
    if abs(h1) < GUARD2_RAW and abs(h2) < GUARD2_RAW:
        return truth_sin(x2)
    if abs(h2) < GUARD2_RAW:
        return sim_adaa1_sin(x1, x0)
    if abs(h1) < GUARD2_RAW:
        return sim_adaa1_sin(x2, x1)
    xm = fmul(fadd(x2, x0), HALF)
    if h1 == h2:
        k = sinc_ratio(fmul(h1, HALF))
        return fmul(fmul(truth_sin(xm), k), k)
    t1, t2 = fmul(h1, HALF), fmul(h2, HALF)
    k1, k2 = sinc_ratio(t1), sinc_ratio(t2)
    b_im = fadd(fmul(truth_sin(t1), k2), fmul(truth_sin(t2), k1))
    b_re = fsub(fmul(truth_cos(t1), k2), fmul(truth_cos(t2), k1))
    num = fsub(fmul(truth_sin(xm), b_im), fmul(truth_cos(xm), b_re))
    return fdiv(fmul(num, TWO), fadd(h1, h2))

# ---------------- 60-digit truths ----------------

def truth_ln_cosh(x):
    return sat(int(mp.floor(mlog(mcosh(mpf(x) / Q)) * Q + mpf("0.5"))))

def truth_atan_F(x):
    v = mpf(x) / Q
    return sat(int(mp.floor((v * matan(v) - mlog(1 + v * v) / 2) * Q + mpf("0.5"))))

def truth_adaa1_sin(x1, x0):
    if x1 == x0:
        return truth_sin(x1)  # the degenerate segment IS the waveshaper
    a, b = mpf(x0) / Q, mpf(x1) / Q
    return sat(int(mp.floor((mcos(a) - mcos(b)) / (b - a) * Q + mpf("0.5"))))

def truth_adaa1_tanh(x1, x0):
    if x1 == x0:
        return truth_tanh(x1)
    a, b = mpf(x0) / Q, mpf(x1) / Q
    return sat(int(mp.floor((mlog(mcosh(b)) - mlog(mcosh(a))) / (b - a) * Q + mpf("0.5"))))

def truth_adaa1_atan(x1, x0):
    if x1 == x0:
        return truth_atan(x1)
    def F(v):
        return v * matan(v) - mlog(1 + v * v) / 2
    a, b = mpf(x0) / Q, mpf(x1) / Q
    return sat(int(mp.floor((F(b) - F(a)) / (b - a) * Q + mpf("0.5"))))

def truth_adaa2(x2, x1, x0):
    # mirror the cascade branches in raw space: degenerate vectors'
    # truth is the branch the Rust takes (first-order truth at the
    # healthy segment, or the waveshaper when both collapse)
    h1, h2 = x1 - x0, x2 - x1
    if abs(h1) < GUARD2_RAW and abs(h2) < GUARD2_RAW:
        return truth_sin(x2)
    if abs(h2) < GUARD2_RAW:
        return truth_adaa1_sin(x1, x0)
    if abs(h1) < GUARD2_RAW:
        return truth_adaa1_sin(x2, x1)
    a, b, c = mpf(x0) / Q, mpf(x1) / Q, mpf(x2) / Q
    dd2 = (-msin(a) / ((a - b) * (a - c)) - msin(b) / ((b - a) * (b - c))
           - msin(c) / ((c - a) * (c - b)))
    return sat(int(mp.floor(2 * dd2 * Q + mpf("0.5"))))

# ---------------- documentation anchors ----------------

def self_check():
    assert LN2_GRID == 2977044472, "grid ln2 drift"
    assert sim_ln_cosh(0) <= 2 and sim_ln_cosh(0) >= -2, "ln_cosh(0)"
    assert sim_ln_cosh(int(1.7 * Q)) == sim_ln_cosh(-int(1.7 * Q)), "ln_cosh even"
    assert sim_ln_cosh(FMAX) == sim_ln_cosh(FMIN), "ln_cosh rails agree"
    assert sim_atan_F(0) == 0, "F_atan(0) == 0"
    assert sim_atan_F(int(2.5 * Q)) == sim_atan_F(-int(2.5 * Q)), "F_atan even"
    assert sim_adaa1_tanh(int(1.1 * Q), -int(1.1 * Q)) == 0, "tanh symmetric zero"
    assert sim_adaa1_atan(int(1.1 * Q), -int(1.1 * Q)) == 0, "atan symmetric zero"
    assert sim_adaa1_sin(int(1.1 * Q), -int(1.1 * Q)) == 0, "sin symmetric zero"
    x = int(0.42 * Q)
    assert sim_adaa1_sin(x, x) == truth_sin(x), "adaa1_sin(x, x) == sin(x)"
    assert sim_adaa1_tanh(x, x) == truth_tanh(x), "adaa1_tanh(x, x) == tanh(x)"
    assert sim_adaa1_atan(x, x) == truth_atan(x), "adaa1_atan(x, x) == atan(x)"
    assert sim_adaa2_sin(x, x, x) == truth_sin(x), "adaa2_sin(x, x, x) == sin(x)"
    a = int(0.8 * Q)
    assert sim_adaa1_tanh(a, a - (GUARD1_RAW - 1)) == truth_tanh(a), "guard below"
    assert sim_adaa1_tanh(a, a - GUARD1_RAW) != truth_tanh(a), "guard above"
    healthy = int(0.25 * Q)
    b = int(1.0 * Q)
    assert sim_adaa2_sin(b, b - healthy, b - healthy - (GUARD2_RAW - 1)) == \
        sim_adaa1_sin(b, b - healthy), "cascade h2"
    assert sim_adaa2_sin(b + healthy + (GUARD2_RAW - 1), b + healthy, b) == \
        sim_adaa1_sin(b + healthy, b), "cascade h1"
    # the atan rail: past |x| ~ 1.37e9 the true x*atan(x) exceeds the
    # grid, the mul saturates, and F lands at FMAX minus the log term
    assert sim_atan_F(1 << 62) > (1 << 62), "F_atan representable at 2^30"
    assert sim_atan_F(6 * 10 ** 18) >= FMAX - (1 << 40), "F_atan saturates past 1.4e9"
    print("anchors OK (16)")

# ---------------- vector families ----------------

def val(v):
    return int(mp.floor(mpf(v) * Q + mpf("0.5")))

def families():
    fa = {}
    xs = [val(rng.uniform(-4, 4)) for _ in range(200)]
    fa["lncosh"] = xs + [0, ONE, -ONE, 44 * ONE, -(44 * ONE), 1 << 40, -(1 << 40), 1 << 62, -(1 << 62), FMAX, FMIN]
    # NOTE: no saturation-region vectors here — past |x| ~ 1.37e9 the
    # true F exceeds the grid, the composition lands at FMAX minus the
    # log term, and a clamped-truth comparison would only measure the
    # clamp distance. The rail behavior is pinned in the hand tests.
    fa["atanF"] = [val(rng.uniform(-4, 4)) for _ in range(200)] + [0, ONE, -ONE, val(4), -val(4), val(8), -val(8)]
    pairs = []
    for _ in range(150):
        x0 = rng.uniform(-4, 4)
        h = mpf(rng.uniform(0.0625, 2.0))
        pairs.append((val(x0 + float(h)), val(x0)))
    # corners live in the QUOTIENT region (h above the guard); the
    # fallback/degenerate behavior is pinned exactly by the hand tests
    # (equality with the waveshaper), not by truth goldens
    corners = []
    for x0 in [0.5, -1.2, 2.9]:
        xi = val(x0)
        corners += [(xi, xi - 5000), (xi, xi + 5000), (xi, xi - (ONE >> 2))]
    corners += [(val(2), -val(2)), (FMAX // 2, -(FMAX // 2))]
    fa["adaa1"] = pairs + corners
    gt = []
    for _ in range(120):
        x0 = rng.uniform(-4, 4)
        h = mpf(rng.uniform(0.0625, 2.0))
        gt.append((val(x0 + float(h)), val(x0)))
    # (the sub-guard fallback vectors live in the hand tests: their
    # truth carries the O(h) fallback bias the equality asserts pin
    # exactly, and the guard boundary is documented noise territory)
    gt += [(val(1.1), -val(1.1)), (val(0.2), -val(0.2))]
    fa["adaa1g"] = gt
    eq = []
    for _ in range(100):
        x0 = rng.uniform(-4, 4)
        h = mpf(rng.uniform(0.015625, 2.0))
        x1 = x0 + float(h)
        eq.append((val(x1 + float(h)), val(x1), val(x0)))
    eq.append((val(0.9), val(0.4), -val(0.1)))  # equal spacing through zero
    fa["adaa2eq"] = eq
    un = []
    for _ in range(100):
        x0 = rng.uniform(-4, 4)
        h1 = mpf(rng.uniform(0.015625, 2.0))
        h2 = mpf(rng.uniform(0.015625, 2.0))
        x1 = x0 + float(h1)
        un.append((val(x1 + float(h2)), val(x1), val(x0)))
    fa["adaa2un"] = un
    ca = []
    for x0 in [0.7, -0.4, 1.9]:
        xi = val(x0)
        hh = val(0.3)
        ca += [(xi + hh, xi, xi - (GUARD2_RAW - 1)),      # h2 degenerate
               (xi + (GUARD2_RAW - 1) + hh, xi + (GUARD2_RAW - 1), xi)]  # h1 degenerate
    ca += [(val(1.0), val(1.0), val(1.0)),               # both degenerate
           (val(0.5), val(0.5), val(0.5) - 1)]           # h2 degenerate, h1 sub-raw... h1=1 raw? no: h1=0
    fa["adaa2ca"] = ca
    return fa

# ---------------- splicing ----------------

C_BEGIN = "// ==== adaa constants section (generated by codegen/gen_adaa.py) -- DO NOT EDIT ===="
C_END = "// ==== adaa constants section end ===="
G_BEGIN = "// ==== adaa golden section (generated by codegen/gen_adaa.py) -- DO NOT EDIT ===="
G_END = "// ==== adaa golden section end ===="

def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def main():
    self_check()

    if HAVE_MP:
        # audit the mirrored simulators against 60-digit truth
        def worst(sim, truth, vecs):
            w = 0
            for v in vecs:
                w = max(w, abs(sim(*v) - truth(*v)))
            return w
        fa = families()
        w_lc = max(abs(sim_ln_cosh(x) - truth_ln_cosh(x)) for x in fa["lncosh"])
        w_af = max(abs(sim_atan_F(x) - truth_atan_F(x)) for x in fa["atanF"])
        w_s1 = worst(sim_adaa1_sin, truth_adaa1_sin, fa["adaa1"])
        w_t1 = worst(sim_adaa1_tanh, truth_adaa1_tanh, fa["adaa1g"])
        w_a1 = worst(sim_adaa1_atan, truth_adaa1_atan, fa["adaa1g"])
        w_2e = worst(sim_adaa2_sin, truth_adaa2, [v for v in fa["adaa2eq"]])
        w_2u = worst(sim_adaa2_sin, truth_adaa2, fa["adaa2un"])
        print(f"mpmath-60 audit: ln_cosh {w_lc}, atan_F {w_af}, adaa1 sin {w_s1} "
              f"tanh {w_t1} atan {w_a1}, adaa2 eq {w_2e} un {w_2u} raws")
        assert w_lc <= 4 and w_af <= 6, "antiderivative floor drift"
        assert w_s1 <= 12 and w_t1 <= 16 and w_a1 <= 24, "adaa1 floor drift"
        assert w_2e <= 48 and w_2u <= 160, "adaa2 floor drift"
        # cascade vectors: the output is first-order quality
        w_ca = max(abs(sim_adaa2_sin(*v) - truth_adaa2(*v)) for v in fa["adaa2ca"])
        print(f"   cascade vs 2*DD2 truth: worst {w_ca} raws (the cascade's own "
              f"documented discontinuity at the guard)")
    else:
        print("mpmath missing: audit SKIPPED (not fatal for the exact structure)")
        fa = families()

    lines = []
    lines.append("    static LN_COSH_GOLDEN: &[(i64, i64)] = &[")
    for x in fa["lncosh"]:
        lines.append(f"        ({x}, {truth_ln_cosh(x)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ATAN_F_GOLDEN: &[(i64, i64)] = &[")
    for x in fa["atanF"]:
        lines.append(f"        ({x}, {truth_atan_F(x)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA1_SIN_GOLDEN: &[(i64, i64, i64)] = &[")
    for (x1, x0) in fa["adaa1"]:
        lines.append(f"        ({x1}, {x0}, {truth_adaa1_sin(x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA1_TANH_GOLDEN: &[(i64, i64, i64)] = &[")
    for (x1, x0) in fa["adaa1g"]:
        lines.append(f"        ({x1}, {x0}, {truth_adaa1_tanh(x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA1_ATAN_GOLDEN: &[(i64, i64, i64)] = &[")
    for (x1, x0) in fa["adaa1g"]:
        lines.append(f"        ({x1}, {x0}, {truth_adaa1_atan(x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA2_EQ_GOLDEN: &[(i64, i64, i64, i64)] = &[")
    for (x2, x1, x0) in fa["adaa2eq"]:
        lines.append(f"        ({x2}, {x1}, {x0}, {truth_adaa2(x2, x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA2_UNEQ_GOLDEN: &[(i64, i64, i64, i64)] = &[")
    for (x2, x1, x0) in fa["adaa2un"]:
        lines.append(f"        ({x2}, {x1}, {x0}, {truth_adaa2(x2, x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static ADAA2_CASCADE_GOLDEN: &[(i64, i64, i64, i64)] = &[")
    for (x2, x1, x0) in fa["adaa2ca"]:
        lines.append(f"        ({x2}, {x1}, {x0}, {truth_adaa2(x2, x1, x0)}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_ln_cosh() {")
    lines.append("        for &(x, w) in LN_COSH_GOLDEN {")
    lines.append("            let v = ln_cosh(Fix::from_raw(x));")
    lines.append("            assert!((v.raw() - w).abs() <= 4, \"ln_cosh {:?}: got {}, want {w}\", (x, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_atan_antideriv() {")
    lines.append("        for &(x, w) in ATAN_F_GOLDEN {")
    lines.append("            let v = atan_antideriv(Fix::from_raw(x));")
    lines.append("            assert!((v.raw() - w).abs() <= 6, \"atan_F {:?}: got {}, want {w}\", (x, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_adaa1() {")
    lines.append("        for &(x1, x0, w) in ADAA1_SIN_GOLDEN {")
    lines.append("            let v = adaa1_sin(Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 12, \"adaa1_sin {:?}: got {}, want {w}\", (x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("        for &(x1, x0, w) in ADAA1_TANH_GOLDEN {")
    lines.append("            let v = adaa1_tanh(Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 16, \"adaa1_tanh {:?}: got {}, want {w}\", (x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("        for &(x1, x0, w) in ADAA1_ATAN_GOLDEN {")
    lines.append("            let v = adaa1_atan(Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 24, \"adaa1_atan {:?}: got {}, want {w}\", (x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_adaa2() {")
    lines.append("        // the cascade vectors' tolerance covers the documented guard")
    lines.append("        // discontinuity (first-order quality at the healthy segment)")
    lines.append("        for &(x2, x1, x0, w) in ADAA2_EQ_GOLDEN {")
    lines.append("            let v = adaa2_sin(Fix::from_raw(x2), Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 48, \"adaa2 eq {:?}: got {}, want {w}\", (x2, x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("        for &(x2, x1, x0, w) in ADAA2_UNEQ_GOLDEN {")
    lines.append("            let v = adaa2_sin(Fix::from_raw(x2), Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 160, \"adaa2 un {:?}: got {}, want {w}\", (x2, x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("        for &(x2, x1, x0, w) in ADAA2_CASCADE_GOLDEN {")
    lines.append("            let v = adaa2_sin(Fix::from_raw(x2), Fix::from_raw(x1), Fix::from_raw(x0));")
    lines.append("            assert!((v.raw() - w).abs() <= 200, \"adaa2 cascade {:?}: got {}, want {w}\", (x2, x1, x0, v.raw()), v.raw());")
    lines.append("        }")
    lines.append("    }")
    body = "\n".join(lines)

    path = os.path.join(OUT, "src", "adaa.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    c_lines = [f"/// The grid `ln 2` (round-half-up at 60 digits) for `ln_cosh`; note",
               f"/// `consts::LN2_0` is the truncated first limb of the exp/log",
               f"/// pipeline's multi-limb constant — a different role.",
               f"const LN2_FIX: Fix = Fix::from_raw({LN2_GRID});"]
    text = splice(text, C_BEGIN, C_END, "\n".join(c_lines))
    text = splice(text, G_BEGIN, G_END, body)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"vectors: lncosh {len(fa['lncosh'])}, atanF {len(fa['atanF'])}, "
          f"adaa1 {len(fa['adaa1'])}, adaa1g {len(fa['adaa1g'])}, "
          f"adaa2eq {len(fa['adaa2eq'])}, adaa2un {len(fa['adaa2un'])}, "
          f"adaa2ca {len(fa['adaa2ca'])}")
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
