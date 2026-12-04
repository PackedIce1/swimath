#!/usr/bin/env python3
"""
swmath panning-law generator: constants and golden vectors for the
Q31.32 equal-power panning laws (src/pan.rs).

pan_sqrt and pan_linear are EXACT integer specs — every op is a house
mul/add/sub/sqrt on raws that Python's arbitrary-precision integers
mirror op-for-op (same operand order, same round-half-up shifts, same
rail folds) — so their goldens are bit-exact. pan_sine's final step is
the house trig (audited <= 1 ulp, not mirrorable in Python), so its
goldens are 60-digit mpmath truths AT THE MIRRORED GRID ANGLE, tested
within 3 raws.

This script
  1. recomputes the constants (grid pi/4, 1/sqrt(2)) at 60 digits and
     re-splices them into src/pan.rs between the markers (idempotent),
  2. recomputes every emitted pan_sqrt / pan_linear expectation from
     the exact integer spec (bit-exact goldens),
  3. emits mpmath-60 truth vectors for pan_sine (the grid angle is
     mirrored exactly; only the trig step is truth-tested),
  4. self-checks the documentation anchors against the spec,
  5. splices the golden tables into the `pan_tests` module of
     src/pan.rs between BEGIN/END markers (idempotent).

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_pan.py
"""
import math
import os
import random

FMAX = (1 << 63) - 1
FMIN = -(1 << 63)
Q = 1 << 32
HALF = 1 << 31

try:
    from mpmath import mp, mpf, sqrt as msqrt, sin as msin, cos as mcos, pi as mpi, log10
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rng = random.Random(0x2929)

# ---------------- exact op simulators (the planned Rust semantics) ----------------

def fmul(a, b):
    r = (a * b + (1 << 31)) >> 32
    return max(FMIN, min(FMAX, r))

def fadd(a, b): return max(FMIN, min(FMAX, a + b))
def fsub(a, b): return max(FMIN, min(FMAX, a - b))

def fsqrt(a):
    if a <= 0:
        return 0
    n = a << 32
    f = math.isqrt(n)
    return min(FMAX, f + (1 if (n - f * f) > f else 0))

def rail(p):
    return max(-Q, min(Q, p))

# ---------------- constants (mpmath-60) ----------------

QP_RAW = int(mp.floor(mpi / 4 * Q + mpf("0.5"))) if HAVE_MP else 3373259426
INV_SQRT2_RAW = int(mp.floor(msqrt(mpf("0.5")) * Q + mpf("0.5"))) if HAVE_MP else 3037000500

def pan_sqrt_sim(p):
    p = rail(p)
    # L = sqrt(1-p) * (1/sqrt(2)), R = sqrt(1+p) * (1/sqrt(2)) — pinned
    # order: the radical first, then the mul (the 1/sqrt(2) OUTSIDE the
    # radical: the naive sqrt((1-p)/2) form amplifies the mul's half-raw
    # input rounding by 1/(2 sqrt t) near the hard pans)
    return (fmul(fsqrt(fsub(Q, p)), INV_SQRT2_RAW),
            fmul(fsqrt(fadd(Q, p)), INV_SQRT2_RAW))

def pan_linear_sim(p):
    p = rail(p)
    return (fmul(HALF, fsub(Q, p)), fmul(HALF, fadd(Q, p)))

def pan_sine_angle_sim(p):
    """The mirrored grid angle the Rust passes to cos/sin."""
    return fmul(QP_RAW, fadd(Q, rail(p)))

def rhu_mp(x):
    f = mp.floor(x)
    return int(f) + (1 if x - f >= mpf("0.5") else 0)

def pan_sine_truth(p):
    """Truth raws: the house trig is <= 1 ulp of the true cos/sin AT THE
    MIRRORED GRID ANGLE (the angle itself is mirrored exactly)."""
    theta = mpf(pan_sine_angle_sim(p)) / Q
    l = max(FMIN, min(FMAX, rhu_mp(mcos(theta) * Q)))
    r = max(FMIN, min(FMAX, rhu_mp(msin(theta) * Q)))
    return l, r

# ---------------- documentation anchors ----------------

def self_check():
    assert QP_RAW == 3373259426, "grid pi/4 drift"
    assert INV_SQRT2_RAW == 3037000500, "1/sqrt(2) drift"
    assert pan_sqrt_sim(0) == (INV_SQRT2_RAW, INV_SQRT2_RAW), "sqrt center"
    assert pan_sqrt_sim(Q)[0] == 0, "sqrt hard-right L"
    assert abs(pan_sqrt_sim(Q)[1] - Q) <= 2, "sqrt hard-right R"
    assert abs(pan_sqrt_sim(-Q)[0] - Q) <= 2, "sqrt hard-left L"
    assert pan_sqrt_sim(-Q)[1] == 0, "sqrt hard-left R"
    assert pan_sqrt_sim(Q - 1)[0] == fmul(fsqrt(1), INV_SQRT2_RAW), "sqrt at Q-1"
    assert pan_linear_sim(-Q) == (Q, 0), "linear hard left"
    assert pan_linear_sim(Q) == (0, Q), "linear hard right"
    assert pan_linear_sim(0) == (HALF, HALF), "linear center"
    l, r = pan_sine_truth(-Q)
    assert (l, r) == (Q, 0), "sine hard left (theta = 0)"
    l, r = pan_sine_truth(Q)
    assert abs(l) <= 2 and abs(r - Q) <= 2, "sine hard right (grid pi/2)"
    db_sine = float(20 * log10(msqrt(mpf("0.5"))))
    db_lin = float(20 * log10(mpf("0.5")))
    assert abs(db_sine + 3.0103) < 0.001 and abs(db_lin + 6.0206) < 0.001, "dB facts"
    print("anchors OK (14)")

# ---------------- vector families ----------------

def p_vectors():
    corners = [0, Q, -Q, 1, -1, Q - 1, -(Q - 1), Q // 2, -(Q // 2),
               Q // 2 + 1, 987654321, -987654321, 1 << 31, -(1 << 31),
               Q + 5, -(Q + 5), (1 << 62), -(1 << 62), FMAX, FMIN]
    v = list(corners)
    for _ in range(200):
        v.append(rng.randint(-Q, Q))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

# ---------------- splicing ----------------

C_BEGIN = "// ==== pan constants section (generated by codegen/gen_pan.py) -- DO NOT EDIT ===="
C_END = "// ==== pan constants section end ===="
G_BEGIN = "// ==== pan golden section (generated by codegen/gen_pan.py) -- DO NOT EDIT ===="
G_END = "// ==== pan golden section end ===="

def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def main():
    self_check()

    if HAVE_MP:
        # audit the exact specs against 60-digit truth
        worst_sq = 0.0
        worst_ln = 0.0
        for p in p_vectors():
            pr = mpf(rail(p)) / Q
            l, r = pan_sqrt_sim(p)
            worst_sq = max(worst_sq, float(abs(mpf(l) / Q - msqrt((1 - pr) / 2)) * Q),
                           float(abs(mpf(r) / Q - msqrt((1 + pr) / 2)) * Q))
            l, r = pan_linear_sim(p)
            worst_ln = max(worst_ln, float(abs(mpf(l) / Q - (1 - pr) / 2) * Q),
                           float(abs(mpf(r) / Q - (1 + pr) / 2) * Q))
        assert worst_sq <= 2, f"sqrt law off the audited floor: {worst_sq}"
        assert worst_ln <= 1, f"linear law off the audited floor: {worst_ln}"
        print(f"mpmath-60 audit: sqrt worst {worst_sq:.2f} raws, linear worst {worst_ln:.2f} raws")
    else:
        print("mpmath missing: audit SKIPPED (not fatal for the exact goldens)")

    pv = p_vectors()

    lines = []
    lines.append("    static PAN_SQRT_GOLDEN: &[(i64, i64, i64)] = &[")
    for p in pv:
        l, r = pan_sqrt_sim(p)
        lines.append(f"        ({p}, {l}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static PAN_LINEAR_GOLDEN: &[(i64, i64, i64)] = &[")
    for p in pv:
        l, r = pan_linear_sim(p)
        lines.append(f"        ({p}, {l}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static PAN_SINE_GOLDEN: &[(i64, i64, i64)] = &[")
    for p in pv:
        l, r = pan_sine_truth(p)
        lines.append(f"        ({p}, {l}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_pan_sqrt() {")
    lines.append("        for &(p, wl, wr) in PAN_SQRT_GOLDEN {")
    lines.append("            let (l, r) = pan_sqrt(Fix::from_raw(p));")
    lines.append("            assert_eq!(l.raw(), wl, \"sqrt L {:?}\", (p, l.raw()));")
    lines.append("            assert_eq!(r.raw(), wr, \"sqrt R {:?}\", (p, r.raw()));")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_pan_linear() {")
    lines.append("        for &(p, wl, wr) in PAN_LINEAR_GOLDEN {")
    lines.append("            let (l, r) = pan_linear(Fix::from_raw(p));")
    lines.append("            assert_eq!(l.raw(), wl, \"linear L {:?}\", (p, l.raw()));")
    lines.append("            assert_eq!(r.raw(), wr, \"linear R {:?}\", (p, r.raw()));")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_pan_sine() {")
    lines.append("        // the grid angle is mirrored exactly; the house trig is")
    lines.append("        // audited <= 1 ulp, so the 60-digit truth at that angle")
    lines.append("        // pins the output within 3 raws (truth rounding + ulp)")
    lines.append("        for &(p, wl, wr) in PAN_SINE_GOLDEN {")
    lines.append("            let (l, r) = pan_sine(Fix::from_raw(p));")
    lines.append("            let dl = (l.raw() - wl).abs();")
    lines.append("            let dr = (r.raw() - wr).abs();")
    lines.append("            assert!(dl <= 3, \"sine L {:?}: got {}, want {wl}\", (p, l.raw()), l.raw());")
    lines.append("            assert!(dr <= 3, \"sine R {:?}: got {}, want {wr}\", (p, r.raw()), r.raw());")
    lines.append("        }")
    lines.append("    }")
    body = "\n".join(lines)

    path = os.path.join(OUT, "src", "pan.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    c_lines = [f"/// The grid value of `pi/4` (round-half-up at 60 digits), feeding the",
               f"/// sine law's angle; `1/sqrt(2)` and `1/2` for the other two laws.",
               f"const QUARTER_PI: Fix = Fix::from_raw({QP_RAW});",
               f"const INV_SQRT2: Fix = Fix::from_raw({INV_SQRT2_RAW});",
               f"const HALF: Fix = Fix::from_raw(1i64 << 31);"]
    text = splice(text, C_BEGIN, C_END, "\n".join(c_lines))
    text = splice(text, G_BEGIN, G_END, body)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"vectors per law: {len(pv)} (sqrt + linear bit-exact, sine truth)")
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
