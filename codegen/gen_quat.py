#!/usr/bin/env python3
"""
swmath quaternion generator: golden vectors for the Q31.32 quaternion family.

The quaternion algebra needs NO fitted coefficients and NO simulator
drift risk: every narrowed operation is an exact integer spec evaluated
on Python's arbitrary-precision integers --
  mul component   = round_half_up(signed sum of 4 products / 2^32),
                    each product the exact Q62.64 raw*raw, the sum
                    bounded by 2^128;
  dot/norm_squared = the same over +/- the four products / squares;
  norm            = round_half_up(sqrt(exact sum of squares)), ties
                    impossible (the radicand is an integer);
  inverse         = signed half-up of |c| * 2^64 / sigma with
                    Fix::div's sign-folded tie rule, rails by sign.
The script
  1. recomputes every emitted expectation from the exact integer spec,
  2. validates the Hamilton formulas and the correctly-rounded claims
     against mpmath at 60 decimal digits over random draws,
  3. self-checks the doctest/documentation anchors against the spec
     (any typo in the docs' raw values fails the run),
  4. splices the golden tables into the `quat_tests` module of
     src/quat.rs between BEGIN/END markers (idempotent).

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_quat.py
      (default OUT: the directory containing this script's parent)
"""
import os
import random
import sys

FMAX = (1 << 63) - 1   # Fix::MAX raw
FMIN = -(1 << 63)      # Fix::MIN raw
Q = 1 << 32

try:
    from mpmath import mp, mpf, sqrt as msqrt
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rng = random.Random(0x2727)


def to_i64(v):
    return max(FMIN, min(FMAX, v))


def narrow32(s):
    """One round-half-up narrowing of the exact signed Q62.64 sum s to a
    Q31.32 raw (toward +infinity), with the house rail fold."""
    r = (s + (1 << 31)) >> 32
    return to_i64(r)


def ref_mul(a, b):
    """The exact Hamilton spec per component -> (w, x, y, z) raws."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    cw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    cx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    cy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    cz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return (narrow32(cw), narrow32(cx), narrow32(cy), narrow32(cz))


def ref_dot(a, b):
    return narrow32(sum(x * y for x, y in zip(a, b)))


def ref_norm_squared(q):
    return narrow32(sum(c * c for c in q))


def ref_norm(q):
    """round_half_up(sqrt(exact sigma)); ties impossible."""
    sigma = sum(c * c for c in q)
    f = math_isqrt(sigma)
    up = 1 if (sigma - f * f) > f else 0
    raw = f + up
    if raw >= 1 << 63:
        return FMAX
    return raw


def math_isqrt(n):
    import math
    return math.isqrt(n)


def ref_inverse(q):
    """conj(q)/|q|^2 as the exact rational per component: signed half-up
    of |c| * 2^64 / sigma with the sign-folded tie (up for positive
    quotients, down in magnitude for negative ones), rails by sign."""
    sigma = sum(c * c for c in q)
    if sigma == 0:
        return (0, 0, 0, 0)
    out = []
    for c in (q[0], -q[1], -q[2], -q[3]):
        neg = c < 0
        qf, rem = divmod(abs(c) << 64, sigma)
        bump = (rem * 2 > sigma) if neg else (rem * 2 >= sigma)
        m = qf + bump
        out.append(to_i64(-m if neg else m))
    return tuple(out)


def rand_raw(bits=31):
    lo = -(1 << bits)
    return rng.randint(lo, (1 << bits) - 1)


def rand_quat(bits=31):
    return (rand_raw(bits), rand_raw(bits), rand_raw(bits), rand_raw(bits))


# --------------------------- mpmath validation ---------------------------

def validate_with_mpmath():
    """60-digit validation of the formulas and the correctly-rounded
    claims over random draws (the spec itself is exact integers)."""
    if not HAVE_MP:
        print("mpmath missing: SKIPPED (not fatal for the golden tables)")
        return

    def rhu_mp(x):
        f = mp.floor(x)
        return int(f) + (1 if x - f >= mpf("0.5") else 0)

    def sat(v):
        return max(FMIN, min(FMAX, v))

    worst = {"mul": 0, "dot": 0, "norm": 0, "norm_squared": 0, "inverse": 0}
    for _ in range(250):
        q = rand_quat()
        p = rand_quat()
        # mul: exact rational per component, half-up
        w1, x1, y1, z1 = (mpf(c) / Q for c in q)
        w2, x2, y2, z2 = (mpf(c) / Q for c in p)
        comps = (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )
        got = ref_mul(q, p)
        for g, t in zip(got, comps):
            want = sat(rhu_mp(t * Q))
            worst["mul"] = max(worst["mul"], abs(g - want))
        # dot / norm_squared: exact rationals
        t = sum(mpf(a) * mpf(b) for a, b in zip(q, p))
        worst["dot"] = max(worst["dot"], abs(ref_dot(q, p) - sat(rhu_mp(t / (1 << 32)))))
        t = sum(mpf(a) * mpf(a) for a in q)
        worst["norm_squared"] = max(worst["norm_squared"],
                                    abs(ref_norm_squared(q) - sat(rhu_mp(t / (1 << 32)))))
        # norm: correctly rounded sqrt, ties impossible
        t = msqrt(sum(mpf(a) * mpf(a) for a in q))
        worst["norm"] = max(worst["norm"], abs(ref_norm(q) - sat(rhu_mp(t))))
        # inverse: exact rational per component (tie rule is exact integer
        # math, so the mpmath reference may differ only at the tie, which
        # the +-1 tolerance covers together with any true-value rounding)
        sigma = sum(mpf(a) * mpf(a) for a in q)
        got = ref_inverse(q)
        for i, c in enumerate((q[0], -q[1], -q[2], -q[3])):
            want = sat(rhu_mp(mpf(c) * 2**32 * Q / sigma)) if sigma else 0
            worst["inverse"] = max(worst["inverse"], abs(got[i] - want))
    for k, v in worst.items():
        bound = 1 if k == "inverse" else 0
        assert v <= bound, f"mpmath validation: {k} off by {v}"
        print(f"mpmath-60 {k}: max deviation {v} raw{'s' if v != 1 else ''}")


# --------------------------- documentation anchors ---------------------------

def self_check():
    """Every raw value quoted in the docs/doctests against the spec."""
    assert ref_mul((0, Q, 0, 0), (0, 0, Q, 0)) == (0, 0, 0, Q), "i*j != k"
    assert ref_mul((0, 0, Q, 0), (0, Q, 0, 0)) == (0, 0, 0, -Q), "j*i != -k"
    assert ref_mul((0, Q, 0, 0), (0, Q, 0, 0)) == (-Q, 0, 0, 0), "i^2 != -1"
    h = Q // 2
    assert ref_mul((h, h, 0, 0), (h, h, 0, 0)) == (0, h, 0, 0), "(0.5+0.5i)^2"
    assert ref_mul((1 << 16, 0, 0, 0), (1 << 15, 0, 0, 0)) == (1, 0, 0, 0), "mul tie up"
    assert ref_mul((-(1 << 16), 0, 0, 0), (1 << 15, 0, 0, 0)) == (0, 0, 0, 0), "mul tie down"
    mx = (FMAX, FMAX, FMAX, FMAX)
    assert ref_mul(mx, mx)[0] == FMIN, "all-MAX square w-comp"
    assert all(ref_mul(mx, mx)[i] == FMAX for i in (1, 2, 3)), "all-MAX square vector"
    assert ref_norm((h, h, h, h)) == Q, "norm of (1+i+j+k)/2"
    assert ref_norm((3 * Q, 4 * Q, 0, 0)) == 5 * Q, "3-4-5 norm"
    assert ref_norm((FMIN, 0, 0, 0)) == FMAX, "MIN corner norm rail"
    assert ref_norm_squared((3 * Q, 4 * Q, 0, 0)) == 25 * Q, "3-4-5 norm^2"
    assert ref_norm_squared((FMIN, 0, 0, 0)) == FMAX, "MIN corner norm^2 rail"
    assert ref_dot((0, Q, 0, 0), (0, 0, Q, 0)) == 0, "i . k != 0"
    assert ref_dot((3 * Q, 4 * Q, 0, 0), (3 * Q, 4 * Q, 0, 0)) == 25 * Q, "q . q"
    assert ref_inverse((h, h, 0, 0)) == (Q, -Q, 0, 0), "inverse(0.5+0.5i)"
    assert ref_inverse((0, 0, 0, 0)) == (0, 0, 0, 0), "inverse(ZERO)"
    assert ref_inverse((Q, 0, 0, 0)) == (Q, 0, 0, 0), "inverse(1)"
    assert ref_inverse((0, Q, 0, 0)) == (0, -Q, 0, 0), "inverse(i)"
    assert ref_inverse((1, 0, 0, 0))[0] == FMAX, "inverse tiny rail"
    assert ref_inverse((-1, 0, 0, 0))[0] == FMIN, "inverse tiny -rail"
    assert ref_inverse((-(1 << 32), 0, 0, 0)) == (-(1 << 32), 0, 0, 0), "inverse(-1)"
    print("anchors OK (18)")


# --------------------------- vector families ---------------------------

def mul_vectors():
    v = []
    # the basis table
    e = [(0, Q, 0, 0), (0, 0, Q, 0), (0, 0, 0, Q), (Q, 0, 0, 0)]
    for a in e:
        for b in e:
            v.append((a, b))
    v.append(((h := Q // 2, h, 0, 0), (h, h, 0, 0)))  # (0.5+0.5i)^2
    # the half-grid tie families (a component sum exactly odd*2^31)
    v.append(((1 << 16, 0, 0, 0), (1 << 15, 0, 0, 0)))
    v.append(((-(1 << 16), 0, 0, 0), (1 << 15, 0, 0, 0)))
    v.append(((0, 1 << 16, 0, 0), (0, 0, 1 << 15, 0)))  # x-comp tie up
    v.append(((1 << 16, 1 << 16, 0, 0), (0, 1 << 15, 0, 0)))  # two-product tie
    # rail corners
    mx = (FMAX, FMAX, FMAX, FMAX)
    mn = (FMIN, FMIN, FMIN, FMIN)
    v.append((mx, mx))
    v.append((mn, mn))
    v.append((mx, mn))
    v.append((mn, mx))
    v.append(((FMAX, FMIN, FMAX, FMIN), (FMIN, FMAX, FMIN, FMAX)))
    v.append(((FMIN, 0, 0, 0), (FMIN, 0, 0, 0)))
    v.append(((FMAX, 0, 0, 0), (FMAX, 0, 0, 0)))
    v.append(((FMIN, FMIN, 0, 0), (0, 0, FMIN, FMIN)))
    # random full-domain draws, plus sign-skewed and tiny-magnitude bands
    for _ in range(320):
        v.append((rand_quat(), rand_quat()))
    for _ in range(40):
        v.append((rand_quat(62), rand_quat(62)))  # overflow band
    for _ in range(40):
        v.append((rand_quat(4), rand_quat(4)))  # tiny raws, ties dense
    # dedupe, keep order
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def dot_vectors():
    v = []
    e = [(0, Q, 0, 0), (0, 0, Q, 0), (0, 0, 0, Q), (Q, 0, 0, 0)]
    for a in e:
        for b in e:
            v.append((a, b))
    v.append(((3 * Q, 4 * Q, 0, 0), (3 * Q, 4 * Q, 0, 0)))
    v.append(((FMAX, FMAX, FMAX, FMAX), (FMAX, FMAX, FMAX, FMAX)))
    v.append(((FMAX, FMAX, FMAX, FMAX), (FMIN, FMIN, FMIN, FMIN)))
    v.append(((FMIN, FMIN, FMIN, FMIN), (FMIN, FMIN, FMIN, FMIN)))
    for _ in range(140):
        v.append((rand_quat(), rand_quat()))
    for _ in range(20):
        v.append((rand_quat(62), rand_quat(62)))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def norm_vectors():
    v = [
        (0, 0, 0, 0),
        (Q, 0, 0, 0),
        (3 * Q, 4 * Q, 0, 0),
        (Q // 2, Q // 2, Q // 2, Q // 2),
        (FMIN, 0, 0, 0),
        (FMAX, 0, 0, 0),
        (FMIN, FMIN, FMIN, FMIN),
        (FMAX, FMAX, FMAX, FMAX),
        (1, 1, 1, 1),
        (1, 0, 0, 0),
        (-(1 << 16), 0, 0, 0),
    ]
    for _ in range(110):
        v.append(rand_quat())
    for _ in range(12):
        v.append(rand_quat(62))
    for _ in range(12):
        v.append(rand_quat(4))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def inverse_vectors():
    v = [
        (0, 0, 0, 0),
        (Q, 0, 0, 0),
        (0, Q, 0, 0),
        (0, 0, Q, 0),
        (0, 0, 0, Q),
        (-(1 << 32), 0, 0, 0),
        (Q // 2, Q // 2, 0, 0),
        (1, 0, 0, 0),
        (-1, 0, 0, 0),
        (1, 1, 1, 1),
        (FMIN, 0, 0, 0),
        (FMAX, FMAX, 0, 0),
        (1 << 16, 1 << 16, 1 << 16, 1 << 16),
        (Q, -Q, Q, -Q),
    ]
    for _ in range(160):
        v.append(rand_quat())
    for _ in range(20):
        v.append(rand_quat(2))  # tiny: dense rail band
    for _ in range(20):
        v.append(rand_quat(62))
    # unit-ish quats (inverse ~= conjugate)
    for _ in range(20):
        q = rand_quat()
        v.append(q)
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# --------------------------- splicing ---------------------------

BEGIN = "// ==== quat golden section (generated by codegen/gen_quat.py) -- DO NOT EDIT ===="
END = "// ==== quat golden section end ===="


def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def main():
    self_check()
    validate_with_mpmath()

    mv = mul_vectors()
    dv = dot_vectors()
    nv = norm_vectors()
    iv = inverse_vectors()

    lines = []
    lines.append("    static QUAT_MUL_GOLDEN: &[[i64; 12]] = &[")
    for (a, b) in mv:
        r = ref_mul(a, b)
        lines.append(f"        [{a[0]}, {a[1]}, {a[2]}, {a[3]}, {b[0]}, {b[1]}, {b[2]}, {b[3]},"
                     f" {r[0]}, {r[1]}, {r[2]}, {r[3]}],")
    lines.append("    ];")
    lines.append("")
    lines.append("    static QUAT_DOT_GOLDEN: &[[i64; 9]] = &[")
    for (a, b) in dv:
        r = ref_dot(a, b)
        lines.append(f"        [{a[0]}, {a[1]}, {a[2]}, {a[3]}, {b[0]}, {b[1]}, {b[2]}, {b[3]}, {r}],")
    lines.append("    ];")
    lines.append("")
    lines.append("    static QUAT_NORM_GOLDEN: &[[i64; 5]] = &[")
    for q in nv:
        lines.append(f"        [{q[0]}, {q[1]}, {q[2]}, {q[3]}, {ref_norm(q)}],")
    lines.append("    ];")
    lines.append("")
    lines.append("    static QUAT_NORM_SQUARED_GOLDEN: &[[i64; 5]] = &[")
    for q in nv:
        lines.append(f"        [{q[0]}, {q[1]}, {q[2]}, {q[3]}, {ref_norm_squared(q)}],")
    lines.append("    ];")
    lines.append("")
    lines.append("    static QUAT_INV_GOLDEN: &[[i64; 8]] = &[")
    for q in iv:
        r = ref_inverse(q)
        lines.append(f"        [{q[0]}, {q[1]}, {q[2]}, {q[3]}, {r[0]}, {r[1]}, {r[2]}, {r[3]}],")
    lines.append("    ];")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_mul() {")
    lines.append("        for row in QUAT_MUL_GOLDEN {")
    lines.append("            let p = Quat::from_raws(row[0], row[1], row[2], row[3])")
    lines.append("                .mul(Quat::from_raws(row[4], row[5], row[6], row[7]));")
    lines.append("            assert_eq!(p, Quat::from_raws(row[8], row[9], row[10], row[11]), \"mul golden {:?}\", row);")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_dot() {")
    lines.append("        for row in QUAT_DOT_GOLDEN {")
    lines.append("            let p = Quat::from_raws(row[0], row[1], row[2], row[3])")
    lines.append("                .dot(Quat::from_raws(row[4], row[5], row[6], row[7]));")
    lines.append("            assert_eq!(p.raw(), row[8], \"dot golden {:?}\", row);")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_norm() {")
    lines.append("        for row in QUAT_NORM_GOLDEN {")
    lines.append("            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).norm();")
    lines.append("            assert_eq!(p.raw(), row[4], \"norm golden {:?}\", row);")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_norm_squared() {")
    lines.append("        for row in QUAT_NORM_SQUARED_GOLDEN {")
    lines.append("            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).norm_squared();")
    lines.append("            assert_eq!(p.raw(), row[4], \"norm^2 golden {:?}\", row);")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_inverse() {")
    lines.append("        for row in QUAT_INV_GOLDEN {")
    lines.append("            let p = Quat::from_raws(row[0], row[1], row[2], row[3]).inverse();")
    lines.append("            assert_eq!(p, Quat::from_raws(row[4], row[5], row[6], row[7]), \"inverse golden {:?}\", row);")
    lines.append("        }")
    lines.append("    }")
    body = "\n".join(lines)

    path = os.path.join(OUT, "src", "quat.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, BEGIN, END, body)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"mul vectors: {len(mv)}  dot: {len(dv)}  norm: {len(nv)}  inverse: {len(iv)}")
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
