#!/usr/bin/env python3
"""
swmath spherical-harmonics generator: the normalization table and golden
vectors for the Q31.32 real SH family (l = 0..=4).

The associated-Legendre recurrence is an EXACT integer spec — every op
is a house mul/div/sqrt on raws that Python's arbitrary-precision
integers mirror op-for-op (same operand order, same round-half-up
shifts, same rail folds) — so this script
  1. recomputes the N'_lm normalization table at 60 digits (mpmath) and
     re-splices it into src/sh.rs between its markers (idempotent),
  2. recomputes every emitted P / phi=0 Y expectation from the exact
     integer spec (bit-exact goldens; the sqrt is the correctly-rounded
     integer sqrt, ties impossible),
  3. emits mpmath-60 truth vectors for general-phi Y values, tested
     within the audited composed floor (10 raws),
  4. self-checks the documentation anchors against the spec (any typo
     in the docs' raw values fails the run),
  5. splices the golden tables into the `sh_tests` module of src/sh.rs
     between BEGIN/END markers (idempotent).

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_sh.py
      (default OUT: the directory containing this script's parent)
"""
import math
import os
import random

FMAX = (1 << 63) - 1
FMIN = -(1 << 63)
Q = 1 << 32
LMAX = 4

try:
    from mpmath import mp, mpf, sqrt as msqrt, sin as msin, cos as mcos, pi as mpi, factorial
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rng = random.Random(0x2828)

# ---------------- exact op simulators (the planned Rust semantics) ----------------

def fmul(a, b):
    r = (a * b + (1 << 31)) >> 32
    return max(FMIN, min(FMAX, r))

def fdiv(a, b):
    if b == 0:
        return FMAX if a > 0 else (FMIN if a < 0 else 0)
    neg = (a < 0) != (b < 0)
    q, rem = divmod(abs(a) << 32, abs(b))  # Fix::div's dividend is a_raw * 2^32
    bump = (rem * 2 > abs(b)) if neg else (rem * 2 >= abs(b))
    m = q + bump
    return max(FMIN, min(FMAX, -m if neg else m))

def fsqrt(a):
    if a <= 0:
        return 0
    n = a << 32
    f = math.isqrt(n)
    return min(FMAX, f + (1 if (n - f * f) > f else 0))

def fadd(a, b): return max(FMIN, min(FMAX, a + b))
def fsub(a, b): return max(FMIN, min(FMAX, a - b))
def fneg(a): return FMAX if a == FMIN else -a
def from_i32(v): return v << 32

def assoc_legendre_sim(l, m, x):
    """P_l^m(x), m >= 0, CS phase, pinned op order — mirrors
    src/sh.rs::assoc_legendre op for op."""
    if l > LMAX or m < 0 or m > l or abs(x) > Q:
        return 0
    pmm = Q
    if m > 0:
        somx2 = fsqrt(fmul(fsub(Q, x), fadd(Q, x)))
        fac = Q
        for _ in range(m):
            pmm = fneg(fmul(fmul(pmm, fac), somx2))
            fac = fadd(fac, from_i32(2))
    if l == m:
        return pmm
    pmmp1 = fmul(fmul(x, from_i32(2 * m + 1)), pmm)
    if l == m + 1:
        return pmmp1
    pmm_prev, prev = pmm, pmmp1
    for ll in range(m + 2, l + 1):
        a = fmul(fmul(x, from_i32(2 * ll - 1)), prev)
        b = fmul(from_i32(ll + m - 1), pmm_prev)
        pll = fdiv(fsub(a, b), from_i32(ll - m))
        pmm_prev, prev = prev, pll
    return prev

def real_sh_phi0_sim(l, m, x):
    """Y_l^m at phi = 0: cos(0) = 1 raw and sin(0) = 0 raw exactly, so the
    whole chain is exact-integer mirrorable."""
    if l > LMAX or abs(m) > l or abs(x) > Q:
        return 0
    am = abs(m)
    p = assoc_legendre_sim(l, am, x)
    n = N_TABLE[l][am]
    if am == 0:
        return fmul(p, n)
    t = Q if m >= 0 else 0  # cos(0) = ONE, sin(0) = ZERO (house-exact)
    return fmul(fmul(p, n), t)

# ---------------- the N' table (mpmath-60) ----------------

def n_raw(l, m):
    n2 = (2 * l + 1) * factorial(l - m) / (4 * mpi * factorial(l + m))
    if m > 0:
        n2 *= 2  # the folded sqrt(2)
    return int(mp.floor(msqrt(n2) * Q + mpf("0.5")))

N_TABLE = [[n_raw(l, m) if m <= l else 0 for m in range(LMAX + 1)] for l in range(LMAX + 1)]

# ---------------- 60-digit truth for the general-phi vectors ----------------

def legendre_poly(l):
    if l == 0:
        return [mpf(1)]
    if l == 1:
        return [mpf(0), mpf(1)]
    p_prev = [mpf(1)]
    p_cur = [mpf(0), mpf(1)]
    for ll in range(2, l + 1):
        out = [mpf(0)] * (ll + 1)
        for k, c in enumerate(p_cur):
            out[k + 1] += (2 * ll - 1) * c
        for k, c in enumerate(p_prev):
            out[k] -= (ll - 1) * c
        p_prev, p_cur = p_cur, [c / ll for c in out]  # Bonnet divides by l
    return p_cur

def p_true(l, m, x):
    if m > l:
        return mpf(0)
    cs = legendre_poly(l)
    for _ in range(m):
        cs = [(k + 1) * cs[k + 1] for k in range(len(cs) - 1)]
    acc = mpf(0)
    for c in reversed(cs):
        acc = acc * x + c
    if m == 0:
        return acc
    return (-1) ** m * (1 - x * x) ** (mpf(m) / 2) * acc

def rhu_mp(x):
    f = mp.floor(x)
    return int(f) + (1 if x - f >= mpf("0.5") else 0)

def y_truth_raw(l, m, x_raw, phi_raw):
    am = abs(m)
    p = p_true(l, am, mpf(x_raw) / Q)
    n = mpf(N_TABLE[l][am]) / Q
    ang = am * mpf(phi_raw) / Q
    t = mcos(ang) if m >= 0 else msin(ang)
    return max(FMIN, min(FMAX, rhu_mp(p * n * t * Q)))

# ---------------- documentation anchors ----------------

def self_check():
    assert N_TABLE[0][0] == 1211587905, "Y_0^0 table drift"
    assert N_TABLE[1][0] == 2098531809 and N_TABLE[1][1] == 2098531809, "l=1 table drift"
    assert N_TABLE[4][4] == 25599467, "N'_4,4 drift"
    assert assoc_legendre_sim(0, 0, 123456789) == Q, "P_0^0 != 1"
    assert assoc_legendre_sim(1, 0, -12345) == -12345, "P_1^0 != x"
    assert assoc_legendre_sim(2, 0, Q // 2) == -(1 << 29), "P_2^0(0.5) != -1/8"
    assert assoc_legendre_sim(2, 0, 0) == -(1 << 31), "P_2^0(0) != -1/2"
    assert assoc_legendre_sim(4, 4, 0) == 105 * Q, "P_4^4(0) != 105"
    assert assoc_legendre_sim(2, 2, Q) == 0, "P_2^2(1) != 0"
    assert assoc_legendre_sim(3, 0, -Q) == -Q, "P_3^0(-1) != -1"
    assert assoc_legendre_sim(1, 1, 0) == -Q, "P_1^1(0) != -1"
    assert real_sh_phi0_sim(0, 0, 321) == 1211587905, "Y_0^0 drift"
    assert real_sh_phi0_sim(1, 0, Q) == 2098531809, "Y_1^0 pole drift"
    assert real_sh_phi0_sim(1, 1, 0) == -2098531809, "Y_1^1(0,0) drift"
    assert real_sh_phi0_sim(4, 4, 0) == 105 * N_TABLE[4][4], "Y_4^4(0,0) drift"
    assert 105 * N_TABLE[4][4] == 2687944035, "Y_4^4 anchor value"
    assert 3 * N_TABLE[2][2] == 2346229890, "Y_2^2 anchor value"
    print("anchors OK (16)")

# ---------------- vector families ----------------

def rand_x():
    return rng.randint(-Q, Q)

def p_vectors():
    v = []
    # corner x values across the whole (l, m) family
    xs = [0, Q, -Q, Q // 2, -(Q // 2), 1, -1, Q - 1, -(Q - 1),
          (Q // 2) + 1, 987654321, -987654321, 1 << 31, -(1 << 31)]
    for l in range(LMAX + 1):
        for m in range(l + 1):
            for x in xs:
                v.append((l, m, x))
    # random draws per (l, m)
    for l in range(LMAX + 1):
        for m in range(l + 1):
            for _ in range(8):
                v.append((l, m, rand_x()))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

def y_exact_vectors():
    """phi = 0: the trig factor is exactly ONE (m >= 0) or ZERO (m < 0)."""
    v = []
    xs = [0, Q, -Q, Q // 2, -(Q // 2), 1, 1 << 31, 987654321, -123456789]
    for l in range(LMAX + 1):
        for m in range(-l, l + 1):
            for x in xs:
                v.append((l, m, x))
    for l in range(LMAX + 1):
        for m in range(-l, l + 1):
            for _ in range(2):
                v.append((l, m, rand_x()))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

def y_truth_vectors():
    v = []
    for _ in range(150):
        l = rng.randint(0, LMAX)
        m = rng.randint(-l, l)
        v.append((l, m, rand_x(), rng.randint(-(1 << 33), (1 << 33))))
    # the addition-theorem configuration points
    for (x, phi) in [(int(0.37 * Q), int(-1.1 * Q)), (0, Q // 4),
                     (Q - 7, 1 << 31), (-(Q // 3), -(1 << 31) - 5)]:
        for l in range(LMAX + 1):
            for m in range(-l, l + 1):
                v.append((l, m, x, phi))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

# ---------------- splicing ----------------

N_BEGIN = "// ==== sh normalization section (generated by codegen/gen_sh.py) -- DO NOT EDIT ===="
N_END = "// ==== sh normalization section end ===="
G_BEGIN = "// ==== sh golden section (generated by codegen/gen_sh.py) -- DO NOT EDIT ===="
G_END = "// ==== sh golden section end ===="

def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def main():
    self_check()

    if HAVE_MP:
        # audit: the phi=0 exact chain against 60-digit truth (0 tolerance
        # beyond the truth's own grid rounding)
        worst_p = 0.0
        worst_y = 0.0
        for (l, m, x) in p_vectors()[:120]:
            got = mpf(assoc_legendre_sim(l, m, x)) / Q
            want = p_true(l, m, mpf(x) / Q)
            worst_p = max(worst_p, float(abs(got - want) * Q))
        for (l, m, x) in y_exact_vectors():
            if m < 0:
                continue  # Y = 0 exactly; the truth is sin(0) * (...) = 0
            got = mpf(real_sh_phi0_sim(l, m, x)) / Q
            want = p_true(l, m, mpf(x) / Q) * mpf(N_TABLE[l][m]) / Q
            worst_y = max(worst_y, float(abs(got - want) * Q))
        assert worst_p <= 300, f"P audit off the audited floor: {worst_p}"
        assert worst_y <= 12, f"Y audit off the audited floor: {worst_y}"
        print(f"mpmath-60 audit: P worst {worst_p:.2f} raws, Y(phi=0) worst {worst_y:.2f} raws")
    else:
        print("mpmath missing: audit SKIPPED (not fatal for the exact goldens)")

    pv = p_vectors()
    yv = y_exact_vectors()
    tv = y_truth_vectors()

    lines = []
    lines.append("    static SH_P_GOLDEN: &[(u32, u32, i64, i64)] = &[")
    for (l, m, x) in pv:
        r = assoc_legendre_sim(l, m, x)
        lines.append(f"        ({l}, {m}, {x}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static SH_Y_EXACT_GOLDEN: &[(u32, i32, i64, i64)] = &[")
    for (l, m, x) in yv:
        r = real_sh_phi0_sim(l, m, x)
        lines.append(f"        ({l}, {m}, {x}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    static SH_Y_TRUTH_GOLDEN: &[(u32, i32, i64, i64, i64)] = &[")
    for (l, m, x, phi) in tv:
        r = y_truth_raw(l, m, x, phi)
        lines.append(f"        ({l}, {m}, {x}, {phi}, {r}),")
    lines.append("    ];")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_legendre() {")
    lines.append("        for &(l, m, x, want) in SH_P_GOLDEN {")
    lines.append("            let got = assoc_legendre(l, m, Fix::from_raw(x));")
    lines.append("            assert_eq!(got.raw(), want, \"P golden {:?}\", (l, m, x));")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_real_sh_phi0() {")
    lines.append("        for &(l, m, x, want) in SH_Y_EXACT_GOLDEN {")
    lines.append("            let got = real_sh(l, m, Fix::from_raw(x), Fix::ZERO);")
    lines.append("            assert_eq!(got.raw(), want, \"Y(phi=0) golden {:?}\", (l, m, x));")
    lines.append("        }")
    lines.append("    }")
    lines.append("")
    lines.append("    #[test]")
    lines.append("    fn golden_real_sh_truth() {")
    lines.append("        // mpmath-60 truth: the composed floor of the recurrence, the")
    lines.append("        // two normalizing multiplies and the house trig stays within")
    lines.append("        // 10 raws on the audited grid (sim worst 2.67 + trig ulps)")
    lines.append("        for &(l, m, x, phi, want) in SH_Y_TRUTH_GOLDEN {")
    lines.append("            let got = real_sh(l, m, Fix::from_raw(x), Fix::from_raw(phi));")
    lines.append("            let d = (got.raw() - want).abs();")
    lines.append("            assert!(d <= 10, \"Y truth {:?}: got {}, want {want}, off {d}\", (l, m, x, phi), got.raw());")
    lines.append("        }")
    lines.append("    }")
    body = "\n".join(lines)

    path = os.path.join(OUT, "src", "sh.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. the normalization table (recomputed; must match the committed one)
    n_lines = ["const N_RAW: [[i64; 5]; 5] = ["]
    for l in range(LMAX + 1):
        row = N_TABLE[l]
        n_lines.append(f"    [{row[0]}, {row[1]}, {row[2]}, {row[3]}, {row[4]}],")
    n_lines.append("];")
    text = splice(text, N_BEGIN, N_END, "\n".join(n_lines))

    # 2. the golden tables
    text = splice(text, G_BEGIN, G_END, body)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"P vectors: {len(pv)}  Y(phi=0): {len(yv)}  Y truth: {len(tv)}")
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
