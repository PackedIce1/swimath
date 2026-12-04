#!/usr/bin/env python3
"""
swmath Thiran generator: golden coefficient vectors for the maximally
flat fractional-delay allpasses (src/thiran.rs).

The closed form a_k = (-1)^k C(N,k) prod (Delta-N+n)/(Delta-N+k+n) is
RATIONAL in Delta, so this script computes the golden truth EXACTLY
with Python Fraction arithmetic at the mirrored grid Delta and rounds
half-up to the Q31.32 grid; the tested tolerance only covers the
Rust composition's own mul/div roundings (audited floors 9/11/9/31
raws for orders 1/2/3/4, scripts/verify_m31.py).

This script
  1. re-runs the documentation anchors (exact closed-form values,
     integer-delay zero rails),
  2. recomputes every expectation through the mirrored integer
     simulator and audits it against the exact rational truth,
  3. splices the golden tables into the `thiran_tests` module of
     src/thiran.rs between BEGIN/END markers (idempotent).

Formula source: J. O. Smith III, "Physical Audio Signal Processing",
Thiran Allpass Interpolators (ccrma.stanford.edu/~jos/pasp/);
J. Thiran, "Recursive digital filters with maximally flat group
delay", IEEE Trans. Circuit Theory, pp. 659-664, 1971.

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_thiran.py
"""
import os
import random

from fractions import Fraction

FMAX = (1 << 63) - 1
FMIN = -(1 << 63)
Q = 1 << 32
ONE = Q

try:
    from mpmath import mp, mpf
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rng = random.Random(0x310)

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
        return FMIN if neg else FMAX
    q, rem = divmod(n << 32, d)
    bump = (rem * 2 >= d) if not neg else (rem * 2 > d)
    return sat((-(q + bump)) if neg else (q + bump))

BINOM = [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 2, 1, 0, 0],
         [1, 3, 3, 1, 0], [1, 4, 6, 4, 1]]

# ---------------- mirrored composition (the planned Rust, op for op) ----------------

def sim_thiran(N, delta_raw):
    dN = fsub(delta_raw, N * Q)
    num = ONE
    for n in range(N + 1):
        num = fmul(num, fadd(dN, n * Q))
    out = []
    for k in range(1, N + 1):
        den = ONE
        for n in range(N + 1):
            den = fmul(den, fadd(dN, (k + n) * Q))
        a = fdiv(num, den)
        a = fmul(a, BINOM[N][k] * Q)
        if k & 1:
            a = -a
        out.append(sat(a))
    return out

# ---------------- exact rational truth ----------------

def truth_thiran(N, delta_raw):
    D = Fraction(delta_raw, Q)
    num = Fraction(1)
    for n in range(N + 1):
        num *= D - N + n
    out = []
    for k in range(1, N + 1):
        den = Fraction(1)
        for n in range(N + 1):
            den *= D - N + k + n
        r = Fraction(BINOM[N][k]) * num / den
        if k & 1:
            r = -r
        raw = (r * Q) + Fraction(1, 2)
        out.append(sat(int(raw.numerator // raw.denominator)))
    return out

# ---------------- documentation anchors ----------------

def self_check():
    # exact closed-form values on the grid
    assert sim_thiran(1, ONE // 2) == [1_431_655_765], "thiran1(1/2) = 1/3"
    assert sim_thiran(1, 2 * ONE) == [-1_431_655_765], "thiran1(2) = -1/3"
    assert sim_thiran(1, 3 * ONE) == [-(1 << 31)], "thiran1(3) = -1/2 exact"
    assert sim_thiran(2, 3 * ONE) == [-(1 << 31), 429_496_730], "thiran2(3)"
    # integer delays: exact zero rails (valid and degenerate alike)
    for N in (1, 2, 3, 4):
        assert sim_thiran(N, N * ONE) == [0] * N, f"integer delay {N}"
        assert sim_thiran(N, ONE) == [0] * N, f"degenerate rail N={N}"
    assert sim_thiran(3, 0) == [0, 0, 0], "delta = 0 rail"
    print("anchors OK (12)")

# ---------------- vector families ----------------

def val(v):
    return int(mpf(v) * Q + mpf("0.5")) if HAVE_MP else int(v * Q + 0.5)

def families():
    # Tables cover the DESIGNED (stable) window delta > N-1: measured
    # floors 9/11/9/31 raws. Below N-1 the design is degenerate and
    # unstable (coefficients rail toward (-1)^k C(N,k), poles outside);
    # there the product chains collapse through a tiny factor and the
    # shrink-chain amplifies each mul's absolute rounding into ~1e-7
    # relative error of the ratio — documented in the module doc and
    # pinned by the exact integer-degenerate zero rails, not by goldens.
    fa = {}
    for N in (1, 2, 3, 4):
        lo = 0.05 if N == 1 else N - 1 + 0.02
        ds = [rng.uniform(lo, 16.0) for _ in range(80)]
        ds += [rng.uniform(max(N - 0.5, lo), N + 0.5) for _ in range(15)]
        raws = [max(val(d), 1) for d in ds]
        raws += [N * Q]                    # the valid integer delay
        fa[N] = raws
    return fa

# ---------------- splicing ----------------

G_BEGIN = "// ==== thiran golden section (generated by codegen/gen_thiran.py) -- DO NOT EDIT ===="
G_END = "// ==== thiran golden section end ===="

def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")

def main():
    self_check()

    fa = families()
    if HAVE_MP:
        worst = {N: 0 for N in (1, 2, 3, 4)}
        for N in (1, 2, 3, 4):
            for raw in fa[N]:
                got = sim_thiran(N, raw)
                want = truth_thiran(N, raw)
                for g, w in zip(got, want):
                    worst[N] = max(worst[N], abs(g - w))
        print("mpmath-free exact audit: worst raws "
              + ", ".join(f"N={N}: {worst[N]}" for N in (1, 2, 3, 4)))
        # NOTE: the floor grows like ~0.5/eps raws as delta approaches the
        # degenerate boundary N-1 (each mul's absolute half-raw rounding
        # becomes a relative error of the collapsing product); the 0.02
        # draw floor keeps it at the measured values below.
        assert worst[1] <= 32 and worst[2] <= 64 and worst[3] <= 96 and worst[4] <= 160, \
            "floor drift"

    lines = []
    specs = {1: ("THIRAN1_GOLDEN", "thiran1"), 2: ("THIRAN2_GOLDEN", "thiran2"),
             3: ("THIRAN3_GOLDEN", "thiran3"), 4: ("THIRAN4_GOLDEN", "thiran4")}
    for N in (1, 2, 3, 4):
        name, fn = specs[N]
        sig = "(" + ", ".join(["i64"] * (N + 1)) + ")"
        lines.append(f"    static {name}: &[{sig}] = &[")
        for raw in fa[N]:
            want = truth_thiran(N, raw)
            lines.append("        (" + ", ".join(str(v) for v in [raw] + want) + "),")
        lines.append("    ];")
        lines.append("")
    for N in (1, 2, 3, 4):
        name, fn = specs[N]
        wantargs = ", ".join(f"Fix::from_raw({w})" for w in [f"w{k}" for k in range(1, N + 1)])
        lines.append("    #[test]")
        lines.append(f"    fn golden_{fn}() {{")
        lines.append(f"        for &(delta, {', '.join(f'w{k}' for k in range(1, N + 1))}) in {name} {{")
        lines.append(f"            let v = {fn}(Fix::from_raw(delta));")
        # tolerance law: the shrink-chain gives ~0.5/eps raws per unit
        # coefficient magnitude, eps >= 0.02 above the boundary, |a_k|
        # <= N+1 in the stable window -> 32/64/96/160 covers with slack
        tol = {1: 32, 2: 64, 3: 96, 4: 160}[N]
        for k in range(1, N + 1):
            lines.append(f'            assert!((v[{k - 1}].raw() - w{k}).abs() <= {tol}, "{fn} delta {{delta}}: k={k} got {{}}", v[{k - 1}].raw());')
        lines.append("        }")
        lines.append("    }")
        lines.append("")
    body = "\n".join(lines)

    path = os.path.join(OUT, "src", "thiran.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, G_BEGIN, G_END, body)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"vectors: " + ", ".join(f"N={N}: {len(fa[N])}" for N in (1, 2, 3, 4)))
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
