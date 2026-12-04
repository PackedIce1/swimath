#!/usr/bin/env python3
"""
swmath fma generator: golden vectors for the fused multiply-accumulate.

Like `sqrt`, the fused multiply-accumulate needs NO fitted coefficients
and NO simulator drift risk: the Rust core forms the exact 128-bit sum
    s = a_raw * b_raw + c_raw * 2^32        (Fix, |s| < 2^127)
    s = a_raw * b_raw + c_raw * 2^64        (Wq,  |s| < 2^255)
and narrows once with the house round-half-up rule
    q = floor((s + 2^(F-1)) / 2^F)
saturating at the rails. Python's arbitrary-precision integers evaluate
that spec EXACTLY (a float reference would be less accurate than the
implementation), so this script
  1. recomputes every emitted expectation from the exact integer spec,
  2. self-checks the doctest/documentation anchors against the spec
     (any typo in the docs' raw values fails the run),
  3. splices the golden tables into the `fma_tests` modules of
     src/fix.rs and src/wq.rs between BEGIN/END markers (idempotent),
  4. copies itself next to gen_sqrt.py under <OUT>/codegen/.

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_fma.py
      (default OUT: the directory containing this script's parent)
"""
import os
import random
import shutil
import sys

MASK64 = (1 << 64) - 1
FMAX = (1 << 63) - 1   # Fix::MAX raw
FMIN = -(1 << 63)      # Fix::MIN raw
WMAX = (1 << 127) - 1  # Wq::MAX raw
WMIN = -(1 << 127)     # Wq::MIN raw

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def to_i64(q):
    return max(FMIN, min(FMAX, q))


def ref_fix_fma(a, b, c):
    """Exact Fix fma spec: round-half-up of the exact sum, saturated."""
    s = a * b + (c << 32)
    return to_i64((s + (1 << 31)) >> 32)


def ref_wq_fma(a, b, c):
    """Exact Wq fma spec -> ((hi, lo)) two's complement halves."""
    s = a * b + (c << 64)
    q = (s + (1 << 63)) >> 64
    q = max(WMIN, min(WMAX, q))
    return (q >> 64, q & MASK64)


def w128(x):
    """128-bit signed int -> (hi, lo) two's complement halves."""
    return (x >> 64, x & MASK64)


# --------------------------- Fix vectors ---------------------------

def fix_structured():
    v = []
    # rail corners: every sign combination of the extremes, addends that
    # both leave the sum past the rails and pull it back in range
    rails = [FMAX, FMIN, 1 << 32, -(1 << 32), (1 << 31), -(1 << 31), 1, -1, 0]
    adds = [0, 1 << 32, -(1 << 32), FMAX, FMIN, -1, 1]
    for a in rails:
        for b in rails:
            for c in adds:
                v.append((a, b, c))
    # the product-rails-sum-fits families (the fused form's reason to be)
    v += [
        (FMAX, 3 << 31, FMIN),          # 1.5 * MAX rails; MIN pulls back
        (FMIN, 3 << 31, FMAX),          # the mirrored corner
        (FMAX, 1 << 33, -FMAX),         # MAX*2 - MAX == MAX, exact
        (FMAX, 1 << 33, FMIN),          # rails
        (FMIN, 1 << 33, FMAX),
        (FMIN, 1 << 33, FMIN),
        (FMAX, FMAX, FMIN),             # MAX^2 - MAX still rails
        (FMIN, FMIN, FMAX),
        (FMIN, FMIN, FMIN),
        (FMIN, -1, FMIN),               # +2^31 + MIN rails
        (FMIN, -1, FMAX),               # +2^31 - 1 + ... rails
        (FMAX, 1 << 31, FMIN),          # 0.5 * MAX - MIN fits exactly
        (FMIN, 1 << 31, FMAX),
        (FMAX, -(1 << 31), FMIN),       # the negative side
        (FMIN, -(1 << 31), FMIN),
        (FMAX, 3 << 31, FMIN),          # 3 * MAX rails; MIN not enough
        (FMAX, 3 << 31, FMAX),          # sum = 1.5*MAX + MAX rails
    ]
    # exact dyadic family: 1.5/2.0/0.25-style values on both signs
    dy = [3 << 31, -(3 << 31), 1 << 33, -(1 << 33), 1 << 30, -(1 << 30),
          1 << 31, -(1 << 31), 1 << 62, -(1 << 62)]
    for a in dy:
        for b in dy:
            for c in (0, 1 << 30, -(1 << 30), 1 << 32, -(1 << 32)):
                v.append((a, b, c))
    # the half-grid tie family: odd raw * 2^31 with integer offsets
    for a in range(-101, 102, 2):
        for c in (-(1 << 32), -(1 << 31), -1, 0, 1, 1 << 31, 1 << 32):
            v.append((a, 1 << 31, c))
            v.append((a, -(1 << 31), c))
    return v


def lcg_stream(seed):
    """The crate's 64-bit LCG (constants match the Rust test suites)."""
    state = seed

    def nxt():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return state

    def signed():
        m = nxt() >> 1
        return m if nxt() & 1 == 0 else -m

    return nxt, signed


def fix_vectors():
    v = list(fix_structured())
    _, signed = lcg_stream(0xA0)
    for _ in range(400):
        # full-domain triples
        v.append((signed(), signed(), signed()))
    # overflow-band magnitudes forced into the top of the raw range, where
    # the product saturates but the addend can still pull the sum in range
    for _ in range(100):
        a = signed()
        b = signed()
        c = signed()
        if abs(a) >> 60 and abs(b) >> 60:
            v.append((a, b, c))
    # dedupe, keep order
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# --------------------------- Wq vectors ---------------------------

def wq_structured():
    v = []
    rails = [WMAX, WMIN, 1 << 64, -(1 << 64), 1 << 126, -(1 << 126), 1, -1, 0]
    adds = [0, 1 << 64, -(1 << 64), WMAX, WMIN, -1, 1]
    for a in rails:
        for b in rails:
            for c in adds:
                v.append((a, b, c))
    # the wide product-rails-sum-fits anchors
    v += [
        (WMAX, 3 << 63, WMIN),          # 1.5 * MAX_WQ rails; MIN pulls back
        (WMIN, 3 << 63, WMAX),
        (WMAX, 1 << 65, -WMAX),         # MAX*2 - MAX == MAX, exact
        (WMAX, 1 << 65, WMIN),
        (WMIN, 1 << 65, WMAX),
        (WMIN, 1 << 65, WMIN),
        (WMAX, WMAX, WMIN),
        (WMIN, WMIN, WMAX),
        (WMIN, WMIN, WMIN),
        (WMAX, 1 << 63, WMIN),          # 0.5 * MAX - MIN fits exactly
        (WMIN, 1 << 63, WMAX),
        # dyadic wide anchors: 1.5 * 2.0 + 0.25 == 3.25 and friends
        (3 << 63, 1 << 65, 1 << 62),
        (3 << 63, 1 << 65, -(1 << 62)),
        (-(3 << 63), 1 << 65, 1 << 62),
        (3 << 63, -(1 << 65), 1 << 62),
        # the wide tie: 3 raws * 0.5 - 2.0 == -0.5 raw, rounds up to 0
        (3, 1 << 63, -(2 << 64)),
        (-3, 1 << 63, 2 << 64),
    ]
    # wide half-grid ties: odd low words times raw 2^63
    for a in range(-101, 102, 2):
        for c in (-(2 << 64), -(1 << 64), 0, 1 << 64, 2 << 64):
            v.append((a, 1 << 63, c))
            v.append((a, -(1 << 63), c))
    return v


def wq_vectors():
    v = list(wq_structured())
    nxt, signed = lcg_stream(0xA1)
    for _ in range(300):
        # full-width signed 128-bit operands: hi from a signed 64-bit draw,
        # lo from the raw stream
        hi = signed()
        lo = nxt()
        a = (hi << 64) + lo
        hi = signed()
        lo = nxt()
        b = (hi << 64) + lo
        hi = signed()
        lo = nxt()
        c = (hi << 64) + lo
        v.append((a, b, c))
    seen = set()
    out = []
    for t in v:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# --------------------------- splicing ---------------------------

FIX_BEGIN = "// ==== fma Fix golden section (generated by codegen/gen_fma.py) -- DO NOT EDIT ===="
FIX_END = "// ==== fma Fix golden section end ===="
WQ_BEGIN = "// ==== fma Wq golden section (generated by codegen/gen_fma.py) -- DO NOT EDIT ===="
WQ_END = "// ==== fma Wq golden section end ===="


def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def main():
    # ---- 2. self-check: the documented anchors against the exact spec ----
    checks = [
        ("fix fma(MAX,1.5,MIN)", ref_fix_fma(FMAX, 3 << 31, FMIN), (1 << 62) - 1),
        ("fix fma(MIN,1.5,MAX)", ref_fix_fma(FMIN, 3 << 31, FMAX), -(1 << 62) - 1),
        ("fix fma(MAX,2,-MAX)", ref_fix_fma(FMAX, 1 << 33, -FMAX), FMAX),
        ("fix tie 3*0.5-2", ref_fix_fma(3, 1 << 31, -2), 0),
        ("fix fma(1.5,2,0.25)", ref_fix_fma(3 << 31, 1 << 33, 1 << 30), (3 << 32) + (1 << 30)),
        ("wq fma(MAX,1.5,MIN)", ref_wq_fma(WMAX, 3 << 63, WMIN), ((1 << 62) - 1, MASK64)),
        ("wq tie 3*0.5-2", ref_wq_fma(3, 1 << 63, -(2 << 64)), (-2, 2)),
        ("wq fma(1.5,2,0.25)", ref_wq_fma(3 << 63, 1 << 65, 1 << 62), (3, 1 << 62)),
    ]
    for name, got, want in checks:
        assert got == want, f"anchor drift: {name}: got {got}, want {want}"
    print(f"anchors OK ({len(checks)})")

    # ---- Fix table ----
    fv = fix_vectors()
    lines = ["static FMA_FIX_GOLDEN: &[(i64, i64, i64, i64)] = &["]
    for (a, b, c, r) in ((a, b, c, ref_fix_fma(a, b, c)) for (a, b, c) in fv):
        lines.append(f"    ({a}, {b}, {c}, {r}),")
    lines.append("];")
    fix_body = "\n".join(lines)

    fix_path = os.path.join(OUT, "src", "fix.rs")
    with open(fix_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, FIX_BEGIN, FIX_END, fix_body)
    with open(fix_path, "w", encoding="utf-8") as f:
        f.write(text)

    # ---- Wq table ----
    wv = wq_vectors()
    lines = ["static FMA_WQ_GOLDEN: &[WqFmaVector] = &["]
    for (a, b, c) in wv:
        e = ref_wq_fma(a, b, c)
        (a_hi, a_lo) = w128(a)
        (b_hi, b_lo) = w128(b)
        (c_hi, c_lo) = w128(c)
        lines.append(
            f"    ({a_hi}, {a_lo}, {b_hi}, {b_lo}, {c_hi}, {c_lo}, {e[0]}, {e[1]}),"
        )
    lines.append("];")
    wq_body = "\n".join(lines)

    wq_path = os.path.join(OUT, "src", "wq.rs")
    with open(wq_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, WQ_BEGIN, WQ_END, wq_body)
    with open(wq_path, "w", encoding="utf-8") as f:
        f.write(text)

    # ---- 4. keep the generator with the others ----
    self_path = os.path.abspath(__file__)
    dst = os.path.join(OUT, "codegen", "gen_fma.py")
    if os.path.abspath(dst) != self_path:
        shutil.copyfile(self_path, dst)

    print(f"fix vectors: {len(fv)}  wq vectors: {len(wv)}")
    print(f"spliced {fix_path} and {wq_path}")


if __name__ == "__main__":
    main()
