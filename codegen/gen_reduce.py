#!/usr/bin/env python3
"""
swmath reduce generator: golden vectors for the buffer reductions.

Like `sqrt` and `fma`, the buffer reductions need NO fitted coefficients
and NO simulator drift risk: the Rust cores accumulate the exact sums
and products in the software wide registers and take a single final
step. Python's arbitrary-precision integers evaluate the spec EXACTLY:

    sum:    clamp64(sum(xs))                       (no rounding at all)
    mean:   magnitude division of the exact total by N with the
            Fix::div tie fold (tie toward +infinity on the signed value)
    dot:    clamp64((sum(a_i*b_i) + 2^31) >> 32)   (one rounding)
    energy: clamp64((sum(x_i^2)  + 2^31) >> 32)    (one rounding)
    rms:    Q = E // N; f = isqrt(Q); s = Q - f^2;
            up = s > f or (s == f and 4*rem >= N);
            clamp64(f + up)  (rail at Q >= 2^126 / raw >= 2^63)

so this script
  1. recomputes every emitted expectation from the exact integer spec,
  2. self-checks the doctest/documentation anchors against the spec,
  3. splices the golden tables into the `reduce_tests` module of
     src/reduce.rs between BEGIN/END markers (idempotent),
  4. copies itself next to gen_sqrt.py under <OUT>/codegen/.

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_reduce.py
      (default OUT: the directory containing this script's parent)
"""
import os
import shutil
from math import isqrt

I64MAX = (1 << 63) - 1
I64MIN = -(1 << 63)
FIXMAX = I64MAX
FIXMIN = I64MIN

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clamp64(x):
    return max(I64MIN, min(I64MAX, x))


def ref_sum(xs):
    return clamp64(sum(xs))


def ref_mean(xs):
    n = len(xs)
    if n == 0:
        return 0
    t = sum(xs)
    neg = t < 0
    q, r = divmod(abs(t), n)
    bump = (2 * r > n) if neg else (2 * r >= n)
    return clamp64(-q - bump if neg else q + bump)


def ref_dot(a, b):
    s = sum(x * y for x, y in zip(a, b))
    return clamp64((s + (1 << 31)) >> 32)


def ref_energy(xs):
    s = sum(x * x for x in xs)
    return clamp64((s + (1 << 31)) >> 32)


def ref_rms(xs):
    n = len(xs)
    if n == 0:
        return 0
    e = sum(x * x for x in xs)
    q, rm = divmod(e, n)
    if q >= (1 << 126):
        return I64MAX
    f = isqrt(q)
    s = q - f * f
    up = (s > f) or (s == f and 4 * rm >= n)
    raw = f + (1 if up else 0)
    return I64MAX if raw >= (1 << 63) else raw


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


MAX, MIN, ONE = FIXMAX, FIXMIN, 1 << 32


def structured_buffers():
    """Buffers with documented structure; raws are full i64 domain."""
    out = []
    # lengths from empty to long
    out += [[], [0], [1], [-1], [MAX], [MIN], [MAX, MIN], [MIN, MAX],
            [MAX, MAX, MIN], [MIN, MIN, MAX], [MAX, MAX, MAX],
            [MIN, MIN, MIN], [MAX, MIN, MAX, MIN], [ONE, 7 * ONE],
            [3, 0, 0, 0],  # the raw tie sqrt(9/4) = 1.5 -> 2
            [5, 5], [1, 2, 3], [7 * ONE, ONE],
            [2 * MAX // 3, MAX // 3], [-MAX, MAX // 2, MAX - MAX // 2]]
    # constant buffers (rms == |c|, mean == c, energy rails for |c| ~ 2^31)
    for c in [0, 1, -1, 12345, -12345, ONE, -ONE, 1 << 31, MAX, MIN, (1 << 31) + 7]:
        for n in [1, 2, 5, 17]:
            out.append([c] * n)
    # cancellation families: alternating signs around the rails
    for k in [1, 7, 1 << 31, MAX]:
        out.append([k, -k] * 3)
        out.append([-k, k] * 4)
    # rail-scale mixes where the pairwise fold rails but the total fits
    out += [[MAX, MAX, -MAX], [MIN, MIN, MAX],
            [MAX, -ONE, -ONE, -ONE], [MIN, ONE, ONE, ONE],
            [MAX, MAX, MIN, MIN], [MIN, MIN, MAX, MAX]]
    # the dot single-rounding family: fractional products that sum to a tie
    out += [[5, 5], [9, 9], [3, 3, 3], [1, 1, 1, 1, 1, 1, 1, 1]]
    return out


def dot_structured():
    pairs = [
        ([ONE, 2 * ONE], [3 * ONE, 4 * ONE]),
        ([5, 5], [1 << 30, 1 << 30]),
        ([9, 9], [1 << 30, 1 << 30]),
        ([MAX], [3 << 32]),
        ([MIN], [3 << 32]),
        ([MAX, MIN], [ONE, ONE]),
        ([MIN, MIN], [ONE, ONE]),
        ([], []),
        ([MAX, MAX, MAX], [ONE, ONE, ONE]),
        ([3, 3, 3], [1 << 31, 1 << 31, 1 << 31]),
    ]
    # length-mismatch validation cases
    mismatches = [([ONE], [ONE, ONE]), ([], [ONE]), ([ONE, ONE], [])]
    return pairs, mismatches


def sum_vectors():
    v = list(structured_buffers())
    _, signed = lcg_stream(0xD2)
    for k in range(220):
        n = [0, 1, 2, 3, 7, 16, 48, 192][k % 8]
        v.append([signed() for _ in range(n)])
    # rail-adjacent mixes: full-magnitude draws where the exact total
    # lands at the rails and the pairwise fold rails early
    for _ in range(40):
        n = 2 + len(v) % 6
        v.append([MAX if i % 2 == 0 else MIN if i % 3 == 0 else signed()
                  for i in range(n)])
    seen, out = set(), []
    for b in v:
        t = tuple(b)
        if t not in seen:
            seen.add(t)
            out.append(b)
    return out


def rms_mean_energy_vectors():
    v = list(structured_buffers())
    _, signed = lcg_stream(0xD3)
    for k in range(160):
        n = [1, 2, 3, 7, 16, 48][k % 6]
        v.append([signed() for _ in range(n)])
    seen, out = set(), []
    for b in v:
        t = tuple(b)
        if t not in seen:
            seen.add(t)
            out.append(b)
    return out


def dot_vectors():
    pairs, mismatches = dot_structured()
    _, signed = lcg_stream(0xD4)
    for k in range(120):
        n = [0, 1, 2, 3, 7, 16, 48][k % 7]
        pairs.append(([signed() for _ in range(n)], [signed() for _ in range(n)]))
    seen, out = set(), []
    for a, b in pairs:
        t = (tuple(a), tuple(b))
        if t not in seen:
            seen.add(t)
            out.append((a, b, ref_dot(a, b)))
    for a, b in mismatches:
        out.append((a, b, None))
    return out


BEGIN = "// ==== reduce Fix golden section (generated by codegen/gen_reduce.py) -- DO NOT EDIT ===="
END = "// ==== reduce Fix golden section end ===="


def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")


def fmt_buf(b):
    return "&[" + ", ".join(str(x) for x in b) + "]"


def main():
    # ---- 2. self-check: the documented anchors against the exact spec ----
    checks = [
        ("sum MAX+MAX+MIN", ref_sum([MAX, MAX, MIN]), (1 << 63) - 2),
        ("sum empty", ref_sum([]), 0),
        ("dot identity", ref_dot([ONE, 2 * ONE], [3 * ONE, 4 * ONE]), 11 * ONE),
        ("dot tie", ref_dot([5, 5], [1 << 30, 1 << 30]), 3),
        ("dot rail", ref_dot([MAX], [3 << 32]), MAX),
        ("energy 3-4", ref_energy([3 * ONE, 4 * ONE]), 25 * ONE),
        ("energy MIN", ref_energy([MIN]), MAX),
        ("rms 1-7", ref_rms([ONE, 7 * ONE]), 5 * ONE),
        ("rms raw tie", ref_rms([3, 0, 0, 0]), 2),
        ("rms MIN", ref_rms([MIN]), MAX),
        ("rms const", ref_rms([MIN] * 3), MAX),
        ("mean 1-2-3", ref_mean([ONE, 2 * ONE, 3 * ONE]), 2 * ONE),
        ("mean tie", ref_mean([1, 2]), 2),
        ("mean neg tie", ref_mean([-1, -2]), -1),
        ("mean 3*MAX", ref_mean([MAX, MAX, MAX]), MAX),
        ("wsum MAX+MAX", (lambda s: s - (1 << 64) if (s >> 63) & 1 else s)(
            (sum([MAX, MAX]) & ((1 << 64) - 1))), -2),
    ]
    for name, got, want in checks:
        assert got == want, f"anchor drift: {name}: got {got}, want {want}"
    print(f"anchors OK ({len(checks)})")

    # ---- the tables ----
    sv = sum_vectors()
    sum_body = "static REDUCE_SUM_GOLDEN: &[(&[i64], i64)] = &[\n" + "".join(
        f"    ({fmt_buf(b)}, {ref_sum(b)}),\n" for b in sv
    ) + "];"

    mv = rms_mean_energy_vectors()
    mean_body = "static REDUCE_MEAN_GOLDEN: &[(&[i64], i64)] = &[\n" + "".join(
        f"    ({fmt_buf(b)}, {ref_mean(b)}),\n" for b in mv
    ) + "];"

    energy_body = "static REDUCE_ENERGY_GOLDEN: &[(&[i64], i64)] = &[\n" + "".join(
        f"    ({fmt_buf(b)}, {ref_energy(b)}),\n" for b in mv
    ) + "];"

    rms_body = "static REDUCE_RMS_GOLDEN: &[(&[i64], i64)] = &[\n" + "".join(
        f"    ({fmt_buf(b)}, {ref_rms(b)}),\n" for b in mv
    ) + "];"

    dv = dot_vectors()
    dot_body = "static REDUCE_DOT_GOLDEN: &[(&[i64], &[i64], Option<i64>)] = &[\n" + "".join(
        f"    ({fmt_buf(a)}, {fmt_buf(b)}, {'Some(' + str(r) + ')' if r is not None else 'None'}),\n"
        for (a, b, r) in dv
    ) + "];"

    body = "\n".join([sum_body, mean_body, energy_body, rms_body, dot_body])

    path = os.path.join(OUT, "src", "reduce.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, BEGIN, END, body)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    # ---- 4. keep the generator with the others ----
    self_path = os.path.abspath(__file__)
    dst = os.path.join(OUT, "codegen", "gen_reduce.py")
    if os.path.abspath(dst) != self_path:
        shutil.copyfile(self_path, dst)

    print(f"sum: {len(sv)}  mean/energy/rms: {len(mv)}  dot: {len(dv)}")
    print(f"spliced {path}")


if __name__ == "__main__":
    main()
