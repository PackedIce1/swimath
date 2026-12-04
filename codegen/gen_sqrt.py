#!/usr/bin/env python3
"""
swmath sqrt generator: golden vectors + ulp audit table for `sqrt`.

Unlike the trigonometric/explog constants, `sqrt` needs NO fitted
coefficients and NO simulator drift risk: the Rust core squares the
fixed-point input up to the exact 96-bit integer N = raw * 2^32 (a bit
shift), runs a 48-step restoring digit-by-digit square root (shifts,
subtracts and compares only), and rounds half-up on the exact remainder.
A tie would require N - root^2 == root + 1/4 (impossible for integers),
so the result is the nearest representable Q31.32 value: correctly
rounded, max error < 0.5 ulp, provably, with zero constants.

This script
  1. recomputes every emitted expectation from that exact integer spec
     (math.isqrt — the same algorithm the Rust core implements),
  2. cross-checks every vector against a 60-digit mpmath reference,
  3. searches the rounding-tie boundary: the k^2+k input family and a
     convergent-style log sweep over the output range for the inputs
     whose square root sits closest to a half-integer grid point,
  4. splices the `sqrt` section into tests/golden.rs between BEGIN/END
     markers (idempotent) and patches the file header / use line,
  5. copies itself next to gen_sin_coeffs.py under <OUT>/codegen/.

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_sqrt.py
      (default OUT: /home/z/my-project/download/swmath)
"""
import os
import random
import shutil
import sys

from math import isqrt
from mpmath import mp, mpf, sqrt as msqrt

mp.dps = 60

OUT = os.environ.get("SWMATH_OUT", "/home/z/my-project/download/swmath")
A32 = 1 << 32
I63 = (1 << 63) - 1  # largest representable raw magnitude (Fix::MAX)

random.seed(20261201)  # fixed: the emitted tables must be reproducible


# ------------------------------------------------------------- exact spec --

def spec_sqrt(m):
    """The exact spec the Rust core implements, in pure integer math:
    out = round_half_up(sqrt(m * 2^32)). A tie is impossible, so this is
    the nearest integer to sqrt(m * 2^32)."""
    if m <= 0:
        return 0
    n = m << 32
    r = isqrt(n)
    return r + (1 if n - r * r > r else 0)


def ref(m):
    """60-digit reference: sqrt of the exact input, in raw units
    (true_value * 2^32 == sqrt(m * 2^32))."""
    return msqrt(mpf(m) * A32)


def audit_row(m):
    """(ok, scaled_ulps) for one sqrt result, mirroring the exp/log audit
    row convention: 6 absolute ulps for |result| <= 1 and 6 ulps relative
    to |result| above 1. sqrt is correctly rounded, so every row passes
    with a large margin (err < 0.5 absolute, always)."""
    res = spec_sqrt(m)
    t = ref(m)
    err = abs(mpf(res) - t)
    if err >= mpf('0.5'):
        return None  # would break the correctly-rounded claim: refuse
    scaled = err / max(mpf(1), abs(t) / A32)
    return int(scaled + mpf('0.999999'))


# ------------------------------------------------------------- selection --

def specials():
    s = set()
    s.add(0)
    for k in range(1, 101):
        s.add(k * k)                      # raw-perfect squares: exact output
    for k in (150, 12345, 46340, 46341, 65536, 3037000499, 3037000500):
        s.add(k * k)
        s.add(k * k + 1)
        if k * k - 1 > 0:
            s.add(k * k - 1)
    for k in (1, 2, 3, 5, 9, 100, 12345, 65535, 1 << 20, 1 << 30,
              3037000498, 3037000499):
        # k^2 + k: sqrt sits just under the half-integer boundary
        s.add(k * k + k)
        s.add(k * k + k + 1)
        if k > 1:
            s.add(k * k + k - 1)
    for j in range(0, 63):
        s.add(1 << j)                     # every power of two (raw)
    s.update([(1 << 62) - 1, (1 << 62) + 1, I63, I63 - 1, I63 - 2])
    for v in range(1, 51):
        s.add(v << 32)                    # integer-valued inputs 1.0..50.0
    for raw in (3 << 30, 5 << 29, 9 << 30, 7 << 28, 1 << 31, 3 << 31):
        s.add(raw)                        # dyadic spot values
    return sorted(x for x in s if 0 <= x <= I63)


def tie_boundary_search():
    """Convergent-style search for the inputs whose sqrt sits closest to a
    half-integer output grid point: for a log sweep of output integer
    parts j, the ideal input is (j + 1/2)^2 / 2^32; test the neighboring
    integers and keep the record minima."""
    best = []  # (d, m)
    j = 1.0
    seen = set()
    while j < (1 << 47):
        base = (4 * int(j) * int(j) + 4 * int(j) + 1) >> 34  # ~= (j+.5)^2/2^32
        for m in (base - 1, base, base + 1, base + 2):
            if m < 1 or m in seen or m > I63:
                continue
            seen.add(m)
            s = ref(m)
            d = abs(s - mpf(int(s)) - mpf('0.5'))
            best.append((d, m))
        j = max(j * 1.05, j + 1)
    best.sort()
    return best


def grids():
    g = set()
    for _ in range(256):                  # uniform over the whole domain
        g.add(random.randint(1, I63))
    for _ in range(128):                  # dense small-magnitude region
        g.add(random.randint(1, (1 << 32) - 1))
    for _ in range(128):                  # neighbors of random squares
        k = random.randint(1, 3037000499)
        d = random.randint(-3, 3)
        g.add(max(1, k * k + d))
    return sorted(g)


# ------------------------------------------------------------------ emit --

HEADER = """// ==== sqrt section (generated by codegen/gen_sqrt.py) -- DO NOT EDIT ====
// Golden vectors + audit table for `sqrt`. The Rust core squares the
// fixed-point input up to the exact 96-bit integer N = raw * 2^32, runs a
// 48-step restoring digit-by-digit square root (shifts/subtracts/compares
// only) and rounds half-up on the exact remainder. A tie would require
// N - root^2 == root + 1/4: impossible for integers, so the result is the
// nearest representable value (correctly rounded, < 0.5 ulp) for every
// input. Every expectation below was recomputed from that exact integer
// spec with math.isqrt and cross-checked against a 60-digit mpmath
// reference. Regenerate with: SWMATH_OUT=<repo> python3 codegen/gen_sqrt.py
"""

TESTS = """
#[test]
fn golden_exact_sqrt() {
    for &(x, want) in GOLDEN_SQRT {
        assert_eq!(sqrt(Fix::from_raw(x)).raw(), want, "sqrt raw mismatch for {x}");
    }
    // exact corner cases
    assert_eq!(sqrt(Fix::ZERO), Fix::ZERO);
    assert_eq!(sqrt(Fix::ONE), Fix::ONE);
    // negative inputs saturate at the limit from above: zero
    assert_eq!(sqrt(Fix::from_raw(-1)), Fix::ZERO);
    assert_eq!(sqrt(Fix::MIN), Fix::ZERO);
}

#[test]
fn accuracy_audit_sqrt() {
    // the stored ulp count follows the exp/log convention (absolute for
    // |result| <= 1, relative above); the correctly-rounded bound < 0.5
    // absolute ulp is asserted by the generator for every row
    let mut mu = 0u32;
    for &(x, r, u) in AUDIT_SQRT {
        assert_eq!(sqrt(Fix::from_raw(x)).raw(), r);
        mu = mu.max(u);
    }
    assert!(mu <= 1, "sqrt ulp {mu} exceeds bound");
}

#[test]
fn sqrt_roundtrip_bound() {
    // first-order exact bound: |y^2 - x*2^32| <= y for y = sqrt(x) rounded
    for &(x, want) in GOLDEN_SQRT {
        if x < 0 { continue; }
        let y = want as u64 as u128;
        let n = (x as u64 as u128) << 32;
        let y2 = y * y;
        assert!(y2 <= n + y && y2 + y >= n, "roundtrip bound broken for {x}");
    }
}
"""


def fmt_i(v):
    return str(v)  # plain decimal like every other table


def build_section(golden, audit):
    lines = [HEADER]
    lines.append("/// (input_raw, expected_raw) pairs, exact equality required.")
    lines.append("static GOLDEN_SQRT: &[(i64, i64)] = &[")
    for m, out in golden:
        lines.append(f"    ({fmt_i(m)}, {fmt_i(out)}),")
    lines.append("];")
    lines.append("")
    lines.append("/// (input_raw, expected_raw, ulps) audit rows over the tie-boundary")
    lines.append("/// adversarial set and the structured specials.")
    lines.append("static AUDIT_SQRT: &[(i64, i64, u32)] = &[")
    for m, out, u in audit:
        lines.append(f"    ({fmt_i(m)}, {fmt_i(out)}, {u}),")
    lines.append("];")
    lines.append(TESTS)
    return "\n".join(lines)


BEGIN = "// ==== sqrt section (generated by codegen/gen_sqrt.py) -- DO NOT EDIT ===="
END = "// ==== sqrt section end ===="


def splice(golden_rs, section):
    if BEGIN in golden_rs and END in golden_rs:
        pre = golden_rs.split(BEGIN)[0]
        post = golden_rs.split(END)[1]
        return pre + section.rstrip("\n") + "\n" + END + post
    return golden_rs.rstrip("\n") + "\n\n" + section.rstrip("\n") + "\n" + END + "\n"


def patch_headers(text):
    text = text.replace(
        "// Generated by codegen/gen_sin_coeffs.py -- do not edit by hand.",
        "// Generated by codegen/gen_sin_coeffs.py + codegen/gen_sqrt.py (sqrt"
        "\n// section) -- do not edit by hand.",
        1,
    )
    text = text.replace(
        "//! (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`)",
        "//! (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`,",
        1,
    ).replace(
        "//! for the raw",
        "//! `sqrt`) for the raw",
        1,
    )
    text = text.replace(
        "use swmath::{acos, asin, atan, atan2, cos, exp, log, sin, tan, Fix};",
        "use swmath::{acos, asin, atan, atan2, cos, exp, log, sin, sqrt, tan, Fix};",
        1,
    )
    return text


def main():
    path = os.path.join(OUT, "tests", "golden.rs")
    with open(path) as f:
        golden_rs = f.read()

    sp = specials()
    gd = grids()
    tb = tie_boundary_search()
    record_d, record_m = tb[0]
    adversarial = [m for _, m in tb[:24]]

    golden_pts = sorted(set(sp) | set(gd) | set(adversarial))
    # structured audit rows: the adversarial tie-boundary set plus a spread
    # over powers of two, the tie family, square neighbors, extremes and
    # integer-valued inputs
    audit_set = set(adversarial)
    audit_set |= {1 << j for j in range(0, 63, 3)}
    audit_set |= {v << 32 for v in (1, 2, 3, 4, 5, 9, 16, 25, 36, 49, 50)}
    audit_set |= {k * k + k for k in (1, 2, 3, 5, 9, 100, 12345, 65535,
                                      1 << 20, 1 << 30, 3037000499)}
    audit_set |= {k * k + d for k in (2, 12345, 3037000499) for d in (-1, 1)}
    audit_set |= {I63, I63 - 1, I63 - 2, 1, 2, 3}
    audit_pts = sorted(audit_set)

    max_err = mpf(0)
    golden = []
    for m in golden_pts:
        out = spec_sqrt(m)
        err = abs(mpf(out) - ref(m))
        if err >= mpf('0.5'):
            print(f"FATAL: m = {m} violates the correctly-rounded bound: {err}")
            sys.exit(1)
        max_err = max(max_err, err)
        golden.append((m, out))

    audit = []
    for m in audit_pts:
        out = spec_sqrt(m)
        u = audit_row(m)
        if u is None:
            print(f"FATAL: audit row m = {m} failed the audit contract")
            sys.exit(1)
        audit.append((m, out, u))

    section = build_section(golden, audit)
    new_rs = patch_headers(splice(golden_rs, section))
    with open(path, "w") as f:
        f.write(new_rs)

    # keep a copy of this generator next to gen_sin_coeffs.py, like the
    # main script does for itself
    dst = os.path.join(OUT, "codegen", "gen_sqrt.py")
    if os.path.abspath(dst) != os.path.abspath(__file__):
        shutil.copyfile(__file__, dst)

    exact_rows = sum(1 for _, u in [(m, audit_row(m)) for m in audit_pts] if u == 0)
    print(f"golden vectors: {len(golden)}  audit rows: {len(audit)} "
          f"({exact_rows} exact)")
    print(f"max |err| over golden set: {max_err} ulps "
          f"(correctly-rounded bound: 0.5)")
    print(f"closest tie approach: {record_d} ulps at m = {record_m}")
    print(f"--- doctest / README candidate values ---")
    for label, m in [("sqrt(2.0)", 1 << 33), ("sqrt(0.5)", 1 << 31),
                     ("sqrt(Fix::MAX)", I63), ("sqrt(9.0)", 9 << 32),
                     ("sqrt(0.25)", 1 << 30), ("sqrt(1<<40)", 1 << 40)]:
        out = spec_sqrt(m)
        print(f"  {label}: raw_in {m} -> raw {out} = {mpf(out) / A32}")


if __name__ == "__main__":
    main()
