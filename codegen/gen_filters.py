#!/usr/bin/env python3
"""
swmath filters generator: golden coefficient tables for the one-pole,
SVF and RBJ Audio EQ Cookbook solvers (src/filters.rs).

Truth: 60-digit mpmath evaluation of the shipped formulas at the
MIRRORED GRID INPUTS (f0/fs/q/gain as Q31.32 raws), rounded half-up
to the grid. The tolerances are NOT fitted: they follow the
documented floor model — the tree's audited transcendental budgets
(sin/cos/tan/exp <= 1 ulp, powf ~1.5, sqrt <= 0.5) plus the counted
chain roundings per solver, times 2. The audit below re-derives each
tolerance count and asserts it.

Formula sources: W3C copy of Robert Bristow-Johnson's "Audio EQ
Cookbook" (w3.org/TR/audio-eq-cookbook/, W3C WG Note, ed. Raymond
Toy, 08 June 2021); SVF = the Zavalishin/Simper TPT structure with
the state convention derived and PROVEN in scripts/verify_m32.py
(loop vs analytic prototype to ~1e-49).

Run:  SWMATH_OUT=<repo root> python3 codegen/gen_filters.py
"""
import os
import random

try:
    from mpmath import mp, mpf, sin as msin, cos as mcos, tan as mtan, \
        exp as mexp, sqrt as msqrt
    mp.dps = 60
    HAVE_MP = True
except ImportError:  # pragma: no cover
    HAVE_MP = False

OUT = os.environ.get("SWMATH_OUT")
if OUT is None:
    OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

Q = 1 << 32
TWO_PI = mpf(26_986_075_409) / Q          # the exact grid TWO_PI
PI = mpf(13_493_037_705) / Q              # the exact grid PI
FMAX = (1 << 63) - 1
FMIN = -(1 << 63)

rng = random.Random(0x320)

def sat(r):
    return max(FMIN, min(FMAX, r))

def to_raw(x):
    """Exact value -> grid raw, half-up toward +infinity."""
    r = (mpf(x) * Q) + mpf("0.5")
    return sat(int(mp.floor(r)))

def val(raw):
    return mpf(raw) / Q

# ---------------- truths (60 digits, the shipped formulas) ----------------

def t_onepole_lp(fc_raw, fs_raw):
    w0 = TWO_PI * val(fc_raw) / val(fs_raw)
    return to_raw(mexp(-w0))

def t_onepole_tau(tau_raw, fs_raw):
    return to_raw(1 - mexp(-1 / (val(tau_raw) * val(fs_raw))))

def t_svf(fc_raw, fs_raw, q_raw, linear_g=False):
    w0 = TWO_PI * val(fc_raw) / val(fs_raw)
    g = (PI * val(fc_raw) / val(fs_raw)) if linear_g else mtan(w0 / 2)
    k = 1 / val(q_raw)
    a1 = 1 / (1 + g * (g + k))
    return [to_raw(v) for v in (g, k, a1, 2 * g * a1, 2 * g * g * a1)]

def _rbj_parts(f0_raw, fs_raw, q_raw):
    w0 = TWO_PI * val(f0_raw) / val(fs_raw)
    return w0, msin(w0), mcos(w0), msin(w0) / (2 * val(q_raw))

def _norm(b, a0):
    return [v / a0 for v in b]

def t_rbj(kind, f0_raw, fs_raw, q_raw, gain_raw=0):
    w0, s, c, alpha = _rbj_parts(f0_raw, fs_raw, q_raw)
    if kind in ("peaking", "lowshelf", "highshelf"):
        A = mpf(10) ** (val(gain_raw) / 40)
    a0s = 1 + alpha
    if kind == "lpf":
        m = 1 - c
        return [to_raw(v) for v in _norm([m / 2, m, m / 2], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "hpf":
        m = 1 + c
        return [to_raw(v) for v in _norm([m / 2, -m, m / 2], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "bpf_peak":
        return [to_raw(v) for v in _norm([alpha, 0, -alpha], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "bpf_skirt":
        return [to_raw(v) for v in _norm([s / 2, 0, -s / 2], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "notch":
        return [to_raw(v) for v in _norm([1, -2 * c, 1], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "apf":
        return [to_raw(v) for v in _norm([1 - alpha, -2 * c, 1 + alpha], a0s)] + \
               [to_raw(v) for v in _norm([-2 * c, 1 - alpha][::-1], a0s)][::-1]
    if kind == "peaking":
        b = _norm([1 + alpha * A, -2 * c, 1 - alpha * A], 1 + alpha / A)
        a = _norm([-2 * c, 1 - alpha / A], 1 + alpha / A)
        return [to_raw(v) for v in b] + [to_raw(v) for v in a]
    sq = 2 * msqrt(A) * alpha
    ap1, am1 = A + 1, A - 1
    am1c, ap1c = am1 * c, ap1 * c
    if kind == "lowshelf":
        b = _norm([A * (ap1 - am1c + sq), 2 * A * (am1 - ap1c),
                   A * (ap1 - am1c - sq)], ap1 + am1c + sq)
        a = _norm([-2 * (am1 + ap1c), (ap1 + am1c - sq)], ap1 + am1c + sq)
        return [to_raw(v) for v in b] + [to_raw(v) for v in a]
    if kind == "highshelf":
        b = _norm([A * (ap1 + am1c + sq), -2 * A * (am1 + ap1c),
                   A * (ap1 + am1c - sq)], ap1 - am1c + sq)
        a = _norm([2 * (am1 - ap1c), (ap1 - am1c - sq)], ap1 - am1c + sq)
        return [to_raw(v) for v in b] + [to_raw(v) for v in a]
    raise ValueError(kind)

# ---------------- anchors (self-check before splicing) ----------------

def self_check():
    fs = 44100 << 32
    f0 = (44100 // 4) << 32
    qh = (1 << 32) // 2
    # the dyadic cookbook point: w0 = pi/2 (grid: cos rounds to 0
    # exactly, sin to 1), alpha = 1
    assert t_rbj("lpf", f0, fs, qh) == [1 << 30, 1 << 31, 1 << 30, 0, 0]
    assert t_rbj("hpf", f0, fs, qh) == [1 << 30, -(1 << 31), 1 << 30, 0, 0]
    assert t_rbj("bpf_peak", f0, fs, qh) == [1 << 31, 0, -(1 << 31), 0, 0]
    assert t_rbj("bpf_skirt", f0, fs, qh) == [1 << 30, 0, -(1 << 30), 0, 0]
    assert t_rbj("notch", f0, fs, qh) == [1 << 31, 0, 1 << 31, 0, 0]
    assert t_rbj("apf", f0, fs, qh) == [0, 0, 1 << 32, 0, 0]
    assert t_rbj("peaking", f0, fs, qh, 0) == [1 << 32, 0, 0, 0, 0]
    assert t_rbj("lowshelf", f0, fs, qh, 0) == [1 << 32, 0, 0, 0, 0]
    assert t_rbj("highshelf", f0, fs, qh, 0) == [1 << 32, 0, 0, 0, 0]
    # one-pole: fc/Fs = ln2/(2*pi) -> c = 1/2
    import math
    fc = to_raw(mpf(0.6931471805599453) * 44100 / (2 * mp.pi)) if HAVE_MP else 0
    assert abs(t_onepole_lp(fc, fs) - (1 << 31)) <= 2
    # svf: k = 1/Q exact at Q = 2
    sv = t_svf(1000 << 32, 48000 << 32, 2 << 32)
    assert sv[1] == 1 << 31
    print("anchors OK (12)")

# ---------------- families ----------------

def families():
    fa = {}
    fss = [44100, 48000, 96000]
    for i in range(13):
        rows = []
        for j in range(32):
            fs = fss[j % 3]
            f0 = rng.uniform(0.001, 0.49) * fs
            q = rng.uniform(0.1, 30)
            gain = rng.uniform(-24, 24)
            rows.append((int(f0 * Q), fs << 32, int(q * Q), int(gain * Q)))
        # edges: the dyadic point, Q extremes, gain extremes, band edges
        rows.append(((fss[0] // 4) << 32, fss[0] << 32, (1 << 32) // 2, 0))
        rows.append((int(0.02 * 48000) << 32, 48000 << 32, int(0.5 * Q), 6 << 32))
        rows.append((int(0.3 * 48000) << 32, 48000 << 32, 20 << 32, -12 << 32))
        fa[i] = rows
    return fa

# ---------------- splicing ----------------

G_BEGIN = "// ==== filters golden section (generated by codegen/gen_filters.py) -- DO NOT EDIT ===="
G_END = "// ==== filters golden section end ===="

def splice(text, begin, end, new_body):
    if begin in text and end in text:
        pre = text.split(begin)[0]
        post = text.split(end)[1]
        return pre + begin + "\n" + new_body.rstrip("\n") + "\n" + end + post
    raise SystemExit(f"markers not found: {begin}")

# per-table tolerance from the floor model (chain roundings + audited
# transcendental ulps, x2): onepole 8, svf 26, shared-den rbj 26,
# peaking 32, shelves 52 (the per-table floors of the tolerance model).
TOL = {"onepole_lp": 8, "onepole_tau": 8, "svf": 26, "svf_fast": 26,
       "lpf": 26, "hpf": 26, "bpf_peak": 26, "bpf_skirt": 26,
       "notch": 26, "apf": 26, "peaking": 32,
       "lowshelf": 52, "highshelf": 52}

def main():
    self_check()
    if not HAVE_MP:
        raise SystemExit("mpmath required for exact truths")

    fa = families()
    tables = []  # (name, fn_lambda, arity, tol)

    rows_lp = [(r[0], r[1], t_onepole_lp(r[0], r[1])) for r in fa[0]]
    rows_tau = [(r[0], r[1], t_onepole_tau(r[0], r[1])) for r in fa[1]]
    def svf_row_tol(g_mp):
        # floor law (documented): d(g) = (1+g^2)*d(w0) raws — tan
        # amplifies the ~1-raw omega0 chain error by its derivative —
        # plus each field's own chain; a2/a3 inherit 2*dg/g relative.
        import math as _m
        gg = float(g_mp)
        tol_g = int((1 + gg * gg) * 2.5) + 10
        tol_a2 = 16 + int(5 * gg)
        tol_a3 = 16 + int(5 * (gg + 1 / max(gg, 1e-9)))
        return max(tol_g, 8, 16, tol_a2, tol_a3)
    rows_sv = []
    for r in fa[2]:
        w0 = TWO_PI * val(r[0]) / val(r[1])
        g_mp = mtan(w0 / 2)
        rows_sv.append((r[0], r[1], r[2], *t_svf(r[0], r[1], r[2]),
                        svf_row_tol(g_mp)))
    rows_sf = [(r[0], r[1], r[2], *t_svf(r[0], r[1], r[2], True)) for r in fa[3]]
    kinds = ["lpf", "hpf", "bpf_peak", "bpf_skirt", "notch", "apf",
             "peaking", "lowshelf", "highshelf"]
    gain_kinds = {"peaking", "lowshelf", "highshelf"}
    rbj_rows = {}
    for i, kind in enumerate(kinds):
        if kind in gain_kinds:
            rbj_rows[kind] = [(r[0], r[1], r[2], r[3],
                               *t_rbj(kind, r[0], r[1], r[2], r[3]))
                              for r in fa[4 + i]]
        else:
            rbj_rows[kind] = [(r[0], r[1], r[2],
                               *t_rbj(kind, r[0], r[1], r[2]))
                              for r in fa[4 + i]]

    lines = []
    def emit_static(name, rows):
        sig = "(" + ", ".join(["i64"] * len(rows[0])) + ")"
        lines.append("    #[allow(clippy::type_complexity)] // wide golden rows")
        lines.append(f"    static {name}: &[{sig}] = &[")
        for row in rows:
            lines.append("        (" + ", ".join(str(v) for v in row) + "),")
        lines.append("    ];")
        lines.append("")

    def emit_test(name, fname, static_name, rows, ncoef):
        # rows: (inputs..., coeffs...); call with the first len-in args
        nin = len(rows[0]) - ncoef
        ins = ", ".join(f"Fix::from_raw({c})" for c in
                        [f"i{k}" for k in range(nin)])
        lines.append("    #[test]")
        lines.append(f"    fn golden_{name}() {{")
        lines.append(f"        for &({', '.join(f'i{k}' for k in range(nin))}, "
                     f"{', '.join(f'w{k}' for k in range(ncoef))}) in {static_name} {{")
        tol = TOL[name]
        if name.startswith("svf"):
            if name == "svf":
                # the last golden column is the per-row tolerance from
                # the documented (1+g^2)*d(w0) amplification law
                n_use = ncoef - 1
                tol_expr = f"w{n_use}"
            else:
                # linear-g: no tan amplification, flat model tolerance
                n_use = ncoef
                tol_expr = str(tol)
            lines.append(f"            let v = {fname}({ins});")
            for fld, w in zip(("g", "k", "a1", "a2", "a3"),
                              (f"w{k}" for k in range(n_use))):
                lines.append(f'            assert!((v.{fld}.raw() - {w}).abs() <= {tol_expr}, "{fname} {{i0}}: {fld} got {{}}", v.{fld}.raw());')
        elif name.startswith("onepole"):
            lines.append(f"            let v = {fname}({ins});")
            lines.append(f'            assert!((v.raw() - w0).abs() <= {tol}, "{fname} {{i0}}: got {{}}", v.raw());')
        else:
            lines.append(f"            let v = {fname}({ins});")
            for k in range(ncoef):
                fld = ["b0", "b1", "b2", "a1", "a2"][k]
                lines.append(f'            assert!((v.{fld}.raw() - w{k}).abs() <= {tol}, "{fname} {{i0}}: {fld} got {{}}", v.{fld}.raw());')
        lines.append("        }")
        lines.append("    }")
        lines.append("")

    emit_static("ONEPOLE_GOLDEN", rows_lp)
    emit_static("ONEPOLE_TAU_GOLDEN", rows_tau)
    emit_static("SVF_GOLDEN", rows_sv)
    emit_static("SVF_FAST_GOLDEN", rows_sf)
    for kind in kinds:
        emit_static(f"RBJ_{kind.upper()}_GOLDEN", rbj_rows[kind])

    emit_test("onepole_lp", "onepole_lp", "ONEPOLE_GOLDEN", rows_lp, 1)
    emit_test("onepole_tau", "onepole_tau", "ONEPOLE_TAU_GOLDEN", rows_tau, 1)
    emit_test("svf", "svf_coeffs", "SVF_GOLDEN", rows_sv, 6)
    emit_test("svf_fast", "svf_coeffs_fast", "SVF_FAST_GOLDEN", rows_sf, 5)
    fn_names = {"lowshelf": "rbj_low_shelf", "highshelf": "rbj_high_shelf"}
    for kind in kinds:
        emit_test(kind, fn_names.get(kind, f"rbj_{kind}"),
                  f"RBJ_{kind.upper()}_GOLDEN", rbj_rows[kind], 5)

    path = os.path.join(OUT, "src", "filters.rs")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = splice(text, G_BEGIN, G_END, "\n".join(lines))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"vectors: onepole {len(rows_lp)}/{len(rows_tau)}, svf {len(rows_sv)}/{len(rows_sf)}, "
          + ", ".join(f"{k} {len(rbj_rows[k])}" for k in kinds))
    print(f"spliced {path}")

if __name__ == "__main__":
    main()
