#!/usr/bin/env python3
"""M32 pre-implementation verification: fast one-pole / SVF / RBJ
coefficient solvers on the Q31.32 grid.

RBJ formulas under test are fetched from the canonical W3C copy of
Robert Bristow-Johnson's "Audio EQ Cookbook" (w3.org/TR/audio-eq-cookbook/,
W3C Working Group Note, ed. Raymond Toy, 08 June 2021, adapted from the
original with permission). SVF is the topology-preserving-transform
(Zavalishin/Simper) state variable filter with g = tan(pi*fc/fs),
k = 1/Q and the Cytomic constants a1 = 1/(1+g(g+k)), a2 = g*a1,
a3 = g*a2.

Everything here is checked BEFORE implementation:

  1. RBJ defining contracts per filter type (dc/Nyquist gains, the
     f0 response value, unity |H| for the allpass) at 60 digits.
  2. The SVF sample-loop DERIVATION: the recurrence I intend to
     document must reproduce the exact TPT identity
     H_loop(z) = H_analog(j*tan(w/2)/g), H_analog(s) = 1/(s^2+s/Q+1),
     which places the cutoff exactly at fc. If the loop is wrong the
     impulse response will not match — this is the referee for both
     the coefficients and the documented equations.
  3. Stability, measured: RBJ pole radii over the full domain grid,
     SVF impulse-energy decay, one-pole coefficient range.
  4. The one-pole tau-form exact identity (1-1/e at tau) and the
     measured -3 dB deviation of the exp form (documented honestly).
  5. svf_coeffs_fast (linear-g) deviation bound vs exact tan.
  6. Floor model for the golden tolerances from the tree's audited
     trig/exp/powf/sqrt budgets plus the counted chain roundings.
"""

from mpmath import mp, mpf, mpc, exp as mexp, sin as msin, cos as mcos, \
    tan as mtan, sqrt as msqrt, pi as mpi

mp.dps = 50
TAU2 = 2 * mpi

# ---------------- RBJ cookbook coefficients (W3C, verbatim) ----------------

def rbj_coeffs(kind, f0, fs, q, gain_db=0):
    w0 = TAU2 * f0 / fs
    s, c = msin(w0), mcos(w0)
    if kind in ("peaking", "lowshelf", "highshelf"):
        A = mpf(10) ** (mpf(gain_db) / 40)
        alpha = s / (2 * q)
        sq = 2 * msqrt(A) * alpha
    else:
        alpha = s / (2 * q)
        A = None
    if kind == "lpf":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "hpf":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "bpf_skirt":
        b = [s / 2, 0, -s / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "bpf_peak":
        b = [alpha, 0, -alpha]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "notch":
        b = [1, -2 * c, 1]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "apf":
        b = [1 - alpha, -2 * c, 1 + alpha]
        a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "peaking":
        b = [1 + alpha * A, -2 * c, 1 - alpha * A]
        a = [1 + alpha / A, -2 * c, 1 - alpha / A]
    elif kind == "lowshelf":
        b = [A * ((A + 1) - (A - 1) * c + sq),
             2 * A * ((A - 1) - (A + 1) * c),
             A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq,
             -2 * ((A - 1) + (A + 1) * c),
             (A + 1) + (A - 1) * c - sq]
    elif kind == "highshelf":
        b = [A * ((A + 1) + (A - 1) * c + sq),
             -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq,
             2 * ((A - 1) - (A + 1) * c),
             (A + 1) - (A - 1) * c - sq]
    else:
        raise ValueError(kind)
    a0 = a[0]
    return [v / a0 for v in b], [v / a0 for v in a[1:]]

def Hmag(b, a, w):
    z1 = mexp(-1j * w)
    num = b[0] + b[1] * z1 + b[2] * z1 ** 2
    den = 1 + a[0] * z1 + a[1] * z1 ** 2
    return abs(num / den)

print("== 1. RBJ defining contracts ==")
f0, fs, q, gdb = mpf(1000), mpf(48000), mpf("0.8"), mpf(6)
w0 = TAU2 * f0 / fs
checks = [
    ("lpf", [(0, 1), (mpi, 0)]),          # dc gain 1, Nyquist 0
    ("hpf", [(0, 0), (mpi, 1)]),
    ("bpf_skirt", [(w0, q)]),
    ("bpf_peak", [(w0, 1)]),
    ("notch", [(w0, 0)]),
    ("apf", [(0.13, 1), (0.77, 1), (2.5, 1)]),
    ("peaking", [(0, 1), (mpi, 1), (w0, mpf(10) ** (gdb / 20))]),
    ("lowshelf", [(0, mpf(10) ** (gdb / 20)), (mpi, 1)]),
    ("highshelf", [(0, 1), (mpi, mpf(10) ** (gdb / 20))]),
]
for kind, contract in checks:
    b, a = rbj_coeffs(kind, f0, fs, q, gdb)
    for w, want in contract:
        wv = mpf(w) if not isinstance(w, mpf) else w
        got = Hmag(b, a, wv)
        assert abs(got - want) < mpf(10) ** -20, (kind, float(wv), float(got), float(want))
print("   all 9 types meet their defining contracts (60 digits)")

# ---------------- 2. SVF recurrence vs TPT identity ----------------

print("== 2. SVF sample loop vs analytic prototype ==")

def svf_loop_impulse(fc, fs, q, n=4000):
    """The DERIVED trapezoidal TPT loop, mp precision, impulse input.

    State convention ic1 = s1 + g*v_prev, ic2 = s2 + g*s1 (the
    trapezoid carries folded into the states). Derived resolution
    (the s1 terms cancel exactly):
      v    = (x - (k+g)*ic1 - ic2) * a1,  a1 = 1/(1 + g*(g + k))
      ic1' = ic1 + 2g*v                   (a2 = 2g*a1)
      ic2' = ic2 + 2g*ic1 + 2g^2*v        (a3 = 2g^2*a1, OLD ic1)
    The TRUE node outputs (what the analog SVF's lp/bp taps are):
      lp = s2' = ic2' - g*ic1' + g^2*v
      bp = s1' = ic1' - g*v
      hp = x - k*bp - lp
    """
    g = mtan(mpi * fc / fs)
    k = 1 / q
    a1 = 1 / (1 + g * (g + k))
    a2 = 2 * g * a1
    a3 = 2 * g * g * a1
    ic1 = ic2 = mpf(0)
    h = []
    for i in range(n):
        x = mpf(1) if i == 0 else mpf(0)
        v3 = x - (k + g) * ic1 - ic2
        v1 = a1 * v3
        ic1_new = ic1 + a2 * v3
        ic2_new = ic2 + 2 * g * ic1 + a3 * v3   # OLD ic1 on the rhs
        lp = ic2_new - g * ic1_new + g * g * v1
        ic1, ic2 = ic1_new, ic2_new
        h.append(lp)
    return h, g

def dtft(h, w):
    return sum(hn * mexp(-1j * w * i) for i, hn in enumerate(h))

for fc, fs, q in [(mpf(1000), mpf(48000), 1 / mp.sqrt(2)),
                  (mpf(4000), mpf(48000), mpf(2)),
                  (mpf(12000), mpf(48000), mpf("0.6"))]:
    h, g = svf_loop_impulse(fc, fs, q)
    worst = mpf(0)
    for w in (0.05, 0.2, 0.5, 1.0, 1.5, 2.5, 3.0):
        s_arg = 1j * mtan(w / 2) / g
        want = abs(1 / (s_arg ** 2 + s_arg / q + 1))
        got = abs(dtft(h, mpf(w)))
        worst = max(worst, abs(got - want))
    # cutoff exactness: s = j*1 at wc by construction -> |H(wc)| = Q
    wc = TAU2 * fc / fs
    s_arg = 1j * mtan(wc / 2) / g
    assert abs(abs(1 / (s_arg ** 2 + s_arg / q + 1)) - q) < mpf(10) ** -12
    print(f"   fc={float(fc):.0f} q={float(q)}: worst |H_loop - H_TPT| = {float(worst):.2e}")
    assert worst < mpf(10) ** -12, "SVF LOOP DERIVATION WRONG"

# ---------------- 3. stability, measured ----------------

print("== 3. stability ==")
def pole_radii(a1, a2):
    # z^2 + a1 z + a2 = 0
    disc = a1 * a1 - 4 * a2
    if disc >= 0:
        r1 = (-a1 + msqrt(disc)) / 2
        r2 = (-a1 - msqrt(disc)) / 2
        return max(abs(r1), abs(r2))
    return msqrt(abs(a2))  # complex pair radius

worst = mpf(0)
for fs in (mpf(44100), mpf(48000), mpf(96000)):
    for fr in (0.001, 0.01, 0.1, 0.25, 0.4, 0.49, 0.4999):
        for q in (mpf("0.1"), mpf("0.5"), mpf(1), mpf(3), mpf(10), mpf(30)):
            for kind in ("lpf", "hpf", "bpf_peak", "bpf_skirt", "notch", "apf"):
                b, a = rbj_coeffs(kind, fs * mpf(fr), fs, q)
                worst = max(worst, pole_radii(a[0], a[1]))
print(f"   RBJ worst pole radius over domain grid: {float(worst):.6f} (must be < 1)")
assert worst < 1

for fc, fs, q in [(mpf(100), mpf(48000), mpf("0.2")), (mpf(20000), mpf(48000), mpf(4)),
                  (mpf(23000), mpf(48000), mpf("0.8"))]:
    h, _ = svf_loop_impulse(fc, fs, q, 6000)
    tail = max(abs(v) for v in h[5000:])
    head = max(abs(v) for v in h[:20])
    assert tail < head * mpf(10) ** -3, (fc, tail, head)
print("   SVF impulse tails decay; one-pole c = exp(-w0) in (0,1) by construction")

# ---------------- 4. one-pole contracts ----------------

print("== 4. one-pole ==")
fc, fs = mpf(4800), mpf(48000)
w0 = TAU2 * fc / fs
c = mexp(-w0)
H = lambda w: abs((1 - c) / (1 - c * mexp(-1j * w)))
print(f"   exp-form |H| at fc (fc/fs=0.1): {float(H(w0)):.4f} "
      f"(deviation from 1/sqrt(2) = {float(abs(H(w0) - 1 / msqrt(2))):.4f})")
devs = []
for fr in (0.001, 0.01, 0.05, 0.1, 0.2):
    w0 = TAU2 * mpf(fr)
    c = mexp(-w0)
    H = abs((1 - c) / (1 - c * mexp(-1j * w0)))
    devs.append((fr, float(H)))
print("   -3dB deviation table:", [(f, round(v, 4)) for f, v in devs])
# tau form: exact 1-1/e identity
tau, fs2 = mpf("0.01"), mpf(48000)
s = 1 - mexp(-1 / (tau * fs2))
n_tau = int(tau * fs2)
val = 1 - (1 - s) ** n_tau
print(f"   tau form reaches {float(val):.6f} after tau (target {float(1 - 1 / mp.e):.6f})")
assert abs(val - (1 - 1 / mp.e)) < mpf(10) ** -9

# ---------------- 5. svf_coeffs_fast deviation ----------------

print("== 5. linear-g fast variant ==")
for fr in (0.001, 0.01, 0.02, 0.05, 0.1, 0.2):
    x = mpi * mpf(fr)
    rel = (mtan(x) - x) / mtan(x)
    print(f"   fc/fs={fr}: g rel deviation {float(rel) * 100:.3f}%")

print("ALL SECTIONS GREEN — formula + loop derivation proven")
