"""Final verification pieces for M24:
1. E/K from theta constants: E/K = 1 - (pi/2K)^2 * th4''(0)/th4(0)  vs mpmath ellipe/ellipk.
2. m in {0,1} fallback formulas for wp/zeta/sigma vs ODE/pole invariants.
3. Cubic root solver (trig method) for 4t^3-g2 t-g3 = 0, three real roots.
"""
from mpmath import mp, mpf, mpc
from mpmath import (ellipk, ellipe, ellipfun, jtheta, quad, exp as mexp,
                    sqrt as msqrt, acos as macos, cos as mcos, sin as msin,
                    diff as mdiff)

mp.dps = 40


def check_e_over_k():
    print("== E/K via theta constants ==")
    ok = True
    for m in [mpf("0.001"), mpf("0.1"), mpf("0.5"), mpf("0.9"), mpf("0.999999999")]:
        K = ellipk(m)
        q = mexp(-mp.pi * ellipk(1 - m) / K)
        th4 = lambda vv: jtheta(4, vv, q)
        th4pp0 = mdiff(lambda x: mdiff(lambda y: th4(y), x), mpf(0))
        r = 1 - (mp.pi / (2 * K))**2 * th4pp0 / th4(mpf(0))
        ref = ellipe(m) / K
        err = abs(r - ref) / ref
        ok = ok and err < mpf(10) ** (-25)
        print(f"  m={mp.nstr(m, 12)}  theta={mp.nstr(r, 20)}  ref={mp.nstr(ref, 20)} "
              f"err={mp.nstr(err, 3)}")
    print("  OK" if ok else "  BAD")


def check_degenerate():
    print("== m=0 and m=1 fallbacks (invariants: ODE, pole, sigma'/sigma=zeta) ==")
    for mcase in [0, 1]:
        # valid root triples summing to zero:
        #   m=0: e2=e3=-a, e1=2a        (double root at the two smaller)
        #   m=1: e1=e2=b,  e3=-2b       (double root at the two larger)
        # dn(u,1) = sech(u);  q = cn dn/sn = sech^2/tanh = 1/(sinh cosh)
        if mcase == 0:
            e1, e2, e3 = mpf("2"), mpf("-1"), mpf("-1")
        else:
            e1, e2, e3 = mpf("1"), mpf("1"), mpf("-2")
        D = e1 - e3
        g2 = -4 * (e1 * e2 + e2 * e3 + e3 * e1)
        g3 = 4 * e1 * e2 * e3
        for z in [mpf("0.3"), mpf("1.1"), mpf("2.5")]:
            w = msqrt(D) * z
            if mcase == 0:
                sn, cn, dn = msin(w), mcos(w), mpf(1)
                Einc = w
            else:
                sn, cn, dn = mp.tanh(w), 1 / mp.cosh(w), 1 / mp.cosh(w)
                Einc = mp.tanh(w)
            wp = e3 + D / sn**2
            zeta = -e3 * z + msqrt(D) * (Einc - w + cn * dn / sn)
            def zeta_of(t, e3=e3, D=D, mcase=mcase):
                wt = msqrt(D) * t
                if mcase == 0:
                    return -e3 * t + msqrt(D) * (mcos(wt) / msin(wt))
                return -e3 * t + msqrt(D) * (mp.tanh(wt) - wt
                                             + 1 / (mp.sinh(wt) * mp.cosh(wt)))
            sig = z * mexp(quad(lambda t: zeta_of(t) - 1 / t, [0, z / 4, z / 2, 3 * z / 4, z]))
            dwp = mdiff(lambda t: e3 + D / (msin(msqrt(D) * t)**2 if mcase == 0
                                            else mp.tanh(msqrt(D) * t)**2), z)
            ode = dwp**2 - (4 * wp**3 - g2 * wp - g3)
            dz = mdiff(zeta_of, z)
            print(f"  m={mcase} z={z}: wp={mp.nstr(wp, 12)} ode={mp.nstr(ode / max(1, abs(wp)), 3)}"
                  f"  zeta' + wp = {mp.nstr(dz + wp, 3)}  sig={mp.nstr(sig, 12)}")


def check_cubic():
    print("== cubic solver 4t^3 - g2 t - g3 (trig method) ==")
    from mpmath import polyroots
    ok = True
    for g2, g3 in [(mpf("0.7"), mpf("-0.05")), (mpf(1), mpf(0)), (mpf("2.4"), mpf("0.5")),
                   (mpf("0.05"), mpf("0.001")), (mpf("12"), mpf("16")), (mpf("3"), mpf("1"))]:
        disc = g2**3 - 27 * g3**2
        if disc <= 0:
            print(f"  g2={g2} g3={g3}: skipped (disc<=0)")
            continue
        # trig method: t_k = 2 sqrt(g2/12) cos((1/3) acos(3 g3 sqrt(3/g2^3) /2 ... )
        # standard: for 4t^3 - g2 t - g3 = 0: t = 2 sqrt(g2/12) cos(phi/3 - 2 pi k/3),
        # cos(phi) = (3 g3 / g2) sqrt(3 / g2)   [verify numerically]
        phi = macos((3 * g3 / g2) * msqrt(3 / g2))
        ts = []
        for k in range(3):
            ts.append(2 * msqrt(g2 / 12) * mcos(phi / 3 - 2 * mp.pi * k / 3))
        ts = sorted(ts, reverse=True)
        ref = sorted((mpc(x) for x in polyroots([4, 0, -g2, -g3], maxsteps=100, extraprec=300)),
                     key=lambda t: t.real, reverse=True)
        err = max(abs(a - b) for a, b in zip(ts, ref))
        s = -4 * (ts[0] * ts[1] + ts[1] * ts[2] + ts[2] * ts[0])
        t3 = 4 * ts[0] * ts[1] * ts[2]
        ok = ok and err < mpf(10) ** (-30) and abs(s - g2) < mpf(10) ** (-30) \
            and abs(t3 - g3) < mpf(10) ** (-30)
        print(f"  g2={g2} g3={g3}: max root err={mp.nstr(err, 3)} "
              f"vieta g2 {mp.nstr(abs(s - g2), 3)} g3 {mp.nstr(abs(t3 - g3), 3)}")
    print("  OK" if ok else "  BAD")


if __name__ == "__main__":
    check_e_over_k()
    check_degenerate()
    check_cubic()
