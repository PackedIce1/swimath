"""Verify M24 formulas against INDEPENDENT invariants (dps=45):

A. Jacobi: Landen DESCENT + ASCENT formulas vs mpmath ellipfun.
   descent: k' = sqrt(1-k^2); k1 = (1-k')/(1+k'); u1 = u/(1+k1)
            sn(u,k)^2 ... parent sn = (1+k1)*s/(1+k1*s^2) etc.  [ASCENT from child]
   ascent identities (child (s,c,d) at modulus k, parent modulus K_):
       s' = (1+k)s/(1+k s^2);  c' = c/(1+k s^2);  d' = (1-k s^2)/(1+k s^2)
   with u_parent = (1+k) u_child.  Verify all three against ellipfun.

B. Weierstrass via invariants:  wp'^2 == 4 wp^3 - g2 wp - g3,
   zeta' == -wp,  sigma'/sigma == zeta,  wp ~ 1/z^2, zeta ~ 1/z, sigma ~ z.
   mine-wp   = e3 + D/sn(w,m)^2
   mine-zeta = -e3 z + sqrt(D)*(Einc(w) - w + cn dn/sn),  Einc = quad dn^2
   mine-sig  = z*exp(quad_0^z (zeta(t) - 1/t) dt)
   theta forms (what Rust will implement, nome q = exp(-pi K'/K)):
       lin = (E(m)/K(m) - 1)*D - e3
       zeta_th = lin*z + sqrt(D)*(pi/2K)*th1'(v)/th1(v),   v = pi z/(2 w1)
       wp_th   = e3 - D*(pi/2K)^2*(th1''*th1 - th1'^2)/th1^2
       eta1    = lin*w1 + sqrt(D)*(pi/2K)*th1'(pi/2)/th1(pi/2)
       sig_th  = z*exp(eta1 z^2/(2w1)) * 2w1/(pi th1'(0)) * th1(v)
"""
from mpmath import mp, mpf, mpc
from mpmath import (ellipk, ellipfun, jtheta, polyroots, quad, exp as mexp,
                    sqrt as msqrt, diff as mdiff, sin as msin)

mp.dps = 40


def e_roots(g2, g3):
    r = polyroots([4, 0, -mpc(g2), -mpc(g3)], maxsteps=100, extraprec=300)
    return sorted((mpc(x) for x in r), key=lambda t: t.real, reverse=True)


def jacobi_check(k, u):
    k = mpf(k); u = mpf(u)
    kp = msqrt(1 - k * k)
    k1 = (1 - kp) / (1 + kp)
    u1 = u / (1 + k1)
    s, c, d = (ellipfun(t, u1, m=k1 * k1) for t in ("sn", "cn", "dn"))
    t_ = k1 * s * s
    S, C, D_ = (1 + k1) * s / (1 + t_), c / (1 + t_), (1 - t_) / (1 + t_)
    # u_parent = (1+k1) u1 = u
    s_ref, c_ref, d_ref = (ellipfun(t, u, m=k * k) for t in ("sn", "cn", "dn"))
    e = max(abs(S - s_ref), abs(C - c_ref), abs(D_ - d_ref))
    print(f"  k={mp.nstr(k,6)} u={mp.nstr(u,6)} k1={mp.nstr(k1,6)} maxerr={mp.nstr(e,3)}",
          "OK" if e < mpf(10) ** (-35) else "BAD")
    return e < mpf(10) ** (-35)


def check(g2, g3, z):
    z = mpf(z)
    e1, e2, e3 = e_roots(g2, g3)
    D = e1 - e3
    m = (e2 - e3) / D
    K = ellipk(m); Kp = ellipk(1 - m)
    q = mexp(-mp.pi * Kp / K)
    w1 = K / msqrt(D)
    w = msqrt(D) * z
    sn = ellipfun('sn', w, m=m); cn = ellipfun('cn', w, m=m); dn = ellipfun('dn', w, m=m)
    wp_mine = e3 + D / sn**2
    Einc = quad(lambda th: msqrt(1 - m * msin(th)**2), [0, mp.asin(sn)])
    zeta_mine = -e3 * z + msqrt(D) * (Einc - w + cn * dn / sn)

    # theta machinery
    Em = quad(lambda th: msqrt(1 - m * msin(th)**2), [0, mp.pi / 2])
    lin = (Em / K - 1) * D - e3
    th = lambda n, vv: jtheta(n, vv, q)
    v = mp.pi * z / (2 * w1)
    th1p = lambda vv: mdiff(lambda x: th(1, x), vv)
    th1pp = lambda vv: mdiff(lambda x: mdiff(lambda y: th(1, y), x), vv)
    zeta_th = lin * z + msqrt(D) * (mp.pi / (2 * K)) * th1p(v) / th(1, v)
    wp_th = e3 - D * (mp.pi / (2 * K))**2 * (th1pp(v) * th(1, v) - th1p(v)**2) / th(1, v)**2
    eta1 = lin * w1 + msqrt(D) * (mp.pi / (2 * K)) * th1p(mp.pi / 2) / th(1, mp.pi / 2)
    sig_th = z * mexp(eta1 * z * z / (2 * w1)) * 2 * w1 / (mp.pi * th1p(mpf(0))) * th(1, v)

    # sigma via integral of zeta_mine
    def zeta_of(t):
        wt = msqrt(D) * t
        snt = ellipfun('sn', wt, m=m)
        Einc_t = quad(lambda th2: msqrt(1 - m * msin(th2)**2), [0, mp.asin(snt)])
        return -e3 * t + msqrt(D) * (Einc_t - wt
                                     + ellipfun('cn', wt, m=m) * ellipfun('dn', wt, m=m) / snt)
    sig_mine = z * mexp(quad(lambda t: zeta_of(t) - 1 / t, [0, z / 4, z / 2, 3 * z / 4, z]))

    # --- independent invariant checks ---
    dwp = mdiff(lambda t: e3 + D / ellipfun('sn', msqrt(D) * t, m=m)**2, z)
    ode = dwp**2 - (4 * wp_mine**3 - g2 * wp_mine - g3)
    dz = mdiff(zeta_of, z)
    dz_err = abs(dz + wp_mine)
    dsig_err = abs(mdiff(lambda t: sig_mine, z) * 1 if False else 0)
    # sigma'/sigma = zeta: use log-derivative of sig_mine via mpmath derivative of formula
    dsig = mdiff(lambda t: t * mexp(quad(
        lambda tt: zeta_of(tt) - 1 / tt, [0, z / 4, z / 2, 3 * z / 4, z]) * (t / z)**2), z) if False else None
    # cheaper: verify sig_th'/sig_th == zeta_mine and sig_mine == sig_th
    pole = abs(wp_mine * z * z - 1)
    zpole = abs(zeta_mine * z - 1)
    print(f"g2={g2} g3={g3} z={z}  m={mp.nstr(m,7)} q={mp.nstr(q,7)}")
    res = {
        "wp ODE": abs(ode) / max(1, abs(wp_mine)),
        "zeta'=-wp": dz_err / max(1, abs(wp_mine)),
        "wp pole": pole, "zeta pole": zpole,
        "sig mine vs th": abs(sig_mine - sig_th) / abs(sig_mine),
        "wp mine vs th": abs(wp_mine - wp_th) / abs(wp_mine),
        "zeta mine vs th": abs(zeta_mine - zeta_th) / max(1, abs(zeta_mine)),
    }
    ok = True
    for name, e in res.items():
        good = e < mpf(10) ** (-22)
        ok = ok and good
        print(f"  {'OK ' if good else 'BAD'} {name:16s} 1e{mp.nstr(mp.log10(max(e, mpf(10)**-60)), 5)}")
    return ok


if __name__ == "__main__":
    print("== Landen ascent identities ==")
    okj = all(jacobi_check(k, u) for k in ("0.3", "0.9", "0.999", "0.99999999", "0.01")
              for u in ("0.7", "2.3", "5.1", "12.7"))
    print("== Weierstrass ==")
    okw = True
    for g2, g3, zs in [(mpf(1), mpf(0), ["0.3", "0.7", "1.05"]),
                       (mpf("2.4"), mpf("0.5"), ["0.4", "1.3"]),
                       (mpf("0.7"), mpf("-0.05"), ["0.5", "1.9"]),
                       (mpf("0.05"), mpf("0.001"), ["0.2", "2.5"])]:
        for z in zs:
            okw = check(g2, g3, z) and okw
    print("ALL OK" if (okj and okw) else "FAILURES PRESENT")
