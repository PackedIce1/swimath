from mpmath import mp, mpf, sqrt as msqrt, tanh as mtanh, cosh as mcosh, quad, exp as mexp
mp.dps = 60
b = mpf(1); e3 = -2*b; D = 3*b
z = mpf("0.3")
w = msqrt(D) * z
# closed form: sigma = z * exp(-e3 z^2/2 + ln cosh w - w^2/2 + ln(tanh w) - ln w)
F = -e3 * z * z / 2 + mp.log(mcosh(w)) - w * w / 2 + mp.log(mtanh(w)) - mp.log(w)
sig_closed = z * mexp(F)
# numerical: integrate the m=1 zeta fallback minus 1/t with the singular part
# handled EXACTLY (subtract the 1/t analytically):
# zeta - 1/t = -e3 t + sqrt(D)*(tanh w - w) + (sqrt(D)*2/sinh(2w) - 1/t)
g = lambda t: (-e3 * t + msqrt(D) * (mtanh(msqrt(D) * t) - msqrt(D) * t)
               + (2 * msqrt(D) / mp.sinh(2 * msqrt(D) * t) - 1 / t))
F_num = quad(g, [0, z / 4, z / 2, 3 * z / 4, z])
sig_num = z * mexp(F_num)
print("F closed  =", mp.nstr(F, 25))
print("F numeric =", mp.nstr(F_num, 25))
print("sig closed =", mp.nstr(sig_closed, 22))
print("sig numeric=", mp.nstr(sig_num, 22))
print("diff =", mp.nstr(sig_closed - sig_num, 5))
# also raw cancellation-prone integrand at dps 60 for reference
g2 = lambda t: (-e3 * t + msqrt(D) * (mtanh(msqrt(D) * t) - msqrt(D) * t
               + 2 / mp.sinh(2 * msqrt(D) * t)) - 1 / t)
print("raw quad   =", mp.nstr(quad(g2, [0, z / 4, z / 2, 3 * z / 4, z]), 25))
