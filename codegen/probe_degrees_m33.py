#!/usr/bin/env python3
"""Probe: find minimal polynomial degrees for the Q1.254 (2^-128-grid) fits.

Every wide2 series must carry a fit error far below 2^-131 (half of a
Q63.64 ulp is 2^-65; the Wq2-native cores target ~1.5 wide2 ulps = 2^-127.4,
so the fit + quantization budget is < 2^-133 to leave 3+ bits of margin).
"""
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpmath import mp, mpf
from mpmath import exp as mpexp, expm1 as mpexpm1, log1p as mplog1p
from mpmath import tanh as mtanh, sinh as msinh, cosh as mcosh
from mpmath import asinh as masinh, atanh as matanh, sqrt as msqrt

from gen_hyperbolic import fit

mp.dps = 60

TARGET = mpf(2) ** -133
h = mpf('0.5')
ln2h = mp.log(2) / 2

cases = [
    ("wexp   G=(exp(r)-1)/r [-ln2/2,ln2/2]",
     lambda x: (mpexp(x) - 1) / x if abs(x) > mpf('1e-30') else mpf(1),
     -ln2h, ln2h),
    ("wexpm1 (expm1(x)-x)/x^2 [-1/2,1/2]",
     lambda x: (mpexpm1(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('0.5'),
     -h, h),
    ("wlog1p (log1p(x)-x)/x^2 [-1/2,1/2]",
     lambda x: (mplog1p(x) - x) / (x * x) if abs(x) > mpf('1e-30') else mpf('-0.5'),
     -h, h),
    ("wsinh  (sinh(s)/s-1)/t [0,1/4]",
     lambda t: (msinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 6,
     mpf(0), mpf('0.25')),
    ("wcosh  (cosh(s)-1)/t [0,1/4]",
     lambda t: (mcosh(msqrt(t)) - 1) / t if abs(t) > mpf('1e-30') else mpf('0.5'),
     mpf(0), mpf('0.25')),
    ("wasinh (asinh(s)/s-1)/t [0,1/4]",
     lambda t: (masinh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else -mpf(1) / 6,
     mpf(0), mpf('0.25')),
    ("watanh (atanh(s)/s-1)/t [0,1/4]",
     lambda t: (matanh(msqrt(t)) / msqrt(t) - 1) / t if abs(t) > mpf('1e-30') else mpf(1) / 3,
     mpf(0), mpf('0.25')),
]

for name, f, a, b in cases:
    for deg in range(8, 120):
        try:
            cs, err = fit(f, a, b, deg + 1)
        except AssertionError:
            continue
        if err < TARGET:
            print(f"{name}: degree {deg}  err {float(err):.3e}  ({float(-mp.log(err, 2)):.1f} bits)")
            break
    else:
        print(f"{name}: NO degree up to 119 reaches target")

# the exact-rational log series: tail of degree d is (1/3)^(2d+3)/(2d+3)
for d in range(20, 60):
    tail = mpf(1) / (mpf(3) ** (2 * d + 3) * (2 * d + 3))
    if tail < TARGET:
        print(f"wlog exact rationals: degree {d}  tail {float(tail):.3e}  ({float(-mp.log(tail, 2)):.1f} bits)")
        break
