# swmath

A `no_std`, dependency-free software math library in Rust. All internal
arithmetic is done on **64-bit integers** (Q31.32 fixed point) — never on
hardware floating point — so results are **bit-identical on every OS
(Linux, Windows, OpenBSD, ...) and every CPU**, in debug and release builds.

## Status

| Milestone | State |
| --- | --- |
| M1: `Fix` type + deterministic f32/f64/i32/i64 conversions | done |
| M1: `sin(x)` via minimax (Chebyshev) polynomials | done, max error 0.98 ulp |
| M2: `cos(x)`, `tan(x)` on the shared reduction | done, 0.99 / 1.00 ulp |
| M3: inverse trig (`asin`, `acos`, `atan`, `atan2`) | done, 1.86 / 2.08 / 1.23 / 1.45 ulp |
| M4: exact Payne–Hanek quadrant reduction over the whole `i64` domain | done, provably misround-free |
| M5: `exp`, `log` on the same fixed-point core | done, 1 / 1 ulp |
| M6: `sqrt` — exact 96-bit digit-by-digit root, zero constants | done, correctly rounded (< 0.5 ulp) |
| M7: `Fix` arithmetic operators — saturating `+ - * / %` with checked/wrapping twins | done, exact-integer spec verified |
| M8: `hypot`, `cbrt` — the algebraic family completes the exactly-rounded set | done, correctly rounded (< 0.5 ulp), ties impossible by parity |
| M9: `exp2`, `log2`, `powi`, `powf` — the power family | done, exp2 0.001 ulps / log2 0.083 ulps, exact integers and powers of two |
| M10: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` + `expm1`, `log1p` — the hyperbolic family | done, all cores ≤ 1.7 ulps (asinh/log1p 0.5), expm1/log1p exact at the smallest inputs |
| M11: the wide internal mode — `Wq` (Q63.64 on 128 software bits) + the ten `*_wide` wrappers | done, every wrapper ≤ 0.5 ulp at the Q31.32 grid (correctly rounded), Wq-native cores ≤ 1.44 wide ulps |
| M12: the interpolation family — `lerp`, 4-point `hermite4`, and the wide `wlerp`/`whermite4` | done, `lerp`/`hermite4`/`wlerp` EXACT (0 ulps, correctly rounded), `whermite4` ≤ 2.5 wide ulps |
| M13: piecewise-linear and eased mapping — `map_range`, `smoothstep`, `smoothstep01` | done, all three EXACT (0 ulps, correctly rounded) |
| M14: the wrapping arithmetic family — `wrapping_mul`, `wrapping_div`, the `abs`/`neg` triple | done, modular on the ROUNDED result (scale-aligned), audited bit-exact |
| M15: block floating-point FFT / IFFT — `fft_bfp`, `ifft_bfp` | done, per-stage guard + block exponent, audited bit-exact (84 blocks), no clamps anywhere |
| M16: window generators — `rect`, `hann`, `hamming`, `blackman`, `blackman_exact`, `blackman_harris4`, `nuttall`, `blackman_nuttall`, `flattop`, `cosine_sum` | done, bit-exact symmetry by mirror construction, audited bit-exact (101 vectors) |
| M17: shape windows — `bartlett`, `welch`, `parzen`, `tukey(w, alpha)`, `bohman` | done, same mirror construction, exact zero endpoints (polynomial three) + exact unit centers, audited bit-exact (88 vectors) |
| M18: spectral-design windows — `kaiser(w, beta)`, `gaussian(w, sigma)`, `exponential(w, alpha)`, `lanczos(w)`, `dolph_chebyshev(w, alpha)`, `ultraspherical(w, mu, x0)`, `saramaki(w, x0)` | done, Bessel series + Gegenbauer/Chebyshev recurrences + pair-reduced lagged inverse DFT, audited bit-exact (247 vectors), cross-checked vs scipy and Octave |
| M19: hybrid windows — `bartlett_hann(w)`, `hann_poisson(w, alpha)`, `riesz(w)`, `riemann(w, a)` | done, Wikipedia blend + Hann×Poisson (alpha=0 bit-exact hann) + Bochner parabola (zero outside the span) + powered sinc, audited bit-exact (90 vectors) |
| M20: special windows — `cauchy(w, alpha)`, `planck_taper(w, eps)`, `taylor(w, nbar, sll)`, `kbd(w, beta)`, `dpss(w, nw)` | done, exact endpoint/unit structure, Princen-Bradley pairing exact at the ratio level, audited bit-exact (cauchy/kbd) and ≤ 2 raws (planck/taylor/dpss) |
| M21: the fused multiply-accumulate — `fma(a, b, c)` + `checked_fma`/`wrapping_fma` and the wide `Wq::fma` | done, correctly rounded wherever the exact sum fits (one full bit of headroom in the 128-bit register), bit-identical to `mul.add` in range (proven), the cross-saturation band is where the fused form wins, audited bit-exact (2937 + 1899 vectors) |
| M22: the buffer reductions — `sum`, `dot`, `energy`, `rms`, `mean`, `min`/`max` + `argmin`/`argmax`, `wrapping_sum`/`wrapping_dot` over `&[Fix]` | done, exact wide accumulators with one final step: `sum` exact up to the single clamp, `dot`/`energy`/`mean`/`rms` correctly rounded (`rms` over the exact rational radicand E/N with the integer tie test), constant buffers exact, audited bit-exact (307 + 235×3 + 115 vectors) |
| M23: the Lambert W function — `lambert_w0`/`lambert_wm1` + the wide `wlambert_w0`/`wlambert_wm1` cores and f32/f64 wrappers | done, both real branches of `w e^w = x` on `[−1/e, ∞)` / `[−1/e, 0)`: exact branch-point series seeds + restructured wide Halley (proven-positive denominator, no intermediate saturation), `w0` correct to 0 fix raws of the reference over the whole domain sweep, `wm1` to ≤ 13 raws (the documented wide-exp quantization floor), audited vs mpmath at 60 digits with adversarial ±2-wide-ulp propagation (379 + 242 + 317 vectors) |
| M33: the quadruple-wide internal mode — `Wq2` (Q127.128 on 256 software bits) + the wide2 function family | in progress: cores + wrappers bit-exact vs the simulator, all ten wrappers audited correctly rounded at Q63.64 (max 0.4999 wide ulps), the octave count proven via the CF bound, gates running |

## Representation

The public scalar type is `Fix`: an `i64` holding `value * 2^32`
(Q31.32 — 31 integer bits, 32 fractional bits, ~9.6 significant decimal
digits, range `[-2^31, 2^31)`). Inputs and outputs can be `f32`, `f64`,
`i32`, `i64` or raw `i64` fixed-point bits; the core stays pure integer.

## Determinism contract

* The core contains **zero floating-point operations and no `i128`**: only
  integer `+ - *` on `i64`/`u64`, arithmetic shifts, and a software
  64→128-bit widening multiply, 32-bit-limb schoolbook multipliers for
  the Payne–Hanek reduction and the exp octave count, built from 32-bit limbs (`src/trig.rs`,
  `Wide`). Every operation's semantics is defined by Rust itself, so
  codegen and hardware cannot change results — including on 32-bit targets
  without a native wide multiply. No libm, no FP environment flags, no
  platform intrinsics.
* Every narrowing step rounds with one fixed rule: arithmetic shift right
  with round-half-up (toward +infinity).
* All constants (`pi/2`, the 192-bit `2/pi` reduction constant, minimax
  coefficients) are hardcoded integers generated once at 60 decimal digits
  — never computed at runtime.
* `f32`/`f64` boundary conversions are pure integer bit manipulation in
  both directions: `from_f32/from_f64` decode the IEEE pattern and round
  to nearest (ties to even, saturating, NaN → 0); `to_f32/to_f64` round
  the significand the same way and assemble the IEEE bits directly. Not a
  single float instruction or `as`-cast is involved.
* `#![forbid(unsafe_code)]`; intermediate bounds are proven during codegen
  and re-checked with `debug_assert!`s that fire if a future constant
  change breaks them.

## Accuracy of `sin`, `cos`, `tan`

The argument is reduced modulo `pi/2` against a 128-fractional-bit `pi/2`
constant (exact in 2^-64 units), then degree-9 (sin) / degree-10 (cos)
minimax polynomials are evaluated on `[-pi/4, pi/4]` with Q1.62
coefficients and 128-bit intermediate products.

The quadrant count `n = round_half_up(x*2/pi)` is computed **exactly**
(Payne–Hanek style): the input magnitude times the 192-fractional-bit
`2/pi` constant is an exact 64×192-bit 32-bit-limb product, whose integer
part and half-up bump give `n` with no truncation error in the product.
A truncated two-limb constant (the pre-M4 scheme) leaves a one-sided
capture window of ~0.5 raw units around every half-integer of `x*2/pi`
— roughly 1.2×10^9 inputs domain-wide where `n` is off by one and the
quadrant selection flips, returning cos-class garbage. The codegen
enumerates the convergent/semiconvergent denominators of `pi*2^30` (the
record minima of `||m*gamma||` over `m <= 2^32`, i.e. an exhaustive
search for the worst approaches) and pins the 48 closest sign/magnitude
pairs into the test tables: they sit 2^-62.4 from a half-integer, while
the 192-bit constant's error contributes at most `|x|*2^-193 <= 2^-162`
— a 99-bit margin. The old scheme demonstrably misrounds 36 of those 48
inputs; the exact reduction handles all of them, and the audited forward
accuracy is unchanged.

Audited over 32,351 points across the whole domain (including every
adversarial reduction point) against a 60-digit mpmath reference
(1 ulp = 2^-32):

* `sin`: max **0.98 ulp**; exactly odd (`sin(-x) == -sin(x)`);
* `cos`: max **0.99 ulp**; exactly even (`cos(-x) == cos(x)`);
* `tan`: max **1.00 ulp** — absolute error for |tan| ≤ 1, relative to
  |tan| near the poles (few *absolute* ulps are impossible there: the
  result magnitude dwarfs the 2^-32 grid). `tan` keeps the sub-ulp
  residue of the reduced argument through a first-order argument
  correction before dividing, and **saturates** at `Fix::MAX`/`Fix::MIN`
  exactly at its poles (odd multiples of pi/2, sign = direction of
  approach) and wherever |tan| leaves the Q31.32 range.

## Accuracy of `exp` and `log`

`exp(x) = 2^k * exp(r)` with the octave count `k = round_half_up(x*log2(e))`
computed from the **exact** 64×128-bit product of the raw input with a
128-fractional-bit `log2(e)` constant (32-bit-limb schoolbook, same scheme
as the trig quadrant count) — correctly rounded for every input, since a
rounding tie would make log2(e) rational. The reduced argument
`r = x - k*ln2` uses a 128-fractional-bit ln2 constant, and a degree-9
minimax polynomial in `r` runs on `[-ln2/2, ln2/2]`; the power-of-two
scaling is an exact shift. `exp` saturates to `i64::MAX` exactly where
`e^x*2^32` leaves the i64 range (`x >= 31*ln2`) and underflows to exact 0
below `x = -33*ln2`. The codegen pins the nearest integer to **every**
in-domain octave boundary (70 targets, ±3 neighbors) into the test tables:
the closest approach is 2^-38.5 in `x*log2(e)` units against a constant
error of 2^-125 — an 85-bit margin — and all 70 exact-target rows agree
with a 60-digit reference `k`.

`log(x)` normalizes `x = 2^k * m` with `m in [1, 2)` by an exact bit shift
(no rounding in the normalization), then evaluates
`log(m) = 2*atanh((m-1)/(m+1))` with the **exact** rational coefficients
`1/(2n+1)` (degree 20 in `s`, series tail < 2^-38); the octave term is
`k*ln2` against a constant quantized to 2^-62 (error `|k|*2^-63 <= 2^-58`).
Non-positive inputs saturate to `i64::MIN`.

Audited over 12,605 exp points (saturation rails, the 2^63 boundary,
`r = 0` points at every `k*ln2`) and 13,338 log points (every power of two
±2, small-magnitude biases) against a 60-digit reference: **exp max 1 ulp,
log max 1 ulp** (absolute for |result| <= 1, relative above).

## Accuracy of the inverse family

`asin`, `acos`, `atan` and `atan2` reuse the same minimax-in-`x^2`
machinery plus three integer-only helpers: a restoring digit-by-digit
square root (`isqrt`/`sqrt_rhu`), and `div_rhu32`, a round-half-up
Q31.32 division that also accepts the `i64::MIN` magnitude corner.

* `asin(x)` on `|x| <= 1/2` evaluates an odd degree-8 polynomial directly.
  Above that it pulls the argument away from the branch points with
  `asin(|x|) = pi/2 - 2*asin(sqrt((1-|x|)/2))` — the sqrt argument
  `(2^32 - |x|) * 2^31` is exact, and the inner value is kept at 2^-62
  scale so only the final step rounds. Max **1.86 ulp**; exactly odd;
  `asin(x) + acos(x) == pi/2` **bit-exact**. `|x| > 1` saturates at the
  nearest endpoint (the total-function analogue of the domain error).
* `acos(x) = pi/2 - asin(x)` as one exact integer subtraction: max
  **2.08 ulp**; `acos(-x) == pi - acos(x)` bit-exact; clamps to `0`/`pi`.
* `atan(x)`: degree-14 odd minimax polynomial on `|x| < 1`; the exact
  pi/4 constant at `x = +-1`; `atan(x) = pi/2 - atan(1/x)` above, with the
  half-up reciprocal's sub-ulp error passing through the flat outer
  branch. Max **1.23 ulp** over the full Q31.32 domain; exactly odd; the
  result always stays inside `(-pi/2, pi/2)`.
* `atan2(y, x)`: quadrant selection by magnitude comparison against the
  same `atan` core — no rounding in the quadrant logic itself, only the
  core carries error. Max **1.45 ulp**; exactly antisymmetric in `y`.
  IEEE-style semantics adapted to signed-zero-free fixed point:
  `atan2(0, x < 0) = pi`, `atan2(0, x >= 0) = 0` (so `atan2(0, 0) = 0`),
  `atan2(+-y, 0) = +-pi/2`.

Audited over 12,270 asin/acos points, 32,373 atan points and 7,635
atan2 pairs against the 60-digit reference.

The committed test suite pins 406 exact golden vectors per forward
function (including the 48 adversarial reduction points), 227 asin/acos
pairs, 468 atan vectors, 155 atan2 triples, 685 exp vectors, 418 log
vectors and 798 sqrt vectors (21 of the 74 sqrt audit rows are exact
perfect squares; the rest all carry the minimum relative-ulp count, as
the correctly-rounded proof demands), plus ulp audit tables (72 trig
rows with all 48 adversarial points forced in, 96 exp and 96 log rows
with every octave/normalization boundary forced in) with bounds
2 / 2 / 4 / 3 / 4 / 3 / 3 / 3 / 3 ulp, and a 74-row sqrt audit with
bound 1 ulp.

## Accuracy of `sqrt`

`sqrt` is the exactly-rounded member of the family, and it needs no
constants at all. The fixed-point input `x = raw * 2^-32` is squared up
to the exact 96-bit integer `N = raw * 2^32` (a bit shift — nothing is
rounded before the root), a 48-step restoring digit-by-digit square root
consumes `N` two bits at a time (shifts, subtracts and compares only —
it never multiplies, divides, or executes a float instruction), and the
exact remainder decides one final round-half-up step. A rounding tie
would require `N - root^2 == root + 1/4`, which is impossible for
integers, so the result is the *nearest* representable Q31.32 value for
every input: correctly rounded, maximum error < 0.5 ulp over the whole
domain — the best any fixed-point grid can do.

Perfect-square inputs come out exact (`sqrt(9.0) == 3.0`,
`sqrt(2.25) == 1.5`, and every integer square up to `46340^2` is
verified in the unit tests). Negative inputs return `0` — the limit of
`sqrt` at 0 from above, the total-function analogue of the floating-point
domain error — and the result never saturates: `sqrt` maps
`[0, 2^31)` into `[0, 46341)`, far inside the Q31.32 range, so unlike
`tan`/`exp` there is no saturation rail anywhere.

`codegen/gen_sqrt.py` recomputes every expectation from the exact
integer spec (`math.isqrt`, the same algorithm the Rust core
implements) and cross-checks it against a 60-digit mpmath reference. The
committed tables pin 798 exact golden vectors — structured specials
(every power of two, perfect-square neighbors, the `k^2 + k`
tie-boundary family, integer-valued inputs, the domain extremes), seeded
random grids, and the adversarial tie-boundary set from a
convergent-style search over the output range — plus 74 audit rows. One
seeded random input in the tables sits only 2^-35 ulps from a rounding
tie, and it still rounds correctly, because the rounding decision is
exact integer arithmetic rather than an approximation. The audited
maximum over all emitted points stayed below the 0.5 ulp bound, as the
proof demands.

## Arithmetic operators on `Fix` (M7)

`Fix` is a first-class numeric type, not just a bag of library arguments.
`+`, `-`, `*`, `/`, `%` and unary `-` are implemented and inherit the
library's whole contract — total, never panicking, identical bits in debug
and release, identical on every platform:

* `+`/`-` saturate at the Q31.32 rails (`Fix::MAX` / `Fix::MIN`) instead of
  wrapping or panicking; unary `-` is saturating too, so `-MIN == MAX` and
  `a - b == a + (-b)` holds for every operand pair.
* `*` forms the exact Q62.64 product with the software 128-bit limb
  multiplier and narrows with the house rule (round-half-up toward
  +infinity), so dyadic products are exact (`0.5 * 0.5 == 0.25`) and
  half-grid ties round up: `2^-32 * 0.5 == 2^-32`, `-2^-32 * 0.5 == 0`.
* `/` narrows the exact 128-bit quotient with the same rule, working on
  magnitudes with the sign folded in afterwards — which keeps the
  restoring divider's `divisor <= 2^63` invariant valid for *every*
  operand pair (a naive signed wrapper would break it for divisors above
  `2^62`, where the doubled remainder overflows `u64`). `MIN / 1.0` is
  exact; `MIN / -1` (true value `+2^63`) clamps to `MAX`; division by
  zero saturates in the direction of the numerator and `0 / 0 == ZERO`,
  the NaN analogue of `from_f64`.
* `%` is the *exact* remainder of truncating division: the Q31.32 scale
  cancels between the raw words, so no rounding is involved at all and
  even `MIN % -1 == 0` is exact. It pairs with truncation, not with the
  half-up `/` — `a == b * (a / b) + (a % b)` does not hold in general and
  the docs say so.
* Every operation has a checked twin (`checked_add` .. `checked_div`)
  returning `Option<Fix>`; `checked_div` decides overflow with an exact
  64-bit limb comparison — no division, no `u128`. `wrapping_add` /
  `wrapping_sub` expose raw modular semantics, and since M14 the family
  is complete: `wrapping_mul`/`wrapping_div` also exist, wrapping the
  ROUNDED result — the wide-domain arithmetic runs exactly and only the
  final narrowing takes the low 64 bits, so overflow stays scale-aligned
  (see "Wrapping arithmetic (M14)").

The tests verify the operators against independent exact-integer
references (`i128`, tests only): dense boundary sweeps, deterministic
full-range pseudo-random sweeps, the adversarial tie families (every odd
raw times `2^31` for `mul`, every odd raw over `2^33` for `div`), the
`MIN * ±1` / `MIN / ±1` saturation edges, and zero divisors — plus a
const-evaluation test proving the inherent methods work in `const`
contexts.

`examples/determinism.rs` prints a 64-bit FNV-1a hash over a fixed sweep
of every function and operator (rails, poles, ties and zero divisors
included):

```sh
cargo run --release --example determinism
# swmath determinism hash: c24b9a9eca8cd863
```

Run it on Windows, OpenBSD, i686, ARM, in debug and in release: if the
hash matches the one above, the bit-identical contract holds for that
platform pair. (On the reference machine, debug, release and
`-C target-cpu=native` builds all print the same hash. The hash changes
whenever the swept surface grows — 0.22.0 printed `ef8277ed0a778cc4`,
0.21.0 printed `d2d1966fd09f1dba`,
0.20.0 and 0.19.0 printed
`cd2e04b6b698f3dc`, 0.18.0 printed `216d81244d7dbf4e`,
0.17.0 printed `c2c3ff128a0043fa`, 0.16.0 printed `9a4242bfd7675964`,
0.15.0 printed `82a5e3c217d2b575`, 0.14.0 printed `a6bbc3da30a84924`,
0.13.0 printed `8502c8d9ee2d3d7c`, 0.12.0 printed `b653efe3f9e695e3`,
0.11.0 printed `3c80b059d4115757`, 0.10.0 printed `581b07967f4ab910`,
0.9.0 printed `eba22eb3bc6a7587`, 0.8.1 printed `db09ccf42d0ab562`,
0.8.0 printed `974615c6e739e539`, 0.7.0 printed `909139ba1bc91fa2`,
0.6.0 printed `77b44cb69e387000`.) The 0.32.0 sweep as of M26 printed
`c03f86e2acf32975`; it was then extended with the M27-M32 families
(quat, sh, pan, adaa, thiran, filters) — catching a real `Quat::norm`
corner bug en route (debug panic, release wrong value, see the
quaternion section) — moving the hash to the one above with every
other pre-existing section hash unchanged.

## Accuracy of `hypot` and `cbrt` (M8)

`hypot(x, y) = sqrt(x*x + y*y)` is the second exactly-rounded function of
the library, and the float-library pain points simply do not exist here.
The raw inputs are magnitudes below `2^63`, so `x^2` and `y^2` are exact
128-bit limb products and their sum `N < 2^127` is exact in a `(u64,
u64)` pair — no cancellation, no intermediate overflow to scale around,
nothing rounded before the root. A 64-step restoring digit-by-digit
square root (the `isqrt96` algorithm generalized to a 128-bit partial
remainder, which the `hypot(MIN, MIN)` corner genuinely requires: the
remainder reaches `2*root > 2^64` for roots near `2^63.5`) yields the
exact floor root and remainder, and one final comparison finishes. A
rounding tie would need `2*rem == 2*root + 1` — even equals odd,
impossible — so every result is the *nearest* representable value
(max error < 0.5 ulp). Exactly even in both arguments; perfect squares
are exact (`hypot(x, 0) == x` for every representable `x` except `MIN`,
whose magnitude `2^31` is not representable and rails); `hypot(3, 4) ==
5` bit-exactly; and `hypot(1, 1)` — the exactly-rounded `sqrt(2)` —
agrees bit-for-bit with `sqrt(2.0)`, two independent exact paths landing
on one grid point. Only magnitudes near `+-2^31` can leave the type, so
there is exactly one rail (`hypot(MIN, 0)` and `hypot(MAX, MAX)` saturate
to `MAX`; `hypot(MAX, 0) == MAX` is exact, not a clamp).

`cbrt(x)` is the third. Scaling by `2^32` is not divisible by 3, so the
cube is taken in the raw domain: the target is defined exactly by
`r^3 == |x_raw| * 2^64` for the raw result `r`, and `N = |x_raw| * 2^64`
(a pure bit shift, `N < 2^127`) goes through a 43-step restoring
digit-by-digit cube root consuming three-bit trios. The step needs the
quadratic trial `12*q^2 + 6*q + 1` — the exact difference
`(2q+1)^3 - (2q)^3` — which is the one place the family multiplies inside
the loop (the wide limb multiplier, bounds-proven: `q < 2^42` while a
trial is computed, so `q^2 < 2^84`). The tie analysis mirrors `sqrt`:
one root step is `D = (q+1)^3 - q^3 = 3*q*(q+1) + 1`, always *odd*
(`q*(q+1)` is a product of consecutive integers), while `2*rem` is always
*even* — a tie would need even to equal odd, so it cannot happen. (The
M7-era note that expected cube-root ties to need an adversarial tie
policy was describing float-style Newton pipelines, where rounding
happens *before* the root; this exact-integer design inherits `sqrt`'s
tie-free proof instead.) `cbrt` is exactly odd — `cbrt(-x) == -cbrt(x)`
bit-exactly, `MIN` included — exact on dyadic cubes (`cbrt(8) == 2`,
`cbrt(0.125) == 0.5`, `cbrt(27) == 3`), and never saturates: the result
raw value stays below `2^42.34`, far inside the type (`cbrt(MIN)` is
`-1290.16...` on the value grid, comfortably representable).

Both functions are `const fn`, verified against independent `u128`
references (binary search oracles, tests only): dense boundary sweeps,
deterministic full-range pseudo-random sweeps (20k+ pairs for `hypot`,
21k+ points for `cbrt`), the adversarial near-tie table for `cbrt` —
64 generated inputs whose exact target lands closest to the impossible
`(q + 1/2)^3` points, pinning *both* grid points around every boundary,
plus their mirrored negatives — and the saturation edges around
`hypot(MIN, MIN)`. The Python design simulator additionally validated
the digit-by-digit algorithms op-for-op against exact bignum references
(4027 + 4034 root extractions, 0 mismatches) before the Rust was
written.

## Accuracy of `exp2`, `log2` and the power functions (M9)

`exp2(x) = 2^x` shares exp's octave/minimax shape with a cheaper, fully
exact reduction: the octave count is `k = floor(x)` — a pure arithmetic
shift of the raw word, no constant and no magnitude split, so the reduced
argument `r = x - k` lands in `[0, 1)` exactly. A degree-10 Chebyshev fit
of `2^r` on `[0, 1]` (computed at 60 digits, quantized to Q1.62) finishes
with the same shift-and-round scaling, and the fit's constant term is
*pinned* to exactly `2^62`: a free constant carries a ~2.9e-16 offset,
and the `2^k` scaling magnifies it past half a raw ulp once `k >= 19` —
the dry run caught integer exponents going one ulp off at `j = 19`, and
the pin makes `exp2(j) == 2^j` bit-exact for every representable integer
in `[-32, 30]`. Rails are exact boundaries: `x >= 31` means `2^x >= 2^31`
(unrepresentable, saturates to `MAX`), `x <= -34` means the raw result is
below `0.5` (rounds to `ZERO`; `exp2(-33)` is the last nonzero point,
where `2^-33` is raw `0.5` and half-up lands on `1`). Audited at 0.001
ulps maximum over 28k points against a 60-digit reference — the
best-behaved transcendental in the library — and `exp2(0.5)` agrees
bit-for-bit with `sqrt(2.0)`.

`log2(x) = k + log2(m)` reuses log's exact series for `ln(m)` through a
shared `logm62_of` body (bit-identical steps, deduplicated — `log`
outputs are unchanged) and multiplies once by the 128-fractional-bit
`log2(e)` limbs: one exact `2x5` limb product, one rounding. The octave
count enters *exactly*, so `log2(2^j) == j` bit-exactly for every power
of two in the type — which `log` cannot do, because `j*ln2` is not
representable — and there is no `k*ln2` quantization error at all, which
is why `log2` audits better than `log`: 0.083 ulps maximum over 32k
points. `log2(1) == 0` exactly; non-positive inputs saturate to `MIN`
like `log`.

`powi(x, n)` is exponentiation by squaring over the saturating multiply,
and its spec is the mul chain itself — the same result as hand-writing
`x*x*...`. Dyadic-exact powers come out exact (`powi(2, 10) == 1024`,
`powi(0.5, 3) == 0.125`, `powi(-2, 3) == -8`), negative exponents finish
with one house-divider reciprocal (`powi(x, -1) == 1/x` by construction),
`n == 0` is `1` by convention including `x == 0`, and the `i32::MIN`
exponent works through `unsigned_abs`. Rails compose honestly: a
saturated intermediate propagates (`powi(MIN, 2) == MAX`, `powi(MIN, 3)
== MIN`), and `powi(MIN, i32::MIN) == 2` — the even power rails at `MAX`,
whose reciprocal is raw `2`, the documented rail-composition analogue of
the true value `2^(-66 billion)`. Measured within 1 relative ulp of the
single-rounded exact power for `|n| <= 40`; for inexact bases the
squaring chain rounds in a different order than a left-to-right chain
(`powi(y, 4)` is `(y*y)^2`, not `((y*y)*y)*y`) — documented, tested as
the squaring identity.

`powf(x, y) = exp(y * log x)` composes the existing cores through the
saturating half-up multiply. `powf(x, 0) == 1` and `powf(1, y) == 1`
exactly for every input (the wide product makes `0 * anything == 0`);
`x <= 0` follows log's `MIN` rail, reproducing the limits of `0^y` —
`y > 0 -> 0`, `y < 0 -> MAX`, `y = 0 -> 1` — the total-function analogue
of the NaN domains (same spirit as `sqrt(-4) == 0`). The accuracy budget
is the composition's and the docs state it plainly: log's <= 1 ulp
*absolute* error is amplified by `|y|`, so the relative error of the
result is roughly `(1.5 + |y| * (1 + |ln x| / 2))` ulps — measured 1.53
ulps max for `|y| <= 1` over a 3.6k-point 60-digit-reference grid,
2.28 at `|y| = 2`, 7.16 at `|y| = 8`: linear growth in `|y|`, the same
tradeoff every `exp(y*log x)` composition makes. Use `powi` for integer
exponents (`powf(2, 10)` sits 2048 raw ulps above `powi`'s exact chain)
and `sqrt` for the exact half exponent (`powf(9, 0.5)` is one ulp below
`sqrt(9) == 3`, while `powf(2, 0.5)` happens to land exactly on
`sqrt(2)`'s grid point).

All four also come as thin `f32`/`f64` wrappers (`exp2_f64`, `exp2_f32`,
`log2_f64`, `log2_f32`, `powi_f64`, `powi_f32`, `powf_f64`, `powf_f32`)
in the `sqrt_f64` house pattern: convert through `Fix::from_f64`/
`Fix::from_f32` (round-half-even, saturating, NaN maps to zero), run the
core, convert back with the exact integer-bit `to_f64`/`to_f32`. The
boundary semantics are documented and tested: NaN follows the rail rules
(`exp2_f64(NaN) == 1.0`, `log2_f64(NaN) == -2147483648.0`,
`powf_f64(NaN, y)` follows the `0^y` limits), rails return as floats —
never infinity — and the `exp2(0.5) == sqrt(2)` and `powf(2, 0.5) ==
sqrt(2)` cross-agreements survive the conversions
(`exp2_f64(0.5) == sqrt_f64(2.0) == 1.4142135623842478`). The f64
conversion is exact enough that the composition error stays visible:
`powf_f64(10.0, 9.0)` returns `1000000000.6026188`, not `1e9` — the same
composition gap the paragraph above documents, honestly preserved.

## Accuracy of the hyperbolic family (M10)

The hyperbolic family is built entirely from the existing cores — exp,
log, expm1, log1p and the exact sqrt — which keeps it small but makes its
accuracy the composition's, and the composition choices matter:

`sinh`/`cosh` run a pinned minimax series on `|x| <= 1/2` where the
square `a^2` enters the Horner chain at exact `2^64` scale (the unrounded
wide product, never a Q31.32 multiply — rounding it first would inject up
to half a raw ulp into every coefficient step). On `0.5 < |x| <= 21` they
compute `(exp(x) +- exp(-x))/2` by exact integer subtraction and sum (no
cancellation: both terms are `>= e^0.5`). Above 21 they switch to the
exact identities `e^(x-ln2) -+ e^(-x-ln2)` — the crucial trick, because
`exp(x)` itself saturates at `31*ln2 = 21.49` while `sinh`/`cosh` only
leave the type at `32*ln2 = 22.18`: the direct `(exp(x) +- exp(-x))/2`
form would rail one full octave early, and the split identities inherit
exp's saturation boundary EXACTLY, so exp's rail is sinh's rail. Audited:
sinh 0.755 ulps, cosh 0.687 ulps maximum.

`tanh` uses `expm1(2x)/(1 + exp(2x))` below 1.5 — expm1 keeps relative
accuracy where `exp(2x) - 1` would lose it — and `1 - 2t/(1+t)` with
`t = exp(-2|x|)` above; the quotient form stays meaningful down to
`t = 1` raw unit (a naive `1 - 2t` is one ulp class worse there) and
reaches exactly `+-1` at `t = 0`. Audited: 0.696 ulps.

`asinh` and `acosh` never saturate: their largest values,
`asinh(MAX) = acosh(MAX) = ln(2*MAX) = 22.18`, still fit the type — but
reaching them is where the branch structure earns its keep. A naive
`asinh(x) = ln(x + sqrt(x^2 + 1))` breaks for `|x| > 46340` (where `x^2`
saturates and the sqrt collapses to a constant), so `asinh` splits the
tail as `ln(x) + ln2 + log1p((sqrt(1 + 1/x^2) - 1)/2)` — the `ln(x) + ln2`
form never saturates, and a saturated `x^2` degrades gracefully to the
correct `ln(2x)` asymptotics with a sub-ulp correction. `acosh` clamps
`x <= 1` to 0 (the domain edge, sqrt's convention), uses
`log1p(t + sqrt(2t + t^2))` with the EXACT `t = x - 1` on `(1, 2)` — the
radicand is formed at exact `2^64` scale in wide arithmetic, because
rounding `t^2` to Q31.32 first costs ~8 raw ulps near `x = 1` — and
`ln(x) + ln2 + log1p(-w)` above. Audited: asinh 0.500 ulps, acosh 1.696
ulps — the honest floor, because a 1-ulp `cosh` error passes through the
inverse amplified by `1/sinh`: inverse pairs are not self-correcting in
fixed point, and the docs say so instead of hiding it.

`atanh` runs a pinned series below 1/2 and the difference form
`(ln(1+a) - ln(1-a))/2` above — which survives all the way to
`a = 1 - 2^-32` (result `11.44`) because both logs stay small numbers; a
division-based form would overflow the quotient long before that.
`|x| >= 1` saturates to `+-MAX`, the infinity analogue. Audited:
0.978 ulps.

`expm1` and `log1p` are the accuracy workhorses the family leans on, and
are worth having in their own right: pinned minimax series in `x` below
`|x| = 1/2` (constant term pinned to exactly `2^62`) give relative
accuracy near zero that `exp(x) - 1` and `log(1 + x)` structurally cannot
match — `expm1(2^-32) == 2^-32` and `log1p(2^-32) == 2^-32`, bit-exact,
while `exp` and `log` each carry a ~1-ulp absolute error there. Above the
series domain the exact integer subtraction/addition takes over (fixed
point loses nothing by forming `1 + x`, unlike floating point), the
compositions `expm1(x) + 1 == exp(x)` and `log1p(x) == log(1 + x)` hold
to 1-2 ulps on their shared domains, and the rails compose with exp's and
log's (`expm1(x >= 24) == MAX`, `log1p(x <= -1) == MIN`). Audited:
expm1 0.825 ulps, log1p 0.500 ulps. All eight functions come as thin
`f32`/`f64` wrappers in the house pattern, swept by the determinism
example over arbitrary float bit patterns (NaN included) — the total
hash now covers 16 new sweep entries.

## The wide internal mode (M11)

The Q31.32 family rounds at every step: `exp`'s octave count is exact but
the series result rounds to the grid, `log`'s series rounds, `tanh`'s
quotient rounds — the composition floors are what the accuracy table
shows (1-2 ulps). M11 adds a **wide internal mode** that removes those
floors: a Q63.64 type `Wq` (128 software bits, two 64-bit halves — never
`i128`, never a float, the same determinism contract as everything else),
on which a function computes its whole pipeline and rounds **once** at
the Q31.32 boundary. One `Fix` grid step is `2^32` `Wq` steps, so
promoting a `Fix` input is exact and the single narrowing loses at most
half an output ulp of what the wide grid carried — that is what makes the
ten `*_wide` wrappers *correctly rounded*: `exp_wide`, `log_wide`,
`expm1_wide`, `log1p_wide`, `sinh_wide`, `cosh_wide`, `tanh_wide`,
`asinh_wide`, `acosh_wide`, `atanh_wide`, each audited at max 0.5 ulp
over ~110k points against a 60-digit reference.

`Wq` is a first-class number type with the whole house contract:
saturating `+`/`-`/`*`/`/` and `sqrt` (the restoring digit-by-digit root
over the exact 192-bit radicand, correctly rounded, ties impossible by
parity), `f64`/`f32` conversions with the documented half-even/saturating
rules, and full ordering. `wexp`/`wlog`/`wexpm1`/`wlog1p` are exposed
next to the wrappers for callers who want the wider grid directly: `wexp`
saturates at `|x| = 44` (double the Q31.32 core's `63*ln2 = 43.67` is
inside), `wlog` of a power of two is exact, and `wexpm1`/`wlog1p` keep
relative accuracy near zero at the 2^-64 scale.

The interesting engineering is all in what fits where. `ln2 * 2^128` —
the natural 128-fractional-bit constant — does **not** fit a signed
128-bit word (it is ≥ 2^127), so the constant is kept as two
128-bit-fitting pieces (`ln2 * 2^64` and the dropped tail) and `wexp`'s
reduced argument `r = x - k*ln2` is assembled exactly in the 256-bit
register; rounding `r` to Q63.64 first would cost up to ~0.3 output ulps
near half-grid points and break the correctly-rounded guarantee. The
wide log divides `s = (m-1)/(m+1)` through a 192-step restoring divider
whose dividend is the exact `num * 2^126`; the wide hyperbolics square
the series argument as an EXACT 256-bit product (never a rounded
multiply — the M10 lesson again), extend the `(exp +- exp)/2` branch to
the wide exp saturation, and cover the last sliver with the exact
`e^(x-ln2) -+ e^(-x-ln2)` identities.

The implementation was held to a stricter standard than the earlier
milestones: `codegen/gen_wide.py` contains exact integer simulators of
the entire pipeline (audited against mpmath at 60 digits), and the Rust
was required to match them BIT-EXACTLY. The first port diverged in ten
places (a reversed remainder shift in the wide log's divider, a 2^60
dividend scale error, the ln2 constants not fitting their storage, two
operand/scale slips in the series finishes, truncated halvings, a
half-up threshold in the wrong word, a missing negation in the sliver
identity, and `Wq::to_fix` saturation corners that returned `Fix::MAX`
for negative overflows) — the committed golden vectors plus a 2453-vector
differential audit against the simulators now pin every one of them, and
the suite runs 0 mismatches. The determinism example sweeps all ten
wrappers (seeds `0xE7`-`0xF0`); the total hash moves to
`581b07967f4ab910`.

## Interpolation (M12)

Interpolation is where fixed point beats floating point at its own game:
the inputs are exact on the grid, so `lerp(a, b, t) = a + t*(b-a)` is a
RATIONAL with a dyadic denominator, and a wide enough integer register
holds it exactly. Both `lerp` and the 4-point cubic Hermite `hermite4`
exploit that: every product runs in the 256-bit register against the
exact dyadic denominators (the Hermite tangents' halving is carried
symbolically, never rounded), and a single round-half-up lands on the
grid — **zero error, correctly rounded, ties toward +infinity**, audited
bit-exact against exact rational references over 1200 vectors. There is
no accuracy table here because there is no error to table; the contract
is the strongest one in the crate.

`hermite4(p0, p1, p2, p3, t)` evaluates the Catmull-Rom segment through
`p1 -> p2` with the finite-difference tangents `(p2-p0)/2` and
`(p3-p1)/2`: `t = 0` and `t = 1` reproduce the endpoints bit-exactly,
tiling segments is C1-continuous, collinear equally-spaced points
reproduce the straight line bit-exactly, and the reversed segment
satisfies `hermite4(p3, p2, p1, p0, t) == hermite4(p0, p1, p2, p3, 1-t)`
exactly. `t` outside `[0, 1]` extrapolates; results past the rails clamp
with the correct sign (the coefficient-point products stay provably
under `2^255` over the whole input domain, so no wrap can corrupt a
sign). The wide cores add the same service on the Q63.64 grid: `wlerp`
is again exact — the difference `b - a` is formed in the 256-bit
register even at the rails, where it reaches `2^128 - 1` — while
`whermite4` honestly cannot be exact (64 fractional bits on `t`) and
documents its 2.5-wide-ulp Horner bound instead. The `f32`/`f64`
wrappers follow the house decode rules; the determinism example sweeps
all eight entry points (seeds `0xF1`-`0xF8`, one per function), and the
total hash moves to `3c80b059d4115757`.

## Mapping: map_range and smoothstep (M13)

The same exactness machinery serves the two workhorses every game and
graphics codebase reaches for. `map_range(x, in_min, in_max, out_min,
out_max)` remaps along the straight line between intervals: the three
differences stay below `2^64` and are formed without loss, the numerator
`(x - in_min) * (out_max - out_min)` is an exact 256-bit product, and a
general restoring 256-bit divider rounds once — zero error, correctly
rounded, extrapolation included, the quotient kept in 256 bits so even a
unit-divisor extreme (a true quotient near `2^128`) clamps with the sign
the value actually had. `smoothstep(edge0, edge1, x)` clamps the ratio
exactly by sign comparisons and evaluates the easing polynomial on the
EXACT ratio: the true value is the rational `(3n²d − 2n³)/d³`, whose
numerator stays under `2^194` and denominator under `2^192` — one
rounding, zero error, endpoints bit-exact, reversed edges defined by the
same algebra. `smoothstep01(t)` is the pure curve `3t² − 2t³` with
exact clamping. All three are audited bit-exact against exact rational
references (1700 vectors), the degenerate-interval corners follow the
`Fix::div` zero-denominator rule, and the determinism example sweeps the
family under seeds `0xF9`-`0xFD`; the total hash moves to
`b653efe3f9e695e3`.

## Wrapping arithmetic (M14)

The saturating / checked / wrapping triple pattern is now complete. The
design rule that keeps the modular forms honest: they wrap the ROUNDED
result — the wide-domain arithmetic runs exactly and only the final
narrowing takes the low 64 bits, so overflow moves the value by a
multiple of `2^32` value units, the same modular structure as the
raw-word `wrapping_add`. `wrapping_mul` shares `mul`'s exact 128-bit
product and round-half-up (`MAX * 2.0` wraps to `-2`, `MIN * MIN` to
zero); `wrapping_div` shares `div`'s rounding and computes the low
quotient word without ever materializing the possibly-96-bit quotient —
the `+2^63` corner wraps to `MIN` where `div` clamps to `MAX`, and
quotients that are exact multiples of the modulus wrap to zero. The
previously missing `abs` arrives with its triple (`wrapping_abs` maps
`MIN` to itself, `checked_abs` reports `None` there), alongside
`wrapping_neg` and `checked_neg`. All audited bit-exact against exact
rational references (1705 vectors, half forced into the overflow bands);
the determinism example sweeps the family under seeds `0xD2`-`0xD5`, and
the total hash moves to `8502c8d9ee2d3d7c`.

## Fused multiply-accumulate (M21)

`fma(a, b, c) = a * b + c` computes the whole expression on the exact
wide register: the product at Q62.64 and the addend shifted to the same
2^64 scale add up EXACTLY — `|a_raw * b_raw| <= 2^126`,
`|c_raw * 2^32| <= 2^95`, so the exact sum stays below `2^127` with a
full bit of headroom inside the software 128-bit word — and one
round-half-up narrowing lands on the grid. Wherever the true `a*b + c`
fits the type, the result is its *nearest* representable value
(correctly rounded, ties toward +infinity): the same contract class as
`lerp`, `hypot` and `sqrt`, extended to the multiply-and-add pattern
that float FMAs exist for. Ties behave like `mul`'s:
`fma(raw 3, raw 2^31, raw -2) == 0` — the exact half-grid point
`-0.5` rounds up.

The honest engineering question is what the fusion *changes*, and the
answer needs the equivalence theorem: the addend is an integer number
of grid steps, so `round(p + c) == round(p) + c` exactly, and IN RANGE
`fma` is bit-identical to `a.mul(b).add(c)` (two-line proof, audited
over 12k draws, zero divergences). What changes is the saturation
paths: the split form narrows — and rails — the product FIRST, so a
product that leaves the type loses the addend's contribution before it
can pull the sum back. `MAX.mul(1.5).add(MIN)` returns `-2^-32` (the
railed product plus the addend) while `fma(MAX, 1.5, MIN)` returns the
true sum `2^30 - 2^-32` exactly; `fma(MIN, 1.5, MAX) == -2^30 - 2^-32`
exact; and `fma(MAX, 2, -MAX) == MAX` where the split form returns 0.
This is the fixed-point analogue of the float FMA's single-rounding
guarantee: the premature-clamp class of composition bugs is gone, and
where nothing would have clamped, the fused form is provably the same
bits — no accuracy table is needed because there is no error to table.

The triple pattern is complete: `checked_fma` reports `None` exactly
where the single-rounded sum leaves the rails, and is `Some` precisely
in the cross-saturation band where `checked_mul(..).and_then(add)`
gives up; `wrapping_fma` wraps the ROUNDED sum modulo `2^64` raw words
(the M14 scale-aligned rule): `MAX.wrapping_fma(2, 0)` wraps to `-2`
identically to `wrapping_mul`, the `MIN * MIN` product's rounded raw
`2^94` is a multiple of the modulus and drops out leaving the addend
(`wrapping_fma(MIN, MIN, ONE) == ONE`), and `c == 0` reduces to
`wrapping_mul`.

The wide core `Wq::fma` repeats the construction at Q63.64: the exact
256-bit sum `a_raw * b_raw + c_raw * 2^64` (bounded by
`2^254 + 2^191 < 2^255`) narrows once at the wide grid with the
documented rail fold, and the same equivalence theorem holds against
`Wq::mul` + `Wq::add`. There is deliberately no `fma_wide` `Fix`
wrapper: the wide mode exists to remove intermediate roundings, and
`fma` has one rounding by construction — the exact sum is representable
on the Q63.64 grid, so a wide pipeline would return `fma`'s bits
identically, and the honest move is to document that instead of
shipping an alias. The `fma_f32`/`fma_f64` boundary wrappers follow the
house decode rules: NaN maps to zero (`fma_f64(NaN, y, z) == z`, the
decoded addend), rails return as floats, and the cross-saturation
anchor survives the conversions
(`fma_f64(2147483647.0, 1.5, -2147483648.0) == 1073741822.5` exactly).

Audited bit-exact against exact integer references — 2937 Fix vectors
and 1899 Wq vectors generated by `codegen/gen_fma.py` straight from the
exact integer spec (a float reference is neither possible nor needed:
the spec IS exact; the generator also self-checks every documentation
anchor) — plus reference sweeps in the unit tests (dense edge grids
across all sign combinations, full-domain LCG triples, the odd-raw
half-grid tie family at both scales, `checked_fma` None/Some agreement,
and the wrapping low-word identity). The determinism example sweeps the
family under seeds `0xA0`/`0xC6`/`0xC7`/`0xD0`/`0xE0`; the new `fma`
section hashes `4a99102747616c5e`, and the total hash moves to
`d2d1966fd09f1dba`.

## Buffer reductions (M22)

The aggregate family over `&[Fix]` takes the M21 fused philosophy to
whole buffers: accumulate EXACTLY in the software wide registers, and
take exactly one final step. Nothing in the middle is ever rounded.

* `sum(&xs)` accumulates the exact total in the 128-bit register (the
  bound `|total| <= len * 2^63 < 2^126` holds for every slice that can
  exist) and clamps once. In range it is bit-identical to the pairwise
  `add` fold (raws are integers; nothing to round); the fused form wins
  where the fold rails an INTERMEDIATE sum — `sum(&[MAX, MAX, MIN])` is
  the true total `2^63 - 2` exactly, while `MAX + MAX + MIN` rails
  `MAX + MAX` first and lands on `-2^-32`.
* `dot(&a, &b)` and `energy(&xs)` accumulate the exact products (each
  bounded by `2^126`, the total by `len * 2^126 < 2^189` — one full bit
  of 256-bit headroom per element) and round ONCE: the nearest
  representable value of the true `Σ a_i b_i` / `Σ x_i^2`, the same
  correctly-rounded contract class as `lerp`/`hypot`/`fma`. The single
  rounding is observable: `dot(&[5 raws, 5 raws], &[1/4, 1/4])` is 3
  (the exact sum 2.5 ties up toward +infinity), while the term-by-term
  `mul` fold rounds each 1.25 down and lands on 2. Length mismatches
  return `None` (the FFT family's input-validation convention); the
  empty dot is `ZERO`.
* `mean(&xs)` divides the exact total once with the exact `Fix::div`
  tie fold (magnitude half-up, the tie toward +infinity on the signed
  value). While the total fits an `i64` it is bit-identical to
  `sum(xs).div(N)` (tested); past that the fused form sees the true
  total — `mean(&[MAX, MAX, MAX])` is exactly `MAX` from the true total
  `3 * MAX`, where the railed `sum(..).div(3)` returns `MAX / 3`.
* `rms(&xs)` is the crown jewel: the exact sum of squares `E` divided
  by the exact length `N` leaves the RATIONAL radicand `E / N` — no
  intermediate rounding anywhere, not even the mean square (rounding
  the mean square first would destroy small signals: a one-raw buffer
  of four samples has `E / N = 1/4` wide raws, which rounds to zero).
  Instead, the floor root `f` of the integer quotient `Q = E div N`
  comes from the same digit-by-digit `isqrt_w192` machinery `Wq::sqrt`
  uses (a 128-bit radicand rides in the high words), and the last bit
  is decided by the exact integer test
  `(f + 1/2)^2 <= E/N ⟺ s > f or (s == f and 4 * rem >= N)` with
  `s = Q - f^2` — provably equivalent to rounding the true
  `sqrt(E / N)` half-up. `rms` is therefore correctly rounded, rails
  included: constant buffers are exact (`rms` of `N` copies of `c` is
  `|c|`, the `MIN` corner railed to `MAX` exactly like `hypot`), single
  elements are exact, perfect-square mean squares come out exact
  (`rms(&[1, 7]) == 5`), and the raw-space tie `sqrt(9/4) = 1.5` rounds
  up to 2 (`rms(&[3 raws, 0, 0, 0]) == 2 raws`).
* `min`/`max` return `Option<Fix>` (`None` on the empty slice — there
  is no smallest element of nothing, while the arithmetic reductions
  return `ZERO`, the empty-sum identity, by documented convention);
  `argmin`/`argmax` return the FIRST index on ties.
* `wrapping_sum` / `wrapping_dot` complete the M14 modular pattern at
  buffer scale: the SAME exact accumulations, but the final step takes
  the low 64 bits of the (rounded) result instead of clamping —
  `wrapping_sum(&[MAX, MAX])` wraps to `-2` exactly like the pairwise
  `wrapping_add` fold's modular structure, and `wrapping_sum(&[MIN,
  MIN])` is zero (the `2^64` total drops out of the modulus).

There are deliberately no wide-buffer reductions: the exact product of
two `Wq` raws already fills the 256-bit register (`2^254`), so a wide
dot product could not accumulate exactly for `N > 1` — the honest
boundary of the current machinery, documented rather than papered over
with a lossy variant.

Audited bit-exact against exact integer references — 307 sum, 235 each
mean/energy/rms and 115 dot vectors generated by `codegen/gen_reduce.py`
straight from the exact integer spec (full-domain LCG buffers up to 192
elements, rail-scale cancellation families, constant buffers, the tie
constructions, and the length-mismatch cases; the generator also
self-checks every documentation anchor) — plus reference sweeps in the
unit tests (600 tamed i128-oracle buffers across all six reducers and
both modular twins, the in-range identity family against the pairwise
folds, and 400 selector scans). The determinism example sweeps the
family under seed `0xC8`; the new `reduce` section hashes
`6e48e4f752dbd149`, and the total hash moves to `ef8277ed0a778cc4`.

## Lambert W (M23)

`w = W(x)` solves `w e^w = x`, the inverse of `x e^x`. Two real branches
exist on `x >= -1/e` and they meet at the branch point: the principal
branch `lambert_w0` (`W >= -1`, the branch that is 0 at the origin) and
the lower branch `lambert_wm1` (`W <= -1`, which dives to -infinity as
`x -> 0-`). Both take `Fix` and run on the wide `Wq` grid internally
(`wlambert_w0` / `wlambert_wm1` are the public `Wq -> Wq` cores); f32
and f64 wrappers follow the house decode rules (NaN decodes to zero —
`W(0) = 0` on the principal branch, and the lower branch has no
solution at zero, so it maps to `0.0` too).

Domain policy mirrors `sqrt`/`log`: inputs below the branch point (no
real W anywhere) and non-negative inputs on the lower branch map to
`ZERO`. The Q31.32 domain edge is exact and asserted: the smallest raw
strictly above `-1/e` is `-1580030168` (the wide edge, `ceil(-1/e*2^64)
= -6786177901268885274`, is one assertion deeper). Inputs outside the
domain are the NaN analogue; nothing panics, everything is total.

The algorithm is seeds + polish. Near the branch point both branches
seed from the branch-point reversion series `W = -1 +- p - p^2/3 +- ...
in `p = sqrt(2(e x + 1))` — the generator derives the coefficients as
EXACT fractions (series reversion to degree 12; the two branches share
the even-degree coefficients and flip the odd ones, an identity the
script proves) and rounds them to Q63.64. The principal branch seeds
positive `x <= 2` with `x` itself (`W(x) <= x` puts the seed above the
root) and larger `x` with the log asymptotic `L1 - L2` (which
under-estimates W, since `W = L1 - L2 + L2/L1 + ...`); the lower branch
seeds its far side with the 4-term asymptotic `L1 - L2 + L2/L1 +
L2(L2-2)/(2L1^2)` on `L1 = ln(-x)`. A Halley iteration then polishes to
the wide-grid noise floor — 8 steps bound the loop, with an early exit
once a step moves `w` by no more than 2 wide raws.

The classic Halley denominator `e^w (w+1) - (w+2) r / (2(w+1))`
saturates the Wq multiplier at the top of the wide domain (`(w+2) r`
reaches ~`2^190` raws for `x ~ 2^63`), so the step is RESTRUCTURED into
two divisions that keep every intermediate in range: `q1 = r/(w+1)`,
`q2 = r/(2(w+1)^2)`, `h = e^w - (w+2) q2`, `w' = w - q1/h` (since
`den = (w+1) h`). The refactor is proven, not hoped: `h > 0` on every
on-branch iterate (the correction term stays below `e^w` on both
branches, using `r <= F(w) - F(-1) = (1 - f(s))/e` with
`f = (1-s)e^s`), so the step always moves TOWARD the root and the
iteration converges from any on-branch seed. The only singular point is
`w = -1` exactly, where `w + 1 = 0` — branch clamps (`w0` never dips
below `-1 + 2^-32`, `wm1` never rises above `-1 - 2^-32`) keep every
iterate strictly on its own branch, which also keeps `2(w+1)^2`
representable on the grid.

Accuracy is audited against mpmath's `lambertw` at 60 digits through an
ideal-rounding simulator (the crate's exact `Wq` op semantics in
Python), with the documented `wexp`/`wlog` core errors (1.44 / 0.81
wide ulps) propagated ADVERSARIALLY as a +-2-wide-ulp perturbation
sweep around every vector — the emitted per-vector bounds are measured
propagation, not guesses. The result: the principal branch lands
within 0 fix raws of the correctly rounded reference over the ENTIRE
Fix-domain sweep (379 vectors — `W(e) = 1` and `W(2 ln 2) = ln 2` are
exact on their own grid points, and `W(1) = omega` rounds to raw
`2435861884`); the lower branch carries a documented floor of up to 13
fix raws at the far tail (`|x| = 2^-32`), which is the wide exp grid's
own quantization propagated through `w e^w = x` — relative error
`1.2e-10`, shrinking as `|x|` grows. The wide grid's honest limits are
documented in the module: below `|x| ~ 4096 * 2^-64` the `wm1` residual
is quantization-dominated (the iteration would freeze at its seed or
ride plateau roots), so the core returns the 4-term asymptotic there;
deep near the branch point the input grid itself is the limit
(`dw/dx = W/(x(1+W))` diverges — the sensitivity, not the algorithm,
is what wobbles, and the wide iteration still holds the algorithmic
error at a fraction of a fix ulp).

Audited with 379 principal-branch, 242 lower-branch and 317 wide-grid
vectors from `codegen/gen_lambertw.py` (log-spaced full-domain sweeps,
dense near-branch-point grids walking the wide edge raw by raw, the
sliver boundary, boundary +-1 points, LCG draws, and the exact anchors;
the generator also self-checks the series identity and every
documentation anchor). The determinism example sweeps the family under
seed `0xCC`; the new `lambert` section hashes `61f3c1974fdde0fc`, and
the total hash moves to `c03f86e2acf32975`.

## Block floating-point FFT (M15)

`fft_bfp` / `ifft_bfp` transform complex blocks held as two `Fix`
slices, in place, with no allocation. The BFP contract: before every
butterfly stage the block's headroom is checked and, if any raw word
reaches `2^61`, the whole block is shifted one bit and a **block
exponent** increments — `true value = raw word * 2^e`. Nothing is ever
clamped: where a saturating FFT would rail, the BFP FFT rescales and
carries the scale. The exponent is bounded (`0 <= e <= 3 + log2(N)`) and
the inverse folds its exact `1/N` into the same bookkeeping, so
`ifft_bfp(fft_bfp(x))` recovers the block's values with the scale
accounting exact. Twiddles are the library's own `sin`/`cos` on
Q31.32-rounded angles (`O(N)` calls per transform), making the whole
transform bit-identical on every platform. Accuracy is the fixed-point
floor: twiddle quantization (~`2^-32` relative) dominates, measured
2.4e-9 relative against the exact DFT. All 84 audit blocks — every
output word, exponent, and round-trip word — matched a bit-exact Python
model on the first run.

## Window generators (M16)

Nine symmetric cosine-sum windows fill a `Fix` slice in place, no
allocation: `rect`, `hann`, `hamming`, `blackman`, `blackman_exact`,
`blackman_harris4`, `nuttall`, `blackman_nuttall` and `flattop`, plus
the generic `cosine_sum(w, a)` for custom signed-coefficient sets. The
definition `w[n] = sum_k a_k * cos(2*pi*k*n/(N-1))` is evaluated on the
Q31.32 grid with the library's own exact-range `cos`; each value is
computed for the first half and **mirrored**, so `w[N-1-n] == w[n]` is
bit-exact rather than ulp-level. Coefficients match the standard tables
(exact Blackman = 0.42659/0.49656/0.076849; note MATLAB's `nuttallwin`
is the Blackman-Nuttall set — both 4-term windows are provided), the
flat-top is documented as partially negative (~-0.07 lobe, peak
1.000000003 by design), and the whole audit — 101 vectors over lengths
1-64 plus generic sets — matched a bit-exact Python model on the first
run, with computed values within 1.34 ulp of the exact formula.

## Spectral-design windows (M18)

The parameterized family joins them: `kaiser` (the Bessel-I0 series
through a saturating 128-bit recurrence, beta up to ~23), `gaussian`
and `exponential` (the explog module), `lanczos` (sinc), and the
inverse-DFT construction shared by `dolph_chebyshev`, `ultraspherical`
and `saramaki` — Chebyshev and Gegenbauer polynomials by their plain
three-term recurrences (no inverse trig anywhere), the even-length
half-sample lag rotation, and peak normalization by the largest
accumulated sample. The audit matched a bit-exact Python model on all
247 vectors; scipy's `chebwin`/`kaiser` and Octave's `ultrwin(29, 0,
3)` agree to ~1e-8. Documented ranges: kaiser beta <= ~23, dolph
alpha <= ~9 (the low-attenuation equiripple impulses migrate to the
window ends below ~45 dB — scipy warns the same), ultraspherical
x0 within the recurrence's Q31.32 growth budget; everything saturates
deterministically beyond.

## Shape windows (M17)

The shape-based family joins it: `bartlett`, `welch`, `parzen`,
`tukey(w, alpha)` and `bohman` — functions of the normalized center
distance `t = (N-1-2i)/(N-1)` with the same mirror construction.
Bartlett, Welch and Parzen have exactly zero endpoints, all five have
an exactly unit center tap (odd lengths), Tukey's alpha is saturated
(`<= 0` rectangular, `>= 1` the Hann form) and Parzen is normalized
by the half-width so its endpoints are exactly zero (scipy's variant
normalizes by `M/2` instead — documented). The audit matched a
bit-exact Python model on all 88 vectors; Bartlett is exact on the
grid, the trig windows sit within ~1 ulp of the ideal formula.

## Special windows (M20)

Five parameterized windows complete the collection, same conventions.

* **Cauchy** (Abel / Lorentzian) — `cauchy(w, alpha)`:
  `w = 1/(1 + (alpha*t)^2)`, the rational bell of the window catalogs.
  Edges `1/(1+alpha^2)`, `alpha = 0` exactly rectangular, the center
  tap exactly 1.0. (Wolfram's `CauchyWindow[x, a] = 1/(1 + 4a^2x^2)`
  uses half this `alpha`.)
* **Planck-taper** — `planck_taper(w, eps)`: the C-infinity bump of the
  gravitational-wave literature. EXACT zero endpoints, EXACT unit flat
  top, the S-curve `1/(1 + exp(1/u - 1/(1-u)))` in between; `eps` is
  the fraction of the half-span covered by one taper (saturated to
  `[0, 1]`, `eps -> 0` the rect-with-zero-endpoints limit, `eps = 1` the
  full-length taper).
* **Taylor n-bar** — `taylor(w, nbar, sll)`: the radar aperture taper
  with `nbar` nearly-constant sidelobes at `sll` dB, the
  scipy/MATLAB coefficients and — deliberately — their cell-center
  sampling grid (`x_i = (i-(N-1)/2)/N`, half a sample inside the
  aperture edges; NOT the house edge-inclusive grid, documented).
  Normalized by the continuous center value `W(0)`, so the odd-length
  center tap is exactly 1.0; `nbar <= 1` rectangular.
* **Kaiser-Bessel-derived (KBD)** — `kbd(w, beta)`: the MDCT window of
  AAC (their `alpha = beta/pi`), built from the Kaiser window's
  cumulative sums and a square root. Satisfies the PRINCEN-BRADLEY
  condition `w[i]^2 + w[i+N/2]^2 = 1` (the length-N form of the MDCT
  condition `w[n]^2 + w[n+N]^2 = 1`) EXACTLY at the ratio level — the
  integer identity `S[i] + S[M-1-i] == S[M]` holds bit-exactly and the
  squared fixed-point values sum to 1 within a few ulps (tested at
  4 ulps). Matches ffmpeg's float table to their float32 storage
  rounding; `beta = 0` gives the sqrt linear ramp.
* **DPSS / Slepian** — `dpss(w, nw)`: the zeroth discrete prolate
  spheroidal sequence for the time-halfbandwidth product `nw`, the
  multitaper spectral-analysis window. A fixed-point eigensolver
  bisects the top eigenvalue of the Percival-Walden tridiagonal matrix
  with the exact sign-ratio Sturm count and refines the eigenvector by
  inverse iteration with the classic pivot repair and exact 128-bit
  substitution numerators. `nw = 0` exactly rectangular, `|nw|`
  symmetric, the peak exactly 1.0, symmetric by mirror construction;
  lengths above 4096 fall back to the Kaiser surrogate `kaiser(w,
  pi*nw)`.

The differential audit is bit-exact for cauchy and kbd (pure integer
paths) and within 1-2 raws for the trig-carrying planck/taylor/dpss
(the model's cores are 50-digit references, the library cores are
within ~1 ulp); scipy `taylor` agrees to 3.5e-10, ffmpeg's KBD table
to their float32 rounding, scipy `dpss` to 1.6e-6 for `NW >= 1`.

## PolyBLEP / PolyBLAMP (M25)

The oscillator antialiasing corrections on the Q31.32 grid:
`poly_blep(t, dt)` (subtract from the naive saw `2t - 1`), `poly_blamp(t, dt)`
(the corner correction from the four-point B-spline kernel, DAFx16) and
`blep_saw(t, dt)` (the corrected saw in one call). `t` is the phase in
[0, 1], `dt` the per-sample increment; both functions splice a
`dt`-wide polynomial window around the discontinuity so the naive
waveform joins its band-limited self exactly (C0 + C1 for the BLEP).
`t` outside [0, 1] or `dt <= 0` maps to ZERO; the f32/f64 wrappers map
NaN to 0.0. Formulas verified against mpmath at 60 digits before
implementation (`scripts/verify_m25.py`).

## Normalized sinc (M26)

`sinc(x) = sin(pi*x)/(pi*x)`, `sinc(0) = 1` — the scalar behind the
Lanczos kernel, on the Q31.32 grid with `sinc_f64`/`sinc_f32`
wrappers (NaN maps to 0.0). Bit-identical to the Lanczos window's
tap evaluation (proven by test); the small-angle fixpoint
(`sinc(x) = 1` exactly for tiny x) and the integer-zero bounds are
unit-tested. Formulas verified against mpmath at 60 digits before
implementation (`scripts/verify_m26.py`).

## Quaternions (M27)

The Hamilton algebra `w + x*i + y*j + z*k` on the Q31.32 grid
(`src/quat.rs`): total, saturating, deterministic, with the house
contracts per operation — `mul` is the EXACT 256-bit signed sum of the
four products per component with one round-half-up narrowing
(correctly rounded, ties toward +infinity); `dot`/`norm_squared` the
same exact accumulation; `norm` resolves
`round_half_up(sqrt(w^2+x^2+y^2+z^2))` over the exact integer sum of
squares (ties impossible); `inverse` is the exact rational
`conj(q)/|q|^2` per component with `Fix::div`'s sign-folded tie. The
zero quaternion is the NaN analogue throughout (`inverse`, `normalize`,
the axis of `from_axis_angle` and both `slerp` inputs map degenerate
inputs to `ZERO`). `rotate` composes `q * (0,v) * conj(q)` (within
1 raw of the exact Rodrigues rotation on the audited grid),
`from_axis_angle` builds rotation quaternions, `slerp` interpolates
along the shortest arc (documented double-cover flip, the 2^-15
near-parallel nlerp band, exact `t = 0/1` endpoints) and `Quat::exp`
lifts the matrix exponential. Formulas verified against mpmath at 60
digits before implementation (`scripts/verify_m27.py`); 1133 golden
vectors from the exact integer spec (`codegen/gen_quat.py`). One
corner the golden grids could not reach — sigma within 2^65 of 2^128,
where the rounded root is exactly 2^64 — panicked in debug (the bare
`f_lo + up` overflow in `norm_raw_of`) and silently wrapped to a wrong
ZERO-norm in release; caught by the determinism example's full-domain
quat sweep (a rail-scale `slerp` falls into the `nlerp` branch and
lerps four components onto the Fix rails at once), fixed with a
saturating fold whose answer is identical to the true 2^64's
(`Fix::MAX`) for every sigma, and pinned by a hand test at the
all-rail corner.

## The Q127.128 internal mode (M33)

The quadruple-wide sibling: `Wq2` is a Q127.128 fixed-point number —
value `= bits * 2^-128` held as a 256-bit two's complement integer (four
64-bit words, never `i128`, never a float — the same software-limb
determinism contract as everything else). One `Wq` grid step is `2^64`
`Wq2` steps, so promoting a `Wq` into `Wq2` is EXACT and rounding a `Wq2`
result back loses at most half a Q63.64 ulp. That is what the ten
`*_wide2` wrappers (`exp_wide2`, `log_wide2`, `expm1_wide2`, `log1p_wide2`,
`sinh_wide2`, `cosh_wide2`, `tanh_wide2`, `asinh_wide2`, `acosh_wide2`,
`atanh_wide2` — all `Wq -> Wq`) buy: the whole pipeline runs at Q127.128
and rounds ONCE at the Q63.64 boundary, replacing the Q63.64 cores'
1-2 wide-ulp floors with a **correctly rounded** result (the codegen
audit: max 0.4990-0.4999 wide ulps over ~120k points, target <= 0.5).

The type's arithmetic follows the house rules (saturating rails at
`+-2^127`, round-half-up toward +infinity on every narrowing, toward-
+infinity tie folds for division, `x / 0` rails by sign, `0 / 0` -> zero,
`sqrt` of a negative -> the limit at zero). All products run through the
exact 512-bit limb multiply; `div` through a 384-step restoring divider
with the exact remainder for the tie test; `sqrt` through the 192-step
digit-by-digit root over the exact 384-bit radicand (correctly rounded,
ties impossible by the parity argument). `fma` accumulates the exact
512-bit product and the exact addend in one 512-bit register with a
single half-up narrowing — across the rail it stays exact where the split
form clamps (`MAX.fma(2, MIN + 1 raw)` lands on `MAX`; the split form
collapses to 0).

The wide2 cores mirror the wide ones one level up: `w2exp` forms the
octave count `k = round_half_up(x*log2(e))` from the EXACT 512-bit product
with the 256-fractional-bit `log2(e)` constant — the count's correctness
is PROVEN by the classical continued-fraction bound (every partial
quotient of log2(e) up to denominator 2^131 stays under 2^115, putting the
closest half-integer approach 2^33 above the constant's capture window);
the reduced argument stays at the exact 2^256 scale through the degree-22
pinned minimax; `w2log` runs the 384-step restoring divider for
`s = (m-1)/(m+1)` at Q1.254 and the exact rationals `1/(2n+1)` through
degree 39 (tail `(1/3)^81 < 2^-133`); `w2expm1`/`w2log1p` are pinned
degree-23/67 minimaxes on `|x| <= 1/2`. The coefficient tables live at
Q1.251 rather than Q1.254 because the log1p/atanh monomial minimax
coefficients reach ~9.1 in value (the `x = -1` / `t = 1` branch points) —
past the signed-256-bit word at Q1.254 — and the 2^-252 quantization sits
~120 bits below the accuracy budget. The Wq2-native cores audit at the
wide2 scale (1 wide2 ulp = 2^-128): w2exp 0.76, w2expm1 0.76, w2log 0.81,
w2log1p 0.84, w2sinh 0.93, w2cosh 0.75, w2tanh 1.47, w2asinh 1.20,
w2atanh 0.96, w2acosh 4.08 wide2 ulps (the last is the `(1, 2)` mid-band
composition floor `log1p(t + sqrt(2t + t^2))`, measured densely — M11's
identical structure sampled that band sparsely; the wrapper stays
correctly rounded because 4*2^-128 sits ~60 bits below the Q63.64
rounding's 2^-65 requirement).

## Fast filter coefficient solvers (M32)

`onepole_lp`, `onepole_tau`, `svf_coeffs` (+ the linear-g
`svf_coeffs_fast`), and the nine RBJ Audio EQ Cookbook biquad
solvers, returning normalized `BiquadCoeffs { b0, b1, b2, a1, a2 }`.
Formulas fetched from the W3C cookbook copy and verified against
their defining contracts at 60 digits; the SVF sample loop is
derived in the docs and proven against the TPT identity to ~1e-49;
stability measured over the design domain. The documented floor
model covers the audited trig/exp/powf/sqrt budgets plus the chain
roundings, and the SVF goldens carry the per-row (1+g^2)*d(w0)
tan-amplification tolerance law near Nyquist.

## Thiran allpass coefficients (M31)

`thiran1`..`thiran4` return the maximally flat fractional-delay
allpass coefficients `a_k = (-1)^k C(N,k) prod (delta-N+n)/(delta-N+k+n)`
(Thiran 1971; formula cross-checked against the maximally-flat group
delay definition at 60 digits before implementation). Pure integer
arithmetic — the closed form is rational in `delta` — so the goldens
are exact rational truths at the mirrored grid deltas (384 vectors),
with floors of 1-26 raws in the designed window `delta > N-1`
(measured stability boundary), exact bit-level pure-delay zeros at
integer delays, and the shrink-chain floor law near the degenerate
boundary documented honestly.

## ADAA integrals (M30)

The antiderivative machinery of alias-free waveshaping:
`ln_cosh` and `atan_antideriv` (the tanh and atan antiderivatives,
composed stably and audited to 1-3 raws), first-order ADAA for the
tanh, atan and sine waveshapers (`adaa1_tanh`, `adaa1_atan`,
`adaa1_sin` — the sine instance is fallback free via the exact
`sinc`-product identity), and second-order ADAA for sine
(`adaa2_sin`, exact closed form verified to ~1e-58, equal-spacing
collapse, degenerate-spacing cascade). The module documents the
fixed-point reality honestly: divided differences of grid-quantized
antiderivatives amplify their absolute error like C/h — the sine
instances eliminate it by identity, the others carry it with a
measured guard trade. `codegen/gen_adaa.py` emits 909 truth vectors
across seven tables at the mirrored arguments.

## Panning laws (M29)

The three canonical stereo tapers from a pan position `p in [-1, 1]`
to a `(L, R)` gain pair: `pan_sine` (the constant-power sine law,
-3.0103 dB center, `L^2 + R^2 = 1`), `pan_sqrt` (the trig-free
constant-power law, `1/sqrt(2)` outside the radical — the naive
`sqrt((1-p)/2)` form amplifies the input rounding by `1/(2 sqrt t)`
near the hard pans, up to 45% of L at the last grid point), and
`pan_linear` (the constant-sum law, -6.0206 dB center, `L + R = 1`).
`|p| > 1` rails to the hard side (knob semantics, documented as the
deliberate departure from the ZERO NaN-analogue). Audited against
mpmath at 60 digits before implementation (`scripts/verify_m29.py`);
`codegen/gen_pan.py` emits 218 vectors per law (bit-exact for the two
mirrorable laws, 60-digit truths at the mirrored grid angle for the
sine law's house trig).

## Real spherical harmonics (M28)

The orthonormal tesseral family `Y_l^m(theta, phi)` for `l = 0..=4`
(the 25 Ambisonics 4th-order channels), with the associated Legendre
polynomials `assoc_legendre(l, m >= 0, x)` (Condon–Shortley phase,
stable recurrence over `somx2 = sqrt((1-x)(1+x))` — uniform relative
accuracy to the poles) and `acn(l, m) = l^2 + l + m`. The polar
argument is `x = cos theta in [-1, 1]`, the azimuth any `Fix` angle;
`sqrt(2)` is folded into the normalization table's `m > 0` entries;
the evaluation order is pinned (`P`, then `N'_lm`, then the trig
factor; `m * phi` exact where it fits, rails past). `l > 4`, `|m| > l`
and `|x| > 1` map to ZERO (the NaN analogue). Audited against mpmath
at 60 digits before implementation (`scripts/verify_m28.py`): ~2-3
relative raws on the recurrence, a few raws on the normalized `Y`, the
addition theorem within ~20 raws; 800 golden vectors from the
op-for-op integer simulator + 250 mpmath truth vectors
(`codegen/gen_sh.py`).

## Usage

```rust
use swmath::{
    acos, acosh, acosh_f64, acosh_wide, asin, asinh, asinh_f64, asinh_wide, atan, atan2, atanh,
    atanh_f64, atanh_wide, cbrt, cos, cosh, cosh_wide, exp2, exp2_f64, exp_wide, expm1, expm1_wide,
    fma, fma_f32, fma_f64,
    argmax, argmin, dot, energy, lambert_w0, lambert_wm1, max, mean, min, rms, sum,
    wrapping_dot, wrapping_sum,
    hypot, log1p, log1p_wide, log2, log2_f64, log_wide, powf, powf_f64, powi, powi_f64, sin, sinh,
    hermite4, hermite4_f64, lerp, lerp_f64, map_range, smoothstep, smoothstep01, sinh_wide,
    bartlett, bartlett_hann, blackman_harris4, bohman, cauchy, dolph_chebyshev, dpss,
    exponential, fft_bfp, flattop, gaussian, hann, hann_poisson, ifft_bfp, kaiser, kbd, lanczos,
    parzen, planck_taper, rect, riesz, riemann, saramaki, sqrt, sqrt_f64, tan, tanh, tanh_f64,
    tanh_wide, taylor, tukey, ultraspherical,
    welch, whermite4, wlerp, Fix, Wq,
};

let y: Fix = sin(Fix::from_f64(0.5));
// y.raw() == 2_059_117_009, i.e. 0.47942553856410086155. True sin(0.5) is
// 0.47942553860420300 — about 0.17 ulp away (1 ulp = 2^-32).
assert_eq!(y.to_f64(), 0.47942553856410086155);
assert_eq!(sin(Fix::from_raw(-1i64 << 32)).raw(), -3_614_090_360); // sin(-1.0)
assert_eq!(cos(Fix::from_raw(1i64 << 32)).raw(), 2_320_580_733);   // cos(1.0)
assert_eq!(tan(Fix::from_raw(1i64 << 32)).raw(), 6_689_015_244);   // tan(1.0)

// The inverse family on the same Fix pipeline:
assert_eq!(asin(Fix::from_f64(0.25)).raw(), 1_085_253_432);        // asin(0.25)
assert_eq!(atan(Fix::ONE).raw(), 3_373_259_426);                    // exactly pi/4
assert_eq!(atan2(Fix::ONE, -Fix::ONE).raw(), 10_119_778_278);       // 3pi/4
assert_eq!(asin(Fix::from_raw(2 * (1i64 << 32))).raw(), 6_746_518_852); // |x|>1 saturates

// sqrt: correctly rounded, perfect squares exact, negatives -> 0
assert_eq!(sqrt(Fix::from_f64(2.0)).raw(), 6_074_001_000); // 1.4142135623842478
assert_eq!(sqrt(Fix::from_raw(9i64 << 32)).raw(), 3i64 << 32);      // exact 3.0
assert_eq!(sqrt_f64(2.0), 1.4142135623842478);
assert_eq!(sqrt(Fix::from_f64(-4.0)), Fix::ZERO);                   // limit at 0

// Other I/O types around the same integer core:
let a = swmath::sin(Fix::from_i32(2)).to_f32();          // f32 out
let b = swmath::atan2_f64(1.0, -1.0);                     // f64 in/out
let c = sin(Fix::from_i64_saturating(7)).round_i64();     // i64 in/out

// M7: the operators are total (saturating) and deterministic:
let x = Fix::from_f64(1.5);
assert_eq!(x * Fix::from_f64(2.0), Fix::from_i32(3));     // exact product
assert_eq!(Fix::ONE.div(Fix::from_i32(3)).raw(), 1_431_655_765); // 1/3, half-up
assert_eq!(Fix::from_i32(2).div(Fix::from_i32(3)).raw(), 2_863_311_531); // 2/3 rounds up
assert_eq!(Fix::from_raw(3) / Fix::from_raw(1i64 << 33), Fix::from_raw(2)); // tie up
assert_eq!(Fix::MAX + Fix::ONE, Fix::MAX);                // rail, not panic
assert_eq!(-Fix::MIN, Fix::MAX);                          // saturating negate
assert_eq!(Fix::ONE.div(Fix::ZERO), Fix::MAX);            // x/0 rails
assert_eq!(Fix::ZERO.div(Fix::ZERO), Fix::ZERO);          // NaN analogue
assert_eq!(Fix::MAX.checked_add(Fix::ONE), None);         // overflow report

// M8: hypot and cbrt join sqrt in the exactly-rounded set:
assert_eq!(hypot(Fix::from_i32(3), Fix::from_i32(4)), Fix::from_i32(5));
assert_eq!(hypot(Fix::ONE, Fix::ONE), sqrt(Fix::from_f64(2.0)));
assert_eq!(hypot(Fix::MIN, Fix::ZERO), Fix::MAX);         // true 2^31 rails
assert_eq!(cbrt(Fix::from_i32(8)), Fix::from_i32(2));     // dyadic cubes exact
assert_eq!(cbrt(Fix::from_f64(0.125)), Fix::from_f64(0.5));
assert_eq!(cbrt(Fix::MIN).raw(), -5_541_191_377_757);     // odd, no rail
assert_eq!(cbrt(Fix::from_f64(2.0)).raw(), 5_411_319_705);
let h = swmath::hypot_f64(3.0, 4.0);                      // f64 in/out
let c = swmath::cbrt_f64(8.0);                            // exactly 2.0

// M9: powers — exp2/log2 exact on integers and powers of two:
assert_eq!(exp2(Fix::from_i32(10)), Fix::from_i32(1024));
assert_eq!(exp2(Fix::from_f64(0.5)).raw(), 6_074_001_000); // == sqrt(2)
assert_eq!(exp2(Fix::from_i32(31)), Fix::MAX);             // 2^31 leaves the type
assert_eq!(log2(Fix::from_i32(8)), Fix::from_i32(3));      // exact
assert_eq!(log2(Fix::from_i32(3)).raw(), 6_807_362_106);
// powi is the mul chain (exact where dyadic); powf composes exp*log:
assert_eq!(powi(Fix::from_i32(2), 10), Fix::from_i32(1024));
assert_eq!(powi(Fix::MIN, 2), Fix::MAX);                   // rails compose
assert_eq!(powf(Fix::ZERO, -Fix::ONE), Fix::MAX);          // 0^(-1) limit
assert_eq!(powf(Fix::from_i32(2), Fix::from_f64(0.5)).raw(), 6_074_001_000);
// and the f32/f64 wrappers convert at both boundaries:
assert_eq!(exp2_f64(10.0), 1024.0);
assert_eq!(exp2_f64(0.5), sqrt_f64(2.0));                  // cross-agreement
assert_eq!(log2_f64(8.0), 3.0);
assert_eq!(log2_f64(-4.0), -2147483648.0);                 // MIN rail as float
assert_eq!(powi_f64(2.0, 10), 1024.0);
assert_eq!(powf_f64(2.0, 0.5), sqrt_f64(2.0));
assert_eq!(powf_f64(f64::NAN, 2.0), 0.0);                  // NaN -> 0^y rails

// M10: the hyperbolic family on the same cores:
assert_eq!(sinh(Fix::from_i32(1)).raw(), 5_047_450_693);   // sinh(1)
assert_eq!(cosh(Fix::ZERO), Fix::ONE);                     // exact at zero
assert_eq!(tanh(Fix::MAX), Fix::ONE);                      // saturates at +-1
assert_eq!(asinh(Fix::MAX).raw(), 95_265_423_098);         // ln(2*MAX), no rail
assert_eq!(acosh(Fix::from_i32(2)).raw(), 5_656_291_096);
assert_eq!(acosh(Fix::ONE), Fix::ZERO);                    // domain clamp
assert_eq!(atanh(Fix::from_raw(4294967295)).raw(), 49_121_233_785);
assert_eq!(atanh(Fix::ONE), Fix::MAX);                     // infinity analogue
// expm1/log1p keep relative accuracy near zero where exp/log cannot:
assert_eq!(expm1(Fix::from_raw(1)).raw(), 1);              // e^(2^-32)-1 == 2^-32
assert_eq!(log1p(Fix::from_raw(1)).raw(), 1);
assert_eq!(expm1(Fix::ONE).add(Fix::ONE), swmath::exp(Fix::ONE));
// and the f64 wrappers convert at both boundaries:
assert_eq!(tanh_f64(1.0), 0.7615941560361534);
assert_eq!(tanh_f64(f64::INFINITY), 1.0);                  // saturates
assert_eq!(asinh_f64(2.0), 1.4436354751233011);
assert_eq!(acosh_f64(0.5), 0.0);                           // domain clamp
assert_eq!(atanh_f64(1.0), 2147483648.0);                  // the +-MAX rail

// M11: the wide internal mode — one rounding at the Q31.32 boundary:
assert_eq!(exp_wide(Fix::from_f64(1.0)).raw(), 11_674_931_555); // e, correctly rounded
assert_eq!(exp_wide(Fix::from_raw(1)).raw(), 4_294_967_297);    // e^(2^-32) exact
assert_eq!(log_wide(Fix::from_f64(2.0)).raw(), 2_977_044_472);  // ln 2
assert_eq!(log_wide(Fix::ZERO), Fix::MIN);                      // the ln(0+) rail
assert_eq!(expm1_wide(Fix::from_raw(1)).raw(), 1);              // e^(2^-32)-1 == 2^-32
assert_eq!(log1p_wide(Fix::from_raw(1)).raw(), 1);
assert_eq!(sinh_wide(Fix::from_raw(1)).raw(), 1);               // sinh(2^-32) == 2^-32
assert_eq!(cosh_wide(Fix::ZERO), Fix::ONE);                     // exact at zero
assert_eq!(tanh_wide(Fix::MAX), Fix::ONE);                      // saturates at +-1
assert_eq!(asinh_wide(Fix::MAX).raw(), 95_265_423_098);         // ln(2*MAX), no rail
assert_eq!(acosh_wide(Fix::from_i32(2)).raw(), 5_656_291_098);
assert_eq!(atanh_wide(Fix::ONE), Fix::MAX);
// the Wq-native cores run directly on the wider grid (1 wide ulp = 2^-64):
let e = swmath::wexp(Wq::from_bits(1, 0));                      // e at Q63.64
assert_eq!((e.hi(), e.lo()), (2, 13_249_961_062_380_153_451));
let l = swmath::wlog(Wq::from_bits(2, 0));                      // ln 2 at Q63.64
assert_eq!((l.hi(), l.lo()), (0, 12_786_308_645_202_655_660));

// M12: interpolation — exact on the grid, one rounding at the boundary:
let pts = [Fix::from_i32(0), Fix::from_i32(1), Fix::from_i32(2), Fix::from_i32(3)];
assert_eq!(lerp(pts[0], Fix::from_i32(10), Fix::from_f64(0.25)), Fix::from_f64(2.5));
assert_eq!(lerp(pts[0], pts[1], Fix::from_raw(1)).raw(), 1);     // a tie rounds up
assert_eq!(hermite4(pts[0], pts[1], pts[2], pts[3], Fix::from_f64(0.25)), Fix::from_f64(1.25));
assert_eq!(hermite4(pts[0], pts[1], pts[2], pts[3], Fix::ZERO), pts[1]); // exact endpoint
assert_eq!(hermite4_f64(0.0, 0.0, 0.0, 1.0, 0.5), -0.0625);      // the tangent term
let w = wlerp(Wq::MAX, Wq::MIN, Wq::from_bits(0, 1 << 62));      // 1/4 across the rails
assert_eq!(w.hi(), (1i64 << 62) - 1);                            // exact at the wide grid

// M13: mapping — the same exactness, one rounding at the boundary:
let (zero, one) = (Fix::ZERO, Fix::ONE);
assert_eq!(map_range(Fix::from_f64(0.75), zero, one, one, zero), Fix::from_f64(0.25));
assert_eq!(map_range(Fix::from_i32(2), zero, one, zero, Fix::from_i32(10)), Fix::from_i32(20));
assert_eq!(map_range(Fix::from_f64(0.5), zero, one, Fix::MIN, Fix::MAX), Fix::ZERO);
assert_eq!(smoothstep(zero, one, Fix::from_f64(0.25)), Fix::from_f64(0.15625));
assert_eq!(smoothstep(zero, one, zero), zero);                   // exact endpoint
assert_eq!(smoothstep(zero, one, Fix::from_i32(2)), one);        // ratio clamps first
assert_eq!(smoothstep01(Fix::from_i32(-1)), zero);               // the pure curve clamps too

// M14: wrapping arithmetic — modular on the ROUNDED result:
assert_eq!(Fix::MAX.wrapping_mul(Fix::from_i32(2)).raw(), -2);   // 2^64 - 2 wraps to -2
assert_eq!(Fix::MIN.wrapping_mul(Fix::MIN), zero);               // 2^94 is a multiple of 2^64
assert_eq!(Fix::from_f64(0.5).wrapping_div(Fix::from_raw(1)), Fix::MIN); // +2^63 wraps
assert_eq!(Fix::from_f64(0.5).div(Fix::from_raw(1)), one);       // ... div clamps to MAX
assert_eq!(Fix::MIN.abs(), one);                                 // saturating |MIN| = MAX
assert_eq!(Fix::MIN.wrapping_abs(), Fix::MIN);                   // modular |MIN| = MIN
assert_eq!(Fix::MIN.checked_neg(), None::<Fix>);                 // None exactly at the corner

// M21: fused multiply-accumulate — one exact sum, one rounding:
assert_eq!(fma(Fix::from_f64(1.5), Fix::from_f64(2.0), Fix::from_f64(0.25)), Fix::from_f64(3.25));
assert_eq!(fma(Fix::MAX, Fix::from_f64(1.5), Fix::MIN).raw(), (1i64 << 62) - 1); // the true sum
assert_eq!(Fix::MAX.mul(Fix::from_f64(1.5)).add(Fix::MIN).raw(), -1); // the railed split form
assert_eq!(fma(Fix::from_raw(3), Fix::from_raw(1 << 31), Fix::from_raw(-2)), Fix::ZERO); // tie up
assert_eq!(Fix::MAX.checked_fma(Fix::from_i32(2), Fix::ZERO), None);
assert_eq!(Fix::MAX.checked_fma(Fix::from_f64(1.5), Fix::MIN).map(Fix::raw), Some((1i64 << 62) - 1));
assert_eq!(Fix::MAX.wrapping_fma(Fix::from_i32(2), Fix::ZERO).raw(), -2);
assert_eq!(Fix::MIN.wrapping_fma(Fix::MIN, Fix::ONE), Fix::ONE); // 2^94 drops out mod 2^64
assert_eq!(fma_f64(1.5, 2.0, 0.25), 3.25);
assert_eq!(fma_f64(f64::NAN, 2.0, 5.0), 5.0);                    // NaN decodes to zero

// M22: buffer reductions — exact accumulators, one final step:
assert_eq!(sum(&[Fix::MAX, Fix::MAX, Fix::MIN]).raw(), i64::MAX - 1); // the true total
assert_eq!(Fix::MAX.add(Fix::MAX).add(Fix::MIN).raw(), -1);      // the railed fold
let qs = [Fix::from_raw(5), Fix::from_raw(5)];
let quarter = Fix::from_raw(1 << 30);
assert_eq!(dot(&qs, &[quarter, quarter]), Some(Fix::from_raw(3))); // 2.5 ties up
assert_eq!(qs[0].mul(quarter).add(qs[1].mul(quarter)), Fix::from_raw(2)); // the fold
assert_eq!(mean(&[Fix::MAX, Fix::MAX, Fix::MAX]), Fix::MAX);     // the true total / 3
assert_eq!(rms(&[Fix::ONE, Fix::from_i32(7)]), Fix::from_i32(5)); // sqrt(25) exact
assert_eq!(rms(&[Fix::from_raw(3), Fix::ZERO, Fix::ZERO, Fix::ZERO]), Fix::from_raw(2));
assert_eq!(energy(&[Fix::from_i32(3), Fix::from_i32(4)]), Fix::from_i32(25));
assert_eq!(min(&[Fix::from_i32(3), Fix::from_i32(-2)]), Some(Fix::from_i32(-2)));
assert_eq!(argmin(&[Fix::from_i32(3), Fix::from_i32(-2)]), Some(1));
assert_eq!(wrapping_sum(&[Fix::MAX, Fix::MAX]).raw(), -2);       // mod 2^64 raws

// M23: Lambert W — both real branches of the inverse of w*e^w:
assert_eq!(lambert_w0(Fix::ZERO), Fix::ZERO);                    // W(0) = 0, exact
assert_eq!(lambert_w0(Fix::from_i32(-1)), Fix::ZERO);            // no real W
assert_eq!(lambert_w0(Fix::from_raw(11674931555)).raw(), 1 << 32); // W(e) = 1
assert_eq!(lambert_w0(Fix::from_raw(5954088942)).raw(), 2977044471); // W(2ln2) = ln2
assert_eq!(lambert_w0(Fix::ONE).raw(), 2435861884);              // omega = W(1)
assert_eq!(lambert_wm1(Fix::from_raw(-1488522235)).raw(), -5954088953); // -2ln2
assert_eq!(lambert_wm1(Fix::ZERO), Fix::ZERO);                   // no branch for x >= 0

// M15: BFP FFT — in place, block exponent tracks every rescale:
let mut re = [Fix::from_i32(1), Fix::from_i32(2), Fix::from_i32(3), Fix::from_i32(4)];
let mut im = [Fix::ZERO; 4];
let e = fft_bfp(&mut re, &mut im).unwrap();                      // radix-2 DIT, forward sign
assert_eq!(re[0], Fix::from_i32(10));                            // DC bin: exact for integers
let e2 = ifft_bfp(&mut re, &mut im, e).unwrap();                 // IDFT = conj(FFT(conj(X)))/N
assert_eq!((re[0].raw() * 4, e2), (4 * (1i64 << 32), -2));       // values recover; 1/N in the exp

// M16/M17: windows — in place, symmetric by mirror construction:
let mut w = [Fix::ZERO; 256];
flattop(&mut w);                                                 // cosine-sum window
bartlett(&mut w);                                                // shape window: 1 - t
tukey(&mut w, Fix::from_f64(0.5));                               // tapered cosine, alpha = 0.5
let half: i64 = 1i64 << 32;                                      // alpha as a raw value is fine too
tukey(&mut w, Fix::from_raw(half / 2));
kaiser(&mut w, Fix::from_f64(9.0));                              // ~-70 dB Kaiser-Bessel
dolph_chebyshev(&mut w, Fix::from_f64(5.0));                     // -100 dB equiripple sidelobes
bartlett_hann(&mut w);                                           // the 0.62/0.48/0.38 blend
kbd(&mut w, Fix::from_f64(12.5664));                             // the AAC/ffmpeg KBD MDCT window
dpss(&mut w, Fix::from_f64(4.0));                                // the Slepian multitaper window
hann_poisson(&mut w, Fix::from_f64(2.0));                        // sidelobe-free for alpha >= 2
assert_eq!(w[0], w[255]);                                        // symmetry is bit-exact
assert!(w[0].raw() < 0);                                         // flat-top dips negative by design
for (n, x) in w.iter_mut().enumerate() {                         // window -> FFT pipeline
    *x = x.mul(Fix::from_i32(signal(n) as i32));
}
let e = fft_bfp(&mut w, &mut [Fix::ZERO; 256]).unwrap();         // e carries the block scale
```

## Building

Any stable Rust from 1.66 on works; the crate has zero dependencies, so
nothing is fetched from the network:

```sh
cargo test
```

`cargo test` runs in debug mode with overflow checks enabled, which doubles
as a runtime proof that no intermediate can overflow. If you keep the
toolchain inside the checkout (the author-workspace layout), point rustup
and cargo at it first:

```sh
export RUSTUP_HOME=$PWD/.rustup CARGO_HOME=$PWD/.cargo \
       PATH=$PWD/.cargo/bin:$PATH CARGO_TARGET_DIR=$PWD/target
```

## Regenerating the constants

`codegen/gen_sin_coeffs.py` (requires Python 3 + mpmath) fits fresh minimax
polynomials, quantizes them, runs an integer simulator that mirrors the Rust
pipeline op-for-op (same operand widths, same round-half-up shifts), audits
accuracy against a 60-digit reference, and rewrites `src/consts.rs` and
`tests/golden.rs`. To change polynomial degree or fixed-point format, edit
the generator and re-run it — the Rust side picks up the new constants
unchanged.

The filter-solver goldens come from `codegen/gen_filters.py`
(60-digit mpmath truths at the mirrored grid inputs, per-function
floor-model tolerances).

The Thiran goldens come from `codegen/gen_thiran.py`: the closed
form is rational in `delta`, so the expectations are computed EXACTLY
with Python Fraction arithmetic at the mirrored grid deltas and the
tested tolerance only covers the composition's own mul/div roundings.

The ADAA goldens come from `codegen/gen_adaa.py`, which also needs
no fitting: it mirrors every composition's argument chain op-for-op
in big ints (house half-up mul/div rules, saturation), evaluates the
60-digit truth at the mirrored arguments, mirrors the cascade and
guard branches in raw space, and splices its marked sections into
`src/adaa.rs` idempotently.

The panning-law goldens come from `codegen/gen_pan.py`, which also
needs no fitting: it recomputes the grid `pi/4` and `1/sqrt(2)`
constants at 60 digits, mirrors the sqrt/linear laws op-for-op in big
ints for bit-exact tables, emits 60-digit truths at the mirrored grid
angle for the sine law's house trig, and splices its marked sections
into `src/pan.rs` idempotently.

The spherical-harmonics goldens come from `codegen/gen_sh.py`, which
also needs no fitting: it recomputes the normalization table at 60
digits, mirrors the Legendre recurrence op-for-op in big ints for the
bit-exact `P` and `Y(phi=0)` tables, emits mpmath-60 truth vectors for
general `phi`, and splices its marked sections into `src/sh.rs`
idempotently.

The quaternion goldens come from `codegen/gen_quat.py`, which also needs
no fitting: it recomputes every expectation from the exact integer spec
(big ints), validates the formulas against a 60-digit mpmath reference,
self-checks the documentation anchors, and splices its marked section
into `src/quat.rs` idempotently.

The `sqrt` tables come from `codegen/gen_sqrt.py`, which needs no fitting:
it recomputes every expectation from the exact integer spec
(`math.isqrt`), cross-checks each one against a 60-digit mpmath
reference, searches the rounding-tie boundary, and splices its marked
section into `tests/golden.rs` idempotently:

```sh
SWMATH_OUT=<repo root> python3 codegen/gen_sqrt.py
```
