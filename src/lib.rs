//! # swmath
//!
//! A `no_std`, dependency-free software math library. All internal
//! arithmetic is performed on 64-bit integers (Q31.32 fixed point) — never
//! on hardware floating point — so every function returns bit-identical
//! results on any OS (Linux, Windows, OpenBSD, ...) and any CPU, in debug
//! and release builds alike.
//!
//! ## Representation
//!
//! The public scalar type is [`Fix`]: an `i64` holding
//! `value * 2^32` (31 integer bits, 32 fractional bits, ~9.6 significant
//! decimal digits). Conversions exist for `i32`, `i64`, `f32` and `f64`.
//! Input/output types are therefore configurable at the API boundary while
//! the core stays pure integer.
//!
//! ## Determinism contract
//!
//! * The core contains **zero floating-point operations** and **no `i128`**:
//!   only `+ - *` on `i64`/`u64` and arithmetic shifts, plus a software
//!   64->128-bit widening multiply, a restoring digit-by-digit square root,
//!   a restoring 128/64-bit division and a 32-bit-limb schoolbook multiplier
//!   for the Payne-Hanek reduction, all built from 32-bit limbs
//!   (`trig::Wide`). Rust defines the semantics of every one of these
//!   operations, so code generation and hardware cannot change results —
//!   including on 32-bit targets without native wide multiply.
//! * All narrowing steps round with one fixed rule: arithmetic shift right
//!   with round-half-up (toward +infinity).
//! * The `Fix` arithmetic operators (`+`, `-`, `*`, `/`, `%`, unary `-`)
//!   are total like every function: saturating rails instead of panics,
//!   identical bits in debug and release builds. `mul`/`div` narrow with
//!   the same round-half-up rule on the exact wide product/quotient, `rem`
//!   is the exact truncating remainder, and the `checked_*` variants
//!   report overflow instead of clamping.
//! * All constants (pi/2, the 192-bit 2/pi reduction constant, minimax
//!   coefficients) are hardcoded integers produced by
//!   `codegen/gen_sin_coeffs.py` at 60 decimal digits.
//! * `f32`/`f64` boundary conversions are pure integer bit manipulation in
//!   both directions (round-to-nearest, ties-to-even; saturating; NaN -> 0):
//!   they never call libm, never execute a float instruction, and never
//!   touch the FP environment.
//! * The generated test suite (`tests/golden.rs`) asserts exact equality
//!   against golden vectors, so any platform that deviates fails loudly.
//!
//! ## Accuracy
//!
//! `sin`, `cos` and `tan` reduce the argument modulo pi/2 Payne-Hanek
//! style: the quadrant count `n = round_half_up(x*2/pi)` comes from the
//! EXACT 64x192-bit product of the input magnitude with a 192-fractional-bit
//! 2/pi constant (32-bit-limb schoolbook), which is correctly rounded for
//! every `i64` input — a truncated two-limb constant would misround `n` for
//! roughly one input in 2^33 (the codegen convergent search found raw
//! inputs sitting 2^-62.4 from a half-integer of `x*2/pi`, where the old
//! two-limb path returned quadrant-flipped garbage; the new constant's
//! error, |x|*2^-193 <= 2^-162, is 99 bits below that). The reduced
//! argument `r = x - n*(pi/2)` then uses the 128-fractional-bit pi/2
//! constant, and degree-9 (sin) / degree-10 (cos) minimax polynomials run
//! on `[-pi/4, pi/4]`. The inverse functions reuse the same minimax-in-x^2
//! machinery: `asin` via the branch-point identity
//! `asin(x) = pi/2 - 2*asin(sqrt((1-x)/2))` with an exact integer square
//! root, `acos` as the exact complement of `asin`, `atan` through the
//! reciprocal `atan(x) = pi/2 - atan(1/x)` above `|x| = 1` with a
//! degree-14 polynomial below, and `atan2` by magnitude comparison against
//! that same `atan` core. Audited over 32,351 forward (including all
//! adversarial reduction points) and 52,230 inverse points against a
//! 60-digit reference (1 ulp = 2^-32):
//!
//! * `sin`: max 0.98 ulp, exactly odd;
//! * `cos`: max 0.99 ulp, exactly even;
//! * `tan`: max 1.00 ulp (absolute for |tan| <= 1, relative to |tan| near
//!   the poles), exactly odd, saturating at its poles;
//! * `asin`: max 1.86 ulp on `|x| <= 1` (saturating outside), exactly odd,
//!   `asin(x) + acos(x) == pi/2` bit-exact;
//! * `acos`: max 2.08 ulp, `acos(-x) == pi - acos(x)` bit-exact;
//! * `atan`: max 1.23 ulp over the full domain, exactly odd;
//! * `atan2`: max 1.45 ulp, exactly antisymmetric in `y`, IEEE-style
//!   quadrant handling (no signed zero: `atan2(0, x < 0) = pi`,
//!   `atan2(0, 0) = 0`).
//!
//! `exp` and `log` run on the same integer core. `exp(x) = 2^k * exp(r)`
//! with the octave count `k = round_half_up(x*log2(e))` from the EXACT
//! 64x128-bit product with a 128-fractional-bit log2(e) constant (ties are
//! impossible: log2(e) is irrational), `r = x - k*ln2` against the
//! 128-fractional-bit ln2 constant, and a degree-9 minimax in `r` on
//! `[-ln2/2, ln2/2]`; it saturates to `Fix::MAX` for `x >= 31*ln2`
//! (about 21.49, the boundary reproduced exactly by `exp(r) >= 1`) and
//! to `Fix::ZERO` for `x <= -33*ln2` (about -22.87) — the internal
//! `|x| = 24` constant is only a coarse pre-guard. `log(x)` normalizes
//! `x = 2^k * m` exactly (m in [1, 2)) and
//! evaluates `log(m) = 2*atanh((m-1)/(m+1))` with the EXACT rational
//! coefficients `1/(2n+1)` (series tail < 2^-38); non-positive inputs
//! saturate to `Fix::MIN`. Audited over 12,605 exp and 13,338 log points
//! (including the nearest integer to every octave boundary of exp and
//! every power of two for log): exp max 1 ulp, log max 1 ulp (absolute
//! for |result| <= 1, relative above).
//!
//! `sqrt` is the exactly-rounded member of the family: the input
//! `x = raw * 2^-32` is squared up to the exact 96-bit integer
//! `N = raw * 2^32` (a bit shift — no rounding before the root), a 48-step
//! restoring digit-by-digit square root built from shifts, subtracts and
//! compares alone (it never multiplies, divides, or touches a float)
//! yields the exact floor root and remainder, and one round-half-up step
//! finishes. A rounding tie would require `N - root^2 == root + 1/4`,
//! impossible for integers, so the result is the *nearest* representable
//! value for every input: correctly rounded with max error < 0.5 ulp,
//! zero constants, perfect-square inputs exact. Negative inputs return
//! `Fix::ZERO` (the limit of sqrt at 0 from above) and the result never
//! saturates: `sqrt` maps `[0, 2^31)` into `[0, 46341)`, far inside the
//! Q31.32 range.
//!
//! `Fix` itself is a first-class arithmetic type: `+`, `-`, `*`, `/`, `%`
//! and unary `-` are implemented with the same rules as the function
//! family. `+`/`-` saturate at the rails (`MAX + ONE == MAX`, never a
//! panic, identical in debug and release); unary `-` saturates so
//! `a - b == a + (-b)` for every pair (`-MIN == MAX`, the IEEE-754
//! `negate` analogue). `mul` forms the exact Q62.64 product with the
//! software 128-bit multiplier and narrows half-up, so dyadic products
//! are exact and half-grid ties round toward +infinity (`-2^-32 * 0.5 ==
//! 0`). `div` computes the quotient magnitude through the restoring
//! divider with the divisor kept `<= 2^63` for *every* operand pair and
//! folds the sign in afterwards: `MIN / 1.0` is exactly `MIN`, `MIN / -1`
//! (true value `+2^63`) clamps to `MAX`, `x / 0` rails by the numerator's
//! sign, and `0 / 0 == ZERO`, the NaN analogue of `from_f64`. `rem` is
//! the exact truncating remainder (the Q31.32 scale cancels; `MIN % -1 ==
//! 0` is exact) and pairs with truncation, not with the half-up `/` — an
//! asymmetry the docs state explicitly. `checked_add` .. `checked_div`
//! return `None` instead of clamping; `checked_div` decides overflow with
//! an exact 64-bit limb comparison (no division, no `u128`). The whole
//! operator suite is verified against independent exact-integer
//! references: dense boundary sweeps, deterministic full-range
//! pseudo-random sweeps, the adversarial tie families (every odd raw
//! times `2^31` for `mul`, every odd raw over `2^33` for `div`), and the
//! saturation edges around `MIN` and `MAX`.
//!
//! The algebraic family completes the exactly-rounded set: `hypot(x, y)`
//! forms `x^2 + y^2` exactly (two 128-bit limb products and one 128-bit
//! add — no cancellation, no overflow-scaling, structurally impossible in
//! this integer domain) and takes a 64-step digit-by-digit square root of
//! the exact sum with a 128-bit remainder; `cbrt` shifts the raw input
//! into the exact 128-bit target `|x_raw| * 2^64` (the `2^-32` scale has
//! cube root `2^(64/3)`, compensated exactly) and takes a 43-step
//! digit-by-digit cube root whose one quadratic trial `12*q^2 + 6*q + 1`
//! reuses the wide multiplier. Both return the *nearest* representable
//! value to the true function value — max error < 0.5 ulp — because a
//! rounding tie would need `2*rem` (even) to equal one full root step
//! (odd: `2*root + 1`, and `3*q*(q+1) + 1` for the cube). `hypot` is
//! exactly even in both arguments with `hypot(x, 0) == x` (perfect
//! squares exact, `hypot(3, 4) == 5`), agrees bit-for-bit with `sqrt` on
//! `hypot(1, 1) == sqrt(2)`, and saturates at `MAX` only for magnitudes
//! near `+-2^31`; `cbrt` is exactly odd (`cbrt(-x) == -cbrt(x)`, `MIN`
//! included), exact on dyadic cubes (`cbrt(8) == 2`, `cbrt(0.125) ==
//! 0.5`), and never saturates. Both are `const fn` like the rest of the
//! core, and both carry adversarial tests against independent `u128`
//! references, including a generated near-tie table pinning both grid
//! points around every boundary.
//!
//! The fused multiply-accumulate (M21) joins the operator suite:
//! [`fma`](fma::fma) computes `a * b + c` as one exact 128-bit sum
//! (`|a_raw * b_raw + c_raw * 2^32| <= 2^126 + 2^95 < 2^127`, a full bit
//! of headroom) and a single round-half-up narrowing — wherever the true
//! sum fits the type the result is its nearest representable value, the
//! correctly-rounded contract class of `lerp`/`hypot`/`sqrt`. Because
//! the addend is an integer number of grid steps, `fma` is
//! bit-identical to `a.mul(b).add(c)` in range (proven, audited over 12k
//! draws); the fused form's work is the saturation paths, where the
//! split form's product rails before the addend can pull the sum back —
//! `fma(MAX, 1.5, MIN)` returns the true sum `2^30 - 2^-32` exactly
//! where `MAX * 1.5 + MIN` returns `-2^-32`. `checked_fma` and
//! `wrapping_fma` complete the triple (the modular form wraps the
//! ROUNDED sum, the M14 rule), and the wide core `Wq::fma` repeats the
//! construction on the exact 256-bit sum at Q63.64. There is
//! deliberately no `fma_wide` wrapper: `fma` has one rounding by
//! construction, so a wide pipeline would return identical bits.
//!
//! The buffer reductions (M22) take the same exact-accumulation
//! philosophy to whole slices: [`sum`](reduce::sum) accumulates the
//! exact total in the 128-bit register and clamps once
//! (`sum(&[MAX, MAX, MIN])` is the true total `2^63 - 2`, where the
//! pairwise fold rails `MAX + MAX` first and lands on `-2^-32`);
//! [`dot`](reduce::dot) and [`energy`](reduce::energy) accumulate the
//! exact products in the 256-bit register and round ONCE — the
//! correctly-rounded `Σ a_i b_i` / `Σ x_i^2`, observable against the
//! term-by-term `mul` fold; [`mean`](reduce::mean) divides the exact
//! total once with the exact `Fix::div` tie fold; and
//! [`rms`](reduce::rms) resolves `round_half_up(sqrt(E / N))` over the
//! exact rational radicand — floor root of the integer quotient plus
//! the integer tie test `4 * rem >= N` — so it is correctly rounded
//! with constant buffers exact (`rms` of `N` copies of `c` is `|c|`).
//! The selectors [`min`](reduce::min)/[`max`](reduce::max) (and the
//! `arg` twins) return `None` on the empty slice; the arithmetic
//! reductions return `ZERO`, the empty-sum identity, by documented
//! convention; `wrapping_sum`/`wrapping_dot` complete the M14 modular
//! pattern at buffer scale.
//!
//! The Lambert W family (M23) inverts `w e^w = x` on both real branches:
//! [`lambert_w0`](lambert::lambert_w0) (principal, `W >= -1`) and
//! [`lambert_wm1`](lambert::lambert_wm1) (lower, `W <= -1`), each with a
//! wide `Wq` core (`wlambert_w0`/`wlambert_wm1`) and f32/f64 wrappers.
//! Seeds come from the exact branch-point reversion series
//! (`1, -1/3, 11/72, -43/540, ...`, Fraction-derived by the generator)
//! and the log asymptotics, then a restructured Halley iteration —
//! refactored into two divisions so no intermediate can saturate the
//! wide multiplier — polishes to the wide-grid noise floor. The
//! denominator `h = e^w - (w+2)r/(2(w+1)^2)` is provably positive
//! on-branch, so the step always moves toward the root. Audited against
//! mpmath at 60 digits with the documented `wexp`/`wlog` errors
//! propagated adversarially: the principal branch lands within a hair
//! of correctly rounded over the whole domain, the lower branch carries
//! a documented ~13-raw tail floor from the wide exp's own grid.
//!
//! The power family (M9) rounds out the transcendental set: `exp2(x) =
//! 2^floor(x) * 2^r` with an EXACT octave split (`k = floor(x)` is a pure
//! arithmetic shift of the raw word — no constant, no sign case) and a
//! degree-10 Chebyshev fit of `2^r` on `[0, 1]` whose constant term is
//! pinned to exactly `2^62`, making `exp2(j) == 2^j` exact for every
//! representable integer exponent and `exp2(0.5)` bit-identical to
//! `sqrt(2)`; audited at 0.001 ulps — the best-behaved transcendental in
//! the library. `log2(x) = k + ln(m)*log2(e)` reuses log's exact series
//! (shared `logm62_of` body) and multiplies once by the 128-fractional-bit
//! `log2(e)` limbs; the octave enters exactly, so `log2(2^j) == j`
//! bit-exactly everywhere (which `log` cannot do), audited at 0.083 ulps —
//! better than `log` itself. `powi` is exponentiation by squaring over the
//! saturating multiply: the definitional spec is the mul chain (what
//! hand-written `x*x*...` produces), dyadic-exact results come out exact,
//! negative exponents finish with one house-divider reciprocal, and rails
//! compose honestly (`powi(MIN, 2) == MAX`, `powi(MIN, 3) == MIN`,
//! `powi(MIN, MIN) == 2`). `powf(x, y) = exp(y * log x)` composes the
//! existing cores: exact `x^0 == 1` and `1^y == 1`, `x <= 0` follows log's
//! rail to reproduce the limits of `0^y` (`y > 0 -> 0`, `y < 0 -> MAX`),
//! and the accuracy budget is the composition's — 1.53 ulps max for
//! `|y| <= 1`, growing linearly in `|y|` (7.16 at `|y| = 8`) because log's
//! 1-ulp error is amplified by the exponent.
//!
//! The hyperbolic family (M10) closes the transcendental set, built on the
//! exp/log/expm1/log1p cores and the exact sqrt: `sinh`/`cosh` run a pinned
//! series on `|x| <= 1/2` (the square enters at exact `2^64` scale, never
//! through a rounded multiply), `(exp +- exp(-x))/2` up to `|x| = 21`, and
//! the exact identities `e^(x-ln2) -+ e^(-x-ln2)` above — which keep working
//! past exp's own saturation boundary, so exp's rail IS the sinh/cosh rail
//! (both saturate at exactly `32*ln2`). `tanh = expm1(2x)/(1 + exp(2x))`
//! below 1.5 and `1 - 2t/(1+t)` above, saturating at exactly `+-1`;
//! `acosh` clamps `x <= 1` to `0` (the domain edge, sqrt's convention)
//! and forms its radicand at exact `2^64` scale near `x = 1` (rounding
//! `t^2` first would cost ~8 raw ulps); `asinh` and `acosh` never
//! saturate (their largest values, `ln(2*MAX) = 22.18`, fit the type —
//! the `ln(x) + ln2` tail split keeps `asinh` reachable where a naive
//! `log(2x)` would break for `|x| > MAX/2`); `atanh` rails `|x| >= 1`
//! to `+-MAX` and its
//! difference form survives all the way to `x = 1 - 2^-32`. `expm1` and
//! `log1p` are the accuracy workhorses the family leans on: pinned
//! minimax-in-`x` series below `|x| = 1/2` give RELATIVE accuracy near zero
//! that `exp(x) - 1` and `log(1 + x)` structurally cannot (`expm1(2^-32) ==
//! 2^-32`, `log1p(2^-32) == 2^-32`, bit-exact), and their rails compose
//! with exp's and log's. Audited over ~132k in-range points against a
//! 60-digit reference (1 ulp = 2^-32, absolute for |result| <= 1, relative
//! above): expm1 0.825, log1p 0.500, sinh 0.755, cosh 0.687, tanh 0.696,
//! asinh 0.500, acosh 1.696, atanh 0.978 ulps maximum — the acosh floor is
//! the honest inverse-pair cost (a 1-ulp `cosh` error passes through the
//! inverse amplified by `1/sinh`).
//!
//! # Examples
//!
//! ```
//! use swmath::{
//!     acos, acosh, acosh_f64, asin, asinh, asinh_f64, atan, atan2, atan2_f64, atanh, atanh_f64,
//!     argmin, cbrt, cos, cosh, dot, energy, exp, exp2, exp2_f64, expm1, fma, fma_f64, hypot,
//!     lambert_w0, lambert_wm1, log1p, log2, log2_f64, mean, min, powf,
//!     powf_f64, powi, powi_f64,
//!     rms, slerp, sin, sinh, sqrt, sqrt_f64, sum, tan, tanh, tanh_f64, Fix, Quat,
//!     acn, assoc_legendre, real_sh, pan_linear, pan_sine, pan_sqrt,
//! };
//!
//! // f64 in, fixed point out (this point sits ~0.17 ulp from the true value):
//! let y = sin(Fix::from_f64(0.5));
//! assert_eq!(y.raw(), 2_059_117_009); // value 0.47942553856410086155
//! assert_eq!(y.to_f64(), 0.47942553856410086155);
//!
//! // Raw Q31.32 bits in and out (sine of exactly 1.0):
//! assert_eq!(sin(Fix::from_raw(1i64 << 32)).raw(), 3_614_090_360);
//! assert_eq!(sin(Fix::from_raw(-1i64 << 32)).raw(), -3_614_090_360);
//!
//! // cos and tan share the same reduction and I/O types:
//! assert_eq!(cos(Fix::from_raw(1i64 << 32)).raw(), 2_320_580_733);
//! assert_eq!(tan(Fix::from_raw(1i64 << 32)).raw(), 6_689_015_244);
//!
//! // tan saturates at its poles instead of failing:
//! let half_pi = Fix::from_f64(core::f64::consts::FRAC_PI_2);
//! assert_eq!(tan(half_pi), Fix::MAX);
//! assert_eq!(tan(-half_pi), Fix::MIN);
//!
//! // Inverse functions on the same Fix pipeline:
//! assert_eq!(asin(Fix::from_f64(0.25)).raw(), 1_085_253_432);
//! assert_eq!(atan(Fix::ONE).raw(), 3_373_259_426); // exactly pi/4
//! assert_eq!(atan2(Fix::ONE, -Fix::ONE).raw(), 10_119_778_278); // 3pi/4
//!
//! // asin + acos is pi/2 bit-exactly for every input:
//! let x = Fix::from_f64(0.25);
//! assert_eq!(asin(x).raw() + acos(x).raw(), 6_746_518_852);
//!
//! // f64 convenience wrappers for the whole family (3pi/4 to grid precision,
//! // about 0.22 ulp of Q31.32 below the exact value):
//! assert_eq!(atan2_f64(1.0, -1.0), 2.3561944901011884);
//!
//! // sqrt is the exactly-rounded member of the family (nearest
//! // representable value, < 0.5 ulp, ties impossible):
//! assert_eq!(sqrt(Fix::from_f64(2.0)).raw(), 6_074_001_000); // 1.4142135623842478
//! assert_eq!(sqrt(Fix::from_raw(9i64 << 32)).raw(), 3i64 << 32); // exact 3.0
//! assert_eq!(sqrt_f64(2.0), 1.4142135623842478);
//! // negative inputs return the limit of sqrt at 0 from above:
//! assert_eq!(sqrt(Fix::from_f64(-4.0)), Fix::ZERO);
//!
//! // M7: the arithmetic operators are total (saturating) and share the
//! // house rounding rule:
//! let x = Fix::from_f64(1.5);
//! assert_eq!(x * Fix::from_f64(2.0), Fix::from_i32(3)); // exact product
//! assert_eq!(Fix::ONE.div(Fix::from_i32(3)).raw(), 1_431_655_765); // 1/3
//! assert_eq!(Fix::from_i32(2).div(Fix::from_i32(3)).raw(), 2_863_311_531); // 2/3 up
//! assert_eq!(Fix::from_raw(3) / Fix::from_raw(1i64 << 33), Fix::from_raw(2)); // tie up
//! assert_eq!(Fix::MAX + Fix::ONE, Fix::MAX); // rail, not panic
//! assert_eq!(-Fix::MIN, Fix::MAX); // saturating negate keeps a-b == a+(-b)
//! assert_eq!(Fix::ONE.div(Fix::ZERO), Fix::MAX); // x/0 rails
//! assert_eq!(Fix::ZERO.div(Fix::ZERO), Fix::ZERO); // NaN analogue
//! assert_eq!(Fix::MAX.checked_add(Fix::ONE), None); // overflow report
//!
//! // M8: hypot and cbrt join sqrt in the exactly-rounded set:
//! assert_eq!(hypot(Fix::from_i32(3), Fix::from_i32(4)), Fix::from_i32(5));
//! assert_eq!(hypot(Fix::ONE, Fix::ONE), sqrt(Fix::from_f64(2.0)));
//! assert_eq!(hypot(Fix::MIN, Fix::ZERO), Fix::MAX); // true value 2^31 rails
//! assert_eq!(cbrt(Fix::from_i32(8)), Fix::from_i32(2));
//! assert_eq!(cbrt(Fix::from_f64(0.125)), Fix::from_f64(0.5));
//! assert_eq!(cbrt(Fix::MIN).raw(), -5_541_191_377_757); // odd, no rail
//! assert_eq!(cbrt(Fix::from_f64(2.0)).raw(), 5_411_319_705);
//!
//! // M9: powers — exp2/log2 are exact on integers and powers of two:
//! assert_eq!(exp2(Fix::from_i32(10)), Fix::from_i32(1024));
//! assert_eq!(exp2(Fix::from_f64(0.5)).raw(), 6_074_001_000); // == sqrt(2)
//! assert_eq!(exp2(Fix::from_i32(31)), Fix::MAX); // 2^31 leaves the type
//! assert_eq!(log2(Fix::from_i32(8)), Fix::from_i32(3)); // exact
//! assert_eq!(log2(Fix::from_i32(3)).raw(), 6_807_362_106);
//! // powi is the mul chain (exact where dyadic); powf composes exp*log:
//! assert_eq!(powi(Fix::from_i32(2), 10), Fix::from_i32(1024));
//! assert_eq!(powi(Fix::MIN, 2), Fix::MAX); // rails compose honestly
//! assert_eq!(powf(Fix::ZERO, -Fix::ONE), Fix::MAX); // 0^(-1) limit
//! assert_eq!(powf(Fix::from_i32(2), Fix::from_f64(0.5)).raw(), 6_074_001_000);
//! // and the f32/f64 wrappers convert at both boundaries:
//! assert_eq!(exp2_f64(10.0), 1024.0);
//! assert_eq!(exp2_f64(0.5), sqrt_f64(2.0)); // cross-agreement survives
//! assert_eq!(log2_f64(8.0), 3.0);
//! assert_eq!(log2_f64(-4.0), -2147483648.0); // MIN rail as a float
//! assert_eq!(powi_f64(2.0, 10), 1024.0);
//! assert_eq!(powf_f64(2.0, 0.5), sqrt_f64(2.0));
//! assert_eq!(powf_f64(f64::NAN, 2.0), 0.0); // NaN -> 0^y rails
//!
//! // M10: the hyperbolic family, on the same cores:
//! assert_eq!(sinh(Fix::from_i32(1)).raw(), 5_047_450_693); // sinh(1)
//! assert_eq!(cosh(Fix::ZERO), Fix::ONE); // exact at zero
//! assert_eq!(tanh(Fix::MAX), Fix::ONE); // saturates at exactly +-1
//! assert_eq!(asinh(Fix::MAX).raw(), 95_265_423_098); // ln(2*MAX), no rail
//! assert_eq!(acosh(Fix::from_i32(2)).raw(), 5_656_291_096);
//! assert_eq!(atanh(Fix::from_raw(4294967295)).raw(), 49_121_233_785);
//! assert_eq!(atanh(Fix::ONE), Fix::MAX); // the infinity analogue
//! // expm1/log1p keep relative accuracy near zero where exp/log cannot:
//! assert_eq!(expm1(Fix::from_raw(1)).raw(), 1); // e^(2^-32) - 1 == 2^-32
//! assert_eq!(log1p(Fix::from_raw(1)).raw(), 1);
//! assert_eq!(expm1(Fix::ONE).add(Fix::ONE), exp(Fix::ONE)); // composition
//! // and the f64 wrappers convert at both boundaries:
//! assert_eq!(tanh_f64(1.0), 0.7615941560361534);
//! assert_eq!(tanh_f64(f64::INFINITY), 1.0);
//! assert_eq!(asinh_f64(2.0), 1.4436354751233011);
//! assert_eq!(acosh_f64(0.5), 0.0); // domain clamp
//! assert_eq!(atanh_f64(1.0), 2147483648.0);
//!
//! // M21: the fused multiply-accumulate — one exact sum, one rounding:
//! assert_eq!(fma(Fix::from_f64(1.5), Fix::from_f64(2.0), Fix::from_f64(0.25)), Fix::from_f64(3.25));
//! assert_eq!(fma(Fix::MAX, Fix::from_f64(1.5), Fix::MIN).raw(), (1i64 << 62) - 1); // the true sum
//! assert_eq!(Fix::MAX.mul(Fix::from_f64(1.5)).add(Fix::MIN).raw(), -1); // the railed split form
//! assert_eq!(fma(Fix::from_raw(3), Fix::from_raw(1 << 31), Fix::from_raw(-2)), Fix::ZERO); // tie up
//! assert_eq!(Fix::MAX.checked_fma(Fix::from_i32(2), Fix::ZERO), None);
//! assert_eq!(Fix::MIN.wrapping_fma(Fix::MIN, Fix::ONE), Fix::ONE); // 2^94 drops out mod 2^64
//! assert_eq!(fma_f64(1.5, 2.0, 0.25), 3.25);
//! assert_eq!(fma_f64(f64::NAN, 2.0, 5.0), 5.0); // NaN decodes to zero
//!
//! // M22: the buffer reductions — exact accumulators, one final step:
//! assert_eq!(sum(&[Fix::MAX, Fix::MAX, Fix::MIN]).raw(), i64::MAX - 1); // the true total
//! assert_eq!(Fix::MAX.add(Fix::MAX).add(Fix::MIN).raw(), -1); // the railed fold
//! let xs = [Fix::from_raw(5), Fix::from_raw(5)];
//! let quarter = Fix::from_raw(1 << 30);
//! assert_eq!(dot(&xs, &[quarter, quarter]), Some(Fix::from_raw(3))); // 2.5 ties up
//! assert_eq!(xs[0].mul(quarter).add(xs[1].mul(quarter)), Fix::from_raw(2)); // the fold
//! assert_eq!(mean(&[Fix::MAX, Fix::MAX, Fix::MAX]), Fix::MAX); // the true total / 3
//! assert_eq!(rms(&[Fix::ONE, Fix::from_i32(7)]), Fix::from_i32(5)); // sqrt(25) exact
//! assert_eq!(rms(&[Fix::from_raw(3), Fix::ZERO, Fix::ZERO, Fix::ZERO]), Fix::from_raw(2));
//! assert_eq!(energy(&[Fix::from_i32(3), Fix::from_i32(4)]), Fix::from_i32(25));
//! assert_eq!(min(&[Fix::from_i32(3), Fix::from_i32(-2)]), Some(Fix::from_i32(-2)));
//! assert_eq!(argmin(&[Fix::from_i32(3), Fix::from_i32(-2)]), Some(1));
//!
//! // M23: Lambert W — both real branches of the inverse of w*e^w:
//! assert_eq!(lambert_w0(Fix::ZERO), Fix::ZERO); // W(0) = 0, exact
//! assert_eq!(lambert_w0(Fix::from_i32(-1)), Fix::ZERO); // no real W
//! assert_eq!(lambert_w0(Fix::from_raw(11674931555)).raw(), 1 << 32); // W(e) = 1
//! assert_eq!(lambert_w0(Fix::from_raw(5954088942)).raw(), 2977044471); // W(2ln2) = ln2
//! assert_eq!(lambert_w0(Fix::ONE).raw(), 2435861884); // omega = W(1)
//! assert_eq!(lambert_wm1(Fix::from_raw(-1488522235)).raw(), -5954088953); // -2ln2
//! assert_eq!(lambert_wm1(Fix::ZERO), Fix::ZERO); // the lower branch has no 0
//!
//! // M27: quaternions — the Hamilton algebra on the Q31.32 grid:
//! assert_eq!(Quat::I.mul(Quat::J), Quat::K); // i*j = k, exact
//! assert_eq!(Quat::J.mul(Quat::I), Quat::K.neg()); // anticommutative
//! let h = Fix::ONE.div(Fix::from_i32(2));
//! let unit = Quat::new(h, h, h, h); // (1+i+j+k)/2
//! assert_eq!(unit.norm(), Fix::ONE); // a unit quaternion, exactly
//! assert_eq!(unit.inverse(), Quat::new(h, h.neg(), h.neg(), h.neg()));
//! let z90 = Quat::from_axis_angle(Fix::ZERO, Fix::ZERO, Fix::ONE, Fix::from_raw(6_746_518_852));
//! let (x, y, _) = z90.rotate(Fix::ONE, Fix::ZERO, Fix::ZERO); // x axis -> y axis
//! assert!(x.raw().abs() <= 4 && (y.raw() - (1i64 << 32)).abs() <= 4);
//! assert_eq!(slerp(Quat::I, Quat::K, Fix::ZERO), Quat::I); // exact endpoints
//!
//! // M28: real spherical harmonics — the orthonormal tesseral family
//! // on the Q31.32 grid (l <= 4, the 25 Ambisonics 4th-order channels):
//! assert_eq!(real_sh(0, 0, Fix::ONE, Fix::ZERO).raw(), 1_211_587_905); // Y_0^0 = 1/sqrt(4 pi)
//! assert_eq!(real_sh(1, 0, Fix::ONE, Fix::ZERO).raw(), 2_098_531_809); // the pole, exact
//! assert_eq!(real_sh(1, 1, Fix::ZERO, Fix::ZERO).raw(), -2_098_531_809); // the equator, exact
//! assert_eq!(assoc_legendre(4, 4, Fix::ZERO).raw(), 105i64 << 32); // P_4^4(0), exact
//! assert_eq!(real_sh(2, 3, Fix::ONE, Fix::ZERO), Fix::ZERO); // |m| > l: the ZERO analogue
//! assert_eq!(acn(4, 4), 24); // the last of the 25 ACN channels
//!
//! // M29: panning laws — the constant-power pair and the linear pair:
//! let (l, r) = pan_sqrt(Fix::ZERO); // center = 1/sqrt(2), the -3.01 dB point
//! assert_eq!(l.raw(), 3_037_000_500);
//! assert_eq!(r.raw(), 3_037_000_500);
//! assert_eq!(pan_linear(Fix::from_i32(-1)), (Fix::ONE, Fix::ZERO)); // hard left
//! assert_eq!(pan_sine(Fix::from_i32(-1)), (Fix::ONE, Fix::ZERO)); // theta = 0, exact
//! assert_eq!(pan_linear(Fix::from_raw(1i64 << 33)), (Fix::ZERO, Fix::ONE)); // the knob rails
//!
//! // M30: ADAA — antiderivative anti-aliasing for the classic waveshapers:
//! use swmath::{adaa1_sin, adaa1_tanh, ln_cosh};
//! let x = Fix::from_f64(0.42);
//! assert_eq!(adaa1_sin(x, x), sin(x)); // a degenerate segment IS the waveshaper
//! assert_eq!(adaa1_tanh(Fix::from_f64(1.1), Fix::from_f64(-1.1)), Fix::ZERO); // even F
//! assert_eq!(ln_cosh(Fix::ZERO).raw().abs() <= 2, true); // ln(cosh 0) = 0
//!
//! // M31: Thiran allpass coefficients — maximally flat fractional delay:
//! use swmath::{thiran1, thiran2};
//! assert_eq!(thiran2(Fix::from_i32(2)), [Fix::ZERO, Fix::ZERO]); // integer = pure delay
//! assert_eq!(thiran1(Fix::ONE.div(Fix::from_i32(2)))[0].raw(), 1_431_655_765); // 1/3
//!
//! // M32: fast one-pole / SVF / RBJ biquad coefficient solvers:
//! use swmath::{rbj_lpf, svf_coeffs};
//! let fs = Fix::from_i32(48000);
//! let c = rbj_lpf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
//! assert_eq!(c.b1.raw(), 1 << 31); // dyadic-exact at f0 = Fs/4, Q = 1/2
//! let s = svf_coeffs(Fix::from_i32(1000), fs, Fix::from_i32(2));
//! assert_eq!(s.k.raw(), 1 << 31); // k = 1/Q
//! ```

#![no_std]
#![cfg_attr(test, allow(unused_imports))]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(test)]
extern crate std;

pub mod blep;
pub mod sinc;
pub mod algebraic;
pub mod elliptic;
pub mod fft;
pub mod fma;
pub mod fix;
pub mod hyperbolic;
pub mod interp;
pub mod lambert;
pub mod pow;
pub mod pan;
pub mod adaa;
pub mod filters;
pub mod quat;
pub mod reduce;
pub mod sh;
pub mod thiran;
pub mod sqrt;
pub mod trig;
pub mod window;

mod consts;
pub mod wq;
pub mod wq2;
pub mod wide;
pub mod wide2;
mod explog;

pub use fft::{fft_bfp, ifft_bfp};
pub use fix::Fix;
pub use wq::Wq;
pub use wq2::Wq2;
pub use wide2::{
    acosh_wide2, asinh_wide2, atanh_wide2, cosh_wide2, exp_wide2, expm1_wide2, log1p_wide2,
    log_wide2, sinh_wide2, tanh_wide2, w2exp, w2expm1, w2log, w2log1p,
};
pub use interp::{
    hermite4, hermite4_f32, hermite4_f64, lerp, lerp_f32, lerp_f64, map_range, map_range_f32,
    map_range_f64, smoothstep, smoothstep01, smoothstep01_f32, smoothstep01_f64, smoothstep_f32,
    smoothstep_f64, wlerp, whermite4,
};
pub use algebraic::{cbrt, cbrt_f32, cbrt_f64, hypot, hypot_f32, hypot_f64};
pub use quat::{nlerp, Quat, slerp};
pub use adaa::{adaa1_atan, adaa1_sin, adaa1_tanh, adaa2_sin, atan_antideriv, ln_cosh};
pub use filters::{
    onepole_lp, onepole_tau, rbj_apf, rbj_bpf_peak, rbj_bpf_skirt, rbj_hpf,
    rbj_high_shelf, rbj_lpf, rbj_low_shelf, rbj_notch, rbj_peaking,
    svf_coeffs, svf_coeffs_fast, BiquadCoeffs, SvfCoeffs,
};
pub use thiran::{thiran1, thiran2, thiran3, thiran4};
pub use pan::{pan_linear, pan_sine, pan_sqrt};
pub use sh::{acn, assoc_legendre, real_sh, LMAX};
pub use sinc::{sinc, sinc_f32, sinc_f64};
pub use blep::{
    blep_saw, blep_saw_f32, blep_saw_f64, poly_blamp, poly_blamp_f32, poly_blamp_f64,
    poly_blep, poly_blep_f32, poly_blep_f64,
};
pub use fma::{fma, fma_f32, fma_f64};
pub use explog::{
    exp, exp2, exp2_f32, exp2_f64, expm1, expm1_f32, expm1_f64, log, log1p, log1p_f32, log1p_f64,
    log2, log2_f32, log2_f64,
};
pub use wide::{
    acosh_wide, asinh_wide, atanh_wide, cosh_wide, exp_wide, expm1_wide, log1p_wide, log_wide,
    sinh_wide, tanh_wide, wexp, wexpm1, wlog, wlog1p,
};
pub use lambert::{
    lambert_w0, lambert_w0_f32, lambert_w0_f64, lambert_wm1, lambert_wm1_f32, lambert_wm1_f64,
    wlambert_w0, wlambert_wm1,
};
pub use elliptic::{
    cd, cd_f32, cd_f64, cn, cn_f32, cn_f64, cs, cs_f32, cs_f64, dc, dc_f32, dc_f64, dn, dn_f32,
    dn_f64, ds, ds_f32, ds_f64, nd, nd_f32, nd_f64, nc, nc_f32, nc_f64, ns, ns_f32, ns_f64,
    sc, sc_f32, sc_f64, sd, sd_f32, sd_f64, sn, sn_f32, sn_f64, weierstrass_p, weierstrass_p_f32,
    weierstrass_p_f64, weierstrass_sigma, weierstrass_sigma_f32, weierstrass_sigma_f64,
    weierstrass_zeta, weierstrass_zeta_f32, weierstrass_zeta_f64, wcd, wcn, wcs, wdc, wdn, wds,
    wnc, wnd, wns, wwp, wsc, wsd, wsn, wwzeta, Sncndn, wsncndn, wwsigma,
};
pub use hyperbolic::{
    acosh, acosh_f32, acosh_f64, asinh, asinh_f32, asinh_f64, atanh, atanh_f32, atanh_f64, cosh,
    cosh_f32, cosh_f64, sinh, sinh_f32, sinh_f64, tanh, tanh_f32, tanh_f64,
};
pub use pow::{powf, powf_f32, powf_f64, powi, powi_f32, powi_f64};
pub use reduce::{
    argmax, argmin, dot, energy, max, mean, min, rms, sum, wrapping_dot, wrapping_sum,
};
pub use sqrt::{sqrt, sqrt_f32, sqrt_f64};
pub use window::{
    bartlett, bartlett_hann, blackman, blackman_exact, blackman_harris4, blackman_nuttall, bohman,
    cauchy, cosine_sum, dpss, dolph_chebyshev, exponential, flattop, gaussian, hamming, hann,
    hann_poisson, kaiser, kbd, lanczos, nuttall, parzen, planck_taper, rect, riesz, riemann,
    saramaki, taylor, tukey, ultraspherical, welch,
};
pub use trig::{
    acos, acos_f32, acos_f64, asin, asin_f32, asin_f64, atan, atan2, atan2_f32, atan2_f64,
    atan_f32, atan_f64, cos, sin, sin_f32, sin_f64, tan,
};
