//! Square root: [`sqrt`].
//!
//! The one function in the library that is **correctly rounded by
//! construction**. The fixed-point input `x = raw * 2^-32` is squared up
//! to the exact 96-bit integer `N = raw * 2^32` (a pure bit shift — no
//! rounding happens before the root), and `N` goes through a 48-step
//! restoring digit-by-digit square root ([`isqrt96`]) built from two-bit
//! pairs, shifts, subtracts and compares only — no multiplication, no
//! division, no floats, no `i128`. The exact floor root and its exact
//! remainder decide one final round-half-up step, and because a rounding
//! tie would require `N - root^2 == root + 1/4` (impossible for
//! integers), every result is the *nearest* representable Q31.32 value to
//! the true square root: maximum error strictly below 0.5 ulp over the
//! whole domain, zero new constants, zero floating-point operations.
//!
//! Total-function domain policy (mirroring `log`/`asin`): negative inputs
//! return [`Fix::ZERO`] — the limit of `sqrt` at 0 from above, the
//! fixed-point analogue of the floating-point domain error. The output
//! always fits: `sqrt` maps `[0, 2^31)` into `[0, 46341)`, far inside the
//! Q31.32 range, so unlike `tan`/`exp` it never saturates.

use crate::fix::Fix;

/// Exact floor square root of the 96-bit unsigned integer `(hi:lo)`
/// (`hi * 2^64 + lo`), returned as `(root, rem)` with
/// `root * root + rem == hi * 2^64 + lo` and `0 <= rem <= 2 * root`.
///
/// The classic restoring digit-by-digit algorithm consumes the input two
/// bits at a time (48 steps for 96 bits): each step shifts the partial
/// remainder left by two, pulls in the next pair, and conditionally
/// subtracts `4 * root + 1`. Only shifts, subtracts and compares on `u64`
/// — the same primitive set as `isqrt`/`sqrt_rhu` in `trig`, bit-identical
/// on every target — and it never multiplies at all. The bounds that keep
/// every intermediate inside `u64`: after k steps `root < 2^k` and
/// `rem <= 2 * root`, so the shifted remainder is `< 8 * root + 4 < 2^51`
/// and the trial value `4 * root + 1 < 2^50` even after the last step.
pub(crate) const fn isqrt96(hi: u64, lo: u64) -> (u64, u64) {
    let mut rem = 0u64;
    let mut root = 0u64;
    // 16 pairs from the 32-bit top limb. Zero pairs at the very top are
    // harmless: with rem == 0 and root == 0 the trial value 1 is never
    // reached, so the root simply stays 0.
    let mut i = 0;
    while i < 16 {
        let pair = (hi >> (30 - 2 * i)) & 3;
        rem = (rem << 2) | pair;
        let trial = (root << 2) | 1;
        if rem >= trial {
            rem -= trial;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
        i += 1;
    }
    // then 32 pairs from the 64-bit low limb
    i = 0;
    while i < 32 {
        let pair = (lo >> (62 - 2 * i)) & 3;
        rem = (rem << 2) | pair;
        let trial = (root << 2) | 1;
        if rem >= trial {
            rem -= trial;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
        i += 1;
    }
    (root, rem)
}

/// Square root of `x`; argument and result are Q31.32 fixed-point numbers.
///
/// Correctly rounded for every non-negative input: the result is the
/// nearest representable value to the true `sqrt(x)` (max error < 0.5 ulp;
/// a rounding tie is impossible, see the module docs), and perfect-square
/// inputs — integer squares like `4.0` and dyadic squares like `2.25` —
/// are returned exactly. Negative inputs, including [`Fix::MIN`], return
/// [`Fix::ZERO`], the limit of `sqrt` at 0 from above. The result never
/// saturates: `sqrt` maps the whole representable domain into
/// `[0, 46341)`, far inside the Q31.32 range.
pub const fn sqrt(x: Fix) -> Fix {
    let v = x.raw();
    if v <= 0 {
        // sqrt(0) = 0; negatives saturate at the limit from above: ZERO
        return Fix::ZERO;
    }
    let mag = v as u64;
    // N = mag * 2^32 exactly, held as a 96-bit (hi:lo) limb pair; the left
    // shift drops nothing (N < 2^95 for every representable input).
    let (root, rem) = isqrt96(mag >> 32, mag << 32);
    // round-half-up on the exact remainder: bump iff sqrt(N) - root > 1/2,
    // i.e. iff N - root^2 > root (a tie would need N - root^2 = root + 1/4,
    // impossible for integers, so the result is always the nearest value)
    Fix::from_raw((root + (rem > root) as u64) as i64)
}

/// Convenience wrapper: `f64` in, `f64` out. The argument is converted to
/// Q31.32 first (see [`Fix::from_f64`]), so the result is the correctly
/// rounded square root of the *converted* input; negative inputs and NaN
/// (which converts to zero) return `0.0`.
pub fn sqrt_f64(x: f64) -> f64 {
    sqrt(Fix::from_f64(x)).to_f64()
}

/// Convenience wrapper: `f32` in, `f32` out, same conversion rules as
/// [`sqrt_f64`].
pub fn sqrt_f32(x: f32) -> f32 {
    sqrt(Fix::from_f32(x)).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent reference: floor square root by u128 binary search — a
    /// different algorithm from the digit-by-digit core. Test-only: the
    /// library core itself stays free of `u128`.
    fn ref_floor_sqrt(n: u128) -> u128 {
        let mut lo = 0u128;
        let mut hi = 1u128 << 49;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            if mid * mid <= n {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// The full rounding spec, computed independently of the core:
    /// `round_half_up(sqrt(m * 2^32))`.
    fn ref_sqrt_raw(m: u64) -> i64 {
        let n = (m as u128) << 32;
        let r = ref_floor_sqrt(n);
        let rem = n - r * r;
        (r + (rem > r) as u128) as i64
    }

    #[test]
    fn sqrt_zero_and_negative_saturate() {
        assert_eq!(sqrt(Fix::ZERO), Fix::ZERO);
        assert_eq!(sqrt(Fix::from_raw(-1)), Fix::ZERO);
        assert_eq!(sqrt(Fix::MIN), Fix::ZERO);
        assert_eq!(sqrt(Fix::from_raw(-46341 * (1i64 << 32))), Fix::ZERO);
    }

    #[test]
    fn sqrt_perfect_squares_are_exact() {
        // integer squares: sqrt(k^2) = k, for every k in the domain
        for k in 0i64..=46340 {
            let x = Fix::from_raw((k * k) << 32);
            assert_eq!(sqrt(x), Fix::from_raw(k << 32), "k = {k}");
        }
        // raw-aligned squares: input (k * 2^-16)^2 has sqrt k * 2^-16
        for k in 1i64..=1000 {
            let x = Fix::from_raw(k * k);
            assert_eq!(sqrt(x), Fix::from_raw(k << 16), "k = {k}");
        }
        // spot dyadics
        assert_eq!(sqrt(Fix::ONE), Fix::ONE);
        assert_eq!(sqrt(Fix::from_f64(0.25)).raw(), 1i64 << 31); // 0.5
        assert_eq!(sqrt(Fix::from_f64(2.25)).raw(), 3i64 << 31); // 1.5
        assert_eq!(sqrt(Fix::from_f64(4.0)).raw(), 2i64 << 32);
        assert_eq!(sqrt(Fix::from_f64(9.0)).raw(), 3i64 << 32);
    }

    #[test]
    fn sqrt_matches_independent_reference() {
        // dense small sweep + strided deterministic sweep over the whole
        // domain, against the u128 binary-search reference
        for m in 1u64..=300_000 {
            assert_eq!(
                sqrt(Fix::from_raw(m as i64)).raw(),
                ref_sqrt_raw(m),
                "m = {m}"
            );
        }
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let m = (state >> 1) % (1u64 << 63);
            assert_eq!(
                sqrt(Fix::from_raw(m as i64)).raw(),
                ref_sqrt_raw(m),
                "m = {m}"
            );
        }
    }

    #[test]
    fn sqrt_near_squares_and_tie_boundaries() {
        // the adversarial classes: both neighbors of every perfect square,
        // and the k^2 + k family whose square roots sit closest to a
        // half-integer output grid point
        for k in 1u64..=100_000 {
            for m in [k * k, k * k + 1, k * k - 1, k * k + k, k * k + k + 1] {
                if m == 0 {
                    continue;
                }
                assert_eq!(
                    sqrt(Fix::from_raw(m as i64)).raw(),
                    ref_sqrt_raw(m),
                    "m = {m}"
                );
            }
        }
    }

    #[test]
    fn sqrt_monotone_and_in_range() {
        let mut prev = -1i64;
        for m in 0u64..=1_000_000 {
            let r = sqrt(Fix::from_raw(m as i64)).raw();
            assert!(r >= prev, "not monotone at m = {m}");
            assert!((0..(1i64 << 48)).contains(&r), "out of range at m = {m}");
            prev = r;
        }
        // the extremes stay in range and keep the right scale
        assert_eq!(sqrt(Fix::MAX).raw(), ref_sqrt_raw(i64::MAX as u64));
        assert!(sqrt(Fix::MAX).raw() > 46340i64 * (1i64 << 32));
        assert!(sqrt(Fix::MAX).raw() < 46341i64 * (1i64 << 32));
    }

    #[test]
    fn isqrt96_decomposition_is_exact() {
        // the (root, rem) pair itself: root^2 + rem == N, rem <= 2 * root,
        // and (root + 1)^2 > N — for deterministic pseudo-random 96-bit N
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..500 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let hi = state >> 33; // < 2^31, exactly like every real input
            let lo = state;
            let (root, rem) = isqrt96(hi, lo);
            let n = ((hi as u128) << 64) | lo as u128;
            assert_eq!((root as u128) * (root as u128) + rem as u128, n);
            assert!(rem <= 2 * root, "rem bound: hi = {hi}, lo = {lo}");
            assert!(((root + 1) as u128) * ((root + 1) as u128) > n);
        }
    }

    #[test]
    fn sqrt_wrappers() {
        assert_eq!(sqrt_f64(4.0), 2.0);
        assert_eq!(sqrt_f64(9.0), 3.0);
        assert_eq!(sqrt_f64(0.25), 0.5);
        assert_eq!(sqrt_f64(-4.0), 0.0);
        assert_eq!(sqrt_f64(f64::NAN), 0.0); // NaN -> 0 -> sqrt(0)
        assert_eq!(sqrt_f32(4.0f32), 2.0f32);
        assert_eq!(sqrt_f32(-4.0f32), 0.0f32);
        // the fixed-point result is exactly representable in f64 (48-bit
        // significand), so the wrapper returns it bit-exactly:
        // 1.4142135623842478, i.e. 0.048 ulp above the true sqrt(2)
        assert_eq!(sqrt_f64(2.0), 1.4142135623842478);
    }
}
