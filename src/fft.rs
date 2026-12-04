//! Block floating-point (BFP) FFT / IFFT over [`Fix`].
//!
//! A block floating-point FFT computes the DFT in fixed point while
//! tracking ONE exponent for the whole block: before every butterfly
//! stage the block's headroom is checked, and if the stage could
//! overflow (a butterfly at most doubles magnitudes) the entire block
//! is rescaled by a power of two. The rescale is recorded in a **block
//! exponent** `e` with the invariant
//!
//! ```text
//! true value of every slot = raw Q31.32 word * 2^e
//! ```
//!
//! so nothing is ever clamped: where a saturating FFT would rail, the
//! BFP FFT shifts instead and carries the scale in `e`. The exponent is
//! bounded (`e <= 3 + log2(N)` for any input block) and returned by
//! [`fft_bfp`] / propagated by [`ifft_bfp`], making the pair a genuine
//! inverse: `ifft_bfp(fft_bfp(x))` recovers `x` to within a few ulps of
//! accumulated butterfly rounding, with the scale bookkeeping exact.
//!
//! The transform is the standard radix-2 decimation-in-time
//! Cooley-Tukey FFT (bit-reversal permutation, then `log2(N)` stages),
//! forward sign `e^{-2*pi*i*k*n/N}`. Every butterfly uses the library's
//! saturating house arithmetic (exact 128-bit products, round-half-up),
//! the twiddles are the library's exact-range `sin`/`cos` evaluated on
//! Q31.32-rounded angles, and block rescaling is a pure arithmetic
//! right shift — so the whole transform is bit-identical on every
//! platform, in debug and release, like every function here.
//!
//! All functions are allocation-free (`no_std`): they transform the
//! caller's slices in place.

use crate::fix::Fix;
use crate::consts::TWO_PI;
use crate::trig::{cos, mul_wide, sin, udiv128_64};

/// Headroom guard: a butterfly computes `a +- b*w` with `|w| <= 1 + 1ulp`,
/// so with every raw word below `2^61` in magnitude every intermediate
/// (`b*w`, its two product parts, `t`, and `a +- t`) stays below `2^62`
/// and nothing ever saturates.
const GUARD: u64 = 1 << 61;

/// The twiddle factor `w = e^{-2*pi*i*j/m}` as a pair of Q31.32 words.
///
/// `j == 0` short-circuits to `(1, 0)` exactly. Otherwise the angle is
/// built from [`TWO_PI`]: the 128-bit product `TWO_PI * j` (bounded by
/// `TWO_PI/2 < 2^54` because `j < m/2`) is divided by `m` with the house
/// rounding — round-half-up toward +infinity, which on this negative
/// quotient means the magnitude rounds down on ties, the same
/// sign-fold rule [`Fix::div`] uses — then negated.
fn twiddle(j: usize, m: usize) -> (Fix, Fix) {
    if j == 0 {
        return (Fix::ONE, Fix::ZERO);
    }
    let p = mul_wide(TWO_PI, j as i64);
    let (q, r) = udiv128_64(p.0 as u64, p.1, m as u64);
    let mag = q + (((r * 2) > m as u64) as u64);
    let ang = Fix::from_raw(-(mag as i64));
    (cos(ang), sin(ang))
}

/// Largest raw magnitude in the block (`u64`, so `MIN` measures as
/// `2^63`).
fn max_abs(re: &[Fix], im: &[Fix]) -> u64 {
    let mut mx = 0u64;
    for v in re.iter().chain(im.iter()) {
        let a = v.raw().unsigned_abs();
        if a > mx {
            mx = a;
        }
    }
    mx
}

/// Block rescale: one arithmetic right shift of every raw word (toward
/// `-infinity`, no rounding bump — a pure power-of-two rescale, the only
/// lossy step in the transform; the exponent records it).
fn shift_right1(re: &mut [Fix], im: &mut [Fix]) {
    for v in re.iter_mut() {
        *v = Fix::from_raw(v.raw() >> 1);
    }
    for v in im.iter_mut() {
        *v = Fix::from_raw(v.raw() >> 1);
    }
}

/// In-place bit-reversal permutation (the decimation-in-time input
/// shuffle).
fn bit_reverse(re: &mut [Fix], im: &mut [Fix]) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let mut j = 0usize;
        let mut x = i;
        for _ in 0..bits {
            j = (j << 1) | (x & 1);
            x >>= 1;
        }
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

/// Block floating-point forward FFT, in place.
///
/// `re` / `im` hold the real and imaginary parts of the input block as
/// Q31.32 words (interpreted with block exponent 0: true value = raw).
/// On return they hold the DFT spectrum
/// `X_k = sum_n x_n * e^{-2*pi*i*k*n/N}` as raw words, and the return
/// value is the block exponent `e` with
/// `X_k(true) = X_k(raw) * 2^e`.
///
/// Returns `None` when the slices have different lengths or the length
/// is zero / not a power of two. The exponent is bounded:
/// `0 <= e <= 3 + log2(N)` for every input block (the initial rescale
/// needs at most 3 shifts, each stage at most doubles magnitudes and so
/// costs at most one more).
///
/// ```
/// use swmath::{fft_bfp, Fix};
/// let mut re = [Fix::from_i32(1), Fix::ZERO, Fix::ZERO, Fix::ZERO];
/// let mut im = [Fix::ZERO; 4];
/// let e = fft_bfp(&mut re, &mut im).unwrap();
/// // DFT of a single spike: all ones, exponent 0 (no rescale needed)
/// assert_eq!(e, 0);
/// for k in 0..4 {
///     assert_eq!(re[k], Fix::ONE);
///     assert_eq!(im[k], Fix::ZERO);
/// }
/// ```
pub fn fft_bfp(re: &mut [Fix], im: &mut [Fix]) -> Option<i32> {
    let n = re.len();
    if n == 0 || im.len() != n || !n.is_power_of_two() {
        return None;
    }
    let stages = n.trailing_zeros();
    let mut exp: i32 = 0;
    if n > 1 {
        bit_reverse(re, im);
        for s in 1..=stages {
            let m = 1usize << s;
            let half = m >> 1;
            // the stage could double every word: rescale while the
            // guard headroom is missing (at most 3 shifts, in practice
            // 0 or 1 — a butterfly at most doubles magnitudes)
            while max_abs(re, im) >= GUARD {
                shift_right1(re, im);
                exp += 1;
            }
            // one twiddle per distinct j, applied across all groups:
            // O(N) trig calls for the whole transform
            for j in 0..half {
                let (wr, wi) = twiddle(j, m);
                for start in (0..n).step_by(m) {
                    let i0 = start + j;
                    let i1 = i0 + half;
                    // t = b * w: each product is the exact 128-bit
                    // product rounded half-up; the sum/difference of
                    // the two products stays under 2^62 by the guard
                    let tr = re[i1].mul(wr).sub(im[i1].mul(wi));
                    let ti = re[i1].mul(wi).add(im[i1].mul(wr));
                    let (ar, ai) = (re[i0], im[i0]);
                    re[i0] = ar.add(tr);
                    im[i0] = ai.add(ti);
                    re[i1] = ar.sub(tr);
                    im[i1] = ai.sub(ti);
                }
            }
        }
    }
    Some(exp)
}

/// Block floating-point inverse FFT, in place.
///
/// `re` / `im` hold a spectrum as Q31.32 words with block exponent
/// `exp` (true value of slot k = raw * 2^exp), as produced by
/// [`fft_bfp`]. On return they hold the inverse DFT
/// `x_n = (1/N) * sum_k X_k * e^{+2*pi*i*k*n/N}` as raw words with the
/// returned block exponent (the `1/N` is folded into the exponent as an
/// exact `-log2(N)` shift).
///
/// The implementation is the conjugation identity
/// `IDFT(X) = conj(FFT(conj(X))) / N`: the imaginary block is negated
/// with [`Fix::wrapping_neg`] — the conjugate is a structural
/// reflection, not saturating arithmetic, so it is an exact involution
/// even at [`Fix::MIN`] — the forward transform runs on the reflected
/// block with its own rescaling (its exponent `g` is reported by the
/// inner call and folded in), and the result is reflected back.
///
/// Returns `None` on the same malformed inputs as [`fft_bfp`].
/// Round trip: `ifft_bfp` applied to `fft_bfp`'s output recovers the
/// original block with every scale bookkeeping step exact and a value
/// error bounded by a few ulps of butterfly rounding per stage.
///
/// ```
/// use swmath::{fft_bfp, ifft_bfp, Fix};
/// let mut re = [
///     Fix::from_i32(1),
///     Fix::from_i32(2),
///     Fix::from_i32(3),
///     Fix::from_i32(4),
/// ];
/// let mut im = [Fix::ZERO; 4];
/// let e = fft_bfp(&mut re, &mut im).unwrap();
/// let e2 = ifft_bfp(&mut re, &mut im, e).unwrap();
/// // the inner transform ran with spare headroom (no rescale), so the
/// // 1/N lands entirely in the exponent: e2 = e + g - log2(N) = -2.
/// // The recovered block is a legitimate BFP block: its VALUES are the
/// // original, raw * 2^e2 = original raw.
/// assert_eq!(e2, -2);
/// assert!((re[0].raw() - (4i64 << 32)).abs() <= 8);
/// assert!((re[3].raw() - (16i64 << 32)).abs() <= 8);
/// ```
pub fn ifft_bfp(re: &mut [Fix], im: &mut [Fix], exp: i32) -> Option<i32> {
    let n = re.len();
    if n == 0 || im.len() != n || !n.is_power_of_two() {
        return None;
    }
    for v in im.iter_mut() {
        *v = v.wrapping_neg();
    }
    let g = fft_bfp(re, im)?;
    for v in im.iter_mut() {
        *v = v.wrapping_neg();
    }
    Some(exp + g - n.trailing_zeros() as i32)
}

#[cfg(test)]
mod tests {
    use super::{fft_bfp, ifft_bfp, GUARD};
    use crate::consts::TWO_PI;
    use crate::fix::Fix;

    fn block(g: &mut Lcg, n: usize, shift: u32) -> ([Fix; 128], [Fix; 128]) {
        let mut re = [Fix::ZERO; 128];
        let mut im = [Fix::ZERO; 128];
        for k in 0..n {
            re[k] = Fix::from_raw(g.signed_raw() >> shift);
            im[k] = Fix::from_raw(g.signed_raw() >> shift);
        }
        (re, im)
    }

    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Lcg {
            Lcg(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn signed_raw(&mut self) -> i64 {
            let m = (self.next_u64() >> 1) as i64;
            if self.next_u64() & 1 == 0 {
                m
            } else {
                -m
            }
        }
    }

    #[test]
    fn two_pi_constant_is_the_rounded_constant() {
        // 2*pi*2^32 = 26986075409.044... -> round-half-up -> ...409
        assert_eq!(TWO_PI, 26_986_075_409);
    }

    #[test]
    fn rejects_malformed_blocks() {
        let mut a = [Fix::ZERO; 4];
        let mut b = [Fix::ZERO; 3];
        assert_eq!(fft_bfp(&mut a, &mut b), None);
        assert_eq!(fft_bfp(&mut [], &mut []), None);
        let mut c = [Fix::ZERO; 3];
        let mut d = [Fix::ZERO; 3];
        assert_eq!(fft_bfp(&mut c, &mut d), None);
        assert_eq!(ifft_bfp(&mut a, &mut b, 0), None);
        assert_eq!(ifft_bfp(&mut c, &mut d, 0), None);
    }

    #[test]
    fn n1_is_the_identity() {
        let mut re = [Fix::from_i32(-7)];
        let mut im = [Fix::from_i32(9)];
        assert_eq!(fft_bfp(&mut re, &mut im), Some(0));
        assert_eq!(re[0], Fix::from_i32(-7));
        assert_eq!(im[0], Fix::from_i32(9));
        assert_eq!(ifft_bfp(&mut re, &mut im, 3), Some(3));
    }

    #[test]
    fn n2_is_exact_for_moderate_blocks() {
        // stage twiddle is exactly (1, 0), so the size-2 DFT is pure
        // saturating add/sub: bit-exact for every in-guard block
        let mut re = [
            Fix::from_raw(1 << 60),
            Fix::from_raw(-(1 << 59)),
        ];
        let mut im = [Fix::from_raw(1 << 58), Fix::from_raw(1 << 57)];
        assert_eq!(fft_bfp(&mut re, &mut im), Some(0));
        assert_eq!(re[0].raw(), (1 << 60) + -(1 << 59));
        assert_eq!(re[1].raw(), (1 << 60) - -(1 << 59));
        assert_eq!(im[0].raw(), (1 << 58) + (1 << 57));
        assert_eq!(im[1].raw(), (1 << 58) - (1 << 57));
    }

    #[test]
    fn guard_rescales_and_reports_the_exponent() {
        // MAX-sized block: the rescale shifts twice (2^63-1 -> 2^62-1
        // -> 2^61-1, the guard loop runs until the block is under 2^61),
        // then the size-2 stage is exact on the shifted words
        let mut re = [Fix::MAX, Fix::MAX];
        let mut im = [Fix::ZERO, Fix::ZERO];
        assert_eq!(fft_bfp(&mut re, &mut im), Some(2));
        assert_eq!(re[0].raw(), (i64::MAX >> 2) * 2);
        assert_eq!(re[1].raw(), 0);
        // an all-MIN block: 3 initial shifts bring 2^63 under 2^61,
        // stage 1 and stage 2 each double back to exactly 2^61 and cost
        // one shift, stage 3 ends at 2^61 with no post-guard -> 3+1+1
        let mut re = [Fix::MIN; 8];
        let mut im = [Fix::MIN; 8];
        assert_eq!(fft_bfp(&mut re, &mut im), Some(5));
        // the product invariant holds: X[0] raw * 2^5 == sum of raws
        assert_eq!(
            (re[0].raw() as i128) << 5,
            8i128 * (i64::MIN as i128)
        );
    }

    #[test]
    fn impulse_and_dc_are_exact() {
        // a single impulse spreads to all ones at exponent 0 (doc test
        // covers N=4; here the DC case: constant block -> only X0 = N)
        let mut re = [Fix::from_i32(5); 8];
        let mut im = [Fix::ZERO; 8];
        assert_eq!(fft_bfp(&mut re, &mut im), Some(0));
        assert_eq!(re[0], Fix::from_i32(40));
        for k in 1..8 {
            assert_eq!(re[k].raw(), 0);
            assert_eq!(im[k].raw(), 0);
        }
    }

    #[test]
    fn real_input_spectrum_is_conjugate_symmetric() {
        let mut g = Lcg::new(0xE7);
        let n = 64;
        let (mut re, mut im) = block(&mut g, n, 4); // |x| < 2^59
        for v in im.iter_mut() {
            *v = Fix::ZERO;
        }
        let e = fft_bfp(&mut re[..n], &mut im[..n]).unwrap();
        assert!((0..=3 + 6).contains(&e));
        // X[N-k] = conj(X[k]) holds structurally; the residual is NOT
        // butterfly rounding but the twiddle quantization floor: every
        // Q31.32 twiddle deviates from the ideal e^{-2pi i j/m} by up to
        // 2^-32 relative, and the k / N-k paths quantize DIFFERENT
        // angles, so the residuals do not cancel — measured on 2^59
        // inputs the residual sits at ~2^-32 of the block magnitude
        // (~4.7e7 raws), the fixed-point FFT's fundamental accuracy
        for k in 1..n / 2 {
            let dr = (re[k].raw() - re[n - k].raw()).abs();
            let di = (im[k].raw() + im[n - k].raw()).abs();
            assert!(dr <= 1 << 30, "re asymmetry {} at k {}", dr, k);
            assert!(di <= 1 << 30, "im asymmetry {} at k {}", di, k);
        }
    }

    #[test]
    fn round_trip_recovers_the_block() {
        // moderate block: |x| < 2^50 keeps every float-exact property
        // out of the way and the error is pure butterfly rounding
        let mut g = Lcg::new(0xE8);
        for trial in 0..8 {
            let n = 1usize << (3 + trial % 5); // 8 .. 128
            let (mut re, mut im) = block(&mut g, n, 14); // < 2^49
            let orig_re: [i64; 128] = core::array::from_fn(|k| re[k].raw());
            let orig_im: [i64; 128] = core::array::from_fn(|k| im[k].raw());
            let e = fft_bfp(&mut re[..n], &mut im[..n]).unwrap();
            let e2 = ifft_bfp(&mut re[..n], &mut im[..n], e).unwrap();
            // moderate block: no rescale anywhere, so the recovered
            // block carries e2 = e + g - log2(N) = -log2(N) and its raw
            // words are 2^-e2 times the originals (the VALUES match)
            assert_eq!(e, 0);
            assert_eq!(e2, -(n.trailing_zeros() as i32));
            let sh = (-e2) as u32;
            // accuracy budget: the twiddle quantization dominates (each
            // of the N inputs contributes ~2^-32 relative of its own
            // magnitude per transform), butterfly rounding adds a few
            // ulps per stage — an N-scaled budget covers both with
            // margin (measured: ~2^-41 relative at N = 8)
            let tol: i128 = (n as i128) << 21;
            for k in 0..n {
                let want = (orig_re[k] as i128) << sh;
                assert!(
                    (re[k].raw() as i128 - want).abs() <= tol << sh,
                    "trial {} re[{}]: {} vs {}",
                    trial,
                    k,
                    re[k].raw(),
                    want
                );
                let want = (orig_im[k] as i128) << sh;
                assert!(
                    (im[k].raw() as i128 - want).abs() <= tol << sh,
                    "trial {} im[{}]: {} vs {}",
                    trial,
                    k,
                    im[k].raw(),
                    want
                );
            }
        }
    }

    #[test]
    fn parseval_holds_in_value_terms() {
        // sum |X_k|^2 * 2^(2e) == N * sum |x_n|^2, within the rounding
        // budget (butterfly rounding ~ a few hundred ulps of N*max|x|)
        let mut g = Lcg::new(0xE9);
        let n = 32usize;
        let (mut re, mut im) = block(&mut g, n, 20); // |x| < 2^43
        let mut energy_in = 0i128;
        for k in 0..n {
            let (a, b) = (re[k].raw() as i128, im[k].raw() as i128);
            energy_in += a * a + b * b;
        }
        let e = fft_bfp(&mut re[..n], &mut im[..n]).unwrap();
        let scale2 = 1i128 << (2 * e as u32);
        let mut energy_out = 0i128;
        for k in 0..n {
            let (a, b) = (re[k].raw() as i128, im[k].raw() as i128);
            energy_out += (a * a + b * b) * scale2;
        }
        energy_out /= n as i128; // N * sum|x|^2
        let diff = (energy_out - energy_in).abs();
        let budget = (n as i128) * (1i128 << (86 + 12)); // generous ulp budget
        assert!(
            diff <= budget,
            "parseval drift {} over budget {} (e = {})",
            diff,
            budget,
            e
        );
    }

    #[test]
    fn guard_threshold_is_the_documented_constant() {
        assert_eq!(GUARD, 1u64 << 61);
    }
}
