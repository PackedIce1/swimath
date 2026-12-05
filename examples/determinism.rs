//! Determinism fingerprint for the swmath contract.
//!
//! Prints a 64-bit FNV-1a hash over the raw Q31.32 outputs of every public
//! function and every arithmetic operator, evaluated on a fixed
//! pseudo-random sweep plus a fixed set of adversarial anchors (rails,
//! poles, ties, zero divisors). The sequence depends only on the library
//! code — never on the platform, the CPU, the optimizer or the FP
//! environment — so the same binary source must print the same hash on
//! Linux, Windows and OpenBSD, on x86_64, i686 and ARM, in debug and in
//! release:
//!
//! ```text
//! cargo run --example determinism
//! ```
//!
//! If the hashes match, the "bit-identical output everywhere" claim holds
//! for that platform pair; if they differ, the per-function breakdown
//! below the total hash names the exact function that diverged.

use swmath::{
    w2exp, w2expm1, w2log, w2log1p, Wq2, acosh_wide2, asinh_wide2, atanh_wide2, cosh_wide2,
    exp_wide2, expm1_wide2, log1p_wide2, log_wide2, sinh_wide2, tanh_wide2,
    acos, acos_f32, acosh_f32, acosh_f64, acosh_wide, argmax, argmin, asin, asin_f32, asinh_f32,
    asinh_f64, asinh_wide, atan, atan_f32, atan2, atan2_f32, atanh_f32, atanh_f64, atanh_wide,
    cbrt, cbrt_f32, cbrt_f64, cos, cosh_f32, cosh_f64, cosh_wide, dot, energy, exp, exp2, exp2_f32,
    exp2_f64, exp_wide, expm1_f32, expm1_f64, expm1_wide, fma, fma_f32, fma_f64, hermite4,
    hermite4_f32, hermite4_f64, hypot, hypot_f32, hypot_f64, lambert_w0, lambert_w0_f32,
    lambert_w0_f64, lambert_wm1, lambert_wm1_f32, lambert_wm1_f64, lerp, lerp_f32, lerp_f64, log,
    log1p_f32, log1p_f64, log1p_wide, log2, log2_f32, log2_f64, log_wide, map_range, map_range_f32,
    map_range_f64, max, mean, min, powf, powf_f32, powf_f64, powi, powi_f32, powi_f64, rms, sin,
    sin_f32, sinh_f32, sinh_f64, sinh_wide, smoothstep, smoothstep01, smoothstep01_f32,
    smoothstep01_f64, smoothstep_f32, smoothstep_f64, sqrt, sqrt_f32, sqrt_f64, sum, bartlett,
    bartlett_hann, blackman, blackman_exact, blackman_harris4, blackman_nuttall, bohman, cauchy,
    cosine_sum, dpss, dolph_chebyshev, exponential, fft_bfp, flattop, gaussian, hamming, hann,
    hann_poisson, ifft_bfp, kaiser, kbd, lanczos, nuttall, parzen, planck_taper, rect, riesz,
    riemann, saramaki, tan, tanh_f32, tanh_f64, tanh_wide, taylor, tukey, ultraspherical, welch,
    weierstrass_p, weierstrass_p_f32, weierstrass_p_f64, weierstrass_sigma,
    weierstrass_sigma_f32, weierstrass_sigma_f64, weierstrass_zeta, weierstrass_zeta_f32,
    blep_saw, blep_saw_f64, poly_blamp, poly_blamp_f64, poly_blep, poly_blep_f32, poly_blep_f64,
    sinc, sinc_f32, sinc_f64, weierstrass_zeta_f64, whermite4, wlambert_w0, wlambert_wm1,
    wlerp, wwp, wwsigma, wwzeta,
    wrapping_dot, wrapping_sum, cd, cn, cn_f64, cs, dc, dn, dn_f64, ds, nd, nc, ns, sc, sd, sn,
    sn_f32, sn_f64, wsncndn, Fix, Wq,
    // M27-M32: quaternions, spherical harmonics, panning laws, ADAA
    // antiderivatives, Thiran allpass solvers, filter coefficient solvers
    acn, adaa1_atan, adaa1_sin, adaa1_tanh, adaa2_sin, assoc_legendre, atan_antideriv, ln_cosh,
    nlerp, onepole_lp, onepole_tau, pan_linear, pan_sine, pan_sqrt, real_sh, slerp, thiran1,
    thiran2, thiran3, thiran4, BiquadCoeffs, Quat, SvfCoeffs, rbj_apf, rbj_bpf_peak,
    rbj_bpf_skirt, rbj_hpf, rbj_high_shelf, rbj_lpf, rbj_low_shelf, rbj_notch, rbj_peaking,
    svf_coeffs, svf_coeffs_fast,
};

/// FNV-1a 64-bit over little-endian words. Every output is hashed as its
/// raw bit pattern, so no float formatting is ever involved.
struct Fnv(u64);

impl Fnv {
    fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn word(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    fn fix(&mut self, v: Fix) {
        self.word(v.raw() as u64);
    }
    fn opt_fix(&mut self, v: Option<Fix>) {
        // discriminant first, then the value when present
        self.word(v.is_some() as u64);
        if let Some(x) = v {
            self.word(x.raw() as u64);
        }
    }
    fn f32(&mut self, v: f32) {
        self.word(v.to_bits() as u64);
    }
    fn f64(&mut self, v: f64) {
        self.word(v.to_bits());
    }
    fn fix2(&mut self, v: (Fix, Fix)) {
        self.fix(v.0);
        self.fix(v.1);
    }
    /// A length-prefixed run of raw words (the Thiran `[a1..aN]` rows).
    fn fixn(&mut self, v: &[Fix]) {
        self.word(v.len() as u64);
        for x in v {
            self.word(x.raw() as u64);
        }
    }
    fn quat(&mut self, q: Quat) {
        self.fix(q.w());
        self.fix(q.x());
        self.fix(q.y());
        self.fix(q.z());
    }
    fn svf(&mut self, c: SvfCoeffs) {
        self.fix(c.g);
        self.fix(c.k);
        self.fix(c.a1);
        self.fix(c.a2);
        self.fix(c.a3);
    }
    fn biquad(&mut self, c: BiquadCoeffs) {
        self.fix(c.b0);
        self.fix(c.b1);
        self.fix(c.b2);
        self.fix(c.a1);
        self.fix(c.a2);
    }
    fn wq2(&mut self, v: Wq2) {
        self.word(v.hi() as u64);
        self.word(v.m2());
        self.word(v.m1());
        self.word(v.lo());
    }
}

/// The same 64-bit LCG the test suites use: one fixed sequence everywhere.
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
    /// Positive raw magnitude over the full Q31.32 domain (< 2^63).
    fn raw(&mut self) -> i64 {
        (self.next_u64() >> 1) as i64
    }
    /// Signed raw value over the full Q31.32 domain.
    fn signed_raw(&mut self) -> i64 {
        let m = self.raw();
        if self.next_u64() & 1 == 0 {
            m
        } else {
            -m
        }
    }
}

/// The fixed adversarial anchors: rails, poles, ties, tiny and huge
/// values. Built at runtime (`from_f64` is deliberately not a `const fn`
/// and neither are the operator traits).
fn anchors() -> Vec<Fix> {
    vec![
        Fix::ZERO,
        Fix::ONE,
        -Fix::ONE,
        Fix::MAX,
        Fix::MIN,
        Fix::from_f64(core::f64::consts::PI),
        Fix::from_f64(core::f64::consts::FRAC_PI_2),
        Fix::from_f64(core::f64::consts::FRAC_PI_4),
        Fix::from_f64(core::f64::consts::E),
        Fix::from_f64(0.1),
        Fix::from_f64(-0.1),
        Fix::from_i32(46341),
        Fix::from_raw(1),
        Fix::from_raw(-1),
        Fix::from_raw(3),
        Fix::from_raw(1i64 << 33),
    ]
}

/// Sweep one single-argument Q31.32 function over `n` signed pseudo-random
/// raws plus every anchor, hashing each raw output.
fn sweep1(h: &mut Fnv, n: usize, seed: u64, f: fn(Fix) -> Fix, anchors: &[Fix]) {
    let mut g = Lcg::new(seed);
    for _ in 0..n {
        h.fix(f(Fix::from_raw(g.signed_raw())));
    }
    for &a in anchors {
        h.fix(f(a));
    }
}

/// Sweep one f32->f32 wrapper (bit-exact conversion at both boundaries).
fn sweep32(h: &mut Fnv, n: usize, seed: u64, f: fn(f32) -> f32, anchors: &[Fix]) {
    let mut g = Lcg::new(seed);
    for _ in 0..n {
        let r = g.next_u64();
        // build f32 bit patterns across the whole exponent range
        let x = f32::from_bits((r & 0xFFFF_FFFF) as u32);
        h.f32(f(x));
    }
    for &a in anchors {
        h.f32(f(a.to_f32()));
    }
}

/// Sweep one three-argument Q31.32 function: every argument drawn
/// independently over the full signed raw domain, then every anchor
/// triple.
fn sweep3(h: &mut Fnv, n: usize, seed: u64, f: fn(Fix, Fix, Fix) -> Fix, anchors: &[Fix]) {
    let mut g = Lcg::new(seed);
    for _ in 0..n {
        let a = Fix::from_raw(g.signed_raw());
        let b = Fix::from_raw(g.signed_raw());
        let t = Fix::from_raw(g.signed_raw());
        h.fix(f(a, b, t));
    }
    for &a in anchors {
        for &b in anchors {
            for &t in anchors {
                h.fix(f(a, b, t));
            }
        }
    }
}

fn vec0(sz: usize) -> Vec<Fix> {
    vec![Fix::ZERO; sz]
}

fn main() {
    let mut total = Fnv::new();
    let n = 4096;
    let anchors = anchors();

    // one section per public function; the seeds are arbitrary but fixed,
    // so adding a section never shifts the input sequence of the others
    let mut sec = Fnv::new();
    sweep1(&mut sec, n, 0xA1, sin, &anchors);
    total.word(sec.0);
    println!("sin             {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA2, cos, &anchors);
    total.word(sec.0);
    println!("cos             {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA3, tan, &anchors);
    total.word(sec.0);
    println!("tan             {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA4, asin, &anchors);
    total.word(sec.0);
    println!("asin            {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA5, acos, &anchors);
    total.word(sec.0);
    println!("acos            {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA6, atan, &anchors);
    total.word(sec.0);
    println!("atan            {:016x}", sec.0);

    // atan2 over independent (y, x) pairs, including zero denominators
    sec = Fnv::new();
    let mut g = Lcg::new(0xA7);
    for _ in 0..n {
        let y = Fix::from_raw(g.signed_raw());
        let x = Fix::from_raw(g.signed_raw());
        sec.fix(atan2(y, x));
    }
    for &a in &anchors {
        sec.fix(atan2(a, Fix::ONE));
        sec.fix(atan2(Fix::ONE, a));
        sec.fix(atan2(a, a));
        sec.fix(atan2(a, Fix::ZERO)); // the x = 0 quadrants
    }
    total.word(sec.0);
    println!("atan2           {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA8, exp, &anchors);
    total.word(sec.0);
    println!("exp             {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xA9, log, &anchors);
    total.word(sec.0);
    println!("log             {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xAA, sqrt, &anchors);
    total.word(sec.0);
    println!("sqrt            {:016x}", sec.0);

    // hypot over independent (y, x) pairs including rails and the zero
    // operands that make perfect squares exact
    sec = Fnv::new();
    let mut g = Lcg::new(0xAB);
    for _ in 0..n {
        let y = Fix::from_raw(g.signed_raw());
        let x = Fix::from_raw(g.signed_raw());
        sec.fix(hypot(y, x));
    }
    for &a in &anchors {
        sec.fix(hypot(a, Fix::ZERO));
        sec.fix(hypot(Fix::ZERO, a));
        sec.fix(hypot(a, a));
        sec.fix(hypot(a, -a));
        sec.fix(hypot(a, Fix::MAX));
        sec.fix(hypot(a, Fix::MIN));
    }
    total.word(sec.0);
    println!("hypot           {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xAC, cbrt, &anchors);
    total.word(sec.0);
    println!("cbrt            {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xAD, exp2, &anchors);
    total.word(sec.0);
    println!("exp2            {:016x}", sec.0);

    sec = Fnv::new();
    sweep1(&mut sec, n, 0xAE, log2, &anchors);
    total.word(sec.0);
    println!("log2            {:016x}", sec.0);

    // powi over (x, n) pairs: n drawn small around both signs, plus the
    // extreme exponents MIN/MAX that rail
    sec = Fnv::new();
    let mut g = Lcg::new(0xAF);
    for _ in 0..n {
        let x = Fix::from_raw(g.signed_raw());
        let n = (g.next_u64() % 129) as i32 - 64;
        sec.fix(powi(x, n));
    }
    for &a in &anchors {
        sec.fix(powi(a, 0));
        sec.fix(powi(a, 1));
        sec.fix(powi(a, -1));
        sec.fix(powi(a, 2));
        sec.fix(powi(a, 31));
        sec.fix(powi(a, -31));
        sec.fix(powi(a, i32::MIN));
        sec.fix(powi(a, i32::MAX));
    }
    total.word(sec.0);
    println!("powi            {:016x}", sec.0);

    // powf over independent (y, x) pairs including the 0^y limit rails
    sec = Fnv::new();
    let mut g = Lcg::new(0xBC);
    for _ in 0..n {
        let y = Fix::from_raw(g.signed_raw());
        let x = Fix::from_raw(g.signed_raw());
        sec.fix(powf(y, x));
    }
    for &a in &anchors {
        sec.fix(powf(a, Fix::ZERO));
        sec.fix(powf(Fix::ONE, a));
        sec.fix(powf(Fix::ZERO, a));
        sec.fix(powf(a, Fix::ONE));
        sec.fix(powf(a, -a));
        sec.fix(powf(a, Fix::MAX));
        sec.fix(powf(a, Fix::MIN));
    }
    total.word(sec.0);
    println!("powf            {:016x}", sec.0);

    // the f32 wrappers exercise the conversion boundaries end to end
    sec = Fnv::new();
    sweep32(&mut sec, n, 0xB1, sin_f32, &anchors);
    sweep32(&mut sec, n, 0xB3, asin_f32, &anchors);
    sweep32(&mut sec, n, 0xB4, acos_f32, &anchors);
    sweep32(&mut sec, n, 0xB5, atan_f32, &anchors);
    sweep32(&mut sec, n, 0xB6, sqrt_f32, &anchors);
    sweep32(&mut sec, n, 0xB8, cbrt_f32, &anchors);
    // atan2_f32 over independent (y, x) bit patterns, zeros included
    let mut g = Lcg::new(0xB2);
    for _ in 0..n {
        let y = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        let x = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        sec.f32(atan2_f32(y, x));
    }
    // hypot_f32 over independent pairs
    let mut g = Lcg::new(0xB9);
    for _ in 0..n {
        let y = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        let x = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        sec.f32(hypot_f32(y, x));
    }
    // exp2_f32 / log2_f32 over arbitrary f32 bit patterns (NaN included —
    // it converts to zero and follows the rail rules)
    sweep32(&mut sec, n, 0xBD, exp2_f32, &anchors);
    sweep32(&mut sec, n, 0xBE, log2_f32, &anchors);
    // powi_f32 over (base bits, small-ish exponent) pairs
    let mut g = Lcg::new(0xBF);
    for _ in 0..n {
        let base = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        let e = (g.next_u64() % 129) as i32 - 64;
        sec.f32(powi_f32(base, e));
    }
    // powf_f32 over independent pairs
    let mut g = Lcg::new(0xC0);
    for _ in 0..n {
        let base = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        let expo = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
        sec.f32(powf_f32(base, expo));
    }
    // anchors through the two-argument f32 wrappers
    for &a in &anchors {
        let f = a.to_f32();
        sec.f32(powi_f32(f, 3));
        sec.f32(powi_f32(f, -3));
        sec.f32(powf_f32(f, f));
    }
    // M10: expm1/log1p and the hyperbolic family over arbitrary f32 bit
    // patterns (NaN included — it converts to zero and follows the rails)
    sweep32(&mut sec, n, 0xD6, expm1_f32, &anchors);
    sweep32(&mut sec, n, 0xD7, log1p_f32, &anchors);
    sweep32(&mut sec, n, 0xD8, sinh_f32, &anchors);
    sweep32(&mut sec, n, 0xD9, cosh_f32, &anchors);
    sweep32(&mut sec, n, 0xDA, tanh_f32, &anchors);
    sweep32(&mut sec, n, 0xDB, asinh_f32, &anchors);
    sweep32(&mut sec, n, 0xDC, acosh_f32, &anchors);
    sweep32(&mut sec, n, 0xDD, atanh_f32, &anchors);
    total.word(sec.0);
    println!("f32 wrappers    {:016x}", sec.0);

    // the f64 convenience wrappers (sqrt_f64 is re-exported at top level;
    // the input is an arbitrary finite f64 bit pattern, negative inputs
    // included — sqrt maps them to 0.0 deterministically)
    sec = Fnv::new();
    let mut g = Lcg::new(0xB7);
    for _ in 0..n {
        sec.f64(sqrt_f64(f64::from_bits(
            g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF,
        )));
    }
    // cbrt_f64 over arbitrary finite f64 bit patterns (odd, negatives kept)
    let mut g = Lcg::new(0xBA);
    for _ in 0..n {
        sec.f64(cbrt_f64(f64::from_bits(
            g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF,
        )));
    }
    // hypot_f64 over independent pairs
    let mut g = Lcg::new(0xBB);
    for _ in 0..n {
        let y = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
        let x = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
        sec.f64(hypot_f64(y, x));
    }
    // exp2_f64 / log2_f64 over arbitrary finite f64 bit patterns
    let mut g = Lcg::new(0xC2);
    for _ in 0..n {
        sec.f64(exp2_f64(f64::from_bits(
            g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF,
        )));
    }
    let mut g = Lcg::new(0xC3);
    for _ in 0..n {
        sec.f64(log2_f64(f64::from_bits(
            g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF,
        )));
    }
    // powi_f64 over (base, exponent) pairs
    let mut g = Lcg::new(0xC4);
    for _ in 0..n {
        let base = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
        let e = (g.next_u64() % 129) as i32 - 64;
        sec.f64(powi_f64(base, e));
    }
    // powf_f64 over independent pairs
    let mut g = Lcg::new(0xC5);
    for _ in 0..n {
        let base = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
        let expo = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
        sec.f64(powf_f64(base, expo));
    }
    // anchors through the M9 f64 wrappers
    for &a in &anchors {
        let f = a.to_f64();
        sec.f64(exp2_f64(f));
        sec.f64(log2_f64(f));
        sec.f64(powi_f64(f, 3));
        sec.f64(powi_f64(f, -3));
        sec.f64(powf_f64(f, f));
    }
    // M10: the hyperbolic f64 wrappers over full f64 bit patterns (NaN and
    // infinities included — every path is deterministic through the rails)
    let mut g = Lcg::new(0xDE);
    for _ in 0..n {
        sec.f64(expm1_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xDF);
    for _ in 0..n {
        sec.f64(log1p_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE1);
    for _ in 0..n {
        sec.f64(sinh_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE2);
    for _ in 0..n {
        sec.f64(cosh_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE3);
    for _ in 0..n {
        sec.f64(tanh_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE4);
    for _ in 0..n {
        sec.f64(asinh_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE5);
    for _ in 0..n {
        sec.f64(acosh_f64(f64::from_bits(g.next_u64())));
    }
    let mut g = Lcg::new(0xE6);
    for _ in 0..n {
        sec.f64(atanh_f64(f64::from_bits(g.next_u64())));
    }
    // anchors through the M10 f64 wrappers
    for &a in &anchors {
        let f = a.to_f64();
        sec.f64(expm1_f64(f));
        sec.f64(log1p_f64(f));
        sec.f64(sinh_f64(f));
        sec.f64(cosh_f64(f));
        sec.f64(tanh_f64(f));
        sec.f64(asinh_f64(f));
        sec.f64(acosh_f64(f));
        sec.f64(atanh_f64(f));
    }
    total.word(sec.0);
    println!("f64 wrappers    {:016x}", sec.0);

    // M11: the wide internal mode over the same signed raw sweep plus the
    // anchors — every wrapper runs the Q63.64 pipeline and rounds once at
    // the Q31.32 boundary (rails included: MAX/MIN ride the saturation
    // boundaries, the tiny raws exercise the series domains)
    sec = Fnv::new();
    sweep1(&mut sec, n, 0xE7, exp_wide, &anchors);
    sweep1(&mut sec, n, 0xE8, log_wide, &anchors);
    sweep1(&mut sec, n, 0xE9, expm1_wide, &anchors);
    sweep1(&mut sec, n, 0xEA, log1p_wide, &anchors);
    sweep1(&mut sec, n, 0xEB, sinh_wide, &anchors);
    sweep1(&mut sec, n, 0xEC, cosh_wide, &anchors);
    sweep1(&mut sec, n, 0xED, tanh_wide, &anchors);
    sweep1(&mut sec, n, 0xEE, asinh_wide, &anchors);
    sweep1(&mut sec, n, 0xEF, acosh_wide, &anchors);
    sweep1(&mut sec, n, 0xF0, atanh_wide, &anchors);
    total.word(sec.0);
    println!("wide mode       {:016x}", sec.0);

    // M12: the interpolation family. The Fix cores are exact (one final
    // rounding by construction), so the sweep pins their bit patterns;
    // the Wq cores hash both output words; the f32/f64 wrappers sweep
    // arbitrary float bit patterns through the documented decode rules.
    sec = Fnv::new();
    sweep3(&mut sec, n, 0xF1, lerp, &anchors);
    {
        let mut g = Lcg::new(0xF2);
        for _ in 0..n {
            let p0 = Fix::from_raw(g.signed_raw());
            let p1 = Fix::from_raw(g.signed_raw());
            let p2 = Fix::from_raw(g.signed_raw());
            let p3 = Fix::from_raw(g.signed_raw());
            let t = Fix::from_raw(g.signed_raw());
            sec.fix(hermite4(p0, p1, p2, p3, t));
        }
        for &p1 in &anchors {
            for &p2 in &anchors {
                for &t in &anchors {
                    sec.fix(hermite4(Fix::ZERO, p1, p2, Fix::ZERO, t));
                }
            }
        }
    }
    {
        let mut g = Lcg::new(0xF3);
        for _ in 0..n {
            let a = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let b = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let t = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let r = wlerp(a, b, t);
            sec.word(r.hi() as u64);
            sec.word(r.lo());
        }
        for &a in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
            for &b in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                for &t in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                    let r = wlerp(a, b, t);
                    sec.word(r.hi() as u64);
                    sec.word(r.lo());
                }
            }
        }
    }
    {
        let mut g = Lcg::new(0xF4);
        for _ in 0..n {
            let ps = [
                Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64()),
                Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64()),
                Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64()),
                Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64()),
            ];
            let t = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let r = whermite4(ps[0], ps[1], ps[2], ps[3], t);
            sec.word(r.hi() as u64);
            sec.word(r.lo());
        }
        for &p1 in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
            for &p2 in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                for &t in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                    let r = whermite4(Wq::ZERO, p1, p2, Wq::ZERO, t);
                    sec.word(r.hi() as u64);
                    sec.word(r.lo());
                }
            }
        }
    }

        {
        let mut g = Lcg::new(0xF5);
        for _ in 0..n {
            let a = f64::from_bits(g.next_u64());
            let b = f64::from_bits(g.next_u64());
            let t = f64::from_bits(g.next_u64());
            sec.f64(lerp_f64(a, b, t));
        }
        for &a in &anchors {
            for &t in &[Fix::ZERO, Fix::ONE, Fix::from_f64(0.5)] {
                sec.f64(lerp_f64(a.to_f64(), (-a).to_f64(), t.to_f64()));
            }
        }
        let mut g = Lcg::new(0xF6);
        for _ in 0..n {
            let a = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let b = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let t = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            sec.f32(lerp_f32(a, b, t));
        }
        let mut g = Lcg::new(0xF7);
        for _ in 0..n {
            let p0 = f64::from_bits(g.next_u64());
            let p1 = f64::from_bits(g.next_u64());
            let p2 = f64::from_bits(g.next_u64());
            let p3 = f64::from_bits(g.next_u64());
            let t = f64::from_bits(g.next_u64());
            sec.f64(hermite4_f64(p0, p1, p2, p3, t));
        }
        let mut g = Lcg::new(0xF8);
        for _ in 0..n {
            let p0 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let p1 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let p2 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let p3 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let t = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            sec.f32(hermite4_f32(p0, p1, p2, p3, t));
        }
    }
    total.word(sec.0);
    println!("interp          {:016x}", sec.0);

    // M13: the mapping family — map_range (every argument drawn
    // independently, then anchor edges), smoothstep (a three-argument
    // sweep through sweep3), smoothstep01 (a one-argument sweep), and
    // the f32/f64 wrappers over arbitrary float bit patterns.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xF9);
        for _ in 0..n {
            let x = Fix::from_raw(g.signed_raw());
            let i0 = Fix::from_raw(g.signed_raw());
            let i1 = Fix::from_raw(g.signed_raw());
            let o0 = Fix::from_raw(g.signed_raw());
            let o1 = Fix::from_raw(g.signed_raw());
            sec.fix(map_range(x, i0, i1, o0, o1));
        }
        for &a in &anchors {
            for &b in &anchors {
                sec.fix(map_range(Fix::from_f64(0.25), a, b, Fix::ZERO, b));
                sec.fix(map_range(Fix::from_f64(0.75), a, b, a, Fix::ZERO));
            }
        }
        sweep3(&mut sec, n, 0xFA, smoothstep, &anchors);
        sweep1(&mut sec, n, 0xFB, smoothstep01, &anchors);
        {
            let mut g = Lcg::new(0xFC);
            for _ in 0..n {
                let x = f64::from_bits(g.next_u64());
                let i0 = f64::from_bits(g.next_u64());
                let i1 = f64::from_bits(g.next_u64());
                let o0 = f64::from_bits(g.next_u64());
                let o1 = f64::from_bits(g.next_u64());
                sec.f64(map_range_f64(x, i0, i1, o0, o1));
                let (e0, e1, t) = (
                    f64::from_bits(g.next_u64()),
                    f64::from_bits(g.next_u64()),
                    f64::from_bits(g.next_u64()),
                );
                sec.f64(smoothstep_f64(e0, e1, t));
                sec.f64(smoothstep01_f64(t));
            }
        }
        {
            let mut g = Lcg::new(0xFD);
            for _ in 0..n {
                let x = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
                let i0 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
                let i1 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
                let o0 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
                let o1 = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
                sec.f32(map_range_f32(x, i0, i1, o0, o1));
                let (e0, e1, t) = (
                    f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32),
                    f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32),
                    f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32),
                );
                sec.f32(smoothstep_f32(e0, e1, t));
                sec.f32(smoothstep01_f32(t));
            }
        }
    }
    total.word(sec.0);
    println!("mapping         {:016x}", sec.0);

    // Fix conversions in both directions over the full raw domain
    sec = Fnv::new();
    let mut g = Lcg::new(0xC1);
    for _ in 0..n {
        let x = Fix::from_raw(g.signed_raw());
        sec.f64(x.to_f64());
        sec.f32(x.to_f32());
        sec.word(x.to_i64() as u64);
        sec.word(x.to_i32() as u64);
        sec.word(x.round_i64() as u64);
    }
    for _ in 0..n {
        let bits = g.next_u64();
        let fx = Fix::from_f64(f64::from_bits(bits));
        sec.fix(fx);
        let fy = Fix::from_f32(f32::from_bits((bits >> 32) as u32));
        sec.fix(fy);
    }
    for &a in &anchors {
        sec.fix(Fix::from_f64(a.to_f64())); // f64 roundtrip identity
    }
    total.word(sec.0);
    println!("conversions     {:016x}", sec.0);

    // the M7 arithmetic operators: saturating, wrapping, checked, rem
    sec = Fnv::new();
    let mut g = Lcg::new(0xD1);
    for _ in 0..n {
        let a = Fix::from_raw(g.signed_raw());
        let b = Fix::from_raw(g.signed_raw());
        sec.fix(a + b);
        sec.fix(a - b);
        sec.fix(a * b);
        sec.fix(a / b); // divisor-zero rails are part of the contract
        sec.fix(a % b);
        sec.fix(-a);
        sec.opt_fix(a.checked_add(b));
        sec.opt_fix(a.checked_sub(b));
        sec.opt_fix(a.checked_mul(b));
        sec.opt_fix(a.checked_div(b));
        sec.fix(a.wrapping_add(b));
        sec.fix(a.wrapping_sub(b));
    }
    // operator anchors: the tie families and the exact boundary pairs
    for &a in &anchors {
        for &b in &[Fix::ZERO, Fix::ONE, -Fix::ONE, Fix::MAX, Fix::MIN] {
            sec.fix(a + b);
            sec.fix(a - b);
            sec.fix(a * b);
            sec.fix(a / b);
            sec.fix(a % b);
        }
    }
    for k in -64i64..=64 {
        if k % 2 == 0 {
            continue;
        }
        let odd = Fix::from_raw(k);
        sec.fix(odd * Fix::from_raw(1 << 31)); // mul half-grid ties
        sec.fix(odd / Fix::from_raw(1 << 33)); // div half-grid ties
    }
    total.word(sec.0);
    println!("operators       {:016x}", sec.0);

    // M14: the wrapping family — the modular forms wrap the ROUNDED
    // result, so the sweeps hammer the overflow bands (magnitudes forced
    // into the top of the raw range) alongside ordinary operands, the MIN
    // corners, and the divisor-zero rails.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xD2);
        for k in 0..n {
            let a = if k & 1 == 0 {
                g.signed_raw()
            } else {
                let mag = (1u64 << 61) + (g.next_u64() >> 2);
                if g.next_u64() & 1 == 0 { mag as i64 } else { -(mag as i64) }
            };
            let b = if k & 2 == 0 {
                g.signed_raw()
            } else {
                let mag = (1u64 << 61) + (g.next_u64() >> 2);
                if g.next_u64() & 1 == 0 { mag as i64 } else { -(mag as i64) }
            };
            sec.fix(Fix::from_raw(a).wrapping_mul(Fix::from_raw(b)));
        }
        for &a in &anchors {
            sec.fix(a.wrapping_mul(a));
            sec.fix(a.wrapping_mul(Fix::from_i32(2)));
        }
    }
    {
        let mut g = Lcg::new(0xD3);
        for k in 0..n {
            let a = if k & 1 == 0 {
                g.signed_raw()
            } else {
                let mag = (1u64 << 61) + (g.next_u64() >> 2);
                if g.next_u64() & 1 == 0 { mag as i64 } else { -(mag as i64) }
            };
            let b = if k & 2 == 0 {
                g.signed_raw()
            } else {
                let mag = (1u64 << 61) + (g.next_u64() >> 2);
                if g.next_u64() & 1 == 0 { mag as i64 } else { -(mag as i64) }
            };
            sec.fix(Fix::from_raw(a).wrapping_div(Fix::from_raw(b)));
        }
        // divisor zero: the rail rule is part of the contract
        for &a in &anchors {
            sec.fix(a.wrapping_div(Fix::ZERO));
        }
        sec.fix(Fix::MIN.wrapping_div(Fix::ONE));
        sec.fix(Fix::MIN.wrapping_div(-Fix::ONE));
        sec.fix(Fix::from_raw(1i64 << 31).wrapping_div(Fix::from_raw(1)));
        sec.fix(Fix::from_raw(-1).wrapping_div(Fix::ONE));
    }
    {
        let mut g = Lcg::new(0xD4);
        for k in 0..n {
            let x = if k % 64 == 17 {
                Fix::MIN
            } else {
                Fix::from_raw(g.signed_raw())
            };
            sec.fix(x.wrapping_neg());
            sec.fix(x.wrapping_abs());
            sec.fix(x.abs());
        }
    }
    {
        let mut g = Lcg::new(0xD5);
        for k in 0..n {
            let x = if k % 64 == 17 {
                Fix::MIN
            } else {
                Fix::from_raw(g.signed_raw())
            };
            sec.opt_fix(x.checked_neg());
            sec.opt_fix(x.checked_abs());
        }
    }
    total.word(sec.0);
    println!("wrapping        {:016x}", sec.0);

    // M21: the fused multiply-accumulate — every triple drawn independently
    // over the full raw domain (sweep3), the saturation cross-band where
    // the product rails but the exact sum fits (rail-scale multipliers,
    // value-scale factors, full-width addends), the half-grid tie family,
    // the checked/wrapping twins, the f32/f64 boundary wrappers, and the
    // Wq core over full-width 128-bit draws (both output words hashed).
    sec = Fnv::new();
    sweep3(&mut sec, n, 0xA0, fma, &anchors);
    {
        let mut g = Lcg::new(0xD0);
        for _ in 0..n {
            let a = Fix::from_raw({
                let mag = (1u64 << 61) + (g.next_u64() >> 2);
                if g.next_u64() & 1 == 0 {
                    mag as i64
                } else {
                    -(mag as i64)
                }
            });
            let b = Fix::from_raw(g.signed_raw() >> 31);
            let c = Fix::from_raw(g.signed_raw());
            sec.fix(a.fma(b, c));
            sec.opt_fix(a.checked_fma(b, c));
            sec.fix(a.wrapping_fma(b, c));
        }
        // the documented cross-saturation pair, both signs, per anchor
        for &a in &anchors {
            sec.fix(a.fma(Fix::from_f64(1.5), Fix::MIN));
            sec.fix(a.fma(Fix::from_f64(1.5), Fix::MAX));
            sec.fix(Fix::MAX.fma(a, Fix::MIN));
            sec.fix(Fix::MIN.fma(a, Fix::MAX));
        }
        // the tie family: odd raw x raw 2^31 with raw-integer offsets
        for k in -64i64..=64 {
            if k % 2 == 0 {
                continue;
            }
            let odd = Fix::from_raw(k);
            sec.fix(odd.fma(Fix::from_raw(1 << 31), Fix::from_raw(k)));
            sec.fix(odd.fma(Fix::from_raw(1 << 31), Fix::from_raw(-k)));
        }
    }
    {
        let mut g = Lcg::new(0xC7);
        for _ in 0..n {
            let x = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let y = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            let z = f32::from_bits((g.next_u64() & 0xFFFF_FFFF) as u32);
            sec.f32(fma_f32(x, y, z));
        }
        let mut g = Lcg::new(0xC6);
        for _ in 0..n {
            let x = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
            let y = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
            let z = f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF);
            sec.f64(fma_f64(x, y, z));
        }
        for &a in &anchors {
            let f = a.to_f64();
            sec.f64(fma_f64(f, 1.5, -f));
            sec.f64(fma_f64(f, f, f));
        }
    }
    {
        let mut g = Lcg::new(0xE0);
        for _ in 0..n {
            let a = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let b = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let c = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let r = a.fma(b, c);
            sec.word(r.hi() as u64);
            sec.word(r.lo());
        }
        for &a in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
            for &b in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                for &c in &[Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN] {
                    let r = a.fma(b, c);
                    sec.word(r.hi() as u64);
                    sec.word(r.lo());
                }
            }
        }
    }
    total.word(sec.0);
    println!("fma             {:016x}", sec.0);

    // M22: the buffer reductions — LCG-filled buffers of several lengths
    // (empty to 4096) over the full raw domain, every accumulator,
    // selector and modular twin hashed; then rail/constant anchor
    // buffers (rms == |c|, mean == c), the documented tie constructions,
    // and the length-mismatch Option paths.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xC8);
        for k in 0..n {
            let len = [0usize, 1, 2, 3, 7, 64, 4096][k % 7];
            let mut xs = Vec::with_capacity(len);
            let mut ys = Vec::with_capacity(len);
            for _ in 0..len {
                xs.push(Fix::from_raw(g.signed_raw()));
                ys.push(Fix::from_raw(g.signed_raw()));
            }
            sec.fix(sum(&xs));
            sec.fix(wrapping_sum(&xs));
            sec.fix(mean(&xs));
            sec.fix(energy(&xs));
            sec.fix(rms(&xs));
            sec.opt_fix(dot(&xs, &ys));
            sec.opt_fix(wrapping_dot(&xs, &ys));
            sec.opt_fix(min(&xs));
            sec.opt_fix(max(&xs));
            sec.word(argmin(&xs).map_or(u64::MAX, |i| i as u64));
            sec.word(argmax(&xs).map_or(u64::MAX, |i| i as u64));
        }
    }
    {
        // anchor pairs: every anchor against every anchor, both orders
        for &a in &anchors {
            for &b in &anchors {
                let pair = [a, b];
                sec.fix(sum(&pair));
                sec.fix(mean(&pair));
                sec.fix(energy(&pair));
                sec.fix(rms(&pair));
                sec.opt_fix(dot(&pair, &[b, a]));
                sec.opt_fix(min(&pair));
                sec.opt_fix(max(&pair));
            }
        }
        // constant buffers: rms == |c|, mean == c, sum == n * c (rails)
        for &a in &anchors {
            let buf = vec![a; 17];
            sec.fix(rms(&buf));
            sec.fix(mean(&buf));
            sec.fix(sum(&buf));
            sec.fix(energy(&buf));
        }
        // the documented fusion wins and ties
        sec.fix(sum(&[Fix::MAX, Fix::MAX, Fix::MIN]));
        sec.fix(mean(&[Fix::MAX, Fix::MAX, Fix::MAX]));
        sec.fix(dot(
            &[Fix::from_raw(5), Fix::from_raw(5)],
            &[Fix::from_raw(1 << 30), Fix::from_raw(1 << 30)],
        ).unwrap());
        sec.fix(rms(&[Fix::from_raw(3), Fix::ZERO, Fix::ZERO, Fix::ZERO]));
        sec.fix(rms(&[Fix::ONE, Fix::from_i32(7)]));
        sec.fix(energy(&[Fix::from_i32(3), Fix::from_i32(4)]));
        sec.word(dot(&[Fix::ONE], &[Fix::ONE, Fix::ONE]).is_none() as u64);
        sec.word(wrapping_sum(&[Fix::MAX, Fix::MAX]).raw() as u64);
    }
    total.word(sec.0);
    println!("reduce          {:016x}", sec.0);

    // M23: the Lambert W family — LCG draws over the whole valid domain
    // (the Fix branch-point edge .. 2^31 for w0, .. 0 for wm1), both
    // branches hashed through the Fix cores, the wide Wq cores on the
    // same points, the f32/f64 wrappers, the out-of-domain ZERO paths,
    // and the reference-exact anchors (W(e) = 1, W(2ln2) = ln2, omega,
    // Wm1(-ln2/2) = -2ln2).
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xCC);
        let edge = -1580030168i64; // the first valid Fix raw above -1/e
        for _k in 0..n {
            let mut xp = g.signed_raw() >> 20;
            if xp < 0 {
                xp = -xp;
            }
            let mut xm = g.signed_raw() >> 22;
            if xm > 0 {
                xm = -xm;
            }
            if xm < edge {
                xm = edge + (edge - xm) % 1580030168;
            }
            sec.fix(lambert_w0(Fix::from_raw(xp)));
            sec.fix(lambert_w0(Fix::from_raw(xm)));
            sec.fix(lambert_wm1(Fix::from_raw(xm)));
            let w0w = wlambert_w0(Wq::from_fix(Fix::from_raw(xp)));
            sec.word(w0w.hi() as u64);
            sec.word(w0w.lo());
            let wm1w = wlambert_wm1(Wq::from_fix(Fix::from_raw(xm)));
            sec.word(wm1w.hi() as u64);
            sec.word(wm1w.lo());
            sec.word(lambert_w0_f64(xp as f64).to_bits());
            sec.word(lambert_wm1_f64(xm as f64).to_bits());
            sec.word(lambert_w0_f32(xp as f32).to_bits() as u64);
            sec.word(lambert_wm1_f32(xm as f32).to_bits() as u64);
        }
    }
    {
        // the anchors, both Fix and wide cores, plus domain policy
        for &a in &anchors {
            sec.fix(lambert_w0(a));
            let r = a.raw();
            if (-1580030168..0).contains(&r) {
                sec.fix(lambert_wm1(a));
                let wm1w = wlambert_wm1(Wq::from_fix(a));
                sec.word(wm1w.hi() as u64);
                sec.word(wm1w.lo());
            } else {
                sec.fix(Fix::ZERO);
                sec.word(Wq::ZERO.hi() as u64);
                sec.word(Wq::ZERO.lo());
            }
        }
        sec.word(lambert_w0(Fix::from_raw(11674931555)).raw() as u64);
        sec.word(lambert_w0(Fix::from_raw(5954088942)).raw() as u64);
        sec.word(lambert_w0(Fix::ONE).raw() as u64);
        sec.word(lambert_wm1(Fix::from_raw(-1488522235)).raw() as u64);
        sec.word((lambert_w0(Fix::from_raw(-1580030169)) == Fix::ZERO) as u64);
        sec.word((lambert_wm1(Fix::from_raw(-1580030169)) == Fix::ZERO) as u64);
        sec.word((lambert_wm1(Fix::ZERO) == Fix::ZERO) as u64);
        sec.word(lambert_w0_f64(f64::NAN).to_bits());
        sec.word(lambert_w0_f64(f64::INFINITY).to_bits());
    }
    total.word(sec.0);
    println!("lambert         {:016x}", sec.0);

    // M25: the PolyBLEP / PolyBLAMP corrections — LCG (t, dt) draws with
    // dt on the dyadic and odd increments, all three Fix entry points,
    // the f64/f32 wrappers, the join anchors (the corrected saw exactly
    // joins the naive saw at the window edges and is 0 at the wrap) and
    // the domain-policy zeros (t outside [0, 1], dt <= 0, NaN wrappers).
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xF1);
        for _ in 0..n {
            let mut dtr = g.signed_raw() >> 20;
            if dtr <= 0 {
                dtr = 1 << 16;
            }
            let tr = (g.signed_raw() >> 8) % (1i64 << 32);
            let t = Fix::from_raw(tr);
            let dt = Fix::from_raw(dtr);
            sec.fix(poly_blep(t, dt));
            sec.fix(poly_blamp(t, dt));
            sec.fix(blep_saw(t, dt));
            let tf = t.to_f64();
            let df = dt.to_f64();
            sec.word(poly_blep_f64(tf, df).to_bits());
            sec.word(poly_blamp_f64(tf, df).to_bits());
            sec.word(blep_saw_f64(tf, df).to_bits());
            sec.word(poly_blep_f32(tf as f32, df as f32).to_bits() as u64);
        }
        // the join anchors: exact joins at the window edges, 0 at the wrap
        for &dtr in &[1i64 << 30, 999983, 1 << 8] {
            let dt = Fix::from_raw(dtr);
            let one_minus = Fix::ONE.sub(dt);
            sec.fix(poly_blep(dt, dt));
            sec.fix(poly_blep(one_minus, dt));
            sec.fix(blep_saw(dt, dt));
            sec.fix(blep_saw(one_minus, dt));
            sec.fix(blep_saw(Fix::ZERO, dt));
            sec.fix(blep_saw(Fix::ONE, dt));
            sec.fix(poly_blamp(Fix::ZERO, dt));
            sec.fix(poly_blamp(Fix::ONE, dt));
        }
        // the domain policy
        sec.fix(poly_blep(Fix::from_i32(-1), Fix::from_raw(1 << 30)));
        sec.fix(poly_blep(Fix::ONE.add(Fix::ONE), Fix::from_raw(1 << 30)));
        sec.fix(poly_blep(Fix::ONE, Fix::ZERO));
        sec.fix(poly_blamp(Fix::ONE, Fix::ZERO));
        sec.word(poly_blep_f64(f64::NAN, 0.25).to_bits());
        sec.word(poly_blamp_f64(f64::NAN, 0.25).to_bits());
    }
    total.word(sec.0);
    println!("blep            {:016x}", sec.0);

    // M26: the normalized sinc — LCG (x) draws across the whole range,
    // the small-raw fixpoint region and the integer-zero region, the
    // f64/f32 wrappers, the anchors (sinc(0) = 1, the tiny-x fixpoint)
    // and the NaN wrapper policy.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xF2);
        for _ in 0..n {
            let xr = g.signed_raw() >> 8;
            let x = Fix::from_raw(xr);
            sec.fix(sinc(x));
            let xf = x.to_f64();
            sec.word(sinc_f64(xf).to_bits());
            sec.word(sinc_f32(xf as f32).to_bits() as u64);
        }
        // the small-raw fixpoint and the integer zeros
        for &xr in &[0i64, 1, 2, 10, 1000, 1 << 31, 3 * (1 << 31), 7 << 29] {
            sec.fix(sinc(Fix::from_raw(xr)));
            sec.fix(sinc(Fix::from_raw(-xr)));
        }
        sec.word(sinc_f64(f64::NAN).to_bits());
        sec.word(sinc_f32(f32::NAN).to_bits() as u64);
    }
    total.word(sec.0);
    println!("sinc            {:016x}", sec.0);

    // M24: the twelve Jacobi functions — LCG (u, m) draws over the full
    // Fix argument grid and the whole [0, 1] parameter band, every Fix
    // core hashed, the wide triple on the same points, the f64 wrappers,
    // the domain-policy anchors (out-of-domain m -> ZERO, the exact
    // sin/tanh lattices, the ratio rails at u = 0) and the exact
    // invariants cn^2 + sn^2 = dn^2 + m sn^2 = 1.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xFE);
        let jacobi: [fn(Fix, Fix) -> Fix; 12] =
            [sn, cn, dn, ns, nc, nd, sc, cs, sd, ds, cd, dc];
        for _ in 0..n {
            let u = Fix::from_raw(g.signed_raw());
            // the parameter stays on [0, 1] (the draw folds into it)
            let mut mr = ((g.signed_raw() as u64) >> 1) as i64;
            if mr > 1i64 << 32 {
                mr %= 1i64 << 32;
            }
            let m = Fix::from_raw(mr);
            for f in jacobi.iter() {
                sec.fix(f(u, m));
            }
            let t = wsncndn(Wq::from_fix(u), Wq::from_fix(m));
            sec.word(t.sn.hi() as u64);
            sec.word(t.sn.lo());
            sec.word(t.cn.hi() as u64);
            sec.word(t.cn.lo());
            sec.word(t.dn.hi() as u64);
            sec.word(t.dn.lo());
            let mu = m.to_f64();
            sec.word(sn_f64(u.to_f64(), mu).to_bits());
            sec.word(cn_f64(u.to_f64(), mu).to_bits());
            sec.word(dn_f64(u.to_f64(), mu).to_bits());
            sec.word(sn_f32(u.to_f32(), mu as f32).to_bits() as u64);
        }
        // the domain-policy anchors: out-of-domain parameters, the exact
        // degenerate lattices, the ratio rails and the wide invariants
        let m_half = Fix::from_raw(1 << 31);
        for &m in [Fix::ZERO, m_half, Fix::ONE].iter() {
            sec.fix(sn(Fix::ZERO, m));
            sec.fix(cn(Fix::ZERO, m));
            sec.fix(dn(Fix::ZERO, m));
            sec.fix(nc(Fix::ZERO, m));
        }
        for &m in [Fix::from_i32(-1), Fix::from_raw(3i64 << 30)].iter() {
            sec.fix(sn(Fix::ONE, m));
            sec.fix(ns(Fix::ONE, m));
        }
        sec.fix(dn(Fix::from_f64(1.234), Fix::ZERO));
        sec.fix(sc(Fix::ZERO, m_half));
        sec.fix(cs(Fix::ZERO, m_half));
        sec.fix(ns(Fix::ZERO, m_half));
        sec.fix(ns(Fix::from_raw(-1), m_half));
        let mu = Fix::from_raw(777_777_777);
        for &uv in [Fix::from_f64(0.3), Fix::from_f64(1.7), Fix::from_f64(4.2)].iter() {
            let s = sn(uv, mu);
            let c = cn(uv, mu);
            let d = dn(uv, mu);
            sec.fix(c.mul(c).add(s.mul(s)).sub(Fix::ONE));
            sec.fix(d.mul(d).add(mu.mul(s.mul(s))).sub(Fix::ONE));
        }
        // m = 0 reduces to the trig family exactly: cross-check a few
        // points against sin/cos of the same arguments
        for _ in 0..8 {
            let u = Fix::from_raw(g.signed_raw() >> 8);
            sec.word((sn(u, Fix::ZERO) == sin(u)) as u64);
            sec.word((cn(u, Fix::ZERO) == cos(u)) as u64);
        }
        sec.word((dn(Fix::from_f64(-7.5), Fix::ZERO) == Fix::ONE) as u64);
    }
    total.word(sec.0);
    println!("jacobi          {:016x}", sec.0);

    // M24: the three Weierstrass functions — LCG (z, g2, g3) draws with
    // the domain policy hashed on purpose (in-domain, the disc < 0 and
    // g2 <= 0 ZERO paths, the trivial lattice), the wide cores on the
    // same points, the f64 wrappers, and the exact anchors (the trivial
    // lattice closed forms, the z = 0 pole conventions, the NaN wrapper
    // rule).
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xFF);
        for _ in 0..n {
            let z = Fix::from_raw(g.signed_raw() >> 4);
            let g2 = Fix::from_raw(g.signed_raw() >> 4);
            let g3 = Fix::from_raw(g.signed_raw() >> 4);
            sec.fix(weierstrass_p(z, g2, g3));
            sec.fix(weierstrass_zeta(z, g2, g3));
            sec.fix(weierstrass_sigma(z, g2, g3));
            let zw = Wq::from_fix(z);
            let pw = wwp(zw, Wq::from_fix(g2), Wq::from_fix(g3));
            let ztw = wwzeta(zw, Wq::from_fix(g2), Wq::from_fix(g3));
            let sgw = wwsigma(zw, Wq::from_fix(g2), Wq::from_fix(g3));
            sec.word(pw.hi() as u64);
            sec.word(pw.lo());
            sec.word(ztw.hi() as u64);
            sec.word(ztw.lo());
            sec.word(sgw.hi() as u64);
            sec.word(sgw.lo());
            let zf = z.to_f64();
            let g2f = g2.to_f64();
            let g3f = g3.to_f64();
            sec.word(weierstrass_p_f64(zf, g2f, g3f).to_bits());
            sec.word(weierstrass_zeta_f64(zf, g2f, g3f).to_bits());
            sec.word(weierstrass_sigma_f64(zf, g2f, g3f).to_bits());
            sec.word(weierstrass_p_f32(zf as f32, g2f as f32, g3f as f32).to_bits() as u64);
            sec.word(weierstrass_zeta_f32(zf as f32, g2f as f32, g3f as f32).to_bits() as u64);
            sec.word(weierstrass_sigma_f32(zf as f32, g2f as f32, g3f as f32).to_bits() as u64);
        }
        // the trivial lattice: dyadic exact through every entry point
        sec.fix(weierstrass_p(Fix::from_i32(2), Fix::ZERO, Fix::ZERO));
        sec.fix(weierstrass_zeta(Fix::from_i32(2), Fix::ZERO, Fix::ZERO));
        sec.fix(weierstrass_zeta(Fix::from_i32(-2), Fix::ZERO, Fix::ZERO));
        sec.fix(weierstrass_sigma(Fix::from_i32(-2), Fix::ZERO, Fix::ZERO));
        sec.word((weierstrass_p_f64(2.0, 0.0, 0.0) == 0.25) as u64);
        sec.word((weierstrass_zeta_f64(2.0, 0.0, 0.0) == 0.5) as u64);
        sec.word((weierstrass_sigma_f64(2.0, 0.0, 0.0) == 2.0) as u64);
        // the z = 0 pole conventions and the out-of-domain ZERO paths
        sec.fix(weierstrass_p(Fix::ZERO, Fix::ONE, Fix::ZERO));
        sec.fix(weierstrass_zeta(Fix::ZERO, Fix::ONE, Fix::ZERO));
        sec.fix(weierstrass_sigma(Fix::ZERO, Fix::ONE, Fix::ZERO));
        sec.fix(weierstrass_p(Fix::ONE, Fix::ZERO, Fix::ONE));
        sec.fix(weierstrass_zeta(Fix::ONE, Fix::from_i32(-1), Fix::ZERO));
        sec.fix(weierstrass_sigma(Fix::ONE, Fix::ZERO, Fix::from_i32(2)));
        // the NaN wrapper rule: any NaN argument maps to 0.0
        sec.word(weierstrass_p_f64(f64::NAN, 1.0, 0.0).to_bits());
        sec.word(weierstrass_zeta_f64(f64::NAN, 1.0, 0.0).to_bits());
        sec.word(weierstrass_sigma_f64(f64::NAN, 1.0, 0.0).to_bits());
    }
    total.word(sec.0);
    println!("weierstrass     {:016x}", sec.0);

    // M15: the BFP FFT / IFFT — the sweeps transform blocks whose
    // magnitudes sweep the guard bands (shift 0 keeps raws at 2^63, so
    // every stage rescales), hash every output word plus the block
    // exponent, and round-trip through the inverse.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xE7);
        for k in 0..n {
            let sz = [4usize, 16, 64][k % 3];
            let sh = [0u32, 6, 20, 40][k % 4];
            let mut re = Vec::with_capacity(sz);
            let mut im = Vec::with_capacity(sz);
            for _ in 0..sz {
                re.push(Fix::from_raw(g.signed_raw() >> sh));
                im.push(Fix::from_raw(g.signed_raw() >> sh));
            }
            let e = fft_bfp(&mut re, &mut im).unwrap();
            for v in re.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
    }
    {
        let mut g = Lcg::new(0xE8);
        for k in 0..n {
            let sz = [8usize, 32, 128][k % 3];
            let sh = [10u32, 30, 50][k % 3];
            let mut re = Vec::with_capacity(sz);
            let mut im = Vec::with_capacity(sz);
            for _ in 0..sz {
                re.push(Fix::from_raw(g.signed_raw() >> sh));
                im.push(Fix::from_raw(g.signed_raw() >> sh));
            }
            let e = fft_bfp(&mut re, &mut im).unwrap();
            let e2 = ifft_bfp(&mut re, &mut im, e).unwrap();
            for v in re.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e2));
        }
    }
    {
        // corner blocks: the guard-driven exponent paths
        let mut sz = 2usize;
        while sz <= 32 {
            let mut re = vec![Fix::MAX; sz];
            let mut im = vec![Fix::MIN; sz];
            let e = fft_bfp(&mut re, &mut im).unwrap();
            sec.fix(re[0]);
            sec.fix(im[0]);
            sec.fix(Fix::from_i32(e));
            let mut re = vec![Fix::ZERO; sz];
            let mut im = vec![Fix::ZERO; sz];
            for k in (0..sz).step_by(2) {
                re[k] = Fix::MAX;
                im[k + 1] = Fix::MIN;
            }
            let e = fft_bfp(&mut re, &mut im).unwrap();
            sec.fix(re[0]);
            sec.fix(im[0]);
            sec.fix(Fix::from_i32(e));
            sz <<= 1;
        }
    }
    {
        // impulse blocks exercise every twiddle of the size
        let mut sz = 8usize;
        while sz <= 128 {
            let mut re = vec![Fix::ZERO; sz];
            let mut im = vec![Fix::ZERO; sz];
            re[0] = Fix::ONE;
            let e = fft_bfp(&mut re, &mut im).unwrap();
            for v in re.iter() {
                sec.fix(*v);
            }
            for v in im.iter() {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
            sz <<= 1;
        }
    }
    total.word(sec.0);
    println!("fft             {:016x}", sec.0);

    // M16: the window generators — all nine members over a length grid
    // (odd/even, degenerate short lengths, a long block), every value
    // hashed; then window-then-FFT pipelines; then generic cosine_sum
    // sets that share no tabulated constants.
    type Wgens = [&'static dyn Fn(&mut [Fix]); 9];
    type Wgens2 = [&'static dyn Fn(&mut [Fix]); 5];
    type Wgens3 = [&'static dyn Fn(&mut [Fix]); 7];
    type Wgens4 = [&'static dyn Fn(&mut [Fix]); 4];
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xEB);
        let _ = &mut g;
        for k in 0..n {
            let sz = [3usize, 8, 9, 64, 256, 1024][k % 6];
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens = [
                &|s: &mut [Fix]| rect(s),
                &|s: &mut [Fix]| hann(s),
                &|s: &mut [Fix]| hamming(s),
                &|s: &mut [Fix]| blackman(s),
                &|s: &mut [Fix]| blackman_exact(s),
                &|s: &mut [Fix]| blackman_harris4(s),
                &|s: &mut [Fix]| nuttall(s),
                &|s: &mut [Fix]| blackman_nuttall(s),
                &|s: &mut [Fix]| flattop(s),
            ];
            for f in gens.iter() {
                f(&mut w);
                for v in w.iter() {
                    sec.fix(*v);
                }
            }
        }
    }
    {
        // window -> FFT pipeline, the standard spectral-analysis use
        let mut g = Lcg::new(0xEC);
        for k in 0..n {
            let sz = [64usize, 256][k % 2];
            let mut w = vec![Fix::ZERO; sz];
            if k % 2 == 0 {
                hann(&mut w);
            } else {
                flattop(&mut w);
            }
            for v in w.iter_mut() {
                let m = (g.next_u64() >> 40) as i64 - 512;
                *v = v.mul(Fix::from_raw(m * (1i64 << 22)));
            }
            let mut im = vec![Fix::ZERO; sz];
            let e = fft_bfp(&mut w, &mut im).unwrap();
            for v in w.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
    }
    {
        // corner lengths: the degenerate definitions and a long block
        let mut g = Lcg::new(0xED);
        let _ = &mut g;
        for sz in [1usize, 2, 3, 5, 63, 4096] {
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens = [
                &|s: &mut [Fix]| rect(s),
                &|s: &mut [Fix]| hann(s),
                &|s: &mut [Fix]| hamming(s),
                &|s: &mut [Fix]| blackman(s),
                &|s: &mut [Fix]| blackman_exact(s),
                &|s: &mut [Fix]| blackman_harris4(s),
                &|s: &mut [Fix]| nuttall(s),
                &|s: &mut [Fix]| blackman_nuttall(s),
                &|s: &mut [Fix]| flattop(s),
            ];
            for f in gens.iter() {
                f(&mut w);
                sec.fix(w[0]);
                sec.fix(w[sz / 2]);
                sec.fix(w[sz - 1]);
            }
        }
    }
    {
        // generic cosine_sum with LCG-drawn coefficient sets
        let mut g = Lcg::new(0xEE);
        for k in 0..n {
            let terms = 2 + (k % 4); // 2..5 coefficients
            let a: Vec<Fix> = (0..terms)
                .map(|_| {
                    let m = (g.next_u64() >> 42) as i64 - 128;
                    Fix::from_raw(m * (1i64 << 25))
                })
                .collect();
            let sz = [16usize, 65, 130][k % 3];
            let mut w = vec![Fix::ZERO; sz];
            cosine_sum(&mut w, &a);
            for v in w.iter() {
                sec.fix(*v);
            }
        }
    }
    total.word(sec.0);
    println!("windows         {:016x}", sec.0);

    // M17: the shape-based windows — bartlett/welch/parzen/bohman plus
    // tukey at three alphas, over the length grid and the degenerate
    // corners; then parzen/bartlett window->FFT pipelines.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0xEF);
        let _ = &mut g;
        for k in 0..n {
            let sz = [3usize, 8, 9, 64, 256, 1024][k % 6];
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens2 = [
                &|s: &mut [Fix]| bartlett(s),
                &|s: &mut [Fix]| welch(s),
                &|s: &mut [Fix]| parzen(s),
                &|s: &mut [Fix]| bohman(s),
                &|s: &mut [Fix]| tukey(s, Fix::from_f64(0.5)),
            ];
            for f in gens.iter() {
                f(&mut w);
                for v in w.iter() {
                    sec.fix(*v);
                }
            }
            if k % 2 == 0 {
                tukey(&mut w, Fix::from_f64(0.25));
            } else {
                tukey(&mut w, Fix::from_f64(0.75));
            }
            for v in w.iter() {
                sec.fix(*v);
            }
        }
        for sz in [1usize, 2, 5, 63, 4096] {
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens2 = [
                &|s: &mut [Fix]| bartlett(s),
                &|s: &mut [Fix]| welch(s),
                &|s: &mut [Fix]| parzen(s),
                &|s: &mut [Fix]| bohman(s),
                &|s: &mut [Fix]| tukey(s, Fix::from_f64(0.5)),
            ];
            for f in gens.iter() {
                f(&mut w);
                sec.fix(w[0]);
                sec.fix(w[sz / 2]);
                sec.fix(w[sz - 1]);
            }
        }
    }
    {
        // parzen/bartlett window -> FFT pipeline
        let mut g = Lcg::new(0xF0);
        for k in 0..n {
            let sz = [64usize, 256][k % 2];
            let mut w = vec![Fix::ZERO; sz];
            if k % 2 == 0 {
                parzen(&mut w);
            } else {
                bartlett(&mut w);
            }
            for v in w.iter_mut() {
                let m = (g.next_u64() >> 40) as i64 - 512;
                *v = v.mul(Fix::from_raw(m * (1i64 << 22)));
            }
            let mut im = vec![Fix::ZERO; sz];
            let e = fft_bfp(&mut w, &mut im).unwrap();
            for v in w.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
    }
    total.word(sec.0);
    println!("shapes          {:016x}", sec.0);

    // M18: the parameterized spectral-design windows — the exp-based and
    // series-based family over the length grid plus corners (kaiser to
    // the top supported beta, the degenerate sigma/alpha limits, the
    // dft family's low-attenuation corner at 63), then kaiser/dolph
    // window->FFT pipelines.
    sec = Fnv::new();
    {
        let _ = Lcg::new(0xF1);
        for k in 0..n {
            let sz = [3usize, 8, 9, 64, 256, 1024][k % 6];
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens3 = [
                &|s: &mut [Fix]| kaiser(s, Fix::from_f64(9.0)),
                &|s: &mut [Fix]| gaussian(s, Fix::from_f64(0.5)),
                &|s: &mut [Fix]| exponential(s, Fix::from_f64(3.0)),
                &|s: &mut [Fix]| lanczos(s),
                &|s: &mut [Fix]| dolph_chebyshev(s, Fix::from_f64(5.0)),
                &|s: &mut [Fix]| ultraspherical(s, Fix::from_f64(-0.5), Fix::from_f64(1.05)),
                &|s: &mut [Fix]| saramaki(s, Fix::from_f64(1.03)),
            ];
            for f in gens.iter() {
                f(&mut w);
                for v in w.iter() {
                    sec.fix(*v);
                }
            }
            if k % 2 == 0 {
                kaiser(&mut w, Fix::from_i32(23));
            } else {
                gaussian(&mut w, Fix::ZERO);
            }
            for v in w.iter() {
                sec.fix(*v);
            }
        }
        for sz in [1usize, 2, 5, 63, 4096] {
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens3 = [
                &|s: &mut [Fix]| kaiser(s, Fix::from_i32(23)),
                &|s: &mut [Fix]| gaussian(s, Fix::from_f64(0.5)),
                &|s: &mut [Fix]| exponential(s, Fix::from_i32(30)),
                &|s: &mut [Fix]| lanczos(s),
                &|s: &mut [Fix]| dolph_chebyshev(s, Fix::from_i32(9)),
                &|s: &mut [Fix]| ultraspherical(s, Fix::from_f64(-0.5), Fix::from_f64(1.02)),
                &|s: &mut [Fix]| saramaki(s, Fix::from_f64(1.03)),
            ];
            for f in gens.iter() {
                f(&mut w);
                sec.fix(w[0]);
                sec.fix(w[sz / 2]);
                sec.fix(w[sz - 1]);
            }
        }
    }
    {
        let mut g = Lcg::new(0xF2);
        for k in 0..n {
            let sz = [64usize, 256][k % 2];
            let mut w = vec![Fix::ZERO; sz];
            if k % 2 == 0 {
                kaiser(&mut w, Fix::from_f64(9.0));
            } else {
                dolph_chebyshev(&mut w, Fix::from_f64(5.0));
            }
            for v in w.iter_mut() {
                let m = (g.next_u64() >> 40) as i64 - 512;
                *v = v.mul(Fix::from_raw(m * (1i64 << 22)));
            }
            let mut im = vec![Fix::ZERO; sz];
            let e = fft_bfp(&mut w, &mut im).unwrap();
            for v in w.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
        let mut w = vec![Fix::ZERO; 128];
        saramaki(&mut w, Fix::from_f64(1.1));
        for v in w.iter() {
            sec.fix(*v);
        }
    }
    total.word(sec.0);
    println!("spectral        {:016x}", sec.0);

    // M19: the hybrid/variant windows — the four new generators over the
    // length grid plus corners, then a hann-poisson->FFT pipeline and a
    // riemann power sweep.
    sec = Fnv::new();
    {
        let _ = Lcg::new(0xF3);
        for k in 0..n {
            let sz = [3usize, 8, 9, 64, 256, 1024][k % 6];
            let mut w = [Fix::ZERO; 1024];
            let gens: Wgens4 = [
                &|s: &mut [Fix]| bartlett_hann(s),
                &|s: &mut [Fix]| hann_poisson(s, Fix::from_f64(2.0)),
                &|s: &mut [Fix]| riesz(s),
                &|s: &mut [Fix]| riemann(s, Fix::from_f64(0.5)),
            ];
            for f in gens.iter() {
                f(&mut w[..sz]);
                for v in w[..sz].iter() {
                    sec.fix(*v);
                }
            }
            riemann(&mut w[..sz], Fix::from_f64(1.5));
            for v in w[..sz].iter() {
                sec.fix(*v);
            }
        }
        for sz in [1usize, 2, 5, 63, 4096] {
            let mut w = vec0(sz);
            let gens: Wgens4 = [
                &|s: &mut [Fix]| bartlett_hann(s),
                &|s: &mut [Fix]| hann_poisson(s, Fix::ZERO),
                &|s: &mut [Fix]| riesz(s),
                &|s: &mut [Fix]| riemann(s, Fix::ONE),
            ];
            for f in gens.iter() {
                f(&mut w);
                sec.fix(w[0]);
                sec.fix(w[sz / 2]);
                sec.fix(w[sz - 1]);
            }
        }
    }
    {
        let mut g = Lcg::new(0xF4);
        for _k in 0..n {
            let mut w = [Fix::ZERO; 64];
            hann_poisson(&mut w, Fix::from_f64(2.0));
            for v in w.iter_mut() {
                let m = (g.next_u64() >> 40) as i64 - 512;
                *v = v.mul(Fix::from_raw(m * (1i64 << 22)));
            }
            let mut im = [Fix::ZERO; 64];
            let e = fft_bfp(&mut w, &mut im).unwrap();
            for v in w.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
        for k in 0..n {
            let mut w = [Fix::ZERO; 256];
            riemann(&mut w, Fix::from_f64(0.25 + 0.5 * k as f64));
            for v in w.iter() {
                sec.fix(*v);
            }
        }
    }
    total.word(sec.0);
    println!("hybrid          {:016x}", sec.0);

    // M20: the parameterized special windows — cauchy/planck/taylor/kbd/
    // dpss over the length grid plus corners (the kbd Princen-Bradley
    // pairing lengths, the dpss corners at nw = 0 and the top of the
    // range), then a dpss->FFT pipeline and a kbd->FFT pipeline.
    type Wgens5 = [&'static dyn Fn(&mut [Fix]); 5];
    type RbjQ = [fn(Fix, Fix, Fix) -> BiquadCoeffs; 6];
    type RbjG = [fn(Fix, Fix, Fix, Fix) -> BiquadCoeffs; 3];
    sec = Fnv::new();
    {
        let _ = Lcg::new(0xF5);
        for k in 0..n {
            let sz = [3usize, 8, 9, 64, 256, 1024][k % 6];
            let mut w = vec![Fix::ZERO; sz];
            let gens: Wgens5 = [
                &|s: &mut [Fix]| cauchy(s, Fix::from_f64(3.0)),
                &|s: &mut [Fix]| planck_taper(s, Fix::from_f64(0.25)),
                &|s: &mut [Fix]| taylor(s, 4, Fix::from_f64(30.0)),
                &|s: &mut [Fix]| kbd(s, Fix::from_f64(12.5664)),
                &|s: &mut [Fix]| dpss(s, Fix::from_f64(4.0)),
            ];
            for f in gens.iter() {
                f(&mut w);
                for v in w.iter() {
                    sec.fix(*v);
                }
            }
            // parameter sweeps at two grid points per family
            if k % 2 == 0 {
                cauchy(&mut w, Fix::from_f64(0.5));
            } else {
                planck_taper(&mut w, Fix::from_f64(0.75));
            }
            for v in w.iter() {
                sec.fix(*v);
            }
            if k % 2 == 0 {
                taylor(&mut w, 6, Fix::from_f64(60.0));
            } else {
                kbd(&mut w, Fix::ZERO);
            }
            for v in w.iter() {
                sec.fix(*v);
            }
            if k % 2 == 0 {
                dpss(&mut w, Fix::from_f64(2.0));
            } else {
                dpss(&mut w, Fix::ZERO);
            }
            for v in w.iter() {
                sec.fix(*v);
            }
        }
        for sz in [1usize, 2, 4, 63, 4096] {
            let mut w = vec0(sz);
            let gens: Wgens5 = [
                &|s: &mut [Fix]| cauchy(s, Fix::from_f64(12.0)),
                &|s: &mut [Fix]| planck_taper(s, Fix::ONE),
                &|s: &mut [Fix]| taylor(s, 10, Fix::from_f64(90.0)),
                &|s: &mut [Fix]| kbd(s, Fix::from_f64(18.8496)),
                &|s: &mut [Fix]| dpss(s, Fix::from_f64(1.0)),
            ];
            for f in gens.iter() {
                f(&mut w);
                sec.fix(w[0]);
                sec.fix(w[sz / 2]);
                sec.fix(w[sz - 1]);
            }
        }
        // the 4097-length dpss corner: the Kaiser surrogate fallback
        let mut big = vec![Fix::ZERO; 4097];
        dpss(&mut big, Fix::from_f64(3.0));
        sec.fix(big[0]);
        sec.fix(big[2048]);
        sec.fix(big[4096]);
    }
    {
        // dpss/kbd window -> FFT pipeline
        let mut g = Lcg::new(0xF6);
        for k in 0..n {
            let sz = [64usize, 256][k % 2];
            let mut w = vec![Fix::ZERO; sz];
            if k % 2 == 0 {
                dpss(&mut w, Fix::from_f64(3.0));
            } else {
                kbd(&mut w, Fix::from_f64(12.5664));
            }
            for v in w.iter_mut() {
                let m = (g.next_u64() >> 40) as i64 - 512;
                *v = v.mul(Fix::from_raw(m * (1i64 << 22)));
            }
            let mut im = vec![Fix::ZERO; sz];
            let e = fft_bfp(&mut w, &mut im).unwrap();
            for v in w.iter().chain(im.iter()) {
                sec.fix(*v);
            }
            sec.fix(Fix::from_i32(e));
        }
        // the Princen-Bradley pairing of the kbd window enters the hash
        let mut w = vec![Fix::ZERO; 64];
        kbd(&mut w, Fix::from_f64(12.5664));
        for i in 0..32 {
            let pb = w[i].mul(w[i]).add(w[i + 32].mul(w[i + 32]));
            sec.fix(pb);
        }
    }
    total.word(sec.0);
    println!("special         {:016x}", sec.0);

    // M27: the quaternion family — LCG (a, b, t) draws over the full raw
    // domain, every algebra op hashed (the Hamilton product, the
    // norm/inverse/normalize chain, exp, the rotate and axis-angle
    // pipelines), slerp and nlerp over independent (a, b, t) triples, the
    // f32/f64 conversion boundaries, and the basis anchors (the i*j = k
    // table, the unit round trips at the t ends and center).
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0x71);
        for _ in 0..n {
            let a = Quat::from_raws(
                g.signed_raw(),
                g.signed_raw(),
                g.signed_raw(),
                g.signed_raw(),
            );
            let b = Quat::from_raws(
                g.signed_raw(),
                g.signed_raw(),
                g.signed_raw(),
                g.signed_raw(),
            );
            let t = Fix::from_raw(g.signed_raw());
            sec.quat(a.mul(b));
            sec.quat(a.add(b));
            sec.quat(a.sub(b));
            sec.quat(a.conjugate());
            sec.quat(a.inverse());
            sec.quat(a.scale(t));
            sec.quat(a.normalize());
            sec.quat(a.exp());
            sec.fix(a.dot(b));
            sec.fix(a.norm_squared());
            sec.fix(a.norm());
            sec.quat(slerp(a, b, t));
            sec.quat(nlerp(a, b, t));
            let (rx, ry, rz) = (
                Fix::from_raw(g.signed_raw()),
                Fix::from_raw(g.signed_raw()),
                Fix::from_raw(g.signed_raw()),
            );
            let (px, py, pz) = a.rotate(rx, ry, rz);
            sec.fix(px);
            sec.fix(py);
            sec.fix(pz);
            sec.quat(Quat::from_axis_angle(rx, ry, rz, t));
        }
        // the basis table: every pair through mul, plus the norm-1 and
        // normalize identities per basis element
        let basis = [Quat::ZERO, Quat::IDENTITY, Quat::I, Quat::J, Quat::K];
        for &a in basis.iter() {
            for &b in basis.iter() {
                sec.quat(a.mul(b));
            }
            sec.fix(a.norm());
            sec.quat(a.normalize());
        }
        // the unit round trips: slerp/nlerp between the basis at the t
        // ends and the center
        for &t in [Fix::ZERO, Fix::from_f64(0.5), Fix::ONE].iter() {
            sec.quat(slerp(Quat::IDENTITY, Quat::I, t));
            sec.quat(nlerp(Quat::IDENTITY, Quat::I, t));
            sec.quat(slerp(Quat::I, Quat::J.neg(), t));
        }
        // the conversion boundaries: arbitrary finite f64 components
        let mut g = Lcg::new(0x72);
        for _ in 0..n {
            let q = Quat::from_f64(
                f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF),
                f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF),
                f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF),
                f64::from_bits(g.next_u64() & 0x7FEF_FFFF_FFFF_FFFF),
            );
            let (w, x, y, z) = q.to_f64();
            sec.f64(w);
            sec.f64(x);
            sec.f64(y);
            sec.f64(z);
            let (w, x, y, z) = q.to_f32();
            sec.f32(w);
            sec.f32(x);
            sec.f32(y);
            sec.f32(z);
        }
    }
    total.word(sec.0);
    println!("quat            {:016x}", sec.0);

    // M28: real spherical harmonics — LCG (x, phi) draws with x split
    // between the [-1, 1] band and the overflow rails (the ZERO policy is
    // part of the contract), the full l = 0..=6 grid (l = 5, 6 hash the
    // l > LMAX policy), assoc_legendre on the same points, the ACN channel
    // numbers, and the pole/identity anchors.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0x73);
        for _ in 0..n {
            let x = Fix::from_raw(g.signed_raw() >> 31); // mostly [-2, 2]
            let phi = Fix::from_raw(g.signed_raw());
            for l in 0..=6u32 {
                for m in -(l as i32)..=(l as i32) {
                    sec.fix(real_sh(l, m, x, phi));
                }
                for m in 0..=l {
                    sec.fix(assoc_legendre(l, m, x));
                    sec.word(acn(l, m as i32) as u64);
                }
            }
        }
        // the pole and identity anchors per l, plus the domain policies
        for &x in [Fix::ZERO, Fix::ONE, -Fix::ONE, Fix::from_f64(0.5)].iter() {
            for l in 0..=4u32 {
                for m in 0..=l {
                    sec.fix(assoc_legendre(l, m, x));
                }
            }
        }
        sec.fix(assoc_legendre(5, 0, Fix::ZERO)); // l > LMAX -> ZERO
        sec.fix(assoc_legendre(2, 3, Fix::ZERO)); // m > l -> ZERO
        sec.fix(assoc_legendre(2, 1, Fix::from_raw(1i64 << 33))); // |x| > 1
        sec.fix(real_sh(5, 0, Fix::ZERO, Fix::ZERO)); // l > LMAX -> ZERO
        sec.fix(real_sh(2, 3, Fix::ZERO, Fix::ZERO)); // |m| > l -> ZERO
        sec.fix(real_sh(1, 0, Fix::from_raw(3i64 << 32), Fix::ZERO)); // |x| > 1
    }
    total.word(sec.0);
    println!("sh              {:016x}", sec.0);

    // M29: the panning laws — LCG p draws over the full raw domain (the
    // rail_pan clamp on |p| > 1 is part of the contract), the exact
    // center/hard-pan anchors, and the constant-power sum identities.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0x74);
        for _ in 0..n {
            let p = Fix::from_raw(g.signed_raw());
            sec.fix2(pan_sine(p));
            sec.fix2(pan_sqrt(p));
            sec.fix2(pan_linear(p));
        }
        for &p in [
            Fix::ZERO,
            Fix::ONE,
            -Fix::ONE,
            Fix::from_f64(0.5),
            Fix::from_f64(-0.5),
            Fix::MAX,
            Fix::MIN,
        ]
        .iter()
        {
            sec.fix2(pan_sine(p));
            sec.fix2(pan_sqrt(p));
            sec.fix2(pan_linear(p));
        }
        // the constant-power identity L^2 + R^2 = 1 for both laws
        for _ in 0..16 {
            let p = Fix::from_raw(g.signed_raw() >> 33);
            let (l, r) = pan_sqrt(p);
            sec.fix(l.mul(l).add(r.mul(r)));
            let (l, r) = pan_sine(p);
            sec.fix(l.mul(l).add(r.mul(r)));
        }
    }
    total.word(sec.0);
    println!("pan             {:016x}", sec.0);

    // M30: the ADAA antiderivatives — ln_cosh and atan_antideriv over the
    // full raw sweep (the |x| rails past ~44 included), the three
    // first-order integrals over independent (x1, x0) pairs, the
    // second-order adaa2_sin over sweep3 triples, and the degenerate
    // segment (x1 == x0) anchors.
    sec = Fnv::new();
    {
        sweep1(&mut sec, n, 0x75, ln_cosh, &anchors);
        sweep1(&mut sec, n, 0x76, atan_antideriv, &anchors);
        let mut g = Lcg::new(0x77);
        for _ in 0..n {
            let x1 = Fix::from_raw(g.signed_raw() >> 8);
            let x0 = Fix::from_raw(g.signed_raw() >> 8);
            sec.fix(adaa1_sin(x1, x0));
            sec.fix(adaa1_tanh(x1, x0));
            sec.fix(adaa1_atan(x1, x0));
        }
        sweep3(&mut sec, n, 0x78, adaa2_sin, &anchors);
        // the degenerate segment is the waveshaper (the guard/fallback)
        for &x in [Fix::ZERO, Fix::ONE, Fix::from_f64(-1.5), Fix::from_raw(5)].iter() {
            sec.fix(adaa1_sin(x, x));
            sec.fix(adaa1_tanh(x, x));
            sec.fix(adaa1_atan(x, x));
        }
        // symmetric segments are exact zeros (the even antiderivatives)
        sec.fix(adaa1_sin(Fix::from_f64(2.0), Fix::from_f64(-2.0)));
        sec.fix(adaa1_tanh(Fix::from_f64(1.1), Fix::from_f64(-1.1)));
        sec.fix(adaa1_atan(Fix::from_f64(0.4), Fix::from_f64(-0.4)));
    }
    total.word(sec.0);
    println!("adaa            {:016x}", sec.0);

    // M31: the Thiran allpass coefficient solvers — LCG delta draws over
    // the (0, 4] band (abs-folded) plus the unclamped signed rails, all
    // four orders hashed per draw, and the exact pure-delay anchors at
    // the integer deltas.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0x79);
        for _ in 0..n {
            let dr = g.signed_raw() >> 29; // up to +-4 on the grid
            let delta = if dr == 0 {
                Fix::from_raw(1)
            } else {
                Fix::from_raw(dr.abs())
            };
            sec.fixn(&thiran1(delta));
            sec.fixn(&thiran2(delta));
            sec.fixn(&thiran3(delta));
            sec.fixn(&thiran4(delta));
            sec.fixn(&thiran2(Fix::from_raw(dr))); // the signed rails
        }
        // the integer deltas are the exact pure delays (a1..aN all zero)
        for k in [1i64, 2, 3, 4].iter() {
            let d = Fix::from_i32(*k as i32);
            sec.fixn(&thiran1(d));
            sec.fixn(&thiran2(d));
            sec.fixn(&thiran3(d));
            sec.fixn(&thiran4(d));
        }
        // the half-sample anchor and the raw rails
        for &d in [Fix::ZERO, Fix::from_f64(0.5), Fix::MAX, Fix::MIN].iter() {
            sec.fixn(&thiran1(d));
            sec.fixn(&thiran4(d));
        }
    }
    total.word(sec.0);
    println!("thiran          {:016x}", sec.0);

    // M32: the coefficient solvers — the two one-poles, both SVF variants
    // and the nine RBJ biquads over LCG (fc, fs, q, gain) draws with fs
    // over the three standard rates plus drawn rates, fc folded into
    // (0, fs/2), q over [0.001, 30], gain over +-24 dB; the rail corners
    // (fs = 0, q = 0, fc = 0 and fc -> fs/2) hashed on purpose.
    sec = Fnv::new();
    {
        let qk: RbjQ = [rbj_lpf, rbj_hpf, rbj_bpf_peak, rbj_bpf_skirt, rbj_notch, rbj_apf];
        let gk: RbjG = [rbj_peaking, rbj_low_shelf, rbj_high_shelf];
        let mut g = Lcg::new(0x7A);
        for k in 0..n {
            let fs = match k % 4 {
                0 => Fix::from_i32(44100),
                1 => Fix::from_i32(48000),
                2 => Fix::from_i32(96000),
                _ => Fix::from_i32(8000 + (g.next_u64() % 184_001) as i32),
            };
            let half = fs.div(Fix::from_i32(2));
            // fc in (0, fs/2]: the ratio raw lands in [1, 2^31)
            let fc = half.mul(Fix::from_raw((g.next_u64() >> 33) as i64 + 1));
            // q over roughly [0.001, 30]
            let q = Fix::from_raw((g.next_u64() % 129_000_000_000) as i64 + 4_500_000);
            // gain over +-24 dB at ~2.4e-4 dB resolution
            let gain = Fix::from_raw(((g.next_u64() % 4800) as i64 - 2400) * (1i64 << 22));
            let tau = Fix::from_raw((g.next_u64() % 1_000_000) as i64 + 1);
            sec.fix(onepole_lp(fc, fs));
            sec.fix(onepole_tau(tau, fs));
            sec.svf(svf_coeffs(fc, fs, q));
            sec.svf(svf_coeffs_fast(fc, fs, q));
            for f in qk.iter() {
                sec.biquad(f(fc, fs, q));
            }
            for f in gk.iter() {
                sec.biquad(f(fc, fs, q, gain));
            }
        }
        // the anchor corners: the dyadic cookbook point, the q and fc
        // rails, zero gain, and the fs = 0 division rail
        let fs = Fix::from_i32(48000);
        let half = fs.div(Fix::from_i32(2));
        let fcq = half.div(Fix::from_i32(2));
        for &fc in [fcq, half, Fix::ZERO].iter() {
            for &q in [Fix::ONE.div(Fix::from_i32(2)), Fix::ZERO, Fix::MAX, Fix::MIN].iter() {
                sec.svf(svf_coeffs(fc, fs, q));
                sec.svf(svf_coeffs_fast(fc, fs, q));
                for f in qk.iter() {
                    sec.biquad(f(fc, fs, q));
                }
                for f in gk.iter() {
                    sec.biquad(f(fc, fs, q, Fix::from_i32(6)));
                    sec.biquad(f(fc, fs, q, Fix::ZERO));
                }
            }
        }
        sec.fix(onepole_lp(Fix::ZERO, fs));
        sec.fix(onepole_lp(half, fs));
        sec.fix(onepole_tau(Fix::ZERO, fs));
        sec.fix(onepole_tau(Fix::ONE, fs));
        sec.fix(onepole_lp(Fix::from_i32(1000), Fix::ZERO)); // the fs = 0 rail
        sec.svf(svf_coeffs(Fix::from_i32(1000), Fix::ZERO, Fix::ONE));
        sec.biquad(rbj_lpf(Fix::from_i32(1000), Fix::ZERO, Fix::ONE));
    }
    total.word(sec.0);
    println!("filters         {:016x}", sec.0);

    // M33: the Q127.128 internal mode — full-width 256-bit LCG draws into
    // the four wide2 cores and the six hyperbolic cores (all four output
    // words hashed), the rail/anchor corners, the ten *_wide2 wrappers
    // over full-width Wq draws (both output words hashed), the Wq2
    // arithmetic (mul/div/fma/sqrt) over full-width draws plus the
    // generator's tie anchors, and the round-trip chain
    // Wq -> Wq2 -> arithmetic -> Wq.
    sec = Fnv::new();
    {
        let mut g = Lcg::new(0x3C);
        for _ in 0..n {
            let x = Wq2::from_bits(
                (g.next_u64() >> 1) as i64,
                g.next_u64(),
                g.next_u64(),
                g.next_u64(),
            );
            sec.wq2(w2exp(x));
            sec.wq2(w2log(x));
            sec.wq2(w2expm1(x));
            sec.wq2(w2log1p(x));
        }
        for x in [
            Wq2::ZERO,
            Wq2::ONE,
            Wq2::MIN,
            Wq2::MAX,
            Wq2::from_bits(0, 1, 0, 0),
            Wq2::from_bits(0, 2, 0, 0),
            Wq2::from_bits(0, 89, 0, 0),
            Wq2::from_bits(-1, u64::MAX - 88, 0, 0),
        ]
        .iter()
        {
            sec.wq2(w2exp(*x));
            sec.wq2(w2log(*x));
            sec.wq2(w2expm1(*x));
            sec.wq2(w2log1p(*x));
        }
    }
    {
        let mut g = Lcg::new(0x3D);
        for _ in 0..n {
            let x = Wq2::from_bits(
                (g.next_u64() >> 1) as i64,
                g.next_u64(),
                g.next_u64(),
                g.next_u64(),
            );
            sec.word(sinh_wide2(x.to_wq()).hi() as u64);
            sec.word(sinh_wide2(x.to_wq()).lo());
            sec.word(cosh_wide2(x.to_wq()).hi() as u64);
            sec.word(cosh_wide2(x.to_wq()).lo());
            sec.word(tanh_wide2(x.to_wq()).hi() as u64);
            sec.word(tanh_wide2(x.to_wq()).lo());
        }
        for _ in 0..n / 4 {
            let x = Wq2::from_bits(
                (g.next_u64() >> 3) as i64,
                g.next_u64() >> 3,
                g.next_u64(),
                g.next_u64(),
            );
            sec.wq2(w2exp(x));
            sec.wq2(w2log(x));
        }
    }
    {
        let mut g = Lcg::new(0x3E);
        for _ in 0..n {
            let x = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            sec.word(exp_wide2(x).hi() as u64);
            sec.word(exp_wide2(x).lo());
            sec.word(log_wide2(x).hi() as u64);
            sec.word(log_wide2(x).lo());
            sec.word(expm1_wide2(x).hi() as u64);
            sec.word(expm1_wide2(x).lo());
            sec.word(log1p_wide2(x).hi() as u64);
            sec.word(log1p_wide2(x).lo());
            sec.word(sinh_wide2(x).hi() as u64);
            sec.word(sinh_wide2(x).lo());
            sec.word(cosh_wide2(x).hi() as u64);
            sec.word(cosh_wide2(x).lo());
            sec.word(tanh_wide2(x).hi() as u64);
            sec.word(tanh_wide2(x).lo());
            sec.word(asinh_wide2(x).hi() as u64);
            sec.word(asinh_wide2(x).lo());
            sec.word(acosh_wide2(x).hi() as u64);
            sec.word(acosh_wide2(x).lo());
            sec.word(atanh_wide2(x).hi() as u64);
            sec.word(atanh_wide2(x).lo());
        }
        for x in [Wq::ZERO, Wq::ONE, Wq::MAX, Wq::MIN].iter() {
            sec.word(exp_wide2(*x).hi() as u64);
            sec.word(exp_wide2(*x).lo());
            sec.word(log_wide2(*x).hi() as u64);
            sec.word(log_wide2(*x).lo());
            sec.word(tanh_wide2(*x).hi() as u64);
            sec.word(tanh_wide2(*x).lo());
            sec.word(acosh_wide2(*x).hi() as u64);
            sec.word(acosh_wide2(*x).lo());
            sec.word(atanh_wide2(*x).hi() as u64);
            sec.word(atanh_wide2(*x).lo());
        }
    }
    {
        let mut g = Lcg::new(0x3F);
        for _ in 0..n {
            let a = Wq2::from_bits(
                (g.next_u64() >> 1) as i64,
                g.next_u64(),
                g.next_u64(),
                g.next_u64(),
            );
            let b = Wq2::from_bits(
                (g.next_u64() >> 1) as i64,
                g.next_u64(),
                g.next_u64(),
                g.next_u64(),
            );
            let c = Wq2::from_bits(
                (g.next_u64() >> 1) as i64,
                g.next_u64(),
                g.next_u64(),
                g.next_u64(),
            );
            sec.wq2(a.mul(b));
            sec.wq2(a.div(b));
            sec.wq2(a.fma(b, c));
            sec.wq2(a.add(b));
            sec.wq2(a.sub(b));
            sec.wq2(a.neg());
        }
        for a in [Wq2::ZERO, Wq2::ONE, Wq2::MIN, Wq2::MAX].iter() {
            for b in [Wq2::ZERO, Wq2::ONE, Wq2::MIN, Wq2::MAX].iter() {
                sec.wq2(a.mul(*b));
                sec.wq2(a.div(*b));
                sec.wq2(a.add(*b));
                sec.wq2(a.sub(*b));
            }
            sec.wq2(a.sqrt());
        }
        // the generator's tie anchors: raw 3 * 0.5 -> raw 2 (half-up),
        // raw 1 / 2.0 -> raw 1, the correctly rounded sqrt(2.0), and the
        // single-rounding fma across the rail
        sec.wq2(Wq2::from_bits(0, 0, 0, 3).mul(Wq2::from_bits(0, 0, 1u64 << 63, 0)));
        sec.wq2(Wq2::from_bits(0, 0, 0, 1).div(Wq2::from_bits(0, 2, 0, 0)));
        sec.wq2(Wq2::from_bits(0, 1, 0, 0).neg().div(Wq2::from_bits(0, 2, 0, 0)));
        sec.wq2(Wq2::from_bits(0, 1, 0, 0).sqrt());
        sec.wq2(Wq2::MAX.fma(
            Wq2::from_bits(0, 2, 0, 0),
            Wq2::from_bits(i64::MIN, 0, 0, 1),
        ));
        // the round-trip chain Wq -> Wq2 -> mul -> Wq
        let mut g = Lcg::new(0x41);
        for _ in 0..n / 2 {
            let x = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let y = Wq::from_bits((g.next_u64() >> 1) as i64, g.next_u64());
            let p = Wq2::from_wq(x).mul(Wq2::from_wq(y)).to_wq();
            sec.word(p.hi() as u64);
            sec.word(p.lo());
        }
    }
    total.word(sec.0);
    println!("wide2           {:016x}", sec.0);

    println!();
    println!("swmath determinism hash: {:016x}", total.0);
    println!("(compare across Linux / Windows / OpenBSD, x86_64 / i686 / ARM,");
    println!(" debug / release — identical hashes prove the bit-exact contract)");
}
