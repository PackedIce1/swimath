//! Fast coefficient solvers for the workhorse filter structures:
//! one-pole smoothers, the topology-preserving-transform state
//! variable filter (SVF), and the full RBJ Audio EQ Cookbook biquad
//! family.
//!
//! Everything here computes COEFFICIENTS on the Q31.32 grid; the
//! sample loops that consume them are documented in the function
//! docs and were proven numerically before implementation
//! (`scripts/verify_m32.py`, mpmath-60):
//!
//! * the SVF loop below realizes the exact TPT identity
//!   `H(z) = H_analog(j*tan(w/2)/g)` with the normalized analog
//!   prototype `1/(s^2 + s/Q + 1)` — the simulated impulse response
//!   matches the analytic response to ~1e-49 at 50 digits, which
//!   places the cutoff EXACTLY at `fc` (|H| = Q there);
//! * all nine RBJ types meet their defining contracts at 60 digits
//!   (dc/Nyquist gains, the f0 response value, unity |H| for the
//!   allpass);
//! * stability is MEASURED, not recalled: the RBJ pole radii stay
//!   below 1 over the whole design domain (worst 0.99999 on the
//!   f0/Fs x Q grid, the boundary case f0 -> Nyquist at high Q), and
//!   the SVF impulse tails decay over the same grid.
//!
//! Formulas: RBJ types follow the W3C copy of Robert Bristow-Johnson's
//! "Audio EQ Cookbook" (w3.org/TR/audio-eq-cookbook/, W3C Working
//! Group Note, ed. Raymond Toy, 08 June 2021) verbatim; the SVF is
//! the Zavalishin/Simper topology-preserving transform
//! (V. Zavalishin, "The Art of VA Filter Design"; A. Simper's Cytomic
//! papers), with the state convention and resolution derived in this
//! module's docs and proven against the TPT identity.
//!
//! THE GRID STORY: the only transcendentals are the per-call
//! sin/cos/tan/exp/powf/sqrt of the tree's audited pipelines
//! (<= 1 ulp each, powf ~1.5); everything else is the fixed
//! arithmetic template spelled out per function below, so the golden
//! truths are 60-digit mpmath values at the mirrored grid inputs and
//! the tolerances follow the documented floor model (chain roundings
//! plus audited transcendental ulps). THE HONEST DEVIATIONS: the
//! exp-form one-pole is NOT amplitude-exact at fc (|H(fc)| = 0.7186
//! at fc/Fs = 0.1, 0.752 at 0.2 — vs 0.7071; the deviation table is
//! in the doc) and the linear-g fast SVF deviates from the exact tan
//! by x^2/3 relative (0.8% at fc/Fs = 0.05, 3.3% at 0.1, 13.5% at
//! 0.2) — both documented, both still stable (stability does not
//! depend on the cutoff accuracy).
//!
//! Contract: `0 < f0 < fs/2`, `q > 0` for the resonant solvers; the
//! functions never panic — out-of-domain inputs rail through the
//! house division/mul deterministically (documented per function).
//!
//! ```
//! use swmath::{rbj_lpf, svf_coeffs, Fix};
//! // Q = 1/2 at f0 = Fs/4: alpha = 1, every coefficient dyadic-exact
//! let fs = Fix::from_i32(48000);
//! let c = rbj_lpf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
//! assert_eq!(c.b0.raw(), 1 << 30); // 1/4
//! assert_eq!(c.b1.raw(), 1 << 31); // 1/2
//! assert_eq!(c.a1.raw(), 0);       // pure 2-pole, no feed term
//! // a 0 dB peaking EQ is the identity; the SVF at Q = 1/2 has k = 2
//! let s = svf_coeffs(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
//! assert_eq!(s.k.raw(), 2 << 32);
//! ```

use crate::consts::{PI, TWO_PI};
use crate::explog::exp;
use crate::fix::Fix;
use crate::pow::powf;
use crate::sqrt::sqrt;
use crate::trig::{cos, sin, tan};

/// `w0 = 2*pi*f0/fs` — the shared RBJ/SVF intermediate (two muls and
/// a division over the exact TWO_PI grid constant).
fn omega0(f0: Fix, fs: Fix) -> Fix {
    Fix::from_raw(TWO_PI).mul(f0).div(fs)
}

// ---------------------------------------------------------------------
// one-pole
// ---------------------------------------------------------------------

/// One-pole lowpass smoothing coefficient
/// `c = exp(-2*pi*fc/fs)` for the loop
/// `y[n] = c*y[n-1] + (1-c)*x[n]`.
///
/// The classic exp form: exact exponential decay, the impulse
/// response halves every `1/(2*fc)` samples. NOT amplitude-exact at
/// fc: `|H(fc)| = 0.7186` at `fc/Fs = 0.1` and `0.752` at `0.2`
/// (the −3 dB point sits slightly above fc; measured table
/// 0.7071/0.7072/0.71/0.7186/0.752 at fc/Fs = 0.001/0.01/0.05/0.1/0.2
/// in `scripts/verify_m32.py`). `fc = 0` gives `c = 1` (frozen
/// output); huge `fc/Fs` saturates toward `c = 0` (passthrough).
///
/// ```
/// use swmath::{onepole_lp, Fix};
/// // fc = Fs*ln2/(2*pi) -> c = 1/2 exactly (exp(-ln 2))
/// let fs = Fix::from_i32(48000);
/// let fc = Fix::from_f64(core::f64::consts::LN_2 * 48000.0 / (2.0 * std::f64::consts::PI));
/// let c = onepole_lp(fc, fs);
/// assert!((c.raw() - (1i64 << 31)).abs() <= 2);
/// ```
pub fn onepole_lp(fc: Fix, fs: Fix) -> Fix {
    exp(omega0(fc, fs).neg())
}

/// One-pole time-constant smoothing coefficient
/// `s = 1 - exp(-1/(tau*fs))` for the loop
/// `y[n] += s*(x[n] - y[n])`.
///
/// The step response reaches `1 - 1/e` after exactly `tau` seconds
/// (the identity `(1-s)^(tau*fs) = exp(-1)` is exact). Equivalent to
/// `onepole_lp` with `fc = 1/(2*pi*tau)`, the parameterization used
/// for parameter smoothing and envelope followers.
///
/// ```
/// use swmath::{onepole_tau, Fix};
/// // tau = 1 ms at 48 kHz: one sample of the 48-sample time constant
/// let s = onepole_tau(Fix::from_f64(0.001), Fix::from_i32(48000));
/// assert!(s.raw() > 0 && s.raw() < Fix::ONE.raw());
/// ```
pub fn onepole_tau(tau: Fix, fs: Fix) -> Fix {
    let inv = Fix::ONE.div(tau.mul(fs));
    Fix::ONE.sub(exp(inv.neg()))
}

// ---------------------------------------------------------------------
// SVF (topology-preserving transform, Zavalishin/Simper)
// ---------------------------------------------------------------------

/// Coefficients of the TPT state variable filter. Consume with the
/// loop in the struct docs (proven against the TPT identity to
/// ~1e-49; see the module docs).
#[derive(Clone, Copy, Debug)]
pub struct SvfCoeffs {
    /// The integrator gain `tan(pi*fc/fs)` (linear `pi*fc/fs` in the
    /// fast variant).
    pub g: Fix,
    /// The damping `k = 1/Q`.
    pub k: Fix,
    /// The resolution gain `a1 = 1/(1 + g*(g + k))`.
    pub a1: Fix,
    /// `a2 = 2*g*a1`.
    pub a2: Fix,
    /// `a3 = 2*g*g*a1`.
    pub a3: Fix,
}

/// TPT SVF coefficients for cutoff `fc`, sample rate `fs`, quality
/// `q`. The proven sample loop (states `ic1`, `ic2` hold the
/// trapezoid carries `ic1 = s1 + g*v_prev`, `ic2 = s2 + g*s1`; the
/// resolution below is the exact algebra — the s1 terms cancel):
///
/// ```text
/// v    = (x - (k+g)*ic1 - ic2) * a1
/// ic1' = ic1 + a2*v3,  where v3 = x - (k+g)*ic1 - ic2 and a2 = 2*g*a1
/// ic2' = ic2 + 2*g*ic1 + a3*v3      (OLD ic1 on the right; a3 = 2*g^2*a1)
/// lp   = ic2' - g*ic1' + g^2*v      (the true s2' node)
/// bp   = ic1' - g*v                 (the true s1' node)
/// hp   = x - k*bp - lp
/// ```
///
/// The cutoff is EXACT (the resonance sits at `fc`, |H| = Q there);
/// stable for every `q > 0` and `fc < fs/2` (the TPT substitution
/// maps the stable analog prototype inside the unit circle — and the
/// measured pole radii confirm it). `q -> 0` rails `k` through the
/// house division; `fc -> fs/2` pushes `g -> inf` and `a1 -> 0`
/// deterministically.
///
/// ```
/// use swmath::{svf_coeffs, Fix};
/// let fs = Fix::from_i32(48000);
/// let s = svf_coeffs(Fix::from_i32(1000), fs, Fix::from_i32(2));
/// // k = 1/Q = 1/2 exactly
/// assert_eq!(s.k.raw(), 1 << 31);
/// // a1 = 1/(1 + g^2 + g*k) is in (0, 1) and a3 = g*a2/2 < g^2
/// assert!(s.a1.raw() > 0 && s.a1.raw() < (1i64 << 32));
/// ```
pub fn svf_coeffs(fc: Fix, fs: Fix, q: Fix) -> SvfCoeffs {
    let g = tan(omega0(fc, fs).div(Fix::from_i32(2)));
    svf_from_g(g, q)
}

/// The linear-g fast variant: `g = pi*fc/fs` — no tan call, the
/// classic per-block parameter-smoothing shortcut. The deviation from
/// the exact `tan` is the tan small-angle remainder `x^2/3` relative
/// (x = pi*fc/fs): 0.033% at `fc/Fs = 0.01`, 0.82% at `0.05`, 3.3%
/// at `0.1`, 13.5% at `0.2` — designed for `fc <= 0.055*fs` (error
/// <= 1%). The STRUCTURE (and its stability) is identical to
/// [`svf_coeffs`]; only the cutoff placement deviates.
///
/// ```
/// use swmath::{svf_coeffs_fast, Fix};
/// let fs = Fix::from_i32(48000);
/// let s = svf_coeffs_fast(Fix::from_i32(480), fs, Fix::ONE);
/// // g_fast = pi*fc/fs = pi/100, k = 1
/// assert!((s.g.raw() as f64 / (1i64 << 32) as f64 - std::f64::consts::PI / 100.0).abs() < 1e-9);
/// ```
pub fn svf_coeffs_fast(fc: Fix, fs: Fix, q: Fix) -> SvfCoeffs {
    let g = Fix::from_raw(PI).mul(fc).div(fs);
    svf_from_g(g, q)
}

/// The shared a1/a2/a3 template (pinned op order for both variants).
fn svf_from_g(g: Fix, q: Fix) -> SvfCoeffs {
    let k = Fix::ONE.div(q);
    let a1 = Fix::ONE.div(Fix::ONE.add(g.mul(g.add(k))));
    let a2 = Fix::from_i32(2).mul(g).mul(a1);
    let a3 = Fix::from_i32(2).mul(g.mul(g)).mul(a1);
    SvfCoeffs { g, k, a1, a2, a3 }
}

// ---------------------------------------------------------------------
// RBJ Audio EQ Cookbook biquads (W3C copy, verbatim formulas)
// ---------------------------------------------------------------------

/// Normalized RBJ biquad coefficients (`a0 = 1`): the transfer
/// function is `(b0 + b1 z^-1 + b2 z^-2)/(1 + a1 z^-1 + a2 z^-2)`,
/// the Direct Form 1 difference equation in the cookbook.
#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    /// The z^0 numerator tap.
    pub b0: Fix,
    /// The z^-1 numerator tap.
    pub b1: Fix,
    /// The z^-2 numerator tap.
    pub b2: Fix,
    /// The z^-1 denominator tap (sign as in the cookbook).
    pub a1: Fix,
    /// The z^-2 denominator tap (sign as in the cookbook).
    pub a2: Fix,
}

/// The shared denominator of the six Q-based types, normalized:
/// `alpha = sin(w0)/(2*Q)`, `a0 = 1 + alpha`,
/// `a1 = -2*cos(w0)/a0`, `a2 = (1 - alpha)/a0` (pinned op order).
fn rbj_den(s: Fix, c: Fix, q: Fix) -> (Fix, Fix, Fix, Fix) {
    let alpha = s.div(q.mul(Fix::from_i32(2)));
    let a0 = Fix::ONE.add(alpha);
    let a1 = Fix::from_i32(-2).mul(c).div(a0);
    let a2 = Fix::ONE.sub(alpha).div(a0);
    (alpha, a0, a1, a2)
}

/// `A = 10^(gain_db/40)` — the peaking/shelf amplitude intermediate.
fn shelf_a(gain_db: Fix) -> Fix {
    powf(Fix::from_i32(10), gain_db.div(Fix::from_i32(40)))
}

/// RBJ lowpass (12 dB/oct, resonant). Defining contract (verified at
/// 60 digits): gain 1 at dc, 0 at Nyquist, peak gain 1 at f0.
///
/// ```
/// use swmath::{rbj_lpf, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_lpf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw(), c.a1.raw(), c.a2.raw()),
///            (1 << 30, 1 << 31, 1 << 30, 0, 0));
/// ```
pub fn rbj_lpf(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (_alpha, a0, a1, a2) = rbj_den(s, c, q);
    let m = Fix::ONE.sub(c);
    let b0 = m.div(a0).div(Fix::from_i32(2));
    BiquadCoeffs { b0, b1: m.div(a0), b2: b0, a1, a2 }
}

/// RBJ highpass. Contract: gain 0 at dc, 1 at Nyquist, 1 at f0.
///
/// ```
/// use swmath::{rbj_hpf, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_hpf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw(), c.a1.raw(), c.a2.raw()),
///            (1 << 30, -(1i64 << 31), 1 << 30, 0, 0));
/// ```
pub fn rbj_hpf(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (_alpha, a0, a1, a2) = rbj_den(s, c, q);
    let m = Fix::ONE.add(c);
    let b0 = m.div(a0).div(Fix::from_i32(2));
    let b1 = m.div(a0).neg();
    BiquadCoeffs { b0, b1, b2: b0, a1, a2 }
}

/// RBJ bandpass, constant 0 dB peak gain. Contract: gain 1 at f0.
///
/// ```
/// use swmath::{rbj_bpf_peak, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_bpf_peak(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw()), (1 << 31, 0, -(1i64 << 31)));
/// ```
pub fn rbj_bpf_peak(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (alpha, a0, a1, a2) = rbj_den(s, c, q);
    let b0 = alpha.div(a0);
    BiquadCoeffs { b0, b1: Fix::ZERO, b2: b0.neg(), a1, a2 }
}

/// RBJ bandpass, constant skirt gain (peak gain = Q). Contract: gain
/// Q at f0.
///
/// ```
/// use swmath::{rbj_bpf_skirt, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_bpf_skirt(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw()), (1 << 30, 0, -(1i64 << 30)));
/// ```
pub fn rbj_bpf_skirt(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (_alpha, a0, a1, a2) = rbj_den(s, c, q);
    let b0 = s.div(Fix::from_i32(2)).div(a0);
    BiquadCoeffs { b0, b1: Fix::ZERO, b2: b0.neg(), a1, a2 }
}

/// RBJ notch. Contract: zero at f0, unity gain elsewhere.
///
/// ```
/// use swmath::{rbj_notch, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_notch(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw()), (1 << 31, 0, 1 << 31));
/// ```
pub fn rbj_notch(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (_alpha, a0, a1, a2) = rbj_den(s, c, q);
    let b0 = Fix::ONE.div(a0);
    BiquadCoeffs { b0, b1: a1, b2: b0, a1, a2 }
}

/// RBJ allpass (constant gain, phase shifted 2*pi at f0). Contract:
/// |H| = 1 at every frequency.
///
/// ```
/// use swmath::{rbj_apf, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_apf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)));
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw()), (0, 0, 1i64 << 32));
/// ```
pub fn rbj_apf(f0: Fix, fs: Fix, q: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let (_alpha, _a0, a1, a2) = rbj_den(s, c, q);
    let b2 = Fix::ONE; // (1 + alpha)/a0 == a0/a0 == 1, exact
    BiquadCoeffs { b0: a2, b1: a1, b2, a1, a2 }
}

/// RBJ peaking EQ: `gain_db` at f0, unity at dc and Nyquist. The
/// 0 dB case makes the numerator EXACTLY the denominator (b0 = 1,
/// b1 = a1, b2 = a2 — the identity filter; anchor below).
///
/// ```
/// use swmath::{rbj_peaking, Fix};
/// let fs = Fix::from_i32(44100);
/// // 0 dB -> numerator == denominator: (b0, b1, b2, a1, a2) = (1, a1, a2)
/// let c = rbj_peaking(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)), Fix::ZERO);
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw(), c.a1.raw(), c.a2.raw()),
///            (1i64 << 32, 0, 0, 0, 0));
/// ```
pub fn rbj_peaking(f0: Fix, fs: Fix, q: Fix, gain_db: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let a = shelf_a(gain_db);
    let alpha = s.div(q.mul(Fix::from_i32(2)));
    let am = alpha.div(a);
    let bm = alpha.mul(a);
    let a0 = Fix::ONE.add(am);
    let b0 = Fix::ONE.add(bm).div(a0);
    let b2 = Fix::ONE.sub(bm).div(a0);
    let a1 = Fix::from_i32(-2).mul(c).div(a0);
    let a2 = Fix::ONE.sub(am).div(a0);
    BiquadCoeffs { b0, b1: a1, b2, a1, a2 }
}

/// RBJ low shelf: `gain_db` below f0, unity above (the cookbook's
/// 2*sqrt(A)*alpha slope term). 0 dB is the exact identity.
///
/// ```
/// use swmath::{rbj_low_shelf, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_low_shelf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)), Fix::ZERO);
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw(), c.a1.raw(), c.a2.raw()),
///            (1i64 << 32, 0, 0, 0, 0));
/// ```
pub fn rbj_low_shelf(f0: Fix, fs: Fix, q: Fix, gain_db: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let a = shelf_a(gain_db);
    let alpha = s.div(q.mul(Fix::from_i32(2)));
    let sq = sqrt(a).mul(alpha).mul(Fix::from_i32(2));
    let (ap1, am1) = (a.add(Fix::ONE), a.sub(Fix::ONE));
    let (am1c, ap1c) = (am1.mul(c), ap1.mul(c));
    let a0 = ap1.add(am1c).add(sq);
    let b0 = a.mul(ap1.sub(am1c).add(sq)).div(a0);
    let b1 = a.mul(am1.sub(ap1c)).mul(Fix::from_i32(2)).div(a0);
    let b2 = a.mul(ap1.sub(am1c).sub(sq)).div(a0);
    let a1 = am1.add(ap1c).mul(Fix::from_i32(-2)).div(a0);
    let a2 = ap1.add(am1c).sub(sq).div(a0);
    BiquadCoeffs { b0, b1, b2, a1, a2 }
}

/// RBJ high shelf: unity below f0, `gain_db` above. 0 dB is the
/// exact identity.
///
/// ```
/// use swmath::{rbj_high_shelf, Fix};
/// let fs = Fix::from_i32(44100);
/// let c = rbj_high_shelf(fs.div(Fix::from_i32(4)), fs, Fix::ONE.div(Fix::from_i32(2)), Fix::ZERO);
/// assert_eq!((c.b0.raw(), c.b1.raw(), c.b2.raw(), c.a1.raw(), c.a2.raw()),
///            (1i64 << 32, 0, 0, 0, 0));
/// ```
pub fn rbj_high_shelf(f0: Fix, fs: Fix, q: Fix, gain_db: Fix) -> BiquadCoeffs {
    let w0 = omega0(f0, fs);
    let (s, c) = (sin(w0), cos(w0));
    let a = shelf_a(gain_db);
    let alpha = s.div(q.mul(Fix::from_i32(2)));
    let sq = sqrt(a).mul(alpha).mul(Fix::from_i32(2));
    let (ap1, am1) = (a.add(Fix::ONE), a.sub(Fix::ONE));
    let (am1c, ap1c) = (am1.mul(c), ap1.mul(c));
    let a0 = ap1.sub(am1c).add(sq);
    let b0 = a.mul(ap1.add(am1c).add(sq)).div(a0);
    let b1 = a.mul(am1.add(ap1c)).mul(Fix::from_i32(-2)).div(a0);
    let b2 = a.mul(ap1.add(am1c).sub(sq)).div(a0);
    let a1 = am1.sub(ap1c).mul(Fix::from_i32(2)).div(a0);
    let a2 = ap1.sub(am1c).sub(sq).div(a0);
    BiquadCoeffs { b0, b1, b2, a1, a2 }
}

#[cfg(test)]
mod filters_tests {
    use super::*;
    extern crate std;

    #[test]
    fn cookbook_dyadic_anchors() {
        // f0 = Fs/4 -> w0 = pi/2: sin = 1, cos = 0; Q = 1/2 -> alpha = 1.
        // Every coefficient is then a dyadic rational — bit-exact.
        let fs = Fix::from_i32(44100);
        let f0 = fs.div(Fix::from_i32(4));
        let q = Fix::ONE.div(Fix::from_i32(2));
        let lpf = rbj_lpf(f0, fs, q);
        assert_eq!((lpf.b0.raw(), lpf.b1.raw(), lpf.b2.raw(), lpf.a1.raw(), lpf.a2.raw()),
                   (1 << 30, 1 << 31, 1 << 30, 0, 0));
        let hpf = rbj_hpf(f0, fs, q);
        assert_eq!((hpf.b0.raw(), hpf.b1.raw(), hpf.b2.raw(), hpf.a1.raw(), hpf.a2.raw()),
                   (1 << 30, -(1i64 << 31), 1 << 30, 0, 0));
        let pk = rbj_bpf_peak(f0, fs, q);
        assert_eq!((pk.b0.raw(), pk.b1.raw(), pk.b2.raw(), pk.a1.raw(), pk.a2.raw()),
                   (1 << 31, 0, -(1i64 << 31), 0, 0));
        let sk = rbj_bpf_skirt(f0, fs, q);
        assert_eq!((sk.b0.raw(), sk.b1.raw(), sk.b2.raw(), sk.a1.raw(), sk.a2.raw()),
                   (1 << 30, 0, -(1i64 << 30), 0, 0));
        let nt = rbj_notch(f0, fs, q);
        assert_eq!((nt.b0.raw(), nt.b1.raw(), nt.b2.raw(), nt.a1.raw(), nt.a2.raw()),
                   (1 << 31, 0, 1 << 31, 0, 0));
        let ap = rbj_apf(f0, fs, q);
        assert_eq!((ap.b0.raw(), ap.b1.raw(), ap.b2.raw(), ap.a1.raw(), ap.a2.raw()),
                   (0, 0, 1i64 << 32, 0, 0));
    }

    #[test]
    fn zero_gain_identities() {
        // 0 dB peaking and shelves are the identity filter
        let fs = Fix::from_i32(44100);
        let f0 = fs.div(Fix::from_i32(4));
        let q = Fix::ONE.div(Fix::from_i32(2));
        let one = 1i64 << 32;
        let pk = rbj_peaking(f0, fs, q, Fix::ZERO);
        assert_eq!((pk.b0.raw(), pk.b1.raw(), pk.b2.raw(), pk.a1.raw(), pk.a2.raw()),
                   (one, 0, 0, 0, 0));
        let ls = rbj_low_shelf(f0, fs, q, Fix::ZERO);
        assert_eq!((ls.b0.raw(), ls.b1.raw(), ls.b2.raw(), ls.a1.raw(), ls.a2.raw()),
                   (one, 0, 0, 0, 0));
        let hs = rbj_high_shelf(f0, fs, q, Fix::ZERO);
        assert_eq!((hs.b0.raw(), hs.b1.raw(), hs.b2.raw(), hs.a1.raw(), hs.a2.raw()),
                   (one, 0, 0, 0, 0));
        // and at arbitrary Q the 0 dB peaking keeps b0 = 1 exact
        // ((1 + alpha*A)/(1 + alpha/A) with A = 1: numerator and
        // denominator identical on the grid) and b1 = a1, b2 = a2
        let pk2 = rbj_peaking(f0, fs, Fix::from_f64(1.7), Fix::ZERO);
        assert_eq!(pk2.b0.raw(), one);
        assert_eq!(pk2.b1.raw(), pk2.a1.raw());
        assert_eq!(pk2.b2.raw(), pk2.a2.raw());
    }

    #[test]
    fn svf_anchors() {
        let fs = Fix::from_i32(48000);
        // Q = 1/2 -> k = 2 exactly
        let s = svf_coeffs(Fix::from_i32(1000), fs, Fix::ONE.div(Fix::from_i32(2)));
        assert_eq!(s.k.raw(), 2i64 << 32);
        // a1 = 1/(1 + g^2 + 2g) = 1/(1+g)^2, in (0, 1)
        assert!(s.a1.raw() > 0 && s.a1.raw() < 1i64 << 32);
        // a2 = 2*g*a1, a3 = g*a2 (exact relation, both positive)
        let two_g_a1 = Fix::from_i32(2).mul(s.g).mul(s.a1);
        assert_eq!(s.a2.raw(), two_g_a1.raw());
        assert!((s.a3.raw() - s.g.mul(s.a2).raw()).abs() <= 2); // a3 = g*a2 up to rounding-path ulps
        // the fast variant shares the template; g is the linear form
        let f = svf_coeffs_fast(Fix::from_i32(480), fs, Fix::ONE);
        let g_want = Fix::from_raw(crate::consts::PI).mul(Fix::from_i32(480)).div(fs);
        assert_eq!(f.g.raw(), g_want.raw());
        assert_eq!(f.k.raw(), 1i64 << 32);
    }

    #[test]
    fn onepole_anchors() {
        let fs = Fix::from_i32(48000);
        // fc = Fs*ln2/(2*pi) -> c = exp(-ln2) = 1/2
        let fc = Fix::from_f64(core::f64::consts::LN_2 * 48000.0 / (2.0 * std::f64::consts::PI));
        let c = onepole_lp(fc, fs);
        assert!((c.raw() - (1i64 << 31)).abs() <= 2);
        // tau form: s in (0, 1) strictly; tau -> 0 saturates s -> 1
        let s = onepole_tau(Fix::from_f64(0.001), fs);
        assert!(s.raw() > 0 && s.raw() < 1i64 << 32);
        let s_big = onepole_tau(Fix::from_f64(100.0), fs);
        assert!(s_big.raw() > 0 && s_big.raw() < s.raw());
    }

    #[test]
    fn extremes_rail_not_panic() {
        let fs = Fix::from_i32(48000);
        // fc -> 0: c -> exp(0) = 1 (frozen), exact
        assert_eq!(onepole_lp(Fix::ZERO, fs).raw(), 1i64 << 32);
        // tau -> huge: s -> 0 rail region; tau -> 0: 1/tau rails via house div
        let _ = onepole_tau(Fix::from_raw(1), fs);
        let _ = onepole_tau(Fix::MAX, fs);
        // q -> 0: k rails; f0 -> fs/2 boundary: g grows, a1 -> 0
        let _ = svf_coeffs(Fix::from_i32(23000), fs, Fix::ZERO);
        let _ = svf_coeffs(Fix::from_i32(23999), fs, Fix::ONE);
        // f0 = 0: w0 = 0, sin = 0, cos = 1: lpf degenerates to (0, 0, 0, -2, 1)
        let lpf0 = rbj_lpf(Fix::ZERO, fs, Fix::ONE);
        assert_eq!((lpf0.b0.raw(), lpf0.b1.raw(), lpf0.b2.raw()),
                   (0, 0, 0));
        // shelves at huge gain rail through powf deterministically
        let _ = rbj_low_shelf(Fix::from_i32(1000), fs, Fix::ONE, Fix::from_i32(120));
        let _ = rbj_peaking(Fix::from_i32(1000), fs, Fix::ZERO, Fix::from_i32(6));
    }

    // ==== filters golden section (generated by codegen/gen_filters.py) -- DO NOT EDIT ====
    #[allow(clippy::type_complexity)] // wide golden rows
    static ONEPOLE_GOLDEN: &[(i64, i64, i64)] = &[
        (62371377983620, 189408057753600, 542489846),
        (45880087215639, 206158430208000, 1060918899),
        (6921937676580, 412316860416000, 3865002781),
        (87336520009809, 189408057753600, 236987421),
        (34948969252763, 206158430208000, 1480364186),
        (196934288027300, 412316860416000, 213614028),
        (52405771701386, 189408057753600, 755028796),
        (471574314743, 206158430208000, 4233679841),
        (46340462441663, 412316860416000, 2119699103),
        (50813120973443, 189408057753600, 795991484),
        (43650828439391, 206158430208000, 1135505089),
        (57375329560260, 412316860416000, 1791613814),
        (44804805910341, 189408057753600, 971557830),
        (44034380453931, 206158430208000, 1122308666),
        (104477514730205, 412316860416000, 874012417),
        (62285728723383, 189408057753600, 544033371),
        (98118775294176, 206158430208000, 215894135),
        (96726611159856, 412316860416000, 983589376),
        (85002114568126, 189408057753600, 256068683),
        (88778950098552, 206158430208000, 286988550),
        (90750654911054, 412316860416000, 1077366044),
        (35462637513046, 189408057753600, 1324521007),
        (50322115734557, 206158430208000, 926587934),
        (50139839041031, 412316860416000, 2000458635),
        (26195021332686, 189408057753600, 1801254134),
        (41164214776057, 206158430208000, 1224904929),
        (156150716339053, 412316860416000, 397685151),
        (29589837927314, 189408057753600, 1609410200),
        (97334911402531, 206158430208000, 221113988),
        (163175932690111, 412316860416000, 357310532),
        (25775790035574, 189408057753600, 1826479268),
        (98262612085265, 206158430208000, 214949774),
        (47352014438400, 189408057753600, 892835982),
        (4123168604160, 206158430208000, 3787780528),
        (61847529062400, 206158430208000, 652129804),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static ONEPOLE_TAU_GOLDEN: &[(i64, i64, i64)] = &[
        (41656987869974, 189408057753600, 10),
        (77452541221654, 206158430208000, 5),
        (163595841919899, 412316860416000, 1),
        (84044054296274, 189408057753600, 5),
        (4027898097593, 206158430208000, 95),
        (73734493631098, 412316860416000, 3),
        (76849789215280, 189408057753600, 5),
        (41995957406024, 206158430208000, 9),
        (186311670130500, 412316860416000, 1),
        (83685805763149, 189408057753600, 5),
        (65072001884768, 206158430208000, 6),
        (42973957885934, 412316860416000, 4),
        (59933221603748, 189408057753600, 7),
        (100581525920542, 206158430208000, 4),
        (139305202556397, 412316860416000, 1),
        (33066808679956, 189408057753600, 13),
        (68661585336897, 206158430208000, 6),
        (145266694607140, 412316860416000, 1),
        (42388789327607, 189408057753600, 10),
        (9890711100497, 206158430208000, 39),
        (170691147779448, 412316860416000, 1),
        (15104171785527, 189408057753600, 28),
        (3964502896488, 206158430208000, 97),
        (140402023604226, 412316860416000, 1),
        (83788176310336, 189408057753600, 5),
        (99490397424745, 206158430208000, 4),
        (86391896283864, 412316860416000, 2),
        (56182362361567, 189408057753600, 7),
        (30961543074206, 206158430208000, 12),
        (9254510800882, 412316860416000, 21),
        (36267497896809, 189408057753600, 12),
        (86648834925415, 206158430208000, 4),
        (47352014438400, 189408057753600, 9),
        (4123168604160, 206158430208000, 93),
        (61847529062400, 206158430208000, 6),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static SVF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (45955818516926, 189408057753600, 102090628901, 4100511496, 180689886, 2200668618, 4202065508, 4011815862, 26),
        (30047589940951, 206158430208000, 110750981123, 2116645685, 166560548, 3403347212, 3354474990, 1653152288, 28),
        (170731125104795, 412316860416000, 101136593164, 15522858815, 182394359, 302124073, 2183871966, 7892943963, 45),
        (32730762373284, 189408057753600, 89562606562, 2591400919, 205964797, 3083306948, 3720673015, 2244896133, 27),
        (51824984396120, 206158430208000, 95393274164, 4332486437, 193375730, 2081939379, 4200252760, 4236944512, 26),
        (2172073637056, 412316860416000, 127251996001, 71087434, 144962316, 4291394359, 142056594, 2351226, 318),
        (33372420551768, 189408057753600, 92743971664, 2654157100, 198899656, 3044987837, 3763416823, 2325675329, 27),
        (15570240197323, 206158430208000, 48686470045, 1038634178, 378888510, 3977510763, 1923729955, 465207659, 37),
        (122050340554946, 412316860416000, 75300194388, 5758361481, 244976049, 1494416134, 4007196195, 5372540144, 26),
        (28037622702449, 189408057753600, 125180393153, 2154977439, 147361289, 3384628203, 3396439095, 1704145601, 28),
        (60625419748264, 206158430208000, 28049384927, 5685759839, 657652356, 1453358083, 3847966446, 5094011565, 26),
        (18867795310722, 412316860416000, 58393350579, 621736236, 315904874, 4163393162, 1205379326, 174489805, 51),
        (87032421717050, 189408057753600, 10478092648, 33571387460, 1760505914, 65772032, 1028207300, 8036928639, 165),
        (90586469668790, 206158430208000, 80479623559, 22287522304, 229210119, 152277243, 1580399674, 8201038695, 79),
        (108617823740737, 412316860416000, 120701180145, 4673674944, 152829857, 1932193513, 4205128368, 4575914491, 26),
        (31166419197678, 189408057753600, 33132015246, 2441701468, 556764928, 3074660165, 3495906591, 1987433120, 27),
        (99328238528234, 206158430208000, 62357894686, 75057377663, 295820508, 13962730, 488015772, 8528396519, 775),
        (179488539914910, 412316860416000, 58183618130, 20844129179, 317043606, 172410184, 1673465658, 8121583229, 71),
        (15776168741025, 189408057753600, 65162070306, 1150234735, 283090209, 3942601089, 2111735157, 565543568, 36),
        (26798766483306, 206158430208000, 3747387945, 1858456159, 4922560553, 2551716590, 2208283828, 955536655, 29),
        (183947415332026, 412316860416000, 49259009141, 25136144844, 374484676, 120099878, 1405760608, 8227164449, 98),
        (9888149183606, 189408057753600, 10690682683, 710795909, 1725497297, 3926374788, 1299591333, 215075957, 47),
        (63458521851301, 206158430208000, 39569653716, 6227439906, 466184117, 1317595142, 3820864747, 5540020206, 26),
        (117256673351237, 412316860416000, 95667014721, 5339814856, 192822407, 1650930569, 4105113251, 5103774537, 26),
        (19799564346047, 189408057753600, 45144505854, 1463473282, 408615483, 3739559512, 2548445683, 868361017, 32),
        (88350822126460, 206158430208000, 33131159090, 18813793005, 556779315, 206926508, 1812853146, 7941071839, 60),
        (194885662317919, 412316860416000, 127048409400, 49881637183, 145194609, 31516449, 732062427, 8502153771, 349),
        (20293092990428, 189408057753600, 87538703983, 1502823883, 210726721, 3768837697, 2637458640, 922855883, 32),
        (70834677356945, 206158430208000, 58348194716, 8025818936, 316149354, 927753367, 3467304885, 6479202119, 28),
        (4554488627550, 412316860416000, 66018113241, 149105150, 279419438, 4280141882, 297180934, 10317007, 160),
        (64096510613350, 189408057753600, 5671842910, 7720586170, 3252336915, 767981595, 2761030606, 4963198378, 27),
        (71257166260277, 206158430208000, 39654617800, 8151541867, 465185270, 893352326, 3391038109, 6435948685, 28),
        (47352014438400, 189408057753600, 2147483648, 4294967296, 8589934592, 1073741824, 2147483648, 2147483648, 26),
        (4123168604160, 206158430208000, 2147483648, 270216438, 8589934592, 3801570609, 478349100, 30095174, 95),
        (61847529062400, 206158430208000, 85899345920, 5911515335, 214748365, 1449412867, 3989891330, 5491614292, 26),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static SVF_FAST_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (9894671188129, 189408057753600, 27058230608, 704875880, 681742437, 4078850912, 1338815143, 219721930),
        (91987601365032, 206158430208000, 7896601187, 6020574431, 2336035927, 1152269877, 3230444416, 4528353702),
        (47992500820281, 412316860416000, 3542682194, 1570550917, 5206999404, 2723437862, 1991772014, 728336014),
        (54501357217520, 189408057753600, 7340661677, 3882563797, 2512953857, 1830690451, 3309814477, 2992005521),
        (74264466477016, 206158430208000, 64626723951, 4860597965, 285435234, 1823032592, 4126237940, 4669647602),
        (59052082474204, 412316860416000, 47784503072, 1932474880, 386040304, 3455638096, 3109655257, 1399156328),
        (55729791972164, 189408057753600, 70556607995, 3970074944, 261446016, 2247849806, 4155622885, 3841271227),
        (23728714390642, 206158430208000, 66513579513, 1553040725, 277338014, 3721484609, 2691343965, 973177790),
        (112192716613553, 412316860416000, 94446956975, 3671498066, 195313271, 2427055725, 4149475322, 3547126106),
        (36399591594297, 189408057753600, 68592492568, 2593031509, 268932406, 3062797600, 3698249666, 2232770881),
        (31044823326587, 206158430208000, 120683517502, 2031878935, 152852224, 3461883701, 3275521365, 1549595702),
        (86478539397919, 412316860416000, 21457086490, 2830003584, 859704046, 2742537905, 3614179838, 2381424861),
        (18059735211423, 189408057753600, 78914953434, 1286538129, 233754736, 3883227341, 2326406555, 696864616),
        (9595708723016, 206158430208000, 31958424179, 628037667, 577210690, 4125674874, 1206565287, 176431716),
        (34048177099329, 412316860416000, 101575425445, 1114223990, 181606368, 3983198343, 2066686354, 536151118),
        (2631447428557, 189408057753600, 57738729050, 187458864, 319486493, 4272954476, 372996178, 16279854),
        (63308045267748, 206158430208000, 83260764265, 4143501874, 221553864, 2168652459, 4184346425, 4036782136),
        (118957798940938, 412316860416000, 116339412790, 3892884867, 158559714, 2315357002, 4197199938, 3804270207),
        (46548654535108, 189408057753600, 104564652242, 3316029731, 176414722, 2638494299, 4074222194, 3145598323),
        (71694204814546, 206158430208000, 22226323085, 4692374732, 829950325, 1786044717, 3902609974, 4263713125),
        (120396286109780, 412316860416000, 5492767611, 3939959250, 3358369656, 1678496530, 3079514918, 2824972217),
        (70816799179899, 189408057753600, 10779570704, 5044842088, 1711268897, 1508238620, 3543135556, 4161745164),
        (35697990656741, 206158430208000, 3578289560, 2336428025, 5155184835, 2203821220, 2397722407, 1304341905),
        (57047789101563, 412316860416000, 124228776309, 1866884533, 148490105, 3567355245, 3101229821, 1348005139),
        (64455222043602, 189408057753600, 52194464328, 4591656509, 353423381, 1925216795, 4116415154, 4400770281),
        (94494020034776, 206158430208000, 2200649406, 6184619149, 8382409312, 729956029, 2102227897, 3027142702),
        (100156306500770, 412316860416000, 49378984573, 3277607466, 373574796, 2604999627, 3975893477, 3034113474),
        (27650849865985, 189408057753600, 59136000647, 1969789270, 311937633, 3453521925, 3167758897, 1452820721),
        (50325793890585, 206158430208000, 110469427815, 3293815508, 166985060, 2654567063, 4071581251, 3122500485),
        (163862269364408, 412316860416000, 36602967342, 5362380226, 503968542, 1587600753, 3964323030, 4949562118),
        (12217042634262, 189408057753600, 37261385427, 870316812, 495063290, 4035035966, 1635290513, 331369421),
        (70719545237157, 206158430208000, 8499145626, 4628583412, 2170423344, 1587213453, 3421003866, 3686733951),
        (47352014438400, 189408057753600, 2147483648, 3373259426, 8589934592, 1347378751, 2116457592, 1662261906),
        (4123168604160, 206158430208000, 2147483648, 269860754, 8589934592, 3802163057, 477793901, 30020676),
        (61847529062400, 206158430208000, 85899345920, 4047911312, 214748365, 2219176032, 4183048271, 3942430115),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_LPF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (18563193330280, 189408057753600, 115198847443, 390255921, 780511842, 390255921, -6937404500, 4203460888),
        (4107716558347, 206158430208000, 573141870, 11450058, 22900116, 11450058, -5806229159, 1557062095),
        (18320281083055, 412316860416000, 42969346234, 82016045, 164032090, 82016045, -8145177260, 4178274143),
        (38431009218161, 189408057753600, 106605408875, 1492447932, 2984895865, 1492447932, -2457756147, 4132580581),
        (72067223009878, 206158430208000, 122634542035, 3357409829, 6714819659, 3357409829, 4959928222, 4174743800),
        (142054102209923, 412316860416000, 87046393152, 3282153524, 6564307048, 3282153524, 4710787901, 4122858898),
        (5411240838337, 189408057753600, 108165277273, 34383748, 68767496, 34383748, -8422057996, 4264625691),
        (18431798382514, 206158430208000, 42204464247, 321312409, 642624817, 321312409, -7078008365, 4068290703),
        (192795527392669, 412316860416000, 105000314059, 4233088280, 8466176559, 4233088280, 8377800377, 4259585446),
        (6536408227719, 189408057753600, 48106116084, 49806711, 99613422, 49806711, -8308996734, 4213256281),
        (60215357580160, 206158430208000, 55512539865, 2611213412, 5222426825, 2611213412, 2164123160, 3985763193),
        (98950773859079, 412316860416000, 78644203788, 1959080387, 3918160773, 1959080387, -525727984, 4067082234),
        (1519682963239, 189408057753600, 12559277999, 2704897, 5409795, 2704897, -8505734690, 4221586984),
        (16788671868864, 206158430208000, 39801072372, 267959692, 535919385, 267959692, -7297001952, 4073873425),
        (137215933756735, 412316860416000, 6298056961, 2480878283, 4961756566, 2480878283, 3294818506, 2333727329),
        (86316884747601, 189408057753600, 12675198123, 4025088867, 8050177734, 4025088867, 7892356654, 3913031517),
        (43603593291045, 206158430208000, 114134368710, 1603824064, 3207648128, 1603824064, -2020534953, 4140863912),
        (54641521657976, 412316860416000, 72441959497, 687358296, 1374716592, 687358296, -5656177555, 4110643443),
        (63587670338198, 189408057753600, 69551841142, 3165077261, 6330154522, 3165077261, 4292172907, 4073168841),
        (25631770604934, 206158430208000, 56994952206, 606517525, 1213035049, 606517525, -5941859995, 4072962797),
        (157330246455470, 412316860416000, 37618986110, 3588662347, 7177324694, 3588662347, 6084468498, 3975213594),
        (57552253760932, 189408057753600, 59551856427, 2766244132, 5532488264, 2766244132, 2757624672, 4012384559),
        (79773023322802, 206158430208000, 97878841411, 3722360123, 7444720245, 3722360123, 6420665232, 4173807962),
        (157963827183794, 412316860416000, 11505213793, 3325413918, 6650827837, 3325413918, 5666751812, 3339936565),
        (45533353672464, 189408057753600, 41942748978, 1919884658, 3839769316, 1919884658, -492733938, 3877305275),
        (51201027184442, 206158430208000, 122275491957, 2088643807, 4177287614, 2088643807, -87108779, 4146716711),
        (149482883882565, 412316860416000, 74399535277, 3466543487, 6933086975, 3466543487, 5460684104, 4110522549),
        (3778577465206, 189408057753600, 75984629482, 16788771, 33577541, 16788771, -8492535866, 4264723652),
        (62497625514316, 206158430208000, 96533684397, 2792731615, 5585463230, 2792731615, 2757808759, 4118150406),
        (54352890148826, 412316860416000, 85446018229, 682814559, 1365629118, 682814559, -5702510184, 4138801124),
        (81060003304481, 189408057753600, 15545562466, 3846371177, 7692742354, 3846371177, 7284914570, 3805602843),
        (60013174131535, 206158430208000, 59731540794, 2605370420, 5210740840, 2605370420, 2120102975, 4006411408),
        (47352014438400, 189408057753600, 2147483648, 1073741824, 2147483648, 1073741824, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 15047587, 30095174, 15047587, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 2745807146, 5491614292, 2745807146, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_HPF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (83897557448241, 189408057753600, 21265335155, 131841940, -263683881, 131841940, 7768632826, 4001033291),
        (86727778074786, 206158430208000, 6344374007, 224820155, -449640310, 224820155, 6494434419, 3098747744),
        (64693161297812, 412316860416000, 23662044919, 3098767179, -6197534358, 3098767179, -4409386983, 3690714438),
        (9557802069363, 189408057753600, 89578967553, 4156860362, -8313720723, 4156860362, -8101233101, 4231241049),
        (91772135593450, 206158430208000, 18833148917, 121573941, -243147882, 121573941, 7785013560, 3976342027),
        (80419201727150, 412316860416000, 23263836510, 2644663585, -5289327171, 2644663585, -2675219628, 3608467417),
        (79333994289202, 189408057753600, 28460970026, 263437550, -526875099, 263437550, 7231087461, 3989870364),
        (58277928431181, 206158430208000, 69898371953, 1659637625, -3319275251, 1659637625, 1700565679, 4044148885),
        (28026157762922, 412316860416000, 1066993127, 2237078856, -4474157711, 2237078856, -4263769782, 389578344),
        (9322402725564, 189408057753600, 6790041402, 3824927872, -7649855744, 3824927872, -7464001275, 3540742917),
        (28191517818335, 206158430208000, 66980453154, 3465723767, -6931447533, 3465723767, -5476587035, 4091340735),
        (177354548069397, 412316860416000, 57248165075, 200376491, -400752982, 200376491, 7653640053, 4160178721),
        (21369153253220, 189408057753600, 67628611934, 3701122473, -7402244947, 3701122473, -6388523709, 4120998889),
        (79194177401048, 206158430208000, 36296078174, 523693425, -1047386849, 523693425, 6169820264, 3969626667),
        (93951190358202, 412316860416000, 124701415960, 2404231821, -4808463643, 2404231821, -1171034616, 4150925374),
        (55388549757539, 189408057753600, 109964297143, 1552487648, -3104975297, 1552487648, 2221150196, 4136133494),
        (18301266649173, 206158430208000, 118574025887, 3931791832, -7863583663, 3931791832, -7218794994, 4213405036),
        (22237144408936, 412316860416000, 112811555984, 4146605463, -8293210926, 4146605463, -8050501801, 4240952756),
        (26420464182723, 189408057753600, 53175294661, 3415637578, -6831275156, 3415637578, -5331175463, 4036407554),
        (22163742402762, 206158430208000, 75521503701, 3756582455, -7513164910, 3756582455, -6586457658, 4144904866),
        (95492356869088, 412316860416000, 98140730379, 2344256451, -4688512902, 2344256451, -969826700, 4112231807),
        (74455317976436, 189408057753600, 19266678643, 436255359, -872510718, 436255359, 6287724782, 3737778922),
        (84858615014501, 206158430208000, 15060790132, 300133571, -600267143, 300133571, 6788808443, 3694375432),
        (37866881632238, 412316860416000, 91776617970, 3897492785, -7794985571, 3897492785, -7108307525, 4186696320),
        (43767782587831, 189408057753600, 56835686690, 2315350016, -4630700031, 2315350016, -982083174, 3984349593),
        (100853729014844, 206158430208000, 7619447325, 4845327, -9690653, 4845327, 8409544625, 4133958635),
        (25787207446250, 412316860416000, 124818888386, 4104242222, -8208484444, 4104242222, -7883256155, 4238745437),
        (9698444291313, 189408057753600, 45483509954, 4123226383, -8246452765, 4123226383, -8029326792, 4168611442),
        (54752739867870, 206158430208000, 104492360140, 1898686530, -3797373060, 1898686530, 823018913, 4122797738),
        (196999406143687, 412316860416000, 119866553901, 20830975, -41661950, 20830975, 8485254312, 4273610916),
        (34605053158043, 189408057753600, 44596660675, 2901327012, -5802654024, 2901327012, -3376709506, 3933631247),
        (78723903400292, 206158430208000, 46185417506, 547735964, -1095471929, 547735964, 6137229173, 4033205734),
        (47352014438400, 189408057753600, 2147483648, 1073741824, -2147483648, 1073741824, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 3801570609, -7603141218, 3801570609, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 1449412867, -2898825734, 1449412867, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_BPF_PEAK_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (77330264236923, 189408057753600, 24314362082, 197229474, 0, -197229474, 6871621758, 3900508349),
        (25258255552188, 206158430208000, 107565784232, 58861308, 0, -58861308, -6083426748, 4177244680),
        (75835557633072, 412316860416000, 127413936678, 65233678, 0, -65233678, -3412000834, 4164499939),
        (45144332877523, 189408057753600, 1131017391, 2810683292, 0, -2810683292, -217208377, -1326399287),
        (19038030561932, 206158430208000, 119769148343, 41807013, 0, -41807013, -7114143270, 4211353269),
        (167175870710137, 412316860416000, 74189994584, 68475209, 0, -68475209, 7004849150, 4158016877),
        (84730838441223, 189408057753600, 2787123270, 859781043, 0, -859781043, 6497795146, 2575405210),
        (64944560290854, 206158430208000, 56273993058, 145322536, 0, -145322536, 3297125844, 4004322224),
        (163699031569699, 412316860416000, 18231733773, 284744933, 0, -284744933, 6399346898, 3725477431),
        (62658115241286, 189408057753600, 6465256299, 966189488, 0, -966189488, 3236958845, 2362588319),
        (20129872025598, 206158430208000, 3444706772, 1134403619, 0, -1134403619, -5168366890, 2026160057),
        (17162479731352, 412316860416000, 39624460419, 59353908, 0, -59353908, -8183157438, 4176259481),
        (80925905557353, 189408057753600, 76445760495, 52593171, 0, -52593171, 7613828161, 4189780954),
        (91841444555125, 206158430208000, 11619192144, 251012233, 0, -251012233, 7618151675, 3792942829),
        (116510117673959, 412316860416000, 55033363706, 158059000, 0, -158059000, 1681603237, 3978849297),
        (58914154670845, 189408057753600, 81462693462, 102490144, 0, -102490144, 3137758659, 4089987007),
        (44619176616593, 206158430208000, 87292887229, 100891545, 0, -100891545, -1756116723, 4093184207),
        (173313826124770, 412316860416000, 94503718160, 46329443, 0, -46329443, 7454982152, 4202308410),
        (38679145892998, 189408057753600, 445837005, 3530570840, 0, -3530570840, -433795377, -2766174383),
        (74471063074519, 206158430208000, 35011925585, 192629071, 0, -192629071, 5278644685, 3909709154),
        (185974488487978, 412316860416000, 123149321094, 22555699, 0, -22555699, 8143812398, 4249855897),
        (15797798748474, 189408057753600, 107308089013, 42583746, 0, -42583746, -7363397774, 4209799805),
        (82285594863970, 206158430208000, 84735726399, 63502831, 0, -63502831, 6819600758, 4167961634),
        (2844023555488, 412316860416000, 54737452273, 7288087, 0, -7288087, -8567306149, 4280391121),
        (48738359400658, 189408057753600, 47966110250, 183863038, 0, -183863038, 377996793, 3927241220),
        (49478286965173, 206158430208000, 64060811338, 139042480, 0, -139042480, -521838683, 4016882336),
        (145894167878977, 412316860416000, 110842432600, 65117557, 0, -65117557, 5136149365, 4164732181),
        (9690640549159, 189408057753600, 59747233510, 48227604, 0, -48227604, -8058388258, 4198512088),
        (53196060751250, 206158430208000, 49372981140, 178804870, 0, -178804870, 415428171, 3937357555),
        (171407626579214, 412316860416000, 119504586757, 38636940, 0, -38636940, 7346684764, 4217693416),
        (50765536124564, 189408057753600, 19290511822, 427753867, 0, -427753867, 873944211, 3439459563),
        (92569009132527, 206158430208000, 77840459749, 36988389, 0, -36988389, 8082779385, 4220990519),
        (47352014438400, 189408057753600, 2147483648, 2147483648, 0, -2147483648, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 478349100, 0, -478349100, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 99747283, 0, -99747283, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_BPF_SKIRT_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (50022230534804, 189408057753600, 78488445545, 2082314614, 0, -2082314614, 739728061, 4067074563),
        (38477172322440, 206158430208000, 77131521724, 1930007913, 0, -1930007913, -3246790317, 4080027394),
        (109368913203953, 412316860416000, 17441021711, 1904237679, 0, -1904237679, 732305813, 3357104974),
        (37768347035261, 189408057753600, 9657261790, 1684136180, 0, -1684136180, -2216853759, 2796963002),
        (67833428006349, 206158430208000, 79541381807, 1844310896, 0, -1844310896, 3997643575, 4095794116),
        (12880881615032, 412316860416000, 105811006107, 417172974, 0, -417172974, -8391767517, 4261100417),
        (57781079275900, 189408057753600, 64723869137, 1959095636, 0, -1959095636, 2824684474, 4034962701),
        (7669037162434, 206158430208000, 112003496971, 495180579, 0, -495180579, -8319418004, 4256990189),
        (115138074789265, 412316860416000, 114144160880, 2072983047, 0, -2072983047, 1541125890, 4138964670),
        (44689015364107, 189408057753600, 121316570317, 2102045614, 0, -2102045614, -744708540, 4146129967),
        (72448035829142, 206158430208000, 1507105316, 804576948, 0, -804576948, 2382371951, -290819302),
        (159753906856499, 412316860416000, 4309613033, 1053953069, 0, -1053953069, 4933207767, 2194224642),
        (22085407790955, 189408057753600, 35861729842, 1380990923, 0, -1380990923, -6139978122, 3964179524),
        (73189968360206, 206158430208000, 70904361741, 1657043525, 0, -1657043525, 5142544400, 4094219484),
        (191866030716193, 412316860416000, 110107773565, 462081311, 0, -462081311, 8351805595, 4258918540),
        (22774681714429, 189408057753600, 110786868074, 1453113230, 0, -1453113230, -6170853910, 4182299181),
        (66679430892488, 206158430208000, 122406533822, 1893159277, 0, -1893159277, 3765287621, 4162113976),
        (121684687326719, 412316860416000, 86607927669, 2013807057, 0, -2013807057, 2347078837, 4095234184),
        (58468521235123, 189408057753600, 81677918670, 1955165636, 0, -1955165636, 3022241153, 4089345689),
        (100708830420008, 206158430208000, 8818293247, 152328792, 0, -152328792, 8419531461, 4146583213),
        (57337316265179, 412316860416000, 112411105708, 1622792104, 0, -1622792104, -5434765451, 4170961061),
        (79313194486863, 189408057753600, 37127852285, 1020549800, 0, -1020549800, 7288480330, 4058851941),
        (18173687478854, 206158430208000, 65514900628, 1110426200, 0, -1110426200, -7181794287, 4149374639),
        (76629206590729, 412316860416000, 100198953290, 1937200060, 0, -1937200060, -3304167873, 4128893487),
        (58992974776085, 189408057753600, 35039613852, 1882469791, 0, -1882469791, 3061469544, 3833481264),
        (49549882734142, 206158430208000, 42641819875, 2040941388, 0, -2040941388, -495672848, 3883832099),
        (112780333872544, 412316860416000, 128440470828, 2089505441, 0, -2089505441, 1244669626, 4155223842),
        (52064891878062, 189408057753600, 49244599312, 2033688266, 0, -2033688266, 1282243734, 3940222828),
        (79059285366262, 206158430208000, 91163961985, 1413145146, 0, -1413145146, 6290109279, 4161813535),
        (56627294635569, 412316860416000, 119378231019, 1609552167, 0, -1609552167, -5510004498, 4179150972),
        (37285468101566, 189408057753600, 125696048399, 1996628945, 0, -1996628945, -2770741709, 4158519792),
        (85950193345584, 206158430208000, 58669738633, 1051663156, 0, -1051663156, 7312282481, 4140991534),
        (47352014438400, 189408057753600, 2147483648, 1073741824, 0, -1073741824, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 239174550, 0, -239174550, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 1994945665, 0, -1994945665, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_NOTCH_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (79049449148655, 189408057753600, 15084491353, 4011544272, 6965357510, 4011544272, 6965357510, 3728121248),
        (54215953539223, 206158430208000, 49370659549, 4116506284, 670807810, 4116506284, 670807810, 3938045271),
        (115166404290306, 412316860416000, 33815081366, 4042579277, 1480826297, 4042579277, 1480826297, 3790191258),
        (56209739269887, 189408057753600, 127975730951, 4227075422, 2448533679, 4227075422, 2448533679, 4159183548),
        (61627328141606, 206158430208000, 11021932880, 3622301630, 2192415349, 3622301630, 2192415349, 2949635964),
        (154056029060366, 412316860416000, 80750703360, 4215027718, 5909608123, 4215027718, 5909608123, 4135088141),
        (14583018473278, 189408057753600, 14759857560, 4022743766, -7122291519, 4022743766, -7122291519, 3750520237),
        (44741038606509, 206158430208000, 26383707945, 3978098636, -1636777912, 3978098636, -1636777912, 3661229975),
        (713049775315, 412316860416000, 19637125545, 4289869809, -8579233121, 4289869809, -8579233121, 4284772322),
        (49023583453165, 189408057753600, 61340139744, 4149904776, 459993056, 4149904776, 459993056, 4004842256),
        (93688160090236, 206158430208000, 106792274805, 4270721378, 8193969998, 4270721378, 8193969998, 4246475460),
        (114404443424451, 412316860416000, 59904876692, 4148461519, 1424802858, 4148461519, 1424802858, 4001955742),
        (91749591293143, 189408057753600, 120004170374, 4287459813, 8533770096, 4287459813, 8533770096, 4279952330),
        (5841886017966, 206158430208000, 19521298468, 4212887568, -8292577662, 4212887568, -8292577662, 4130807841),
        (55205240689848, 412316860416000, 12523758747, 3808169477, -5076485790, 3808169477, -5076485790, 3321371658),
        (90042074049268, 189408057753600, 32954230196, 4252284003, 8403070476, 4252284003, 8403070476, 4209600711),
        (86652673988274, 206158430208000, 20185851425, 4086305661, 7169635035, 4086305661, 7169635035, 3877644026),
        (105194969965037, 412316860416000, 81389794788, 4184612950, 269788956, 4184612950, 269788956, 4074258604),
        (28471969989005, 189408057753600, 3205347499, 2783861966, -3263540249, 2783861966, -3263540249, 1272756636),
        (10067027876689, 206158430208000, 88493317774, 4263717122, -8129199764, 4263717122, -8129199764, 4232466948),
        (99404795655152, 412316860416000, 35868556821, 4052708182, -453613396, 4052708182, -453613396, 3810449068),
        (92665702246502, 189408057753600, 20111506822, 4264202975, 8508917254, 4264202975, 8508917254, 4233438654),
        (69143610596585, 206158430208000, 78870137001, 4196753711, 4290363244, 4196753711, 4290363244, 4098540125),
        (19133470960704, 412316860416000, 110413953307, 4271088303, -8181643858, 4271088303, -8181643858, 4247209309),
        (61724637380353, 189408057753600, 93327582942, 4208920049, 3863116001, 4208920049, 3863116001, 4122872803),
        (40257203576633, 206158430208000, 12025756851, 3676819944, -2479078971, 3676819944, -2479078971, 3058672592),
        (130654500573285, 412316860416000, 63714096536, 4166745114, 3399683338, 4166745114, 3399683338, 4038522933),
        (9061459713743, 189408057753600, 4102692642, 3718645306, -7103809420, 3718645306, -7103809420, 3142323316),
        (8846893129557, 206158430208000, 125594190139, 4275493927, -8242034674, 4275493927, -8242034674, 4256020558),
        (122041264698139, 412316860416000, 1699758398, 1942522053, 1107055565, 1942522053, 1107055565, -409923190),
        (36496400496894, 189408057753600, 99073706600, 4209574823, -2966720299, 4209574823, -2966720299, 4124182350),
        (25484272186163, 206158430208000, 105875578205, 4234761870, -6040746949, 4234761870, -6040746949, 4174556444),
        (47352014438400, 189408057753600, 2147483648, 2147483648, 0, 2147483648, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 3816618196, -7573046043, 3816618196, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 4195220013, 2592788558, 4195220013, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_APF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (32494584810107, 189408057753600, 52822540436, 3997947736, -3923784110, 4294967296, -3923784110, 3997947736),
        (98367824260919, 206158430208000, 69770309853, 4257299093, 8464250578, 4294967296, 8464250578, 4257299093),
        (146117103624091, 412316860416000, 48498517003, 4003741408, 5060779770, 4294967296, 5060779770, 4003741408),
        (59641026355989, 189408057753600, 125799454782, 4162425037, 3353038228, 4294967296, 3353038228, 4162425037),
        (31358894735561, 206158430208000, 98406465551, 4144546520, -4869641409, 4294967296, -4869641409, 4144546520),
        (190420091449273, 412316860416000, 24098804758, 4116908488, 8171109604, 4294967296, 8171109604, 4116908488),
        (45666270591993, 189408057753600, 6025311765, 2040478353, -354098264, 4294967296, -354098264, 2040478353),
        (68357392123682, 206158430208000, 57214053179, 4022884628, 4079181016, 4294967296, 4079181016, 4022884628),
        (99063955368487, 412316860416000, 82451169992, 4077314918, -511959080, 4294967296, -511959080, 4077314918),
        (38345542603611, 189408057753600, 14002477970, 3196883648, -2205183957, 4294967296, -2205183957, 3196883648),
        (13104570418495, 206158430208000, 64028313805, 4184377889, -7811993622, 4294967296, -7811993622, 4184377889),
        (2056241769333, 412316860416000, 11280645776, 4244039470, -8534815089, 4294967296, -8534815089, 4244039470),
        (44015353341053, 189408057753600, 98067090515, 4111997259, -928636139, 4294967296, -928636139, 4111997259),
        (52278343513656, 206158430208000, 54351671024, 3968550971, 186035707, 4294967296, 186035707, 3968550971),
        (96972508836329, 412316860416000, 8148041298, 2509383777, -632288837, 4294967296, -632288837, 2509383777),
        (57529217939900, 189408057753600, 101106143838, 4126199457, 2789334462, 4294967296, 2789334462, 4126199457),
        (59321727907293, 206158430208000, 28499887682, 3708764900, 1880571277, 4294967296, 1880571277, 3708764900),
        (107626658184065, 412316860416000, 54785671776, 3971708623, 572399590, 4294967296, 572399590, 3971708623),
        (52140431506894, 189408057753600, 47134582699, 3925167274, 1300242760, 4294967296, 1300242760, 3925167274),
        (32529382547758, 206158430208000, 110306093561, 4157270462, -4627668181, 4294967296, -4627668181, 4157270462),
        (104272014542151, 412316860416000, 112440392975, 4134010008, 153202965, 4294967296, 153202965, 4134010008),
        (40447657899333, 189408057753600, 99706577332, 4118490136, -1910185099, 4294967296, -1910185099, 4118490136),
        (18854930096632, 206158430208000, 60869692327, 4133344744, -7074576687, 4294967296, -7074576687, 4133344744),
        (77266343442174, 412316860416000, 41764691906, 3905512531, -3143159386, 4294967296, -3143159386, 3905512531),
        (31338590622178, 189408057753600, 27116321591, 3745921333, -4073323665, 4294967296, -4073323665, 3745921333),
        (84440965457827, 206158430208000, 43856474264, 4074489579, 7055063260, 4294967296, 7055063260, 4074489579),
        (19759885658949, 412316860416000, 83041085152, 4229585216, -8141000702, 4294967296, -8141000702, 4229585216),
        (37136210615793, 189408057753600, 119596450522, 4151920613, -2808057255, 4294967296, -2808057255, 4151920613),
        (86477080891606, 206158430208000, 70479412572, 4169958429, 7404225237, 4294967296, 7404225237, 4169958429),
        (91696627910370, 412316860416000, 114418757351, 4139047714, -1455607110, 4294967296, -1455607110, 4139047714),
        (73499128337137, 189408057753600, 120638090961, 4197186039, 6476382860, 4294967296, 6476382860, 4197186039),
        (43954429521159, 206158430208000, 13388628435, 3134941975, -1702365566, 4294967296, -1702365566, 3134941975),
        (47352014438400, 189408057753600, 2147483648, 0, 0, 4294967296, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 3338269096, -7573046043, 4294967296, -7573046043, 3338269096),
        (61847529062400, 206158430208000, 85899345920, 4095472729, 2592788558, 4294967296, 2592788558, 4095472729),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_PEAKING_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (84591831760509, 189408057753600, 64253160300, -34020596980, 4251125704, 7972757747, 4192244522, 7972757747, 4148402930),
        (86082073120578, 206158430208000, 95204438814, 55163239392, 4372132483, 7423319878, 4172238910, 7423319878, 4249404098),
        (126485128753433, 412316860416000, 94721370723, 90771764757, 4574194548, 2980518787, 3962017764, 2980518787, 4241245016),
        (20395800612828, 189408057753600, 48985584705, -56688418847, 4108993368, -6326462644, 4004813619, -6326462644, 3818839691),
        (41528537725784, 206158430208000, 114959927423, -61915580476, 4158448951, -2479131837, 4094320556, -2479131837, 3957802211),
        (138601349022073, 412316860416000, 62121967177, 40637886014, 4438075222, 4351283686, 4006738852, 4351283686, 4149846778),
        (70224908210755, 189408057753600, 2986890957, -15976292552, 3707585808, 3589820689, 1510027318, 3589820689, 922645831),
        (12021117100601, 206158430208000, 126712647059, -80008634586, 4228864978, -7880042074, 4211329616, -7880042074, 4145227298),
        (155915159091036, 412316860416000, 103087898068, 90370502580, 4483869566, 6166284341, 4069289648, 6166284341, 4258191918),
        (11478377513746, 189408057753600, 15211954751, -10271410075, 4236264727, -7521845496, 3865863166, -7521845496, 3807160597),
        (57593552682768, 206158430208000, 124694224244, 42883868661, 4382397932, 1561066845, 4126458669, 1561066845, 4213889305),
        (89243543899639, 412316860416000, 65174624917, 72816415873, 4606265432, -1776131757, 3880624048, -1776131757, 4191922184),
        (62814861057747, 189408057753600, 28912211667, -70671244, 4294472772, 3959013210, 3772873360, 3959013210, 3772378837),
        (17064441549328, 206158430208000, 39543094852, -44407969597, 4155518809, -7106381376, 4033641426, -7106381376, 3894192939),
        (23918698469284, 412316860416000, 39252864321, 99203612530, 4587876351, -7984423770, 3957962231, -7984423770, 4250871286),
        (21809209236280, 189408057753600, 2291153470, -90748776639, 1643450660, -2080956832, 1132964045, -2080956832, -1518552591),
        (79045884018558, 206158430208000, 51890351445, -78186726806, 4019433054, 5919624043, 3942169251, 5919624043, 3666635009),
        (35379827736094, 412316860416000, 42007977395, -38682475169, 4177934695, -7060243104, 4049361467, -7060243104, 3932328865),
        (79233120398672, 189408057753600, 79761760184, 28601432567, 4339171193, 7416487111, 4174060856, 7416487111, 4218264752),
        (14284247718481, 206158430208000, 52949886368, -62947679854, 4161099488, -7490824699, 4100321568, -7490824699, 3966453760),
        (79466123792037, 412316860416000, 87645262543, 55909498685, 4455053831, -2992239008, 4042766257, -2992239008, 4202852792),
        (33232365114426, 189408057753600, 117669781301, -49461367386, 4198346316, -3759123714, 4128466733, -3759123714, 4031845753),
        (75561987199317, 206158430208000, 111456892818, 18251616878, 4325042661, 5678345346, 4169578842, 5678345346, 4199654207),
        (95106158491098, 412316860416000, 111520340689, 69144251553, 4468549709, -1033286507, 4056878012, -1033286507, 4230460425),
        (18019738425082, 189408057753600, 30564317829, -23188468127, 4193185452, -6736908045, 3956996994, -6736908045, 3855215150),
        (34132777939949, 206158430208000, 114023895627, -101294471153, 4056759830, -4088180250, 4022992019, -4088180250, 3784784553),
        (6612472715334, 412316860416000, 89401427847, -38564640655, 4283799948, -8511873903, 4271471145, -8511873903, 4260303796),
        (65717415115059, 189408057753600, 41105780742, -32953415107, 4137573720, 4608396517, 3915729764, 4608396517, 3758336189),
        (97675413650605, 206158430208000, 29373690883, -22859296225, 4263439660, 8337931075, 4188863356, 8337931075, 4157335720),
        (14620157577906, 412316860416000, 45315687078, 75957551396, 4402783725, -8346053293, 4154776434, -8346053293, 4262592863),
        (68287259718301, 189408057753600, 117477834510, 29318879625, 4343151898, 5445798175, 4166098800, 5445798175, 4214283402),
        (44444239135477, 206158430208000, 42645153938, -34144328065, 4109240211, -1710191270, 3861178104, -1710191270, 3675451019),
        (47352014438400, 189408057753600, 2147483648, 0, 4294967296, 0, 0, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 25769803776, 4643339761, -7827658986, 3246533231, -7827658986, 3594905695),
        (61847529062400, 206158430208000, 85899345920, -51539607552, 4149304250, 2534212281, 4051578961, 2534212281, 3905915915),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_LOWSHELF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (17478592299090, 189408057753600, 72952691425, -38443310767, 3910209450, -6941482907, 3810696944, -6239044040, 4128377965),
        (44445219041761, 206158430208000, 34772615223, 51666820552, 7497051463, 1803059637, 6631628333, -4168685692, 3861967172),
        (89229380835155, 412316860416000, 76846698863, 13415429486, 4956368960, -1177908735, 4688850474, -2456687502, 4071473372),
        (9502992759815, 189408057753600, 116783630679, 92716071105, 4668917708, -7757175246, 4576420278, -8439274941, 4268270994),
        (62954624082652, 206158430208000, 83177529291, -39334433144, 2134370307, 379917189, 2027370811, 4626835516, 4113692149),
        (89850164441107, 412316860416000, 17547147152, 21751685598, 5458366061, -555906032, 4269749393, -2582122425, 3406931766),
        (66305208822724, 189408057753600, 53119119878, -95391043783, 611703769, 41761581, 564194884, 7285179938, 4124349714),
        (60908903624877, 206158430208000, 37889800228, 54195395854, 10707145035, 11735854432, 9756979174, -597893575, 3835408905),
        (25158399217929, 412316860416000, 21048713380, 51792734747, 4642232329, -7587116523, 4182437400, -8051514527, 4065304429),
        (79199472918946, 189408057753600, 26899976938, -41415243483, 1553096029, 2323258081, 1406699002, 7698362104, 4039931759),
        (55231559153586, 206158430208000, 51152455866, -50479168082, 2034872527, -867071495, 1874822944, 3498333373, 3980133044),
        (181150832476952, 412316860416000, 85249558787, -71509602123, 688868769, 1118070293, 669439045, 8299032160, 4244302384),
        (74330318609288, 189408057753600, 74093841219, -14246597063, 3065939411, 4450446359, 2948676524, 6883830934, 4153033215),
        (60660706644212, 206158430208000, 115508000246, 98256797929, 21960501926, 31891800524, 21413940681, -3039164107, 4148510680),
        (176701140416906, 412316860416000, 101650774220, 99681254879, 52013336790, 100723189734, 51508267781, 5658740737, 4162188278),
        (30636731450226, 189408057753600, 84239413029, -86193360656, 2350001370, -3808069778, 2282742752, -64409520, 4081437085),
        (58012533827880, 206158430208000, 31649894365, 8129624837, 4886178175, 2272077999, 4283412468, 1151881880, 3754427228),
        (32413958446534, 412316860416000, 103951601405, 84312159007, 5084346228, -6721798852, 4930966252, -8196722593, 4245421443),
        (2059793909499, 189408057753600, 40670298607, -101567692144, 4254384628, -8488168964, 4238868981, -8452018120, 4234437157),
        (100165871784517, 206158430208000, 98111926423, 36427355151, 11369685443, 22649887894, 11335136180, 8513797553, 4273763985),
        (117526506118657, 412316860416000, 48113052113, 65595826933, 12313301625, 13767539827, 11448856181, -1763538902, 3936111781),
        (17737043829498, 189408057753600, 74025551531, -60954811712, 3661603817, -6677400170, 3580286168, -5513427895, 4110894964),
        (63666885075479, 206158430208000, 85580686904, 13974255938, 5532774021, 4759262730, 5288895608, 2325303791, 4092743395),
        (144764657696864, 412316860416000, 9181777400, 1815080944, 4454517413, 4512612817, 3051624343, 4227229241, 2925790885),
        (91437952017907, 189408057753600, 8509530371, 31882282355, 9955535130, 19406700169, 9525748410, 8235018569, 4014634645),
        (52190786942974, 206158430208000, 58853147419, 33511362826, 6787316316, 3142082115, 6322882443, -1674571053, 3998578295),
        (191578880597003, 412316860416000, 39552682066, 68228840930, 25789558192, 50680629548, 25399005870, 7925492597, 4138459816),
        (89507948245398, 189408057753600, 104737893544, 86021420562, 42019324642, 83477690173, 41852753293, 8142958457, 4242378923),
        (77671592416717, 206158430208000, 104329626512, -277072116, 4267863573, 6007581948, 4146591144, 6061338206, 4173243679),
        (18157764376412, 412316860416000, 33742392635, -80916300926, 4014758349, -7844631382, 3933385497, -7443539701, 4054268232),
        (69859438860167, 189408057753600, 10266053613, 42842668632, 10650073894, 15269809390, 8301904019, 3585397984, 2972599211),
        (62300606335433, 206158430208000, 47907298190, -42811949764, 2034667992, 183356607, 1860267887, 4568795143, 3985407118),
        (47352014438400, 189408057753600, 2147483648, 0, 4294967296, 0, 0, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 25769803776, 4474971943, -7704612394, 3316280689, -7726221022, 3474676707),
        (61847529062400, 206158430208000, 85899345920, -51539607552, 1759683023, -89010458, 1673872972, 4896154577, 4123753734),
    ];

    #[allow(clippy::type_complexity)] // wide golden rows
    static RBJ_HIGHSHELF_GOLDEN: &[(i64, i64, i64, i64, i64, i64, i64, i64, i64)] = &[
        (13730783178295, 189408057753600, 15862530980, 22771632462, 7545360454, -13254583636, 6801881760, -6949352194, 3747043475),
        (24842753967739, 206158430208000, 87887040350, -36527110785, 1861090341, -2152307262, 1789055380, -6974563329, 4177434492),
        (111013566775837, 412316860416000, 17498757381, -59565134927, 2098800724, 1811174329, 1690349872, -2082093178, 3387450808),
        (35301390136458, 189408057753600, 88874191950, -18443412156, 3054244089, -1669210922, 2915743524, -4111818053, 4117627447),
        (51153041716247, 206158430208000, 48417385803, -18157607897, 3358008983, 704089612, 3074422035, -1091689877, 3933243211),
        (109168233566645, 412316860416000, 89483485604, -4038009621, 4088669823, 953733419, 3898363199, 551721802, 4094077343),
        (12183444866780, 189408057753600, 20178478353, 82067462575, 33514840558, -63604066399, 31891873056, -6247013064, 3754692982),
        (44512242540085, 206158430208000, 99851208998, 47358287859, 9210529193, -8820619159, 8871061240, 850980638, 4115023339),
        (109491411219903, 412316860416000, 9476382206, -7992319887, 3891698843, 955611869, 2467074970, 310153339, 2709265047),
        (34763719552760, 189408057753600, 92950242985, -38343640537, 2102223359, -705471930, 2008656298, -5028099637, 4138540068),
        (57410599424437, 206158430208000, 72824009545, -38104008557, 2810422410, 2242513431, 2663181251, -628446209, 4049596005),
        (117864922466615, 412316860416000, 31568664871, 75344020082, 9678990557, -4918903819, 8489240884, 5092799786, 3861560540),
        (89121820073032, 189408057753600, 47166404846, 95301637336, 4465901833, 8267496373, 4329283289, 8510834285, 4256879915),
        (16923756967779, 206158430208000, 36385918702, -57355140452, 1047854649, -1489545175, 967714459, -7891047987, 4122104624),
        (92095661482604, 412316860416000, 109652644432, 15688438767, 5484687411, -2871227998, 5281474804, -530323766, 4130290687),
        (21308723626332, 189408057753600, 25168192658, 56526629930, 15650532873, -26473640990, 14431601458, -4410027115, 3723553161),
        (89947228177096, 206158430208000, 29665485664, 52013740565, 4637375557, 7568430672, 4294078200, 8080916189, 4124000945),
        (169289797672014, 412316860416000, 38057125696, -56261545714, 3723399568, 6740539365, 3566708659, 5773778075, 3961902221),
        (30857019674475, 189408057753600, 125221717614, -88642351237, 746348578, 25383224, 721184949, -7014463548, 4212413004),
        (64012197707468, 206158430208000, 112173489138, 95176513118, 10125380686, -4835399658, 9756190403, 6559334791, 4191869343),
        (87120477222907, 412316860416000, 64204716064, 54464100414, 10497932138, -11121440330, 9925003804, 987668080, 4018860236),
        (47362645238924, 189408057753600, 114795360565, -25327668310, 3059031807, 1012001936, 2948259163, -1415095647, 4139421257),
        (51341401139419, 206158430208000, 108408710332, 32732315802, 6677260887, -2903969317, 6424187998, 1770744343, 4131767929),
        (102545410093193, 412316860416000, 83272392011, -8942458559, 3806235086, 384025945, 3615105053, -569101443, 4079500232),
        (80314858635339, 189408057753600, 50534277517, -34506888940, 4040441071, 7383281471, 3914595562, 6948228955, 4095121852),
        (84922882016004, 206158430208000, 36042678988, -64171861307, 3650478217, 6677074687, 3498317765, 5595545599, 3935357774),
        (60710024470294, 412316860416000, 82937192996, -28746255102, 2332092082, -2118540197, 2227547316, -5995151793, 4141283697),
        (25738304709977, 189408057753600, 73950449528, -87161994044, 659079837, -257422519, 622618396, -7448389826, 4177698245),
        (51824429039945, 206158430208000, 22191980218, -18548411413, 3356175124, 809723434, 2768684198, -902053294, 3541668754),
        (179895226076929, 412316860416000, 23867395050, -69066739486, 3842035412, 7273149513, 3672163083, 6626104032, 3866276680),
        (5691968391002, 189408057753600, 38162850862, -31830156697, 1852302902, -3557910230, 1804718336, -8417921155, 4222064866),
        (18096970177820, 206158430208000, 61460654811, 83151541323, 32379120587, -60771722268, 31672171033, -5078421449, 4063023504),
        (47352014438400, 189408057753600, 2147483648, 0, 4294967296, 0, 0, 0, 0),
        (4123168604160, 206158430208000, 2147483648, 25769803776, 8224876883, -14795739362, 6654017634, -7394696254, 3182884113),
        (61847529062400, 206158430208000, 85899345920, -51539607552, 2633208682, 3001791597, 2528239073, -217253335, 4085525391),
    ];

    #[test]
    fn golden_onepole_lp() {
        for &(i0, i1, w0) in ONEPOLE_GOLDEN {
            let v = onepole_lp(Fix::from_raw(i0), Fix::from_raw(i1));
            assert!((v.raw() - w0).abs() <= 8, "onepole_lp {i0}: got {}", v.raw());
        }
    }

    #[test]
    fn golden_onepole_tau() {
        for &(i0, i1, w0) in ONEPOLE_TAU_GOLDEN {
            let v = onepole_tau(Fix::from_raw(i0), Fix::from_raw(i1));
            assert!((v.raw() - w0).abs() <= 8, "onepole_tau {i0}: got {}", v.raw());
        }
    }

    #[test]
    fn golden_svf() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4, w5) in SVF_GOLDEN {
            let v = svf_coeffs(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.g.raw() - w0).abs() <= w5, "svf_coeffs {i0}: g got {}", v.g.raw());
            assert!((v.k.raw() - w1).abs() <= w5, "svf_coeffs {i0}: k got {}", v.k.raw());
            assert!((v.a1.raw() - w2).abs() <= w5, "svf_coeffs {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w3).abs() <= w5, "svf_coeffs {i0}: a2 got {}", v.a2.raw());
            assert!((v.a3.raw() - w4).abs() <= w5, "svf_coeffs {i0}: a3 got {}", v.a3.raw());
        }
    }

    #[test]
    fn golden_svf_fast() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in SVF_FAST_GOLDEN {
            let v = svf_coeffs_fast(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.g.raw() - w0).abs() <= 26, "svf_coeffs_fast {i0}: g got {}", v.g.raw());
            assert!((v.k.raw() - w1).abs() <= 26, "svf_coeffs_fast {i0}: k got {}", v.k.raw());
            assert!((v.a1.raw() - w2).abs() <= 26, "svf_coeffs_fast {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w3).abs() <= 26, "svf_coeffs_fast {i0}: a2 got {}", v.a2.raw());
            assert!((v.a3.raw() - w4).abs() <= 26, "svf_coeffs_fast {i0}: a3 got {}", v.a3.raw());
        }
    }

    #[test]
    fn golden_lpf() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_LPF_GOLDEN {
            let v = rbj_lpf(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_lpf {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_lpf {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_lpf {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_lpf {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_lpf {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_hpf() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_HPF_GOLDEN {
            let v = rbj_hpf(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_hpf {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_hpf {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_hpf {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_hpf {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_hpf {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_bpf_peak() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_BPF_PEAK_GOLDEN {
            let v = rbj_bpf_peak(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_bpf_peak {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_bpf_peak {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_bpf_peak {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_bpf_peak {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_bpf_peak {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_bpf_skirt() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_BPF_SKIRT_GOLDEN {
            let v = rbj_bpf_skirt(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_bpf_skirt {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_bpf_skirt {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_bpf_skirt {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_bpf_skirt {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_bpf_skirt {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_notch() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_NOTCH_GOLDEN {
            let v = rbj_notch(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_notch {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_notch {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_notch {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_notch {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_notch {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_apf() {
        for &(i0, i1, i2, w0, w1, w2, w3, w4) in RBJ_APF_GOLDEN {
            let v = rbj_apf(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2));
            assert!((v.b0.raw() - w0).abs() <= 26, "rbj_apf {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 26, "rbj_apf {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 26, "rbj_apf {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 26, "rbj_apf {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 26, "rbj_apf {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_peaking() {
        for &(i0, i1, i2, i3, w0, w1, w2, w3, w4) in RBJ_PEAKING_GOLDEN {
            let v = rbj_peaking(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2), Fix::from_raw(i3));
            assert!((v.b0.raw() - w0).abs() <= 32, "rbj_peaking {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 32, "rbj_peaking {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 32, "rbj_peaking {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 32, "rbj_peaking {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 32, "rbj_peaking {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_lowshelf() {
        for &(i0, i1, i2, i3, w0, w1, w2, w3, w4) in RBJ_LOWSHELF_GOLDEN {
            let v = rbj_low_shelf(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2), Fix::from_raw(i3));
            assert!((v.b0.raw() - w0).abs() <= 52, "rbj_low_shelf {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 52, "rbj_low_shelf {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 52, "rbj_low_shelf {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 52, "rbj_low_shelf {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 52, "rbj_low_shelf {i0}: a2 got {}", v.a2.raw());
        }
    }

    #[test]
    fn golden_highshelf() {
        for &(i0, i1, i2, i3, w0, w1, w2, w3, w4) in RBJ_HIGHSHELF_GOLDEN {
            let v = rbj_high_shelf(Fix::from_raw(i0), Fix::from_raw(i1), Fix::from_raw(i2), Fix::from_raw(i3));
            assert!((v.b0.raw() - w0).abs() <= 52, "rbj_high_shelf {i0}: b0 got {}", v.b0.raw());
            assert!((v.b1.raw() - w1).abs() <= 52, "rbj_high_shelf {i0}: b1 got {}", v.b1.raw());
            assert!((v.b2.raw() - w2).abs() <= 52, "rbj_high_shelf {i0}: b2 got {}", v.b2.raw());
            assert!((v.a1.raw() - w3).abs() <= 52, "rbj_high_shelf {i0}: a1 got {}", v.a1.raw());
            assert!((v.a2.raw() - w4).abs() <= 52, "rbj_high_shelf {i0}: a2 got {}", v.a2.raw());
        }
    }
// ==== filters golden section end ====
}
