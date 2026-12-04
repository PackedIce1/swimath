//! The M20 differential-audit harness: prints the raw Q31.32 outputs of
//! the five new window generators over the audit grid. The companion
//! Python model (`scripts/model_m20.py`) mirrors the pipeline op-for-op;
//! the audit script (`scripts/audit_m20_rust.py`) compares the two
//! value-by-value.

use swmath::{cauchy, dpss, kbd, planck_taper, taylor, Fix};

fn dump(name: &str, len: usize, params: &str, w: &[Fix]) {
    std::print!("{} {} {} [", name, len, params);
    for (i, v) in w.iter().enumerate() {
        if i > 0 {
            std::print!(",");
        }
        std::print!("{}", v.raw());
    }
    std::println!("]");
}

fn main() {
    let mut w = [Fix::ZERO; 2048];
    // cauchy: lengths x alphas
    for len in [2usize, 3, 5, 8, 9, 16, 33, 64, 256, 1024] {
        for alpha in [0.0f64, 0.5, 1.0, 3.0, 5.0, 12.0] {
            cauchy(&mut w[..len], Fix::from_f64(alpha));
            dump("cauchy", len, &format!("{:?}", alpha), &w[..len]);
        }
    }
    // planck-taper: lengths x eps
    for len in [2usize, 3, 5, 8, 9, 16, 33, 64, 256, 1024] {
        for eps in [0.05f64, 0.1, 0.25, 0.5, 1.0] {
            planck_taper(&mut w[..len], Fix::from_f64(eps));
            dump("planck", len, &format!("{:?}", eps), &w[..len]);
        }
    }
    // taylor: lengths x (nbar, sll)
    for len in [2usize, 3, 5, 8, 9, 16, 17, 33, 64, 256, 1024] {
        for (nbar, sll) in [(4usize, 30.0f64), (5, 35.0), (4, 40.0), (6, 60.0), (10, 90.0), (2, 20.0)] {
            taylor(&mut w[..len], nbar, Fix::from_f64(sll));
            dump("taylor", len, &format!("{} {}", nbar, sll), &w[..len]);
        }
    }
    // kbd: the even lengths x the AAC alphas (beta = alpha*pi), beta = 0
    for len in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 33] {
        for beta in [0.0f64, 4.0 * core::f64::consts::PI, 6.0 * core::f64::consts::PI, 12.0] {
            kbd(&mut w[..len], Fix::from_f64(beta));
            dump("kbd", len, &format!("{:?}", beta), &w[..len]);
        }
    }
    // dpss: lengths x NW (the full audit including the corners)
    for len in [2usize, 3, 5, 8, 9, 16, 17, 33, 51, 64, 100, 128, 256, 333, 512, 1000, 1024] {
        for nw in [0.25f64, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, len as f64 / 8.0, len as f64 / 6.0, len as f64 / 4.5] {
            if nw <= 0.0 || nw >= len as f64 / 2.0 {
                continue;
            }
            dpss(&mut w[..len], Fix::from_f64(nw));
            dump("dpss", len, &format!("{:?}", nw), &w[..len]);
        }
    }
}
