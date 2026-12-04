//! Debug repro for the quat.rs:170 debug-overflow panic: replays the
//! determinism example's quat section draws (same LCG, same seed, same
//! op order) and reports the first draw whose norm path produces a
//! suspicious root, plus the exact failing op under overflow checks.

use swmath::{Fix, Quat, nlerp, slerp};

/// The same 64-bit LCG the test suites use.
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
    fn raw(&mut self) -> i64 {
        (self.next_u64() >> 1) as i64
    }
    fn signed_raw(&mut self) -> i64 {
        let m = self.raw();
        if self.next_u64() & 1 == 0 {
            m
        } else {
            -m
        }
    }
}

fn draw(g: &mut Lcg) -> Quat {
    Quat::from_raws(g.signed_raw(), g.signed_raw(), g.signed_raw(), g.signed_raw())
}

fn main() {
    let n = 4096;
    let mut g = Lcg::new(0x71);
    for k in 0..n {
        let a = draw(&mut g);
        let b = draw(&mut g);
        let t = Fix::from_raw(g.signed_raw());
        // mirror the main() op order exactly, with a marker per op
        macro_rules! mark {
            ($name:expr, $e:expr) => {{
                print!("{} ... ", $name);
                use std::io::Write as _;
                std::io::stdout().flush().unwrap();
                let r = $e;
                println!("ok");
                r
            }};
        }
        let _ = mark!("mul", a.mul(b));
        let _ = mark!("add", a.add(b));
        let _ = mark!("sub", a.sub(b));
        let _ = mark!("conj", a.conjugate());
        let _ = mark!("inverse", a.inverse());
        let _ = mark!("scale", a.scale(t));
        let _ = mark!("norm_squared", a.norm_squared());
        let _ = mark!("norm", a.norm());
        let _ = mark!("normalize", a.normalize());
        let _ = mark!("exp", a.exp());
        let _ = mark!("dot", a.dot(b));
        let _ = mark!("slerp", slerp(a, b, t));
        let _ = mark!("nlerp", nlerp(a, b, t));
        let rx = Fix::from_raw(g.signed_raw());
        let ry = Fix::from_raw(g.signed_raw());
        let rz = Fix::from_raw(g.signed_raw());
        let _ = mark!("rotate", a.rotate(rx, ry, rz));
        let _ = mark!("axis_angle", Quat::from_axis_angle(rx, ry, rz, t));
        if k % 512 == 0 {
            println!("draw {k} ok");
        }
    }
    println!("quat sweep completed without panic");
}
