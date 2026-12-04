use swmath::{cos, sin, Fix};
fn main() {
    // twiddle angles: -2*pi*j/m raw values for (j,m) = (1,8),(2,8),(3,8),(1,4)
    let cases = [
        ("j=1,m=8", 3373258089785233u64),
        ("j=2,m=8", 6746516179570466),
        ("j=3,m=8", 10119774269355699),
        ("j=1,m=4", 6746516179570466),
        ("j=1,m=2", 13493032359140933),
    ];
    for (name, mag) in cases {
        let ang = Fix::from_raw(-(mag as i64));
        let v = ang.raw() as f64 / 4294967296.0;
        let (c, s) = (cos(ang), sin(ang));
        println!(
            "{name}: angle {v:+.9} rad  cos {:12.9} (want {:.9})  sin {:12.9} (want {:.9})",
            c.raw() as f64 / 4294967296.0,
            v.cos(),
            s.raw() as f64 / 4294967296.0,
            v.sin()
        );
    }
}
