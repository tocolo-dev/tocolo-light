//! Changes in accuracy and time from reallocating the bits of one address.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::fs;
use std::path::Path;
use tocolo::{Counter, Options};
use tocolo_light::v2::{Estimator as Base, boundary::Boundary};

type Narrow<'a, const VIEW: u8> = Boundary<'a, 0, 1, { 1 << 24 }, 1, VIEW>;
type Wide<'a, const VIEW: u8> = Boundary<'a, 0, 1, { 1 << 26 }, 1, VIEW>;

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let original = read("quick-direct");
    let direct = Narrow::<0>::new(base, &original);
    let a = read("view-low22");
    let b = read("view-low33");
    let c = read("view-high22");
    let d = read("view-low02");
    let e = read("view-high02");
    let low22 = Narrow::<1>::new(base, &a);
    let low33 = Narrow::<2>::new(base, &b);
    let high22 = Narrow::<3>::new(base, &c);
    let low02 = Wide::<4>::new(base, &d);
    let high02 = Wide::<5>::new(base, &e);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    assert!(matches!(kind, "light" | "exact"));
    let reference = (kind == "exact").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
        let c = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        c
    });
    let ops: &[Operation] = &[
        ("direct4", &|s| direct.tokens::<2, true, 32>(s, 4096)),
        ("low22", &|s| low22.tokens::<2, true, 32>(s, 4096)),
        ("low33", &|s| low33.tokens::<2, true, 32>(s, 4096)),
        ("high22", &|s| high22.tokens::<2, true, 32>(s, 4096)),
        ("low02", &|s| low02.tokens::<2, true, 32>(s, 4096)),
        ("high02", &|s| high02.tokens::<2, true, 32>(s, 4096)),
        ("next_fast", &fast),
        ("next_balanced", &balanced),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            let mut stream = candidate.session();
            let count = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, count);
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            if s.len() <= 2048 {
                assert_eq!(fast(s), count);
            }
        }
    });
}
