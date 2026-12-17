//! Sampling comparisons with unchanged tables, digit policy and inputs.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget,
    boundary::Boundary,
    fold::{Delta, Scan},
};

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
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let scan = Scan::new(base, Delta::new(&fixed, &extra));
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
    let full = |s: &str| candidate.session().push(s).unwrap();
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
        ("next_fast", &fast),
        ("fast4", &|s| pair.tokens::<2, true, 32>(s, 4096)),
        ("next_balanced", &balanced),
        ("bal2", &|s| scan.tokens::<8>(s, 2048)),
        ("bal4", &|s| scan.tokens::<8>(s, 4096)),
        ("bal8", &|s| scan.tokens::<8>(s, 8192)),
        ("bal16", &|s| scan.tokens::<8>(s, 16384)),
        ("width16", &|s| scan.multirate::<16, 1, true>(s, 4096)),
        ("width32", &|s| scan.multirate::<32, 1, true>(s, 4096)),
        ("width128", &|s| scan.multirate::<128, 1, true>(s, 4096)),
        ("tri2_half", &|s| scan.multirate::<32, 2, false>(s, 2048)),
        ("tri4_half", &|s| scan.multirate::<32, 2, false>(s, 4096)),
        ("tri4_quarter", &|s| scan.multirate::<32, 4, false>(s, 4096)),
        ("tri8_quarter", &|s| scan.multirate::<32, 4, false>(s, 8192)),
        ("pair2_half", &|s| scan.multirate::<32, 2, true>(s, 2048)),
        ("pair4_half", &|s| scan.multirate::<32, 2, true>(s, 4096)),
        ("pair4_quarter", &|s| scan.multirate::<32, 4, true>(s, 4096)),
        ("pair8_quarter", &|s| scan.multirate::<32, 4, true>(s, 8192)),
        ("full_fast", &full),
        ("full_balanced", &|s| scan.complete(s)),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            assert_eq!(scan.multirate::<64, 1, true>(s, cap(s)), balanced(s));
            let mut session = candidate.session();
            let tokens = session.push(s).unwrap();
            assert_eq!(session.estimate().tokens, tokens);
            if s.len() <= 2048 {
                assert_eq!(tokens, fast(s));
            }
            if s.len() <= cap(s) {
                assert_eq!(scan.complete(s), balanced(s));
            }
        }
    });
}
