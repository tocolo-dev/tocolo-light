//! Pilot for two packed lookups and a second implementation of Balanced.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator, Mode,
    boundary::Boundary,
    fold::{Delta, Fold, Scan, Suffix},
    six::Six,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let plain = load("command-direct");
    let fixed = load("command-corrected");
    let extra = load("six-delta");
    let a = load("fold");
    let b = load("suffix");
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &plain);
    let corrected = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let balanced = Six::<{ 1 << 20 }, 2>::from_parts(base, &fixed, &extra);
    let fold = Scan::new(base, Fold::new(&fixed, &a));
    let suffix = Scan::new(base, Suffix::new(&b));
    let reordered = Scan::new(base, Delta::new(&fixed, &extra));
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let fast = |s: &str| corrected.tokens::<2, true, 32>(s, 2048);
    let long = |s: &str| balanced.tokens::<false>(s, cap(s));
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
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("fast", &fast),
        ("balanced", &long),
        ("suffix", &|s| suffix.tokens::<8>(s, cap(s))),
        ("suffix2048", &|s| suffix.tokens::<8>(s, 2048)),
        ("fold", &|s| fold.tokens::<8>(s, cap(s))),
        ("fold2048", &|s| fold.tokens::<8>(s, 2048)),
        ("delta2048", &|s| balanced.tokens::<false>(s, 2048)),
        ("group4", &|s| reordered.tokens::<4>(s, cap(s))),
        ("group8", &|s| reordered.tokens::<8>(s, cap(s))),
        ("group16", &|s| reordered.tokens::<16>(s, cap(s))),
        ("group32", &|s| reordered.tokens::<32>(s, cap(s))),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
        ("sampled", &|s| {
            reference
                .as_ref()
                .unwrap()
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            let y = long(s);
            assert_eq!(y, reordered.tokens::<4>(s, cap(s)));
            assert_eq!(y, reordered.tokens::<8>(s, cap(s)));
            assert_eq!(y, reordered.tokens::<16>(s, cap(s)));
            assert_eq!(y, reordered.tokens::<32>(s, cap(s)));
        }
    });
}
