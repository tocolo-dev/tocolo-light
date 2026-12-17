//! Isolated worker for the stride-three comparison.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

fn main() {
    let mut args = std::env::args().skip(1);
    let id = args.next().unwrap();
    let base = Estimator::new(&id).unwrap();
    let family = base.family().name();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |key| fs::read(folder.join(format!("{key}-{family}.bin"))).unwrap();
    let a = read("stride3");
    let b = read("direct8");
    let c = read("corrected8");
    let triples = Triples::new(base, &a);
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &b);
    let corrected = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &c);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let fast = base.with_mode(Mode::Fast);
    // Other exact families use pre-verified reference counts for accuracy.
    let reference = matches!(family, "o200k" | "cl100k").then(|| {
        let counter = Counter::new(
            &id,
            Options {
                cache: None,
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(counter.text_quality().to_string(), "exact");
        counter
    });
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("stride3_small", &|s| triples.tokens::<64>(s)),
        ("stride3", &|s| triples.tokens::<128>(s)),
        ("fast", &|s| fast.tokens(s)),
        ("balanced", &|s| base.tokens(s)),
        ("switch512", &|s| {
            if s.len() <= 512 { base } else { fast }.tokens(s)
        }),
        ("direct_auto", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected_auto", &|s| {
            corrected.tokens::<2, true, 64>(s, cap(s))
        }),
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
        for s in texts.iter().filter(|s| s.len() <= 1536) {
            assert_eq!(triples.tokens::<64>(s), triples.tokens::<128>(s));
        }
    });
}
