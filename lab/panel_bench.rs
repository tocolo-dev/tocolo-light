//! Private scoring and timing worker. No user-facing modes or API changes.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap();
    let (kind, id) = name.split_once(':').unwrap();
    let base = Estimator::new(id).unwrap();
    let family = base.family().name();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |key| fs::read(folder.join(format!("{key}-{family}.bin"))).unwrap();
    let s = read("stride3");
    let a = read("direct8");
    let b = read("corrected8");
    let c = read("pairs");
    let d = read("pooled");
    let e = read("compact");
    let f = read("bridge");
    let g = read("quad");
    let h = read("split");
    let ctx = fs::read(folder.join("compact-context.bin")).unwrap();

    let stride = Triples::new(base, &s);
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &a);
    let corrected = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &b);
    let pairs = Boundary::<0, 1, 65536, 1>::new(base, &c);
    let pooled = Boundary::<{ 1 << 20 }, 1, 65536, 1>::from_parts(base, &d, &ctx);
    let compact = Boundary::<{ 1 << 18 }, 1, 65536, 1>::new(base, &e);
    let bridge = Triples::<65536>::from_bytes(base, &f);
    let quad = Triples::<262144>::from_bytes(base, &g);
    let split = Triples::<262144, 131072>::from_bytes(base, &h);

    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let fast = base.with_mode(Mode::Fast);
    let reference = (kind != "dev").then(|| {
        let cache = folder.ancestors().nth(2).unwrap().join("assets");
        let counter = Counter::new(
            id,
            Options {
                cache: Some(&cache),
                exact_text: kind == "exact",
            },
        )
        .unwrap();
        assert_eq!(counter.text_quality().to_string(), kind);
        counter
    });
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("tiny", &|s| base.with_mode(Mode::Tiny).tokens(s)),
        ("fast", &|s| fast.tokens(s)),
        ("balanced", &|s| base.tokens(s)),
        ("stride3", &|s| stride.tokens::<128>(s)),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("pairs", &|s| pairs.tokens::<2, true, 64>(s, cap(s))),
        ("pooled", &|s| pooled.tokens::<2, true, 64>(s, cap(s))),
        ("compact", &|s| compact.tokens::<2, true, 64>(s, cap(s))),
        ("bridge", &|s| bridge.tokens::<128>(s)),
        ("quad", &|s| quad.tokens::<128>(s)),
        ("split", &|s| split.tokens::<128>(s)),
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
            assert_eq!(stride.tokens::<64>(s), stride.tokens::<128>(s));
            assert_eq!(quad.tokens::<64>(s), quad.tokens::<128>(s));
            assert_eq!(split.tokens::<64>(s), split.tokens::<128>(s));
            assert_eq!(bridge.tokens::<64>(s), bridge.tokens::<128>(s));
        }
    });
}
