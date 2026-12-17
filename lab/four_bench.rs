//! Compare four-byte layouts with the strongest existing scorers.
#![forbid(unsafe_code)]
mod metered;
use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, four::Four, stride::Triples};

type Full<'a, const N: usize> = Boundary<'a, N, 1, { 1 << 24 }, 1>;
type Edges<'a, const LOW: bool> = Four<'a, 4, LOW, { 1 << 24 }, 0>;
type Small<'a, const N: usize> = Four<'a, 2, false, { 1 << 20 }, N>;

fn main() {
    let mut args = std::env::args().skip(1);
    let input = args.next().unwrap();
    let (kind, model) = input.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let data = [
        "four-high",
        "four-middle",
        "four-mini",
        "four-patch",
        "world-stride",
        "world-direct",
        "world-corrected",
    ]
    .map(load);
    let high = Edges::<false>::new(base, &data[0]);
    let middle = Edges::<true>::new(base, &data[1]);
    let mini = Small::<0>::new(base, &data[2]);
    let patch = Small::<{ 1 << 20 }>::new(base, &data[3]);
    let stride = Triples::new(base, &data[4]);
    let direct = Full::<0>::new(base, &data[5]);
    let corrected = Full::<{ 1 << 20 }>::new(base, &data[6]);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let reference = (kind == "exact").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
        let counter = Counter::new(
            model,
            Options {
                cache: Some(&cache),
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
        ("fast", &|s| base.with_mode(Mode::Fast).tokens(s)),
        ("balanced", &|s| base.tokens(s)),
        ("stride_768", &|s| stride.tokens::<32>(s)),
        ("stride", &|s| stride.tokens::<128>(s)),
        ("thin4", &|s| stride.thin::<4, 32>(s)),
        ("direct_1024", &|s| direct.tokens::<2, true, 32>(s, 1024)),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected_1024", &|s| {
            corrected.tokens::<2, true, 32>(s, 1024)
        }),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("overlap", &|s| corrected.overlap::<4096>(s)),
        ("high_512", &|s| high.tokens::<16>(s)),
        ("high_1024", &|s| high.tokens::<32>(s)),
        ("high", &|s| high.tokens::<128>(s)),
        ("middle_512", &|s| middle.tokens::<16>(s)),
        ("middle_1024", &|s| middle.tokens::<32>(s)),
        ("middle", &|s| middle.tokens::<128>(s)),
        ("mini_512", &|s| mini.tokens::<16>(s)),
        ("mini_1024", &|s| mini.tokens::<32>(s)),
        ("mini", &|s| mini.tokens::<128>(s)),
        ("patch_512", &|s| patch.tokens::<16>(s)),
        ("patch_1024", &|s| patch.tokens::<32>(s)),
        ("patch", &|s| patch.tokens::<128>(s)),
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
        for text in texts.iter().filter(|t| t.len() <= 512) {
            assert_eq!(high.tokens::<16>(text), high.tokens::<128>(text));
            assert_eq!(middle.tokens::<16>(text), middle.tokens::<128>(text));
            assert_eq!(mini.tokens::<16>(text), mini.tokens::<128>(text));
            assert_eq!(patch.tokens::<16>(text), patch.tokens::<128>(text));
        }
    });
}
