//! Isolate language coverage, bytes read and lookups per byte.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

type Direct<'a> = Boundary<'a, 0, 1, { 1 << 24 }, 1>;
type Corrected<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let tables = [
        "wide-stride",
        "dual-direct",
        "dual-corrected",
        "world-stride",
        "world-direct",
        "world-corrected",
    ]
    .map(load);
    let wide = Triples::new(base, &tables[0]);
    let dual = Direct::new(base, &tables[1]);
    let earlier = Corrected::new(base, &tables[2]);
    let stride = Triples::new(base, &tables[3]);
    let direct = Direct::new(base, &tables[4]);
    let corrected = Corrected::new(base, &tables[5]);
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
        ("wide_stride", &|s| wide.tokens::<128>(s)),
        ("dual_direct", &|s| dual.tokens::<2, true, 64>(s, cap(s))),
        ("dual_corrected", &|s| {
            earlier.tokens::<2, true, 64>(s, cap(s))
        }),
        ("stride_192", &|s| stride.tokens::<8>(s)),
        ("stride_384", &|s| stride.tokens::<16>(s)),
        ("stride_768", &|s| stride.tokens::<32>(s)),
        ("stride_1536", &|s| stride.tokens::<64>(s)),
        ("stride", &|s| stride.tokens::<128>(s)),
        ("thin4", &|s| stride.thin::<4, 32>(s)),
        ("thin6", &|s| stride.thin::<6, 32>(s)),
        ("thin8", &|s| stride.thin::<8, 32>(s)),
        ("direct_512", &|s| direct.tokens::<2, true, 32>(s, 512)),
        ("direct_1024", &|s| direct.tokens::<2, true, 32>(s, 1024)),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected_1024", &|s| {
            corrected.tokens::<2, true, 32>(s, 1024)
        }),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("overlap_short", &|s| corrected.overlap::<256>(s)),
        ("overlap", &|s| corrected.overlap::<4096>(s)),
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
    if args.peek().is_some_and(|s| s == "--stdin") {
        use std::io::Read;
        let mut text = String::new();
        if std::io::stdin().read_to_string(&mut text).is_err() {
            eprintln!("Expected UTF-8 input");
            std::process::exit(2);
        }
        let counts: serde_json::Map<_, _> = ops
            .iter()
            .filter(|(key, _)| !matches!(*key, "regular" | "sampled"))
            .map(|(k, f)| ((*k).to_string(), serde_json::json!(f(&text))))
            .collect();
        let result = serde_json::json!({
            "family":family,"quality":"estimate","total_bytes":text.len(),
            "raw_text_counts":counts,
        });
        println!("{result:#}");
        return;
    }
    metered::serve(args, ops, |texts| {
        for s in texts {
            if s.len() <= 192 {
                assert_eq!(stride.tokens::<8>(s), stride.tokens::<128>(s));
            }
            if s.len() <= 512 {
                assert_eq!(
                    direct.tokens::<2, true, 32>(s, 512),
                    direct.tokens::<2, true, 64>(s, cap(s))
                );
            }
            if s.len() > 256 {
                assert_eq!(
                    corrected.overlap::<256>(s),
                    corrected.tokens::<2, true, 64>(s, cap(s))
                );
            }
        }
    });
}
