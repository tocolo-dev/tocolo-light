//! Cross-source evaluation of the two private preview modes.
#![forbid(unsafe_code)]
mod metered;
mod preview;

use metered::Operation;
use preview::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator as Base, Mode as Old, boundary::Boundary, piece::Pieces, six::Six, stride::Triples,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let direct = read("command-direct");
    let fixed = read("command-corrected");
    let extra = read("six-delta");
    let separate = read("six-deep");
    let small = read("world-stride");
    let name = match family {
        "qwen3" | "qwen3.5" | "minimax" | "command-a" => "expanded",
        _ => "forward",
    };
    let pieces = fs::read(dir.join(format!("commands/{family}-{name}.bin"))).unwrap();
    let preview = Estimator::calibrated(base.family(), &fixed, &extra);
    let fast = |s: &str| preview.tokens(s, Mode::Fast);
    let balanced = |s: &str| preview.tokens(s, Mode::Balanced);
    let cap = |s: &str| Old::Balanced.payload(s.len()).max(4096);
    let stride = Triples::new(base, &small);
    let simple = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &direct);
    let corrected = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let higher = Six::<{ 1 << 20 }, 2>::from_parts(base, &fixed, &extra);
    let deep = Six::<{ 1 << 20 }, 2>::new(base, &separate);
    let dict = Pieces::new(base, &pieces);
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
    // Simulate an optional host policy for approximate prompt budgeting.
    // Always verify a hard limit with the exact tokenizer.
    let exact = |s: &str| reference.as_ref().unwrap().text_tokens(s).unwrap();
    let near = |s: &str, limit: u64| {
        let estimate = balanced(s);
        if estimate.abs_diff(limit) <= 2 + limit.div_ceil(10) {
            exact(s)
        } else {
            estimate
        }
    };
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("v2fast", &|s| base.with_mode(Old::Fast).tokens(s)),
        ("v2balanced", &|s| base.tokens(s)),
        ("stride", &|s| stride.tokens::<128>(s)),
        ("direct", &|s| simple.tokens::<2, true, 64>(s, cap(s))),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("fast", &fast),
        ("balanced", &balanced),
        ("both", &|s| higher.tokens::<true>(s, cap(s))),
        ("deep", &|s| deep.tokens::<false>(s, cap(s))),
        ("short48", &|s| {
            if family != "mistral-legacy" && s.len() <= 48 {
                dict.tokens::<false>(s)
            } else {
                balanced(s)
            }
        }),
        ("near128", &|s| near(s, 128)),
        ("near512", &|s| near(s, 512)),
        ("near2048", &|s| near(s, 2048)),
        ("regular", &exact),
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
        assert_eq!(preview.family(), base.family());
        for s in texts {
            let f = preview.estimate(s, Mode::Fast);
            let b = preview.estimate(s, Mode::Balanced);
            assert_eq!(f.tokens, corrected.tokens::<2, true, 32>(s, 2048));
            assert_eq!(b.tokens, higher.tokens::<false>(s, cap(s)));
            assert_eq!(f.sampled_bytes, s.len().min(2048));
            assert_eq!(b.sampled_bytes, Old::Balanced.payload(s.len()));
            assert!(f.tokens > 0 && b.tokens > 0);
            let mut state = preview.session();
            let (left, right) = s.split_at(s.floor_char_boundary(s.len() / 2));
            state.push(left).unwrap();
            let end = state.push(right).unwrap();
            let e = state.estimate();
            assert_eq!(e.tokens, end);
            assert!(!e.sampled());
            assert_eq!(e.total_bytes, s.len());
            if !f.sampled() {
                assert_eq!(end, f.tokens);
            }
        }
    })
}
