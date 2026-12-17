//! Test the incremental value of the two extra neighbors near a token boundary.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, piece::Pieces, six::Six};

type Direct<'a> = Boundary<'a, 0, 1, { 1 << 24 }, 1>;
type Corrected<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let a = load("command-direct");
    let b = load("command-corrected");
    let c = load("six-plain");
    let d = load("six-tag");
    let e = load("six-deep");
    let f = load("six-delta");
    let g = load("six-trio");
    let direct = Direct::new(base, &a);
    let corrected = Corrected::new(base, &b);
    let plain = Six::<0, 1>::new(base, &c);
    let tag = Six::<0, 2>::new(base, &d);
    let deep = Six::<{ 1 << 20 }, 2>::new(base, &e);
    let delta = Six::<{ 1 << 20 }, 2>::from_parts(base, &b, &f);
    let trio = Six::<0, 2, 3>::new(base, &g);
    let file = match family {
        "qwen3" | "qwen3.5" | "minimax" | "command-a" => "expanded",
        _ => "forward",
    };
    let dict = fs::read(dir.join(format!("commands/{family}-{file}.bin"))).unwrap();
    let pieces = Pieces::new(base, &dict);
    let missing = family == "mistral-legacy";
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let fixed = |s: &str| corrected.tokens::<2, true, 64>(s, cap(s));
    let walk = |s: &str| {
        if missing {
            fixed(s)
        } else {
            pieces.tokens::<false>(s)
        }
    };
    let short = |s: &str| !missing && s.len() <= 48;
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
        ("direct10", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected10", &fixed),
        ("overlap10", &|s| corrected.overlap::<4096>(s)),
        ("expanded", &walk),
        ("cut48", &|s| if short(s) { walk(s) } else { fixed(s) }),
        ("plain", &|s| plain.tokens::<false>(s, cap(s))),
        ("tag", &|s| tag.tokens::<false>(s, cap(s))),
        ("deep", &|s| deep.tokens::<false>(s, cap(s))),
        ("delta", &|s| delta.tokens::<false>(s, cap(s))),
        ("trio", &|s| trio.tokens::<false>(s, cap(s) / 4 * 3)),
        ("trio1536", &|s| trio.tokens::<false>(s, 1536)),
        ("plain_both", &|s| plain.tokens::<true>(s, cap(s))),
        ("tag_both", &|s| tag.tokens::<true>(s, cap(s))),
        ("deep_both", &|s| deep.tokens::<true>(s, cap(s))),
        ("delta_both", &|s| delta.tokens::<true>(s, cap(s))),
        ("tag48", &|s| {
            if short(s) {
                walk(s)
            } else {
                tag.tokens::<false>(s, cap(s))
            }
        }),
        ("deep48", &|s| {
            if short(s) {
                walk(s)
            } else {
                deep.tokens::<false>(s, cap(s))
            }
        }),
        ("deep2048", &|s| deep.tokens::<false>(s, 2048)),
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
            assert!((1..=s.len() as u64).contains(&fixed(s)));
            if s.len() <= 2048 {
                assert_eq!(
                    deep.tokens::<false>(s, cap(s)),
                    deep.tokens::<false>(s, 2048)
                );
            } else if s.len() > cap(s) {
                assert_eq!(
                    deep.tokens::<true>(s, cap(s)),
                    deep.tokens::<false>(s, cap(s))
                );
            }
        }
    });
}
