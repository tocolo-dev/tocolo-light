//! Private raw-text controls for greedy matching and short-input routing.
#![forbid(unsafe_code)]
mod metered;
use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, piece::Pieces};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let direct = load("world-direct");
    let corrected = load("world-corrected");
    let a = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &direct);
    let b = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &corrected);
    let vocab = |key| fs::read(dir.join(format!("pieces/{family}-{key}.bin"))).unwrap();
    let forward = vocab("forward");
    let reverse = vocab("reverse");
    let left = Pieces::new(base, &forward);
    let right = Pieces::new(base, &reverse);
    let missing = family == "mistral-legacy";
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let simple = |s: &str| a.tokens::<2, true, 64>(s, cap(s));
    let fixed = |s: &str| b.tokens::<2, true, 64>(s, cap(s));
    let overlap = |s: &str| b.overlap::<4096>(s);
    let fwd = |s: &str| {
        if missing {
            fixed(s)
        } else {
            left.tokens::<false>(s)
        }
    };
    let rev = |s: &str| {
        if missing {
            fixed(s)
        } else {
            right.tokens::<true>(s)
        }
    };
    let nearest = |s: &str| {
        let x = fwd(s);
        let y = rev(s);
        if x == y {
            x
        } else {
            fixed(s).clamp(x.min(y), x.max(y))
        }
    };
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
        ("direct", &simple),
        ("corrected", &fixed),
        ("overlap", &overlap),
        ("forward", &fwd),
        ("reverse", &rev),
        ("min", &|s| fwd(s).min(rev(s))),
        ("median", &nearest),
        ("blend", &|s| (fwd(s) + rev(s) + fixed(s) + 1) / 3),
        ("vote", &|s| (2 * fwd(s) + fixed(s) + 1) / 3),
        ("short32", &|s| {
            if s.len() <= 32 { fwd(s) } else { fixed(s) }
        }),
        ("short64", &|s| {
            if s.len() <= 64 { fwd(s) } else { fixed(s) }
        }),
        ("short128", &|s| {
            if s.len() <= 128 { fwd(s) } else { fixed(s) }
        }),
        ("short256", &|s| {
            if s.len() <= 256 { fwd(s) } else { fixed(s) }
        }),
        ("direct64", &|s| {
            if s.len() <= 64 { fwd(s) } else { simple(s) }
        }),
        ("median64", &|s| {
            if s.len() <= 64 { nearest(s) } else { fixed(s) }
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
        for s in texts {
            assert!((1..=s.len() as u64).contains(&fwd(s)));
            assert!((1..=s.len() as u64).contains(&rev(s)));
            if missing {
                assert_eq!(fwd(s), fixed(s));
                assert_eq!(rev(s), fixed(s));
            }
        }
    });
}
