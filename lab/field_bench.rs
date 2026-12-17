//! Independent test of the two revised modes and selected alternatives.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode, original};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget, block::Block, boundary::Boundary, fold::Scan,
    stencil::Stencil, stride::Triples,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let old = read("command-corrected");
    let old_extra = read("six-delta");
    let preview = original::Estimator::calibrated(base.family(), &old, &old_extra);
    let stride = read("world-stride");
    let stride = Triples::new(base, &stride);
    let plain = read("command-direct");
    let fixed = read("technical-corrected");
    let extra = read("technical-delta");
    let behind = read("stencil-behind");
    let block = read("block-plain");
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &plain);
    let five = Scan::new(base, Stencil::<0x00ff_ffff_ffff>::new(&plain, &behind));
    let four = Block::<{ 1 << 20 }, 1>::new(base, &fixed, &block);
    let revision = Estimator::calibrated(base.family(), &fixed, &extra);
    let source = original::Estimator::calibrated(base.family(), &fixed, &extra);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
    let pair_full = |s: &str| pair.tokens::<2, true, 64>(s, cap(s));
    let fast = |s: &str| revision.tokens(s, Mode::Fast);
    let balanced = |s: &str| revision.tokens(s, Mode::Balanced);
    let middle = |s: &str, limit: usize| {
        if s.len() <= limit || s.len() >= 8192 {
            balanced(s)
        } else {
            pair_full(s)
        }
    };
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
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("v2fast", &|s| base.with_mode(Budget::Fast).tokens(s)),
        ("v2balanced", &|s| base.tokens(s)),
        ("stride", &|s| stride.tokens::<128>(s)),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("fast", &|s| preview.tokens(s, Mode::Fast)),
        ("balanced", &|s| preview.tokens(s, Mode::Balanced)),
        ("new_fast", &fast),
        ("full_pair", &pair_full),
        ("new_balanced", &balanced),
        ("behind", &|s| five.tokens::<8>(s, cap(s))),
        ("block_plain", &|s| four.tokens::<4>(s, cap(s))),
        ("limit96", &|s| middle(s, 96)),
        ("limit128", &|s| middle(s, 128)),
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
        assert_eq!(revision.family(), base.family());
        for s in texts {
            for mode in [Mode::Fast, Mode::Balanced] {
                let r = revision.estimate(s, mode);
                let y = source.estimate(s, mode);
                assert_eq!(r.tokens, revision.tokens(s, mode));
                assert_eq!(r.tokens, y.tokens);
                assert_eq!(r.mode, y.mode);
                assert_eq!(r.sampled_bytes, y.sampled_bytes);
                assert_eq!(r.total_bytes, s.len());
                assert_eq!(r.quality, "estimate");
                assert!(r.method.starts_with("light-revised-"));
                assert_eq!(r.family, base.family());
            }
            let mut stream = revision.session();
            let (a, b) = s.split_at(s.floor_char_boundary(s.len() / 2));
            stream.push(a).unwrap();
            let n = stream.push(b).unwrap();
            assert_eq!(n, stream.estimate().tokens);
            assert_eq!(s.len(), stream.estimate().total_bytes);
            if s.len() <= 2048 {
                assert_eq!(n, fast(s));
                assert_eq!(n, pair_full(s));
            }
        }
    });
}
